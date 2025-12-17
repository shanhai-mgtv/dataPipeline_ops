from typing import Any, Dict, List, Optional
import os

from framework.modules.base import BaseModule
from framework.modules.registry import register_module
from framework.ops.video_utils import (
    get_video_info,
    get_stream_times,
    split_scene_sliding,
    filter_clips_by_duration,
    split_video_ffmpeg,
    format_clip_filename,
)


@register_module("SceneDetect")
class SceneDetectModule(BaseModule):
    """
    Why Module: May load heavy scene detection model with lazy init.
    Detects scene changes in video and outputs clip intervals.
    """
    def __init__(
        self,
        video_path_key: str = "file_path",
        output_key: str = "scenes",
        fps_key: str = "fps",
        threshold: float = 27.0,
        detector_type: str = "content",  # content, threshold, adaptive
        **kwargs: Any,
    ):
        self.video_path_key = video_path_key
        self.output_key = output_key
        self.fps_key = fps_key
        self.threshold = threshold
        self.detector_type = detector_type
        self._inited = False

    def _lazy_init(self):
        if self._inited:
            return
        self._inited = True

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        video_path = item.get(self.video_path_key)
        if not video_path or not os.path.exists(video_path):
            item["_skip"] = True
            item["_skip_reason"] = f"video not found: {video_path}"
            return item

        self._lazy_init()

        try:
            from scenedetect import detect, ContentDetector, ThresholdDetector, AdaptiveDetector

            if self.detector_type == "threshold":
                detector = ThresholdDetector(threshold=self.threshold)
            elif self.detector_type == "adaptive":
                detector = AdaptiveDetector()
            else:
                detector = ContentDetector(threshold=self.threshold)

            scene_list = detect(video_path, detector)

            clips = []
            for scene in scene_list:
                start_sec = scene[0].get_seconds()
                end_sec = scene[1].get_seconds()
                clips.append((start_sec, end_sec))

            info = get_video_info(video_path)
            fps = info["fps"] if info else 30.0

            item[self.output_key] = clips
            item[self.fps_key] = fps

        except ImportError:
            item["_skip"] = True
            item["_skip_reason"] = "scenedetect not installed"
        except Exception as e:
            item["_skip"] = True
            item["_skip_reason"] = f"scene detect error: {e}"

        return item


@register_module("ClipFilter")
class ClipFilterModule(BaseModule):
    """
    Filter clips by duration range.
    """
    def __init__(
        self,
        clips_key: str = "scenes",
        output_key: str = "filtered_clips",
        min_duration: float = 0.0,
        max_duration: float = 999.0,
        **kwargs: Any,
    ):
        self.clips_key = clips_key
        self.output_key = output_key
        self.min_duration = min_duration
        self.max_duration = max_duration

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        clips = item.get(self.clips_key, [])
        filtered = filter_clips_by_duration(clips, self.min_duration, self.max_duration)
        item[self.output_key] = filtered
        return item


@register_module("ClipSplit")
class ClipSplitModule(BaseModule):
    """
    Split long clips into smaller segments using sliding window.
    """
    def __init__(
        self,
        clips_key: str = "scenes",
        output_key: str = "split_clips",
        max_duration: float = 60.0,
        min_duration: float = 5.0,
        **kwargs: Any,
    ):
        self.clips_key = clips_key
        self.output_key = output_key
        self.max_duration = max_duration
        self.min_duration = min_duration

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        clips = item.get(self.clips_key, [])
        result = []
        for start, end in clips:
            segments = split_scene_sliding(start, end, self.max_duration, self.min_duration)
            result.extend(segments)

        item[self.output_key] = result
        return item


@register_module("VideoSplit")
class VideoSplitModule(BaseModule):
    """
    Split video into clips using ffmpeg.
    """
    def __init__(
        self,
        video_path_key: str = "file_path",
        clips_key: str = "scenes",
        output_dir: str = "./output",
        ffmpeg_args: str = "-map 0:v:0 -map 0:a? -c:v libx264 -preset veryfast -crf 8 -c:a aac",
        output_paths_key: str = "split_paths",
        **kwargs: Any,
    ):
        self.video_path_key = video_path_key
        self.clips_key = clips_key
        self.output_dir = output_dir
        self.ffmpeg_args = ffmpeg_args
        self.output_paths_key = output_paths_key

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        video_path = item.get(self.video_path_key)
        clips = item.get(self.clips_key, [])

        if not video_path or not clips:
            item[self.output_paths_key] = []
            return item

        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_subdir = os.path.join(self.output_dir, video_name)
        os.makedirs(output_subdir, exist_ok=True)

        output_paths = []
        for start, end in clips:
            filename = format_clip_filename(video_name, start, end)
            output_path = os.path.join(output_subdir, filename)

            if split_video_ffmpeg(video_path, start, end, output_path, self.ffmpeg_args):
                output_paths.append(output_path)

        item[self.output_paths_key] = output_paths
        return item


@register_module("CheckAudioVideoSync")
class CheckAudioVideoSyncModule(BaseModule):
    """
    Check if audio and video streams are synchronized.
    """
    def __init__(
        self,
        video_path_key: str = "file_path",
        threshold: float = 0.1,
        skip_on_unsync: bool = True,
        **kwargs: Any,
    ):
        self.video_path_key = video_path_key
        self.threshold = threshold
        self.skip_on_unsync = skip_on_unsync

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        video_path = item.get(self.video_path_key)
        if not video_path:
            return item

        aligned, details = get_stream_times(video_path, self.threshold)
        item["_av_sync"] = aligned
        item["_av_details"] = details

        if not aligned and self.skip_on_unsync:
            item["_skip"] = True
            item["_skip_reason"] = f"audio/video not synced: {details}"

        return item


@register_module("SaveClipsInfo")
class SaveClipsInfoModule(BaseModule):
    """
    Save clips info to CSV file.
    """
    def __init__(
        self,
        output_path: str,
        video_path_key: str = "file_path",
        clips_key: str = "scenes",
        **kwargs: Any,
    ):
        self.output_path = output_path
        self.video_path_key = video_path_key
        self.clips_key = clips_key
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    def process(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if item.get("_skip"):
            return item

        import csv
        import json

        video_path = item.get(self.video_path_key, "")
        clips = item.get(self.clips_key, [])

        file_exists = os.path.isfile(self.output_path)
        with open(self.output_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["video_path", "clips"])
            if not file_exists or os.stat(self.output_path).st_size == 0:
                writer.writeheader()
            writer.writerow({
                "video_path": video_path,
                "clips": json.dumps(clips, ensure_ascii=False),
            })

        item["_clips_saved"] = True
        return item
