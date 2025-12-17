import json
import os
import subprocess
from typing import Any, Dict, List, Optional, Tuple


def get_video_info(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Get video info using ffprobe.
    Returns dict with fps, duration, width, height, etc.
    """
    if not video_path or not os.path.exists(video_path):
        return None

    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration",
        "-of", "json", video_path
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(proc.stdout)
        if not info.get("streams"):
            return None
        stream = info["streams"][0]
        
        # Parse frame rate (e.g., "30/1" -> 30.0)
        fps_str = stream.get("r_frame_rate", "30/1")
        if "/" in fps_str:
            num, den = fps_str.split("/")
            fps = float(num) / float(den) if float(den) != 0 else 30.0
        else:
            fps = float(fps_str)
        
        return {
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
            "fps": fps,
            "duration": float(stream.get("duration", 0)),
        }
    except Exception:
        return None


def get_stream_times(video_path: str, threshold: float = 0.1) -> Tuple[bool, Dict[str, Any]]:
    """
    Check if video and audio streams are aligned.
    Returns (is_aligned, details_dict).
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_type,start_time,duration",
        "-of", "json", video_path
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(proc.stdout)
        
        vid = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        aud = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
        
        if not vid or not aud:
            return False, info
        
        v0 = vid[0]
        a0 = aud[0]
        v_start = float(v0.get("start_time", 0.0))
        a_start = float(a0.get("start_time", 0.0))
        v_dur = float(v0.get("duration", 0.0))
        a_dur = float(a0.get("duration", 0.0))
        
        start_ok = abs(v_start - a_start) <= threshold
        dur_ok = abs(v_dur - a_dur) <= threshold
        
        return (start_ok and dur_ok), {
            "video_start": v_start,
            "audio_start": a_start,
            "video_duration": v_dur,
            "audio_duration": a_dur,
        }
    except Exception:
        return False, {}


def split_by_max_duration(
    start: float,
    end: float,
    max_duration: float,
) -> List[Tuple[float, float]]:
    """
    Recursively split a segment if it exceeds max_duration.
    """
    dur = end - start
    if dur <= max_duration:
        return [(start, end)]
    mid = (start + end) / 2
    left = split_by_max_duration(start, mid, max_duration)
    right = split_by_max_duration(mid, end, max_duration)
    return left + right


def split_scene_sliding(
    start: float,
    end: float,
    max_duration: float,
    min_duration: float,
) -> List[Tuple[float, float]]:
    """
    Split a scene into segments using sliding window approach.
    """
    dur = end - start
    segments = []
    cur = start

    while cur + max_duration < end:
        segments.append((cur, cur + max_duration))
        cur += max_duration

    residual = (cur, end)
    res_dur = end - cur

    if res_dur >= min_duration or not segments:
        segments.append(residual)
    else:
        prev_start, _ = segments[-1]
        merged = (prev_start, end)
        if merged[1] - merged[0] > max_duration:
            segments[-1:-1] = split_by_max_duration(prev_start, end, max_duration)
            segments.pop(-1)
        else:
            segments[-1] = merged

    return segments


def filter_clips_by_duration(
    clips: List[Tuple[float, float]],
    min_duration: float = 0.0,
    max_duration: float = 999.0,
) -> List[Tuple[float, float]]:
    """
    Filter clips by duration range.
    """
    result = []
    for start, end in clips:
        dur = end - start
        if min_duration <= dur <= max_duration:
            result.append((start, end))
    return result


def split_video_ffmpeg(
    video_path: str,
    start_time: float,
    end_time: float,
    output_path: str,
    ffmpeg_args: str = "-map 0:v:0 -map 0:a? -map 0:s? -c:v libx264 -preset veryfast -crf 8 -c:a aac",
) -> bool:
    """
    Split video using ffmpeg.
    Returns True on success.
    """
    if os.path.exists(output_path):
        return True

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    duration = end_time - start_time
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-i", video_path,
        "-t", str(duration),
    ] + ffmpeg_args.split() + [output_path]

    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return True
    except Exception:
        return False


def format_clip_filename(
    video_name: str,
    start_time: float,
    end_time: float,
    ext: str = "mp4",
) -> str:
    """
    Format clip filename.
    """
    return f"{video_name}_{int(start_time)}-{int(end_time)}.{ext}"
