from typing import Any, List, Tuple


def normalize_boxes(boxes: Any) -> List[Tuple[int, int, int, int]]:
    if not boxes:
        return []

    result = []
    for b in boxes:
        try:
            x1, y1, x2, y2 = b
            result.append((int(x1), int(y1), int(x2), int(y2)))
        except Exception:
            continue
    return result


def clipped_box_area(box: Tuple[int, int, int, int], img_width: int, img_height: int) -> int:
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, img_width))
    x2 = max(0, min(x2, img_width))
    y1 = max(0, min(y1, img_height))
    y2 = max(0, min(y2, img_height))
    return max(0, x2 - x1) * max(0, y2 - y1)


def max_box_area_ratio(boxes: List[Tuple[int, int, int, int]], img_width: int, img_height: int) -> float:
    if not boxes or img_width <= 0 or img_height <= 0:
        return 0.0

    img_area = float(img_width * img_height)
    max_area = max((clipped_box_area(b, img_width, img_height) for b in boxes), default=0)
    return max_area / img_area


def filter_boxes_by_score(detections: Any, score_thr: float, label: int = 0) -> List[Tuple[int, int, int, int]]:
    boxes = []

    if hasattr(detections, "pred_instances"):
        inst = detections.pred_instances
        bboxes = getattr(inst, "bboxes", None)
        scores = getattr(inst, "scores", None)
        labels = getattr(inst, "labels", None)

        if bboxes is not None and scores is not None and labels is not None:
            b = bboxes.detach().cpu().numpy()
            s = scores.detach().cpu().numpy()
            l = labels.detach().cpu().numpy()
            for (x1, y1, x2, y2), sc, lab in zip(b, s, l):
                if int(lab) == label and float(sc) >= score_thr:
                    boxes.append((int(x1), int(y1), int(x2), int(y2)))
    else:
        bbox_result = detections[0] if isinstance(detections, tuple) else detections
        if isinstance(bbox_result, list) and len(bbox_result) > label:
            person_dets = bbox_result[label]
            for det in person_dets:
                if len(det) >= 5 and float(det[4]) >= score_thr:
                    x1, y1, x2, y2 = det[:4]
                    boxes.append((int(x1), int(y1), int(x2), int(y2)))

    return boxes
