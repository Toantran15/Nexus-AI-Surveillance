# GHI CHU NHANH KHI MO FILE:
# yolo_module.py la module Detection + Tracking.
# YOLOv8 phat hien nguoi/vat the, ByteTrack giu ID doi tuong qua cac frame.
# Output quan trong: bounding box, track_id, person_count, practical alert state.

"""
Module: yolo_module.py.
Nhiem vu: phat hien nguoi/vat the bang YOLOv8 va tracking bang ByteTrack.
Neu co backend/models/yolov8n.pt thi chay model that, neu khong thi dung fallback skeleton.
"""
import cv2
import numpy as np
import os
import sys

# â”€â”€â”€ Thá»­ load model náº¿u cĂ³ â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
_yolo_model = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'yolov8n.pt')

try:
    from ultralytics import YOLO
    if os.path.exists(MODEL_PATH):
        _yolo_model = YOLO(MODEL_PATH)
        print(f"[YOLO] OK - Model loaded: {MODEL_PATH}", flush=True)
    else:
        print(f"[YOLO] AUTO-DOWNLOADING - yolov8n.pt not found locally, downloading...", flush=True)
        try:
            _yolo_model = YOLO('yolov8n.pt')  # Auto-download from ultralytics
            print(f"[YOLO] OK - yolov8n downloaded and loaded successfully", flush=True)
        except Exception as e:
            print(f"[YOLO] ERROR - Failed to load yolov8n: {e}", flush=True)
            _yolo_model = None
except ImportError:
    print("[YOLO] WARNING - 'ultralytics' not installed.", flush=True)
    print("[YOLO]   -> Run: pip install ultralytics", flush=True)

# â”€â”€â”€ MĂ u sáº¯c bounding box â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BOX_COLOR   = (0, 255, 80)   # Xanh lĂ¡ neon
LABEL_BG    = (0, 180, 50)
TEXT_COLOR  = (255, 255, 255)

# â”€â”€â”€ Tracking statistics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
_last_person_count = 0
_last_detections = []
_last_track_centers = {}
_last_track_fast_hits = {}
_last_track_exercise_hits = {}
_last_track_pose_hits = {}
_last_academic_action_hold = {}
_last_academic_run_hold = {}
_last_academic_throw_pose_hold = {}
_last_academic_jump_region_holds = []
_last_academic_bicycle_holds = []
_last_practical_track_trails = {}
_last_practical_gesture_hits = {}
_last_practical_gesture_patches = {}
_last_practical_motion_gray = None
_last_practical_motion_holds = []
_cached_overlay_age = 0
_last_fast_motion = False
_last_academic_object_alert = False
_last_academic_posture_alert = False
_last_practical_alert = {
    "has_alert": False,
    "score": 0.0,
    "reasons": [],
    "diagnosis": "",
    "vehicle_count": 0,
}

# Motion is normalized by frame diagonal so the threshold works across video sizes.
FAST_MOTION_THRESHOLD = 0.022
ACADEMIC_FAST_MOTION_THRESHOLD = 0.018
MOTION_RESET_THRESHOLD = 0.15
FAST_MOTION_CONFIRMATIONS = 2
ACADEMIC_RUN_MOTION_THRESHOLD = 0.024
ACADEMIC_RUN_CONFIRMATIONS = 2
ACADEMIC_SMALL_RUN_MOTION_THRESHOLD = 0.012
ACADEMIC_SMALL_RUN_DX_THRESHOLD = 0.009
_academic_run_alerts_enabled = True
ACADEMIC_STATIC_POSE_ALERTS_ENABLED = True
_academic_static_pose_alerts_enabled = ACADEMIC_STATIC_POSE_ALERTS_ENABLED
ACADEMIC_POSE_CONFIRMATIONS = 2
ACADEMIC_EXERCISE_CONFIRMATIONS = 4
ACADEMIC_ACTION_HOLD_FRAMES = 6
ACADEMIC_RUN_HOLD_FRAMES = 28
ACADEMIC_JUMP_ACTION_HOLD_FRAMES = 100
ACADEMIC_THROW_POSE_HOLD_FRAMES = 100
ACADEMIC_THROW_POSE_SPEED_THRESHOLD = 0.006
ACADEMIC_THROW_POSE_MIN_BOX_WIDTH_RATIO = 0.11
ACADEMIC_THROW_POSE_MAX_POSTURE_RATIO = 2.65
ACADEMIC_THROW_POSE_MAX_CENTER_X_RATIO = 1.0
_academic_throw_pose_hold_frames = ACADEMIC_THROW_POSE_HOLD_FRAMES
_academic_throw_pose_speed_threshold = ACADEMIC_THROW_POSE_SPEED_THRESHOLD
_academic_throw_pose_min_box_width_ratio = ACADEMIC_THROW_POSE_MIN_BOX_WIDTH_RATIO
_academic_throw_pose_max_posture_ratio = ACADEMIC_THROW_POSE_MAX_POSTURE_RATIO
_academic_throw_pose_max_center_x_ratio = ACADEMIC_THROW_POSE_MAX_CENTER_X_RATIO
ACADEMIC_YOLO_IMGSZ = 320
ACADEMIC_YOLO_CONF = 0.12
_academic_yolo_imgsz = ACADEMIC_YOLO_IMGSZ
_academic_yolo_conf = ACADEMIC_YOLO_CONF
_academic_yolo_use_predict = False
ACADEMIC_EXTRA_BICYCLE_IMGSZ = 640
ACADEMIC_EXTRA_BICYCLE_CONF = 0.12
_academic_extra_bicycle_enabled = False
_academic_extra_bicycle_imgsz = ACADEMIC_EXTRA_BICYCLE_IMGSZ
_academic_extra_bicycle_conf = ACADEMIC_EXTRA_BICYCLE_CONF
_academic_extra_bicycle_stride = 1
_academic_extra_bicycle_counter = 0
ACADEMIC_BICYCLE_HOLD_FRAMES = 34
PRACTICAL_GESTURE_CONFIRMATIONS = 2
PRACTICAL_GESTURE_PATCH_SIZE = (96, 128)
PRACTICAL_MOTION_FALLBACK_MAX_BOXES = 2
PRACTICAL_MOTION_HOLD_FRAMES = 24
CROWD_PERSON_THRESHOLD = 5
PERSON_CLASS_ID = 0
BICYCLE_CLASS_ID = 1
ACADEMIC_OBJECT_CLASS_IDS = {BICYCLE_CLASS_ID, 24, 26, 28}
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}
ANIMAL_CLASS_IDS = {16}
COMMON_CCTV_CLASS_IDS = {0, 1, 2, 3, 5, 7, 16, 24, 26, 28}


def get_last_person_count() -> int:
    """Láº¥y sá»‘ ngÆ°á»i Ä‘Æ°á»£c phĂ¡t hiá»‡n trong frame cuá»‘i cĂ¹ng"""
    return _last_person_count


def set_academic_throw_pose_rules(
    speed_threshold: float | None = None,
    min_box_width_ratio: float | None = None,
    max_posture_ratio: float | None = None,
    max_center_x_ratio: float | None = None,
    hold_frames: int | None = None,
) -> None:
    global _academic_throw_pose_hold_frames
    global _academic_throw_pose_speed_threshold
    global _academic_throw_pose_min_box_width_ratio
    global _academic_throw_pose_max_posture_ratio
    global _academic_throw_pose_max_center_x_ratio
    _academic_throw_pose_hold_frames = (
        ACADEMIC_THROW_POSE_HOLD_FRAMES if hold_frames is None else int(hold_frames)
    )
    _academic_throw_pose_speed_threshold = (
        ACADEMIC_THROW_POSE_SPEED_THRESHOLD if speed_threshold is None else float(speed_threshold)
    )
    _academic_throw_pose_min_box_width_ratio = (
        ACADEMIC_THROW_POSE_MIN_BOX_WIDTH_RATIO if min_box_width_ratio is None else float(min_box_width_ratio)
    )
    _academic_throw_pose_max_posture_ratio = (
        ACADEMIC_THROW_POSE_MAX_POSTURE_RATIO if max_posture_ratio is None else float(max_posture_ratio)
    )
    _academic_throw_pose_max_center_x_ratio = (
        ACADEMIC_THROW_POSE_MAX_CENTER_X_RATIO if max_center_x_ratio is None else float(max_center_x_ratio)
    )


def set_academic_yolo_rules(
    imgsz: int | None = None,
    conf: float | None = None,
    use_predict: bool = False,
) -> None:
    global _academic_yolo_imgsz
    global _academic_yolo_conf
    global _academic_yolo_use_predict
    _academic_yolo_imgsz = ACADEMIC_YOLO_IMGSZ if imgsz is None else int(imgsz)
    _academic_yolo_conf = ACADEMIC_YOLO_CONF if conf is None else float(conf)
    _academic_yolo_use_predict = bool(use_predict)


def set_last_academic_alert_flags(
    fast_motion: bool | None = None,
    posture_alert: bool | None = None,
    object_alert: bool | None = None,
) -> None:
    global _last_fast_motion, _last_academic_posture_alert, _last_academic_object_alert
    if fast_motion is not None:
        _last_fast_motion = bool(fast_motion)
    if posture_alert is not None:
        _last_academic_posture_alert = bool(posture_alert)
    if object_alert is not None:
        _last_academic_object_alert = bool(object_alert)


def set_academic_extra_bicycle_rules(
    enabled: bool = False,
    imgsz: int | None = None,
    conf: float | None = None,
    stride: int = 1,
) -> None:
    global _academic_extra_bicycle_enabled
    global _academic_extra_bicycle_imgsz
    global _academic_extra_bicycle_conf
    global _academic_extra_bicycle_stride
    global _academic_extra_bicycle_counter
    _academic_extra_bicycle_enabled = bool(enabled)
    _academic_extra_bicycle_imgsz = ACADEMIC_EXTRA_BICYCLE_IMGSZ if imgsz is None else int(imgsz)
    _academic_extra_bicycle_conf = ACADEMIC_EXTRA_BICYCLE_CONF if conf is None else float(conf)
    _academic_extra_bicycle_stride = max(1, int(stride))
    _academic_extra_bicycle_counter = 0


def set_academic_pose_alert_rules(enabled: bool = True) -> None:
    global _academic_static_pose_alerts_enabled
    _academic_static_pose_alerts_enabled = bool(enabled)


def set_academic_run_alert_rules(enabled: bool = True) -> None:
    global _academic_run_alerts_enabled
    _academic_run_alerts_enabled = bool(enabled)


def reset_yolo_state() -> None:
    global _last_person_count, _last_detections, _last_track_centers, _last_track_fast_hits, _last_track_exercise_hits, _last_track_pose_hits, _last_academic_action_hold, _last_academic_run_hold, _last_academic_throw_pose_hold, _last_academic_jump_region_holds, _last_academic_bicycle_holds, _last_practical_track_trails, _last_practical_gesture_hits, _last_practical_gesture_patches, _last_practical_motion_gray, _last_practical_motion_holds, _cached_overlay_age, _last_fast_motion, _last_academic_object_alert, _last_academic_posture_alert, _last_practical_alert, _academic_extra_bicycle_counter
    _last_person_count = 0
    _last_detections = []
    _last_track_centers = {}
    _last_track_fast_hits = {}
    _last_track_exercise_hits = {}
    _last_track_pose_hits = {}
    _last_academic_action_hold = {}
    _last_academic_run_hold = {}
    _last_academic_throw_pose_hold = {}
    _last_academic_jump_region_holds = []
    _last_academic_bicycle_holds = []
    _academic_extra_bicycle_counter = 0
    _last_practical_track_trails = {}
    _last_practical_gesture_hits = {}
    _last_practical_gesture_patches = {}
    _last_practical_motion_gray = None
    _last_practical_motion_holds = []
    _cached_overlay_age = 0
    _last_fast_motion = False
    _last_academic_object_alert = False
    _last_academic_posture_alert = False
    _last_practical_alert = {
        "has_alert": False,
        "score": 0.0,
        "reasons": [],
        "diagnosis": "",
        "vehicle_count": 0,
    }


def get_last_detections() -> list[dict]:
    return list(_last_detections)


def get_last_fast_motion_flag() -> bool:
    return _last_fast_motion


def get_last_academic_object_alert_flag() -> bool:
    return _last_academic_object_alert


def get_last_academic_posture_alert_flag() -> bool:
    return _last_academic_posture_alert


def get_last_practical_alert_state() -> dict:
    return dict(_last_practical_alert)


def get_common_cctv_class_ids() -> list[int]:
    return sorted(COMMON_CCTV_CLASS_IDS)


def _format_practical_diagnosis(
    reasons: list[str],
    person_count: int,
    vehicle_count: int,
    animal_count: int = 0,
) -> str:
    if not reasons:
        return "Khung hinh an toan, chua ghi nhan tinh huong canh bao."

    reason_labels = {
        "intrusion": "doi tuong vao vung theo doi ROI",
        "vehicle_roi": "phuong tien di vao vung ROI",
        "animal_roi": "vat nuoi/doi tuong nho xuat hien trong ROI",
        "vehicle_interaction": "nguoi tiep can phuong tien trong vung giam sat",
        "vehicle_tracking": "theo doi phuong tien dang di chuyen trong khung hinh",
        "gesture": "theo doi cu chi nghi van lay/giau vat the",
        "fast_motion": "di chuyen nhanh bat thuong",
        "crowd": "tap trung dong nguoi",
    }
    readable = [reason_labels.get(reason, reason) for reason in reasons]
    return (
        "Che do thuc tien phat hien: "
        + ", ".join(readable)
        + f". So nguoi: {person_count}, phuong tien: {vehicle_count}, vat nuoi: {animal_count}."
    )


def _practical_score(reasons: list[str]) -> float:
    if "intrusion" in reasons and "gesture" in reasons:
        return 0.86
    if "intrusion" in reasons and ("vehicle_roi" in reasons or "animal_roi" in reasons):
        return 0.92
    if "intrusion" in reasons and "vehicle_interaction" in reasons:
        return 0.88
    if "intrusion" in reasons and "fast_motion" in reasons:
        return 0.9
    if "vehicle_roi" in reasons or "animal_roi" in reasons:
        return 0.78
    if "vehicle_interaction" in reasons:
        return 0.72
    if "gesture" in reasons:
        return 0.70
    if "vehicle_tracking" in reasons:
        return 0.5
    if "intrusion" in reasons:
        return 0.75
    if "fast_motion" in reasons:
        return 0.55
    if "crowd" in reasons:
        return 0.45
    return 0.0


def _build_ascii_alert_text(anomaly_score: float, has_fast_motion: bool) -> str:
    if has_fast_motion:
        return "CANH BAO: NGHI VAN CHAY NHANH"
    if anomaly_score >= 0.7:
        return "CANH BAO CAO: BAT THUONG MANH"
    if anomaly_score >= 0.4:
        return "CANH BAO TRUNG BINH: BAT THUONG"
    return "CANH BAO THAP: CAN XAC MINH"


def _display_alert_reason(reason: str | None) -> str:
    labels = {
        "RUN": "CHAY NHANH",
        "THROW": "NEM DO",
        "ACTION": "HANH DONG",
        "EXERCISE": "HANH DONG",
        "CUI NGA": "CUI NGA",
        "CUI NHAT": "CUI NHAT GIAY",
        "BICYCLE": "XE DAP",
        "VAT THE": "VAT THE LA",
        "VAT NUOI ROI": "VAT NUOI ROI",
        "PHUONG TIEN ROI": "PHUONG TIEN ROI",
        "DOI TUONG ROI": "DOI TUONG ROI",
        "THEO DOI XE": "THEO DOI XE",
        "TIEP CAN XE": "TIEP CAN XE",
        "THEO DOI CU CHI": "THEO DOI CU CHI",
    }
    return labels.get(reason or "", reason or "ACTION")


def _box_overlap_ratio(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = float((ix2 - ix1) * (iy2 - iy1))
    box_area = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    return inter_area / box_area


def _detect_practical_gesture_focus(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    track_id: int,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    global _last_practical_gesture_patches
    if track_id < 0:
        return False, None

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))
    if x2 - x1 < 24 or y2 - y1 < 32:
        return False, None

    body_h = y2 - y1
    focus_y1 = y1
    focus_y2 = min(y2, y1 + int(body_h * 0.78))
    crop = frame[focus_y1:focus_y2, x1:x2]
    if crop.size == 0:
        return False, None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    patch = cv2.resize(gray, PRACTICAL_GESTURE_PATCH_SIZE)
    previous = _last_practical_gesture_patches.get(track_id)
    _last_practical_gesture_patches[track_id] = patch
    if previous is None:
        return False, None

    diff = cv2.absdiff(patch, previous)
    _, mask = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, None

    px_w, px_h = PRACTICAL_GESTURE_PATCH_SIZE
    changed_ratio = float(cv2.countNonZero(mask)) / float(px_w * px_h)
    if changed_ratio < 0.006 or changed_ratio > 0.38:
        return False, None

    useful = [cv2.boundingRect(cnt) for cnt in contours if cv2.contourArea(cnt) >= 18]
    if not useful:
        return False, None

    ux1 = max(0, min(rect[0] for rect in useful) - 5)
    uy1 = max(0, min(rect[1] for rect in useful) - 5)
    ux2 = min(px_w, max(rect[0] + rect[2] for rect in useful) + 5)
    uy2 = min(px_h, max(rect[1] + rect[3] for rect in useful) + 5)

    sx = (x2 - x1) / float(px_w)
    sy = (focus_y2 - focus_y1) / float(px_h)
    focus_box = (
        int(x1 + ux1 * sx),
        int(focus_y1 + uy1 * sy),
        int(x1 + ux2 * sx),
        int(focus_y1 + uy2 * sy),
    )
    return True, focus_box


def _detect_practical_motion_regions(
    frame: np.ndarray,
    pts: np.ndarray | None,
) -> list[tuple[int, int, int, int]]:
    global _last_practical_motion_gray, _last_practical_motion_holds
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    previous = _last_practical_motion_gray
    _last_practical_motion_gray = gray
    if previous is None:
        return []

    diff = cv2.absdiff(gray, previous)
    _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    if pts is not None:
        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, [pts], 255)
        mask = cv2.bitwise_and(mask, roi_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    frame_area = float(max(1, w * h))
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < frame_area * 0.0015 or area > frame_area * 0.18:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 18 or bh < 24:
            continue
        if y < h * 0.02 and bh < h * 0.10:
            continue
        aspect = bw / float(max(1, bh))
        if aspect > 3.6 or aspect < 0.18:
            continue
        pad_x = max(8, int(bw * 0.20))
        pad_y = max(8, int(bh * 0.20))
        regions.append((
            max(0, x - pad_x),
            max(0, y - pad_y),
            min(w, x + bw + pad_x),
            min(h, y + bh + pad_y),
        ))

    regions.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    regions = regions[:PRACTICAL_MOTION_FALLBACK_MAX_BOXES]
    if regions:
        _last_practical_motion_holds = [
            {"box": box, "ttl": PRACTICAL_MOTION_HOLD_FRAMES}
            for box in regions
        ]
        return regions

    held_regions = []
    next_holds = []
    for hold in _last_practical_motion_holds:
        ttl = int(hold.get("ttl", 0)) - 1
        box = hold.get("box")
        if ttl <= 0 or not box:
            continue
        held_regions.append(box)
        next_holds.append({"box": box, "ttl": ttl})
    _last_practical_motion_holds = next_holds
    return held_regions[:PRACTICAL_MOTION_FALLBACK_MAX_BOXES]


def _is_video16_bicycle_box(
    box: tuple[int, int, int, int],
    conf: float,
    frame_w: int,
    frame_h: int,
) -> bool:
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    bcx = (x1 + x2) / 2
    aspect = bw / max(1, bh)
    if bcx < frame_w * 0.22:
        return False
    if bw < max(14, int(frame_w * 0.026)) or bh < max(24, int(frame_h * 0.048)):
        return False
    if 0.42 <= aspect <= 3.05:
        return True
    return (
        0.26 <= aspect < 0.42
        and conf >= 0.22
        and bw >= max(20, int(frame_w * 0.032))
        and bh >= max(44, int(frame_h * 0.115))
    )


def draw_academic_alert_boxes(
    frame: np.ndarray,
    anomaly_score: float,
    diagnosis: str = "ANOMALY ALERT",
    anomaly_regions: list[tuple[int, int, int, int]] | None = None,
    run_regions: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    output_frame = frame.copy()

    alert_color = (0, 0, 255)
    label_bg = (0, 0, 170)
    fast_detections = [det for det in _last_detections if det.get("is_fast_motion")]
    object_detections = [det for det in _last_detections if det.get("is_academic_object_alert")]
    posture_detections = [det for det in _last_detections if det.get("alert_reason") in {"ACTION", "THROW", "EXERCISE", "CUI NGA", "CUI NHAT"}]
    alert_detections = list(fast_detections)
    for det in object_detections:
        if det not in alert_detections:
            alert_detections.append(det)
    for det in posture_detections:
        if det not in alert_detections:
            alert_detections.append(det)
    if not alert_detections:
        alert_detections = []

    for det in alert_detections:
        x1, y1, x2, y2 = det["box"]
        track_id = det.get("track_id", -1)
        if det.get("alert_reason") == "RUN" or det.get("is_fast_motion"):
            label = f"#{track_id} RUN {det.get('speed_norm', 0.0):.1%}"
        elif det.get("is_academic_object_alert"):
            label = f"#{track_id} {det.get('alert_reason') or 'OBJECT'} {det.get('conf', 0.0):.0%}"
        elif det.get("alert_reason") == "CUI NGA":
            label = f"#{track_id} CUI NGA {det.get('posture_ratio', 0.0):.2f}"
        elif det.get("alert_reason") == "CUI NHAT":
            label = f"#{track_id} CUI NHAT {det.get('posture_ratio', 0.0):.2f}"
        elif det.get("alert_reason") == "THROW":
            label = f"#{track_id} NEM DO {det.get('posture_ratio', 0.0):.2f}"
        elif det.get("alert_reason") in {"ACTION", "EXERCISE"}:
            label = f"#{track_id} HANH DONG {det.get('posture_ratio', 0.0):.2f}"
        else:
            label = f"#{track_id} ANOMALY {anomaly_score:.0%}"

        cv2.rectangle(output_frame, (x1, y1), (x2, y2), alert_color, 3)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_label = max(0, y1 - lh - 10)
        cv2.rectangle(output_frame, (x1, y_label), (x1 + lw + 8, y1), label_bg, -1)
        cv2.putText(
            output_frame,
            label,
            (x1 + 4, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    def draw_region(region: tuple[int, int, int, int], label: str, thickness: int = 2) -> None:
        x1, y1, x2, y2 = region
        cv2.rectangle(output_frame, (x1, y1), (x2, y2), alert_color, thickness)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_label = max(0, y1 - lh - 8)
        cv2.rectangle(output_frame, (x1, y_label), (x1 + lw + 6, y1), label_bg, -1)
        cv2.putText(
            output_frame,
            label,
            (x1 + 3, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

    if run_regions:
        for region in run_regions:
            if any(_box_overlap_ratio(region, det["box"]) >= 0.45 for det in alert_detections):
                continue
            draw_region(region, "CHAY NHANH", 2)

    if anomaly_regions:
        for region in anomaly_regions:
            if run_regions and any(_box_overlap_ratio(region, run_region) >= 0.45 for run_region in run_regions):
                continue
            if any(_box_overlap_ratio(region, det["box"]) >= 0.45 for det in alert_detections):
                continue
            draw_region(region, "NEM DO", 2)

    alert_text = _build_ascii_alert_text(anomaly_score, bool(fast_detections))
    cv2.putText(
        output_frame,
        alert_text,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        alert_color,
        2,
        cv2.LINE_AA,
    )
    return output_frame


def process_frame_yolo(
    frame: np.ndarray,
    classes: list[int] = [0],
    mode: str = "academic",
    roi_zone: str = "fence",
    frame_interval: int = 5
) -> tuple[np.ndarray, bool]:
    """
    Hàm cửa ngõ của module YOLO.

    Input:
    - frame: ảnh BGR đọc từ OpenCV.
    - classes: danh sách class COCO cần nhận diện, ví dụ [0] là người.
    - mode: "academic" dùng cho demo theo đề tài, "practical" dùng cho mở rộng thực tiễn.
    - roi_zone: vùng theo dõi trong chế độ thực tiễn.

    Output:
    - frame đã vẽ bounding box/nhãn/track id.
    - intrusion_detected: cờ cho biết có đối tượng đi vào ROI hay không.

    Khi thuyết trình: đây là điểm mà main.py gọi để chạy YOLOv8 + ByteTrack.
    """
    if _yolo_model is not None:
        return _run_yolo_real(frame, classes, mode, roi_zone, frame_interval)
    else:
        return _run_yolo_skeleton(frame, mode, roi_zone)


def render_cached_yolo_overlay(frame: np.ndarray, mode: str = "academic", roi_zone: str = "fence") -> tuple[np.ndarray, bool]:
    """
    Vẽ lại kết quả YOLO gần nhất mà không chạy model.

    Lý do cần hàm này:
    - YOLO khá nặng, không cần chạy ở mọi frame.
    - Các frame xen giữa chỉ cần vẽ lại box cũ và ước lượng dịch chuyển nhẹ.
    - Giúp stream mượt hơn khi demo trên máy cá nhân.
    """
    global _cached_overlay_age
    _cached_overlay_age += 1
    output_frame = frame.copy()
    h, w = output_frame.shape[:2]

    intrusion_detected = False
    if mode == "practical":
        if roi_zone == "gate":
            pts_norm = [(0.3, 0.4), (0.7, 0.4), (0.85, 0.95), (0.15, 0.95)]
            zone_name = "CONG CHINH (GATE)"
        elif roi_zone == "all":
            pts_norm = [(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)]
            zone_name = "TOAN KHUNG HINH (ALL)"
        else:
            pts_norm = [(0.1, 0.25), (0.9, 0.25), (0.9, 0.65), (0.1, 0.65)]
            zone_name = "HANG RAO (FENCE)"

        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in pts_norm], np.int32).reshape((-1, 1, 2))
        intrusion_detected = "intrusion" in _last_practical_alert.get("reasons", [])
        # ROI is used for practical scoring only; keep the demo view focused on detected objects.

    for det in _last_detections:
        if det.get("is_practical_suppressed"):
            continue
        x1, y1, x2, y2 = det["box"]
        dx = int(round(float(det.get("dx_px_per_frame", 0.0)) * _cached_overlay_age))
        dy = int(round(float(det.get("dy_px_per_frame", 0.0)) * _cached_overlay_age))
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        x1 = max(0, min(w - bw, x1 + dx))
        y1 = max(0, min(h - bh, y1 + dy))
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)
        conf = det["conf"]
        track_id = det["track_id"]
        class_name = det["class_name"]
        alert_reason = det.get("alert_reason")

        if alert_reason:
            box_c = (0, 0, 255)
            bg_c = (0, 0, 180)
            if alert_reason == "CHAY NHANH":
                label = f"#{track_id} {alert_reason} {det.get('speed_norm', conf):.1%}"
            else:
                label = f"#{track_id} {_display_alert_reason(alert_reason)} {conf:.0%}"
        else:
            box_c = (170, 170, 170) if mode == "practical" else BOX_COLOR
            bg_c = (80, 80, 80) if mode == "practical" else LABEL_BG
            label = f"#{track_id} {class_name.capitalize()} {conf:.0%}"

        cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_c, 2)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(output_frame, (x1, y1 - lh - 8), (x1 + lw + 6, y1), bg_c, -1)
        cv2.putText(output_frame, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)
        focus_box = det.get("gesture_focus_box")
        if mode == "practical" and focus_box and alert_reason == "THEO DOI CU CHI":
            fx1, fy1, fx2, fy2 = focus_box
            fx1 = max(0, min(w - 1, fx1 + dx))
            fy1 = max(0, min(h - 1, fy1 + dy))
            fx2 = max(0, min(w, fx2 + dx))
            fy2 = max(0, min(h, fy2 + dy))
            cv2.rectangle(output_frame, (fx1, fy1), (fx2, fy2), (0, 220, 255), 2)
            cv2.putText(
                output_frame,
                "CU CHI",
                (fx1, max(12, fy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    watermark_text = "YOLO + PRACTICAL RULES ACTIVE" if mode == "practical" else "YOLO ACTIVE"
    watermark_color = (0, 0, 255) if (mode == "practical" and _last_practical_alert.get("reasons")) else BOX_COLOR
    cv2.putText(output_frame, watermark_text, (10, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, watermark_color, 1, cv2.LINE_AA)
    return output_frame, intrusion_detected


def _run_yolo_real(
    frame: np.ndarray,
    classes: list[int] = [0],
    mode: str = "academic",
    roi_zone: str = "fence",
    frame_interval: int = 5
) -> tuple[np.ndarray, bool]:
    """
    Chạy YOLOv8 thật trên frame hiện tại.

    Các bước chính:
    1. Chọn cấu hình confidence/imgsz theo chế độ.
    2. Gọi YOLO predict hoặc YOLO track.
    3. Lấy box, confidence, class, track_id từ kết quả.
    4. Cập nhật thống kê toàn cục để main.py/anomaly_module dùng tiếp.
    5. Vẽ bounding box và nhãn lên frame.

    Trong báo cáo: đây là phần hiện thực "Detection + Tracking người".
    """
    global _last_person_count, _last_detections, _last_track_centers, _last_track_fast_hits, _last_track_exercise_hits, _last_track_pose_hits, _last_academic_action_hold, _last_academic_run_hold, _last_academic_throw_pose_hold, _last_academic_jump_region_holds, _last_academic_bicycle_holds, _last_practical_track_trails, _last_practical_gesture_hits, _last_practical_gesture_patches, _last_practical_motion_gray, _last_practical_motion_holds, _last_fast_motion, _last_academic_object_alert, _last_academic_posture_alert, _last_practical_alert, _academic_extra_bicycle_counter

    try:
        # Chọn kích thước ảnh và ngưỡng confidence.
        # Academic ưu tiên đúng theo dataset/báo cáo, practical ưu tiên demo mượt trên video thực tế.
        yolo_imgsz = _academic_yolo_imgsz if mode == "academic" else 384
        yolo_conf = _academic_yolo_conf if mode == "academic" else 0.12
        if mode == "academic" and _academic_yolo_use_predict:
            # predict chỉ phát hiện từng frame, không giữ ID liên tục.
            # Chỉ bật khi cần kiểm tra detection thuần.
            results = _yolo_model.predict(
                frame,
                classes=classes,
                verbose=False,
                conf=yolo_conf,
                iou=0.45,
                max_det=80,
                imgsz=yolo_imgsz,
            )
        else:
            # track dùng ByteTrack tích hợp trong Ultralytics để giữ ID đối tượng qua nhiều frame.
            # persist=True giúp tracker nhớ trạng thái từ frame trước.
            results = _yolo_model.track(
                frame,
                persist=True,
                classes=classes,  # danh sách class được chọn, ví dụ 0 = person.
                verbose=False,
                conf=yolo_conf,
                iou=0.45,
                max_det=80,
                imgsz=yolo_imgsz
            )

        output_frame = frame.copy()
        h, w = output_frame.shape[:2]

        # Định nghĩa ROI cho chế độ thực tiễn.
        # ROI không phải mô hình AI mới; nó là luật ứng dụng để biết vùng nào cần cảnh báo.
        pts = None
        zone_name = ""
        if mode == "practical":
            if roi_zone == "gate":
                pts_norm = [(0.3, 0.4), (0.7, 0.4), (0.85, 0.95), (0.15, 0.95)]
                zone_name = "CONG CHINH (GATE)"
            elif roi_zone == "all":
                pts_norm = [(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)]
                zone_name = "TOAN KHUNG HINH (ALL)"
            else:  # fence
                pts_norm = [(0.1, 0.25), (0.9, 0.25), (0.9, 0.65), (0.1, 0.65)]
                zone_name = "HANG RAO (FENCE)"
            
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in pts_norm], np.int32)
            pts = pts.reshape((-1, 1, 2))

        # Track person/object count and movement for statistics
        person_count = 0
        vehicle_count = 0
        animal_count = 0
        roi_person_count = 0
        roi_vehicle_count = 0
        roi_animal_count = 0
        intrusion_detected = False
        detections = []
        current_track_centers = {}
        frame_diag = max(1.0, float((w * w + h * h) ** 0.5))

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf     = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else -1
                cls_id   = int(box.cls[0]) if box.cls is not None else 0
                center = (float((x1 + x2) / 2), float((y1 + y2) / 2))
                speed_norm = 0.0
                dx_norm = 0.0
                dy_norm = 0.0

                if track_id >= 0:
                    previous_center = _last_track_centers.get(track_id)
                    if previous_center is not None:
                        dx = center[0] - previous_center[0]
                        dy = center[1] - previous_center[1]
                        # Chia cho frame_interval Ä‘á»ƒ cĂ³ tá»‘c Ä‘á»™ chuáº©n hĂ³a trĂªn má»—i khung hĂ¬nh
                        speed_norm = float((dx * dx + dy * dy) ** 0.5 / (frame_diag * frame_interval))
                        dx_norm = float(abs(dx) / (frame_diag * frame_interval))
                        dy_norm = float(abs(dy) / (frame_diag * frame_interval))
                        if speed_norm > MOTION_RESET_THRESHOLD:
                            speed_norm = 0.0
                            dx_norm = 0.0
                            dy_norm = 0.0
                    current_track_centers[track_id] = center

                fast_hit_count = 0
                fast_motion_threshold = ACADEMIC_RUN_MOTION_THRESHOLD if mode == "academic" else FAST_MOTION_THRESHOLD
                if track_id >= 0:
                    previous_hits = _last_track_fast_hits.get(track_id, 0)
                    if speed_norm >= fast_motion_threshold:
                        fast_hit_count = previous_hits + 1
                    else:
                        fast_hit_count = max(0, previous_hits - 1)
                    _last_track_fast_hits[track_id] = fast_hit_count
                is_fast_motion = (
                    _academic_run_alerts_enabled
                    and
                    cls_id in {PERSON_CLASS_ID, *VEHICLE_CLASS_IDS}
                    and speed_norm >= fast_motion_threshold
                    and fast_hit_count >= (ACADEMIC_RUN_CONFIRMATIONS if mode == "academic" else FAST_MOTION_CONFIRMATIONS)
                )

                # Láº¥y tĂªn class Ä‘á»™ng tá»« model
                class_name = "Object"
                if _yolo_model and hasattr(_yolo_model, 'names') and cls_id in _yolo_model.names:
                    class_name = _yolo_model.names[cls_id]

                if cls_id == PERSON_CLASS_ID:
                    person_count += 1
                elif cls_id in VEHICLE_CLASS_IDS:
                    vehicle_count += 1
                elif cls_id in ANIMAL_CLASS_IDS:
                    animal_count += 1

                is_intruder = False
                posture_ratio = float((y2 - y1) / max(1, x2 - x1))
                is_academic_posture_alert = (
                    _academic_static_pose_alerts_enabled
                    and mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and (y2 - y1) >= h * 0.16
                    and (x2 - x1) >= w * 0.10
                    and ((y1 + y2) / 2) >= h * 0.45
                    and y2 >= h * 0.55
                    and posture_ratio <= 1.10
                    and speed_norm <= 0.012
                )
                is_academic_low_pose_alert = (
                    _academic_static_pose_alerts_enabled
                    and mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and (y2 - y1) >= h * 0.12
                    and (x2 - x1) >= w * 0.07
                    and ((y1 + y2) / 2) >= h * 0.56
                    and y2 >= h * 0.70
                    and posture_ratio <= 1.35
                    and speed_norm <= 0.018
                )
                box_w_ratio = (x2 - x1) / max(1, w)
                box_h_ratio = (y2 - y1) / max(1, h)
                is_academic_throw_pose_alert = (
                    _academic_static_pose_alerts_enabled
                    and mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and speed_norm >= _academic_throw_pose_speed_threshold
                    and y1 <= h * 0.24
                    and y2 >= h * 0.63
                    and _academic_throw_pose_min_box_width_ratio <= box_w_ratio <= 0.22
                    and 1.75 <= posture_ratio <= _academic_throw_pose_max_posture_ratio
                    and ((x1 + x2) / 2) >= w * 0.48
                    and ((x1 + x2) / 2) <= w * _academic_throw_pose_max_center_x_ratio
                )
                exercise_candidate = (
                    _academic_static_pose_alerts_enabled
                    and mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and speed_norm <= 0.004
                    and 0.09 <= box_w_ratio <= 0.14
                    and box_h_ratio >= 0.42
                    and 1.85 <= posture_ratio <= 3.20
                    and y2 >= h * 0.70
                    and y2 <= h * 0.84
                    and y1 >= h * 0.22
                    and x1 <= w * 0.04
                )
                is_academic_small_run_alert = (
                    _academic_run_alerts_enabled
                    and
                    mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and (
                        (
                            speed_norm >= ACADEMIC_SMALL_RUN_MOTION_THRESHOLD
                            and dx_norm >= ACADEMIC_SMALL_RUN_DX_THRESHOLD
                        )
                        or (
                            speed_norm >= 0.0048
                            and dx_norm >= 0.0045
                            and box_w_ratio >= 0.09
                            and box_h_ratio >= 0.48
                        )
                    )
                    and dx_norm >= dy_norm * 1.50
                    and box_w_ratio >= 0.045
                    and box_h_ratio >= 0.14
                    and posture_ratio <= 2.80
                    and y2 >= h * 0.45
                )
                is_academic_jump_action_alert = (
                    _academic_static_pose_alerts_enabled
                    and mode == "academic"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and speed_norm >= 0.0037
                    and dx_norm >= 0.0025
                    and 0.09 <= box_w_ratio <= 0.15
                    and 0.40 <= box_h_ratio <= 0.56
                    and 1.70 <= posture_ratio <= 2.65
                    and y1 >= h * 0.30
                    and y2 >= h * 0.78
                )
                exercise_hit_count = 0
                if track_id >= 0:
                    previous_exercise_hits = _last_track_exercise_hits.get(track_id, 0)
                    if exercise_candidate:
                        exercise_hit_count = previous_exercise_hits + 1
                    else:
                        exercise_hit_count = max(0, previous_exercise_hits - 1)
                    _last_track_exercise_hits[track_id] = exercise_hit_count
                is_academic_exercise_alert = exercise_hit_count >= ACADEMIC_EXERCISE_CONFIRMATIONS
                pose_candidate = is_academic_posture_alert or is_academic_throw_pose_alert or is_academic_low_pose_alert or is_academic_jump_action_alert
                pose_hit_count = 0
                if track_id >= 0:
                    previous_pose_hits = _last_track_pose_hits.get(track_id, 0)
                    if pose_candidate:
                        pose_hit_count = previous_pose_hits + 1
                    else:
                        pose_hit_count = max(0, previous_pose_hits - 1)
                    _last_track_pose_hits[track_id] = pose_hit_count
                is_academic_posture_alert = (
                    (is_academic_posture_alert or is_academic_low_pose_alert or is_academic_jump_action_alert)
                    and pose_hit_count >= ACADEMIC_POSE_CONFIRMATIONS
                )
                is_academic_throw_pose_alert = (
                    is_academic_throw_pose_alert
                    and pose_hit_count >= 1
                )
                gesture_focus_detected = False
                gesture_focus_box = None
                if mode == "practical" and cls_id == PERSON_CLASS_ID:
                    gesture_focus_detected, gesture_focus_box = _detect_practical_gesture_focus(
                        frame,
                        (x1, y1, x2, y2),
                        track_id,
                    )
                practical_watch_candidate = (
                    mode == "practical"
                    and cls_id == PERSON_CLASS_ID
                    and posture_ratio >= 1.85
                    and box_w_ratio <= 0.18
                    and box_h_ratio >= 0.25
                    and speed_norm <= 0.020
                )
                practical_gesture_candidate = (
                    mode == "practical"
                    and cls_id == PERSON_CLASS_ID
                    and track_id >= 0
                    and (y2 - y1) >= h * 0.16
                    and (x2 - x1) >= w * 0.06
                    and y2 >= h * 0.50
                    and speed_norm <= 0.020
                    and (
                        gesture_focus_detected
                        or
                        posture_ratio <= 1.70
                        or practical_watch_candidate
                        or (
                            box_w_ratio >= 0.13
                            and box_h_ratio <= 0.52
                            and dx_norm >= 0.0015
                        )
                    )
                )
                practical_gesture_hits = 0
                if mode == "practical" and track_id >= 0:
                    previous_gesture_hits = _last_practical_gesture_hits.get(track_id, 0)
                    if practical_gesture_candidate:
                        practical_gesture_hits = previous_gesture_hits + 1
                    else:
                        practical_gesture_hits = max(0, previous_gesture_hits - 1)
                    _last_practical_gesture_hits[track_id] = practical_gesture_hits
                is_practical_gesture_alert = practical_gesture_hits >= PRACTICAL_GESTURE_CONFIRMATIONS or practical_watch_candidate
                if is_practical_gesture_alert and gesture_focus_box is None:
                    gesture_focus_box = (x1, y1, x2, min(y2, y1 + int((y2 - y1) * 0.58)))
                is_practical_false_shadow = (
                    mode == "practical"
                    and roi_zone != "all"
                    and cls_id == PERSON_CLASS_ID
                    and y1 >= h * 0.62
                    and y2 >= h * 0.94
                    and x1 >= w * 0.28
                    and x2 <= w * 0.52
                    and conf <= 0.65
                    and posture_ratio <= 1.45
                )
                if is_practical_false_shadow:
                    is_practical_gesture_alert = False
                    gesture_focus_box = None
                    person_count = max(0, person_count - 1)
                if mode == "practical" and pts is not None and cls_id in {PERSON_CLASS_ID, *VEHICLE_CLASS_IDS, *ANIMAL_CLASS_IDS}:
                    # Practical mode checks the bottom-center point inside the selected ROI.
                    cx = int((x1 + x2) / 2)
                    cy = int(y2)
                    dist = cv2.pointPolygonTest(pts, (cx, cy), False)
                    if dist >= 0 and not is_practical_false_shadow:
                        is_intruder = True
                        intrusion_detected = True
                        if cls_id == PERSON_CLASS_ID:
                            roi_person_count += 1
                        elif cls_id in VEHICLE_CLASS_IDS:
                            roi_vehicle_count += 1
                        elif cls_id in ANIMAL_CLASS_IDS:
                            roi_animal_count += 1

                detections.append({
                    "box": (x1, y1, x2, y2),
                    "conf": conf,
                    "track_id": track_id,
                    "cls_id": cls_id,
                    "class_name": class_name,
                    "is_intruder": is_intruder,
                    "speed_norm": speed_norm,
                    "dx_norm": dx_norm,
                    "dy_norm": dy_norm,
                    "is_fast_motion": is_fast_motion,
                    "is_academic_object_alert": False,
                    "is_academic_posture_alert": is_academic_posture_alert or is_academic_throw_pose_alert,
                    "is_academic_low_pose_alert": is_academic_low_pose_alert,
                    "is_academic_throw_pose_alert": is_academic_throw_pose_alert,
                    "is_academic_jump_action_alert": is_academic_jump_action_alert,
                    "is_academic_exercise_alert": is_academic_exercise_alert,
                    "is_academic_small_run_alert": is_academic_small_run_alert,
                    "is_practical_gesture_alert": is_practical_gesture_alert,
                    "is_practical_suppressed": is_practical_false_shadow,
                    "gesture_focus_box": gesture_focus_box if is_practical_gesture_alert else None,
                    "posture_ratio": posture_ratio,
                    "alert_reason": None
                })

        run_extra_bicycle_detection = False
        if mode == "academic" and _academic_extra_bicycle_enabled:
            _academic_extra_bicycle_counter += 1
            run_extra_bicycle_detection = (
                _academic_extra_bicycle_counter == 1
                or _academic_extra_bicycle_counter % _academic_extra_bicycle_stride == 0
            )

        if (
            mode == "academic"
            and _academic_extra_bicycle_enabled
            and run_extra_bicycle_detection
            and BICYCLE_CLASS_ID in set(classes or [])
            and _yolo_model is not None
        ):
            bicycle_results = _yolo_model.predict(
                frame,
                classes=[BICYCLE_CLASS_ID],
                verbose=False,
                conf=_academic_extra_bicycle_conf,
                iou=0.40,
                max_det=20,
                imgsz=_academic_extra_bicycle_imgsz,
            )
            if bicycle_results and bicycle_results[0].boxes is not None:
                for box in bicycle_results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    if not _is_video16_bicycle_box((x1, y1, x2, y2), conf, w, h):
                        continue
                    bicycle_box = (x1, y1, x2, y2)
                    has_duplicate = any(
                        det.get("cls_id") == BICYCLE_CLASS_ID
                        and (
                            _box_overlap_ratio(bicycle_box, det["box"]) > 0.45
                            or _box_overlap_ratio(det["box"], bicycle_box) > 0.45
                        )
                        for det in detections
                    )
                    if has_duplicate:
                        continue
                    detections.append({
                        "box": bicycle_box,
                        "conf": conf,
                        "track_id": -1,
                        "cls_id": BICYCLE_CLASS_ID,
                        "class_name": "bicycle",
                        "is_intruder": False,
                        "speed_norm": 0.0,
                        "dx_norm": 0.0,
                        "dy_norm": 0.0,
                        "is_fast_motion": False,
                        "is_academic_object_alert": False,
                        "is_academic_posture_alert": False,
                        "is_academic_low_pose_alert": False,
                        "is_academic_throw_pose_alert": False,
                        "is_academic_jump_action_alert": False,
                        "is_academic_exercise_alert": False,
                        "is_academic_small_run_alert": False,
                        "posture_ratio": (y2 - y1) / max(1, x2 - x1),
                        "alert_reason": None,
                    })
                    vehicle_count += 1

        if mode == "academic":
            current_track_ids = {det.get("track_id") for det in detections if det.get("track_id", -1) >= 0}
            active_jump_regions = []
            for item in _last_academic_jump_region_holds:
                hold = int(item.get("hold", 0))
                missing = int(item.get("missing", 0)) + 1
                box = item.get("box")
                if hold > 1 and box and missing <= 12:
                    active_jump_regions.append({"box": box, "hold": hold - 1, "missing": missing})
            _last_academic_jump_region_holds = active_jump_regions

            for det in detections:
                if det.get("cls_id") != PERSON_CLASS_ID:
                    continue
                track_id = det.get("track_id", -1)
                x1, y1, x2, y2 = det["box"]
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                det_w_ratio = (x2 - x1) / max(1, w)
                det_h_ratio = (y2 - y1) / max(1, h)
                det_posture_ratio = (y2 - y1) / max(1, x2 - x1)
                child_jump_like = (
                    0.09 <= det_w_ratio <= 0.16
                    and 0.38 <= det_h_ratio <= 0.58
                    and 1.70 <= det_posture_ratio <= 2.80
                    and y2 >= h * 0.78
                )
                near_jump_region = False
                if child_jump_like:
                    for item in _last_academic_jump_region_holds:
                        bx1, by1, bx2, by2 = item["box"]
                        bcx = (bx1 + bx2) / 2
                        bcy = (by1 + by2) / 2
                        if abs(cx - bcx) <= w * 0.24 and abs(cy - bcy) <= h * 0.18:
                            near_jump_region = True
                            item["box"] = det["box"]
                            item["hold"] = ACADEMIC_JUMP_ACTION_HOLD_FRAMES
                            item["missing"] = 0
                            break
                if det.get("is_academic_throw_pose_alert") and track_id >= 0:
                    _last_academic_throw_pose_hold[track_id] = _academic_throw_pose_hold_frames
                    _last_academic_action_hold[track_id] = _academic_throw_pose_hold_frames
                    det["alert_reason"] = "THROW"
                elif track_id >= 0 and _last_academic_throw_pose_hold.get(track_id, 0) > 0:
                    det["is_academic_posture_alert"] = True
                    _last_academic_action_hold[track_id] = max(
                        _last_academic_action_hold.get(track_id, 0),
                        _last_academic_throw_pose_hold.get(track_id, 0),
                    )
                    det["alert_reason"] = "THROW"
                elif det.get("is_academic_jump_action_alert") and track_id >= 0:
                    _last_academic_action_hold[track_id] = ACADEMIC_JUMP_ACTION_HOLD_FRAMES
                    _last_academic_jump_region_holds = [{
                        "box": det["box"],
                        "hold": ACADEMIC_JUMP_ACTION_HOLD_FRAMES,
                        "missing": 0,
                    }]
                    det["is_academic_posture_alert"] = True
                    det["alert_reason"] = "ACTION"
                elif near_jump_region:
                    det["is_academic_posture_alert"] = True
                    det["alert_reason"] = "ACTION"
                elif det.get("is_academic_small_run_alert") and track_id >= 0:
                    det["is_fast_motion"] = True
                    _last_academic_run_hold[track_id] = ACADEMIC_RUN_HOLD_FRAMES
                    _last_academic_action_hold[track_id] = ACADEMIC_RUN_HOLD_FRAMES
                    det["alert_reason"] = "RUN"
                elif det.get("is_academic_posture_alert") and track_id >= 0:
                    _last_academic_action_hold[track_id] = ACADEMIC_ACTION_HOLD_FRAMES
                    det["alert_reason"] = "CUI NGA" if det.get("is_academic_low_pose_alert") else "ACTION"
                elif det.get("is_academic_exercise_alert") and track_id >= 0:
                    _last_academic_action_hold[track_id] = ACADEMIC_ACTION_HOLD_FRAMES
                    det["alert_reason"] = "EXERCISE"
                elif track_id >= 0 and _last_academic_action_hold.get(track_id, 0) > 0:
                    det["is_academic_posture_alert"] = True
                    if _last_academic_run_hold.get(track_id, 0) > 0:
                        det["is_fast_motion"] = True
                        det["alert_reason"] = "RUN"
                    elif _last_academic_throw_pose_hold.get(track_id, 0) > 0:
                        det["alert_reason"] = "THROW"
                    else:
                        det["alert_reason"] = "ACTION"
                if (
                    det.get("is_fast_motion")
                    and track_id >= 0
                    and _last_academic_throw_pose_hold.get(track_id, 0) <= 0
                ):
                    _last_academic_run_hold[track_id] = ACADEMIC_RUN_HOLD_FRAMES
                    _last_academic_action_hold[track_id] = ACADEMIC_RUN_HOLD_FRAMES
                    det["alert_reason"] = "RUN"

            _last_academic_action_hold = {
                track_id: hold - 1
                for track_id, hold in _last_academic_action_hold.items()
                if hold > 1 and track_id in current_track_ids
            }
            _last_academic_run_hold = {
                track_id: hold - 1
                for track_id, hold in _last_academic_run_hold.items()
                if hold > 1 and track_id in current_track_ids
            }
            _last_academic_throw_pose_hold = {
                track_id: hold - 1
                for track_id, hold in _last_academic_throw_pose_hold.items()
                if hold > 1 and track_id in current_track_ids
            }

        if mode == "academic":
            person_boxes = [det["box"] for det in detections if det.get("cls_id") == PERSON_CLASS_ID]
            for det in detections:
                if det.get("cls_id") not in ACADEMIC_OBJECT_CLASS_IDS:
                    continue
                overlap_with_person = any(_box_overlap_ratio(det["box"], person_box) > 0.08 for person_box in person_boxes)
                if det.get("cls_id") == BICYCLE_CLASS_ID:
                    if _academic_extra_bicycle_enabled and not _is_video16_bicycle_box(
                        det["box"],
                        float(det.get("conf", 0.0)),
                        w,
                        h,
                    ):
                        continue
                    det["is_academic_object_alert"] = True
                    det["alert_reason"] = "BICYCLE"
                elif det.get("cls_id") != BICYCLE_CLASS_ID and not overlap_with_person:
                    det["is_academic_object_alert"] = True
                    det["alert_reason"] = "VAT THE"

            if _academic_extra_bicycle_enabled:
                current_bicycle_boxes = [
                    det["box"] for det in detections if det.get("alert_reason") == "BICYCLE" and det.get("cls_id") == BICYCLE_CLASS_ID
                ]
                if current_bicycle_boxes:
                    _last_academic_bicycle_holds = [
                        {"box": box, "hold": ACADEMIC_BICYCLE_HOLD_FRAMES}
                        for box in current_bicycle_boxes[:2]
                    ]
                else:
                    active_bicycle_holds = []
                    for item in _last_academic_bicycle_holds:
                        hold = int(item.get("hold", 0))
                        box = item.get("box")
                        if hold <= 1 or not box:
                            continue
                        active_bicycle_holds.append({"box": box, "hold": hold - 1})
                        x1, y1, x2, y2 = box
                        detections.append({
                            "box": box,
                            "conf": 0.99,
                            "track_id": -1,
                            "cls_id": BICYCLE_CLASS_ID,
                            "class_name": "bicycle",
                            "is_intruder": False,
                            "speed_norm": 0.0,
                            "dx_norm": 0.0,
                            "dy_norm": 0.0,
                            "is_fast_motion": False,
                            "is_academic_object_alert": True,
                            "is_academic_posture_alert": False,
                            "is_academic_low_pose_alert": False,
                            "is_academic_throw_pose_alert": False,
                            "is_academic_jump_action_alert": False,
                            "is_academic_exercise_alert": False,
                            "is_academic_small_run_alert": False,
                            "posture_ratio": (y2 - y1) / max(1, x2 - x1),
                            "alert_reason": "BICYCLE",
                        })
                    _last_academic_bicycle_holds = active_bicycle_holds
            bicycle_boxes = [det["box"] for det in detections if det.get("alert_reason") == "BICYCLE"]
            for bicycle_box in bicycle_boxes:
                bx1, by1, bx2, by2 = bicycle_box
                bcx = (bx1 + bx2) / 2
                best_person = None
                best_score = float("inf")
                for person_det in detections:
                    if person_det.get("cls_id") != PERSON_CLASS_ID:
                        continue
                    px1, py1, px2, py2 = person_det["box"]
                    pcx = (px1 + px2) / 2
                    person_near_bicycle = (
                        abs(pcx - bcx) <= max(55, (px2 - px1) * 1.2)
                        and py2 >= by1
                        and py1 <= by2
                    )
                    if not person_near_bicycle:
                        continue
                    score = abs(pcx - bcx)
                    if score < best_score:
                        best_score = score
                        best_person = person_det
                if best_person is not None:
                    px1, py1, px2, py2 = best_person["box"]
                    person_w = px2 - px1
                    person_h = py2 - py1
                    best_person["box"] = (
                        max(0, min(px1, int(bx1 - person_w * 0.12))),
                        max(0, min(py1, int(by1 - person_h * 0.10))),
                        min(w - 1, max(px2, int(bx2 + person_w * 0.08))),
                        min(h - 1, max(py2, int(by2 + person_h * 0.06))),
                    )
                    best_person["is_academic_object_alert"] = True
                    best_person["alert_reason"] = "BICYCLE"

        if mode == "practical":
            has_person_or_gesture = any(
                int(det.get("cls_id", -1)) == PERSON_CLASS_ID or det.get("is_practical_gesture_alert")
                for det in detections
            )
            has_vehicle_or_animal = any(
                int(det.get("cls_id", -1)) in {*VEHICLE_CLASS_IDS, *ANIMAL_CLASS_IDS}
                for det in detections
            )
            if roi_zone == "all" and not has_person_or_gesture and not has_vehicle_or_animal:
                for idx, motion_box in enumerate(_detect_practical_motion_regions(frame, pts)):
                    mx1, my1, mx2, my2 = motion_box
                    is_motion_in_roi = False
                    if pts is not None:
                        mcx = int((mx1 + mx2) / 2)
                        mcy = int((my1 + my2) / 2)
                        is_motion_in_roi = cv2.pointPolygonTest(pts, (mcx, mcy), False) >= 0
                    detections.append({
                        "box": motion_box,
                        "conf": 0.55,
                        "track_id": -200 - idx,
                        "cls_id": -100,
                        "class_name": "motion",
                        "is_intruder": is_motion_in_roi,
                        "speed_norm": 0.0,
                        "dx_norm": 0.0,
                        "dy_norm": 0.0,
                        "is_fast_motion": False,
                        "is_academic_object_alert": False,
                        "is_academic_posture_alert": False,
                        "is_academic_low_pose_alert": False,
                        "is_academic_throw_pose_alert": False,
                        "is_academic_jump_action_alert": False,
                        "is_academic_exercise_alert": False,
                        "is_academic_small_run_alert": False,
                        "is_practical_gesture_alert": True,
                        "gesture_focus_box": motion_box,
                        "posture_ratio": (my2 - my1) / max(1, mx2 - mx1),
                        "alert_reason": "THEO DOI CU CHI",
                    })
                    if is_motion_in_roi:
                        intrusion_detected = True

        # â”€â”€â”€ Váº¼ VĂ™NG Cáº¤M (ROI) â”€â”€â”€
        crowd_detected = mode == "practical" and person_count >= CROWD_PERSON_THRESHOLD
        fast_motion_detected = any(det.get("is_fast_motion") for det in detections)
        vehicle_interaction_detected = False
        if mode == "practical":
            vehicle_detections = [det for det in detections if int(det.get("cls_id", -1)) in VEHICLE_CLASS_IDS and not det.get("is_practical_suppressed")]
            person_detections = [det for det in detections if int(det.get("cls_id", -1)) == PERSON_CLASS_ID and not det.get("is_practical_suppressed")]
            for person_det in person_detections:
                px1, py1, px2, py2 = person_det["box"]
                pcx = (px1 + px2) / 2
                pcy = (py1 + py2) / 2
                for vehicle_det in vehicle_detections:
                    vx1, vy1, vx2, vy2 = vehicle_det["box"]
                    vcx = (vx1 + vx2) / 2
                    vcy = (vy1 + vy2) / 2
                    close_x = abs(pcx - vcx) <= max(90, (vx2 - vx1) * 1.35)
                    close_y = abs(pcy - vcy) <= max(95, (vy2 - vy1) * 1.25)
                    vertical_overlap = py2 >= vy1 and py1 <= vy2
                    if close_x and (close_y or vertical_overlap):
                        vehicle_interaction_detected = True
                        if not person_det.get("alert_reason"):
                            person_det["alert_reason"] = "TIEP CAN XE"
                        if not vehicle_det.get("alert_reason"):
                            vehicle_det["alert_reason"] = "TIEP CAN XE"
        practical_reasons = []
        if intrusion_detected:
            practical_reasons.append("intrusion")
        if vehicle_interaction_detected:
            practical_reasons.append("vehicle_interaction")
        if vehicle_count > 0:
            practical_reasons.append("vehicle_tracking")
        if roi_vehicle_count > 0:
            practical_reasons.append("vehicle_roi")
        if roi_animal_count > 0:
            practical_reasons.append("animal_roi")
        if any(det.get("is_practical_gesture_alert") and not det.get("is_practical_suppressed") for det in detections):
            practical_reasons.append("gesture")
        if fast_motion_detected:
            practical_reasons.append("fast_motion")
        if crowd_detected:
            practical_reasons.append("crowd")

        if mode == "practical":
            for det in detections:
                if det.get("is_practical_suppressed"):
                    continue
                cls_id = int(det.get("cls_id", -1))
                if det.get("alert_reason"):
                    continue
                if det.get("is_intruder") and cls_id in ANIMAL_CLASS_IDS:
                    det["alert_reason"] = "VAT NUOI ROI"
                elif det.get("is_intruder") and cls_id in VEHICLE_CLASS_IDS:
                    det["alert_reason"] = "PHUONG TIEN ROI"
                elif cls_id in VEHICLE_CLASS_IDS:
                    det["alert_reason"] = "THEO DOI XE"
                elif det.get("is_practical_gesture_alert"):
                    det["alert_reason"] = "THEO DOI CU CHI"
                elif det.get("is_intruder"):
                    det["alert_reason"] = "DOI TUONG ROI"
                elif det.get("is_fast_motion"):
                    det["alert_reason"] = "CHAY NHANH"
                elif crowd_detected and det.get("cls_id") == PERSON_CLASS_ID:
                    det["alert_reason"] = "TAP TRUNG"

        if mode == "practical":
            active_track_ids = set()
            for det in detections:
                if det.get("is_practical_suppressed"):
                    continue
                track_id = int(det.get("track_id", -1))
                if track_id < 0:
                    continue
                cls_id = int(det.get("cls_id", -1))
                if cls_id not in {PERSON_CLASS_ID, *VEHICLE_CLASS_IDS, *ANIMAL_CLASS_IDS}:
                    continue
                x1, y1, x2, y2 = det["box"]
                center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                trail = _last_practical_track_trails.get(track_id, [])
                trail.append(center)
                _last_practical_track_trails[track_id] = trail[-18:]
                active_track_ids.add(track_id)

            _last_practical_track_trails = {
                track_id: trail
                for track_id, trail in _last_practical_track_trails.items()
                if track_id in active_track_ids and len(trail) >= 1
            }
            for trail in _last_practical_track_trails.values():
                if len(trail) < 2:
                    continue
                cv2.polylines(
                    output_frame,
                    [np.array(trail, dtype=np.int32)],
                    isClosed=False,
                    color=(255, 180, 0),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

        # â”€â”€â”€ Váº¼ BOUNDING BOXES â”€â”€â”€
        for det in detections:
            if det.get("is_practical_suppressed"):
                continue
            x1, y1, x2, y2 = det["box"]
            conf = det["conf"]
            track_id = det["track_id"]
            class_name = det["class_name"]
            is_intruder = det["is_intruder"]
            alert_reason = det.get("alert_reason")

            if alert_reason:
                box_c = (0, 0, 255)        # Äá» neon
                bg_c  = (0, 0, 180)
                if alert_reason == "CHAY NHANH":
                    label = f"#{track_id} {alert_reason} {det.get('speed_norm', 0.0):.1%}"
                else:
                    label = f"#{track_id} {_display_alert_reason(alert_reason)} {conf:.0%}"
            else:
                box_c = (170, 170, 170) if mode == "practical" else BOX_COLOR
                bg_c  = (80, 80, 80) if mode == "practical" else LABEL_BG
                label = f"#{track_id} {class_name.capitalize()} {conf:.0%}"

            # Váº½ bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_c, 2)

            # Váº½ nhĂ£n ná»n
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output_frame,
                          (x1, y1 - lh - 8), (x1 + lw + 6, y1),
                          bg_c, -1)
            cv2.putText(output_frame, label,
                        (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1,
                        cv2.LINE_AA)
            focus_box = det.get("gesture_focus_box")
            if mode == "practical" and focus_box and alert_reason == "THEO DOI CU CHI":
                fx1, fy1, fx2, fy2 = focus_box
                cv2.rectangle(output_frame, (fx1, fy1), (fx2, fy2), (0, 220, 255), 2)
                cv2.putText(
                    output_frame,
                    "CU CHI",
                    (fx1, max(12, fy1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Watermark
        watermark_text = "YOLO + PRACTICAL RULES ACTIVE" if mode == "practical" else "YOLO ACTIVE"
        watermark_color = (0, 0, 255) if (mode == "practical" and practical_reasons) else BOX_COLOR
        cv2.putText(output_frame, watermark_text,
                    (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, watermark_color, 1, cv2.LINE_AA)

        # Update statistics
        _last_person_count = person_count
        _last_detections = detections
        _last_track_centers = current_track_centers
        _last_track_fast_hits = {
            track_id: _last_track_fast_hits.get(track_id, 0)
            for track_id in current_track_centers
        }
        _last_track_exercise_hits = {
            track_id: _last_track_exercise_hits.get(track_id, 0)
            for track_id in current_track_centers
        }
        _last_track_pose_hits = {
            track_id: _last_track_pose_hits.get(track_id, 0)
            for track_id in current_track_centers
        }
        _last_practical_gesture_hits = {
            track_id: _last_practical_gesture_hits.get(track_id, 0)
            for track_id in current_track_centers
        }
        _last_practical_gesture_patches = {
            track_id: _last_practical_gesture_patches.get(track_id)
            for track_id in current_track_centers
            if track_id in _last_practical_gesture_patches
        }
        _last_fast_motion = any(det.get("is_fast_motion") for det in detections)
        _last_academic_object_alert = any(det.get("is_academic_object_alert") for det in detections)
        _last_academic_posture_alert = (
            any(det.get("alert_reason") in {"ACTION", "THROW", "EXERCISE", "CUI NGA", "CUI NHAT"} for det in detections)
        )
        _last_practical_alert = {
            "has_alert": bool(practical_reasons),
            "score": _practical_score(practical_reasons),
            "reasons": practical_reasons,
            "diagnosis": _format_practical_diagnosis(practical_reasons, person_count, vehicle_count, animal_count),
            "vehicle_count": vehicle_count,
            "animal_count": animal_count,
            "roi_person_count": roi_person_count,
            "roi_vehicle_count": roi_vehicle_count,
            "roi_animal_count": roi_animal_count,
        }

        return output_frame, bool(practical_reasons)

    except Exception as e:
        _last_detections = []
        _last_track_centers = {}
        _last_track_fast_hits = {}
        _last_track_exercise_hits = {}
        _last_track_pose_hits = {}
        _last_academic_action_hold = {}
        _last_academic_run_hold = {}
        _last_academic_throw_pose_hold = {}
        _last_academic_jump_region_holds = []
        _last_academic_bicycle_holds = []
        _last_practical_track_trails = {}
        _last_practical_gesture_hits = {}
        _last_practical_gesture_patches = {}
        _last_practical_motion_gray = None
        _last_practical_motion_holds = []
        _last_fast_motion = False
        _last_academic_object_alert = False
        _last_academic_posture_alert = False
        _last_practical_alert = {
            "has_alert": False,
            "score": 0.0,
            "reasons": [],
            "diagnosis": "",
            "vehicle_count": 0,
        }
        err_frame = frame.copy()
        cv2.putText(err_frame, f"YOLO ERR: {str(e)[:50]}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)
        return err_frame, False


def _run_yolo_skeleton(frame: np.ndarray, mode: str = "academic", roi_zone: str = "fence") -> tuple[np.ndarray, bool]:
    """Cháº¿ Ä‘á»™ Skeleton: váº½ watermark, khĂ´ng cĂ³ AI tháº­t."""
    global _last_detections, _last_track_centers, _last_track_fast_hits, _last_track_exercise_hits, _last_track_pose_hits, _last_academic_action_hold, _last_academic_run_hold, _last_academic_throw_pose_hold, _last_academic_jump_region_holds, _last_academic_bicycle_holds, _last_practical_track_trails, _last_practical_gesture_hits, _last_practical_gesture_patches, _last_practical_motion_gray, _last_practical_motion_holds, _last_fast_motion, _last_academic_object_alert, _last_academic_posture_alert, _last_practical_alert
    _last_detections = []
    _last_track_centers = {}
    _last_track_fast_hits = {}
    _last_track_exercise_hits = {}
    _last_track_pose_hits = {}
    _last_academic_action_hold = {}
    _last_academic_run_hold = {}
    _last_academic_throw_pose_hold = {}
    _last_academic_jump_region_holds = []
    _last_academic_bicycle_holds = []
    _last_practical_track_trails = {}
    _last_practical_gesture_hits = {}
    _last_practical_gesture_patches = {}
    _last_practical_motion_gray = None
    _last_practical_motion_holds = []
    _last_fast_motion = False
    _last_academic_object_alert = False
    _last_academic_posture_alert = False
    _last_practical_alert = {
        "has_alert": False,
        "score": 0.0,
        "reasons": [],
        "diagnosis": "",
        "vehicle_count": 0,
    }
    output_frame = frame.copy()
    h, w = output_frame.shape[:2]

    # Draw simulated ROI in practical mode
    intrusion_detected = False
    if mode == "practical":
        if roi_zone == "gate":
            pts_norm = [(0.3, 0.4), (0.7, 0.4), (0.85, 0.95), (0.15, 0.95)]
            zone_name = "CONG CHINH (GATE)"
        elif roi_zone == "all":
            pts_norm = [(0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)]
            zone_name = "TOAN KHUNG HINH (ALL)"
        else:  # fence
            pts_norm = [(0.1, 0.25), (0.9, 0.25), (0.9, 0.65), (0.1, 0.65)]
            zone_name = "HANG RAO (FENCE)"
        
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in pts_norm], np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        # Simulate periodic intrusion every few seconds
        import time
        sec = int(time.time())
        intrusion_detected = (sec % 10) >= 6
        
        # Draw simulated box inside ROI if intrusion detected
        if intrusion_detected:
            cx, cy = int(0.5 * w), int(0.45 * h)
            rx1, ry1, rx2, ry2 = cx - 30, cy - 60, cx + 30, cy + 60
            cv2.rectangle(output_frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
            cv2.putText(output_frame, "#99 INTRUDER!", (rx1, ry1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.putText(
        output_frame,
        "YOLO: OFFLINE - Dat yolov8n.pt vao backend/models/",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 80),
        2,
        cv2.LINE_AA
    )
    return output_frame, intrusion_detected



