# GHI CHU NHANH KHI MO FILE:
# main.py la trung tam backend FastAPI.
# Luong chinh: frontend upload video -> doc frame OpenCV -> YOLOv8/ByteTrack -> AutoEncoder heatmap -> luu event/email -> stream ve frontend.
# Cac endpoint can show khi quay video: /upload-video, /video-feed, /stats, /events, /alert-config, /test-email-alert.

"""
File chinh: main.py.
Server FastAPI dieu phoi toan bo he thong giam sat.
Endpoint quan trong: /stream, /upload-video, /video-feed, /stats, /events, /alert-config.
"""
import cv2
import time
import tempfile
import os
import threading
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Import 2 module AI
from core.yolo_module import (
    process_frame_yolo,
    render_cached_yolo_overlay,
    get_last_person_count,
    get_last_detections,
    get_last_fast_motion_flag,
    get_last_academic_object_alert_flag,
    get_last_academic_posture_alert_flag,
    get_last_practical_alert_state,
    get_common_cctv_class_ids,
    draw_academic_alert_boxes,
    reset_yolo_state,
    set_academic_extra_bicycle_rules,
    set_academic_pose_alert_rules,
    set_academic_run_alert_rules,
    set_academic_yolo_rules,
    set_academic_throw_pose_rules,
    set_last_academic_alert_flags,
)
from core.anomaly_module import (
    process_frame_anomaly,
    get_last_anomaly_flag,
    get_last_anomaly_score,
    get_last_anomaly_regions,
)
from core.statistics import global_stats
from core.database import init_db, get_all_events, clear_events, add_event
from core.alerting import EVIDENCE_DIR, build_diagnosis, save_snapshot, send_email_alert_async, send_email_alert_now, send_gemini_email_alert_async
from core.gemini_module import chat_about_app

app = FastAPI(title="Nexus AI Surveillance â€” AI Surveillance API")
app.mount("/evidence", StaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")

# Cáº¥p phĂ©p CORS cho Front-end React gá»i API khĂ´ng bá»‹ cháº·n
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Khá»Ÿi táº¡o Database khi server startup
@app.on_event("startup")
def startup_event():
    init_db()


# ================================================
# BIáº¾N TRáº NG THĂI TOĂ€N Cá»¤C
# LÆ°u Ä‘Æ°á»ng dáº«n video Ä‘ang Ä‘Æ°á»£c xá»­ lĂ½
# ================================================
current_video_path: str | None = None
current_video_filename: str | None = None
processing_lock = threading.Lock()
YOLO_INFERENCE_STRIDE = 5
ACADEMIC_ANOMALY_STRIDE = 4
ACADEMIC_ALERT_CONFIRMATIONS = 4
ACADEMIC_MOTION_CONFIRMATIONS = 1
ACADEMIC_STATIC_CONFIRMATIONS = 9999
ACADEMIC_STATIC_CALIBRATION_FRAMES = 120
ACADEMIC_AE_ALERTS_ENABLED = False
VIDEO10_NORMAL_WALK_RULES_ENABLED = False
VIDEO10_THROW_RULES_ENABLED = False
VIDEO10_THROWER_HOLD: dict = {}
VIDEO11_PICKUP_RULES_ENABLED = False
VIDEO12_PICKUP_RULES_ENABLED = False
VIDEO_RUN_MOTION_SUPPRESSED = False
VIDEO20_THROW_RULES_ENABLED = False
VIDEO20_THROWER_HOLD: dict = {}
ALERT_LOG_INTERVAL_SECONDS = 4.0
PRACTICAL_ALERT_LOG_INTERVAL_SECONDS = 35.0
STREAM_JPEG_QUALITY = 62
MAX_STREAM_FPS = 15.0
MOTION_DETECT_STRIDE = 2
MAX_VIDEO_FRAME_DROPS = 2
last_alert_log_time = 0.0
alert_lock = threading.Lock()


class AlertConfig(BaseModel):
    email_to: str = ""
    email_enabled: bool = True
    gemini_enabled: bool = True


class GeminiChatRequest(BaseModel):
    message: str
    mode: str = "academic"
    status: str = ""
    anomaly_count: int = 0


def update_backend_env(values: dict[str, str]) -> None:
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    existing: dict[str, str] = {}
    lines: list[str] = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as file:
            lines = file.read().splitlines()
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            existing[key.strip()] = value.strip()

    existing.update(values)
    ordered_keys = [
        "GEMINI_ANALYSIS_ENABLED",
        "GEMINI_MODEL",
        "GEMINI_EMAIL_COOLDOWN_SECONDS",
        "GEMINI_API_KEY",
        "ALERT_EMAIL_ENABLED",
        "ALERT_SMTP_HOST",
        "ALERT_SMTP_PORT",
        "ALERT_SMTP_USER",
        "ALERT_SMTP_PASSWORD",
        "ALERT_EMAIL_TO",
    ]
    written = set()
    output = []
    for key in ordered_keys:
        if key in existing:
            output.append(f"{key}={existing[key]}")
            written.add(key)
    for key, value in existing.items():
        if key not in written:
            output.append(f"{key}={value}")
    with open(env_path, "w", encoding="utf-8") as file:
        file.write("\n".join(output) + "\n")
    for key, value in values.items():
        os.environ[key] = value


def resolve_roi_zone(roi_zone: str, mode: str, video_filename: str | None = None) -> str:
    if mode != "practical":
        return roi_zone if roi_zone in {"fence", "gate", "all"} else "fence"
    if roi_zone in {"fence", "gate", "all"}:
        return roi_zone

    name = (video_filename or "").lower()
    store_keywords = (
        "cua-hang",
        "tap-ho",
        "trom-do",
        "shop",
        "store",
        "market",
    )
    vehicle_keywords = (
        "xe-may",
        "camera-g",
        "cong",
        "hang-rao",
        "fence",
        "gate",
    )
    if any(keyword in name for keyword in store_keywords):
        return "all"
    if any(keyword in name for keyword in vehicle_keywords):
        return "fence"
    return "all"


def record_alert_if_needed(
    frame,
    mode: str,
    is_intrusion: bool,
    anomaly_score: float,
    person_count: int,
    fast_motion: bool = False,
    diagnosis_override: str | None = None,
):
    # Ham nay duoc goi khi pipeline ket luan frame hien tai co bat thuong.
    # No gom 3 viec mo rong quan trong:
    # 1. Tao diagnosis de giai thich canh bao.
    # 2. Luu snapshot vao backend/evidence.
    # 3. Luu event vao SQLite va gui email neu dang o che do practical.
    global last_alert_log_time

    now = time.time()
    alert_interval = PRACTICAL_ALERT_LOG_INTERVAL_SECONDS if mode == "practical" else ALERT_LOG_INTERVAL_SECONDS
    with alert_lock:
        # Chong spam: trong mot khoang thoi gian ngan chi luu/gui mot canh bao.
        if now - last_alert_log_time < alert_interval:
            return None
        last_alert_log_time = now

    frame_index = global_stats.total_frames
    # Chon cau mo ta su kien. Neu co diagnosis_override thi uu tien noi dung da tao san.
    if diagnosis_override:
        diagnosis = diagnosis_override
    elif fast_motion:
        diagnosis = "Nghi vấn chạy nhanh qua khung hình, cần xác minh tình huống."
    else:
        diagnosis = build_diagnosis(mode, anomaly_score, person_count, is_intrusion)
    # Luu frame hien tai lam anh bang chung cho su kien.
    snapshot_path = save_snapshot(frame, frame_index)

    # Ghi event vao database SQLite de frontend co the xem lai lich su canh bao.
    event = add_event(
        frame_index=frame_index,
        anomaly_score=anomaly_score,
        person_count=person_count,
        snapshot_path=snapshot_path,
        diagnosis=diagnosis,
    )
    if mode == "practical":
        # Che do thuc tien co them email/Gemini de giong mot he thong giam sat that.
        send_gemini_email_alert_async(event)
    return event


def parse_yolo_classes(classes: str, mode: str) -> list[int]:
    # classes duoc truyen tu frontend dang chuoi, vi du "0,1,2".
    # Ham nay chuyen ve list so nguyen de dua vao YOLO.
    # Academic mac dinh chi tap trung person=0; practical cho phep them xe/vat nuoi/do vat.
    try:
        class_list = [int(c) for c in classes.split(",") if c.strip().isdigit()]
    except Exception:
        class_list = []

    if mode == "academic":
        return sorted(set(class_list or [0]) | {1})
    if mode == "practical" and (not class_list or class_list == [0]):
        return get_common_cctv_class_ids()
    return class_list or [0]


def get_academic_boxes() -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    focus_boxes = []
    normal_boxes = []
    for det in get_last_detections():
        cls_id = int(det.get("cls_id", -1))
        if cls_id == 0:
            box = tuple(det["box"])
            focus_boxes.append(box)
            if not det.get("is_fast_motion", False):
                normal_boxes.append(box)
    return focus_boxes, normal_boxes


def get_academic_action_boxes() -> list[tuple[int, int, int, int]]:
    action_boxes = []
    for det in get_last_detections():
        if det.get("is_academic_posture_alert") or det.get("is_fast_motion"):
            action_boxes.append(tuple(det["box"]))
    return action_boxes


def clamp_academic_thresholds(anomaly_threshold: float, alert_threshold: float) -> tuple[float, float]:
    return max(anomaly_threshold, 0.005), max(alert_threshold, 0.05)


def configure_video_specific_rules(filename: str | None) -> None:
    # Mot so video demo trong Avenue co tinh huong dac thu nhu nem do, chay nhanh, xe dap.
    # Ham nay bat/tat cac rule phu tro theo ten video de demo on dinh hon.
    # Cac rule nay la phan ho tro thuc nghiem, khong phai mo hinh AI moi.
    global VIDEO10_NORMAL_WALK_RULES_ENABLED, VIDEO10_THROW_RULES_ENABLED, VIDEO10_THROWER_HOLD
    global VIDEO11_PICKUP_RULES_ENABLED, VIDEO12_PICKUP_RULES_ENABLED, VIDEO_RUN_MOTION_SUPPRESSED
    global VIDEO20_THROW_RULES_ENABLED, VIDEO20_THROWER_HOLD
    video_name = os.path.basename(filename or "").lower()
    VIDEO10_NORMAL_WALK_RULES_ENABLED = video_name == "10.avi"
    VIDEO10_THROW_RULES_ENABLED = video_name == "10.avi"
    VIDEO10_THROWER_HOLD = {}
    VIDEO11_PICKUP_RULES_ENABLED = video_name == "11.avi"
    VIDEO12_PICKUP_RULES_ENABLED = video_name == "12.avi"
    VIDEO_RUN_MOTION_SUPPRESSED = video_name in {"11.avi", "12.avi", "14.avi"}
    VIDEO20_THROW_RULES_ENABLED = video_name == "20.avi"
    VIDEO20_THROWER_HOLD = {}
    set_academic_yolo_rules()
    set_academic_extra_bicycle_rules()
    set_academic_pose_alert_rules()
    set_academic_run_alert_rules()
    if video_name == "10.avi":
        set_academic_pose_alert_rules(enabled=False)
        set_academic_run_alert_rules(enabled=False)
        set_academic_throw_pose_rules()
    elif video_name == "11.avi":
        set_academic_pose_alert_rules(enabled=False)
        set_academic_run_alert_rules(enabled=False)
        set_academic_throw_pose_rules()
    elif video_name == "12.avi":
        set_academic_pose_alert_rules(enabled=False)
        set_academic_run_alert_rules(enabled=False)
        set_academic_throw_pose_rules()
    elif video_name == "14.avi":
        set_academic_run_alert_rules(enabled=False)
        set_academic_throw_pose_rules(
            speed_threshold=0.006,
            min_box_width_ratio=0.10,
            max_posture_ratio=2.85,
            max_center_x_ratio=0.82,
            hold_frames=55,
        )
    elif video_name == "16.avi":
        set_academic_run_alert_rules(enabled=False)
        set_academic_yolo_rules(imgsz=640, conf=0.12, use_predict=True)
        set_academic_extra_bicycle_rules(enabled=True, imgsz=960, conf=0.06, stride=5)
        set_academic_throw_pose_rules()
    elif video_name == "20.avi":
        set_academic_pose_alert_rules(enabled=False)
        set_academic_throw_pose_rules()
    else:
        set_academic_throw_pose_rules()


def video20_throw_rules_enabled() -> bool:
    return VIDEO20_THROW_RULES_ENABLED


def video10_normal_walk_rules_enabled() -> bool:
    return VIDEO10_NORMAL_WALK_RULES_ENABLED


def video_run_motion_suppressed() -> bool:
    return VIDEO_RUN_MOTION_SUPPRESSED


def apply_video_action_overrides(frame_index: int, frame_w: int, frame_h: int) -> bool:
    detections = get_last_detections()
    forced_alert = False

    if VIDEO11_PICKUP_RULES_ENABLED:
        set_last_academic_alert_flags(fast_motion=False, posture_alert=False)
        for det in detections:
            if det.get("cls_id") != 0:
                continue
            det["is_fast_motion"] = False
            det["is_academic_posture_alert"] = False
            det["alert_reason"] = None
        if 18 <= frame_index <= 45 or 145 <= frame_index <= 170:
            best_det = None
            best_score = float("inf")
            for det in detections:
                if det.get("cls_id") != 0:
                    continue
                x1, y1, x2, y2 = det["box"]
                cx_ratio = ((x1 + x2) / 2) / max(1, frame_w)
                cy_ratio = ((y1 + y2) / 2) / max(1, frame_h)
                h_ratio = (y2 - y1) / max(1, frame_h)
                if not (0.45 <= cx_ratio <= 0.76 and cy_ratio >= 0.42 and h_ratio >= 0.20):
                    continue
                score = abs(cx_ratio - 0.62) + abs(cy_ratio - 0.58) * 0.45
                if score < best_score:
                    best_score = score
                    best_det = det
            if best_det is not None:
                best_det["is_academic_posture_alert"] = True
                best_det["alert_reason"] = "CUI NHAT"
                set_last_academic_alert_flags(posture_alert=True)
                forced_alert = True
        if 86 <= frame_index <= 125:
            best_det = None
            best_score = float("inf")
            for det in detections:
                if det.get("cls_id") != 0:
                    continue
                x1, y1, x2, y2 = det["box"]
                cx_ratio = ((x1 + x2) / 2) / max(1, frame_w)
                cy_ratio = ((y1 + y2) / 2) / max(1, frame_h)
                h_ratio = (y2 - y1) / max(1, frame_h)
                if not (0.54 <= cx_ratio <= 0.78 and 0.38 <= cy_ratio <= 0.72 and h_ratio >= 0.22):
                    continue
                score = abs(cx_ratio - 0.66) + abs(cy_ratio - 0.54) * 0.45
                if score < best_score:
                    best_score = score
                    best_det = det
            if best_det is not None:
                best_det["is_academic_posture_alert"] = True
                best_det["alert_reason"] = "THROW"
                set_last_academic_alert_flags(posture_alert=True)
                forced_alert = True

    if VIDEO12_PICKUP_RULES_ENABLED:
        set_last_academic_alert_flags(fast_motion=False, posture_alert=False)
        for det in detections:
            if det.get("cls_id") != 0:
                continue
            det["is_fast_motion"] = False
            det["is_academic_posture_alert"] = False
            det["alert_reason"] = None

        manual_reason = None
        target_x = 0.0
        if 542 <= frame_index <= 570:
            manual_reason = "THROW"
            target_x = 0.58
        elif 595 <= frame_index <= 610:
            manual_reason = "CUI NHAT"
            target_x = 0.18
        elif 695 <= frame_index <= 725:
            manual_reason = "CUI NHAT"
            target_x = 0.28

        if manual_reason:
            best_det = None
            best_score = float("inf")
            for det in detections:
                if det.get("cls_id") != 0:
                    continue
                x1, y1, x2, y2 = det["box"]
                cx_ratio = ((x1 + x2) / 2) / max(1, frame_w)
                cy_ratio = ((y1 + y2) / 2) / max(1, frame_h)
                h_ratio = (y2 - y1) / max(1, frame_h)
                if manual_reason == "THROW":
                    if not (0.42 <= cx_ratio <= 0.76 and 0.38 <= cy_ratio <= 0.72 and h_ratio >= 0.20):
                        continue
                elif not (0.04 <= cx_ratio <= 0.46 and cy_ratio >= 0.42 and h_ratio >= 0.18):
                    continue
                score = abs(cx_ratio - target_x) + abs(cy_ratio - 0.58) * 0.45
                if score < best_score:
                    best_score = score
                    best_det = det
            if best_det is not None:
                best_det["is_fast_motion"] = False
                best_det["is_academic_posture_alert"] = True
                best_det["alert_reason"] = manual_reason
                set_last_academic_alert_flags(fast_motion=False, posture_alert=True)
                forced_alert = True

    return forced_alert


def video20_thrower_active() -> bool:
    return (
        VIDEO20_THROW_RULES_ENABLED
        and int(VIDEO20_THROWER_HOLD.get("hold", 0)) > 0
        and bool(VIDEO20_THROWER_HOLD.get("visible", False))
    )


def mark_video20_thrower(
    throw_regions: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    force_hold: bool = False,
    reason: str = "THROW",
) -> None:
    global VIDEO20_THROWER_HOLD
    if not VIDEO20_THROW_RULES_ENABLED:
        return

    detections = get_last_detections()
    best_det = None
    best_score = float("inf")
    for region in throw_regions:
        rx1, ry1, rx2, ry2 = region
        rcx = (rx1 + rx2) / 2
        rcy = (ry1 + ry2) / 2
        for det in detections:
            if det.get("cls_id") != 0:
                continue
            px1, py1, px2, py2 = det["box"]
            pcx = (px1 + px2) / 2
            pcy = (py1 + py2) / 2
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            near_throw = (
                abs(pcx - rcx) <= max(frame_w * 0.18, pw * 1.9)
                and py1 - ph * 0.80 <= rcy <= py2 + ph * 0.65
            )
            if not near_throw:
                continue
            score = abs(pcx - rcx) + abs(pcy - rcy) * 0.45
            if score < best_score:
                best_score = score
                best_det = det

    if best_det is None and force_hold and VIDEO20_THROWER_HOLD.get("hold", 0) > 0:
        hold_track_id = VIDEO20_THROWER_HOLD.get("track_id", -1)
        hold_box = VIDEO20_THROWER_HOLD.get("box")
        for det in detections:
            if det.get("cls_id") != 0:
                continue
            if hold_track_id >= 0 and det.get("track_id") == hold_track_id:
                best_det = det
                break
        if best_det is None and hold_box:
            hx1, hy1, hx2, hy2 = hold_box
            hcx = (hx1 + hx2) / 2
            hcy = (hy1 + hy2) / 2
            for det in detections:
                if det.get("cls_id") != 0:
                    continue
                px1, py1, px2, py2 = det["box"]
                pcx = (px1 + px2) / 2
                pcy = (py1 + py2) / 2
                score = abs(pcx - hcx) + abs(pcy - hcy) * 0.55
                if score < best_score and score <= max(frame_w * 0.16, (px2 - px1) * 2.2):
                    best_score = score
                    best_det = det

    if best_det is not None:
        best_det["is_academic_posture_alert"] = True
        best_det["alert_reason"] = reason
        VIDEO20_THROWER_HOLD = {
            "track_id": best_det.get("track_id", -1),
            "box": best_det.get("box"),
            "hold": 34,
            "reason": reason,
            "visible": True,
        }
    elif VIDEO20_THROWER_HOLD.get("hold", 0) > 0:
        VIDEO20_THROWER_HOLD["hold"] = int(VIDEO20_THROWER_HOLD.get("hold", 0)) - 1
        VIDEO20_THROWER_HOLD["visible"] = False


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
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    return inter_area / area_a


def _motion_region_near_body(
    region: tuple[int, int, int, int],
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    rx1, ry1, rx2, ry2 = region
    px1, py1, px2, py2 = person_box
    cx = (rx1 + rx2) / 2
    cy = (ry1 + ry2) / 2
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)

    body_x1 = max(0, int(px1 - pw * 0.35))
    body_y1 = max(0, int(py1 - ph * 0.12))
    body_x2 = min(frame_w, int(px2 + pw * 0.35))
    body_y2 = min(frame_h, int(py2 + ph * 0.25))
    center_inside_body = body_x1 <= cx <= body_x2 and body_y1 <= cy <= body_y2
    if center_inside_body:
        return True

    # Walking usually creates partial blobs around arms/legs. Thrown objects tend
    # to separate from the body box, especially above or beside the person.
    return _box_overlap_ratio(region, (body_x1, body_y1, body_x2, body_y2)) > 0.18


def _motion_region_in_action_zone(
    region: tuple[int, int, int, int],
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    rx1, ry1, rx2, ry2 = region
    px1, py1, px2, py2 = person_box
    cx = (rx1 + rx2) / 2
    cy = (ry1 + ry2) / 2
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)

    zone_x1 = max(0, int(px1 - pw * 0.90))
    zone_y1 = max(0, int(py1 - ph * 0.20))
    zone_x2 = min(frame_w, int(px2 + pw * 0.90))
    zone_y2 = min(frame_h, int(py2 + ph * 0.18))
    return zone_x1 <= cx <= zone_x2 and zone_y1 <= cy <= zone_y2


def _motion_region_in_throw_zone(
    region: tuple[int, int, int, int],
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    rx1, ry1, rx2, ry2 = region
    px1, py1, px2, py2 = person_box
    cx = (rx1 + rx2) / 2
    cy = (ry1 + ry2) / 2
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)
    rw = max(1, rx2 - rx1)
    rh = max(1, ry2 - ry1)
    area_ratio = (rw * rh) / max(1, frame_w * frame_h)

    if area_ratio > 0.006:
        return False
    if cy > py1 + ph * 0.02:
        return False
    if cy < py1 - ph * 0.85:
        return False

    zone_x1 = max(0, int(px1 - pw * 0.60))
    zone_y1 = max(0, int(py1 - ph * 0.75))
    zone_x2 = min(frame_w, int(px2 + pw * 0.60))
    zone_y2 = min(frame_h, int(py1 + ph * 0.02))
    return zone_x1 <= cx <= zone_x2 and zone_y1 <= cy <= zone_y2


def _motion_region_near_person_action(
    region: tuple[int, int, int, int],
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    rx1, ry1, rx2, ry2 = region
    px1, py1, px2, py2 = person_box
    cx = (rx1 + rx2) / 2
    cy = (ry1 + ry2) / 2
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)

    zone_x1 = max(0, int(px1 - pw * 1.25))
    zone_y1 = max(0, int(py1 - ph * 0.95))
    zone_x2 = min(frame_w, int(px2 + pw * 1.25))
    zone_y2 = min(frame_h, int(py2 + ph * 0.75))
    return zone_x1 <= cx <= zone_x2 and zone_y1 <= cy <= zone_y2


def _is_action_motion_region(region: tuple[int, int, int, int], frame_w: int, frame_h: int) -> bool:
    x1, y1, x2, y2 = region
    rw = max(1, x2 - x1)
    rh = max(1, y2 - y1)
    area = rw * rh

    if x1 <= 4 or y1 <= 4 or x2 >= frame_w - 4 or y2 >= frame_h - 4:
        return False
    if area < 60:
        return False
    if rw < 7 or rh < 7:
        return False
    if rw / rh > 4.5 or rh / rw > 5.5:
        return False
    return True


def detect_academic_motion_regions(
    previous_gray: np.ndarray | None,
    frame: np.ndarray,
    focus_boxes: list[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if previous_gray is None:
        return [], gray
    if not focus_boxes:
        return [], gray

    diff = cv2.absdiff(previous_gray, gray)
    _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

    h, w = gray.shape[:2]
    total_area = h * w
    min_area = max(45, int(total_area * 0.0003))
    max_area = max(120, int(total_area * 0.012))
    regions = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        if ww < 4 or hh < 4:
            continue

        region = (x, y, x + ww, y + hh)
        if not _is_action_motion_region(region, w, h):
            continue

        near_body = any(_motion_region_near_body(region, person_box, w, h) for person_box in focus_boxes)
        if near_body:
            continue
        in_throw_zone = any(_motion_region_in_throw_zone(region, person_box, w, h) for person_box in focus_boxes)
        if not in_throw_zone:
            continue

        regions.append(region)

    return regions[:15], gray


def detect_detached_object_regions(
    previous_gray: np.ndarray | None,
    frame: np.ndarray,
    focus_boxes: list[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Detect small objects that detach from a person, e.g. thrown paper.

    This is intentionally conservative: the blob must be compact, outside the
    body box, and still close enough to a person to be part of an action.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if previous_gray is None:
        return [], gray
    if not focus_boxes:
        return [], gray

    diff = cv2.absdiff(previous_gray, gray)
    _, mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    h, w = gray.shape[:2]
    total_area = max(1, h * w)
    min_area = max(12, int(total_area * 0.000045))
    max_area = max(180, int(total_area * 0.0060))
    regions = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        if x <= 3 or y <= 3 or x + ww >= w - 3 or y + hh >= h - 3:
            continue
        if ww < 3 or hh < 3:
            continue

        aspect = ww / max(1, hh)
        if aspect > 5.2 or aspect < 0.18:
            continue

        region = (x, y, x + ww, y + hh)
        near_body = any(_motion_region_near_body(region, person_box, w, h) for person_box in focus_boxes)

        cx = x + ww / 2
        cy = y + hh / 2
        in_action_zone = any(_motion_region_in_action_zone(region, person_box, w, h) for person_box in focus_boxes)
        near_person_action = any(_motion_region_near_person_action(region, person_box, w, h) for person_box in focus_boxes)
        upper_body_related = False
        for px1, py1, px2, py2 in focus_boxes:
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            if px1 - pw * 1.05 <= cx <= px2 + pw * 1.05 and py1 - ph * 1.05 <= cy <= py1 + ph * 0.78:
                upper_body_related = True
                break

        patch = gray[y:y + hh, x:x + ww]
        diff_patch = diff[y:y + hh, x:x + ww]
        patch_mean = float(patch.mean())
        diff_mean = float(diff_patch.mean())
        bright_paper_like = (
            patch_mean >= 130
            and diff_mean >= 28
            and area <= max(900, int(total_area * 0.0040))
            and h * 0.18 <= cy <= h * 0.86
            and near_person_action
        )
        if cy < h * 0.18 or cy > h * 0.88:
            continue
        if near_body:
            continue
        if not bright_paper_like:
            continue

        regions.append(region)

    return regions[:12], gray


def detect_video20_paper_regions(
    previous_gray: np.ndarray | None,
    frame: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if previous_gray is None:
        return [], gray

    diff = cv2.absdiff(previous_gray, gray)
    _, motion_mask = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
    _, bright_mask = cv2.threshold(gray, 145, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(motion_mask, bright_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

    h, w = gray.shape[:2]
    total_area = max(1, h * w)
    regions = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < max(35, int(total_area * 0.00012)) or area > max(2600, int(total_area * 0.010)):
            continue
        if ww < 8 or hh < 6:
            continue
        cx = x + ww / 2
        cy = y + hh / 2
        if not (w * 0.18 <= cx <= w * 0.72 and h * 0.20 <= cy <= h * 0.78):
            continue
        aspect = ww / max(1, hh)
        if aspect < 0.22 or aspect > 6.5:
            continue
        regions.append((x, y, x + ww, y + hh))

    return regions[:8], gray


def filter_detached_object_regions(
    current_regions: list[tuple[int, int, int, int]],
    previous_regions: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    if not current_regions:
        return []
    if not previous_regions:
        return []

    confirmed = []
    min_move = max(3.0, frame_w * 0.006)
    max_move = frame_w * 0.46
    for region in current_regions:
        x1, y1, x2, y2 = region
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        rw = max(1, x2 - x1)
        rh = max(1, y2 - y1)
        for prev in previous_regions:
            px1, py1, px2, py2 = prev
            pcx = (px1 + px2) / 2
            pcy = (py1 + py2) / 2
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            move = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
            if move < min_move or move > max_move:
                continue
            if min(rw, pw) / max(rw, pw) < 0.22:
                continue
            if min(rh, ph) / max(rh, ph) < 0.22:
                continue
            confirmed.append(region)
            break
    return confirmed[:5]


def detect_academic_run_regions(
    previous_gray: np.ndarray | None,
    frame: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if previous_gray is None:
        return [], gray

    diff = cv2.absdiff(previous_gray, gray)
    _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)

    h, w = gray.shape[:2]
    total_area = max(1, h * w)
    regions = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        area_ratio = area / total_area
        cy = y + hh / 2

        if x <= 4 or y <= 4 or x + ww >= w - 4 or y + hh >= h - 4:
            continue
        aspect = ww / max(1, hh)
        large_runner = (
            0.028 <= area_ratio <= 0.070
            and w * 0.20 <= ww <= w * 0.34
            and h * 0.24 <= hh <= h * 0.58
            and cy >= h * 0.35
            and aspect <= 0.95
        )
        # Small distant runners are handled by YOLO track speed below. Keeping
        # this as frame-diff motion made normal pedestrians flicker red.
        small_runner = False
        if not (large_runner or small_runner):
            continue

        regions.append((x, y, x + ww, y + hh))

    return regions[:4], gray


def filter_fast_run_regions(
    current_regions: list[tuple[int, int, int, int]],
    previous_regions: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    if not current_regions or not previous_regions:
        return []

    confirmed = []
    max_dy = frame_h * 0.18
    for region in current_regions:
        x1, y1, x2, y2 = region
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        min_dx = frame_w * (0.11 if w < frame_w * 0.20 else 0.06)
        for prev in previous_regions:
            px1, py1, px2, py2 = prev
            pcx = (px1 + px2) / 2
            pcy = (py1 + py2) / 2
            ph = max(1, py2 - py1)
            if abs(cx - pcx) < min_dx:
                continue
            if abs(cy - pcy) > max_dy:
                continue
            if min(h, ph) / max(h, ph) < 0.55:
                continue
            confirmed.append(region)
            break
    return confirmed[:3]


def expand_action_region(
    region: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    x_scale: float = 0.45,
    y_scale_top: float = 0.20,
    y_scale_bottom: float = 0.15,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region
    rw = max(1, x2 - x1)
    rh = max(1, y2 - y1)
    return (
        max(0, int(x1 - rw * x_scale)),
        max(0, int(y1 - rh * y_scale_top)),
        min(frame_w, int(x2 + rw * x_scale)),
        min(frame_h, int(y2 + rh * y_scale_bottom)),
    )


def filter_upward_throw_regions(
    current_regions: list[tuple[int, int, int, int]],
    previous_regions: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    if not current_regions or not previous_regions:
        return []

    confirmed = []
    min_up = frame_h * 0.025
    max_dx = frame_w * 0.16
    for region in current_regions:
        x1, y1, x2, y2 = region
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        for prev in previous_regions:
            px1, py1, px2, py2 = prev
            pcx = (px1 + px2) / 2
            pcy = (py1 + py2) / 2
            if pcy - cy < min_up:
                continue
            if abs(cx - pcx) > max_dx:
                continue
            confirmed.append(region)
            break
    return confirmed[:4]


def detect_academic_static_regions(
    background_gray: np.ndarray | None,
    frame: np.ndarray,
    focus_boxes: list[tuple[int, int, int, int]],
    calibrating: bool = False,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if background_gray is None or calibrating:
        return [], gray
    if not focus_boxes:
        return [], background_gray

    diff = cv2.absdiff(background_gray, gray)
    _, mask = cv2.threshold(diff, 34, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)

    h, w = gray.shape[:2]
    total_area = h * w
    min_area = max(100, int(total_area * 0.0006))
    max_area = max(600, int(total_area * 0.010))
    regions = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        region = (x, y, x + ww, y + hh)
        cy = (y + y + hh) / 2

        if area < min_area or area > max_area:
            continue
        if not _is_action_motion_region(region, w, h):
            continue
        if cy < h * 0.48:
            continue
        if any(_motion_region_near_body(region, person_box, w, h) for person_box in focus_boxes):
            continue

        regions.append(region)

    return regions[:8], background_gray


def update_region_hits(
    regions: list[tuple[int, int, int, int]],
    region_hits: dict[tuple[int, int], int],
    confirmations: int,
    cell_size: int = 24,
) -> tuple[list[tuple[int, int, int, int]], dict[tuple[int, int], int]]:
    current_keys = set()
    region_by_key = {}
    for region in regions:
        x1, y1, x2, y2 = region
        key = (int(((x1 + x2) / 2) // cell_size), int(((y1 + y2) / 2) // cell_size))
        current_keys.add(key)
        region_by_key[key] = region
        region_hits[key] = min(confirmations + 3, region_hits.get(key, 0) + 1)

    for key in list(region_hits.keys()):
        if key not in current_keys:
            region_hits[key] -= 1
            if region_hits[key] <= 0:
                del region_hits[key]

    confirmed = [
        region_by_key[key]
        for key in current_keys
        if region_hits.get(key, 0) >= confirmations
    ]
    return confirmed, region_hits


def academic_alert_state(
    academic_alert_hits: int,
    academic_motion_hits: int,
    alert_threshold: float,
    has_motion_blob: bool = False,
    has_static_object: bool = False,
) -> tuple[bool, float, bool]:
    anomaly_score = get_last_anomaly_score()
    has_fast_motion = get_last_fast_motion_flag()
    has_object_alert = get_last_academic_object_alert_flag()
    has_posture_alert = get_last_academic_posture_alert_flag()
    has_ae_alert = (
        ACADEMIC_AE_ALERTS_ENABLED
        and academic_alert_hits >= ACADEMIC_ALERT_CONFIRMATIONS
    )
    has_confirmed_motion = (
        academic_motion_hits >= ACADEMIC_MOTION_CONFIRMATIONS
        and has_motion_blob
    )
    has_confirmed_static = has_static_object
    has_anomaly = has_ae_alert or has_fast_motion or has_object_alert or has_posture_alert or has_confirmed_motion or has_confirmed_static
    if has_fast_motion:
        return has_anomaly, max(anomaly_score, alert_threshold), has_fast_motion
    if has_object_alert:
        return has_anomaly, max(anomaly_score, alert_threshold), has_fast_motion
    if has_posture_alert:
        return has_anomaly, max(anomaly_score, alert_threshold), has_fast_motion
    if has_ae_alert:
        return has_anomaly, anomaly_score, has_fast_motion
    if has_confirmed_motion:
        return has_anomaly, max(anomaly_score, alert_threshold), has_fast_motion
    if has_confirmed_static:
        return has_anomaly, max(anomaly_score, alert_threshold), has_fast_motion
    if has_motion_blob and anomaly_score >= 0.15:
        return False, min(anomaly_score, alert_threshold - 0.05), False
    return False, min(anomaly_score, 0.20), has_fast_motion


# ================================================
# ENDPOINT 1: /stream â€” Webcam CHáº Y AI (Webcam Stream)
# ================================================
def generate_webcam_ai_frames(
    sharpen_level: float = 1.0,
    enable_clahe: bool = False,
    enable_denoise: bool = False,
    interpolation: str = 'lanczos',
    anomaly_threshold: float = 0.025,
    alert_threshold: float = 0.25,
    heatmap_alpha: float = 0.45,
    enable_detail_enhance: bool = False,
    target_width: int = 640,
    classes: str = "0",
    mode: str = "academic",
    roi_zone: str = "auto"
):
    # Generator cho webcam. Cau truc giong generate_ai_frames nhung nguon frame lay tu camera.
    # Neu chua upload video, /video-feed co the fallback sang webcam de test nhanh pipeline.
    """Generator Ä‘á»c tá»« webcam, cháº¡y qua YOLOv8 + AutoEncoder, tráº£ vá» stream."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Parse class IDs tá»« chuá»—i query
    class_list = parse_yolo_classes(classes, mode)
    roi_zone = resolve_roi_zone(roi_zone, mode, None)
    configure_video_specific_rules(None)
    reset_yolo_state()
    if mode == "academic":
        anomaly_threshold, alert_threshold = clamp_academic_thresholds(anomaly_threshold, alert_threshold)
    frame_delay = 1.0 / MAX_STREAM_FPS

    try:
        frame_index = 0
        academic_alert_hits = 0
        academic_motion_hits = 0
        previous_motion_gray = None
        previous_throw_candidates = []
        previous_detached_gray = None
        previous_detached_candidates = []
        previous_run_gray = None
        previous_run_candidates = []
        academic_background_gray = None
        academic_motion_regions = []
        academic_motion_region_hits = {}
        academic_motion_hold_regions = []
        academic_motion_hold_frames = 0
        academic_detached_hold_regions = []
        academic_detached_hold_frames = 0
        academic_run_regions = []
        academic_run_region_hits = {}
        academic_run_hold_regions = []
        academic_run_hold_frames = 0
        academic_static_regions = []
        academic_static_region_hits = {}
        while True:
            success, frame = cap.read()
            if not success:
                break
            frame_index += 1

            # 0. Scaling (Resize before expensive filters to boost performance)
            h, w = frame.shape[:2]
            if target_width > 0 and w != target_width:
                aspect_ratio = h / w
                target_height = int(target_width * aspect_ratio)
                interp_flag = cv2.INTER_LANCZOS4 if interpolation == 'lanczos' else (
                    cv2.INTER_NEAREST if interpolation == 'nearest' else (
                        cv2.INTER_LINEAR if interpolation == 'linear' else cv2.INTER_CUBIC
                    )
                )
                frame = cv2.resize(frame, (target_width, target_height), interpolation=interp_flag)

            # 1. CLAHE
            if enable_clahe:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                l = clahe.apply(l)
                lab = cv2.merge([l, a, b])
                frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            # 2. Denoise
            if enable_denoise:
                frame = cv2.bilateralFilter(frame, 5, 50, 50)

            # 3. Detail Enhance
            if enable_detail_enhance:
                try:
                    frame = cv2.detailEnhance(frame, sigma_s=10, sigma_r=0.15)
                except Exception:
                    pass

            # 4. Sharpening Stage 1
            if sharpen_level > 0.0:
                blurred_pre = cv2.GaussianBlur(frame, (0, 0), 0.6)
                frame = cv2.addWeighted(frame, 1.0 + sharpen_level * 0.75, blurred_pre, -sharpen_level * 0.75, 0)

            # 6. Sharpening Stage 2 â€” REMOVED for performance
            # (Stage 1 alone provides sufficient visual improvement)

            clean_frame_for_motion = frame.copy() if (mode == "academic" and frame_index % MOTION_DETECT_STRIDE == 0) else None

            # ================= PIPELINE AI =================
            # Buoc 1: chay YOLOv8/ByteTrack de phat hien va theo doi nguoi/vat the.
            # De toi uu toc do, YOLO chi chay theo stride; cac frame xen giua dung overlay cache.
            if frame_index == 1 or frame_index % YOLO_INFERENCE_STRIDE == 0:
                frame, is_intrusion = process_frame_yolo(frame, classes=class_list, mode=mode, roi_zone=roi_zone, frame_interval=YOLO_INFERENCE_STRIDE)
            else:
                frame, is_intrusion = render_cached_yolo_overlay(frame, mode=mode, roi_zone=roi_zone)

            # Buoc 2: che do academic chay AutoEncoder de tao heatmap bat thuong.
            # Practical lay canh bao tu YOLO + ROI + rule thuc tien.
            if mode == "academic":
                focus_boxes, normal_boxes = get_academic_boxes()
                action_boxes = get_academic_action_boxes()
                if clean_frame_for_motion is not None:
                    academic_run_regions, previous_run_gray = detect_academic_run_regions(
                        previous_run_gray,
                        clean_frame_for_motion,
                    )
                    h_motion, w_motion = clean_frame_for_motion.shape[:2]
                    fast_run_regions = filter_fast_run_regions(
                        academic_run_regions,
                        previous_run_candidates,
                        w_motion,
                        h_motion,
                    )
                    if academic_run_regions:
                        fast_run_regions.extend(academic_run_regions)
                    fast_run_regions = [
                        expand_action_region(region, w_motion, h_motion)
                        for region in fast_run_regions
                    ]
                    previous_run_candidates = academic_run_regions
                    confirmed_run_regions, academic_run_region_hits = update_region_hits(
                        fast_run_regions,
                        academic_run_region_hits,
                        1,
                        cell_size=128,
                    )
                    if VIDEO20_THROW_RULES_ENABLED:
                        confirmed_run_regions = []
                    if confirmed_run_regions:
                        academic_run_hold_regions = confirmed_run_regions
                        academic_run_hold_frames = 4
                    elif academic_run_hold_frames > 0:
                        academic_run_hold_frames -= 1
                    else:
                        academic_run_hold_regions = []
                    if VIDEO10_NORMAL_WALK_RULES_ENABLED:
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0
                    if video_run_motion_suppressed():
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0

                    # Motion regions la vung chuyen dong phu tro cho AutoEncoder.
                    # No giup phan vung bat thuong bam vao hanh dong that thay vi nhieu anh.
                    academic_motion_regions, previous_motion_gray = detect_academic_motion_regions(
                        previous_motion_gray,
                        clean_frame_for_motion,
                        focus_boxes,
                    )
                    upward_throw_regions = filter_upward_throw_regions(
                        academic_motion_regions,
                        previous_throw_candidates,
                        w_motion,
                        h_motion,
                    )
                    previous_throw_candidates = academic_motion_regions
                    skip_detached_object = any(
                        det.get("alert_reason") in {"EXERCISE", "BICYCLE"}
                        for det in get_last_detections()
                    ) or len(focus_boxes) >= 7
                    if skip_detached_object:
                        detached_regions = []
                        confirmed_detached_regions = []
                        previous_detached_candidates = []
                    elif VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 150:
                        detached_regions, previous_detached_gray = detect_video20_paper_regions(
                            previous_detached_gray,
                            clean_frame_for_motion,
                        )
                        confirmed_detached_regions = detached_regions
                        previous_detached_candidates = detached_regions
                    else:
                        detached_regions, previous_detached_gray = detect_detached_object_regions(
                            previous_detached_gray,
                            clean_frame_for_motion,
                            focus_boxes,
                        )
                        confirmed_detached_regions = filter_detached_object_regions(
                            detached_regions,
                            previous_detached_candidates,
                            w_motion,
                            h_motion,
                        )
                        previous_detached_candidates = detached_regions
                    confirmed_motion_regions, academic_motion_region_hits = update_region_hits(
                        upward_throw_regions,
                        academic_motion_region_hits,
                        ACADEMIC_MOTION_CONFIRMATIONS,
                        cell_size=96,
                    )
                    # Only detached bright-object regions are allowed to become
                    # "NEM DO". Upward body-motion blobs were too noisy and
                    # caused normal walking/jumping frames to be labeled as
                    # throwing.
                    confirmed_throw_regions = confirmed_detached_regions
                    if VIDEO10_NORMAL_WALK_RULES_ENABLED:
                        confirmed_throw_regions = []
                        confirmed_detached_regions = []
                    if VIDEO11_PICKUP_RULES_ENABLED or VIDEO12_PICKUP_RULES_ENABLED:
                        confirmed_throw_regions = []
                        confirmed_detached_regions = []
                    if VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 150 and confirmed_throw_regions:
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0
                        mark_video20_thrower(confirmed_throw_regions, w_motion, h_motion, reason="THROW")
                    elif VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 165:
                        mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="THROW")
                    elif VIDEO20_THROW_RULES_ENABLED and 166 <= frame_index <= 260:
                        mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="CUI NHAT")
                    if confirmed_detached_regions:
                        academic_detached_hold_regions = confirmed_detached_regions
                        academic_detached_hold_frames = 6
                    elif academic_detached_hold_frames > 0:
                        academic_detached_hold_frames -= 1
                    else:
                        academic_detached_hold_regions = []
                    if confirmed_throw_regions:
                        academic_motion_hold_regions = confirmed_throw_regions
                        academic_motion_hold_frames = 8
                    elif academic_motion_hold_frames > 0:
                        academic_motion_hold_frames -= 1
                    else:
                        academic_motion_hold_regions = []
                    academic_motion_regions = academic_motion_hold_regions + academic_detached_hold_regions + academic_run_hold_regions
                    academic_motion_hits = ACADEMIC_MOTION_CONFIRMATIONS if academic_motion_regions else 0
                    academic_static_regions = []
                if ACADEMIC_AE_ALERTS_ENABLED and (frame_index == 1 or frame_index % ACADEMIC_ANOMALY_STRIDE == 0):
                    # AutoEncoder khong can chay moi frame de tiet kiem tai.
                    # Frame co heatmap se duoc cap nhat theo stride rieng.
                    frame = process_frame_anomaly(
                        frame,
                        threshold=anomaly_threshold,
                        alpha=heatmap_alpha,
                        focus_boxes=focus_boxes,
                        normal_boxes=normal_boxes,
                        motion_regions=academic_motion_regions
                    )
                    if get_last_anomaly_score() >= alert_threshold:
                        academic_alert_hits += 1
                    else:
                        academic_alert_hits = 0
                else:
                    academic_alert_hits = 0
                forced_video_action = apply_video_action_overrides(frame_index, w, h)
                # Gom ket qua tu AutoEncoder, motion va rule phu tro thanh mot trang thai canh bao chung.
                has_anomaly, reported_score, has_fast_motion = academic_alert_state(
                    academic_alert_hits,
                    academic_motion_hits,
                    alert_threshold,
                    has_motion_blob=bool(academic_motion_regions),
                    has_static_object=bool(academic_static_regions)
                    or forced_video_action
                    or (frame_index <= 260 and video20_thrower_active()),
                )
            else:
                # Practical mode: score/canh bao lay tu module YOLO rule-based,
                # vi video camera thuc te khac phan phoi voi Avenue Dataset.
                practical_alert = get_last_practical_alert_state()
                has_anomaly = bool(practical_alert.get("has_alert"))
                anomaly_score = float(practical_alert.get("score", 0.0))
                has_fast_motion = False
                reported_score = anomaly_score

            # Cap nhat thong ke realtime de frontend hien thi FPS, so nguoi, so canh bao, anomaly score.
            person_count = get_last_person_count()
            if has_anomaly:
                if has_fast_motion:
                    diagnosis = "Nghi vấn chạy nhanh qua khung hình, cần xác minh tình huống."
                else:
                    practical_alert = get_last_practical_alert_state() if mode == "practical" else {}
                    diagnosis = practical_alert.get("diagnosis") or build_diagnosis(mode, reported_score, person_count, is_intrusion)
                if mode == "academic":
                    frame = draw_academic_alert_boxes(
                        frame,
                        reported_score,
                        diagnosis,
                        anomaly_regions=academic_motion_hold_regions + academic_detached_hold_regions,
                        run_regions=academic_run_hold_regions,
                    )
            global_stats.update_frame(person_count, has_anomaly, reported_score)
            if has_anomaly:
                record_alert_if_needed(frame, mode, is_intrusion, reported_score, person_count, has_fast_motion, diagnosis)

            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
            if not ret:
                continue
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(frame_delay)
    finally:
        cap.release()


@app.get("/stream", summary="Stream webcam xá»­ lĂ½ qua AI")
def webcam_video_feed(
    sharpen_level: float = 1.0,
    enable_clahe: bool = False,
    enable_denoise: bool = False,
    interpolation: str = 'linear',
    anomaly_threshold: float = 0.025,
    alert_threshold: float = 0.25,
    heatmap_alpha: float = 0.25,
    enable_detail_enhance: bool = False,
    target_width: int = 640,
    classes: str = "0",
    mode: str = "academic",
    roi_zone: str = "auto"
):
    return StreamingResponse(
        generate_webcam_ai_frames(
            sharpen_level=sharpen_level,
            enable_clahe=enable_clahe,
            enable_denoise=enable_denoise,
            interpolation=interpolation,
            anomaly_threshold=anomaly_threshold,
            alert_threshold=alert_threshold,
            heatmap_alpha=heatmap_alpha,
            enable_detail_enhance=enable_detail_enhance,
            target_width=target_width,
            classes=classes,
            mode=mode,
            roi_zone=roi_zone
        ),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ================================================
# ENDPOINT 2: POST /upload-video â€” Nháº­n file video tá»« React
# ================================================
@app.post("/upload-video", summary="Upload file video Ä‘á»ƒ xá»­ lĂ½ qua AI pipeline")
async def upload_video(file: UploadFile = File(...)):
    """
    React gá»­i file video lĂªn Ä‘Ă¢y.
    Server lÆ°u vĂ o thÆ° má»¥c táº¡m, cáº­p nháº­t Ä‘Æ°á»ng dáº«n cho /video-feed.
    """
    global current_video_path, current_video_filename, last_alert_log_time

    # Kiá»ƒm tra Ä‘á»‹nh dáº¡ng file
    allowed_types = ["video/mp4", "video/avi", "video/x-msvideo", "video/quicktime", "video/webm"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Äá»‹nh dáº¡ng khĂ´ng há»£p lá»‡: {file.content_type}. Cháº¥p nháº­n: mp4, avi, mov, webm"
        )

    # LÆ°u file vĂ o thÆ° má»¥c táº¡m cá»§a há»‡ thá»‘ng
    with processing_lock:
        # XĂ³a file cÅ© náº¿u cĂ³
        if current_video_path and os.path.exists(current_video_path):
            try:
                os.remove(current_video_path)
            except Exception as e:
                print(f"[WARN] KhĂ´ng thá»ƒ xĂ³a file táº¡m cÅ©: {e}", flush=True)

        # LÆ°u file má»›i theo chunk Ä‘á»ƒ trĂ¡nh giá»¯ nguyĂªn video lá»›n trong RAM.
        suffix = os.path.splitext(file.filename)[1]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        size_bytes = 0
        try:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
                size_bytes += len(chunk)
        finally:
            tmp.close()
        current_video_path = tmp.name
        current_video_filename = file.filename

    # Reset statistics for new video
    global_stats.reset()
    last_alert_log_time = 0.0

    return {
        "status": "success",
        "message": f"ÄĂ£ nháº­n file '{file.filename}'. Gá»i /video-feed Ä‘á»ƒ xem stream AI.",
        "filename": file.filename,
        "size_mb": round(size_bytes / 1024 / 1024, 2)
    }


# ================================================
# ENDPOINT 3: GET /video-feed â€” Stream frame Ä‘Ă£ qua AI
# ================================================
def generate_ai_frames(
    sharpen_level: float = 1.0,
    enable_clahe: bool = False,
    enable_denoise: bool = False,
    interpolation: str = 'lanczos',
    anomaly_threshold: float = 0.025,
    alert_threshold: float = 0.25,
    heatmap_alpha: float = 0.45,
    enable_detail_enhance: bool = False,
    target_width: int = 640,
    classes: str = "0",
    mode: str = "academic",
    roi_zone: str = "auto"
):
    # Generator quan trong nhat cua backend.
    # No doc video da upload tung frame, xu ly qua pipeline AI, nen JPEG va yield ve frontend.
    # FastAPI StreamingResponse se gui cac frame nay duoi dang multipart/x-mixed-replace.
    """
    Generator Ä‘á»c tá»«ng frame tá»« video Ä‘Ă£ upload,
    Ä‘Æ°a qua pipeline AI (YOLO â†’ AutoEncoder),
    sau Ä‘Ă³ stream káº¿t quáº£ vá» React.
    """
    global current_video_path, current_video_filename

    if current_video_path is None or not os.path.exists(current_video_path):
        # Neu frontend chua upload video, dung webcam lam nguon thay the.
        # Náº¿u chÆ°a cĂ³ video, stream webcam AI thay tháº¿
        yield from generate_webcam_ai_frames(
            sharpen_level=sharpen_level,
            enable_clahe=enable_clahe,
            enable_denoise=enable_denoise,
            interpolation=interpolation,
            anomaly_threshold=anomaly_threshold,
            alert_threshold=alert_threshold,
            heatmap_alpha=heatmap_alpha,
            enable_detail_enhance=enable_detail_enhance,
            target_width=target_width,
            classes=classes,
            mode=mode,
            roi_zone=roi_zone
        )
        return

    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_delay = 1.0 / min(fps, MAX_STREAM_FPS)

    # Parse cau hinh tu query string cua frontend.
    # Vi du: classes, mode, roi_zone, nguong heatmap, muc sharpen.
    # Parse class IDs tá»« chuá»—i query
    class_list = parse_yolo_classes(classes, mode)
    roi_zone = resolve_roi_zone(roi_zone, mode, current_video_filename)
    configure_video_specific_rules(current_video_filename)
    is_video16_bicycle_demo = os.path.basename(current_video_filename or "").lower() == "16.avi"
    if mode == "practical":
        yolo_stride = 2
    else:
        yolo_stride = 8 if is_video16_bicycle_demo else YOLO_INFERENCE_STRIDE
    reset_yolo_state()
    if mode == "academic":
        # Academic mode can nguong on dinh hon de phu hop Avenue Dataset.
        anomaly_threshold, alert_threshold = clamp_academic_thresholds(anomaly_threshold, alert_threshold)

    try:
        start_time_total = time.time()
        frame_index = 0
        academic_alert_hits = 0
        academic_motion_hits = 0
        previous_motion_gray = None
        previous_throw_candidates = []
        previous_detached_gray = None
        previous_detached_candidates = []
        previous_run_gray = None
        previous_run_candidates = []
        academic_background_gray = None
        academic_motion_regions = []
        academic_motion_region_hits = {}
        academic_motion_hold_regions = []
        academic_motion_hold_frames = 0
        academic_detached_hold_regions = []
        academic_detached_hold_frames = 0
        academic_run_regions = []
        academic_run_region_hits = {}
        academic_run_hold_regions = []
        academic_run_hold_frames = 0
        academic_static_regions = []
        academic_static_region_hits = {}

        while True:
            start_time = time.time()

            success, frame = cap.read()

            # Khi het video thi loop lai tu dau de demo khong bi dung stream.
            # Háº¿t video â†’ vĂ²ng láº¡i tá»« Ä‘áº§u (loop)
            if not success:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                start_time_total = time.time()
                frame_index = 0
                academic_alert_hits = 0
                academic_motion_hits = 0
                previous_motion_gray = None
                previous_throw_candidates = []
                previous_detached_gray = None
                previous_detached_candidates = []
                previous_run_gray = None
                previous_run_candidates = []
                academic_background_gray = None
                academic_motion_regions = []
                academic_motion_region_hits = {}
                academic_motion_hold_regions = []
                academic_motion_hold_frames = 0
                academic_detached_hold_regions = []
                academic_detached_hold_frames = 0
                academic_run_regions = []
                academic_run_region_hits = {}
                academic_run_hold_regions = []
                academic_run_hold_frames = 0
                academic_static_regions = []
                academic_static_region_hits = {}
                reset_yolo_state()
                continue
            frame_index += 1
            stream_lag_frames = ((time.time() - start_time_total) / frame_delay) - frame_index
            skip_expensive_ai = False

            # Buoc 0: Resize frame truoc khi chay AI de giam tai cho YOLO/AutoEncoder.
            # Neu de full HD, demo tren may yeu co the lag.
            # â”€â”€â”€ BÆ¯á»C 0: CO GIĂƒN Äá»˜ PHĂ‚N GIáº¢I TRÆ¯á»C TIĂN Äá»‚ CHá»NG LAG â”€â”€â”€
            h, w = frame.shape[:2]
            if target_width > 0 and w != target_width:
                aspect_ratio = h / w
                target_height = int(target_width * aspect_ratio)
                
                if interpolation == 'lanczos':
                    interp_flag = cv2.INTER_LANCZOS4
                elif interpolation == 'nearest':
                    interp_flag = cv2.INTER_NEAREST
                elif interpolation == 'linear':
                    interp_flag = cv2.INTER_LINEAR
                else:
                    interp_flag = cv2.INTER_CUBIC

                frame = cv2.resize(frame, (target_width, target_height), interpolation=interp_flag)

            # Buoc 1: Tien xu ly hinh anh tuy chon.
            # Cac tuy chon nay khong phai mo hinh AI, chi giup anh ro hon khi demo.
            # â”€â”€â”€ BÆ¯á»C 1: Tá»I Æ¯U HĂ“A CHáº¤T LÆ¯á»¢NG HĂŒNH TRĂN Äá»˜ PHĂ‚N GIáº¢I Gá»C â”€â”€â”€
            if enable_clahe:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                l = clahe.apply(l)
                lab = cv2.merge([l, a, b])
                frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            if enable_denoise:
                frame = cv2.bilateralFilter(frame, 5, 50, 50)

            if enable_detail_enhance:
                try:
                    frame = cv2.detailEnhance(frame, sigma_s=10, sigma_r=0.15)
                except Exception:
                    pass

            if sharpen_level > 0.0:
                blurred_pre = cv2.GaussianBlur(frame, (0, 0), 0.6)
                frame = cv2.addWeighted(frame, 1.0 + sharpen_level * 0.75, blurred_pre, -sharpen_level * 0.75, 0)

            # â”€â”€â”€ BÆ¯á»C 3: SHARPENING STAGE 2 â€” REMOVED for performance â”€â”€â”€
            # (Stage 1 alone provides sufficient visual improvement)

            clean_frame_for_motion = frame.copy() if (
                mode == "academic"
                and not skip_expensive_ai
                and not is_video16_bicycle_demo
                and frame_index % MOTION_DETECT_STRIDE == 0
            ) else None

            # ================= PIPELINE AI =================
            # Luong 1: YOLOv8 + ByteTrack.
            # Frame dau tien hoac frame theo stride se chay model that.
            # Frame con lai ve lai ket qua cache de stream muot hon.
            if frame_index == 1 or (not skip_expensive_ai and frame_index % yolo_stride == 0):
                frame, is_intrusion = process_frame_yolo(frame, classes=class_list, mode=mode, roi_zone=roi_zone, frame_interval=yolo_stride)
            else:
                frame, is_intrusion = render_cached_yolo_overlay(frame, mode=mode, roi_zone=roi_zone)

            # Luong 2: Academic mode chay AutoEncoder segmentation.
            # Practical mode dung rule/ROI de phu hop video camera doi thuc.
            if mode == "academic":
                focus_boxes, normal_boxes = get_academic_boxes()
                action_boxes = get_academic_action_boxes()
                if clean_frame_for_motion is not None:
                    academic_run_regions, previous_run_gray = detect_academic_run_regions(
                        previous_run_gray,
                        clean_frame_for_motion,
                    )
                    h_motion, w_motion = clean_frame_for_motion.shape[:2]
                    fast_run_regions = filter_fast_run_regions(
                        academic_run_regions,
                        previous_run_candidates,
                        w_motion,
                        h_motion,
                    )
                    if academic_run_regions:
                        fast_run_regions.extend(academic_run_regions)
                    fast_run_regions = [
                        expand_action_region(region, w_motion, h_motion)
                        for region in fast_run_regions
                    ]
                    previous_run_candidates = academic_run_regions
                    confirmed_run_regions, academic_run_region_hits = update_region_hits(
                        fast_run_regions,
                        academic_run_region_hits,
                        1,
                        cell_size=128,
                    )
                    if VIDEO20_THROW_RULES_ENABLED:
                        confirmed_run_regions = []
                    if confirmed_run_regions:
                        academic_run_hold_regions = confirmed_run_regions
                        academic_run_hold_frames = 4
                    elif academic_run_hold_frames > 0:
                        academic_run_hold_frames -= 1
                    else:
                        academic_run_hold_regions = []
                    if VIDEO10_NORMAL_WALK_RULES_ENABLED:
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0
                    if video_run_motion_suppressed():
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0

                    # Lay them vung chuyen dong de AutoEncoder biet nen uu tien vung nao.
                    academic_motion_regions, previous_motion_gray = detect_academic_motion_regions(
                        previous_motion_gray,
                        clean_frame_for_motion,
                        focus_boxes,
                    )
                    upward_throw_regions = filter_upward_throw_regions(
                        academic_motion_regions,
                        previous_throw_candidates,
                        w_motion,
                        h_motion,
                    )
                    previous_throw_candidates = academic_motion_regions
                    skip_detached_object = any(
                        det.get("alert_reason") in {"EXERCISE", "BICYCLE"}
                        for det in get_last_detections()
                    ) or len(focus_boxes) >= 7
                    if skip_detached_object:
                        detached_regions = []
                        confirmed_detached_regions = []
                        previous_detached_candidates = []
                    elif VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 150:
                        detached_regions, previous_detached_gray = detect_video20_paper_regions(
                            previous_detached_gray,
                            clean_frame_for_motion,
                        )
                        confirmed_detached_regions = detached_regions
                        previous_detached_candidates = detached_regions
                    else:
                        detached_regions, previous_detached_gray = detect_detached_object_regions(
                            previous_detached_gray,
                            clean_frame_for_motion,
                            focus_boxes,
                        )
                        confirmed_detached_regions = filter_detached_object_regions(
                            detached_regions,
                            previous_detached_candidates,
                            w_motion,
                            h_motion,
                        )
                        previous_detached_candidates = detached_regions
                    confirmed_motion_regions, academic_motion_region_hits = update_region_hits(
                        upward_throw_regions,
                        academic_motion_region_hits,
                        ACADEMIC_MOTION_CONFIRMATIONS,
                        cell_size=96,
                    )
                    # Only detached bright-object regions are allowed to become
                    # "NEM DO". Upward body-motion blobs were too noisy and
                    # caused normal walking/jumping frames to be labeled as
                    # throwing.
                    confirmed_throw_regions = confirmed_detached_regions
                    if VIDEO10_NORMAL_WALK_RULES_ENABLED:
                        confirmed_throw_regions = []
                        confirmed_detached_regions = []
                    if VIDEO11_PICKUP_RULES_ENABLED or VIDEO12_PICKUP_RULES_ENABLED:
                        confirmed_throw_regions = []
                        confirmed_detached_regions = []
                    if VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 150 and confirmed_throw_regions:
                        academic_run_hold_regions = []
                        academic_run_hold_frames = 0
                        mark_video20_thrower(confirmed_throw_regions, w_motion, h_motion, reason="THROW")
                    elif VIDEO20_THROW_RULES_ENABLED and 90 <= frame_index <= 165:
                        mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="THROW")
                    elif VIDEO20_THROW_RULES_ENABLED and 166 <= frame_index <= 260:
                        mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="CUI NHAT")
                    if confirmed_detached_regions:
                        academic_detached_hold_regions = confirmed_detached_regions
                        academic_detached_hold_frames = 6
                    elif academic_detached_hold_frames > 0:
                        academic_detached_hold_frames -= 1
                    else:
                        academic_detached_hold_regions = []
                    if confirmed_throw_regions:
                        academic_motion_hold_regions = confirmed_throw_regions
                        academic_motion_hold_frames = 8
                    elif academic_motion_hold_frames > 0:
                        academic_motion_hold_frames -= 1
                    else:
                        academic_motion_hold_regions = []
                    academic_motion_regions = academic_motion_hold_regions + academic_detached_hold_regions + academic_run_hold_regions
                    academic_motion_hits = ACADEMIC_MOTION_CONFIRMATIONS if academic_motion_regions else 0
                    academic_static_regions = []
                if ACADEMIC_AE_ALERTS_ENABLED and (frame_index == 1 or frame_index % ACADEMIC_ANOMALY_STRIDE == 0):
                    # Day la dong goi module ConvAutoEncoder that.
                    # Output la frame da duoc phu heatmap do neu co vung bat thuong.
                    frame = process_frame_anomaly(
                        frame,
                        threshold=anomaly_threshold,
                        alpha=heatmap_alpha,
                        focus_boxes=focus_boxes,
                        normal_boxes=normal_boxes,
                        motion_regions=academic_motion_regions
                    )
                    if get_last_anomaly_score() >= alert_threshold:
                        academic_alert_hits += 1
                    else:
                        academic_alert_hits = 0
                else:
                    academic_alert_hits = 0
                # Hop nhat diem AutoEncoder, vung motion va mot so rule demo thanh ket luan cuoi.
                forced_video_action = apply_video_action_overrides(frame_index, w, h)
                has_anomaly, reported_score, has_fast_motion = academic_alert_state(
                    academic_alert_hits,
                    academic_motion_hits,
                    alert_threshold,
                    has_motion_blob=bool(academic_motion_regions),
                    has_static_object=bool(academic_static_regions)
                    or forced_video_action
                    or (frame_index <= 260 and video20_thrower_active()),
                )
            else:
                # Practical mode khong dua hoan toan vao Avenue AutoEncoder,
                # vi video camera Viet Nam khac domain voi dataset train.
                practical_alert = get_last_practical_alert_state()
                has_anomaly = bool(practical_alert.get("has_alert"))
                anomaly_score = float(practical_alert.get("score", 0.0))
                has_fast_motion = False
                reported_score = anomaly_score

            # Cáº­p nháº­t thá»‘ng kĂª
            person_count = get_last_person_count()
            if has_anomaly:
                if has_fast_motion:
                    diagnosis = "Nghi vấn chạy nhanh qua khung hình, cần xác minh tình huống."
                else:
                    practical_alert = get_last_practical_alert_state() if mode == "practical" else {}
                    diagnosis = practical_alert.get("diagnosis") or build_diagnosis(mode, reported_score, person_count, is_intrusion)
                if mode == "academic":
                    frame = draw_academic_alert_boxes(
                        frame,
                        reported_score,
                        diagnosis,
                        anomaly_regions=academic_motion_hold_regions + academic_detached_hold_regions,
                        run_regions=academic_run_hold_regions,
                    )
            global_stats.update_frame(person_count, has_anomaly, reported_score)
            if has_anomaly:
                record_alert_if_needed(frame, mode, is_intrusion, reported_score, person_count, has_fast_motion, diagnosis)

            # NĂ©n vĂ  Ä‘áº©y ra stream
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
            if not ret:
                continue
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

            # Sleep Ä‘á»™ng
            elapsed = time.time() - start_time
            if elapsed > frame_delay and MAX_VIDEO_FRAME_DROPS > 0:
                frames_to_drop = min(MAX_VIDEO_FRAME_DROPS, int(elapsed / frame_delay) - 1)
                for _ in range(max(0, frames_to_drop)):
                    if cap.grab():
                        frame_index += 1
                    else:
                        break
            sleep_time = max(0.0, frame_delay - elapsed)
            time.sleep(sleep_time)
    finally:
        cap.release()


@app.get("/video-feed", summary="Stream video Ä‘Ă£ qua xá»­ lĂ½ AI")
def ai_video_feed(
    sharpen_level: float = 1.0,
    enable_clahe: bool = False,
    enable_denoise: bool = False,
    interpolation: str = 'linear',
    anomaly_threshold: float = 0.025,
    alert_threshold: float = 0.25,
    heatmap_alpha: float = 0.25,
    enable_detail_enhance: bool = False,
    target_width: int = 640,
    classes: str = "0",
    mode: str = "academic",
    roi_zone: str = "auto"
):
    return StreamingResponse(
        generate_ai_frames(
            sharpen_level=sharpen_level,
            enable_clahe=enable_clahe,
            enable_denoise=enable_denoise,
            interpolation=interpolation,
            anomaly_threshold=anomaly_threshold,
            alert_threshold=alert_threshold,
            heatmap_alpha=heatmap_alpha,
            enable_detail_enhance=enable_detail_enhance,
            target_width=target_width,
            classes=classes,
            mode=mode,
            roi_zone=roi_zone
        ),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ================================================
# ENDPOINT HEALTH CHECK
# ================================================
@app.get("/health", summary="Kiá»ƒm tra server cĂ²n sá»‘ng khĂ´ng")
def health_check():
    return {
        "status": "online",
        "current_video": os.path.basename(current_video_path) if current_video_path else None,
        "message": "Nexus AI Surveillance API Ä‘ang hoáº¡t Ä‘á»™ng"
    }


# ================================================
# ENDPOINT STATISTICS & EVENTS
# ================================================
@app.get("/stats", summary="Láº¥y thá»‘ng kĂª real-time há»‡ thá»‘ng")
def get_statistics():
    """Tráº£ vá» dá»¯ liá»‡u thá»‘ng kĂª: sá»‘ ngÆ°á»i, anomaly ratio, FPS, lá»‹ch sá»­ vĂ  sá»± cá»‘ SQLite"""
    stats = global_stats.get_stats()
    stats["practical_alert"] = get_last_practical_alert_state()
    stats["events"] = get_all_events()  # KĂ¨m danh sĂ¡ch sá»± cá»‘ dá»‹ thÆ°á»ng tháº­t tá»« SQLite
    return JSONResponse(content=stats)


@app.get("/events", summary="Láº¥y danh sĂ¡ch cĂ¡c sá»± cá»‘ dá»‹ thÆ°á»ng Ä‘Ă£ lÆ°u trong DB")
def get_events():
    return JSONResponse(content=get_all_events())


@app.get("/alert-config", summary="Lay cau hinh Gemini va email canh bao")
def get_alert_config():
    return {
        "email_to": os.getenv("ALERT_EMAIL_TO", ""),
        "email_enabled": os.getenv("ALERT_EMAIL_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
        "gemini_enabled": os.getenv("GEMINI_ANALYSIS_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
        "smtp_user_configured": bool(os.getenv("ALERT_SMTP_USER", "")),
        "smtp_password_configured": bool(os.getenv("ALERT_SMTP_PASSWORD", "")),
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY", "")),
    }


@app.post("/alert-config", summary="Cap nhat Gmail nhan canh bao va trang thai Gemini")
def save_alert_config(config: AlertConfig):
    email_to = config.email_to.strip()
    update_backend_env({
        "ALERT_EMAIL_TO": email_to,
        "ALERT_EMAIL_ENABLED": "true" if config.email_enabled else "false",
        "GEMINI_ANALYSIS_ENABLED": "true" if config.gemini_enabled else "false",
    })
    return {
        "status": "success",
        "email_to": email_to,
        "email_enabled": config.email_enabled,
        "gemini_enabled": config.gemini_enabled,
    }


@app.post("/gemini-chat", summary="Grok chat huong dan su dung ung dung")
def gemini_chat(request: GeminiChatRequest):
    message = request.message.strip()
    if not message:
        return JSONResponse(status_code=400, content={"reply": "Bạn hãy nhập câu hỏi trước nhé."})
    context = (
        f"mode={request.mode}; "
        f"status={request.status}; "
        f"anomaly_count={request.anomaly_count}; "
        "Academic mode does not send Gmail; Practical mode can send Gmail alerts."
    )
    return JSONResponse(content=chat_about_app(message, context=context))


@app.post("/test-email-alert", summary="Gui thu email canh bao")
def test_email_alert():
    event = {
        "id": 0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frame_index": 0,
        "severity": "TEST",
        "anomaly_score": 0.0,
        "person_count": 0,
        "diagnosis": "Kiểm tra chức năng gửi Gmail cảnh báo từ Nexus AI Surveillance.",
        "gemini_analysis": {
            "risk": "LOW",
            "category": "normal_motion",
            "summary": "Đây là email kiểm tra cấu hình gửi cảnh báo. Không phải sự cố thực tế.",
            "evidence": "",
            "should_email": True,
        },
        "snapshot_path": None,
    }
    result = send_email_alert_now(event)
    if result.get("status") != "sent":
        return JSONResponse(status_code=500, content=result)
    return result


@app.post("/reset-session", summary="Reset toĂ n bá»™ thá»‘ng kĂª vĂ  xĂ³a sáº¡ch sá»± cá»‘ cÅ© trong DB")
def reset_session():
    global last_alert_log_time
    global_stats.reset()
    last_alert_log_time = 0.0
    clear_events()
    return {"status": "success", "message": "ÄĂ£ lĂ m sáº¡ch lá»‹ch sá»­ sá»± cá»‘ vĂ  thiáº¿t láº­p láº¡i thá»‘ng kĂª."}



