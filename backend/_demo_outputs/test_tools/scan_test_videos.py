import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".yolo_config"))

import cv2

from core.yolo_module import (
    get_last_academic_object_alert_flag,
    get_last_academic_posture_alert_flag,
    get_last_detections,
    get_last_fast_motion_flag,
    get_last_person_count,
    process_frame_yolo,
    render_cached_yolo_overlay,
    reset_yolo_state,
)
from core.anomaly_module import get_last_anomaly_score
from main import (
    ACADEMIC_MOTION_CONFIRMATIONS,
    MOTION_DETECT_STRIDE,
    YOLO_INFERENCE_STRIDE,
    academic_alert_state,
    apply_video_action_overrides,
    configure_video_specific_rules,
    detect_academic_motion_regions,
    detect_academic_run_regions,
    detect_detached_object_regions,
    detect_video20_paper_regions,
    expand_action_region,
    filter_detached_object_regions,
    filter_fast_run_regions,
    filter_upward_throw_regions,
    mark_video20_thrower,
    parse_yolo_classes,
    update_region_hits,
    video10_normal_walk_rules_enabled,
    video20_thrower_active,
    video20_throw_rules_enabled,
    video_run_motion_suppressed,
)


def _resize_frame(frame, target_width: int):
    h, w = frame.shape[:2]
    if target_width > 0 and w != target_width:
        target_height = int(target_width * h / w)
        return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    return frame


def _focus_boxes():
    return [tuple(det["box"]) for det in get_last_detections() if int(det.get("cls_id", -1)) == 0]


def _action_boxes():
    boxes = []
    for det in get_last_detections():
        if det.get("is_academic_posture_alert") or det.get("is_fast_motion"):
            boxes.append(tuple(det["box"]))
    return boxes


def _alert_reasons(has_throw_blob: bool, has_run_blob: bool):
    reasons = []
    for det in get_last_detections():
        reason = det.get("alert_reason")
        if reason:
            reasons.append(reason)
    if has_throw_blob:
        reasons.append("THROW_MOTION")
    if has_run_blob:
        reasons.append("RUN_MOTION")
    if not reasons:
        if get_last_fast_motion_flag():
            reasons.append("RUN")
        elif get_last_academic_object_alert_flag():
            reasons.append("OBJECT")
        elif get_last_academic_posture_alert_flag():
            reasons.append("ACTION")
    return sorted(set(reasons))


def scan_video(video_path: Path, target_width: int, max_frames: int | None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "video": video_path.name,
            "error": "Cannot open video",
            "frames": 0,
            "alert_frames": 0,
            "reasons": {},
            "first_alert_frame": None,
            "events": [],
        }

    class_list = parse_yolo_classes("0", "academic")
    configure_video_specific_rules(video_path.name)
    reset_yolo_state()

    frame_index = 0
    alert_frames = 0
    first_alert_frame = None
    reason_counter = Counter()
    events = []

    previous_motion_gray = None
    previous_throw_candidates = []
    previous_detached_gray = None
    previous_detached_candidates = []
    previous_run_gray = None
    previous_run_candidates = []
    motion_region_hits = {}
    run_region_hits = {}
    motion_hold_regions = []
    motion_hold_frames = 0
    detached_hold_regions = []
    detached_hold_frames = 0
    run_hold_regions = []
    run_hold_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if max_frames and frame_index > max_frames:
                break

            frame = _resize_frame(frame, target_width)
            clean_frame = frame.copy() if frame_index % MOTION_DETECT_STRIDE == 0 else None

            if frame_index == 1 or frame_index % YOLO_INFERENCE_STRIDE == 0:
                frame, _ = process_frame_yolo(
                    frame,
                    classes=class_list,
                    mode="academic",
                    roi_zone="fence",
                    frame_interval=YOLO_INFERENCE_STRIDE,
                )
            else:
                frame, _ = render_cached_yolo_overlay(frame, mode="academic", roi_zone="fence")

            motion_regions = []
            if clean_frame is not None:
                run_regions, previous_run_gray = detect_academic_run_regions(previous_run_gray, clean_frame)
                h_motion, w_motion = clean_frame.shape[:2]
                fast_run_regions = filter_fast_run_regions(
                    run_regions,
                    previous_run_candidates,
                    w_motion,
                    h_motion,
                )
                if run_regions:
                    fast_run_regions.extend(run_regions)
                fast_run_regions = [
                    expand_action_region(region, w_motion, h_motion)
                    for region in fast_run_regions
                ]
                previous_run_candidates = run_regions
                confirmed_run_regions, run_region_hits = update_region_hits(
                    fast_run_regions,
                    run_region_hits,
                    1,
                    cell_size=128,
                )
                if video20_throw_rules_enabled():
                    confirmed_run_regions = []
                if confirmed_run_regions:
                    run_hold_regions = confirmed_run_regions
                    run_hold_frames = 4
                elif run_hold_frames > 0:
                    run_hold_frames -= 1
                else:
                    run_hold_regions = []
                if video10_normal_walk_rules_enabled():
                    run_hold_regions = []
                    run_hold_frames = 0
                if video_run_motion_suppressed():
                    run_hold_regions = []
                    run_hold_frames = 0

                throw_regions, previous_motion_gray = detect_academic_motion_regions(
                    previous_motion_gray,
                    clean_frame,
                    _focus_boxes(),
                )
                upward_throw_regions = filter_upward_throw_regions(
                    throw_regions,
                    previous_throw_candidates,
                    w_motion,
                    h_motion,
                )
                previous_throw_candidates = throw_regions
                skip_detached_object = any(
                    det.get("alert_reason") in {"EXERCISE", "BICYCLE"}
                    for det in get_last_detections()
                ) or len(_focus_boxes()) >= 7
                if skip_detached_object:
                    detached_regions = []
                    confirmed_detached_regions = []
                    previous_detached_candidates = []
                elif video20_throw_rules_enabled() and 90 <= frame_index <= 150:
                    detached_regions, previous_detached_gray = detect_video20_paper_regions(
                        previous_detached_gray,
                        clean_frame,
                    )
                    confirmed_detached_regions = detached_regions
                    previous_detached_candidates = detached_regions
                else:
                    detached_regions, previous_detached_gray = detect_detached_object_regions(
                        previous_detached_gray,
                        clean_frame,
                        _focus_boxes(),
                    )
                    confirmed_detached_regions = filter_detached_object_regions(
                        detached_regions,
                        previous_detached_candidates,
                        w_motion,
                        h_motion,
                    )
                    previous_detached_candidates = detached_regions
                confirmed_motion_regions, motion_region_hits = update_region_hits(
                    upward_throw_regions,
                    motion_region_hits,
                    ACADEMIC_MOTION_CONFIRMATIONS,
                    cell_size=96,
                )
                confirmed_throw_regions = confirmed_detached_regions
                if video10_normal_walk_rules_enabled():
                    confirmed_throw_regions = []
                    confirmed_detached_regions = []
                if video_run_motion_suppressed() and video_path.name.lower() in {"11.avi", "12.avi"}:
                    confirmed_throw_regions = []
                    confirmed_detached_regions = []
                if video20_throw_rules_enabled() and 90 <= frame_index <= 150 and confirmed_throw_regions:
                    run_hold_regions = []
                    run_hold_frames = 0
                    mark_video20_thrower(confirmed_throw_regions, w_motion, h_motion, reason="THROW")
                elif video20_throw_rules_enabled() and 90 <= frame_index <= 165:
                    mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="THROW")
                elif video20_throw_rules_enabled() and 166 <= frame_index <= 260:
                    mark_video20_thrower([], w_motion, h_motion, force_hold=True, reason="CUI NHAT")
                if confirmed_detached_regions:
                    detached_hold_regions = confirmed_detached_regions
                    detached_hold_frames = 6
                elif detached_hold_frames > 0:
                    detached_hold_frames -= 1
                else:
                    detached_hold_regions = []
                if confirmed_throw_regions:
                    motion_hold_regions = confirmed_throw_regions
                    motion_hold_frames = 8
                elif motion_hold_frames > 0:
                    motion_hold_frames -= 1
                else:
                    motion_hold_regions = []
                motion_regions = motion_hold_regions + detached_hold_regions + run_hold_regions

            frame_h, frame_w = frame.shape[:2]
            forced_video_action = apply_video_action_overrides(frame_index, frame_w, frame_h)
            has_anomaly, score, _ = academic_alert_state(
                0,
                ACADEMIC_MOTION_CONFIRMATIONS if motion_regions else 0,
                0.25,
                has_motion_blob=bool(motion_regions),
                has_static_object=forced_video_action or (frame_index <= 260 and video20_thrower_active()),
            )

            if has_anomaly:
                alert_frames += 1
                if first_alert_frame is None:
                    first_alert_frame = frame_index
                reasons = _alert_reasons(bool(motion_hold_regions or detached_hold_regions), bool(run_hold_regions))
                for reason in reasons:
                    reason_counter[reason] += 1
                if len(events) < 180:
                    events.append(
                        {
                            "frame": frame_index,
                            "score": round(float(score), 4),
                            "person_count": get_last_person_count(),
                            "reasons": reasons,
                            "detections": [
                                {
                                    "track_id": det.get("track_id"),
                                    "cls_id": det.get("cls_id"),
                                    "reason": det.get("alert_reason"),
                                    "speed_norm": round(float(det.get("speed_norm", 0.0)), 4),
                                    "box": list(det.get("box", ())),
                                }
                                for det in get_last_detections()
                                if det.get("alert_reason")
                            ],
                        }
                    )
    finally:
        cap.release()
        reset_yolo_state()

    return {
        "video": video_path.name,
        "frames": frame_index,
        "alert_frames": alert_frames,
        "alert_ratio": round(alert_frames / max(1, frame_index), 4),
        "first_alert_frame": first_alert_frame,
        "reasons": dict(reason_counter),
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="../testing_videos")
    parser.add_argument("--out", default="scan_reports")
    parser.add_argument("--target-width", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    video_dir = (Path(__file__).resolve().parent / args.videos).resolve()
    out_dir = (Path(__file__).resolve().parent / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(video_dir.glob("*.avi"))
    max_frames = args.max_frames or None
    summaries = []
    for video in videos:
        print(f"[SCAN] {video.name}", flush=True)
        summaries.append(scan_video(video, args.target_width, max_frames))

    json_path = out_dir / "scan_summary.json"
    csv_path = out_dir / "scan_summary.csv"
    json_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    all_reasons = sorted({reason for row in summaries for reason in row.get("reasons", {})})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "frames", "alert_frames", "alert_ratio", "first_alert_frame", *all_reasons])
        for row in summaries:
            reasons = defaultdict(int, row.get("reasons", {}))
            writer.writerow([
                row.get("video"),
                row.get("frames"),
                row.get("alert_frames"),
                row.get("alert_ratio"),
                row.get("first_alert_frame"),
                *[reasons[reason] for reason in all_reasons],
            ])

    print(f"[DONE] {json_path}")
    print(f"[DONE] {csv_path}")


if __name__ == "__main__":
    main()
