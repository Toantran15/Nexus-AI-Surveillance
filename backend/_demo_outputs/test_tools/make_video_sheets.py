import argparse
from pathlib import Path

import cv2
import numpy as np


def make_sheet(video_path: Path, out_path: Path, cols: int = 5, samples: int = 20, width: int = 224):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return False

    indices = np.linspace(0, max(0, total - 1), samples, dtype=int)
    thumbs = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        thumb_h = int(width * h / w)
        frame = cv2.resize(frame, (width, thumb_h), interpolation=cv2.INTER_AREA)
        cv2.putText(frame, f"f{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        thumbs.append(frame)

    cap.release()
    if not thumbs:
        return False

    rows = int(np.ceil(len(thumbs) / cols))
    thumb_h = thumbs[0].shape[0]
    sheet = np.zeros((rows * thumb_h, cols * width, 3), dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r = i // cols
        c = i % cols
        sheet[r * thumb_h:(r + 1) * thumb_h, c * width:(c + 1) * width] = thumb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_path), sheet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="../testing_videos")
    parser.add_argument("--out", default="scan_reports_full/sheets")
    parser.add_argument("--names", nargs="*", default=[])
    args = parser.parse_args()

    root = (Path(__file__).resolve().parent / args.videos).resolve()
    out_dir = (Path(__file__).resolve().parent / args.out).resolve()
    names = args.names or [p.name for p in sorted(root.glob("*.avi"))]
    for name in names:
        video_path = root / name
        out_path = out_dir / f"{video_path.stem}_sheet.jpg"
        ok = make_sheet(video_path, out_path)
        print(f"{name}: {'OK' if ok else 'FAIL'} -> {out_path}")


if __name__ == "__main__":
    main()
