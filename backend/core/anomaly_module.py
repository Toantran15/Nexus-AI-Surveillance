"""
GHI CHU THUYET TRINH:
- File nay la module AI thu hai cua do an.
- Nhiem vu chinh: phan vung vung bat thuong bang ConvAutoEncoder.
- Frame duoc dua ve grayscale 256x256, cho qua AutoEncoder de tai tao lai anh.
- He thong lay anh goc tru anh tai tao de tao error map; vung loi cao se duoc ve thanh heatmap.
- Khi bao cao, noi ngan gon: "AutoEncoder hoc canh binh thuong, cai gi la/bat thuong thi tai tao kem nen sai so cao".

Module: anomaly_module.py
Nhiệm vụ: Xử lý Luồng 2 — Phân vùng hành vi bất thường bằng ConvAutoEncoder.
Vẽ heatmap màu ĐỎ lên vùng có sai số tái tạo vượt ngưỡng.

Nguyên lý:
  1. AutoEncoder chỉ được train trên cảnh bình thường (người đi bộ).
  2. Khi gặp hành vi lạ (chạy, ném đồ), nó tái tạo kém → sai số lớn.
  3. Chỗ nào sai số > THRESHOLD → tô màu đỏ.

TRẠNG THÁI:
  - Có 'models/autoencoder.pth' → chạy AI thật
  - Chưa có → hiện watermark skeleton
"""

import cv2
import numpy as np
import os

# ─── Config ─────────────────────────────────────────────────────────────────
IMG_SIZE          = (256, 256)   # Kích thước input của model
ANOMALY_THRESHOLD = 0.021173     # Ngưỡng sai số vàng vừa được huấn luyện từ Colab
HEATMAP_ALPHA     = 0.45         # Độ trong suốt của lớp heatmap đỏ

# ─── Thử load model nếu có ──────────────────────────────────────────────────
_ae_model  = None
_device    = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'autoencoder.pth')

try:
    import torch
    import torch.nn as nn

    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ──────────────────────────────────────────────────────────────────────
    # Kiến trúc ConvAutoEncoder
    # QUAN TRỌNG: Kiến trúc phải GIỐNG HỆT lúc train trên Google Colab!
    # ──────────────────────────────────────────────────────────────────────
    class ConvAutoEncoder(nn.Module):
        """
        Mạng AutoEncoder tích chập đơn giản.
        Input/Output: (1, 1, 256, 256) — ảnh grayscale đã normalize.
        """
        def __init__(self):
            super().__init__()

            # Encoder: nén ảnh xuống
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, 3, stride=2, padding=1),   # → (32, 128, 128)
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),  # → (64, 64, 64)
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), # → (128, 32, 32)
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1),# → (256, 16, 16)
                nn.ReLU(inplace=True),
            )

            # Decoder: tái tạo lại ảnh từ biểu diễn nén
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), # → (128, 32, 32)
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # → (64, 64, 64)
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),   # → (32, 128, 128)
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),    # → (1, 256, 256)
                nn.Sigmoid(),  # Output trong [0, 1]
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

    # Tải trọng số nếu file model tồn tại
    if os.path.exists(MODEL_PATH):
        _ae_model = ConvAutoEncoder().to(_device)
        _ae_model.load_state_dict(
            torch.load(MODEL_PATH, map_location=_device, weights_only=True)
        )
        _ae_model.eval()
        print(f"[ANOMALY] OK - AutoEncoder loaded: {MODEL_PATH} (device={_device})", flush=True)
    else:
        print(f"[ANOMALY] WARNING - No model at: {MODEL_PATH}", flush=True)
        print("[ANOMALY]   -> Train model on Google Colab then place autoencoder.pth in backend/models/", flush=True)

except ImportError:
    print("[ANOMALY] WARNING - 'torch' not installed.", flush=True)
    print("[ANOMALY]   -> Run: pip install torch torchvision", flush=True)


# ─── Tracking statistics ────────────────────────────────────────────────────
_last_has_anomaly = False
_last_anomaly_score = 0.0
_last_anomaly_regions = []


def _build_focus_mask_256(focus_boxes_256: list[tuple[int, int, int, int]] | None) -> np.ndarray | None:
    """
    Tạo mask ưu tiên ở độ phân giải 256x256.

    focus_boxes là các vùng người/hành động do YOLO hoặc motion detection gợi ý.
    AutoEncoder vẫn tính lỗi toàn ảnh, nhưng mask này giúp heatmap tập trung hơn vào vùng có đối tượng.
    """
    if not focus_boxes_256:
        return None

    mask = np.zeros((256, 256), dtype=np.float32)
    for x1, y1, x2, y2 in focus_boxes_256:
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(bw * 0.45)
        pad_y = int(bh * 0.35)
        xx1 = max(0, x1 - pad_x)
        yy1 = max(0, y1 - pad_y)
        xx2 = min(256, x2 + pad_x)
        yy2 = min(256, y2 + pad_y)
        mask[yy1:yy2, xx1:xx2] = 1.0

    return cv2.GaussianBlur(mask, (15, 15), 0)


def get_last_anomaly_flag() -> bool:
    """Lấy flag anomaly từ frame cuối cùng"""
    return _last_has_anomaly


def get_last_anomaly_score() -> float:
    """Lấy điểm số dị thường của frame cuối cùng (0.0 đến 1.0)"""
    return _last_anomaly_score

    return _last_anomaly_score

def get_last_anomaly_regions() -> list[tuple[int, int, int, int]]:
    return list(_last_anomaly_regions)

def _boxes_overlap_with_margin(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    margin: int = 15
) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    
    # Expand bx with margin
    bx1 = max(0, bx1 - margin)
    by1 = max(0, by1 - margin)
    bx2 = bx2 + margin
    by2 = by2 + margin
    
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return ix2 > ix1 and iy2 > iy1

def _select_anomalous_focus_boxes(
    error_map: np.ndarray,
    focus_boxes: list[tuple[int, int, int, int]] | None,
) -> list[tuple[int, int, int, int]]:
    """
    Chọn các box thật sự bất thường dựa trên error_map.

    Không phải box nào YOLO thấy cũng bất thường; hàm này chỉ giữ box có nhiều pixel lỗi
    hoặc có đỉnh lỗi lớn để giảm báo động giả ở người đi bộ bình thường.
    """
    if not focus_boxes:
        return []

    h, w = error_map.shape[:2]
    anomalous_boxes = []
    for x1, y1, x2, y2 in focus_boxes:
        xx1 = max(0, x1)
        yy1 = max(0, y1)
        xx2 = min(w, x2)
        yy2 = min(h, y2)
        if xx2 <= xx1 or yy2 <= yy1:
            continue

        box_error = error_map[yy1:yy2, xx1:xx2]
        active_ratio = float((box_error > 0.20).sum() / max(1, box_error.size))
        peak_error = float(np.percentile(box_error, 95))
        mean_error = float(box_error.mean())
        print(f"[BOX_DEBUG] Box ({xx1},{yy1},{xx2},{yy2}) | active: {active_ratio:.4f} | peak: {peak_error:.4f} | mean: {mean_error:.4f}", flush=True)
        if (active_ratio >= 0.12 and peak_error >= 0.40) or (active_ratio >= 0.22 and mean_error >= 0.20):
            anomalous_boxes.append((xx1, yy1, xx2, yy2))

    return anomalous_boxes


# ─── API chính ──────────────────────────────────────────────────────────────
def process_frame_anomaly(
    frame: np.ndarray,
    threshold: float = 0.045,
    alpha: float = 0.45,
    focus_boxes: list[tuple[int, int, int, int]] | None = None,
    normal_boxes: list[tuple[int, int, int, int]] | None = None,
    motion_regions: list[tuple[int, int, int, int]] | None = None
) -> np.ndarray:
    # Cửa ngõ của module AutoEncoder.
    # main.py gọi hàm này để biến frame thường thành frame có heatmap bất thường.
    # Nếu có file backend/models/autoencoder.pth thì chạy model thật, nếu không thì dùng skeleton fallback.
    """
    Nhận vào frame BGR, trả về frame có heatmap bất thường.
    Tự động chọn: AI thật hoặc Skeleton.
    """
    if _ae_model is not None:
        return _run_anomaly_real(frame, threshold, alpha, focus_boxes, normal_boxes, motion_regions)
    else:
        return _run_anomaly_skeleton(frame)


def _run_anomaly_real(
    frame: np.ndarray,
    threshold: float,
    alpha: float,
    focus_boxes: list[tuple[int, int, int, int]] | None = None,
    normal_boxes: list[tuple[int, int, int, int]] | None = None,
    motion_regions: list[tuple[int, int, int, int]] | None = None
) -> np.ndarray:
    # Pipeline AutoEncoder thật:
    # 1. Chuẩn hóa frame về grayscale 256x256 giống lúc train.
    # 2. Tái tạo ảnh bằng ConvAutoEncoder.
    # 3. Tính error_map = |ảnh gốc - ảnh tái tạo|.
    # 4. Lọc nhiễu và giữ vùng lỗi liên quan tới YOLO/motion.
    # 5. Phóng heatmap về frame gốc và blend màu đỏ.
    """Chạy AutoEncoder thật — tính error map ở 256x256 và tối ưu hiệu năng."""
    try:
        import torch

        orig_h, orig_w = frame.shape[:2]

        # ─── Tiền xử lý ───────────────────────────────────────
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, IMG_SIZE).astype(np.float32) / 255.0
        tensor  = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(_device)

        # ─── Tái tạo qua AutoEncoder ──────────────────────────
        with torch.no_grad():
            recon = _ae_model(tensor).squeeze().cpu().numpy()

        # ─── Tính bản đồ sai số ở độ phân giải 256x256 ──────────
        error_map = np.abs(resized - recon)                           # Phép trừ
        
        # Triệt tiêu sai số tái cấu trúc trên cơ thể người đi bộ bình thường (is_fast_motion = False)
        if normal_boxes:
            for x1, y1, x2, y2 in normal_boxes:
                nx1 = int(x1 * 256 / orig_w)
                ny1 = int(y1 * 256 / orig_h)
                nx2 = int(x2 * 256 / orig_w)
                ny2 = int(y2 * 256 / orig_h)
                
                # Thêm đệm 15% để tránh sai số đường biên người đi bộ bình thường
                nw = nx2 - nx1
                nh = ny2 - ny1
                pad_w = int(nw * 0.15)
                pad_h = int(nh * 0.15)
                
                nx1 = max(0, nx1 - pad_w)
                ny1 = max(0, ny1 - pad_h)
                nx2 = min(256, nx2 + pad_w)
                ny2 = min(256, ny2 + pad_h)
                
                if nx2 > nx1 and ny2 > ny1:
                    error_map[ny1:ny2, nx1:nx2] = 0.0

        # Lọc nhiễu tần số cao (ở đường biên sắc nét) ở 256x256
        error_map = cv2.GaussianBlur(error_map, (5, 5), 0)

        # ─── Tính mức độ vượt ngưỡng ở độ phân giải 256x256 ───
        # Ánh xạ ngưỡng trung bình toàn cục từ client (0.015 - 0.05) sang ngưỡng pixel-wise tối ưu (0.06 - 0.11)
        pixel_threshold = 0.05 + 1.2 * threshold
        error_diff = error_map - pixel_threshold
        error_diff = np.maximum(error_diff, 0)  # Chỉ giữ phần vượt ngưỡng

        # Chuẩn hóa về [0, 1] cho phần vượt ngưỡng (chia cho 0.03 để đạt độ nhạy tốt)
        norm_error = np.clip(error_diff / 0.03, 0, 1)

        # Loại bỏ nhiễu hạt nhỏ cô lập
        norm_error[norm_error < 0.48] = 0

        # Làm mịn bản đồ sai số trực tiếp ở 256x256 (vô cùng nhanh)
        base_error_blur = cv2.GaussianBlur(norm_error, (15, 15), 0)

        # Chuẩn bị focus mask ở độ phân giải 256x256
        focus_boxes_256 = []
        if focus_boxes:
            for x1, y1, x2, y2 in focus_boxes:
                nx1 = int(x1 * 256 / orig_w)
                ny1 = int(y1 * 256 / orig_h)
                nx2 = int(x2 * 256 / orig_w)
                ny2 = int(y2 * 256 / orig_h)
                focus_boxes_256.append((nx1, ny1, nx2, ny2))

        focus_mask = _build_focus_mask_256(focus_boxes_256)
        norm_error_blur = base_error_blur
        if focus_mask is not None:
            # Preserve global object anomalies while boosting regions where YOLO sees people.
            focused_error = base_error_blur * (0.70 + 0.40 * focus_mask)
            norm_error_blur = np.maximum(base_error_blur * 0.72, focused_error)

        # ─── Phân vùng bất thường và lọc Connected Components ───
        anomaly_map = norm_error_blur > 0.22
        total_pixels = norm_error_blur.size
        # Tăng kích thước tối thiểu của component lên 0.5% tổng số pixel để loại bỏ nhiễu hạt nhỏ nhặt
        min_component_area = max(64, int(total_pixels * 0.005))
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            anomaly_map.astype(np.uint8),
            connectivity=8,
        )
        
        component_pixels = 0
        max_component_strength = 0.0
        anomaly_regions = []
        
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < min_component_area:
                norm_error_blur[labels == label_idx] = 0.0
                anomaly_map[labels == label_idx] = False
                continue
                
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            ww = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            hh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            
            # Map coordinates to original size for overlap check
            ox1 = int(x * orig_w / 256)
            oy1 = int(y * orig_h / 256)
            ox2 = int((x + ww) * orig_w / 256)
            oy2 = int((y + hh) * orig_h / 256)
            region = (ox1, oy1, ox2, oy2)
            
            # Kiểm tra xem vùng có trùng khớp với focus_boxes (YOLO) hoặc motion_regions (Frame diff)
            keep = False
            if focus_boxes:
                for fb in focus_boxes:
                    if _boxes_overlap_with_margin(region, fb, margin=15):
                        keep = True
                        break
            if not keep and motion_regions:
                for mr in motion_regions:
                    if _boxes_overlap_with_margin(region, mr, margin=15):
                        keep = True
                        break
            
            if keep:
                component_pixels += area
                component_strength = float(norm_error_blur[labels == label_idx].mean())
                max_component_strength = max(max_component_strength, component_strength)
                anomaly_regions.append(region)
            else:
                # Triệt tiêu phần tử không thỏa mãn khỏi heatmap và bản đồ lỗi
                norm_error_blur[labels == label_idx] = 0.0
                anomaly_map[labels == label_idx] = False

        output_frame = frame.copy()

        # Phóng to norm_error_blur (đã được lọc sạch) về độ phân giải gốc để vẽ overlay mờ
        norm_error_blur_orig = cv2.resize(norm_error_blur, (orig_w, orig_h))
        if norm_error_blur_orig.any():
            alpha_map = (norm_error_blur_orig * alpha)[..., np.newaxis]
            red_overlay = np.zeros_like(frame, dtype=np.float32)
            red_overlay[:, :, 2] = 255.0
            output_frame = (frame * (1 - alpha_map) + red_overlay * alpha_map).astype(np.uint8)

        # Watermark báo hiệu hệ thống đang quét AI thật
        h = output_frame.shape[0]
        cv2.putText(output_frame, "REAL AI MODE - ANOMALY ACTIVE",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 255), 1, cv2.LINE_AA)

        # Update statistics
        global _last_has_anomaly, _last_anomaly_score, _last_anomaly_regions
        
        global_blob_ratio = float(component_pixels / total_pixels)
        global_signal = global_blob_ratio * 1.15 + max_component_strength * 0.010
        if focus_mask is not None and focus_mask.any():
            focus_pixels = np.logical_and(anomaly_map, focus_mask > 0.25).sum()
            focus_frame_ratio = float(focus_pixels / total_pixels)
            anomaly_ratio = max(global_signal, focus_frame_ratio * 1.55 + global_blob_ratio * 0.55)
        else:
            anomaly_ratio = global_signal
        
        # Điểm số dị thường (từ 0.0 đến 1.0)
        _last_anomaly_score = min(1.0, anomaly_ratio / 0.10)
        _last_has_anomaly = _last_anomaly_score > 0.15  # Ngưỡng nhạy kích hoạt cảnh báo
        _last_anomaly_regions = anomaly_regions
        
        # Kiểm tra các box dị thường bằng focus_boxes_256
        anomalous_focus = _select_anomalous_focus_boxes(norm_error_blur, focus_boxes_256)
        
        if not focus_boxes:
            # 1. Không có người: triệt tiêu nhiễu nền hoặc rung camera
            if anomaly_ratio < 0.05:
                _last_anomaly_regions = []
                _last_anomaly_score = min(_last_anomaly_score, 0.12)
                _last_has_anomaly = False
        else:
            # 2. Có người:
            if not anomalous_focus:
                # Không phát hiện hành vi dị thường từ những người trong khung hình
                if anomaly_ratio < 0.05:
                    _last_anomaly_regions = []
                    _last_anomaly_score = min(_last_anomaly_score, 0.12)
                    _last_has_anomaly = False
            elif len(anomalous_focus) >= max(3, int(len(focus_boxes) * 0.6)):
                # 3. Quá nhiều người bị coi là dị thường -> lỗi hệ thống / ánh sáng nền đổi đột ngột
                _last_anomaly_regions = []
                _last_anomaly_score = min(_last_anomaly_score, 0.20)
                _last_has_anomaly = False

        return output_frame

    except Exception as e:
        err_frame = frame.copy()
        cv2.putText(err_frame, f"ANOMALY ERR: {str(e)[:50]}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)
        return err_frame


def _run_anomaly_skeleton(frame: np.ndarray) -> np.ndarray:
    """Chế độ Skeleton: vẽ watermark, không có AI thật."""
    global _last_has_anomaly, _last_anomaly_score, _last_anomaly_regions
    _last_has_anomaly = False
    _last_anomaly_score = 0.0
    _last_anomaly_regions = []

    output_frame = frame.copy()
    cv2.putText(
        output_frame,
        "ANOMALY: OFFLINE - Dat autoencoder.pth vao backend/models/",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 80, 255),
        2,
        cv2.LINE_AA
    )
    return output_frame
