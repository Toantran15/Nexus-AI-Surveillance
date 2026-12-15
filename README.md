# 🛡️ Nexus AI Surveillance — Hướng Dẫn Chạy Dự Án

## Cấu trúc thư mục hoàn chỉnh

```
DoAn_XLA/
├── frontend/                   # React + Vite
│   └── src/
│       ├── App.jsx             # Giao diện chính (4 trạng thái)
│       └── index.css           # Design system premium
│
├── backend/
│   ├── core/
│   │   ├── yolo_module.py      # YOLO detection (auto-detect model)
│   │   └── anomaly_module.py   # AutoEncoder anomaly (auto-detect model)
│   ├── models/
│   │   ├── yolov8n.pt          # ← ĐẶT FILE NÀY VÀO ĐÂY
│   │   └── autoencoder.pth     # ← SAU KHI TRAIN COLAB
│   ├── main.py                 # FastAPI server
│   ├── train_autoencoder_colab.py  # Script train trên Google Colab
│   └── requirements.txt
```

---

## Bước 1: Cài đặt thư viện Backend

```powershell
cd backend
.\venv\Scripts\pip.exe install -r requirements.txt
```

---

## Bước 2: Tải YOLOv8n model

Tải file `yolov8n.pt` từ:
👉 https://github.com/ultralytics/assets/releases/latest

Đặt vào: `backend/models/yolov8n.pt`

---

## Bước 3: Chạy Backend (FastAPI)

```powershell
cd backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Kiểm tra: http://localhost:8000/health

---

## Bước 4: Chạy Frontend (React)

```powershell
cd frontend
npm run dev
```

Mở: http://localhost:5173

---

## Bước 5: Train AutoEncoder trên Google Colab

1. Mở `backend/train_autoencoder_colab.py`
2. Copy toàn bộ nội dung → dán vào Google Colab mới
3. Kết nối GPU: `Runtime → Change runtime type → T4 GPU`
4. Đổi `DRIVE_DATASET_PATH` trỏ vào thư mục Avenue Dataset
5. Chạy từng ô (Shift+Enter)
6. Sau khi xong, tải `autoencoder.pth` về → đặt vào `backend/models/`

---

## Trạng thái UI (4 states)

| Trạng thái | Mô tả |
|---|---|
| **IDLE** | Chờ chọn video hoặc bật webcam |
| **UPLOADING** | Đang tải file + khởi tạo AI |
| **STREAMING** | Đang phát stream AI live |
| **ERROR** | Mất kết nối / backend lỗi |

---

## API Endpoints

| Method | URL | Mô tả |
|---|---|---|
| GET | `/health` | Kiểm tra server sống |
| GET | `/stream` | Webcam stream thô |
| POST | `/upload-video` | Upload file video |
| GET | `/video-feed` | Stream AI processed |
