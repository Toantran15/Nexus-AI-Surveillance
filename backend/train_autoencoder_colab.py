# ============================================================
# GHI CHU THUYET TRINH:
# - File nay la script da dung tren Google Colab de train ConvAutoEncoder.
# - Du lieu dau vao la CUHK Avenue Dataset, chu yeu lay training_videos gom cac hanh vi binh thuong.
# - Script tai/tach frame, resize ve 256x256, train AutoEncoder bang MSE loss va luu ra autoencoder.pth.
# - File autoencoder.pth sau khi train duoc tai ve va dat vao backend/models/autoencoder.pth.
# - Khi bao cao, noi ngan gon: "Colab chi dung de train model; app local chi can file .pth de inference".
# ============================================================

# ============================================================
# GOOGLE COLAB - TRAIN ConvAutoEncoder trên Avenue Dataset
# Dự án Xử Lý Ảnh - UTH Security
#
# CÁCH DÙNG:
#   1. Upload file này lên Google Colab (File → Upload notebook)
#   2. Kết nối Runtime GPU: Runtime → Change runtime type → T4 GPU
#   3. Mount Google Drive (ô đầu tiên)
#   4. Đổi DRIVE_DATASET_PATH trỏ vào thư mục Avenue Dataset trên Drive
#   5. Chạy từng ô theo thứ tự
# ============================================================

# ===========================================================
# Ô 1: MOUNT GOOGLE DRIVE
# ===========================================================
from google.colab import drive
drive.mount('/content/drive')
print("✅ Google Drive đã được kết nối!")

# ===========================================================
# Ô 2: CÀI THƯ VIỆN
# ===========================================================
import subprocess
subprocess.run(["pip", "install", "-q", "opencv-python-headless", "tqdm"])
print("✅ Thư viện đã sẵn sàng!")

# ===========================================================
# Ô 3: CẤU HÌNH - Đổi đường dẫn ở đây!
# ===========================================================
import os

# 👉 ĐỔI ĐƯỜNG DẪN NÀY theo vị trí Avenue Dataset trên Drive của bạn
DRIVE_DATASET_PATH = "/content/drive/MyDrive/avenue_dataset"

TRAIN_VIDEO_DIR = os.path.join(DRIVE_DATASET_PATH, "training_videos")
TEST_VIDEO_DIR  = os.path.join(DRIVE_DATASET_PATH, "testing_videos")

# Thư mục lưu dữ liệu đã xử lý & model
FRAMES_DIR      = "/content/frames_train"   # Lưu frames đã trích từ video
MODEL_SAVE_PATH = "/content/drive/MyDrive/autoencoder.pth"  # Lưu thẳng lên Drive

IMG_SIZE   = (256, 256)  # Kích thước ảnh input
NUM_EPOCHS = 30          # Số epoch (tăng lên 50+ để chất lượng tốt hơn)
BATCH_SIZE = 32
LR         = 1e-3

os.makedirs(FRAMES_DIR, exist_ok=True)

# Kiểm tra dataset có đúng không
if os.path.exists(TRAIN_VIDEO_DIR):
    videos = [f for f in os.listdir(TRAIN_VIDEO_DIR) if f.endswith(('.avi', '.mp4'))]
    print(f"✅ Tìm thấy {len(videos)} video training tại: {TRAIN_VIDEO_DIR}")
else:
    print(f"❌ Không tìm thấy: {TRAIN_VIDEO_DIR}")
    print("   → Hãy kiểm tra lại DRIVE_DATASET_PATH")

# ===========================================================
# Ô 4: TRÍCH FRAMES TỪ VIDEO TRAINING
# ===========================================================
import cv2
from tqdm.notebook import tqdm

def extract_frames_from_videos(video_dir, output_dir, img_size, sample_every=3):
    """
    Đọc từng video trong thư mục, trích 1 frame mỗi 'sample_every' frame.
    Chuyển ảnh sang grayscale, resize, lưu thành .jpg.
    """
    video_files = [f for f in os.listdir(video_dir) if f.endswith(('.avi', '.mp4'))]
    total_frames = 0

    for vid_name in tqdm(video_files, desc="Đang xử lý video"):
        vid_path = os.path.join(video_dir, vid_name)
        cap = cv2.VideoCapture(vid_path)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_every == 0:
                gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, img_size)

                save_name = f"{os.path.splitext(vid_name)[0]}_f{frame_idx:06d}.jpg"
                cv2.imwrite(os.path.join(output_dir, save_name), resized)
                total_frames += 1

            frame_idx += 1

        cap.release()

    print(f"\n✅ Trích xong! Tổng: {total_frames} frames lưu tại: {output_dir}")
    return total_frames

total = extract_frames_from_videos(TRAIN_VIDEO_DIR, FRAMES_DIR, IMG_SIZE, sample_every=3)

# ===========================================================
# Ô 5: TẠO DATASET & DATALOADER
# ===========================================================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

class FrameDataset(Dataset):
    """Dataset đọc các frame ảnh grayscale từ thư mục."""
    def __init__(self, frames_dir):
        self.files = [
            os.path.join(frames_dir, f)
            for f in os.listdir(frames_dir)
            if f.endswith('.jpg')
        ]
        self.transform = transforms.Compose([
            transforms.ToTensor(),  # Chuyển sang [0,1], shape (1, H, W)
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('L')  # Load grayscale
        return self.transform(img)

dataset    = FrameDataset(FRAMES_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=2, pin_memory=True)

print(f"✅ Dataset: {len(dataset)} frames | Batch size: {BATCH_SIZE} | Batches/epoch: {len(dataloader)}")

# ===========================================================
# Ô 6: ĐỊNH NGHĨA MÔ HÌNH ConvAutoEncoder
#       ⚠️ KIẾN TRÚC NÀY PHẢI GIỐNG HỆT TRONG anomaly_module.py!
# ===========================================================
class ConvAutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),    # → (32, 128, 128)
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),   # → (64, 64, 64)
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # → (128, 32, 32)
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), # → (256, 16, 16)
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = ConvAutoEncoder().to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Model khởi tạo thành công!")
print(f"   Device: {device}")
print(f"   Tổng tham số: {total_params:,}")

# ===========================================================
# Ô 7: TRAINING LOOP
# ===========================================================
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
criterion = nn.MSELoss()  # Sai số bình phương trung bình

# Lịch sử loss để vẽ biểu đồ
loss_history = []
best_loss    = float('inf')

print(f"\n🚀 Bắt đầu training | {NUM_EPOCHS} epochs | GPU: {torch.cuda.is_available()}\n")

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc=f"Epoch {epoch:3d}/{NUM_EPOCHS}", leave=False):
        batch = batch.to(device)

        # Forward pass
        output = model(batch)
        loss   = criterion(output, batch)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss  += loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    loss_history.append(avg_loss)
    scheduler.step()

    # Lưu model tốt nhất
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        best_marker = " ← ✅ Đã lưu (best)"
    else:
        best_marker = ""

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}] | Loss: {avg_loss:.6f} | Best: {best_loss:.6f}{best_marker}")

print(f"\n🎉 Training hoàn tất!")
print(f"   Best loss: {best_loss:.6f}")
print(f"   Model đã lưu tại: {MODEL_SAVE_PATH}")

# ===========================================================
# Ô 8: VẼ BIỂU ĐỒ LOSS
# ===========================================================
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.plot(range(1, len(loss_history) + 1), loss_history, 'b-o', markersize=3)
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss — ConvAutoEncoder (Avenue Dataset)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/content/drive/MyDrive/training_loss.png', dpi=120)
plt.show()
print("✅ Biểu đồ đã lưu tại Google Drive!")

# ===========================================================
# Ô 9: KIỂM TRA - Xem ảnh gốc vs ảnh tái tạo
# ===========================================================
import matplotlib.pyplot as plt
import random

model.eval()
sample_files = random.sample(dataset.files, min(5, len(dataset.files)))

fig, axes = plt.subplots(2, len(sample_files), figsize=(15, 6))

for i, fpath in enumerate(sample_files):
    img_pil = Image.open(fpath).convert('L')
    img_tensor = dataset.transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        recon_tensor = model(img_tensor)

    orig  = img_tensor.squeeze().cpu().numpy()
    recon = recon_tensor.squeeze().cpu().numpy()
    diff  = np.abs(orig - recon)

    axes[0, i].imshow(orig,  cmap='gray', vmin=0, vmax=1)
    axes[0, i].set_title('Gốc', fontsize=9)
    axes[0, i].axis('off')

    axes[1, i].imshow(recon, cmap='gray', vmin=0, vmax=1)
    axes[1, i].set_title(f'Tái tạo\nErr={diff.mean():.4f}', fontsize=9)
    axes[1, i].axis('off')

plt.suptitle('So sánh Ảnh Gốc vs Ảnh Tái Tạo', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================================================
# Ô 10: TÍNH NGƯỠNG (THRESHOLD) TỐI ƯU
# ===========================================================
print("📊 Đang tính ngưỡng từ tập training...")

model.eval()
all_errors = []

# Lấy mẫu 500 frame để tính phân phối sai số
sample_loader = DataLoader(dataset, batch_size=64, shuffle=True)
count = 0

for batch in sample_loader:
    batch = batch.to(device)
    with torch.no_grad():
        recon = model(batch)
    error = torch.abs(batch - recon).mean(dim=[1, 2, 3])
    all_errors.extend(error.cpu().numpy().tolist())
    count += len(batch)
    if count >= 500:
        break

all_errors = np.array(all_errors)
mean_err   = all_errors.mean()
std_err    = all_errors.std()

# Ngưỡng = mean + 2*std (bắt khoảng 95% cảnh bình thường)
suggested_threshold = mean_err + 2 * std_err

print(f"\n   Sai số trung bình (normal): {mean_err:.6f}")
print(f"   Độ lệch chuẩn:              {std_err:.6f}")
print(f"\n✅ NGƯỠNG ĐỀ XUẤT: {suggested_threshold:.6f}")
print(f"\n👉 Mở file: backend/core/anomaly_module.py")
print(f"   Đổi dòng: ANOMALY_THRESHOLD = {suggested_threshold:.4f}")

# ===========================================================
# Ô 11: TẢI MODEL VỀ MÁY
#        (Nếu không dùng Drive, dùng cách này để tải file về)
# ===========================================================
# from google.colab import files
# files.download(MODEL_SAVE_PATH)
# print("✅ File autoencoder.pth đã được tải về máy!")
# Sau khi tải về → đặt vào: backend/models/autoencoder.pth
