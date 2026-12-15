# GHI CHU NHANH KHI MO FILE:
# database.py quan ly SQLite surveillance.db.
# Moi canh bao se duoc luu thanh event gom: thoi gian, frame, score, so nguoi, severity, snapshot_path, diagnosis.
# Frontend doc lai cac event nay qua API /events.

"""
Module: database.py.
Nhiem vu: quan ly SQLite de luu va doc lai lich su su kien bat thuong.
"""
import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'surveillance.db')

def get_connection():
    # Tao ket noi toi file backend/surveillance.db.
    # row_factory giup doc ket qua bang ten cot, vi du row["severity"].
    """Tạo kết nối tới SQLite DB"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Trả về kết quả dạng dictionary-like
    return conn

def init_db():
    # Khoi tao bang anomaly_events neu chua co.
    # Bang nay luu lich su canh bao: thoi gian, frame, score, so nguoi,
    # muc do, duong dan anh bang chung va chan doan.
    """Khởi tạo bảng nếu chưa tồn tại"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS anomaly_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            frame_index INTEGER,
            anomaly_score REAL,
            person_count INTEGER,
            severity TEXT,
            snapshot_path TEXT,
            diagnosis TEXT
        )
    """)
    cursor.execute("PRAGMA table_info(anomaly_events)")
    existing_columns = {row["name"] for row in cursor.fetchall()}
    # Neu database cu thieu cot moi thi tu dong bo sung,
    # tranh viec phai xoa file surveillance.db khi cap nhat code.
    if "snapshot_path" not in existing_columns:
        cursor.execute("ALTER TABLE anomaly_events ADD COLUMN snapshot_path TEXT")
    if "diagnosis" not in existing_columns:
        cursor.execute("ALTER TABLE anomaly_events ADD COLUMN diagnosis TEXT")
    conn.commit()
    conn.close()
    print("[DATABASE] SQLite database initialized successfully.", flush=True)

def add_event(
    frame_index: int,
    anomaly_score: float,
    person_count: int,
    snapshot_path: str | None = None,
    diagnosis: str | None = None
) -> dict:
    # Luu mot su kien bat thuong moi va tra ve dict de main.py/gui mail su dung ngay.
    # severity duoc suy ra tu anomaly_score de frontend hien thi muc do canh bao.
    """Lưu một sự kiện bất thường vào database"""
    # Xác định mức độ nghiêm trọng dựa trên score
    if anomaly_score < 0.25:
        severity = "LOW"
    elif anomaly_score < 0.50:
        severity = "MEDIUM"
    else:
        severity = "HIGH"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # INSERT event vao SQLite.
    # snapshot_path tro toi anh trong backend/evidence, diagnosis la cau giai thich canh bao.
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO anomaly_events (
            timestamp, frame_index, anomaly_score, person_count, severity, snapshot_path, diagnosis
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp,
        frame_index,
        round(anomaly_score, 4),
        person_count,
        severity,
        snapshot_path,
        diagnosis or "Nghi vấn hành vi bất thường, cần kiểm tra lại bằng camera."
    ))
    conn.commit()
    
    event_id = cursor.lastrowid
    conn.close()

    # Tra ve object dong nhat voi du lieu frontend can hien thi.
    return {
        "id": event_id,
        "timestamp": timestamp,
        "frame_index": frame_index,
        "anomaly_score": round(anomaly_score, 4),
        "person_count": person_count,
        "severity": severity,
        "snapshot_path": snapshot_path,
        "diagnosis": diagnosis or "Nghi vấn hành vi bất thường, cần kiểm tra lại bằng camera."
    }

def get_all_events():
    # Endpoint /events goi ham nay de lay lich su canh bao.
    # Sap xep id DESC de su kien moi nhat nam tren dau.
    """Lấy danh sách tất cả các sự kiện đã lưu, sắp xếp mới nhất lên đầu"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM anomaly_events ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    events = []
    for r in rows:
        events.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "frame_index": r["frame_index"],
            "anomaly_score": r["anomaly_score"],
            "person_count": r["person_count"],
            "severity": r["severity"],
            "snapshot_path": r["snapshot_path"],
            "diagnosis": r["diagnosis"]
        })
    return events


def update_event_diagnosis(event_id: int, diagnosis: str) -> None:
    # Sau khi Gemini/email phan tich anh, diagnosis co the duoc bo sung.
    # Ham nay cap nhat lai dong event tuong ung trong database.
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE anomaly_events SET diagnosis = ? WHERE id = ?",
        (diagnosis, event_id),
    )
    conn.commit()
    conn.close()

def clear_events():
    # Dung khi reset demo: xoa lich su canh bao cu de quay lai tu dau.
    """Xóa sạch bảng sự kiện để làm mới phiên giám sát"""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM anomaly_events")
    conn.commit()
    conn.close()
    print("[DATABASE] SQLite event tables cleared.", flush=True)


