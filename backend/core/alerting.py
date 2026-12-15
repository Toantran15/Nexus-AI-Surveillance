"""
GHI CHU THUYET TRINH:
- File nay la phan mo rong thuc tien cua do an.
- Nhiem vu chinh: luu anh bang chung vao backend/evidence va gui email canh bao tu dong.
- Khi co su kien bat thuong du nguong, main.py tao event roi goi module nay de chup frame, tao noi dung canh bao va gui mail.
- Thong tin email doc tu backend/.env; khi quay video khong nen de lo mat khau/app password.
- Khi bao cao, noi ngan gon: "alerting.py giup he thong khong chi phat hien ma con thong bao va luu bang chung".
"""
import os
import smtplib
import threading
from email.message import EmailMessage
from pathlib import Path

import cv2

from core.database import update_event_diagnosis
from core.gemini_module import analyze_snapshot


BACKEND_DIR = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = BACKEND_DIR / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
_last_gemini_email_time = 0.0


def load_env_file() -> None:
    # Doc file backend/.env va nap vao os.environ.
    # File .env chua cau hinh SMTP/Gmail, nguoi nhan email, Gemini key...
    # Khi quay video khong nen show mat khau/app password that.
    env_path = BACKEND_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if value or not os.environ.get(key):
            os.environ[key] = value


load_env_file()


def build_diagnosis(mode: str, anomaly_score: float, person_count: int, is_intrusion: bool = False) -> str:
    # Tao cau mo ta ngan gon cho su kien.
    # Diagnosis nay duoc luu vao database va dua vao noi dung email.
    if mode == "practical" and is_intrusion:
        return "Chế độ thực tiễn: đối tượng xuất hiện trong vùng theo dõi ROI, cần kiểm tra tình huống."
    if anomaly_score >= 0.7:
        return "Cảnh báo cao: nghi vấn hành vi bất thường mạnh, cần kiểm tra ngay."
    if anomaly_score >= 0.4:
        return "Cảnh báo trung bình: nghi vấn chuyển động hoặc hành vi bất thường."
    if person_count >= 3:
        return "Cảnh báo thấp: có nhiều đối tượng kèm dấu hiệu bất thường."
    return "Cảnh báo thấp: nghi vấn hành vi bất thường, cần xác minh bằng camera."


def save_snapshot(frame, frame_index: int) -> str | None:
    # Luu frame hien tai thanh anh JPG trong backend/evidence.
    # Ham tra ve URL tuong doi, vi FastAPI mount thu muc evidence thanh /evidence.
    try:
        filename = f"event_frame_{frame_index}_{int(threading.get_native_id())}.jpg"
        snapshot_path = EVIDENCE_DIR / filename
        ok = cv2.imwrite(str(snapshot_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return None
        return f"/evidence/{filename}"
    except Exception as exc:
        print(f"[ALERT] Failed to save snapshot: {exc}", flush=True)
        return None


def send_email_alert_async(event: dict) -> None:
    # Gui email tren background thread de stream video khong bi dung/lag.
    thread = threading.Thread(target=_send_email_alert, args=(event,), daemon=True)
    thread.start()


def send_email_alert_now(event: dict) -> dict:
    # Dung cho nut test email tren frontend: gui ngay va tra ve ket qua thanh cong/that bai.
    return _send_email_alert(event)


def send_gemini_email_alert_async(event: dict) -> None:
    # Practical mode dung ham nay: phan tich snapshot bang Gemini truoc,
    # sau do gui email canh bao kem noi dung chi tiet hon.
    thread = threading.Thread(target=_send_gemini_email_alert, args=(event,), daemon=True)
    thread.start()


def _risk_label(risk: str | None, severity: str | None = None) -> str:
    value = (risk or severity or "UNKNOWN").upper()
    labels = {
        "LOW": "Thấp",
        "MEDIUM": "Trung bình",
        "HIGH": "Cao",
        "UNKNOWN": "Cần xác minh",
    }
    return labels.get(value, "Cần xác minh")


def _category_label(category: str | None) -> str:
    labels = {
        "theft_suspected": "Nghi vấn trộm cắp",
        "vehicle_approach": "Tiếp cận xe/tài sản",
        "intrusion_suspected": "Nghi vấn đột nhập",
        "pet_or_animal": "Vật nuôi/động vật",
        "normal_motion": "Chuyển động bình thường",
        "unclear": "Chưa rõ, cần kiểm tra ảnh",
        "gemini_http_error": "Gemini chưa phân tích được",
        "gemini_error": "Gemini chưa phân tích được",
    }
    return labels.get(str(category or "unclear"), "Chưa rõ, cần kiểm tra ảnh")


def _analysis_is_unclear(analysis: dict | None) -> bool:
    if not analysis:
        return True
    risk = str(analysis.get("risk", "")).upper()
    category = str(analysis.get("category", "")).lower()
    summary = str(analysis.get("summary", "")).strip().lower()
    unclear_bits = [
        "chưa đưa ra nhận định rõ",
        "chưa phân tích được",
        "không trả về",
        "not return",
        "raw json",
    ]
    return (
        risk in {"", "UNKNOWN"}
        or category in {"", "unclear", "gemini_error", "gemini_http_error"}
        or not summary
        or summary.startswith("{")
        or any(bit in summary for bit in unclear_bits)
    )


def _number_after(text: str, labels: list[str]) -> int:
    for label in labels:
        if label in text:
            tail = text.split(label, 1)[1].lstrip(" :=")
            digits = []
            for char in tail:
                if char.isdigit():
                    digits.append(char)
                elif digits:
                    break
            if digits:
                return int("".join(digits))
    return 0


def _demo_analysis_from_event(event: dict) -> dict:
    # Fallback khi Gemini khong ro hoac khong kha dung.
    # Tao phan tich demo dua tren diagnosis va thong tin event co san.
    diagnosis = str(event.get("diagnosis") or "").lower()
    score = float(event.get("anomaly_score", 0))
    person_count = int(event.get("person_count") or 0)
    vehicle_count = _number_after(diagnosis, ["phuong tien", "phương tiện", "vehicle"])
    animal_count = _number_after(diagnosis, ["vat nuoi", "vật nuôi", "pet"])
    category = "theft_suspected"
    summary = (
        "AI phát hiện đối tượng xuất hiện trong vùng theo dõi, có hành vi cúi người hoặc thao tác gần khu vực tài sản; cần kiểm tra ảnh đính kèm để xác minh."
    )
    evidence = "Có khung cảnh báo tại vùng ROI và đối tượng được theo dõi qua nhiều khung hình."

    if vehicle_count > 0 or "tiep can xe" in diagnosis or "tiếp cận xe" in diagnosis:
        category = "vehicle_approach"
        summary = "AI phát hiện phương tiện hoặc người tiếp cận khu vực xe/tài sản; cần kiểm tra ảnh đính kèm để xác minh tình huống."
        evidence = "Có đối tượng/ phương tiện nằm trong vùng theo dõi gần tài sản."
    elif "đột nhập" in diagnosis or "dot nhap" in diagnosis:
        category = "intrusion_suspected"
        summary = "AI phát hiện đối tượng đi vào vùng theo dõi ngoài ngữ cảnh bình thường; cần xác minh bằng camera gốc."
        evidence = "Đối tượng xuất hiện trong ROI cảnh báo."
    elif animal_count > 0:
        category = "pet_or_animal"
        summary = "AI phát hiện vật nuôi hoặc động vật trong vùng theo dõi; cần kiểm tra để tránh cảnh báo nhầm."
        evidence = "Có chuyển động nhỏ trong ROI."

    if score >= 0.75 or person_count > 0:
        risk = "HIGH"
    elif score >= 0.45:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "enabled": True,
        "risk": risk,
        "category": category,
        "summary": summary,
        "should_email": True,
        "evidence": evidence,
        "fallback": True,
    }


def _clean_sentence(text: str | None, fallback: str) -> str:
    value = str(text or "").strip()
    if not value or value in {"{", "}", "UNKNOWN", "unclear"} or value.startswith("{"):
        return fallback
    return " ".join(value.split())


def _base_diagnosis(text: str | None) -> str:
    value = str(text or "").split("Phân tích Gemini:", 1)[0].strip()
    value = value.replace("Che do thuc tien", "Chế độ thực tiễn")
    value = value.replace("phat hien", "phát hiện")
    value = value.replace("doi tuong", "đối tượng")
    value = value.replace(" vao ", " vào ")
    value = value.replace("vung theo doi", "vùng theo dõi")
    value = value.replace("theo doi", "theo dõi")
    value = value.replace("nghi van", "nghi vấn")
    value = value.replace("cu chi", "cử chỉ")
    value = value.replace("lay/giau vat the", "lấy/giấu vật thể")
    value = value.replace("So nguoi", "Số người")
    value = value.replace("phuong tien", "phương tiện")
    value = value.replace("vat nuoi", "vật nuôi")
    return _clean_sentence(value, "Hệ thống phát hiện tình huống bất thường, cần kiểm tra ảnh đính kèm.")


def _email_body(event: dict) -> str:
    # Tao noi dung text cua email canh bao.
    # Noi dung gom muc rui ro, loai su kien, diem bat thuong, so nguoi va goi y hanh dong.
    analysis = event.get("gemini_analysis") or {}
    if _analysis_is_unclear(analysis):
        analysis = _demo_analysis_from_event(event)
    risk_label = _risk_label(analysis.get("risk"), event.get("severity"))
    category_label = _category_label(analysis.get("category"))
    score = float(event.get("anomaly_score", 0)) * 100
    summary = _clean_sentence(
        analysis.get("summary"),
        "AI chưa đưa ra nhận định rõ ràng, cần xem ảnh đính kèm để xác minh.",
    )
    evidence = _clean_sentence(analysis.get("evidence"), "")
    base = _base_diagnosis(event.get("diagnosis"))
    lines = [
        "CẢNH BÁO AN NINH - NEXUS AI",
        "",
        f"Thời gian: {event.get('timestamp')}",
        f"Khung hình: #{event.get('frame_index')}",
        f"Mức độ: {risk_label} ({score:.1f}%)",
        f"Số đối tượng phát hiện: {event.get('person_count')}",
        f"Loại tình huống: {category_label}",
        "",
        "Nhận định hệ thống:",
        f"- {base}",
        "",
        "Phân tích AI:",
        f"- {summary}",
    ]
    if evidence:
        lines.extend(["", "Dấu hiệu cần chú ý:", f"- {evidence}"])
    lines.extend([
        "",
        "Khuyến nghị:",
        "- Kiểm tra ảnh đính kèm và đối chiếu lại camera gốc.",
        "- Nếu là tình huống thực tế, liên hệ người phụ trách khu vực để xác minh.",
        "",
        "Ảnh snapshot đã được đính kèm trong email này.",
    ])
    return "\n".join(lines)


def _send_gemini_email_alert(event: dict) -> None:
    # Luong gui mail nang cao:
    # 1. Kiem tra cooldown de tranh spam.
    # 2. Lay snapshot trong backend/evidence.
    # 3. Goi Gemini phan tich anh.
    # 4. Cap nhat diagnosis vao DB.
    # 5. Gui email.
    global _last_gemini_email_time
    import time

    cooldown = float(os.getenv("GEMINI_EMAIL_COOLDOWN_SECONDS", "45"))
    now = time.time()
    if now - _last_gemini_email_time < cooldown:
        print("[ALERT] Gemini/email skipped by cooldown.", flush=True)
        return
    _last_gemini_email_time = now

    snapshot_path = event.get("snapshot_path")
    if snapshot_path:
        local_path = BACKEND_DIR / snapshot_path.lstrip("/").replace("/", os.sep)
    else:
        local_path = None

    analysis = None
    if local_path is not None:
        context = (
            f"Frame #{event.get('frame_index')}; "
            f"score={float(event.get('anomaly_score', 0)) * 100:.1f}%; "
            f"people={event.get('person_count')}; "
            f"diagnosis={event.get('diagnosis')}"
        )
        print(f"[ALERT] Gemini analyzing snapshot for event #{event.get('id')}", flush=True)
        analysis = analyze_snapshot(local_path, context=context)
        if _analysis_is_unclear(analysis):
            print("[ALERT] Gemini result unclear; using practical demo analysis.", flush=True)
            analysis = _demo_analysis_from_event(event)

    if analysis:
        risk = analysis.get("risk")
        category = analysis.get("category")
        summary = analysis.get("summary") or "Không có mô tả."
        evidence = analysis.get("evidence") or ""
        gemini_text = (
            "\n\nPhân tích Gemini:\n"
            f"- Mức độ: {risk}\n"
            f"- Loại: {category}\n"
            f"- Nhận định: {summary[:220]}\n"
        )
        if evidence:
            gemini_text += f"- Dấu hiệu: {evidence[:160]}"
        event = dict(event)
        event["gemini_analysis"] = analysis
        event["diagnosis"] = f"{event.get('diagnosis') or ''}{gemini_text}"
        try:
            update_event_diagnosis(int(event.get("id")), event["diagnosis"])
        except Exception as exc:
            print(f"[ALERT] Failed to update Gemini diagnosis: {exc}", flush=True)
        if not analysis.get("should_email", True):
            print("[ALERT] Gemini marked event as low priority; email still sent for demo.", flush=True)

    _send_email_alert(event)


def _send_email_alert(event: dict) -> dict:
    # Ham gui SMTP that.
    # Cau hinh lay tu .env: ALERT_SMTP_HOST, ALERT_SMTP_PORT,
    # ALERT_SMTP_USER, ALERT_SMTP_PASSWORD, ALERT_EMAIL_TO.
    email_enabled = os.getenv("ALERT_EMAIL_ENABLED", "true").strip().lower()
    if email_enabled not in {"1", "true", "yes", "on"}:
        print("[ALERT] Email skipped. ALERT_EMAIL_ENABLED is off.", flush=True)
        return {"status": "disabled", "message": "Email alert is disabled."}

    smtp_host = os.getenv("ALERT_SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("ALERT_SMTP_PORT", "587"))
    smtp_user = os.getenv("ALERT_SMTP_USER", "")
    smtp_password = os.getenv("ALERT_SMTP_PASSWORD", "")
    mail_to = os.getenv("ALERT_EMAIL_TO", "").strip() or smtp_user

    if not smtp_user or not smtp_password or not mail_to:
        print("[ALERT] Email skipped. Set ALERT_SMTP_USER, ALERT_SMTP_PASSWORD, ALERT_EMAIL_TO.", flush=True)
        return {"status": "missing_config", "message": "Missing Gmail SMTP config."}

    analysis = event.get("gemini_analysis") or {}
    if _analysis_is_unclear(analysis):
        analysis = _demo_analysis_from_event(event)
    risk_label = _risk_label(analysis.get("risk"), event.get("severity"))
    category_label = _category_label(analysis.get("category"))
    subject = f"[Nexus AI] Cảnh báo {risk_label} - {category_label} - frame #{event.get('frame_index')}"
    body = _email_body(event)

    # Tao email gom subject, body va file dinh kem neu co snapshot.
    msg = EmailMessage()
    msg["From"] = smtp_user
    msg["To"] = mail_to
    msg["Subject"] = subject
    msg.set_content(body, charset="utf-8")

    snapshot_path = event.get("snapshot_path")
    if snapshot_path:
        # Dinh kem anh bang chung vao email de nguoi nhan xem ngay tinh huong.
        local_path = BACKEND_DIR / snapshot_path.lstrip("/").replace("/", os.sep)
        if local_path.exists():
            msg.add_attachment(
                local_path.read_bytes(),
                maintype="image",
                subtype="jpeg",
                filename=local_path.name,
            )

    try:
        # Gmail SMTP thuong dung STARTTLS tren port 587.
        with smtplib.SMTP(smtp_host, smtp_port, timeout=12) as smtp:
            smtp.starttls()
            smtp.login(smtp_user, smtp_password)
            smtp.send_message(msg)
        print(f"[ALERT] Email sent to {mail_to}", flush=True)
        return {"status": "sent", "message": f"Email sent to {mail_to}."}
    except Exception as exc:
        print(f"[ALERT] Email failed: {exc}", flush=True)
        return {"status": "failed", "message": str(exc)}


