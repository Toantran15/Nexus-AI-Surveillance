import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_CHAT_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"


def _is_enabled() -> bool:
    value = os.getenv("GEMINI_ANALYSIS_ENABLED", "true").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _parse_json_text(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, str):
            parsed = json.loads(parsed)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError("Gemini JSON is not an object")
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(cleaned[start:end + 1])
            if isinstance(parsed, str):
                parsed = json.loads(parsed)
            if isinstance(parsed, dict):
                return parsed
        raise


def analyze_snapshot(snapshot_path: Path, context: str = "") -> dict:
    if not _is_enabled():
        return {
            "enabled": False,
            "risk": "UNKNOWN",
            "category": "disabled",
            "summary": "Gemini analysis is disabled.",
            "should_email": False,
        }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "enabled": False,
            "risk": "UNKNOWN",
            "category": "missing_api_key",
            "summary": "Chưa cấu hình Gemini API key.",
            "should_email": False,
        }

    if not snapshot_path.exists():
        return {
            "enabled": False,
            "risk": "UNKNOWN",
            "category": "missing_snapshot",
            "summary": "Không tìm thấy ảnh snapshot.",
            "should_email": False,
        }

    image_b64 = base64.b64encode(snapshot_path.read_bytes()).decode("ascii")
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    prompt = (
        "Bạn là trợ lý phân tích camera an ninh tại Việt Nam. "
        "Hãy xem ảnh snapshot cảnh báo và phân loại tình huống một cách thận trọng. "
        "Không kết luận chắc chắn là tội phạm nếu ảnh chưa đủ rõ; dùng 'nghi vấn' khi cần. "
        "Trả về duy nhất JSON hợp lệ với các khóa: "
        "risk (LOW, MEDIUM, HIGH), category, summary, should_email, evidence. "
        "category nên là một trong: theft_suspected, vehicle_approach, intrusion_suspected, "
        "pet_or_animal, normal_motion, unclear. "
        "should_email là true nếu cần gửi cảnh báo cho chủ nhà/cửa hàng. "
        f"Ngữ cảnh hệ thống: {context or 'không có'}"
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_b64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 360,
            "responseMimeType": "application/json",
        },
    }
    url = GEMINI_API_URL.format(model=model) + f"?key={api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        exc.read()
        return {
            "enabled": True,
            "risk": "UNKNOWN",
            "category": "gemini_http_error",
            "summary": f"Gemini chưa phân tích được ảnh (HTTP {exc.code}). Vẫn lưu snapshot để kiểm tra lại.",
            "should_email": True,
        }
    except Exception:
        return {
            "enabled": True,
            "risk": "UNKNOWN",
            "category": "gemini_error",
            "summary": "Gemini chưa phân tích được ảnh. Vẫn lưu snapshot để kiểm tra lại.",
            "should_email": True,
        }

    text = ""
    try:
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = _parse_json_text(text)
    except Exception:
        parsed = {
            "risk": "UNKNOWN",
            "category": "unclear",
            "summary": text[:180] if text else "Gemini không trả về mô tả.",
            "should_email": True,
            "evidence": "",
        }

    risk = str(parsed.get("risk", "UNKNOWN")).upper()
    if risk not in {"LOW", "MEDIUM", "HIGH", "UNKNOWN"}:
        risk = "UNKNOWN"
    summary = parsed.get("summary", "Không có mô tả.")
    if isinstance(summary, (dict, list)):
        summary = "Gemini trả về dữ liệu chưa đúng định dạng, cần xem ảnh đính kèm để xác minh."
    summary = str(summary).strip()
    if not summary or summary.startswith("{"):
        summary = "Gemini chưa đưa ra nhận định rõ ràng, cần xem ảnh đính kèm để xác minh."

    evidence = parsed.get("evidence", "")
    if isinstance(evidence, (dict, list)):
        evidence = ""

    return {
        "enabled": True,
        "risk": risk,
        "category": str(parsed.get("category", "unclear")),
        "summary": summary,
        "should_email": bool(parsed.get("should_email", risk in {"MEDIUM", "HIGH", "UNKNOWN"})),
        "evidence": str(evidence),
    }


def _app_chat_prompt(message: str, context: str = "") -> str:
    return (
        "You are an AI chat assistant inside a Vietnamese AI surveillance demo app. "
        "Answer in Vietnamese, concise and practical. "
        "Explain how to use the app, what Academic mode does, what Practical mode does, "
        "how incident snapshots work, and how Gmail alerts work. "
        "Important rule: Gmail sending is only for Practical mode, not Academic mode. "
        "Do not invent hidden features. If asked about safety or crime, say 'nghi van' and 'can xac minh'. "
        f"Current app context: {context or 'none'}\n"
        f"User question: {message}"
    )


def _chat_with_groq(message: str, context: str = "") -> dict:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return {"enabled": False, "reply": "Chưa cấu hình Groq API key."}

    model = os.getenv("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct").strip() or "meta-llama/llama-4-scout-17b-16e-instruct"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You answer in Vietnamese for a student demo. Be concise, useful, and careful."},
            {"role": "user", "content": _app_chat_prompt(message, context)},
        ],
        "temperature": 0.35,
        "max_tokens": 420,
    }
    request = urllib.request.Request(
        GROQ_CHAT_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "NexusAI/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        return {"enabled": True, "provider": "groq", "reply": str(text).strip()}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "enabled": True,
            "provider": "groq",
            "reply": f"Groq Chat chưa trả lời được lúc này (HTTP {exc.code}). Dùng hướng dẫn có sẵn để demo trước nhé.",
            "error": body[:500],
        }
    except Exception:
        return {
            "enabled": True,
            "provider": "groq",
            "reply": "Groq Chat chưa trả lời được lúc này. Dùng hướng dẫn có sẵn để demo trước nhé.",
        }


def _chat_with_gemini(message: str, context: str = "") -> dict:
    if not _is_enabled():
        return {
            "enabled": False,
            "provider": "gemini",
            "reply": "Gemini đang tắt. Bạn vẫn có thể dùng phần hướng dẫn có sẵn trong app.",
        }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "enabled": False,
            "provider": "gemini",
            "reply": "Chưa cấu hình Gemini API key nên chưa thể gọi Gemini Chat.",
        }

    model = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    prompt = _app_chat_prompt(message, context)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": 0.35,
            "maxOutputTokens": 420,
        },
    }
    url = GEMINI_API_URL.format(model=model) + f"?key={api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        return {"enabled": True, "provider": "gemini", "reply": str(text).strip()}
    except urllib.error.HTTPError as exc:
        exc.read()
        return {
            "enabled": True,
            "provider": "gemini",
            "reply": f"Gemini Chat chưa trả lời được lúc này (HTTP {exc.code}). Dùng hướng dẫn có sẵn để demo trước nhé.",
        }
    except Exception:
        return {
            "enabled": True,
            "provider": "gemini",
            "reply": "Gemini Chat chưa trả lời được lúc này. Dùng hướng dẫn có sẵn để demo trước nhé.",
        }


def chat_about_app(message: str, context: str = "") -> dict:
    provider = os.getenv("CHAT_PROVIDER", "gemini").strip().lower()
    if provider == "groq":
        return _chat_with_groq(message, context)
    return _chat_with_gemini(message, context)
