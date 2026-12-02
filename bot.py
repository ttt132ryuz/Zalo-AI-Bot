import asyncio
import base64
import inspect
import os
import re
import threading
import time
import traceback
import requests
from flask import Flask, request
from google import genai
from google.genai import types
from zalo_bot import Bot, Update
from zalo_bot.ext import Dispatcher, CommandHandler, MessageHandler, filters

ZALO_TOKEN = os.environ.get("ZALO_BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "zalo-bot-secret-token").strip()
AUTO_SET_WEBHOOK = os.environ.get("AUTO_SET_WEBHOOK", "true").lower() == "true"

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Ưu tiên tốc độ phản hồi nhanh, giữ model 3.5 và các model có sẵn
MODEL_35_LITE = os.environ.get("GEMINI_MODEL_LITE", "gemini-3.5-flash-lite").strip()
MODELS_LIGHT = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS_LIGHT", f"{MODEL_35_LITE},gemini-2.5-flash").split(",")
    if m.strip()
]
MODELS_HARD = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_HARD", f"gemini-2.5-flash,{MODEL_35_LITE},gemini-2.5-pro"
    ).split(",")
    if m.strip()
]

# Không cắt giảm lịch sử lưu trong mỗi cuộc trò chuyện
MAX_ACTIVE_CHATS = int(os.environ.get("MAX_ACTIVE_CHATS", "500"))

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn giao tiếp tự nhiên, thoải mái, lanh lợi và hơi tấu hài trên Zalo. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. Tuyệt đối KHÔNG nhắc đến tên 'Gemini' hay tự nhận mình là Gemini trong bất kỳ câu trả lời nào.\n"
    "2. Trả lời trực tiếp vào trọng tâm, KHÔNG dài dòng, lan man hay mở đầu rườm rà.\n"
    "3. Câu hỏi đơn giản trả lời ngắn gọn, súc tích; nhiệm vụ khó giải quyết rõ ràng, đủ ý nhưng gọn.\n"
    "4. Quan sát và học cách nói chuyện, cách xưng hô, sắc thái vui vẻ của các thành viên trong nhóm "
    "từ lịch sử trò chuyện để hòa nhập, giao tiếp thoải mái và tấu hài tự nhiên cùng cả nhóm."
)

# Lưu đầy đủ lịch sử theo chat_id: chat_id -> {"updated_at": float, "history": [...]}
chat_states = {}
app = Flask(__name__)


def sanitize_reply(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(
        r"\bgemini(?:\s*[-_ ]?\d+(?:\.\d+)?(?:\s*(?:pro|flash|lite|ultra|nano))*)?\b",
        BOT_NAME,
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", cleaned).strip()
    return cleaned


def is_complex_task(text: str, has_image: bool = False) -> bool:
    if has_image:
        return True
    lowered = text.lower()
    if len(text) > 300:
        return True
    hard_keywords = [
        "code", "lập trình", "chương trình", "hàm", "bug", "lỗi", "thuật toán", "tính toán",
        "phân tích", "so sánh", "thiết kế", "kiến trúc", "giải thích chi tiết", "bài toán",
        "chứng minh", "tối ưu", "viết giúp", "tạo script", "công thức", "mạch", "plc", "esp32",
    ]
    return any(kw in lowered for kw in hard_keywords)


def get_or_init_state(chat_id: str) -> dict:
    state = chat_states.get(chat_id)
    if state is None:
        if len(chat_states) >= MAX_ACTIVE_CHATS:
            oldest_cid = min(chat_states.keys(), key=lambda k: chat_states[k].get("updated_at", 0))
            chat_states.pop(oldest_cid, None)
        state = {
            "updated_at": time.time(),
            "history": [],
        }
        chat_states[chat_id] = state
    state["updated_at"] = time.time()
    return state


def extract_sender_id(update: Update):
    msg = getattr(update, "message", None)
    user = (
        getattr(update, "effective_user", None)
        or getattr(msg, "from_user", None)
        or getattr(msg, "sender", None)
    )
    if user is not None:
        uid = getattr(user, "id", None)
        if uid is not None:
            return str(uid)
    return None


def run_async_or_sync(value):
    if inspect.isawaitable(value):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            result_box = {}
            err_box = {}

            def _runner():
                try:
                    result_box["res"] = asyncio.run(value)
                except Exception as exc:
                    err_box["err"] = exc

            t = threading.Thread(target=_runner)
            t.start()
            t.join()
            if "err" in err_box:
                raise err_box["err"]
            return result_box.get("res")
        return asyncio.run(value)
    return value


def get_chat_id(update: Update) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    for attr in ("group_id", "thread_id", "conversation_id"):
        val = getattr(msg, attr, None) or getattr(chat, attr, None)
        if val is not None:
            return str(val)

    sender_id = extract_sender_id(update)
    if sender_id:
        return sender_id

    return "default"


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def _detect_mime_type(data: bytes, url_or_name: str = "") -> str | None:
    if not data:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    lowered = (url_or_name or "").lower()
    if ".png" in lowered:
        return "image/png"
    if ".webp" in lowered:
        return "image/webp"
    if ".jpg" in lowered or ".jpeg" in lowered:
        return "image/jpeg"
    return None


def _download_image_bytes(url: str) -> tuple[bytes | None, str | None]:
    if not url:
        return None, None
    try:
        headers = {"Authorization": f"Bearer {ZALO_TOKEN}"} if "zalo" in url.lower() else {}
        resp = requests.get(url, headers=headers, timeout=20)
        if not resp.ok or not resp.content:
            return None, None
        header_mime = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if header_mime in {"image/jpeg", "image/jpg"}:
            mime = "image/jpeg"
        elif header_mime == "image/png":
            mime = "image/png"
        elif header_mime == "image/webp":
            mime = "image/webp"
        else:
            mime = _detect_mime_type(resp.content, url)
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            return None, None
        return resp.content, mime
    except Exception as e:
        print(f"[IMAGE DOWNLOAD ERROR] {type(e).__name__}: {e}", flush=True)
        return None, None


def _resolve_file_id_url(file_id: str) -> str | None:
    if not resp.ok or not resp.content:
            print(f"[IMAGE DOWNLOAD FAIL] status={resp.status_code} url={url}", flush=True)
            return None, None
    try:
        resp = requests.get(
            f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/getFile",
            params={"file_id": file_id},
            timeout=15,
        )
        if resp.ok:
            data = resp.json()
            result = data.get("result") or {}
            file_path = result.get("file_path") or result.get("url")
            if isinstance(file_path, str) and file_path:
                if file_path.startswith("http"):
                    return file_path
                return f"https://bot-api.zaloplatforms.com/file/bot{ZALO_TOKEN}/{file_path.lstrip('/')}"
    except Exception as e:
        print(f"[GET FILE ERROR] {type(e).__name__}: {e}", flush=True)
    return None


def _extract_image_from_obj(obj):
    if obj is None:
        return None, None

    if isinstance(obj, list) and obj:
        # Ưu tiên ảnh có kích thước lớn nhất (thường ở cuối danh sách)
        for item in reversed(obj):
            img_bytes, mime = _extract_image_from_obj(item)
            if img_bytes and mime:
                return img_bytes, mime
        return None, None

    if isinstance(obj, dict):
        for key in ("url", "file_url", "image_url", "download_url"):
            val = obj.get(key)
            if isinstance(val, str) and val.startswith("http"):
                img_bytes, mime = _download_image_bytes(val)
                if img_bytes and mime:
                    return img_bytes, mime

        b64_val = obj.get("base64") or obj.get("data")
        if isinstance(b64_val, str) and b64_val:
            try:
                raw = base64.b64decode(b64_val.split(",")[-1])
                mime = _detect_mime_type(raw, obj.get("mime_type") or obj.get("file_name") or "")
                if mime in {"image/jpeg", "image/png", "image/webp"}:
                    return raw, mime
            except Exception:
                pass

        fid = obj.get("file_id") or obj.get("id")
        if isinstance(fid, str) and fid:
            resolved_url = _resolve_file_id_url(fid)
            if resolved_url:
                img_bytes, mime = _download_image_bytes(resolved_url)
                if img_bytes and mime:
                    return img_bytes, mime
        return None, None

    for attr in ("url", "file_url", "image_url"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val.startswith("http"):
            img_bytes, mime = _download_image_bytes(val)
            if img_bytes and mime:
                return img_bytes, mime

    fid = getattr(obj, "file_id", None)
    if isinstance(fid, str) and fid:
        resolved_url = _resolve_file_id_url(fid)
        if resolved_url:
            img_bytes, mime = _download_image_bytes(resolved_url)
            if img_bytes and mime:
                return img_bytes, mime

    return None, None


def extract_image_and_text(update: Update, raw_data: dict | None = None):
    msg = getattr(update, "message", None)
    text = (
        getattr(msg, "text", None)
        or getattr(msg, "caption", None)
        or ""
    ).strip()

    for attr in ("photo", "photos", "image", "images", "attachment", "attachments", "document"):
        img_bytes, mime = _extract_image_from_obj(getattr(msg, attr, None))
        if img_bytes and mime:
            return text, img_bytes, mime

    if isinstance(raw_data, dict):
        raw_msg = raw_data.get("message") or raw_data.get("data") or raw_data
        if isinstance(raw_msg, dict):
            if not text:
                text = str(raw_msg.get("text") or raw_msg.get("caption") or "").strip()
            for key in ("photo", "photos", "image", "images", "attachment", "attachments", "file"):
                img_bytes, mime = _extract_image_from_obj(raw_msg.get(key))
                if img_bytes and mime:
                    return text, img_bytes, mime

    return text, None, None


def build_contents(state: dict, new_user_text: str, img_bytes: bytes | None = None, mime_type: str | None = None):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]

    user_parts = []
    if img_bytes and mime_type in {"image/jpeg", "image/png", "image/webp"}:
        user_parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
    if new_user_text:
        user_parts.append({"text": new_user_text})
    elif img_bytes:
        user_parts.append({"text": "Phân tích nội dung bức ảnh này và trả lời trực tiếp, rõ ràng."})

    contents.append({"role": "user", "parts": user_parts})
    return contents


def generate_ai_reply_auto(
    chat_id: str,
    user_text: str,
    img_bytes: bytes | None = None,
    mime_type: str | None = None,
) -> str:
    state = get_or_init_state(chat_id)
    has_image = bool(img_bytes and mime_type)
    contents = build_contents(state, user_text, img_bytes=img_bytes, mime_type=mime_type)
    candidate_models = MODELS_HARD if is_complex_task(user_text, has_image=has_image) else MODELS_LIGHT
    last_err = None

    for model_name in candidate_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            reply_text = sanitize_reply(raw_text)
            if reply_text:
                history = state["history"]
                saved_user_text = (
                    f"{user_text} [Đã gửi ảnh {mime_type}]".strip() if has_image else user_text
                )
                history.append({"role": "user", "text": saved_user_text})
                history.append({"role": "model", "text": reply_text})
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return sanitize_reply(
        f"{BOT_NAME} đang hơi khựng nhẹ, thử nhắn lại giúp mình sau ít giây hoặc gõ /reset nhé. ({last_err})"
    )


def start(update: Update, context):
    send_reply(
        update,
        f"Mình là {BOT_NAME}. Cứ nhắn tự nhiên đi, cần gì nhắn thẳng, cần làm mới mạch chuyện thì gõ /reset.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_states.pop(chat_id, None)
    send_reply(update, f"Đã reset mạch chat. {BOT_NAME} sẵn sàng tiếp chiêu mới!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    raw_data = context.chat_data.get("_last_raw_payload") if getattr(context, "chat_data", None) else None
    user_text, img_bytes, mime_type = extract_image_and_text(update, raw_data=raw_data)

    if not user_text and not img_bytes:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(
        chat_id,
        user_text,
        img_bytes=img_bytes,
        mime_type=mime_type,
    )

    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(MessageHandler(filters.ALL & ~filters.COMMAND, handle_message))


def register_webhook_with_retry(url: str, secret_token: str, retries: int = 3, timeout: int = 30):
    if not url:
        return False, "Chưa cấu hình biến môi trường WEBHOOK_URL"

    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/setWebhook"
    payload = {"url": url, "secret_token": secret_token}
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(api_url, json=payload, timeout=timeout)
            return resp.ok, f"Lần {attempt} -> HTTP {resp.status_code}: {resp.text}"
        except Exception as e:
            last_error = f"Lần {attempt} -> {type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(2 * attempt)

    return False, f"Thất bại sau {retries} lần thử ({last_error})"


@app.route("/", methods=["GET"])
def index():
    return f"{BOT_NAME} AI Bot is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        update = Update.de_json(data, bot)
        if update is not None:
            if not getattr(getattr(update, "message", None), "text", None):
                print(f"[RAW UPDATE NO TEXT] {data}", flush=True)
            chat_id = get_chat_id(update)
        if update is not None:
            chat_id = get_chat_id(update)
            if getattr(dispatcher, "chat_data", None) is not None:
                dispatcher.chat_data[chat_id]["_last_raw_payload"] = data
            run_async_or_sync(dispatcher.process_update(update))
        return "ok", 200
    except Exception as e:
        print(f"[WEBHOOK ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return "ok", 200


@app.route("/set-webhook", methods=["GET"])
def set_webhook_route():
    ok, detail = register_webhook_with_retry(WEBHOOK_URL, WEBHOOK_SECRET)
    status_code = 200 if ok else 500
    return detail, status_code


def _auto_setup_webhook_background():
    if AUTO_SET_WEBHOOK and WEBHOOK_URL:
        time.sleep(3)
        ok, detail = register_webhook_with_retry(WEBHOOK_URL, WEBHOOK_SECRET)
        print(f"[AUTO WEBHOOK] ok={ok} | {detail}", flush=True)


threading.Thread(target=_auto_setup_webhook_background, daemon=True).start()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8443))
    app.run(host="0.0.0.0", port=port)
