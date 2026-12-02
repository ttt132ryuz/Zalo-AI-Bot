import asyncio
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
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))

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


def is_complex_task(text: str) -> bool:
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


def detect_image_mime_type(data: bytes, hint: str = "") -> str:
    hint_lower = (hint or "").lower()
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    if ".png" in hint_lower or "image/png" in hint_lower:
        return "image/png"
    if ".webp" in hint_lower or "image/webp" in hint_lower:
        return "image/webp"
    if ".jpg" in hint_lower or ".jpeg" in hint_lower or "image/jpeg" in hint_lower:
        return "image/jpeg"
    return ""


def _extract_image_sources(message) -> list:
    sources = []
    if not message:
        return sources

    # 1. Thuộc tính photo / photos từ zalo_bot
    for attr in ("photo", "photos", "images", "attachments", "document"):
        val = getattr(message, attr, None)
        if not val:
            continue
        items = val if isinstance(val, (list, tuple)) else [val]
        for item in items:
            if isinstance(item, str):
                sources.append({"url": item, "obj": None, "hint": item})
            elif isinstance(item, dict):
                url = item.get("url") or item.get("file_url") or item.get("link") or ""
                hint = " ".join(
                    str(item.get(k) or "") for k in ("url", "file_url", "mime_type", "type", "name", "filename")
                )
                sources.append({"url": url, "obj": item, "hint": hint})
            else:
                url = (
                    getattr(item, "url", None)
                    or getattr(item, "file_url", None)
                    or getattr(item, "link", None)
                    or ""
                )
                hint = " ".join(
                    str(getattr(item, k, None) or "")
                    for k in ("url", "file_url", "mime_type", "type", "name", "file_name")
                )
                sources.append({"url": url, "obj": item, "hint": hint})

    return sources


def _download_bytes_from_source(src: dict) -> tuple[bytes, str]:
    obj = src.get("obj")
    url = (src.get("url") or "").strip()
    hint = src.get("hint") or url

    # Thử tải qua phương thức của đối tượng zalo_bot nếu có (get_file / download)
    if obj is not None and not isinstance(obj, dict):
        file_id = getattr(obj, "file_id", None) or getattr(obj, "id", None)
        if file_id and hasattr(bot, "get_file"):
            try:
                file_obj = run_async_or_sync(bot.get_file(file_id))
                f_url = getattr(file_obj, "file_path", None) or getattr(file_obj, "url", None) or url
                if hasattr(file_obj, "download_as_bytearray"):
                    raw = bytes(run_async_or_sync(file_obj.download_as_bytearray()))
                    mime = detect_image_mime_type(raw, f"{hint} {f_url}")
                    if mime:
                        return raw[:MAX_IMAGE_BYTES], mime
                if f_url:
                    url = f_url
            except Exception as e:
                print(f"[ZALO IMAGE GET_FILE WARN] {type(e).__name__}: {e}", flush=True)

    if url:
        headers = {}
        if ZALO_TOKEN and "zalo" in url.lower():
            headers["Authorization"] = f"Bearer {ZALO_TOKEN}"
        resp = requests.get(url, headers=headers, timeout=25)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        raw = resp.content[:MAX_IMAGE_BYTES]
        mime = detect_image_mime_type(raw, f"{hint} {url} {content_type}")
        if mime:
            return raw, mime

    return b"", ""


def extract_images_from_update(update: Update) -> list[tuple[bytes, str]]:
    msg = getattr(update, "message", None)
    sources = _extract_image_sources(msg)
    images = []
    for src in sources:
        try:
            raw, mime = _download_bytes_from_source(src)
            if raw and mime in {"image/jpeg", "image/png", "image/webp"}:
                images.append((raw, mime))
        except Exception as e:
            print(f"[ZALO IMAGE DOWNLOAD ERROR] {type(e).__name__}: {e}", flush=True)
    return images


def build_contents(state: dict, new_user_text: str, images: list[tuple[bytes, str]] | None = None):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]

    current_parts = []
    if images:
        for raw_bytes, mime_type in images:
            current_parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime_type))
    if new_user_text:
        current_parts.append(types.Part.from_text(text=new_user_text))

    contents.append({"role": "user", "parts": current_parts})
    return contents


def generate_ai_reply_auto(
    chat_id: str,
    user_text: str,
    images: list[tuple[bytes, str]] | None = None,
) -> str:
    state = get_or_init_state(chat_id)
    effective_prompt = user_text or (
        "Hãy xem, phân tích/tra cứu nội dung ảnh này và trả lời ngắn gọn, trực tiếp."
    )
    contents = build_contents(state, effective_prompt, images=images)
    is_hard = is_complex_task(effective_prompt) or bool(images)
    candidate_models = MODELS_HARD if is_hard else MODELS_LIGHT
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
                history_note = (
                    f"{effective_prompt} [Đã gửi {len(images)} ảnh]" if images else effective_prompt
                )
                history.append({"role": "user", "text": history_note})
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


def _reply_chunked(update: Update, reply_text: str):
    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    images = extract_images_from_update(update)

    if not user_text and not images:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text, images=images)
    _reply_chunked(update, reply_text)


def handle_photo(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    user_text = (getattr(msg, "caption", None) or getattr(msg, "text", None) or "").strip()
    images = extract_images_from_update(update)

    if not images:
        if user_text:
            chat_id = get_chat_id(update)
            reply_text = generate_ai_reply_auto(chat_id, user_text, images=None)
            _reply_chunked(update, reply_text)
        else:
            send_reply(
                update,
                f"{BOT_NAME} chưa đọc được file ảnh này (hỗ trợ JPG, PNG, WEBP). Bạn thử gửi lại ảnh nhé.",
            )
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text, images=images)
    _reply_chunked(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
if hasattr(filters, "PHOTO"):
    dispatcher.add_handler(MessageHandler(filters.PHOTO, handle_photo))
dispatcher.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))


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
