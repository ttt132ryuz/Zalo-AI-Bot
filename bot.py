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
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))  # 8MB

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn giao tiếp tự nhiên, thoải mái, lanh lợi và hơi tấu hài trên Zalo. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. Tuyệt đối KHÔNG nhắc đến tên 'Gemini' hay tự nhận mình là Gemini trong bất kỳ câu trả lời nào.\n"
    "2. Trả lời trực tiếp vào trọng tâm, KHÔNG dài dòng, lan man hay mở đầu rườm rà.\n"
    "3. Câu hỏi đơn giản trả lời ngắn gọn, súc tích; nhiệm vụ khó giải quyết rõ ràng, đủ ý nhưng gọn.\n"
    "4. Quan sát và học cách nói chuyện, cách xưng hô, sắc thái vui vẻ của các thành viên trong nhóm "
    "từ lịch sử trò chuyện để hòa nhập, giao tiếp thoải mái và tấu hài tự nhiên cùng cả nhóm.\n"
    "5. Khi người dùng gửi ảnh, hãy quan sát kỹ nội dung ảnh và trả lời đúng yêu cầu (hoặc mô tả/phân tích ngắn gọn, trúng ý)."
)

# Lưu đầy đủ lịch sử theo chat_id: chat_id -> {"updated_at": float, "history": [...]}
chat_states = {}
# Lưu tạm JSON gốc của request webhook theo thread để hỗ trợ lấy ảnh nếu SDK không map hết trường
webhook_raw_cache = threading.local()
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


def is_complex_task(text: str, has_images: bool = False) -> bool:
    if has_images:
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


def guess_mime_type(url_or_name: str, header_ct: str = "") -> str:
    ct = (header_ct or "").split(";")[0].strip().lower()
    if ct.startswith("image/"):
        return ct
    low = (url_or_name or "").lower()
    if ".png" in low:
        return "image/png"
    if ".webp" in low:
        return "image/webp"
    if ".gif" in low:
        return "image/gif"
    return "image/jpeg"


def download_image_part(url: str, mime_hint: str = ""):
    if not url or not isinstance(url, str):
        return None
    if url.startswith("data:image/"):
        match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", url, re.DOTALL)
        if match:
            raw_bytes = base64.b64decode(match.group(2))
            if len(raw_bytes) <= MAX_IMAGE_BYTES:
                return types.Part.from_bytes(data=raw_bytes, mime_type=match.group(1))
        return None

    headers = {}
    if "zalo" in url and ZALO_TOKEN:
        headers["access_token"] = ZALO_TOKEN

    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    raw_bytes = resp.content
    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return None
    mime = guess_mime_type(url, resp.headers.get("Content-Type", mime_hint))
    return types.Part.from_bytes(data=raw_bytes, mime_type=mime)


def collect_image_candidates_from_obj(obj, out: list):
    if obj is None or len(out) >= 4:
        return
    if isinstance(obj, dict):
        # Kiểm tra base64 trực tiếp nếu có
        for b64_key in ("base64", "image_base64", "data"):
            b64_val = obj.get(b64_key)
            if isinstance(b64_val, str) and len(b64_val) > 100 and not b64_val.startswith("http"):
                try:
                    raw = base64.b64decode(b64_val)
                    if len(raw) <= MAX_IMAGE_BYTES:
                        mime = guess_mime_type(str(obj.get("name", "")), str(obj.get("mime_type", "")))
                        out.append(types.Part.from_bytes(data=raw, mime_type=mime))
                        return
                except Exception:
                    pass

        for u_key in ("url", "file_url", "image_url", "thumb_url", "thumbnail", "src", "download_url"):
            u_val = obj.get(u_key)
            if isinstance(u_val, str) and (u_val.startswith("http") or u_val.startswith("data:image/")):
                part = download_image_part(u_val, str(obj.get("mime_type", "")))
                if part:
                    out.append(part)
                    return

        for v in obj.values():
            collect_image_candidates_from_obj(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            collect_image_candidates_from_obj(item, out)
    else:
        for attr in ("url", "file_url", "image_url", "thumb_url", "thumbnail"):
            u_val = getattr(obj, attr, None)
            if isinstance(u_val, str) and (u_val.startswith("http") or u_val.startswith("data:image/")):
                part = download_image_part(u_val, str(getattr(obj, "mime_type", "") or ""))
                if part:
                    out.append(part)
                    return
        for attr in ("photo", "photos", "attachments", "attachment", "image", "images", "document"):
            sub = getattr(obj, attr, None)
            if sub is not None:
                collect_image_candidates_from_obj(sub, out)


def extract_images_and_text(update: Update):
    msg = getattr(update, "message", None)
    text = ""
    if msg is not None:
        text = (
            getattr(msg, "text", None)
            or getattr(msg, "caption", None)
            or ""
        ).strip()

    raw_data = getattr(webhook_raw_cache, "data", None)
    if not text and isinstance(raw_data, dict):
        m_dict = raw_data.get("message") or raw_data.get("data") or raw_data
        if isinstance(m_dict, dict):
            text = str(m_dict.get("text") or m_dict.get("caption") or "").strip()

    image_parts = []
    try:
        if msg is not None:
            collect_image_candidates_from_obj(msg, image_parts)
        if not image_parts and isinstance(raw_data, dict):
            collect_image_candidates_from_obj(raw_data, image_parts)
    except Exception as e:
        print(f"[IMAGE EXTRACT ERROR] {type(e).__name__}: {e}", flush=True)

    return text, image_parts


def build_contents(state: dict, new_user_text: str, image_parts: list):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]
    prompt_text = new_user_text or ("Hãy xem và phân tích bức ảnh này giúp mình." if image_parts else "")
    parts = []
    if image_parts:
        parts.extend(image_parts)
    if prompt_text:
        parts.append({"text": prompt_text})
    contents.append({"role": "user", "parts": parts})
    return contents


def generate_ai_reply_auto(chat_id: str, user_text: str, image_parts: list = None) -> str:
    image_parts = image_parts or []
    state = get_or_init_state(chat_id)
    contents = build_contents(state, user_text, image_parts)
    candidate_models = MODELS_HARD if is_complex_task(user_text, bool(image_parts)) else MODELS_LIGHT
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
                history_note = user_text if not image_parts else f"[Đã gửi {len(image_parts)} ảnh] {user_text}".strip()
                history = state["history"]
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


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    user_text, image_parts = extract_images_and_text(update)
    if not user_text and not image_parts:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text, image_parts=image_parts)

    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(MessageHandler(~filters.COMMAND, handle_message))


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

        webhook_raw_cache.data = data
        update = Update.de_json(data, bot)
        if update is not None:
            run_async_or_sync(dispatcher.process_update(update))
        return "ok", 200
    except Exception as e:
        print(f"[WEBHOOK ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return "ok", 200
    finally:
        webhook_raw_cache.data = None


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
