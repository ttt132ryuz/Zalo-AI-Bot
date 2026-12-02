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
    "4. Khi người dùng gửi ảnh (JPG/PNG), hãy quan sát kỹ, phân tích/tra cứu nội dung trong ảnh và trả lời đúng yêu cầu.\n"
    "5. Quan sát và học cách nói chuyện, cách xưng hô, sắc thái vui vẻ của các thành viên trong nhóm "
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


def detect_image_mime_type(data: bytes, filename_or_url: str = "") -> str | None:
    if not data:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    low_name = (filename_or_url or "").lower()
    if low_name.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low_name.endswith(".png"):
        return "image/png"
    return None


def _collect_image_candidates(obj) -> list[dict]:
    candidates = []
    if obj is None:
        return candidates

    if isinstance(obj, dict):
        url = obj.get("url") or obj.get("file_url") or obj.get("image_url") or obj.get("download_url")
        file_id = obj.get("file_id") or obj.get("id")
        mime = str(obj.get("mime_type") or obj.get("mimetype") or obj.get("type") or "").lower()
        name = str(obj.get("file_name") or obj.get("name") or url or "")
        if url or (file_id and ("image" in mime or name.lower().endswith((".jpg", ".jpeg", ".png")))):
            candidates.append({"url": url, "file_id": file_id, "name": name})
        for v in obj.values():
            if isinstance(v, (dict, list)):
                candidates.extend(_collect_image_candidates(v))
    elif isinstance(obj, list):
        for item in obj:
            candidates.extend(_collect_image_candidates(item))
    else:
        for attr in ("photo", "photos", "image", "images", "attachment", "attachments", "document", "raw_data"):
            val = getattr(obj, attr, None)
            if val is not None and val is not obj:
                candidates.extend(_collect_image_candidates(val))
        url = (
            getattr(obj, "url", None)
            or getattr(obj, "file_url", None)
            or getattr(obj, "image_url", None)
            or getattr(obj, "download_url", None)
        )
        file_id = getattr(obj, "file_id", None) or getattr(obj, "id", None)
        mime = str(getattr(obj, "mime_type", None) or getattr(obj, "mimetype", None) or "").lower()
        name = str(getattr(obj, "file_name", None) or getattr(obj, "name", None) or url or "")
        if url or (file_id and ("image" in mime or name.lower().endswith((".jpg", ".jpeg", ".png")))):
            candidates.append({"url": url, "file_id": file_id, "name": name})
    return candidates


def _download_bytes_from_file_id(file_id: str) -> tuple[bytes | None, str]:
    # Thử dùng SDK get_file nếu có
    get_file_fn = getattr(bot, "get_file", None)
    if callable(get_file_fn):
        try:
            file_obj = run_async_or_sync(get_file_fn(file_id))
            if file_obj is not None:
                direct_url = (
                    getattr(file_obj, "file_path", None)
                    or getattr(file_obj, "url", None)
                    or getattr(file_obj, "download_url", None)
                )
                if isinstance(file_obj, dict):
                    direct_url = direct_url or file_obj.get("file_path") or file_obj.get("url")
                if direct_url and str(direct_url).startswith("http"):
                    r = requests.get(str(direct_url), timeout=20)
                    if r.ok and len(r.content) <= MAX_IMAGE_BYTES:
                        return r.content, str(direct_url)
                dl_fn = getattr(file_obj, "download_as_bytearray", None) or getattr(
                    file_obj, "download", None
                )
                if callable(dl_fn):
                    raw = run_async_or_sync(dl_fn())
                    if raw is not None:
                        b = bytes(raw)
                        if len(b) <= MAX_IMAGE_BYTES:
                            return b, str(direct_url or "")
        except Exception as e:
            print(f"[IMAGE GET_FILE ERR] {type(e).__name__}: {e}", flush=True)

    # Thử gọi HTTP API getFile của Zalo Bot nếu có
    try:
        api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/getFile"
        resp = requests.post(api_url, json={"file_id": file_id}, timeout=20)
        if resp.ok:
            data = resp.json()
            res = data.get("result") if isinstance(data, dict) else None
            path_or_url = (res or {}).get("file_path") or (res or {}).get("url") or ""
            if path_or_url.startswith("http"):
                img_resp = requests.get(path_or_url, timeout=20)
                if img_resp.ok and len(img_resp.content) <= MAX_IMAGE_BYTES:
                    return img_resp.content, path_or_url
            elif path_or_url:
                file_url = f"https://bot-api.zaloplatforms.com/file/bot{ZALO_TOKEN}/{path_or_url.lstrip('/')}"
                img_resp = requests.get(file_url, timeout=20)
                if img_resp.ok and len(img_resp.content) <= MAX_IMAGE_BYTES:
                    return img_resp.content, file_url
    except Exception as e:
        print(f"[IMAGE HTTP GETFILE ERR] {type(e).__name__}: {e}", flush=True)

    return None, ""


def extract_user_image(update: Update) -> tuple[bytes | None, str | None, str | None]:
    """Trả về (image_bytes, mime_type, error_msg_if_unsupported)."""
    msg = getattr(update, "message", None)
    candidates = _collect_image_candidates(msg)
    if not candidates:
        candidates = _collect_image_candidates(update)

    saw_other_image = False
    for cand in candidates:
        url = cand.get("url")
        file_id = cand.get("file_id")
        name = cand.get("name") or ""
        img_bytes = None
        source_hint = name

        try:
            if url and str(url).startswith("http"):
                headers = {}
                if "zalo" in str(url) and ZALO_TOKEN:
                    headers["Authorization"] = f"Bearer {ZALO_TOKEN}"
                resp = requests.get(str(url), headers=headers, timeout=20)
                if resp.ok and len(resp.content) <= MAX_IMAGE_BYTES:
                    img_bytes = resp.content
                    source_hint = str(url)
            elif file_id:
                img_bytes, downloaded_hint = _download_bytes_from_file_id(str(file_id))
                if downloaded_hint:
                    source_hint = downloaded_hint
        except Exception as e:
            print(f"[IMAGE DOWNLOAD ERR] {type(e).__name__}: {e}", flush=True)
            continue

        if img_bytes:
            mime = detect_image_mime_type(img_bytes, source_hint)
            if mime in {"image/jpeg", "image/png"}:
                return img_bytes, mime, None
            saw_other_image = True

    if saw_other_image:
        return None, None, f"{BOT_NAME} hiện chỉ hỗ trợ phân tích ảnh JPG hoặc PNG thôi nha."
    return None, None, None


def extract_user_text_and_caption(update: Update) -> str:
    msg = getattr(update, "message", None)
    if not msg:
        return ""
    for attr in ("text", "caption", "message", "content"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def build_contents(state: dict, new_user_text: str, image_bytes: bytes | None = None, mime_type: str | None = None):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]

    prompt_text = new_user_text or "Hãy phân tích/tra cứu nội dung ảnh này và trả lời ngắn gọn, rõ ràng."
    if image_bytes and mime_type:
        user_parts = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            types.Part.from_text(text=prompt_text),
        ]
    else:
        user_parts = [{"text": prompt_text}]

    contents.append({"role": "user", "parts": user_parts})
    return contents


def generate_ai_reply_auto(
    chat_id: str,
    user_text: str,
    image_bytes: bytes | None = None,
    mime_type: str | None = None,
) -> str:
    state = get_or_init_state(chat_id)
    has_image = bool(image_bytes and mime_type)
    contents = build_contents(state, user_text, image_bytes=image_bytes, mime_type=mime_type)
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
                logged_user_text = (
                    f"[Ảnh {mime_type}] {user_text}".strip() if has_image else user_text
                )
                history.append({"role": "user", "text": logged_user_text})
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
        f"Mình là {BOT_NAME}. Cứ nhắn chữ hoặc gửi ảnh JPG/PNG đi, cần gì nhắn thẳng, cần làm mới mạch chuyện thì gõ /reset.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_states.pop(chat_id, None)
    send_reply(update, f"Đã reset mạch chat. {BOT_NAME} sẵn sàng tiếp chiêu mới!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    user_text = extract_user_text_and_caption(update)
    image_bytes, mime_type, img_err = extract_user_image(update)

    if img_err and not user_text:
        send_reply(update, img_err)
        return

    if not user_text and not image_bytes:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(
        chat_id,
        user_text,
        image_bytes=image_bytes,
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
