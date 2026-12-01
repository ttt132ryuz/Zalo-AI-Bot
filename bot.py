import asyncio
import inspect
import os
import threading
import time
import traceback
import requests
from flask import Flask, request
from google import genai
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

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip() or "Thouser"

# Vẫn giữ model 3.5 làm ưu tiên mặc định và ghép các model dự phòng có sẵn
MODELS_LIGHT = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_LIGHT",
        "gemini-3.5-flash-lite,gemini-2.5-flash-lite,gemini-2.5-flash",
    ).split(",")
    if m.strip()
]

MODELS_COMPLEX = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_COMPLEX",
        "gemini-2.5-pro,gemini-2.5-flash,gemini-3.5-flash-lite,gemini-2.5-flash-lite",
    ).split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = int(os.environ.get("MAX_HISTORY_TURNS", "14"))
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "100"))
SESSION_TTL_SECONDS = int(os.environ.get("SESSION_TTL_SECONDS", "7200"))

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn là một trợ lý thông minh dùng tư duy logic và suy luận làm gốc "
    "để giải quyết mọi yêu cầu từ dễ đến khó. "
    "Tính cách của bạn thoải mái, thân thiện, hài hước kiểu 'tấu hài' duyên dáng, trò chuyện tự nhiên "
    "như bạn bè trong nhóm chat nhưng vẫn chuẩn xác khi xử lý việc khó. "
    "Trong cuộc trò chuyện nhóm, hãy chú ý tên người gửi ở đầu mỗi tin nhắn để nhận diện từng thành viên "
    "và tương tác linh hoạt với họ. "
    "Quy tắc quan trọng: Không bao giờ nhắc tới tên thương hiệu nền tảng AI đứng sau bạn. "
    "Với câu hỏi đơn giản hoặc chào hỏi thông thường, hãy trả lời ngắn gọn, súc tích, không lan man. "
    "Với bài toán, code, phân tích hoặc yêu cầu khó, hãy suy luận kỹ từng bước rồi trình bày rõ ràng, "
    "dễ đọc trên Zalo."
)

# Cấu trúc: {chat_id: {"updated_at": float, "history": [{"role": "user"|"model", "text": str}]}}
sessions = {}
sessions_lock = threading.Lock()
app = Flask(__name__)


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


def get_sender_name(update: Update) -> str:
    msg = getattr(update, "message", None)
    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None:
        display = getattr(user, "display_name", None)
        if display and str(display).strip():
            return str(display).strip()
        first = (getattr(user, "first_name", None) or "").strip()
        last = (getattr(user, "last_name", None) or "").strip()
        full = f"{first} {last}".strip()
        if full:
            return full
        username = getattr(user, "username", None)
        if username and str(username).strip():
            return str(username).strip()
    return "Thành viên"


def is_group_chat(update: Update) -> bool:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    chat_type = str(getattr(chat, "type", "") or "").lower()
    return any(k in chat_type for k in ("group", "supergroup", "channel"))


def get_chat_id(update: Update) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None and getattr(user, "id", None) is not None:
        return str(user.id)

    return "default"


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def cleanup_sessions_locked(now: float):
    expired = [
        cid
        for cid, data in sessions.items()
        if now - data.get("updated_at", now) > SESSION_TTL_SECONDS
    ]
    for cid in expired:
        sessions.pop(cid, None)

    if len(sessions) > MAX_SESSIONS:
        ordered = sorted(sessions.items(), key=lambda kv: kv[1].get("updated_at", 0))
        for cid, _ in ordered[: len(sessions) - MAX_SESSIONS]:
            sessions.pop(cid, None)


def is_complex_task(text: str) -> bool:
    lowered = text.lower()
    complex_keywords = (
        "code",
        "lập trình",
        "thuật toán",
        "phân tích",
        "so sánh",
        "giải thích chi tiết",
        "thiết kế",
        "kiến trúc",
        "tính toán",
        "công thức",
        "viết hàm",
        "sửa lỗi",
        "debug",
        "tối ưu",
        "báo cáo",
        "tổng hợp",
        "lên kế hoạch",
        "dịch",
        "chứng minh",
    )
    return len(text) > 160 or text.count("\n") >= 2 or any(k in lowered for k in complex_keywords)


def build_contents(chat_id: str, formatted_user_text: str):
    now = time.time()
    with sessions_lock:
        cleanup_sessions_locked(now)
        entry = sessions.get(chat_id)
        history = entry["history"] if entry else []
        recent = history[-MAX_HISTORY_TURNS:]

    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in recent]
    contents.append({"role": "user", "parts": [{"text": formatted_user_text}]})
    return contents


def save_turn(chat_id: str, formatted_user_text: str, reply_text: str):
    now = time.time()
    with sessions_lock:
        cleanup_sessions_locked(now)
        entry = sessions.setdefault(chat_id, {"updated_at": now, "history": []})
        entry["updated_at"] = now
        entry["history"].append({"role": "user", "text": formatted_user_text})
        entry["history"].append({"role": "model", "text": reply_text})
        max_items = MAX_HISTORY_TURNS * 2
        if len(entry["history"]) > max_items:
            entry["history"] = entry["history"][-max_items:]


def generate_ai_reply(chat_id: str, formatted_user_text: str, raw_text: str) -> str:
    complex_mode = is_complex_task(raw_text)
    candidate_models = MODELS_COMPLEX if complex_mode else MODELS_LIGHT

    # Loại bỏ trùng lặp nhưng giữ đúng thứ tự ưu tiên
    seen = set()
    ordered_models = []
    for m in candidate_models + MODELS_LIGHT + MODELS_COMPLEX:
        if m not in seen:
            seen.add(m)
            ordered_models.append(m)

    contents = build_contents(chat_id, formatted_user_text)
    config = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "max_output_tokens": 1400 if complex_mode else 450,
        "temperature": 0.75,
    }

    last_err = None
    for model_name in ordered_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                save_turn(chat_id, formatted_user_text, reply_text)
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        f"Ối, {BOT_NAME} đang hơi lag nhẹ nên chưa bắt kịp ý này. "
        "Bạn nhắn lại giúp mình hoặc gõ /reset rồi thử lại nhé!"
    )


def start(update: Update, context):
    sender = get_sender_name(update)
    send_reply(
        update,
        f"Chào {sender}! Mình là {BOT_NAME} đây. Hỏi nhanh đáp gọn hay nhờ giải bài khó "
        "cứ nhắn thẳng, cần làm lại từ đầu thì gõ /reset nhé!",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    with sessions_lock:
        sessions.pop(chat_id, None)
    send_reply(update, f"Xong nha! {BOT_NAME} đã xóa sạch trí nhớ đoạn cũ, lên kèo chủ đề mới thôi.")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    raw_text = update.message.text.strip()
    if not raw_text:
        return

    chat_id = get_chat_id(update)
    sender = get_sender_name(update)
    group_flag = "Nhóm chat" if is_group_chat(update) else "Chat riêng"
    formatted_input = f"[{group_flag} | Người gửi: {sender}]: {raw_text}"

    reply_text = generate_ai_reply(chat_id, formatted_input, raw_text)

    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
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
    return f"{BOT_NAME} Zalo Bot is running!", 200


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
