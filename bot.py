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
from zalo_bot import Bot, Update
from zalo_bot.ext import Dispatcher, CommandHandler, MessageHandler, filters

ZALO_TOKEN = os.environ.get("ZALO_BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "zalo-bot-secret-token").strip()
AUTO_SET_WEBHOOK = os.environ.get("AUTO_SET_WEBHOOK", "true").lower() == "true"

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Giữ model 3.5 làm mặc định nhanh/nhẹ, kèm các model dự phòng cho nhiệm vụ khó hoặc khi quá tải
LIGHT_MODELS = [
    m.strip()
    for m in os.environ.get("LIGHT_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]
HARD_MODELS = [
    m.strip()
    for m in os.environ.get("HARD_MODELS", "gemini-2.5-pro,gemini-2.5-flash,gemini-3.5-flash-lite").split(",")
    if m.strip()
]

# Giới hạn tài nguyên: tối đa 10 lượt hội thoại/chat và tối đa 40 phòng chat trong RAM
MAX_HISTORY_TURNS = 10
MAX_CHATS_IN_MEMORY = 40
MAX_ZALO_CHUNK = 1750

SYSTEM_INSTRUCTION = f"""Bạn tên là {BOT_NAME}, một trợ lý AI mini thông minh hoạt động trên Zalo.
Tính cách & phong cách:
- Tấu hài, dí dỏm, bắt trend nhẹ nhàng, trêu đùa vui vẻ với các thành viên trong nhóm chat nhưng không thô tục, không xúc phạm.
- Dùng trí tuệ và tư duy logic làm gốc để giải quyết mọi yêu cầu (từ tán gẫu, tấu hài đến lập trình, tính toán, phân tích, giải bài khó).
- Với câu hỏi hoặc câu trêu đùa đơn giản: trả lời ngắn gọn, súc tích, đúng trọng tâm, không dài dòng.
- Với nhiệm vụ khó hoặc yêu cầu chi tiết: suy nghĩ kỹ, trình bày rõ ràng, từng bước để giải quyết trọn vẹn.
- Quy tắc bắt buộc: KHÔNG BAO GIỜ nhắc tới tên "Gemini" hay "Google" trong câu trả lời; nếu ai hỏi bạn là ai hoặc dùng nền tảng gì, hãy tự nhận mình là {BOT_NAME} (trợ lý AI).
- Giữ mạch trò chuyện tự nhiên theo lịch sử hội thoại hiện tại."""

# Lưu lịch sử gọn nhẹ: {chat_id: [{"role": "user"|"model", "text": "..."}]}
conversation_history = {}
app = Flask(__name__)

HARD_KEYWORDS = [
    "code", "lập trình", "bug", "lỗi", "thuật toán", "tính", "giải", "chứng minh",
    "phân tích", "so sánh", "thiết kế", "kiến trúc", "tối ưu", "viết hàm", "script",
    "công thức", "mạch", "đồ án", "báo cáo", "chi tiết", "giải thích sâu", "hướng dẫn"
]


def is_hard_task(text: str) -> bool:
    lower = text.lower()
    if len(text) > 220 or "```" in text:
        return True
    return any(kw in lower for kw in HARD_KEYWORDS)


def sanitize_reply(text: str) -> str:
    # Đảm bảo không lọt tên nhà cung cấp nền tảng ra tin nhắn gửi trên Zalo
    cleaned = re.sub(r"\bgemini\b", BOT_NAME, text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bgoogle\b", "hệ thống", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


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

    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None and getattr(user, "id", None) is not None:
        return str(user.id)

    return "default"


def get_sender_name(update: Update) -> str:
    msg = getattr(update, "message", None)
    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None:
        return (
            getattr(user, "display_name", None)
            or getattr(user, "first_name", None)
            or "đồng chí"
        )
    return "đồng chí"


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def build_contents(chat_id: str, new_user_text: str):
    history = conversation_history.get(chat_id, [])
    recent = history[-(MAX_HISTORY_TURNS * 2) :]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": [{"text": new_user_text}]})
    return contents


def trim_memory(active_chat_id: str):
    if len(conversation_history) <= MAX_CHATS_IN_MEMORY:
        return
    for k in list(conversation_history.keys()):
        if k != active_chat_id:
            conversation_history.pop(k, None)
            if len(conversation_history) <= MAX_CHATS_IN_MEMORY:
                break


def generate_ai_reply(chat_id: str, sender_name: str, user_text: str) -> str:
    hard = is_hard_task(user_text)
    model_queue = HARD_MODELS if hard else LIGHT_MODELS

    # Loại bỏ trùng tên model giữ nguyên thứ tự ưu tiên
    ordered_models = list(dict.fromkeys(model_queue + LIGHT_MODELS + HARD_MODELS))

    style_hint = (
        f"[Người nhắn: {sender_name} | Mức độ: {'NHIỆM VỤ KHÓ - giải kỹ, mạch lạc' if hard else 'ĐƠN GIẢN - trả lời gọn, tấu hài có duyên'}]\n"
        f"{user_text}"
    )
    contents = build_contents(chat_id, style_hint)
    last_err = ""

    for model_name in ordered_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            if raw_text:
                reply_text = sanitize_reply(raw_text)
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": f"{sender_name}: {user_text}"})
                history.append({"role": "model", "text": reply_text})
                if len(history) > MAX_HISTORY_TURNS * 2:
                    conversation_history[chat_id] = history[-(MAX_HISTORY_TURNS * 2) :]
                trim_memory(chat_id)
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        f"Ơ kìa, {BOT_NAME} đang hơi 'đơ' nhẹ vì mạng hoặc lượt gọi đang căng. "
        f"Bạn nhắn lại phát nữa hoặc gõ /reset nhé! ({last_err})"
    )


def start(update: Update, context):
    user_name = get_sender_name(update)
    send_reply(
        update,
        f"Chào {user_name}! {BOT_NAME} đã lên sóng, sẵn sàng tấu hài cùng nhóm và cân mọi kèo khó! "
        "Cần xóa trí nhớ cũ thì gõ /reset nhé.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, f"Xóa sạch bộ nhớ cũ rồi nhé! {BOT_NAME} lại như tờ giấy trắng tinh.")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)
    sender_name = get_sender_name(update)
    reply_text = generate_ai_reply(chat_id, sender_name, user_text)

    # Tự động chia đoạn để gửi trọn vẹn câu trả lời dài lên Zalo mà không lỗi giới hạn ký tự
    for i in range(0, len(reply_text), MAX_ZALO_CHUNK):
        chunk = reply_text[i : i + MAX_ZALO_CHUNK]
        send_reply(update, chunk)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))


def register_webhook_with_retry(url: str, secret_token: str, retries: int = 3, timeout: int = 30):
    if not url:
        return False, "Chưa cấu hình biến môi trường WEBHOOK_URL"

    api_url = f"[https://bot-api.zaloplatforms.com/bot](https://bot-api.zaloplatforms.com/bot){ZALO_TOKEN}/setWebhook"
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
