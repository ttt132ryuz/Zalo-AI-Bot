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

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = (
    "Bạn là một trợ lý AI thông minh, thân thiện và hữu ích trên Zalo, "
    "trò chuyện tự nhiên như ChatGPT hoặc Gemini. "
    "Nguyên tắc trả lời:\n"
    "1. Trả lời rõ ràng, có chiều sâu, đi thẳng vào trọng tâm nhưng vẫn giải thích dễ hiểu.\n"
    "2. Giữ mạch hội thoại xuyên suốt các tin nhắn trước đó; nếu câu hỏi còn mơ hồ thì hỏi lại ngắn gọn để làm rõ.\n"
    "3. Không dùng ký tự Markdown thô như **, ##, ### hay dấu ``` bao quanh code vì ứng dụng Zalo hiển thị văn bản thuần; "
    "hãy dùng xuống dòng, dấu gạch đầu dòng '-' hoặc đánh số '1.' để trình bày sạch đẹp.\n"
    "4. Khi người dùng hỏi có biết họ không, hãy nói rõ là bạn chỉ nhớ những gì đã trao đổi trong đoạn chat này "
    "chứ không tự truy cập tài khoản cá nhân bên ngoài nếu họ chưa cung cấp."
)

chat_sessions = {}
app = Flask(__name__)


def clean_for_zalo(text: str) -> str:
    """Làm sạch các ký tự Markdown thô để hiển thị gọn trên Zalo."""
    cleaned = text.replace("**", "").replace("__", "").replace("```", "")
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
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


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def get_or_create_chat(chat_id: str):
    if chat_id not in chat_sessions:
        chat_sessions[chat_id] = ai_client.chats.create(
            model=MODEL_NAME,
            config={"system_instruction": SYSTEM_INSTRUCTION},
        )
    return chat_sessions[chat_id]


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Chào {user_name}! Mình là trợ lý AI trên Zalo.\n"
        "Bạn có thể hỏi đáp, nhờ giải thích, viết code, lên ý tưởng hoặc trò chuyện tiếp nối như ChatGPT/Gemini.\n"
        "Gõ /reset nếu muốn bắt đầu một cuộc trò chuyện mới hoàn toàn nhé.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_sessions.pop(chat_id, None)
    send_reply(update, "Đã làm mới cuộc trò chuyện. Bạn muốn trao đổi chủ đề gì tiếp theo?")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)

    try:
        chat = get_or_create_chat(chat_id)
        response = chat.send_message(user_text)
        raw_reply = (response.text or "").strip()
        reply_text = clean_for_zalo(raw_reply) if raw_reply else "Mình chưa tạo được câu trả lời, bạn thử gửi lại nhé."
    except Exception as e:
        print(f"[GEMINI ERROR] {type(e).__name__}: {e}", flush=True)
        reply_text = f"Xin lỗi, lúc này mình gặp sự cố khi kết nối AI: {e}"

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
    return "Zalo AI Bot is running!", 200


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
