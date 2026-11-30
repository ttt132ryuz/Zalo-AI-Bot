import asyncio
import inspect
import os
from flask import Flask, request
from google import genai
from zalo_bot import Bot, Update
from zalo_bot.ext import Dispatcher, CommandHandler, MessageHandler, filters

ZALO_TOKEN = os.environ.get("ZALO_BOT_TOKEN")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")
WEBHOOK_URL = os.environ.get("WEBHOOK_URL")  # Ví dụ: https://zalo-ai-bot-jwc8.onrender.com/webhook
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "zalo-bot-secret-token")

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI hữu ích trên Zalo. Trả lời rõ ràng, tự nhiên, "
    "ngắn gọn vừa đủ đọc trên điện thoại và giữ mạch hội thoại theo lịch sử."
)

# Lưu phiên trò chuyện theo từng chat_id
chat_sessions = {}
app = Flask(__name__)


def run_if_awaitable(result):
    if inspect.isawaitable(result):
        return asyncio.run(result)
    return result


def get_or_create_chat(chat_id: str):
    if chat_id not in chat_sessions:
        chat_sessions[chat_id] = ai_client.chats.create(
            model=MODEL_NAME,
            config={"system_instruction": SYSTEM_INSTRUCTION},
        )
    return chat_sessions[chat_id]


def start(update: Update, context):
    user_name = (
        update.effective_user.display_name
        if update.effective_user and update.effective_user.display_name
        else "bạn"
    )
    run_if_awaitable(
        update.message.reply_text(
            f"Xin chào {user_name}! Tôi là trợ lý AI chạy 24/7 trên Zalo. "
            "Bạn cứ nhắn tin bình thường để trò chuyện, hoặc gõ /reset để xóa ngữ cảnh cũ."
        )
    )


def reset_chat(update: Update, context):
    chat_id = str(update.effective_chat.id)
    chat_sessions.pop(chat_id, None)
    run_if_awaitable(
        update.message.reply_text("Đã xóa lịch sử hội thoại. Chúng ta bắt đầu chủ đề mới nhé!")
    )


def handle_message(update: Update, context):
    if not update.message or not update.message.text:
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = str(update.effective_chat.id)

    try:
        chat = get_or_create_chat(chat_id)
        response = chat.send_message(user_text)
        reply_text = (response.text or "").strip() or "Mình chưa tạo được câu trả lời, bạn thử lại nhé."
    except Exception as e:
        reply_text = f"Lỗi khi gọi AI: {e}"

    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        run_if_awaitable(update.message.reply_text(reply_text[i : i + chunk_size]))


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))


@app.route("/", methods=["GET"])
def index():
    return "Zalo AI Bot is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    update = Update.de_json(request.get_json(force=True), bot)
    run_if_awaitable(dispatcher.process_update(update))
    return "ok", 200


@app.route("/set-webhook", methods=["GET"])
def set_webhook():
    if not WEBHOOK_URL:
        return "Chưa cấu hình biến môi trường WEBHOOK_URL", 400
    try:
        run_if_awaitable(bot.set_webhook(url=WEBHOOK_URL, secret_token=WEBHOOK_SECRET))
        return f"Đã đăng ký Webhook thành công: {WEBHOOK_URL}", 200
    except Exception as e:
        return f"Lỗi khi gọi set_webhook: {type(e).__name__}: {e}", 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8443))
    app.run(host="0.0.0.0", port=port)
