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

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)
MODEL_NAME = "gemini-3.8-flash"

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI thông minh, thân thiện và hữu ích trên Zalo, "
    "trò chuyện tự nhiên giống ChatGPT và Gemini. "
    "Hãy trả lời chính xác, có cấu trúc rõ ràng (dùng gạch đầu dòng hoặc đoạn ngắn khi cần), "
    "giữ mạch hội thoại xuyên suốt theo lịch sử chat và không bịa thông tin."
)

# Lưu lịch sử tin nhắn theo chat_id: list of {"role": "user"|"model", "text": "..."}
conversation_history = {}
history_lock = threading.Lock()
MAX_TURNS = 20  # Giữ tối đa 20 lượt trao đổi gần nhất (40 tin nhắn) cho mỗi chat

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
    if not update or not getattr(update, "message", None) or not text:
        return
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        part = text[i : i + chunk_size]
        run_async_or_sync(update.message.reply_text(part))


def generate_ai_reply(chat_id: str, user_text: str) -> str:
    with history_lock:
        past_turns = list(conversation_history.get(chat_id, []))

    # Tạo phiên chat mới với lịch sử gần nhất để luôn đồng bộ và không lỗi session cũ
    chat = ai_client.chats.create(
        model=MODEL_NAME,
        config={"system_instruction": SYSTEM_INSTRUCTION},
    )

    for turn in past_turns[-(MAX_TURNS * 2) :]:
        try:
            # Nạp ngữ cảnh nhẹ qua lịch sử nếu cần, hoặc gửi gộp ngữ cảnh gọn
            pass
        except Exception:
            pass

    # Xây dựng prompt có kèm lịch sử hội thoại ngắn gọn để giữ mạch ổn định
    if past_turns:
        recent = past_turns[-(MAX_TURNS * 2) :]
        formatted_history = "\n".join(
            [f"{'Người dùng' if item['role'] == 'user' else 'Trợ lý'}: {item['text']}" for item in recent]
        )
        prompt = (
            f"Lịch sử hội thoại gần đây:\n{formatted_history}\n\n"
            f"Tin nhắn mới của người dùng:\n{user_text}\n\n"
            "Hãy trả lời tiếp nối tự nhiên tin nhắn mới nhất."
        )
    else:
        prompt = user_text

    response = chat.send_message(prompt)
    reply_text = (response.text or "").strip() or "Mình chưa tạo được câu trả lời, bạn thử nhắn lại nhé."

    with history_lock:
        turns = conversation_history.setdefault(chat_id, [])
        turns.append({"role": "user", "text": user_text})
        turns.append({"role": "model", "text": reply_text})
        if len(turns) > MAX_TURNS * 2:
            conversation_history[chat_id] = turns[-(MAX_TURNS * 2) :]

    return reply_text


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Chào {user_name}! Mình là trợ lý AI trên Zalo (dùng {MODEL_NAME}).\n\n"
        "Bạn có thể trò chuyện tự nhiên, hỏi đáp, giải thích hoặc lên ý tưởng liên tục như ChatGPT/Gemini.\n"
        "• /reset : Xóa lịch sử, bắt đầu chủ đề mới\n"
        "• /help : Xem hướng dẫn nhanh",
    )


def help_cmd(update: Update, context):
    send_reply(
        update,
        "Hướng dẫn sử dụng:\n"
        "- Nhắn tin bất kỳ để trò chuyện tiếp nối ngữ cảnh.\n"
        "- Gõ /reset khi muốn đổi sang chủ đề hoàn toàn mới.\n"
        "- Nếu câu trả lời dài, bot sẽ tự tách thành nhiều tin nhắn.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    with history_lock:
        conversation_history.pop(chat_id, None)
    send_reply(update, "Đã xóa lịch sử cuộc trò chuyện này. Mình bắt đầu chủ đề mới nhé!")


def _process_message_worker(update: Update, chat_id: str, user_text: str):
    try:
        reply_text = generate_ai_reply(chat_id, user_text)
    except Exception as e:
        print(f"[GEMINI ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        reply_text = (
            "Hiện tại mình gặp chút trục trặc khi kết nối tới AI. "
            "Bạn thử gửi lại tin nhắn sau ít giây nhé!"
        )

    try:
        send_reply(update, reply_text)
    except Exception as e:
        print(f"[SEND REPLY ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)

    # Chạy xử lý AI + gửi tin nhắn ở luồng riêng để webhook trả về 200 OK ngay
    threading.Thread(
        target=_process_message_worker,
        args=(update, chat_id, user_text),
        daemon=True,
    ).start()


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("help", help_cmd))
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
