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

# Danh sách model ưu tiên: gặp lỗi/quá tải/hết quota sẽ tự chuyển sang model kế tiếp
MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI thông minh, thân thiện và phản hồi tự nhiên như ChatGPT hoặc Gemini "
    "trên ứng dụng nhắn tin Zalo. "
    "Quy tắc trả lời:\n"
    "- Giữ mạch hội thoại liền mạch, nhớ ngữ cảnh các tin nhắn trước trong cùng cuộc trò chuyện.\n"
    "- Trả lời rõ ràng, đi thẳng vào trọng tâm, chia ý hoặc gạch đầu dòng ngắn gọn khi cần để dễ đọc trên điện thoại.\n"
    "- Không dùng bảng Markdown phức tạp hoặc quá nhiều ký tự trang trí rối mắt gây khó đọc trên Zalo.\n"
    "- Khi người dùng hỏi nối tiếp ('thế còn...', 'giải thích rõ hơn', 'sửa lại đoạn đó'), hãy hiểu đúng ý đang nói tới."
)

# Lưu lịch sử hội thoại theo chat_id: [{"role": "user"|"model", "text": "..."}]
chat_histories = {}
MAX_HISTORY_TURNS = 20  # Giữ tối đa 20 lượt trao đổi gần nhất để phản hồi nhanh & nhẹ RAM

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


def clean_text_for_zalo(text: str) -> str:
    # Làm sạch bớt ký tự markdown nặng để hiển thị đẹp trên Zalo
    text = text.replace("**", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def send_reply(update: Update, text: str):
    if not update or not getattr(update, "message", None):
        return
    clean = clean_text_for_zalo(text)
    if not clean:
        return

    chunk_size = 1600
    for i in range(0, len(clean), chunk_size):
        part = clean[i : i + chunk_size]
        try:
            run_async_or_sync(update.message.reply_text(part))
            time.sleep(0.2)
        except Exception as e:
            print(f"[SEND ERROR] {type(e).__name__}: {e}", flush=True)


def build_contents_with_history(chat_id: str, new_user_text: str):
    history = chat_histories.get(chat_id, [])
    # Cắt bớt lịch sử nếu quá dài
    trimmed = history[-(MAX_HISTORY_TURNS * 2) :]

    contents = []
    for item in trimmed:
        contents.append(
            {
                "role": item["role"],
                "parts": [{"text": item["text"]}],
            }
        )
    contents.append(
        {
            "role": "user",
            "parts": [{"text": new_user_text}],
        }
    )
    return contents


def ask_gemini_with_fallback(chat_id: str, user_text: str) -> str:
    contents = build_contents_with_history(chat_id, user_text)
    errors = []

    for model_name in MODELS:
        for attempt in range(1, 3):
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config={
                        "system_instruction": SYSTEM_INSTRUCTION,
                        "temperature": 0.7,
                    },
                )
                reply = (getattr(response, "text", None) or "").strip()
                if reply:
                    # Chỉ lưu vào lịch sử khi gọi thành công
                    history = chat_histories.setdefault(chat_id, [])
                    history.append({"role": "user", "text": user_text})
                    history.append({"role": "model", "text": reply})
                    chat_histories[chat_id] = history[-(MAX_HISTORY_TURNS * 2) :]
                    return reply
                errors.append(f"{model_name} (lần {attempt}): phản hồi rỗng")
            except Exception as e:
                err_msg = f"{model_name} (lần {attempt}): {type(e).__name__}: {e}"
                print(f"[GEMINI RETRY] {err_msg}", flush=True)
                errors.append(err_msg)
                time.sleep(1.5 * attempt)

    raise RuntimeError(" | ".join(errors[-3:]))


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Chào {user_name}! Mình là trợ lý AI trên Zalo.\n"
        "- Nhắn tin trực tiếp để hỏi đáp, viết code, dịch thuật hoặc trò chuyện nối tiếp.\n"
        "- Gõ /reset nếu muốn xóa ngữ cảnh và bắt đầu chủ đề mới.\n"
        "- Gõ /help để xem hướng dẫn nhanh.",
    )


def help_command(update: Update, context):
    send_reply(
        update,
        "Hướng dẫn sử dụng:\n"
        "1. Nhắn câu hỏi bất kỳ — mình sẽ nhớ các tin nhắn trước đó để trả lời tiếp.\n"
        "2. Gõ /reset để làm mới cuộc trò chuyện khi đổi sang chủ đề khác.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_histories.pop(chat_id, None)
    send_reply(update, "Đã xóa ngữ cảnh cũ. Bạn muốn hỏi hoặc trao đổi chủ đề gì tiếp theo?")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)

    try:
        reply_text = ask_gemini_with_fallback(chat_id, user_text)
        send_reply(update, reply_text)
    except Exception as e:
        print(f"[AI FINAL ERROR] {type(e).__name__}: {e}", flush=True)
        send_reply(
            update,
            "Hiện tại AI đang hơi quá tải hoặc gặp lỗi kết nối tạm thời. "
            "Bạn đợi vài giây rồi nhắn lại giúp mình nhé (hoặc gõ /reset nếu cần làm mới).",
        )


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("help", help_command))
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
