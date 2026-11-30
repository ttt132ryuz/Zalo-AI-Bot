import asyncio
import inspect
import json
import os
import threading
import time
import traceback
from pathlib import Path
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
MODEL_NAME = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI cá nhân thông minh trên Zalo, phong cách tự nhiên, rõ ràng, "
    "giải thích mạch lạc như ChatGPT/Gemini nhưng trình bày gọn gàng, dễ đọc trên điện thoại. "
    "Luôn bám sát lịch sử trò chuyện và trả lời thẳng vào trọng tâm."
)

MAX_HISTORY_TURNS = 24  # Giữ tối đa 24 tin nhắn gần nhất mỗi cuộc trò chuyện
HISTORY_FILE = Path("chat_history.json")
history_lock = threading.Lock()
app = Flask(__name__)


def load_all_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_all_history(data: dict) -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[HISTORY SAVE ERROR] {e}", flush=True)


chat_history_store = load_all_history()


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


def ask_gemini_with_context(chat_id: str, user_text: str) -> str:
    with history_lock:
        turns = list(chat_history_store.get(chat_id, []))

    # Ghép lịch sử cũ + câu hỏi hiện tại thành contents cho Gemini
    contents = []
    for item in turns[-MAX_HISTORY_TURNS:]:
        role = item.get("role")
        text = item.get("text", "")
        if role in ("user", "model") and text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))

    last_err = None
    for attempt in range(1, 4):
        try:
            response = ai_client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.7,
                ),
            )
            reply_text = (response.text or "").strip()
            if not reply_text:
                raise RuntimeError("Model trả về nội dung rỗng")

            with history_lock:
                updated = list(chat_history_store.get(chat_id, []))
                updated.append({"role": "user", "text": user_text})
                updated.append({"role": "model", "text": reply_text})
                chat_history_store[chat_id] = updated[-MAX_HISTORY_TURNS:]
                save_all_history(chat_history_store)

            return reply_text
        except Exception as e:
            last_err = e
            print(f"[GEMINI RETRY {attempt}] {type(e).__name__}: {e}", flush=True)
            if attempt < 3:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"{type(last_err).__name__}: {last_err}")


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI trên Zalo.\n"
        "- Nhắn tin bất kỳ để trò chuyện liên tục (có nhớ ngữ cảnh).\n"
        "- Gõ /reset để bắt đầu đoạn hội thoại mới.\n"
        "- Gõ /help để xem hướng dẫn.",
    )


def help_cmd(update: Update, context):
    send_reply(
        update,
        "Hướng dẫn nhanh:\n"
        "• Cứ nhắn tiếp câu hỏi để mình nhớ mạch trước đó.\n"
        "• /reset: Xóa ngữ cảnh hiện tại.\n"
        "• /start: Hiển thị lời chào.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    with history_lock:
        chat_history_store.pop(chat_id, None)
        save_all_history(chat_history_store)
    send_reply(update, "Đã xóa lịch sử trò chuyện. Chúng ta bắt đầu chủ đề mới nhé!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)

    try:
        reply_text = ask_gemini_with_context(chat_id, user_text)
    except Exception as e:
        print(f"[AI FINAL ERROR] {e}", flush=True)
        reply_text = f"Hiện tại AI đang gặp trục trặc tạm thời ({e}). Bạn thử nhắn lại sau vài giây nhé."

    chunk_size = 1800
    for i in range(0, len(reply_text), chunk_size):
        send_reply(update, reply_text[i : i + chunk_size])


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
