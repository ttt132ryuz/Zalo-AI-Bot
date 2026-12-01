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

BOT_NAME = os.environ.get("BOT_NAME", "Mít").strip() or "Mít"

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Giữ model 3.5 làm ưu tiên đầu cùng danh sách dự phòng (có thể ghi đè qua biến môi trường GEMINI_MODELS)
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Giới hạn tài nguyên: tối đa 12 lượt gần nhất mỗi chat và tối đa 30 chat trong RAM
MAX_HISTORY_TURNS = 12
MAX_ACTIVE_CHATS = 30
ZALO_MSG_CHUNK_SIZE = 1800

SYSTEM_INSTRUCTION = f"""Bạn tên là {BOT_NAME}, một trợ lý thông minh, tấu hài nhẹ nhàng, duyên dáng và giao tiếp thoải mái, tự nhiên như anh em/bạn bè trong nhóm chat.

Nguyên tắc cốt lõi:
1. Suy luận làm gốc: Phân tích kỹ đề bài, logic, kỹ thuật hoặc yêu cầu khó trước khi chốt đáp án; với việc khó thì giải từng bước rõ ràng, thực tế.
2. Độ dài linh hoạt: Với câu hỏi đơn giản, chào hỏi, đùa vui hoặc hỏi nhanh -> trả lời ngắn gọn, gọn gàng, không lan man dài dòng. Chỉ viết dài khi nhiệm vụ thực sự phức tạp hoặc người dùng yêu cầu chi tiết.
3. Giao tiếp nhóm chat: Trong nhóm có nhiều thành viên, hãy chú ý tên người đang nhắn (được đính kèm dạng [Tên người gửi]: ...), phản hồi tự nhiên, hài hước vừa phải, không sến súa hay giáo điều.
4. Tuyệt đối KHÔNG bao giờ nhắc đến tên nền tảng, hãng công nghệ hay tên model AI tạo ra bạn; luôn giữ vai {BOT_NAME} nhất quán.
"""

# Lưu lịch sử dạng list các cặp {"role": "user"|"model", "text": "..."} theo chat_id
conversation_history = {}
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


def get_sender_info(update: Update):
    msg = getattr(update, "message", None)
    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    name = (
        getattr(user, "display_name", None)
        or getattr(user, "first_name", None)
        or getattr(user, "username", None)
        or "Thành viên"
    )
    user_id = getattr(user, "id", None)
    return str(name).strip() or "Thành viên", str(user_id) if user_id is not None else ""


def is_group_chat(update: Update) -> bool:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    chat_type = str(getattr(chat, "type", "") or "").lower()
    if chat_type in ("group", "supergroup", "channel"):
        return True
    chat_id = getattr(chat, "id", None)
    _, user_id = get_sender_info(update)
    if chat_id is not None and user_id and str(chat_id) != user_id:
        return True
    return False


def get_chat_id(update: Update) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    _, user_id = get_sender_info(update)
    if user_id:
        return user_id

    return "default"


def prune_old_chats_if_needed():
    while len(conversation_history) > MAX_ACTIVE_CHATS:
        oldest_key = next(iter(conversation_history))
        conversation_history.pop(oldest_key, None)


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def send_long_reply(update: Update, text: str):
    clean = (text or "").strip()
    if not clean:
        return
    for i in range(0, len(clean), ZALO_MSG_CHUNK_SIZE):
        chunk = clean[i : i + ZALO_MSG_CHUNK_SIZE]
        send_reply(update, chunk)
        if i + ZALO_MSG_CHUNK_SIZE < len(clean):
            time.sleep(0.35)


def build_contents(chat_id: str, formatted_user_prompt: str):
    history = conversation_history.get(chat_id, [])
    recent = history[-(MAX_HISTORY_TURNS * 2) :]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": [{"text": formatted_user_prompt}]})
    return contents


def generate_ai_reply_auto(chat_id: str, sender_name: str, group_mode: bool, user_text: str) -> str:
    context_prefix = f"[{sender_name} trong nhóm]" if group_mode else f"[{sender_name}]"
    formatted_prompt = f"{context_prefix}: {user_text}"
    contents = build_contents(chat_id, formatted_prompt)
    last_err = None

    for model_name in MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                # Đưa chat_id lên cuối để giữ các cuộc trò chuyện mới nhất
                if chat_id in conversation_history:
                    existing = conversation_history.pop(chat_id)
                else:
                    existing = []
                existing.append({"role": "user", "text": formatted_prompt})
                existing.append({"role": "model", "text": reply_text})
                conversation_history[chat_id] = existing[-(MAX_HISTORY_TURNS * 2) :]
                prune_old_chats_if_needed()
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        f"Ơ {sender_name}, {BOT_NAME} đang hơi lag xíu nên chưa bắt kịp ý, "
        f"bạn nhắn lại giúp {BOT_NAME} hoặc gõ /reset nhé."
    )


def start(update: Update, context):
    sender_name, _ = get_sender_info(update)
    send_reply(
        update,
        f"Chào {sender_name}! {BOT_NAME} đã lên sóng đây. "
        "Cần hỏi nhanh, giải bài khó hay chém gió nhóm đều gọi mình. Gõ /reset nếu muốn làm mới mạch chuyện nhé!",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    sender_name, _ = get_sender_info(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, f"Ok {sender_name}, {BOT_NAME} đã dọn sạch trí nhớ đoạn cũ. Vào chủ đề mới thôi!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    sender_name, _ = get_sender_info(update)
    group_mode = is_group_chat(update)
    chat_id = get_chat_id(update)

    reply_text = generate_ai_reply_auto(chat_id, sender_name, group_mode, user_text)
    send_long_reply(update, reply_text)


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
