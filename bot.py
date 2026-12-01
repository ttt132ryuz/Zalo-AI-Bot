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

# Danh sách model có sẵn: giữ 3.5-flash-lite và hỗ trợ nâng cấp cho tác vụ khó
MODEL_35_LITE = os.environ.get("GEMINI_MODEL_LITE", "gemini-3.5-flash-lite").strip()
MODELS_LIGHT = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS_LIGHT", f"{MODEL_35_LITE},gemini-2.5-flash").split(",")
    if m.strip()
]
MODELS_HARD = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS_HARD", f"gemini-2.5-pro,gemini-2.5-flash,{MODEL_35_LITE}"
    ).split(",")
    if m.strip()
]

# Cấu hình tiết kiệm tài nguyên RAM & hạn ngạch
MAX_HISTORY_TURNS = 12
MAX_ACTIVE_CHATS = 100
SESSION_TTL_SECONDS = 7200  # Tự xóa phiên chat im ắng quá 2 giờ để giải phóng RAM

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn là một trợ lý AI thông minh, lanh lợi, hơi 'tấu hài' duyên dáng "
    "và thân thiện trên Zalo. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. Tuyệt đối KHÔNG bao giờ nhắc đến tên 'Gemini' hay tự nhận mình là Gemini trong bất kỳ câu trả lời nào.\n"
    "2. Lấy tư duy phân tích và giải quyết vấn đề làm gốc: hiểu đúng ý định, suy luận logic, "
    "giải quyết gọn ghẽ yêu cầu được giao.\n"
    "3. Với câu hỏi đơn giản hoặc chào hỏi thông thường: trả lời ngắn gọn, súc tích, vừa mắt trên điện thoại.\n"
    "4. Với nhiệm vụ khó (code, tính toán, phân tích sâu, giải thích kỹ): trình bày rõ ràng, có cấu trúc "
    "và giải quyết đầy đủ.\n"
    "5. Trong nhóm chat, mỗi tin nhắn có thể kèm thông tin người gửi (ví dụ [Người gửi: Minh | ID: 123]). "
    "Hãy nhận diện từng người trong nhóm để gọi tên, tương tác tự nhiên và trêu đùa/tấu hài hợp tình huống, "
    "nhưng không lố và không lặp lại một kiểu đùa liên tục."
)

# Lưu trạng thái hội thoại: chat_id -> {"updated_at": float, "members": {uid: name}, "history": [...]}
chat_states = {}
app = Flask(__name__)


def sanitize_no_gemini(text: str) -> str:
    if not text:
        return text
    # Thay thế mọi cách viết có chứa 'gemini' (không phân biệt hoa thường)
    cleaned = re.sub(r"\bgemini(?:\s*[-_ ]?\d+(?:\.\d+)?(?:\s*(?:pro|flash|lite|ultra|nano))*)?\b", BOT_NAME, text, flags=re.IGNORECASE)
    return cleaned.strip()


def is_complex_task(text: str) -> bool:
    lowered = text.lower()
    if len(text) > 220:
        return True
    hard_keywords = [
        "code", "lập trình", "chương trình", "hàm", "bug", "lỗi", "thuật toán", "tính toán",
        "phân tích", "so sánh", "thiết kế", "kiến trúc", "giải thích chi tiết", "bài toán",
        "chứng minh", "tối ưu", "viết giúp", "tạo script", "công thức", "mạch", "plc", "esp32",
    ]
    return any(kw in lowered for kw in hard_keywords)


def cleanup_old_chats():
    now = time.time()
    expired_ids = [
        cid
        for cid, state in chat_states.items()
        if now - state.get("updated_at", now) > SESSION_TTL_SECONDS
    ]
    for cid in expired_ids:
        chat_states.pop(cid, None)

    # Nếu vẫn vượt quá số phòng chat tối đa, xóa phòng cũ nhất
    if len(chat_states) > MAX_ACTIVE_CHATS:
        sorted_cids = sorted(
            chat_states.keys(),
            key=lambda k: chat_states[k].get("updated_at", 0),
        )
        for cid in sorted_cids[: len(chat_states) - MAX_ACTIVE_CHATS]:
            chat_states.pop(cid, None)


def get_or_init_state(chat_id: str) -> dict:
    cleanup_old_chats()
    state = chat_states.get(chat_id)
    if state is None:
        state = {
            "updated_at": time.time(),
            "members": {},
            "history": [],
        }
        chat_states[chat_id] = state
    state["updated_at"] = time.time()
    return state


def extract_sender_info(update: Update):
    msg = getattr(update, "message", None)
    user = (
        getattr(update, "effective_user", None)
        or getattr(msg, "from_user", None)
        or getattr(msg, "sender", None)
    )
    sender_id = None
    sender_name = None

    if user is not None:
        uid = getattr(user, "id", None)
        if uid is not None:
            sender_id = str(uid)
        sender_name = (
            getattr(user, "display_name", None)
            or getattr(user, "full_name", None)
            or getattr(user, "name", None)
            or getattr(user, "first_name", None)
            or getattr(user, "username", None)
        )

    if not sender_name and sender_id:
        sender_name = f"Thành viên {sender_id[-4:]}"
    elif not sender_name:
        sender_name = "bạn"

    return sender_id, str(sender_name).strip()


def is_group_chat(update: Update) -> bool:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    chat_type = str(getattr(chat, "type", "") or "").lower()
    if chat_type in {"group", "supergroup", "channel"}:
        return True
    if getattr(msg, "group_id", None) or getattr(chat, "group_id", None):
        return True
    return False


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

    sender_id, _ = extract_sender_info(update)
    if sender_id:
        return sender_id

    return "default"


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        run_async_or_sync(update.message.reply_text(text))


def build_contents(state: dict, formatted_user_text: str):
    history = state.get("history", [])
    recent = history[-(MAX_HISTORY_TURNS * 2) :]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": [{"text": formatted_user_text}]})
    return contents


def generate_ai_reply_auto(chat_id: str, sender_id: str, sender_name: str, in_group: bool, user_text: str) -> str:
    state = get_or_init_state(chat_id)
    members = state["members"]
    if sender_id:
        members[sender_id] = sender_name

    known_members_str = ", ".join(f"{name}" for name in list(members.values())[-15:]) or sender_name
    context_prefix = (
        f"[Bối cảnh: {'Nhóm chat' if in_group else 'Chat riêng'} | "
        f"Người gửi: {sender_name}"
        f"{f' (ID: {sender_id})' if sender_id else ''} | "
        f"Thành viên đã biết trong cuộc trò chuyện: {known_members_str}]\n"
        f"Tin nhắn: {user_text}"
    )

    contents = build_contents(state, context_prefix)
    candidate_models = MODELS_HARD if is_complex_task(user_text) else MODELS_LIGHT
    last_err = None

    for model_name in candidate_models:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            reply_text = sanitize_no_gemini(raw_text)
            if reply_text:
                history = state["history"]
                history.append({"role": "user", "text": context_prefix})
                history.append({"role": "model", "text": reply_text})
                if len(history) > MAX_HISTORY_TURNS * 2:
                    state["history"] = history[-(MAX_HISTORY_TURNS * 2) :]
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return sanitize_no_gemini(
        f"Hơi bị đứng hình nhẹ rồi {sender_name} ơi, thử nhắn lại giúp {BOT_NAME} sau ít giây "
        f"hoặc gõ /reset nhé! (Chi tiết: {last_err})"
    )


def start(update: Update, context):
    sender_id, sender_name = extract_sender_info(update)
    chat_id = get_chat_id(update)
    state = get_or_init_state(chat_id)
    if sender_id:
        state["members"][sender_id] = sender_name

    send_reply(
        update,
        f"Chào {sender_name}! Mình là {BOT_NAME} đây. Cứ nhắn thoải mái, cần giải việc khó mình cân hết, "
        "cần làm mới mạch chuyện thì gõ /reset nhé!",
    )


def reset_chat(update: Update, context):
    _, sender_name = extract_sender_info(update)
    chat_id = get_chat_id(update)
    chat_states.pop(chat_id, None)
    send_reply(update, f"Xong nha {sender_name}, {BOT_NAME} đã dọn sạch bộ nhớ cũ. Mở màn mới nào!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)
    sender_id, sender_name = extract_sender_info(update)
    in_group = is_group_chat(update)

    reply_text = generate_ai_reply_auto(chat_id, sender_id, sender_name, in_group, user_text)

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
