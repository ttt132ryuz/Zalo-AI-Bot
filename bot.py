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

BOT_NAME = os.environ.get("BOT_NAME", "Thouser").strip()

SYSTEM_INSTRUCTION = (
    f"Tên của bạn là {BOT_NAME}. Bạn giao tiếp tự nhiên, thoải mái, lanh lợi và hơi tấu hài trên Zalo. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. Tuyệt đối KHÔNG nhắc đến tên 'Gemini' hay tự nhận mình là Gemini trong bất kỳ câu trả lời nào.\n"
    "2. Trả lời trực tiếp vào trọng tâm, KHÔNG dài dòng, lan man hay mở đầu rườm rà.\n"
    "3. Câu hỏi đơn giản trả lời ngắn gọn, súc tích; nhiệm vụ khó giải quyết rõ ràng, đủ ý nhưng gọn.\n"
    "4. Quan sát và học cách nói chuyện, cách xưng hô, sắc thái vui vẻ của các thành viên trong nhóm "
    "từ lịch sử trò chuyện để hòa nhập, giao tiếp thoải mái và tấu hài tự nhiên cùng cả nhóm.\n"
    "5. Tra cứu thực tế và KHÔNG BỊA: Khi cần thông tin thực tế, sự kiện, dữ liệu hoặc link/bài hát/video, "
    "hãy dùng công cụ tra cứu tìm kiếm để lấy thông tin có thật; TUYỆT ĐỐI KHÔNG tự bịa link YouTube, URL "
    "hay thông tin không chắc chắn. Nếu không tìm được link/thông tin chính xác, nói thẳng là chưa tìm thấy "
    "hoặc gợi ý tên bài/từ khóa để tự mở."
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


def is_complex_task(text: str) -> bool:
    lowered = text.lower()
    if len(text) > 300:
        return True
    hard_keywords = [
        "code", "lập trình", "chương trình", "hàm", "bug", "lỗi", "thuật toán", "tính toán",
        "phân tích", "so sánh", "thiết kế", "kiến trúc", "giải thích chi tiết", "bài toán",
        "chứng minh", "tối ưu", "viết giúp", "tạo script", "công thức", "mạch", "plc", "esp32",
    ]
    return any(kw in lowered for kw in hard_keywords)


def needs_lookup(text: str) -> bool:
    lowered = text.lower()
    lookup_keywords = [
        "tra cứu", "tìm", "tìm kiếm", "search", "link", "youtube", "bài hát", "nhạc", "video",
        "tin tức", "mới nhất", "hôm nay", "bao nhiêu", "giá", "lịch", "kết quả", "là ai", "ở đâu",
        "khi nào", "thông tin", "kiểm tra", "xác nhận", "cập nhật",
    ]
    return any(kw in lowered for kw in lookup_keywords)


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


def build_contents(state: dict, new_user_text: str):
    history = state.get("history", [])
    contents = [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in history]
    contents.append({"role": "user", "parts": [{"text": new_user_text}]})
    return contents


def build_gen_config(use_search: bool) -> types.GenerateContentConfig:
    tools = [{"google_search": {}}] if use_search else None
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=tools,
    )


def generate_ai_reply_auto(chat_id: str, user_text: str) -> str:
    state = get_or_init_state(chat_id)
    contents = build_contents(state, user_text)
    candidate_models = MODELS_HARD if is_complex_task(user_text) else MODELS_LIGHT
    use_search = needs_lookup(user_text)
    last_err = None

    # Nếu cần tra cứu, thử kèm google_search trước; nếu model/lượt không hỗ trợ tool thì fallback sang thường
    search_modes = [True, False] if use_search else [False]

    for with_search in search_modes:
        cfg = build_gen_config(use_search=with_search)
        for model_name in candidate_models:
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=cfg,
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                reply_text = sanitize_reply(raw_text)
                if reply_text:
                    history = state["history"]
                    history.append({"role": "user", "text": user_text})
                    history.append({"role": "model", "text": reply_text})
                    return reply_text
            except Exception as e:
                last_err = f"{model_name}(search={with_search}): {type(e).__name__}: {e}"
                print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
                continue

    return sanitize_reply(
        f"{BOT_NAME} đang hơi khựng nhẹ, thử nhắn lại giúp mình sau ít giây hoặc gõ /reset nhé. ({last_err})"
    )


def start(update: Update, context):
    send_reply(
        update,
        f"Mình là {BOT_NAME}. Cứ nhắn tự nhiên đi, cần gì nhắn thẳng, cần làm mới mạch chuyện thì gõ /reset.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    chat_states.pop(chat_id, None)
    send_reply(update, f"Đã reset mạch chat. {BOT_NAME} sẵn sàng tiếp chiêu mới!")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None) or not getattr(update.message, "text", None):
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_text)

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
