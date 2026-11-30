import asyncio
import inspect
import io
import os
import re
import threading
import time
import traceback
import requests
from flask import Flask, request
from google import genai
from zalo_bot import Bot, Update
from zalo_bot.ext import CommandHandler, Dispatcher, MessageHandler, filters

ZALO_TOKEN = os.environ.get("ZALO_BOT_TOKEN", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").strip()
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "zalo-bot-secret-token").strip()
AUTO_SET_WEBHOOK = os.environ.get("AUTO_SET_WEBHOOK", "true").lower() == "true"
ENABLE_SEARCH = os.environ.get("ENABLE_SEARCH", "true").lower() == "true"

if not ZALO_TOKEN:
    raise ValueError("Thiếu biến môi trường ZALO_BOT_TOKEN")
if not GEMINI_KEY:
    raise ValueError("Thiếu biến môi trường GEMINI_API_KEY")

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Giữ nguyên cơ chế Tự động (Auto) và danh sách model ưu tiên
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Danh sách model thử tạo ảnh theo thứ tự ưu tiên
IMAGE_MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image").split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 24

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI toàn diện trên Zalo, hoạt động thông minh, linh hoạt và hữu ích như Gemini. "
    "Hãy dùng trí tuệ để phân tích và giải quyết tốt mọi yêu cầu của người dùng: "
    "tra cứu & giải thích kiến thức, làm bài tập từng bước rõ ràng, viết tài liệu/báo cáo/mã nguồn, "
    "hướng dẫn thực hành chi tiết và gợi ý bước tiếp theo. "
    "Trình bày mạch lạc, dễ đọc trên điện thoại, giữ đúng mạch ngữ cảnh của cuộc trò chuyện."
)

# Lưu lịch sử dạng list {"role": "user"|"model", "text": "..."} theo chat_id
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


def get_chat_id(update: Update, raw_data: dict | None = None) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None and getattr(user, "id", None) is not None:
        return str(user.id)

    if isinstance(raw_data, dict):
        for path in [
            ("message", "chat", "id"),
            ("message", "from", "id"),
            ("sender", "id"),
            ("chat", "id"),
        ]:
            cur = raw_data
            for key in path:
                if isinstance(cur, dict) and key in cur:
                    cur = cur[key]
                else:
                    cur = None
                    break
            if cur is not None:
                return str(cur)

    return "default"


def send_reply(update: Update, text: str):
    if not update or not getattr(update, "message", None):
        return
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        run_async_or_sync(update.message.reply_text(text[i : i + chunk_size]))


def send_zalo_photo_bytes(chat_id: str, image_bytes: bytes, caption: str = "") -> tuple[bool, str]:
    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
    files = {"photo": ("generated_image.png", io.BytesIO(image_bytes), "image/png")}
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption[:1000]

    try:
        resp = requests.post(api_url, data=data, files=files, timeout=45)
        if resp.ok:
            return True, "ok"
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def extract_attachments_from_payload(data: dict) -> list[tuple[bytes, str]]:
    """Tìm các URL ảnh/tài liệu phổ biến trong payload webhook nếu có để Gemini đọc."""
    attachments = []
    if not isinstance(data, dict):
        return attachments

    candidate_urls = []

    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and v.startswith(("http://", "https://")):
                    if any(token in k.lower() for token in ("url", "photo", "image", "file", "doc", "attachment", "media")):
                        candidate_urls.append(v)
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(data)

    for url in candidate_urls[:3]:
        try:
            r = requests.get(url, timeout=15)
            if r.ok and r.content and len(r.content) <= 10 * 1024 * 1024:
                mime = (r.headers.get("Content-Type") or "application/octet-stream").split(";")[0].strip()
                if mime == "application/octet-stream":
                    lower_u = url.lower()
                    if lower_u.endswith((".jpg", ".jpeg")):
                        mime = "image/jpeg"
                    elif lower_u.endswith(".png"):
                        mime = "image/png"
                    elif lower_u.endswith(".pdf"):
                        mime = "application/pdf"
                    elif lower_u.endswith(".txt"):
                        mime = "text/plain"
                attachments.append((r.content, mime))
        except Exception:
            continue

    return attachments


def is_image_generation_request(text: str) -> tuple[bool, str]:
    cleaned = text.strip()
    lower = cleaned.lower()

    # Hỗ trợ cú pháp lệnh trực tiếp: /img <mô tả> hoặc /anh <mô tả>
    cmd_match = re.match(r"^/(img|anh|image|draw)\s+(.+)$", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if cmd_match:
        return True, cmd_match.group(2).strip()

    # Nhận diện yêu cầu tạo/vẽ hình ảnh tự nhiên
    patterns = [
        r"^(tạo|vẽ|thiết kế|sinh|render|làm)\s+(hình|ảnh|hình ảnh|bức ảnh|tranh|logo|minh họa)\b[:\s-]*(.*)$",
        r"^(generate|create|draw)\s+(an?\s+)?(image|picture|photo|illustration)\b[:\s-]*(.*)$",
    ]
    for pat in patterns:
        m = re.match(pat, cleaned, flags=re.IGNORECASE | re.DOTALL)
        if m:
            prompt = (m.group(m.lastindex) or "").strip()
            return True, prompt if prompt else cleaned

    if any(k in lower for k in ("tạo hình ảnh", "vẽ hình", "tạo ảnh cho", "vẽ cho tôi", "vẽ cho mình")):
        return True, cleaned

    return False, ""


def generate_image_with_gemini(prompt: str) -> tuple[bytes | None, str, str]:
    last_err = ""
    for model_name in IMAGE_MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"response_modalities": ["IMAGE", "TEXT"]},
            )
            text_note = ""
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        raw_bytes = inline_data.data
                        if isinstance(raw_bytes, str):
                            import base64
                            raw_bytes = base64.b64decode(raw_bytes)
                        return bytes(raw_bytes), text_note.strip(), model_name
                    part_text = getattr(part, "text", None)
                    if part_text:
                        text_note += part_text + " "
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[IMAGE GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, "", last_err or "Không tạo được ảnh"


def build_contents(chat_id: str, new_user_text: str, attachments: list[tuple[bytes, str]] | None = None):
    history = conversation_history.get(chat_id, [])
    recent = history[-MAX_HISTORY_TURNS:]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})

    user_parts = []
    if attachments:
        for file_bytes, mime_type in attachments:
            user_parts.append({"inline_data": {"data": file_bytes, "mime_type": mime_type}})
    user_parts.append({"text": new_user_text})
    contents.append({"role": "user", "parts": user_parts})
    return contents


def should_use_search(user_text: str) -> bool:
    if not ENABLE_SEARCH:
        return False
    lower = user_text.lower()
    search_hints = (
        "tra cứu", "tìm kiếm", "tin tức", "mới nhất", "hôm nay", "năm 2026",
        "giá ", "tỷ giá", "thời tiết", "lịch thi", "thông báo", "là gì", "ở đâu",
        "search", "news", "latest", "price"
    )
    return any(h in lower for h in search_hints)


def generate_ai_reply_auto(
    chat_id: str,
    user_text: str,
    attachments: list[tuple[bytes, str]] | None = None,
) -> str:
    contents = build_contents(chat_id, user_text, attachments=attachments)
    use_search = should_use_search(user_text) and not attachments
    last_err = None

    for model_name in MODELS_AUTO:
        configs_to_try = []
        if use_search:
            configs_to_try.append(
                {
                    "system_instruction": SYSTEM_INSTRUCTION,
                    "tools": [{"google_search": {}}],
                }
            )
        configs_to_try.append({"system_instruction": SYSTEM_INSTRUCTION})

        for cfg in configs_to_try:
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=cfg,
                )
                reply_text = (getattr(response, "text", None) or "").strip()
                if reply_text:
                    history = conversation_history.setdefault(chat_id, [])
                    history.append({"role": "user", "text": user_text})
                    history.append({"role": "model", "text": reply_text})
                    if len(history) > MAX_HISTORY_TURNS * 2:
                        conversation_history[chat_id] = history[-MAX_HISTORY_TURNS * 2 :]
                    return reply_text
            except Exception as e:
                last_err = f"{model_name}: {type(e).__name__}: {e}"
                print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
                continue

    return (
        "Hiện tại AI đang bận hoặc quá lượt tạm thời, bạn thử nhắn lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI (chế độ Tự động) trên Zalo.\n"
        "Tôi có thể giúp bạn:\n"
        "• Trò chuyện liên tục, giữ ngữ cảnh như Gemini\n"
        "• Làm bài tập, giải thích kiến thức, viết tài liệu & code\n"
        "• Tra cứu thông tin & hướng dẫn chi tiết\n"
        "• Tạo hình ảnh (nhắn: 'vẽ ...' hoặc '/img ...')\n"
        "• Gõ /reset để xóa ngữ cảnh và bắt đầu đoạn mới.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def img_command(update: Update, context):
    if not update or not getattr(update, "message", None):
        return
    raw_text = (getattr(update.message, "text", None) or "").strip()
    prompt = re.sub(r"^/img\b", "", raw_text, flags=re.IGNORECASE).strip()
    if not prompt:
        send_reply(update, "Bạn hãy nhập mô tả sau lệnh /img. Ví dụ: /img robot cơ điện tử trên bàn làm việc")
        return

    chat_id = get_chat_id(update)
    img_bytes, note, err_or_model = generate_image_with_gemini(prompt)
    if img_bytes:
        ok, send_err = send_zalo_photo_bytes(chat_id, img_bytes, caption=note or prompt[:200])
        if ok:
            history = conversation_history.setdefault(chat_id, [])
            history.append({"role": "user", "text": f"[Tạo ảnh] {prompt}"})
            history.append({"role": "model", "text": f"[Đã gửi ảnh tạo từ mô tả: {prompt}]"})
            return
        send_reply(update, f"Đã tạo ảnh nhưng gửi lên Zalo lỗi: {send_err}")
    else:
        send_reply(update, f"Không thể tạo ảnh lúc này: {err_or_model}")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    user_text = (getattr(update.message, "text", None) or "").strip()
    raw_payload = context.user_data.get("raw_webhook_data") if getattr(context, "user_data", None) else None
    attachments = extract_attachments_from_payload(raw_payload) if isinstance(raw_payload, dict) else []

    if not user_text and attachments:
        user_text = "Hãy đọc, phân tích và tóm tắt nội dung tệp/hình ảnh đính kèm một cách chi tiết."

    if not user_text:
        return

    chat_id = get_chat_id(update, raw_payload)

    is_img, img_prompt = is_image_generation_request(user_text)
    if is_img and not attachments:
        img_bytes, note, err_or_model = generate_image_with_gemini(img_prompt)
        if img_bytes:
            ok, send_err = send_zalo_photo_bytes(chat_id, img_bytes, caption=note or img_prompt[:200])
            if ok:
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": user_text})
                history.append({"role": "model", "text": f"[Đã tạo và gửi hình ảnh cho yêu cầu: {img_prompt}]"})
                return
            send_reply(update, f"Đã tạo ảnh nhưng gửi lên Zalo lỗi: {send_err}")
            return
        # Nếu tạo ảnh thất bại thì trả lời văn bản giải thích/hướng dẫn thay vì im lặng
        send_reply(update, f"Tạo ảnh gặp sự cố ({err_or_model}). Mình sẽ hỗ trợ hướng dẫn chi tiết bằng chữ nhé:\n")

    reply_text = generate_ai_reply_auto(chat_id, user_text, attachments=attachments)
    send_reply(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("img", img_command))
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
    return "Zalo AI Bot (Gemini-like Auto) is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        update = Update.de_json(data, bot)
        if update is not None:
            # Gắn dữ liệu gốc nếu context hỗ trợ để đọc tệp đính kèm
            try:
                if hasattr(dispatcher, "user_data") and isinstance(dispatcher.user_data, dict):
                    uid = getattr(getattr(update, "effective_user", None), "id", None)
                    if uid is not None:
                        dispatcher.user_data.setdefault(uid, {})["raw_webhook_data"] = data
            except Exception:
                pass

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
