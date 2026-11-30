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
from google.genai import types
from zalo_bot import Bot, Update
from zalo_bot.ext import CommandHandler, Dispatcher, MessageHandler, filters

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

# Giữ nguyên cấu hình model tự động fallback đang chạy ổn định của bạn
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Danh sách model tạo ảnh dự phòng (ưu tiên model ảnh có sẵn trên API key của bạn)
IMAGE_MODELS_AUTO = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_IMAGE_MODELS",
        "imagen-3.0-generate-002,gemini-2.5-flash-image,gemini-2.0-flash-exp-image-generation",
    ).split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 24

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI đa năng trên Zalo, hoạt động giống Gemini. "
    "Hãy chủ động dùng trí tuệ, lập luận chặt chẽ và công cụ tra cứu khi cần thiết để: "
    "giải bài tập, giải thích kỹ thuật, hướng dẫn từng bước, đọc/viết/tóm tắt tài liệu, "
    "tra cứu thông tin thực tế và hỗ trợ ý tưởng/thiết kế. "
    "Trình bày rõ ràng, dễ đọc trên màn hình điện thoại Zalo và giữ mạch hội thoại liên tục."
)

# Lưu lịch sử hội thoại và tùy chọn model theo từng chat_id
conversation_history = {}
user_model_override = {}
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
        run_async_or_sync(update.message.reply_text(text[i : i + chunk_size]))


def send_photo_to_chat(chat_id: str, image_bytes: bytes, caption: str = "") -> bool:
    """Gửi ảnh trực tiếp về Zalo qua Bot HTTP API (ổn định với mọi phiên bản SDK)."""
    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
    try:
        files = {"photo": ("generated_image.png", io.BytesIO(image_bytes), "image/png")}
        data = {"chat_id": chat_id}
        if caption:
            data["caption"] = caption[:900]
        resp = requests.post(api_url, data=data, files=files, timeout=45)
        if resp.ok:
            return True
        print(f"[ZALO SEND_PHOTO FAIL] HTTP {resp.status_code}: {resp.text}", flush=True)
    except Exception as e:
        print(f"[ZALO SEND_PHOTO EXC] {type(e).__name__}: {e}", flush=True)

    # Fallback gửi bằng SDK nếu HTTP multipart không khớp schema
    try:
        res = bot.send_photo(chat_id=chat_id, photo=io.BytesIO(image_bytes), caption=caption[:900])
        run_async_or_sync(res)
        return True
    except Exception as e2:
        print(f"[ZALO SEND_PHOTO SDK EXC] {type(e2).__name__}: {e2}", flush=True)
        return False


def is_image_generation_request(text: str) -> bool:
    lowered = text.lower().strip()
    patterns = [
        r"^(tạo|vẽ|sinh|gen|generate)\s+(ảnh|hình|hình ảnh|minh họa|logo|poster| tranh)",
        r"\b(tạo ảnh|vẽ ảnh|vẽ hình|tạo hình ảnh|generate image|create image|draw)\b",
    ]
    return any(re.search(p, lowered) for p in patterns)


def generate_image_bytes(prompt: str):
    """Tạo ảnh từ prompt bằng các model ảnh có sẵn trong GEMINI_IMAGE_MODELS."""
    for img_model in IMAGE_MODELS_AUTO:
        try:
            # Nhánh Imagen API nếu model bắt đầu bằng imagen-
            if img_model.startswith("imagen-"):
                result = ai_client.models.generate_images(
                    model=img_model,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        output_mime_type="image/png",
                    ),
                )
                generated = getattr(result, "generated_images", None) or []
                if generated:
                    img_obj = getattr(generated[0], "image", None)
                    img_bytes = getattr(img_obj, "image_bytes", None)
                    if img_bytes:
                        return img_bytes, img_model
            else:
                # Nhánh Gemini multimodal image generation
                resp = ai_client.models.generate_content(
                    model=img_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    ),
                )
                candidates = getattr(resp, "candidates", None) or []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    for part in getattr(content, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            mime = getattr(inline, "mime_type", "") or ""
                            if mime.startswith("image/"):
                                return inline.data, img_model
        except Exception as e:
            print(f"[IMAGE GEN FALLBACK] {img_model}: {type(e).__name__}: {e}", flush=True)
            continue

    return None, None


def extract_incoming_attachments(update: Update):
    """Trích xuất ảnh hoặc tài liệu đính kèm nếu Zalo payload có cung cấp URL/file."""
    parts = []
    notes = []
    msg = getattr(update, "message", None)
    if not msg:
        return parts, notes

    # Hỗ trợ cả photo list hoặc photo object hoặc document/file object
    photo = getattr(msg, "photo", None)
    doc = getattr(msg, "document", None) or getattr(msg, "file", None)

    candidates = []
    if isinstance(photo, list) and photo:
        candidates.append(("image", photo[-1]))
    elif photo is not None:
        candidates.append(("image", photo))

    if doc is not None:
        candidates.append(("file", doc))

    for kind, item in candidates:
        file_url = getattr(item, "url", None) or getattr(item, "file_url", None)
        mime_type = getattr(item, "mime_type", None) or ("image/jpeg" if kind == "image" else "application/octet-stream")
        file_name = getattr(item, "file_name", None) or ("image.jpg" if kind == "image" else "document")

        if not file_url:
            notes.append(f"Người dùng đã gửi {file_name} (không có URL tải trực tiếp trong payload).")
            continue

        try:
            r = requests.get(file_url, timeout=25)
            if r.ok and r.content:
                if len(r.content) > 15 * 1024 * 1024:
                    notes.append(f"File {file_name} vượt quá 15MB nên bỏ qua nội dung nhị phân.")
                    continue
                parts.append(types.Part.from_bytes(data=r.content, mime_type=mime_type))
                notes.append(f"Đã đính kèm {file_name} ({mime_type}).")
        except Exception as e:
            notes.append(f"Không tải được {file_name}: {e}")

    return parts, notes


def build_contents(chat_id: str, new_user_text: str, extra_parts=None):
    history = conversation_history.get(chat_id, [])
    recent = history[-MAX_HISTORY_TURNS:]
    contents = []

    for item in recent:
        contents.append(
            types.Content(
                role=item["role"],
                parts=[types.Part.from_text(text=item["text"])],
            )
        )

    current_parts = []
    if extra_parts:
        current_parts.extend(extra_parts)
    current_parts.append(types.Part.from_text(text=new_user_text))

    contents.append(types.Content(role="user", parts=current_parts))
    return contents


def generate_ai_reply_auto(chat_id: str, user_text: str, extra_parts=None) -> str:
    contents = build_contents(chat_id, user_text, extra_parts=extra_parts)
    override_model = user_model_override.get(chat_id)
    model_queue = [override_model] + [m for m in MODELS_AUTO if m != override_model] if override_model else MODELS_AUTO

    last_err = None

    for model_name in model_queue:
        try:
            # Bật Google Search grounding để hỗ trợ tra cứu thông tin thực tế
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[{"google_search": {}}],
            )
            try:
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as tool_err:
                # Nếu model nào chưa hỗ trợ tool google_search thì gọi trực tiếp không kèm tool
                print(f"[SEARCH TOOL FALLBACK] {model_name}: {tool_err}", flush=True)
                response = ai_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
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
        "Hiện tại AI đang gặp sự cố hoặc quá lượt tạm thời, bạn thử nhắn lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI trên Zalo (chế độ Tự động giống Gemini).\n"
        "- Hỏi đáp, giải bài tập, giải thích, viết/đọc tài liệu, tra cứu thông tin\n"
        "- Yêu cầu tạo hình ảnh (ví dụ: 'tạo ảnh ...' hoặc 'vẽ hình ...')\n"
        "- Gửi /reset để xóa ngữ cảnh cũ hoặc /model để xem/đổi model",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def model_command(update: Update, context):
    chat_id = get_chat_id(update)
    args = getattr(context, "args", None) or []
    if not args:
        current = user_model_override.get(chat_id) or f"Tự động ({', '.join(MODELS_AUTO)})"
        send_reply(
            update,
            f"Model hiện tại: {current}\n"
            "Dùng `/model auto` để bật chế độ Tự động hoặc `/model <tên_model>` để chọn cố định.",
        )
        return

    choice = " ".join(args).strip()
    if choice.lower() == "auto":
        user_model_override.pop(chat_id, None)
        send_reply(update, f"Đã chuyển về chế độ Tự động: {', '.join(MODELS_AUTO)}")
    else:
        user_model_override[chat_id] = choice
        send_reply(update, f"Đã đặt model ưu tiên cho cuộc trò chuyện này: {choice}")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    raw_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    extra_parts, notes = extract_incoming_attachments(update)

    if notes:
        note_prefix = "\n".join(notes)
        user_text = f"{raw_text}\n\n[Ghi chú tệp đính kèm]: {note_prefix}" if raw_text else (
            f"Hãy phân tích, đọc hoặc xử lý tệp đính kèm này giúp tôi.\n[Ghi chú]: {note_prefix}"
        )
    else:
        user_text = raw_text

    if not user_text and not extra_parts:
        return

    chat_id = get_chat_id(update)

    # Xử lý yêu cầu tạo hình ảnh nếu người dùng yêu cầu vẽ/tạo ảnh và không đính kèm file cần sửa
    if user_text and not extra_parts and is_image_generation_request(user_text):
        img_bytes, used_img_model = generate_image_bytes(user_text)
        if img_bytes:
            sent = send_photo_to_chat(
                chat_id=chat_id,
                image_bytes=img_bytes,
                caption=f"Đã tạo ảnh ({used_img_model})",
            )
            if sent:
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": user_text})
                history.append({"role": "model", "text": f"[Đã gửi một hình ảnh tạo theo yêu cầu: {user_text}]"})
                return
        # Nếu không có model tạo ảnh khả dụng thì chuyển sang AI văn bản hướng dẫn/mô tả chi tiết
        user_text = (
            f"{user_text}\n\n"
            "(Lưu ý: nếu hệ thống ảnh chưa trả về ảnh trực tiếp, hãy viết prompt chi tiết hoặc hướng dẫn rõ ràng cho người dùng.)"
        )

    reply_text = generate_ai_reply_auto(chat_id, user_text, extra_parts=extra_parts)
    send_reply(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("model", model_command))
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
    return "Zalo AI Bot (Gemini Auto) is running!", 200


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
