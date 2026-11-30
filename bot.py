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
from PIL import Image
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

# Giữ đúng chuỗi model ưu tiên của bạn và dự phòng an toàn
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-2.5-flash-lite,gemini-2.5-flash,gemini-3.5-flash-lite,gemini-3.8-flash").split(",")
    if m.strip()
]

# Model tạo ảnh (ưu tiên cấu hình qua env, mặc định gemini-2.5-flash-image)
IMAGE_MODELS = [
    m.strip()
    for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image,imagen-3.0-generate-002").split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 24

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI toàn diện trên Zalo, hoạt động thông minh như Gemini. "
    "Hãy chủ động phân tích yêu cầu, giải bài tập, giải thích kỹ thuật, hướng dẫn từng bước, "
    "soạn thảo tài liệu/báo cáo/code rõ ràng, và sử dụng thông tin tra cứu Google khi cần độ chính xác cập nhật. "
    "Trình bày mạch lạc, dễ đọc trên điện thoại Zalo, giữ đúng mạch hội thoại hiện tại."
)

# Lưu lịch sử hội thoại theo chat_id: list các dict {"role": "user"|"model", "text": "..."}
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


def get_chat_id(update: Update) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None and getattr(user, "id", None) is not None:
        return str(user.id)

    return "default"


def send_text_chunked(update: Update, text: str, chunk_size: int = 1800):
    if not update or not getattr(update, "message", None) or not text:
        return
    clean = text.strip()
    if not clean:
        return
    for i in range(0, len(clean), chunk_size):
        run_async_or_sync(update.message.reply_text(clean[i : i + chunk_size]))


def send_photo_to_zalo(update: Update, image_bytes: bytes, caption: str = "") -> bool:
    """Gửi ảnh lên Zalo qua SDK hoặc HTTP API sendPhoto."""
    chat_id = get_chat_id(update)
    msg = getattr(update, "message", None)

    # Chuẩn hóa ảnh về JPEG gọn nhẹ, đảm bảo hợp lệ
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=88)
        jpeg_bytes = buf.getvalue()
    except Exception:
        jpeg_bytes = image_bytes

    # 1. Thử qua SDK nếu có reply_photo hoặc send_photo
    if msg and hasattr(msg, "reply_photo"):
        try:
            res = msg.reply_photo(photo=io.BytesIO(jpeg_bytes), caption=caption[:500] if caption else None)
            run_async_or_sync(res)
            return True
        except Exception as e:
            print(f"[SDK reply_photo fallback] {e}", flush=True)

    # 2. Thử qua HTTP API chuẩn của Zalo Bot Platform
    if chat_id != "default":
        api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
        try:
            files = {"photo": ("image.jpg", jpeg_bytes, "image/jpeg")}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:500]
            resp = requests.post(api_url, data=data, files=files, timeout=30)
            if resp.ok:
                return True
            print(f"[sendPhoto HTTP failed] {resp.status_code} {resp.text}", flush=True)
        except Exception as e:
            print(f"[sendPhoto HTTP error] {e}", flush=True)

    return False


def send_document_to_zalo(update: Update, filename: str, content_text: str, caption: str = "") -> bool:
    """Gửi file tài liệu/code/bài tập lên Zalo qua HTTP API sendFile (nếu hỗ trợ)."""
    chat_id = get_chat_id(update)
    if chat_id == "default":
        return False

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename) or "tai_lieu.txt"
    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendFile"
    try:
        files = {"file": (safe_name, content_text.encode("utf-8"), "text/plain; charset=utf-8")}
        data = {"chat_id": chat_id}
        if caption:
            data["caption"] = caption[:500]
        resp = requests.post(api_url, data=data, files=files, timeout=30)
        return resp.ok
    except Exception as e:
        print(f"[sendFile error] {e}", flush=True)
        return False


def download_incoming_photo(update: Update) -> bytes | None:
    """Lấy bytes của ảnh người dùng gửi tới bot Zalo."""
    msg = getattr(update, "message", None)
    if not msg:
        return None

    photos = getattr(msg, "photo", None)
    target = None
    if isinstance(photos, list) and photos:
        target = photos[-1]  # Lấy ảnh độ phân giải cao nhất
    elif photos is not None:
        target = photos

    if target is None:
        return None

    # Trường hợp URL trực tiếp
    url = getattr(target, "url", None) or getattr(target, "file_url", None)
    if isinstance(url, str) and url.startswith("http"):
        try:
            r = requests.get(url, timeout=20)
            if r.ok:
                return r.content
        except Exception as e:
            print(f"[Download photo URL error] {e}", flush=True)

    # Trường hợp qua file_id / get_file
    file_id = getattr(target, "file_id", None)
    if file_id and hasattr(bot, "get_file"):
        try:
            f_obj = run_async_or_sync(bot.get_file(file_id))
            f_url = getattr(f_obj, "file_path", None) or getattr(f_obj, "url", None)
            if isinstance(f_url, str) and f_url.startswith("http"):
                r = requests.get(f_url, timeout=20)
                if r.ok:
                    return r.content
            if hasattr(f_obj, "download_as_bytearray"):
                return bytes(run_async_or_sync(f_obj.download_as_bytearray()))
        except Exception as e:
            print(f"[bot.get_file error] {e}", flush=True)

    return None


def is_image_generation_request(text: str) -> bool:
    t = text.lower().strip()
    # Tránh nhầm với "phân tích ảnh / đọc ảnh / giải thích ảnh" khi đã có ảnh đính kèm
    if any(k in t for k in ["đọc ảnh", "phân tích ảnh", "ảnh này", "hình này", "trong ảnh"]):
        return False
    patterns = [
        r"\b(tạo|vẽ|sinh|thiết kế|render)\s+(hình|ảnh|minh họa|logo|poster|tranh)\b",
        r"\b(generate|draw|create)\s+(an?\s+)?(image|picture|photo|illustration)\b",
    ]
    return any(re.search(p, t) for p in patterns)


def generate_image_with_gemini(prompt: str) -> tuple[bytes | None, str]:
    """Sinh ảnh bằng model Gemini image, trả về (image_bytes, error_msg)."""
    last_err = ""
    for img_model in IMAGE_MODELS:
        try:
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
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    data = getattr(inline, "data", None) if inline else None
                    if data:
                        if isinstance(data, bytes):
                            return data, ""
                        if isinstance(data, str):
                            import base64
                            return base64.b64decode(data), ""
        except Exception as e:
            last_err = f"{img_model}: {type(e).__name__}: {e}"
            print(f"[IMAGE GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, last_err


def build_contents(chat_id: str, new_user_text: str, image_bytes: bytes | None = None):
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

    user_parts = []
    if image_bytes:
        user_parts.append(types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"))
    user_parts.append(types.Part.from_text(text=new_user_text))

    contents.append(types.Content(role="user", parts=user_parts))
    return contents


def generate_ai_reply_auto(chat_id: str, user_text: str, image_bytes: bytes | None = None) -> str:
    """Gọi chuỗi model ưu tiên kèm Google Search Grounding; tự fallback nếu lỗi."""
    contents = build_contents(chat_id, user_text, image_bytes=image_bytes)
    last_err = None

    for model_name in MODELS_AUTO:
        try:
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[{"google_search": {}}],
            )
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                summary_for_mem = user_text + (" [Đã gửi kèm 1 hình ảnh]" if image_bytes else "")
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": summary_for_mem})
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
    send_text_chunked(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI trên Zalo (hỗ trợ trò chuyện liên tục, "
        "tra cứu Google, phân tích & tạo hình ảnh, giải bài tập, viết/xuất tài liệu).\n"
        "• Nhắn tin bình thường để hỏi đáp, giải bài, viết tài liệu hoặc tra cứu.\n"
        "• Gửi kèm ảnh để phân tích/giải bài trong ảnh.\n"
        "• Nhắn 'vẽ/tạo ảnh ...' để tạo hình ảnh và gửi lên Zalo.\n"
        "• Gõ /file ten_file.md | nội dung hoặc yêu cầu xuất tài liệu.\n"
        "• Gõ /reset để xóa ngữ cảnh hội thoại.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_text_chunked(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def make_doc_command(update: Update, context):
    """Lệnh /file ten_file.txt | yêu cầu hoặc nội dung tài liệu."""
    raw = (getattr(update.message, "text", "") or "").replace("/file", "", 1).strip()
    if "|" in raw:
        fname, prompt_or_body = raw.split("|", 1)
        fname = fname.strip() or "tai_lieu.md"
        prompt_or_body = prompt_or_body.strip()
    else:
        fname = "tai_lieu.md"
        prompt_or_body = raw

    if not prompt_or_body:
        send_text_chunked(update, "Cách dùng: /file bao_cao.md | Viết dàn ý báo cáo hệ thống tưới tự động")
        return

    chat_id = get_chat_id(update)
    doc_prompt = (
        f"Hãy soạn thảo tài liệu hoàn chỉnh, rõ ràng, có cấu trúc cho yêu cầu sau:\n{prompt_or_body}"
    )
    doc_content = generate_ai_reply_auto(chat_id, doc_prompt)
    sent_file = send_document_to_zalo(update, fname, doc_content, caption=f"Tài liệu: {fname}")
    if sent_file:
        send_text_chunked(update, f"Đã gửi file {fname} lên Zalo.")
    else:
        send_text_chunked(update, f"📄 [{fname}]\n\n{doc_content}")


def handle_message(update: Update, context):
    msg = getattr(update, "message", None)
    if not msg:
        return

    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    image_bytes = download_incoming_photo(update)

    if not user_text and not image_bytes:
        return

    if not user_text and image_bytes:
        user_text = "Hãy phân tích, mô tả chi tiết và giải đáp nội dung có trong hình ảnh này."

    chat_id = get_chat_id(update)

    # Nếu người dùng yêu cầu tạo/vẽ ảnh
    if not image_bytes and is_image_generation_request(user_text):
        img_bytes, img_err = generate_image_with_gemini(user_text)
        if img_bytes:
            ok = send_photo_to_zalo(update, img_bytes, caption=user_text[:200])
            if ok:
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": user_text})
                history.append({"role": "model", "text": f"[Đã tạo và gửi hình ảnh cho yêu cầu: {user_text}]"})
                return
            send_text_chunked(
                update,
                "Mình đã tạo xong hình ảnh nhưng việc gửi ảnh lên Zalo gặp lỗi. Mình sẽ trả lời mô tả chi tiết thay thế nhé:",
            )
        else:
            print(f"[IMAGE GEN FAILED] {img_err}", flush=True)
            # Fallback sang trả lời văn bản/hướng dẫn chi tiết nếu model ảnh chưa khả dụng
            user_text_fallback = (
                f"Người dùng yêu cầu tạo hình ảnh: '{user_text}'. "
                "Hãy mô tả chi tiết bố cục, phong cách, màu sắc và prompt gợi ý để tạo ảnh, đồng thời thông báo nhẹ nhàng rằng tính năng tạo ảnh trực tiếp đang dự phòng."
            )
            reply_text = generate_ai_reply_auto(chat_id, user_text_fallback)
            send_text_chunked(update, reply_text)
            return

    # Trả lời tổng hợp (giải bài tập, viết tài liệu, hướng dẫn, tra cứu Google, phân tích ảnh)
    reply_text = generate_ai_reply_auto(chat_id, user_text, image_bytes=image_bytes)

    # Nếu người dùng yêu cầu xuất/lưu thành file tài liệu thì thử gửi kèm file
    if any(k in user_text.lower() for k in ["xuất file", "tạo file", "lưu thành file", "file word", "file pdf", "file md"]):
        send_document_to_zalo(update, "tai_lieu_ai.md", reply_text, caption="Tài liệu đã soạn")

    send_text_chunked(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("file", make_doc_command))
dispatcher.add_handler(MessageHandler(filters.ALL, handle_message))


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
    return "Zalo AI Bot (Gemini-like) is running!", 200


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
