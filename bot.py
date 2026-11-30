import asyncio
import inspect
import io
import os
import re
import tempfile
import threading
import time
import traceback
from flask import Flask, request
from google import genai
from google.genai import types
from PIL import Image
import requests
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
http_session = requests.Session()

# Chế độ Tự động (Auto): ưu tiên model chính, tự chuyển sang model dự phòng nếu lỗi/nghẽn
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Danh sách model tạo ảnh thử theo thứ tự nếu có hỗ trợ trên API key hiện tại
IMAGE_MODELS_AUTO = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_IMAGE_MODELS",
        "gemini-2.5-flash-image,imagen-3.0-generate-002",
    ).split(",")
    if m.strip()
]

# Hạn chế tài nguyên: giữ tối đa 16 lượt gần nhất và tối đa 50 cuộc trò chuyện trong RAM
MAX_HISTORY_TURNS = 16
MAX_CHATS_IN_MEMORY = 50
MAX_FILE_BYTES = 8 * 1024 * 1024  # 8MB

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI Gemini trên Zalo, thông minh, tận tâm và giải quyết yêu cầu sâu sắc. "
    "Hãy dùng tư duy phân tích rõ ràng để làm bài tập, giải thích kỹ thuật, viết tài liệu, "
    "lập trình, hướng dẫn từng bước và tra cứu/tổng hợp kiến thức chính xác. "
    "Trình bày mạch lạc, dễ đọc trên điện thoại, giữ đúng ngữ cảnh cuộc trò chuyện."
)

conversation_history = {}
app = Flask(__name__)


# ==================== TIỆN ÍCH CHẠY SYNC / ASYNC ====================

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


def _prune_memory():
    while len(conversation_history) > MAX_CHATS_IN_MEMORY:
        oldest_key = next(iter(conversation_history))
        conversation_history.pop(oldest_key, None)


# ==================== GỬI TIN NHẮN, ẢNH, FILE LÊN ZALO ====================

def send_text_chunks(update: Update, text: str):
    if not update or not getattr(update, "message", None) or not text:
        return
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        run_async_or_sync(update.message.reply_text(text[i : i + chunk_size]))


def send_photo_to_zalo(update: Update, chat_id: str, image_path: str, caption: str = "") -> bool:
    # 1. Thử dùng SDK nếu có
    msg = getattr(update, "message", None)
    for attr in ("reply_photo", "send_photo"):
        fn = getattr(msg, attr, None) or getattr(bot, attr, None)
        if callable(fn):
            try:
                with open(image_path, "rb") as f:
                    if fn == getattr(msg, attr, None):
                        res = fn(photo=f, caption=caption[:150] if caption else None)
                    else:
                        res = fn(chat_id=chat_id, photo=f, caption=caption[:150] if caption else None)
                run_async_or_sync(res)
                return True
            except Exception:
                pass

    # 2. Dự phòng gọi trực tiếp Zalo Bot HTTP API sendPhoto
    try:
        api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
        with open(image_path, "rb") as f:
            files = {"photo": (os.path.basename(image_path), f, "image/png")}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:150]
            resp = http_session.post(api_url, data=data, files=files, timeout=30)
        return resp.ok
    except Exception as e:
        print(f"[SEND PHOTO ERR] {e}", flush=True)
        return False


def send_file_to_zalo(update: Update, chat_id: str, file_path: str, caption: str = "") -> bool:
    msg = getattr(update, "message", None)
    for attr in ("reply_document", "reply_file", "send_document", "send_file"):
        fn = getattr(msg, attr, None) or getattr(bot, attr, None)
        if callable(fn):
            try:
                with open(file_path, "rb") as f:
                    if fn == getattr(msg, attr, None):
                        res = fn(document=f, caption=caption[:150] if caption else None)
                    else:
                        res = fn(chat_id=chat_id, document=f, caption=caption[:150] if caption else None)
                run_async_or_sync(res)
                return True
            except Exception:
                pass

    try:
        api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendFile"
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f)}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:150]
            resp = http_session.post(api_url, data=data, files=files, timeout=30)
        return resp.ok
    except Exception as e:
        print(f"[SEND FILE ERR] {e}", flush=True)
        return False


# ==================== XỬ LÝ TỆP ĐÍNH KÈM TỪ NGƯỜI DÙNG ====================

def _extract_file_url(obj) -> str:
    if not obj:
        return ""
    if isinstance(obj, list) and obj:
        obj = obj[-1]
    for attr in ("url", "file_url", "download_url", "link"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val.startswith("http"):
            return val
        if isinstance(obj, dict) and isinstance(obj.get(attr), str) and obj[attr].startswith("http"):
            return obj[attr]
    return ""


def _download_bytes(url: str) -> bytes:
    if not url:
        return b""
    resp = http_session.get(url, timeout=20)
    resp.raise_for_status()
    content = resp.content or b""
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("File vượt quá giới hạn 8MB để xử lý nhẹ trên server.")
    return content


def extract_incoming_media(update: Update):
    """Trả về (pil_image_or_none, extracted_doc_text_or_none, filename_or_none)."""
    msg = getattr(update, "message", None)
    if not msg:
        return None, None, None

    # Kiểm tra ảnh
    photo_obj = getattr(msg, "photo", None)
    photo_url = _extract_file_url(photo_obj)
    if photo_url:
        raw = _download_bytes(photo_url)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        # Thu nhỏ ảnh lớn để giảm RAM và tăng tốc xử lý
        img.thumbnail((1280, 1280))
        return img, None, "image.jpg"

    # Kiểm tra file / document
    doc_obj = getattr(msg, "document", None) or getattr(msg, "file", None)
    doc_url = _extract_file_url(doc_obj)
    if doc_url:
        raw = _download_bytes(doc_url)
        fname = (
            getattr(doc_obj, "file_name", None)
            or getattr(doc_obj, "name", None)
            or (doc_obj.get("file_name") if isinstance(doc_obj, dict) else None)
            or "document.txt"
        )
        lower = fname.lower()
        if lower.endswith((".png", ".jpg", ".jpeg", ".webp")):
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((1280, 1280))
            return img, None, fname

        decoded = raw.decode("utf-8", errors="replace")
        # Giới hạn độ dài nội dung tài liệu đưa vào prompt để tránh tốn token/RAM
        if len(decoded) > 15000:
            decoded = decoded[:15000] + "\n...[Đã cắt bớt phần còn lại để tiết kiệm tài nguyên]..."
        return None, decoded, fname

    return None, None, None


# ==================== GỌI GEMINI (TEXT, ĐA PHƯƠNG THỨC, TẠO ẢNH) ====================

def build_history_contents(chat_id: str, new_parts):
    history = conversation_history.get(chat_id, [])
    recent = history[-MAX_HISTORY_TURNS:]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": new_parts})
    return contents


def ask_gemini_auto(chat_id: str, prompt_text: str, pil_image=None, doc_text=None, doc_name=None) -> str:
    combined_prompt = prompt_text.strip()
    if doc_text:
        header = f"Nội dung tài liệu ({doc_name or 'file'}):\n{doc_text}\n\n"
        combined_prompt = header + (combined_prompt or "Hãy đọc, tóm tắt và phân tích chi tiết tài liệu trên.")
    elif pil_image is not None and not combined_prompt:
        combined_prompt = "Hãy quan sát, phân tích và giải thích chi tiết nội dung trong hình ảnh này."

    parts = []
    if pil_image is not None:
        parts.append(pil_image)
    parts.append(combined_prompt)

    contents = build_history_contents(chat_id, parts)
    last_err = None

    for model_name in MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.7,
                ),
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                history = conversation_history.setdefault(chat_id, [])
                summary_user = f"[{doc_name}] {combined_prompt}" if doc_name else (
                    f"[Ảnh] {combined_prompt}" if pil_image is not None else combined_prompt
                )
                history.append({"role": "user", "text": summary_user[:2000]})
                history.append({"role": "model", "text": reply_text[:4000]})
                if len(history) > MAX_HISTORY_TURNS * 2:
                    conversation_history[chat_id] = history[-MAX_HISTORY_TURNS * 2 :]
                _prune_memory()
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        "Hiện tại AI đang bận hoặc tạm ngắt kết nối, bạn thử gửi lại sau vài giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def generate_image_auto(prompt: str):
    """Trả về (pil_image_or_none, error_message_or_none)."""
    last_err = None
    for img_model in IMAGE_MODELS_AUTO:
        try:
            if "imagen" in img_model.lower():
                res = ai_client.models.generate_images(
                    model=img_model,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        output_mime_type="image/png",
                    ),
                )
                generated = getattr(res, "generated_images", None) or []
                if generated:
                    img_bytes = generated[0].image.image_bytes
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img.thumbnail((1024, 1024))
                    return img, None
            else:
                res = ai_client.models.generate_content(
                    model=img_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    ),
                )
                candidates = getattr(res, "candidates", None) or []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    for part in getattr(content, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            img = Image.open(io.BytesIO(inline.data)).convert("RGB")
                            img.thumbnail((1024, 1024))
                            return img, None
        except Exception as e:
            last_err = f"{img_model}: {type(e).__name__}: {e}"
            print(f"[IMG GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, last_err or "Không thể tạo hình ảnh với các model hiện tại."


def is_image_request(text: str) -> bool:
    t = text.strip().lower()
    if t.startswith(("/img ", "/image ", "/ve ", "/vẽ ")):
        return True
    return bool(
        re.match(
            r"^(tạo ảnh|tạo hình|vẽ ảnh|vẽ hình|vẽ cho tôi|tạo cho tôi ảnh|generate image|draw)\b",
            t,
        )
    )


def clean_image_prompt(text: str) -> str:
    cleaned = re.sub(
        r"^(/img|/image|/ve|/vẽ|tạo ảnh|tạo hình|vẽ ảnh|vẽ hình|vẽ cho tôi|tạo cho tôi ảnh|generate image|draw)\s*[:\-]?\s*",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or text.strip()


# ==================== CÁC LỆNH & BỘ XỬ LÝ TIN NHẮN ====================

def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_text_chunks(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI (chế độ Tự động) trên Zalo.\n"
        "- Nhắn tin trực tiếp: trò chuyện, làm bài tập, giải thích, viết tài liệu/code, hướng dẫn.\n"
        "- Gửi ảnh hoặc file văn bản: tôi sẽ đọc/phân tích giúp bạn.\n"
        "- Gõ /img <mô tả>: tạo và gửi hình ảnh.\n"
        "- Gõ /file <tên_file> | <yêu cầu>: soạn và gửi file tài liệu.\n"
        "- Gõ /reset: xóa lịch sử bắt đầu đoạn chat mới.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_text_chunks(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def img_command(update: Update, context):
    msg = getattr(update, "message", None)
    raw_text = (getattr(msg, "text", None) or "").strip()
    prompt = clean_image_prompt(raw_text)
    if not prompt or prompt in ("/img", "/image", "/ve", "/vẽ"):
        send_text_chunks(update, "Hãy nhập mô tả ảnh sau lệnh. Ví dụ: /img chú mèo máy ngồi bàn làm việc")
        return

    chat_id = get_chat_id(update)
    img, err = generate_image_auto(prompt)
    if img is None:
        send_text_chunks(update, f"Không tạo được ảnh lúc này: {err}")
        return

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
            img.save(tmp_path, format="PNG")
        ok = send_photo_to_zalo(update, chat_id, tmp_path, caption=prompt[:150])
        if not ok:
            send_text_chunks(update, "Đã tạo ảnh xong nhưng gửi lên Zalo chưa thành công.")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def file_command(update: Update, context):
    msg = getattr(update, "message", None)
    raw_text = (getattr(msg, "text", None) or "").strip()
    payload = re.sub(r"^/file\s*", "", raw_text, flags=re.IGNORECASE).strip()

    if not payload:
        send_text_chunks(
            update,
            "Dùng cú pháp: /file <ten_file.txt|.md|.py> | <nội dung hoặc yêu cầu viết tài liệu>\n"
            "Ví dụ: /file huong_dan.md | Viết hướng dẫn dùng Git cơ bản",
        )
        return

    if "|" in payload:
        fname_part, req_part = payload.split("|", 1)
        filename = re.sub(r"[^a-zA-Z0-9_\-.]", "_", fname_part.strip()) or "tai_lieu.txt"
        content_req = req_part.strip() or "Soạn tài liệu hữu ích."
    else:
        filename = "tai_lieu.txt"
        content_req = payload

    if "." not in filename:
        filename += ".txt"

    chat_id = get_chat_id(update)
    ai_doc = ask_gemini_auto(
        chat_id,
        f"Hãy soạn nội dung đầy đủ, sạch sẽ, không cần lời chào rườm rà cho file '{filename}' với yêu cầu: {content_req}",
    )

    tmp_path = None
    try:
        suffix = os.path.splitext(filename)[1] or ".txt"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=suffix, delete=False) as tf:
            tmp_path = tf.name
            tf.write(ai_doc)
        # Đổi tên tạm thành đúng tên người dùng yêu cầu nếu có thể
        target_dir = os.path.dirname(tmp_path)
        named_path = os.path.join(target_dir, filename)
        os.replace(tmp_path, named_path)
        tmp_path = named_path

        ok = send_file_to_zalo(update, chat_id, tmp_path, caption=f"File: {filename}")
        if not ok:
            send_text_chunks(update, f"Không gửi được file lên Zalo, gửi nội dung trực tiếp:\n\n{ai_doc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def handle_message(update: Update, context):
    msg = getattr(update, "message", None)
    if not update or not msg:
        return

    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    chat_id = get_chat_id(update)

    # Nếu người dùng yêu cầu tạo ảnh bằng ngôn ngữ tự nhiên
    if user_text and is_image_request(user_text):
        prompt = clean_image_prompt(user_text)
        img, err = generate_image_auto(prompt)
        if img is not None:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_path = tf.name
                    img.save(tmp_path, format="PNG")
                if send_photo_to_zalo(update, chat_id, tmp_path, caption=prompt[:150]):
                    return
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        elif err:
            print(f"[AUTO IMG SKIP] {err}", flush=True)

    pil_image = None
    try:
        pil_image, doc_text, doc_name = extract_incoming_media(update)
        if not user_text and pil_image is None and not doc_text:
            return

        reply_text = ask_gemini_auto(
            chat_id=chat_id,
            prompt_text=user_text,
            pil_image=pil_image,
            doc_text=doc_text,
            doc_name=doc_name,
        )
        send_text_chunks(update, reply_text)
    except Exception as e:
        print(f"[HANDLE MSG ERR] {type(e).__name__}: {e}", flush=True)
        send_text_chunks(update, f"Có lỗi khi xử lý yêu cầu: {e}")
    finally:
        if pil_image is not None:
            try:
                pil_image.close()
            except Exception:
                pass


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("img", img_command))
dispatcher.add_handler(CommandHandler("file", file_command))
dispatcher.add_handler(MessageHandler(~filters.COMMAND, handle_message))


# ==================== WEBHOOK & TỰ ĐỘNG ĐĂNG KÝ ====================

def register_webhook_with_retry(url: str, secret_token: str, retries: int = 3, timeout: int = 30):
    if not url:
        return False, "Chưa cấu hình biến môi trường WEBHOOK_URL"

    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/setWebhook"
    payload = {"url": url, "secret_token": secret_token}
    last_error = ""

    for attempt in range(1, retries + 1):
        try:
            resp = http_session.post(api_url, json=payload, timeout=timeout)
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
