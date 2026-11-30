import asyncio
import base64
import inspect
import io
import os
import re
import tempfile
import threading
import time
import traceback
import requests
from flask import Flask, request
from google import genai
from google.genai import types
from PIL import Image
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

# Chế độ Tự động: ưu tiên model chính, tự chuyển sang model dự phòng nếu lỗi/nghẽn
MODELS_TEXT = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-3.5-flash-lite,gemini-2.5-flash,gemini-2.5-flash-lite",
    ).split(",")
    if m.strip()
]

# Model tạo ảnh của Gemini (có thể đổi qua biến môi trường GEMINI_IMAGE_MODELS)
MODELS_IMAGE = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_IMAGE_MODELS",
        "gemini-2.5-flash-image,imagen-3.0-generate-002",
    ).split(",")
    if m.strip()
]

# Giới hạn tài nguyên để chạy bền trên Render Free
MAX_HISTORY_TURNS = 16
MAX_ACTIVE_CHATS = 50
MAX_ATTACHMENT_BYTES = 6 * 1024 * 1024  # 6 MB

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI trên Zalo hoạt động như Gemini, đặt tư duy suy luận, phân tích và giải quyết vấn đề lên hàng đầu. "
    "Hãy hiểu sâu ý định người dùng (làm bài tập, giải thích kỹ thuật, viết/biên tập tài liệu, tra cứu/phân tích hình ảnh, "
    "lập kế hoạch, hướng dẫn từng bước). Trả lời rõ ràng, logic, chính xác, trình bày gọn gàng dễ đọc trên Zalo "
    "và duy trì mạch hội thoại liên tục."
)

# Lưu lịch sử gọn theo chat_id: {chat_id: [{"role": "user"|"model", "text": "..."}]}
conversation_history = {}
last_raw_payload = {}
app = Flask(__name__)


# ==================== TIỆN ÍCH ASYNC / ZALO API ====================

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
            ("chat", "id"),
            ("sender", "id"),
            ("user_id",),
        ]:
            cur = raw_data
            for k in path:
                if isinstance(cur, dict) and k in cur:
                    cur = cur[k]
                else:
                    cur = None
                    break
            if cur is not None:
                return str(cur)

    return "default"


def send_text_message(update: Update, chat_id: str, text: str):
    if not text:
        return
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        sent = False
        if update and getattr(update, "message", None):
            try:
                run_async_or_sync(update.message.reply_text(chunk))
                sent = True
            except Exception as e:
                print(f"[REPLY_TEXT FALLBACK] {e}", flush=True)

        if not sent and chat_id != "default":
            try:
                api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendMessage"
                requests.post(
                    api_url,
                    json={"chat_id": chat_id, "text": chunk},
                    timeout=20,
                )
            except Exception as e:
                print(f"[SEND_MESSAGE HTTP ERROR] {e}", flush=True)


def send_photo_to_zalo(update: Update, chat_id: str, pil_image: Image.Image, caption: str = "") -> bool:
    """Thử gửi ảnh PIL lên Zalo qua SDK hoặc HTTP API; trả về True nếu gửi được."""
    buf = io.BytesIO()
    rgb_img = pil_image.convert("RGB")
    rgb_img.save(buf, format="JPEG", quality=85, optimize=True)
    img_bytes = buf.getvalue()
    buf.close()

    if not img_bytes:
        return False

    # Thử qua SDK nếu có reply_photo / send_photo
    if update and getattr(update, "message", None):
        reply_photo_fn = getattr(update.message, "reply_photo", None)
        if callable(reply_photo_fn):
            try:
                f = io.BytesIO(img_bytes)
                f.name = "generated.jpg"
                run_async_or_sync(reply_photo_fn(photo=f, caption=caption[:500]))
                return True
            except Exception as e:
                print(f"[SDK REPLY_PHOTO ERR] {e}", flush=True)

    # Thử qua HTTP API multipart/form-data tới /sendPhoto
    if chat_id != "default":
        try:
            url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
            files = {"photo": ("generated.jpg", img_bytes, "image/jpeg")}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:500]
            resp = requests.post(url, data=data, files=files, timeout=30)
            if resp.ok:
                try:
                    j = resp.json()
                    if j.get("ok") is True or j.get("error_code") == 0:
                        return True
                except Exception:
                    return True
            print(f"[HTTP SEND_PHOTO RESP] {resp.status_code} {resp.text[:300]}", flush=True)
        except Exception as e:
            print(f"[HTTP SEND_PHOTO ERR] {e}", flush=True)

    return False


# ==================== TRÍCH XUẤT ẢNH / FILE TỪ TIN NHẮN ZALO ====================

def _download_url_bytes(url: str) -> bytes | None:
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        r = requests.get(url, timeout=20, stream=True)
        if not r.ok:
            return None
        content = r.content
        if len(content) > MAX_ATTACHMENT_BYTES:
            return None
        return content
    except Exception as e:
        print(f"[DOWNLOAD ATTACHMENT ERR] {e}", flush=True)
        return None


def extract_media_and_files(update: Update, raw_data: dict | None):
    """
    Trích xuất ảnh (PIL.Image) và nội dung tài liệu/file văn bản nếu có trong tin nhắn Zalo.
    Trả về: (images: list[Image.Image], doc_texts: list[str], extra_note: str)
    """
    images: list[Image.Image] = []
    doc_texts: list[str] = []
    notes: list[str] = []

    candidate_urls = []
    text_exts = (".txt", ".md", ".csv", ".json", ".py", ".c", ".cpp", ".h", ".ino", ".m", ".html", ".css", ".js", ".log", ".yaml", ".yml", ".xml")

    def scan_obj(obj):
        if isinstance(obj, dict):
            # Tìm URL ảnh / file phổ biến
            for key in ("url", "file_url", "photo_url", "image_url", "download_url", "path"):
                val = obj.get(key)
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    candidate_urls.append((val, str(obj.get("file_name") or obj.get("name") or "")))
            # Nếu có nội dung text/base64 trực tiếp
            if "content" in obj and isinstance(obj["content"], str) and len(obj["content"]) < 80000:
                fname = str(obj.get("file_name") or obj.get("name") or "file")
                doc_texts.append(f"[Tài liệu: {fname}]\n{obj['content']}")
            for v in obj.values():
                scan_obj(v)
        elif isinstance(obj, list):
            for item in obj:
                scan_obj(item)

    if isinstance(raw_data, dict):
        scan_obj(raw_data)

    # Khử trùng URL
    seen_urls = set()
    for url, fname in candidate_urls:
        if url in seen_urls:
            continue
        seen_urls.add(url)
        raw_bytes = _download_url_bytes(url)
        if not raw_bytes:
            continue

        # Thử mở như ảnh trước
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img.load()
            images.append(img)
            continue
        except Exception:
            pass

        # Nếu không phải ảnh, thử đọc như file văn bản / tài liệu
        lower_name = fname.lower() + " " + url.lower()
        if any(ext in lower_name for ext in text_exts) or len(raw_bytes) < 200_000:
            try:
                decoded = raw_bytes.decode("utf-8", errors="replace")
                if decoded.strip():
                    doc_texts.append(f"[File: {fname or 'attachment'}]\n{decoded[:15000]}")
                    continue
            except Exception:
                pass

        notes.append(f"Có tệp đính kèm ({fname or 'file'}) nhưng định dạng nhị phân phức tạp.")

    return images, doc_texts, "\n".join(notes)


# ==================== BỘ NÃO GEMINI (AI SUY LUẬN, TẠO ẢNH, TÀI LIỆU) ====================

def prune_chats_if_needed():
    while len(conversation_history) > MAX_ACTIVE_CHATS:
        oldest_key = next(iter(conversation_history))
        conversation_history.pop(oldest_key, None)


def save_turn(chat_id: str, user_summary: str, model_summary: str):
    history = conversation_history.setdefault(chat_id, [])
    history.append({"role": "user", "text": user_summary[:2000]})
    history.append({"role": "model", "text": model_summary[:2500]})
    if len(history) > MAX_HISTORY_TURNS * 2:
        conversation_history[chat_id] = history[-MAX_HISTORY_TURNS * 2 :]
    prune_chats_if_needed()


def build_history_contents(chat_id: str):
    history = conversation_history.get(chat_id, [])
    recent = history[-MAX_HISTORY_TURNS:]
    return [{"role": item["role"], "parts": [{"text": item["text"]}]} for item in recent]


def is_image_generation_request(prompt: str) -> bool:
    p = prompt.lower().strip()
    keywords = [
        "tạo ảnh", "tạo hình", "vẽ ảnh", "vẽ hình", "vẽ tranh",
        "generate image", "create image", "draw an image", "draw a picture",
        "ảnh minh họa", "hình minh họa",
    ]
    return any(k in p for k in keywords)


def generate_image_with_gemini(prompt: str) -> tuple[Image.Image | None, str]:
    """Dùng AI tinh chỉnh prompt rồi gọi model tạo ảnh của Gemini."""
    refined_prompt = prompt
    try:
        refine_resp = ai_client.models.generate_content(
            model=MODELS_TEXT[0],
            contents=(
                "Chuyển yêu cầu tạo ảnh sau thành một câu mô tả hình ảnh (prompt) chi tiết, "
                "rõ ràng, bố cục tốt (ưu tiên tiếng Anh súc tích nếu cần): " + prompt
            ),
        )
        if getattr(refine_resp, "text", None) and refine_resp.text.strip():
            refined_prompt = refine_resp.text.strip()[:1200]
    except Exception:
        pass

    last_err = ""
    for img_model in MODELS_IMAGE:
        try:
            resp = ai_client.models.generate_content(
                model=img_model,
                contents=refined_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            candidates = getattr(resp, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        raw_img = inline_data.data
                        if isinstance(raw_img, str):
                            raw_img = base64.b64decode(raw_img)
                        pil_img = Image.open(io.BytesIO(raw_img))
                        pil_img.load()
                        return pil_img, refined_prompt
        except Exception as e:
            last_err = f"{img_model}: {type(e).__name__}: {e}"
            print(f"[IMAGE GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, last_err


def reason_and_respond(
    chat_id: str,
    user_prompt: str,
    images: list[Image.Image] | None = None,
    doc_texts: list[str] | None = None,
) -> str:
    """
    AI suy luận làm gốc: kết hợp lịch sử hội thoại, ảnh/tài liệu đính kèm và tự chuyển model dự phòng.
    """
    contents = build_history_contents(chat_id)

    current_parts = []
    if doc_texts:
        joined_docs = "\n\n---\n\n".join(doc_texts)
        current_parts.append(f"Nội dung tài liệu/file đính kèm:\n{joined_docs}")

    prompt_final = user_prompt or (
        "Hãy phân tích, giải thích và hỗ trợ chi tiết nội dung ảnh/tài liệu được cung cấp."
    )
    current_parts.append(prompt_final)

    if images:
        # Giới hạn tối đa 2 ảnh mỗi lượt để tiết kiệm RAM & băng thông
        for img in images[:2]:
            current_parts.append(img)

    contents.append({"role": "user", "parts": current_parts})

    last_err = None
    for model_name in MODELS_TEXT:
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.6,
                ),
            )
            reply = (getattr(resp, "text", None) or "").strip()
            if reply:
                history_note = prompt_final + (" [kèm ảnh/tài liệu]" if (images or doc_texts) else "")
                save_turn(chat_id, history_note, reply)
                return reply
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AI TEXT FALLBACK] {last_err}", flush=True)
            continue

    return (
        "Hiện tại các model AI đang bận hoặc giới hạn lượt tạm thời, bạn thử lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


# ==================== HANDLERS ZALO BOT ====================

def start(update: Update, context):
    chat_id = get_chat_id(update, last_raw_payload.get(str(id(update))))
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_text_message(
        update,
        chat_id,
        f"Xin chào {user_name}! Tôi là trợ lý AI Zalo (vận hành như Gemini).\n"
        "- Trò chuyện, giải bài tập, giải thích, viết tài liệu/hướng dẫn\n"
        "- Phân tích/tra cứu ảnh hoặc tài liệu gửi kèm\n"
        "- Tạo ảnh: nhắn 'tạo ảnh ...' hoặc 'vẽ hình ...'\n"
        "- Gõ /reset để xóa ngữ cảnh hội thoại cũ.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_text_message(update, chat_id, "Đã xóa lịch sử hội thoại. Chúng ta bắt đầu chủ đề mới nhé!")


def handle_all_messages(update: Update, context):
    if not update:
        return

    raw_data = last_raw_payload.pop(str(id(update)), None)
    chat_id = get_chat_id(update, raw_data)

    msg = getattr(update, "message", None)
    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    if not user_text and isinstance(raw_data, dict):
        m_obj = raw_data.get("message") or raw_data
        if isinstance(m_obj, dict):
            user_text = str(m_obj.get("text") or m_obj.get("caption") or "").strip()

    # Bỏ qua nếu là lệnh đã có CommandHandler xử lý
    if user_text.startswith("/start") or user_text.startswith("/reset"):
        return

    images, doc_texts, media_note = extract_media_and_files(update, raw_data)
    if media_note and not user_text and not images and not doc_texts:
        send_text_message(update, chat_id, media_note)
        return

    if not user_text and not images and not doc_texts:
        return

    # Nhánh 1: Yêu cầu tạo ảnh bằng AI và gửi lên Zalo
    if user_text and not images and is_image_generation_request(user_text):
        pil_img, info_or_err = generate_image_with_gemini(user_text)
        if pil_img is not None:
            sent_ok = send_photo_to_zalo(
                update,
                chat_id,
                pil_img,
                caption=f"Ảnh AI: {user_text[:200]}",
            )
            if sent_ok:
                save_turn(chat_id, user_text, f"[Đã tạo và gửi ảnh: {info_or_err[:200]}]")
                return
            # Nếu Zalo từ chối gửi trực tiếp file ảnh, lưu tạm rồi báo rõ & mô tả chi tiết
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    pil_img.convert("RGB").save(tf, format="JPEG", quality=85)
                    tmp_path = tf.name
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

            fallback_text = reason_and_respond(
                chat_id,
                f"Người dùng yêu cầu tạo ảnh '{user_text}' nhưng API Zalo hiện chưa nhận gửi ảnh trực tiếp qua endpoint hiện tại. "
                f"Hãy mô tả chi tiết bố cục/chi tiết hình ảnh đã tạo và hướng dẫn cách tải/sử dụng prompt này: {info_or_err}",
            )
            send_text_message(update, chat_id, fallback_text)
            return

    # Nhánh 2: AI suy luận & giải quyết mọi tác vụ (văn bản, ảnh, tài liệu, bài tập, viết tài liệu...)
    reply_text = reason_and_respond(
        chat_id,
        user_text,
        images=images,
        doc_texts=doc_texts,
    )
    if media_note:
        reply_text = f"{reply_text}\n\n({media_note})"

    send_text_message(update, chat_id, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(MessageHandler(filters.ALL, handle_all_messages))


# ==================== WEBHOOK & AUTO SETUP ====================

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
    return "Zalo Gemini-like AI Bot is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        update = Update.de_json(data, bot)
        if update is not None:
            last_raw_payload[str(id(update))] = data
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
