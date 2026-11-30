import asyncio
import inspect
import io
import os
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

# Giữ đúng chuỗi model từ bản chạy được của bạn, có thể ghi đè qua biến môi trường GEMINI_MODELS
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Danh sách model tạo ảnh (tự thử lần lượt nếu model đầu lỗi/không hỗ trợ)
IMAGE_MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image").split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 50
MAX_DOC_CHARS = 250000

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI cá nhân trên Zalo, thông minh, thân thiện và hữu ích như Gemini. "
    "Hãy giải thích mạch lạc, làm bài tập từng bước rõ ràng, phân tích chính xác hình ảnh "
    "và tài liệu được cung cấp, giữ đúng ngữ cảnh hội thoại hiện tại."
)

# Lưu lịch sử dạng list các phần tử tương thích google-genai theo chat_id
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


def send_reply(update: Update, text: str):
    if update and getattr(update, "message", None):
        chunk_size = 1800
        for i in range(0, len(text), chunk_size):
            run_async_or_sync(update.message.reply_text(text[i : i + chunk_size]))


def send_photo_to_zalo(chat_id: str, image_bytes: bytes, caption: str = ""):
    api_url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
    files = {"photo": ("generated.png", io.BytesIO(image_bytes), "image/png")}
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption[:1000]
    resp = requests.post(api_url, data=data, files=files, timeout=45)
    resp.raise_for_status()
    return resp.json()


def download_file_bytes(url: str) -> bytes:
    if not url:
        return b""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.content


def extract_text_from_document(file_bytes: bytes, file_name: str = "") -> str:
    lower_name = (file_name or "").lower()
    if lower_name.endswith(".pdf") or file_bytes.startswith(b"%PDF"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            pages_text = []
            for idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages_text.append(f"[Trang {idx + 1}]\n{txt}")
            joined = "\n\n".join(pages_text)
            return joined[:MAX_DOC_CHARS]
        except Exception as e:
            return f"(Không đọc được nội dung PDF: {e})"

    # Các file text / code / csv / json / md
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            decoded = file_bytes.decode(enc)
            return decoded[:MAX_DOC_CHARS]
        except Exception:
            continue
    return ""


def extract_incoming_media(raw_data: dict, update: Update):
    """
    Trích xuất ảnh (bytes, mime_type) hoặc tài liệu (file_name, file_bytes, url)
    từ payload JSON của Zalo hoặc object Update.
    """
    image_info = None
    doc_info = None

    msg_json = (raw_data or {}).get("message") or (raw_data or {}).get("data") or {}
    if not isinstance(msg_json, dict):
        msg_json = {}

    # Tìm URL ảnh trong các cấu trúc phổ biến
    photo_candidates = []
    for key in ("photo_url", "image_url", "url", "file_url"):
        val = msg_json.get(key)
        if isinstance(val, str) and val.startswith("http"):
            photo_candidates.append(val)

    photos = msg_json.get("photos") or msg_json.get("photo") or msg_json.get("images")
    if isinstance(photos, list) and photos:
        first = photos[-1]
        if isinstance(first, str) and first.startswith("http"):
            photo_candidates.append(first)
        elif isinstance(first, dict):
            for k in ("url", "photo_url", "image_url"):
                if isinstance(first.get(k), str) and first[k].startswith("http"):
                    photo_candidates.append(first[k])
    elif isinstance(photos, dict):
        for k in ("url", "photo_url", "image_url"):
            if isinstance(photos.get(k), str) and photos[k].startswith("http"):
                photo_candidates.append(photos[k])

    # Kiểm tra attachments nếu có
    attachments = msg_json.get("attachments") or []
    if isinstance(attachments, list):
        for att in attachments:
            if not isinstance(att, dict):
                continue
            att_type = str(att.get("type") or "").lower()
            payload = att.get("payload") if isinstance(att.get("payload"), dict) else att
            att_url = payload.get("url") or att.get("url")
            att_name = payload.get("name") or att.get("name") or ""
            if att_type in ("image", "photo") and isinstance(att_url, str) and att_url.startswith("http"):
                photo_candidates.append(att_url)
            elif isinstance(att_url, str) and att_url.startswith("http"):
                doc_info = {"name": att_name, "url": att_url}

    # Kiểm tra document/file trực tiếp
    doc_obj = msg_json.get("document") or msg_json.get("file")
    if isinstance(doc_obj, dict):
        d_url = doc_obj.get("url") or doc_obj.get("file_url")
        d_name = doc_obj.get("file_name") or doc_obj.get("name") or "document"
        if isinstance(d_url, str) and d_url.startswith("http"):
            doc_info = {"name": d_name, "url": d_url}

    # Tải ảnh nếu có
    for p_url in reversed(photo_candidates):
        try:
            img_bytes = download_file_bytes(p_url)
            if img_bytes:
                mime = "image/jpeg"
                if p_url.lower().endswith(".png") or img_bytes.startswith(b"\x89PNG"):
                    mime = "image/png"
                elif p_url.lower().endswith(".webp"):
                    mime = "image/webp"
                image_info = {"bytes": img_bytes, "mime_type": mime}
                break
        except Exception as e:
            print(f"[IMAGE DOWNLOAD ERROR] {e}", flush=True)

    # Tải tài liệu nếu có
    if doc_info and doc_info.get("url"):
        try:
            d_bytes = download_file_bytes(doc_info["url"])
            doc_info["bytes"] = d_bytes
        except Exception as e:
            print(f"[DOC DOWNLOAD ERROR] {e}", flush=True)
            doc_info = None

    return image_info, doc_info


def get_history_contents(chat_id: str):
    history = conversation_history.get(chat_id, [])
    return history[-MAX_HISTORY_TURNS:]


def save_turn_to_history(chat_id: str, user_summary: str, model_reply: str):
    history = conversation_history.setdefault(chat_id, [])
    history.append({"role": "user", "parts": [{"text": user_summary}]})
    history.append({"role": "model", "parts": [{"text": model_reply}]})
    if len(history) > MAX_HISTORY_TURNS * 2:
        conversation_history[chat_id] = history[-MAX_HISTORY_TURNS * 2 :]


def generate_ai_reply_auto(
    chat_id: str,
    prompt_text: str,
    image_info: dict = None,
    doc_info: dict = None,
) -> str:
    extra_context = ""
    doc_text = ""
    if doc_info and doc_info.get("bytes"):
        doc_name = doc_info.get("name") or "tài liệu"
        doc_text = extract_text_from_document(doc_info["bytes"], doc_name)
        if doc_text:
            extra_context = f"\n\n--- NỘI DUNG TÀI LIỆU ({doc_name}) ---\n{doc_text}\n--- HẾT TÀI LIỆU ---"
        else:
            extra_context = f"\n\n(Người dùng đã gửi file '{doc_name}' nhưng file nhị phân chưa đọc được trực tiếp)."

    effective_user_prompt = (prompt_text or "").strip()
    if not effective_user_prompt:
        if image_info:
            effective_user_prompt = "Hãy phân tích và mô tả chi tiết nội dung trong hình ảnh này."
        elif doc_info:
            effective_user_prompt = "Hãy tóm tắt và phân tích nội dung chính của tài liệu này."
        else:
            return ""

    # Xây dựng nội dung lượt gửi hiện tại (hỗ trợ cả text + ảnh)
    current_parts = []
    if image_info and image_info.get("bytes"):
        current_parts.append(
            types.Part.from_bytes(
                data=image_info["bytes"],
                mime_type=image_info.get("mime_type", "image/jpeg"),
            )
        )
    current_parts.append(effective_user_prompt + extra_context)

    contents = list(get_history_contents(chat_id))
    contents.append({"role": "user", "parts": current_parts})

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
                history_note = effective_user_prompt
                if image_info:
                    history_note += " [Đã đính kèm hình ảnh]"
                if doc_info:
                    history_note += f" [Đã đính kèm tài liệu: {doc_info.get('name', 'file')}]"
                save_turn_to_history(chat_id, history_note, reply_text)
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        "Hiện tại AI đang gặp sự cố hoặc quá lượt tạm thời, bạn thử nhắn lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def generate_image_bytes(prompt: str) -> tuple[bytes | None, str]:
    last_err = ""
    for img_model in IMAGE_MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=img_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                ),
            )
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data and getattr(inline_data, "data", None):
                        raw_img = inline_data.data
                        if isinstance(raw_img, bytes) and raw_img:
                            return raw_img, ""
        except Exception as e:
            last_err = f"{img_model}: {type(e).__name__}: {e}"
            print(f"[IMAGE GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, last_err or "Không tạo được ảnh"


def is_image_generation_request(text: str) -> tuple[bool, str]:
    stripped = (text or "").strip()
    lower = stripped.lower()
    for prefix in ("/anh ", "/ảnh ", "/draw ", "/ve ", "/vẽ "):
        if lower.startswith(prefix):
            return True, stripped[len(prefix) :].strip()
    for kw in ("tạo ảnh ", "tạo hình ", "vẽ ảnh ", "vẽ hình ", "vẽ giúp ", "tạo giúp ảnh "):
        if lower.startswith(kw):
            return True, stripped[len(kw) :].strip()
    return False, ""


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI trên Zalo.\n"
        "- Chat & nhớ ngữ cảnh, giải bài tập, giải thích, hướng dẫn\n"
        "- Gửi ảnh để phân tích/giải bài trên ảnh\n"
        "- Gửi tài liệu (PDF, TXT, CSV, code...) để tóm tắt/hỏi đáp\n"
        "- Gõ /anh <mô tả> để tạo hình ảnh\n"
        "- Gõ /reset để xóa lịch sử hội thoại",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def draw_command(update: Update, context):
    chat_id = get_chat_id(update)
    prompt = " ".join(getattr(context, "args", None) or []).strip()
    if not prompt:
        send_reply(update, "Vui lòng nhập mô tả ảnh sau lệnh. Ví dụ: /anh robot cơ điện tử màu xanh trắng")
        return

    img_bytes, err = generate_image_bytes(prompt)
    if img_bytes:
        try:
            send_photo_to_zalo(chat_id, img_bytes, caption=f"Ảnh tạo từ mô tả: {prompt}")
            save_turn_to_history(chat_id, f"[Yêu cầu tạo ảnh: {prompt}]", "[Đã gửi hình ảnh được tạo]")
            return
        except Exception as e:
            err = f"Gửi ảnh lên Zalo lỗi: {e}"

    send_reply(update, f"Không thể tạo hoặc gửi ảnh lúc này ({err}). Bạn thử lại sau nhé.")


def handle_message(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    msg = update.message
    user_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    chat_id = get_chat_id(update)
    raw_data = getattr(app, "_current_webhook_payload", {}) or {}

    image_info, doc_info = extract_incoming_media(raw_data, update)

    # Nếu không có chữ, không có ảnh và không có tài liệu thì bỏ qua
    if not user_text and not image_info and not doc_info:
        return

    # Kiểm tra yêu cầu tạo ảnh nếu chỉ có text
    if user_text and not image_info and not doc_info:
        is_draw, img_prompt = is_image_generation_request(user_text)
        if is_draw:
            if not img_prompt:
                send_reply(update, "Bạn hãy mô tả chi tiết hình ảnh muốn tạo nhé (ví dụ: /anh cảnh hoàng hôn trên biển).")
                return
            img_bytes, err = generate_image_bytes(img_prompt)
            if img_bytes:
                try:
                    send_photo_to_zalo(chat_id, img_bytes, caption=f"Ảnh tạo từ mô tả: {img_prompt}")
                    save_turn_to_history(chat_id, f"[Yêu cầu tạo ảnh: {img_prompt}]", "[Đã gửi hình ảnh được tạo]")
                    return
                except Exception as e:
                    err = f"Gửi ảnh lên Zalo lỗi: {e}"
            send_reply(update, f"Không thể tạo ảnh lúc này ({err}). Bạn thử lại sau nhé.")
            return

    reply_text = generate_ai_reply_auto(
        chat_id=chat_id,
        prompt_text=user_text,
        image_info=image_info,
        doc_info=doc_info,
    )
    if reply_text:
        send_reply(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("anh", draw_command))
dispatcher.add_handler(CommandHandler("draw", draw_command))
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
    return "Zalo AI Bot (Auto) is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        app._current_webhook_payload = data
        update = Update.de_json(data, bot)
        if update is not None:
            run_async_or_sync(dispatcher.process_update(update))
        return "ok", 200
    except Exception as e:
        print(f"[WEBHOOK ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return "ok", 200
    finally:
        app._current_webhook_payload = {}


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
