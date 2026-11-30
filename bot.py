import asyncio
import inspect
import io
import mimetypes
import os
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

# Giữ đúng cấu hình model ưu tiên và dự phòng như code đang chạy
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Model tạo ảnh (có thể ghi đè qua biến môi trường GEMINI_IMAGE_MODEL nếu cần)
IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image").strip()

MAX_HISTORY_TURNS = 20
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15MB để an toàn RAM trên Render Free

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI trên Zalo, trò chuyện tự nhiên, rõ ràng và hữu ích như ChatGPT/Gemini. "
    "Khi người dùng gửi hình ảnh hoặc tài liệu (bài tập, đề bài, sơ đồ, tài liệu kỹ thuật/học tập), "
    "hãy đọc kỹ, phân tích chính xác, giải thích từng bước rõ ràng và hướng dẫn dễ hiểu. "
    "Trả lời mạch lạc, vừa đủ đọc trên điện thoại, giữ đúng ngữ cảnh hội thoại hiện tại."
)

# Lưu lịch sử dạng list các Part/dict theo chat_id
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


def send_photo_to_chat(chat_id: str, image_bytes: bytes, mime_type: str = "image/png", caption: str = ""):
    ext = "jpg" if "jpeg" in mime_type else ("webp" if "webp" in mime_type else "png")
    filename = f"generated.{ext}"

    # Ưu tiên gọi HTTP API sendPhoto của Zalo Bot Platform
    url = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto"
    data = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption[:1000]

    files = {"photo": (filename, io.BytesIO(image_bytes), mime_type)}
    resp = requests.post(url, data=data, files=files, timeout=30)
    if resp.ok:
        return True, resp.text

    # Dự phòng qua SDK nếu có phương thức send_photo
    if hasattr(bot, "send_photo"):
        run_async_or_sync(
            bot.send_photo(chat_id=chat_id, photo=io.BytesIO(image_bytes), caption=caption[:1000])
        )
        return True, "Sent via SDK"

    return False, f"HTTP {resp.status_code}: {resp.text}"


def guess_mime_type(filename: str, fallback: str = "application/octet-stream") -> str:
    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed:
            return guessed
    return fallback


def extract_attachments_from_message(msg) -> list[dict]:
    """Trích xuất danh sách tệp/ảnh đính kèm từ object message của Zalo SDK."""
    found = []
    if not msg:
        return found

    # 1. Ảnh dạng list (thường gặp: photo = [PhotoSize, ...])
    photos = getattr(msg, "photo", None)
    if isinstance(photos, list) and photos:
        best_photo = photos[-1]
        file_url = getattr(best_photo, "file_url", None) or getattr(best_photo, "url", None)
        file_path = getattr(best_photo, "file_path", None)
        file_id = getattr(best_photo, "file_id", None)
        found.append(
            {
                "kind": "image",
                "name": "image.jpg",
                "mime_type": "image/jpeg",
                "url": file_url or file_path,
                "file_id": file_id,
            }
        )

    # 2. Tài liệu / file đính kèm
    for attr in ("document", "file", "attachment"):
        obj = getattr(msg, attr, None)
        if obj:
            fname = (
                getattr(obj, "file_name", None)
                or getattr(obj, "name", None)
                or f"{attr}_file"
            )
            mime = getattr(obj, "mime_type", None) or guess_mime_type(fname)
            furl = getattr(obj, "file_url", None) or getattr(obj, "url", None) or getattr(obj, "file_path", None)
            fid = getattr(obj, "file_id", None)
            found.append(
                {
                    "kind": "image" if mime.startswith("image/") else "file",
                    "name": fname,
                    "mime_type": mime,
                    "url": furl,
                    "file_id": fid,
                }
            )

    # 3. Danh sách attachments nếu SDK trả về mảng
    atts = getattr(msg, "attachments", None)
    if isinstance(atts, list):
        for item in atts:
            fname = getattr(item, "file_name", None) or getattr(item, "name", None) or "attachment"
            mime = getattr(item, "mime_type", None) or guess_mime_type(fname)
            furl = getattr(item, "file_url", None) or getattr(item, "url", None) or getattr(item, "file_path", None)
            fid = getattr(item, "file_id", None)
            found.append(
                {
                    "kind": "image" if mime.startswith("image/") else "file",
                    "name": fname,
                    "mime_type": mime,
                    "url": furl,
                    "file_id": fid,
                }
            )

    return found


def download_attachment_bytes(att: dict) -> tuple[bytes | None, str]:
    url = (att.get("url") or "").strip()
    file_id = (att.get("file_id") or "").strip()

    # Nếu chưa có URL trực tiếp mà có file_id, thử hỏi getFile qua HTTP API của Zalo
    if not url and file_id:
        try:
            r = requests.get(
                f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/getFile",
                params={"file_id": file_id},
                timeout=15,
            )
            if r.ok:
                j = r.json()
                res = j.get("result") or {}
                fpath = res.get("file_path") or res.get("url") or ""
                if fpath:
                    url = fpath if fpath.startswith("http") else f"https://bot-api.zaloplatforms.com/file/bot{ZALO_TOKEN}/{fpath.lstrip('/')}"
        except Exception as e:
            return None, f"Không lấy được đường dẫn file từ file_id: {e}"

    if not url:
        return None, "Không tìm thấy URL tệp đính kèm từ Zalo."

    if url.startswith("/"):
        url = f"https://bot-api.zaloplatforms.com{url}"

    try:
        resp = requests.get(url, timeout=25, stream=True)
        resp.raise_for_status()
        buf = io.BytesIO()
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    return None, f"Tệp vượt quá giới hạn {MAX_FILE_BYTES // (1024 * 1024)}MB."
                buf.write(chunk)
        content = buf.getvalue()
        if not content:
            return None, "Tệp tải về rỗng."
        return content, ""
    except Exception as e:
        return None, f"Lỗi tải tệp: {e}"


def build_user_turn_parts(prompt_text: str, attachments: list[dict]) -> tuple[list, list[str]]:
    parts = []
    notes = []

    for att in attachments:
        data, err = download_attachment_bytes(att)
        if err:
            notes.append(f"[{att.get('name', 'file')}: {err}]")
            continue

        mime = att.get("mime_type") or guess_mime_type(att.get("name", ""))
        # Với file mã nguồn/văn bản thuần, đọc text để đưa rõ ràng hơn
        text_exts = (".txt", ".csv", ".json", ".md", ".py", ".js", ".html", ".css", ".c", ".cpp", ".h", ".m", ".ino")
        fname_lower = (att.get("name") or "").lower()
        if mime.startswith("text/") or fname_lower.endswith(text_exts):
            try:
                decoded = data.decode("utf-8", errors="replace")[:30000]
                parts.append(
                    types.Part.from_text(
                        text=f"Nội dung tệp '{att.get('name', 'document')}':\n```\n{decoded}\n```"
                    )
                )
                continue
            except Exception:
                pass

        parts.append(types.Part.from_bytes(data=data, mime_type=mime))

    effective_prompt = prompt_text.strip()
    if not effective_prompt:
        if parts:
            effective_prompt = (
                "Hãy đọc và phân tích kỹ nội dung tệp/hình ảnh đính kèm. "
                "Nếu là bài tập hoặc đề bài, hãy giải chi tiết và giải thích dễ hiểu."
            )
        elif notes:
            effective_prompt = "Người dùng gửi tệp nhưng gặp lỗi: " + "; ".join(notes)

    if effective_prompt:
        parts.append(types.Part.from_text(text=effective_prompt))

    return parts, notes


def generate_ai_reply_auto(chat_id: str, user_parts: list, summary_for_history: str) -> str:
    history = conversation_history.get(chat_id, [])
    recent_history = history[-MAX_HISTORY_TURNS:]

    contents = list(recent_history)
    contents.append(types.Content(role="user", parts=user_parts))

    last_err = None
    for model_name in MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                ),
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                updated = list(recent_history)
                updated.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=summary_for_history)])
                )
                updated.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=reply_text)])
                )
                conversation_history[chat_id] = updated[-MAX_HISTORY_TURNS * 2 :]
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        "Hiện tại AI đang gặp sự cố hoặc quá lượt tạm thời, bạn thử nhắn lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def generate_image_with_gemini(prompt: str) -> tuple[bytes | None, str, str]:
    try:
        response = ai_client.models.generate_content(
            model=IMAGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )
        caption = ""
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    mime = getattr(inline, "mime_type", None) or "image/png"
                    raw = inline.data
                    if isinstance(raw, str):
                        import base64

                        raw = base64.b64decode(raw)
                    return bytes(raw), mime, caption
                part_text = getattr(part, "text", None)
                if part_text and not caption:
                    caption = part_text.strip()

        return None, "image/png", caption or "Model không trả về dữ liệu hình ảnh."
    except Exception as e:
        return None, "image/png", f"Lỗi tạo ảnh ({IMAGE_MODEL}): {type(e).__name__}: {e}"


def start(update: Update, context):
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI (chế độ Tự động) trên Zalo.\n"
        "- Nhắn tin bình thường để hỏi đáp, làm bài tập, giải thích, hướng dẫn.\n"
        "- Gửi ảnh hoặc tài liệu để tôi đọc và phân tích.\n"
        "- Gõ /anh <mô tả> để tạo hình ảnh.\n"
        "- Gõ /reset để xóa ngữ cảnh hội thoại.",
    )


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    send_reply(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def create_image_command(update: Update, context):
    if not update or not getattr(update, "message", None):
        return

    raw_text = (getattr(update.message, "text", None) or "").strip()
    args = getattr(context, "args", None) or []
    prompt = " ".join(args).strip()
    if not prompt and raw_text:
        parts = raw_text.split(maxsplit=1)
        if len(parts) > 1:
            prompt = parts[1].strip()

    if not prompt:
        send_reply(update, "Vui lòng nhập mô tả ảnh. Ví dụ:\n/anh sơ đồ khối mạch điều khiển bơm nước tự động")
        return

    chat_id = get_chat_id(update)
    send_reply(update, "Đang tạo hình ảnh, bạn chờ một chút nhé...")

    img_bytes, mime_type, info = generate_image_with_gemini(prompt)
    if img_bytes:
        ok, err_detail = send_photo_to_chat(chat_id, img_bytes, mime_type=mime_type, caption=prompt)
        if not ok:
            send_reply(update, f"Đã tạo ảnh nhưng gửi lên Zalo lỗi: {err_detail}")
    else:
        send_reply(update, f"Không thể tạo ảnh: {info}")


def handle_any_message(update: Update, context):
    msg = getattr(update, "message", None) if update else None
    if not msg:
        return

    raw_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()
    if raw_text.startswith("/anh ") or raw_text.startswith("/image "):
        context.args = raw_text.split(maxsplit=1)[1:]
        create_image_command(update, context)
        return

    attachments = extract_attachments_from_message(msg)
    if not raw_text and not attachments:
        return

    user_parts, notes = build_user_turn_parts(raw_text, attachments)
    if not user_parts:
        send_reply(update, "Không đọc được nội dung tin nhắn hoặc tệp đính kèm.")
        return

    att_names = [a.get("name", "tệp") for a in attachments]
    summary_for_history = raw_text
    if att_names:
        prefix = f"[Đính kèm: {', '.join(att_names)}] "
        summary_for_history = prefix + (raw_text or "Phân tích tệp/ảnh đính kèm")
    if notes:
        summary_for_history += " (" + "; ".join(notes) + ")"

    chat_id = get_chat_id(update)
    reply_text = generate_ai_reply_auto(chat_id, user_parts, summary_for_history)
    send_reply(update, reply_text)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("anh", create_image_command))
dispatcher.add_handler(CommandHandler("image", create_image_command))
dispatcher.add_handler(MessageHandler(filters.ALL & ~filters.COMMAND, handle_any_message))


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
    return "Zalo AI Bot (Auto Multimodal) is running!", 200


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
