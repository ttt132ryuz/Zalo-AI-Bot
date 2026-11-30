import asyncio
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

# Giữ đúng chuỗi model ưu tiên như bản đang chạy của bạn
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash,gemini-2.5-flash-image").split(",")
    if m.strip()
]

# Model tạo ảnh (có thể đổi qua biến môi trường GEMINI_IMAGE_MODEL trên Render nếu cần)
IMAGE_MODELS = [
    m.strip()
    for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image,gemini-3.5-flash-lite").split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 16  # Giới hạn số lượt lưu để tiết kiệm RAM và token

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI thông minh trên Zalo hoạt động như Gemini. "
    "Hãy dùng tư duy phân tích logic làm gốc để giải bài tập, giải thích kỹ thuật, "
    "hướng dẫn từng bước, đọc/soạn tài liệu và trả lời tự nhiên, chính xác. "
    "Nếu người dùng yêu cầu xuất file tài liệu/báo cáo/mã nguồn/bảng dữ liệu để tải về, "
    "hãy trình bày tóm tắt rõ ràng và đặt nội dung file trong khối ```file:<ten_file> ... ``` (ví dụ ```file:bao_cao.md hoặc ```file:ghi_chu.txt) "
    "để hệ thống tự đóng gói gửi kèm file cho họ."
)

conversation_history = {}
app = Flask(__name__)
bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

ZALO_API_BASE = f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}"


# ==================== TIỆN ÍCH CHẠY SYNC / ASYNC & LẤY ID ====================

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


def get_chat_id(update: Update, raw_data: dict = None) -> str:
    msg = getattr(update, "message", None)
    chat = getattr(msg, "chat", None) if msg else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return str(chat.id)

    user = getattr(update, "effective_user", None) or getattr(msg, "from_user", None)
    if user is not None and getattr(user, "id", None) is not None:
        return str(user.id)

    if isinstance(raw_data, dict):
        result = raw_data.get("result") or raw_data.get("message") or raw_data
        if isinstance(result, dict):
            for path in [
                ("chat", "id"),
                ("from", "id"),
                ("sender", "id"),
                ("user", "id"),
            ]:
                cur = result
                for k in path:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                if cur is not None:
                    return str(cur)
    return "default"


# ==================== GỬI TIN NHẮN / ẢNH / FILE LÊN ZALO ====================

def zalo_send_text(chat_id: str, update: Update, text: str):
    if not text:
        return
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        part = text[i : i + chunk_size]
        sent = False
        if update and getattr(update, "message", None) and hasattr(update.message, "reply_text"):
            try:
                run_async_or_sync(update.message.reply_text(part))
                sent = True
            except Exception:
                sent = False
        if not sent and chat_id != "default":
            try:
                requests.post(
                    f"{ZALO_API_BASE}/sendMessage",
                    json={"chat_id": chat_id, "text": part},
                    timeout=20,
                )
            except Exception as e:
                print(f"[ZALO SEND TEXT ERR] {e}", flush=True)


def zalo_send_photo_bytes(chat_id: str, image_bytes: bytes, caption: str = "") -> bool:
    if not image_bytes or chat_id == "default":
        return False

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        # Thử gọi SDK nếu có send_photo
        if hasattr(bot, "send_photo"):
            try:
                with open(tmp_path, "rb") as f:
                    res = bot.send_photo(chat_id=chat_id, photo=f, caption=caption[:200] if caption else None)
                    run_async_or_sync(res)
                return True
            except Exception:
                pass

        # Fallback gọi thẳng HTTP API sendPhoto
        with open(tmp_path, "rb") as f:
            files = {"photo": ("generated_image.png", f, "image/png")}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:200]
            resp = requests.post(f"{ZALO_API_BASE}/sendPhoto", data=data, files=files, timeout=30)
            return resp.ok
    except Exception as e:
        print(f"[ZALO SEND PHOTO ERR] {e}", flush=True)
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def zalo_send_file_bytes(chat_id: str, filename: str, file_bytes: bytes, caption: str = "") -> bool:
    if not file_bytes or chat_id == "default":
        return False

    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename or "document.txt")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{safe_name}") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        with open(tmp_path, "rb") as f:
            files = {"file": (safe_name, f, "application/octet-stream")}
            data = {"chat_id": chat_id}
            if caption:
                data["caption"] = caption[:200]
            resp = requests.post(f"{ZALO_API_BASE}/sendFile", data=data, files=files, timeout=30)
            return resp.ok
    except Exception as e:
        print(f"[ZALO SEND FILE ERR] {e}", flush=True)
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ==================== ĐỌC ẢNH / TÀI LIỆU ĐÍNH KÈM TỪ ZALO ====================

def extract_media_from_raw(raw_data: dict):
    """Trích xuất URL ảnh hoặc file đính kèm (nếu có) từ JSON webhook của Zalo."""
    if not isinstance(raw_data, dict):
        return []

    attachments = []
    stack = [raw_data]
    seen_urls = set()

    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            # Tìm các khóa thường chứa URL hoặc tên file
            url = cur.get("url") or cur.get("file_url") or cur.get("photo_url") or cur.get("download_url")
            name = cur.get("file_name") or cur.get("name") or "attachment"
            if isinstance(url, str) and url.startswith("http") and url not in seen_urls:
                seen_urls.add(url)
                mime = cur.get("mime_type") or ""
                is_img = (
                    "image" in mime.lower()
                    or any(url.lower().split("?")[0].endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp"))
                    or "photo" in str(cur).lower()
                )
                attachments.append({"type": "image" if is_img else "file", "url": url, "name": name})
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append(item)

    return attachments[:3]  # Giới hạn tối đa 3 file/ảnh mỗi tin để nhẹ RAM


def download_bytes_safely(url: str, max_bytes: int = 8 * 1024 * 1024):
    try:
        r = requests.get(url, timeout=20, stream=True)
        if not r.ok:
            return None
        buf = io.BytesIO()
        total = 0
        for chunk in r.iter_content(chunk_size=16384):
            if chunk:
                total += len(chunk)
                if total > max_bytes:
                    return None
                buf.write(chunk)
        return buf.getvalue()
    except Exception:
        return None


# ==================== TRÍ TUỆ AI (SUY LUẬN, VĂN BẢN, ẢNH, TÀI LIỆU) ====================

def is_image_generation_request(text: str) -> bool:
    low = text.lower().strip()
    triggers = (
        "tạo ảnh", "tạo hình", "vẽ ảnh", "vẽ hình", "vẽ tranh",
        "generate image", "draw ", "create image", "ảnh minh họa", "hình minh họa"
    )
    return any(t in low for t in triggers)


def generate_image_with_gemini(prompt: str):
    """Thử tạo ảnh qua các model trong IMAGE_MODELS và trả về bytes PNG/JPEG."""
    for model_name in IMAGE_MODELS:
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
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
                    if inline and getattr(inline, "data", None):
                        raw_img = inline.data
                        if isinstance(raw_img, bytes):
                            return raw_img
        except Exception as e:
            print(f"[IMAGE GEN FALLBACK] {model_name}: {type(e).__name__}: {e}", flush=True)
            continue
    return None


def build_parts_with_history(chat_id: str, new_parts: list):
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
    contents.append(types.Content(role="user", parts=new_parts))
    return contents


def ask_gemini_auto(chat_id: str, user_text: str, media_items: list = None) -> str:
    new_parts = []
    summary_for_history = user_text or "[Gửi tệp đính kèm]"

    for item in (media_items or []):
        data_bytes = download_bytes_safely(item["url"])
        if not data_bytes:
            continue
        if item["type"] == "image":
            new_parts.append(types.Part.from_bytes(data=data_bytes, mime_type="image/jpeg"))
            summary_for_history = f"{summary_for_history} [Ảnh: {item['name']}]".strip()
        else:
            # Thử đọc nội dung text nếu là file văn bản/code/csv/md/json; nếu không thì gửi dạng bytes
            fname = item.get("name", "document.txt")
            text_exts = (".txt", ".md", ".csv", ".json", ".py", ".c", ".cpp", ".h", ".js", ".html", ".xml", ".yaml", ".yml", ".log")
            if fname.lower().endswith(text_exts):
                try:
                    decoded = data_bytes.decode("utf-8", errors="replace")[:25000]
                    new_parts.append(
                        types.Part.from_text(text=f"Nội dung file '{fname}':\n```\n{decoded}\n```")
                    )
                except Exception:
                    new_parts.append(types.Part.from_bytes(data=data_bytes, mime_type="application/octet-stream"))
            else:
                new_parts.append(types.Part.from_bytes(data=data_bytes, mime_type="application/octet-stream"))
            summary_for_history = f"{summary_for_history} [File: {fname}]".strip()

    if user_text:
        new_parts.append(types.Part.from_text(text=user_text))

    if not new_parts:
        return "Mình chưa nhận được nội dung văn bản hoặc tệp đọc được. Bạn thử gửi lại nhé!"

    contents = build_parts_with_history(chat_id, new_parts)
    last_err = None

    for model_name in MODELS_AUTO:
        try:
            response = ai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.6,
                ),
            )
            reply_text = (getattr(response, "text", None) or "").strip()
            if reply_text:
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": summary_for_history})
                history.append({"role": "model", "text": reply_text[:4000]})
                if len(history) > MAX_HISTORY_TURNS * 2:
                    conversation_history[chat_id] = history[-MAX_HISTORY_TURNS * 2 :]
                return reply_text
        except Exception as e:
            last_err = f"{model_name}: {type(e).__name__}: {e}"
            print(f"[AUTO AI FALLBACK] {last_err}", flush=True)
            continue

    return (
        "Hiện tại các model AI đang bận hoặc giới hạn tạm thời, bạn thử nhắn lại sau ít giây "
        f"hoặc gõ /reset nhé.\n(Chi tiết: {last_err})"
    )


def extract_generated_files(reply_text: str):
    """Tách các khối ```file:ten_file.ext ... ``` nếu AI tạo tài liệu/file để gửi kèm."""
    pattern = re.compile(r"```file:([^\n`]+)\n(.*?)```", re.DOTALL)
    files_found = []
    for match in pattern.finditer(reply_text):
        fname = match.group(1).strip()
        content = match.group(2)
        if fname and content:
            files_found.append((fname, content.encode("utf-8")))
    cleaned_text = pattern.sub(lambda m: f"\n[Đã đính kèm tệp: {m.group(1).strip()}]\n", reply_text).strip()
    return cleaned_text, files_found


# ==================== XỬ LÝ LỆNH & TIN NHẮN ====================

def start(update: Update, context):
    chat_id = get_chat_id(update)
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    msg = (
        f"Xin chào {user_name}! Tôi là trợ lý AI trên Zalo (chế độ Tự động).\n"
        "- Trò chuyện, giải bài tập, giải thích, lập trình, soạn/đọc tài liệu\n"
        "- Tạo & gửi hình ảnh: nhắn 'tạo ảnh ...' hoặc 'vẽ ...'\n"
        "- Gửi ảnh hoặc file văn bản/code để AI phân tích\n"
        "- Gõ /reset để xóa ngữ cảnh trò chuyện cũ"
    )
    zalo_send_text(chat_id, update, msg)


def reset_chat(update: Update, context):
    chat_id = get_chat_id(update)
    conversation_history.pop(chat_id, None)
    zalo_send_text(chat_id, update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!")


def process_incoming_payload(data: dict):
    update = Update.de_json(data, bot)
    chat_id = get_chat_id(update, data)
    media_items = extract_media_from_raw(data)

    msg = getattr(update, "message", None)
    user_text = ""
    if msg and getattr(msg, "text", None):
        user_text = str(msg.text).strip()
    elif isinstance(data, dict):
        # Fallback lấy text từ cấu trúc JSON nếu SDK không map sẵn
        for k in ("text", "message_text"):
            if isinstance(data.get(k), str) and data[k].strip():
                user_text = data[k].strip()
                break
        if not user_text and isinstance(data.get("message"), dict):
            t = data["message"].get("text")
            if isinstance(t, str):
                user_text = t.strip()

    if user_text.startswith("/start"):
        start(update, None)
        return
    if user_text.startswith("/reset"):
        reset_chat(update, None)
        return

    # Nếu có lệnh/yêu cầu tạo hình ảnh
    if user_text and not media_items and is_image_generation_request(user_text):
        img_bytes = generate_image_with_gemini(user_text)
        if img_bytes:
            sent_img = zalo_send_photo_bytes(chat_id, img_bytes, caption=user_text[:180])
            if sent_img:
                return
        # Nếu model tạo ảnh không trả về ảnh trực tiếp, chuyển sang AI suy luận/mô tả chi tiết
        fallback_ans = ask_gemini_auto(
            chat_id,
            f"Người dùng yêu cầu hình ảnh: '{user_text}'. "
            "Hãy mô tả chi tiết bố cục/prompt chuẩn và hướng dẫn cách tạo hình ảnh phù hợp.",
        )
        zalo_send_text(chat_id, update, fallback_ans)
        return

    # Xử lý đa nhiệm: giải bài tập, giải thích, đọc ảnh/tài liệu, viết tài liệu/file
    raw_reply = ask_gemini_auto(chat_id, user_text, media_items=media_items)
    clean_text, generated_files = extract_generated_files(raw_reply)

    if clean_text:
        zalo_send_text(chat_id, update, clean_text)

    for fname, fbytes in generated_files[:2]:
        ok_file = zalo_send_file_bytes(chat_id, fname, fbytes, caption=f"Tài liệu: {fname}")
        if not ok_file:
            # Nếu gửi file bị từ chối thì gửi nội dung dạng tin nhắn để không mất dữ liệu
            zalo_send_text(chat_id, update, f"--- {fname} ---\n{fbytes.decode('utf-8', errors='replace')}")


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))


# ==================== WEBHOOK & TỰ ĐỘNG ĐĂNG KÝ ====================

def register_webhook_with_retry(url: str, secret_token: str, retries: int = 3, timeout: int = 30):
    if not url:
        return False, "Chưa cấu hình biến môi trường WEBHOOK_URL"

    api_url = f"{ZALO_API_BASE}/setWebhook"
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

        # Chạy xử lý trên thread nền để trả 200 ok cho Zalo nhanh, tránh timeout webhook
        threading.Thread(target=process_incoming_payload, args=(data,), daemon=True).start()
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
