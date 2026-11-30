import asyncio
import inspect
import io
import os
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

bot = Bot(token=ZALO_TOKEN)
ai_client = genai.Client(api_key=GEMINI_KEY)

# Giữ nguyên cấu hình model như bản đang chạy, có thể đổi qua biến môi trường GEMINI_MODELS
MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash").split(",")
    if m.strip()
]

# Model tạo hình ảnh (tự thử lần lượt nếu model đầu không khả dụng)
IMAGE_MODELS_AUTO = [
    m.strip()
    for m in os.environ.get("GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image,imagen-3.0-generate-002").split(",")
    if m.strip()
]

MAX_HISTORY_TURNS = 20

SYSTEM_INSTRUCTION = (
    "Bạn là trợ lý AI cá nhân trên Zalo, thông minh và toàn diện như Gemini. "
    "Nhiệm vụ của bạn: đọc/viết tài liệu, giải bài tập chi tiết từng bước, giải thích khái niệm, "
    "hướng dẫn thực hành, phân tích hình ảnh và hỗ trợ tạo hình ảnh khi người dùng yêu cầu. "
    "Trình bày rõ ràng, mạch lạc, dễ đọc trên điện thoại, giữ đúng ngữ cảnh cuộc trò chuyện."
)

# Lưu lịch sử hội thoại theo chat_id: [{"role": "user"|"model", "text": "..."}]
conversation_history = {}
# Lưu dữ liệu raw request mới nhất theo chat_id để trích xuất ảnh/tệp nếu SDK không bóc tách hết
latest_raw_payloads = {}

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
    msg = getattr(update, "message", None) if update else None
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
                ok = True
                for k in path:
                    if isinstance(cur, dict) and k in cur:
                        cur = cur[k]
                    else:
                        ok = False
                        break
                if ok and cur is not None:
                    return str(cur)

    return "default"


def send_reply_text(update: Update, text: str, chat_id: str | None = None):
    chunk_size = 1800
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        if update and getattr(update, "message", None):
            try:
                run_async_or_sync(update.message.reply_text(chunk))
                continue
            except Exception as e:
                print(f"[REPLY_TEXT FALLBACK] {e}", flush=True)

        if chat_id and chat_id != "default":
            try:
                resp = requests.post(
                    f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendMessage",
                    json={"chat_id": chat_id, "text": chunk},
                    timeout=20,
                )
                if not resp.ok:
                    print(f"[SEND_MESSAGE HTTP FAIL] {resp.status_code}: {resp.text}", flush=True)
            except Exception as e:
                print(f"[SEND_MESSAGE ERR] {e}", flush=True)


def send_reply_photo(update: Update, image_bytes: bytes, caption: str = "", chat_id: str | None = None):
    # 1. Thử qua SDK nếu có send_photo
    if hasattr(bot, "send_photo") and chat_id and chat_id != "default":
        try:
            res = bot.send_photo(chat_id=chat_id, photo=io.BytesIO(image_bytes), caption=caption[:200])
            run_async_or_sync(res)
            return True
        except Exception as e:
            print(f"[SDK SEND_PHOTO ERR] {e}", flush=True)

    # 2. Gọi trực tiếp HTTP API sendPhoto của Zalo Bot Platform (multipart/form-data)
    target_chat = chat_id
    if not target_chat or target_chat == "default":
        msg = getattr(update, "message", None)
        chat = getattr(msg, "chat", None) if msg else None
        if chat and getattr(chat, "id", None):
            target_chat = str(chat.id)

    if target_chat and target_chat != "default":
        try:
            files = {"photo": ("generated_image.png", io.BytesIO(image_bytes), "image/png")}
            data = {"chat_id": target_chat}
            if caption:
                data["caption"] = caption[:200]
            resp = requests.post(
                f"https://bot-api.zaloplatforms.com/bot{ZALO_TOKEN}/sendPhoto",
                data=data,
                files=files,
                timeout=30,
            )
            if resp.ok:
                return True
            print(f"[HTTP SEND_PHOTO FAIL] {resp.status_code}: {resp.text}", flush=True)
        except Exception as e:
            print(f"[HTTP SEND_PHOTO ERR] {e}", flush=True)

    return False


def extract_image_urls(update: Update, raw_data: dict | None) -> list[str]:
    urls = []

    def _collect_from_obj(obj):
        if obj is None:
            return
        if isinstance(obj, dict):
            for key in ("url", "photo_url", "image_url", "file_url", "thumb_url", "download_url"):
                val = obj.get(key)
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    urls.append(val)
            for v in obj.values():
                _collect_from_obj(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _collect_from_obj(item)
        else:
            for attr in ("url", "file_url", "image_url", "photo_url"):
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val.startswith(("http://", "https://")):
                    urls.append(val)

    msg = getattr(update, "message", None) if update else None
    if msg:
        for attr in ("photo", "photos", "images", "image", "attachments", "document", "file"):
            _collect_from_obj(getattr(msg, attr, None))

    if isinstance(raw_data, dict):
        _collect_from_obj(raw_data)

    # Khử trùng lặp giữ thứ tự
    seen = set()
    unique_urls = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique_urls.append(u)
    return unique_urls


def download_image_bytes(url: str) -> tuple[bytes | None, str]:
    try:
        headers = {"Authorization": f"Bearer {ZALO_TOKEN}"} if "zalo" in url else {}
        resp = requests.get(url, headers=headers, timeout=20)
        if not resp.ok:
            resp = requests.get(url, timeout=20)
        if resp.ok and resp.content:
            content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
            if not content_type.startswith("image/"):
                content_type = "image/jpeg"
            return resp.content, content_type
    except Exception as e:
        print(f"[DOWNLOAD IMAGE ERR] {url} -> {e}", flush=True)
    return None, "image/jpeg"


def is_image_generation_request(text: str) -> bool:
    t = text.lower().strip()
    triggers = (
        "tạo ảnh",
        "vẽ ảnh",
        "sinh ảnh",
        "tạo hình",
        "vẽ hình",
        "minh họa",
        "generate image",
        "draw ",
        "create an image",
        "make an image",
    )
    return any(k in t for k in triggers)


def generate_image_with_gemini(prompt: str) -> tuple[bytes | None, str]:
    last_err = ""
    for img_model in IMAGE_MODELS_AUTO:
        try:
            if "imagen" in img_model.lower():
                result = ai_client.models.generate_images(
                    model=img_model,
                    prompt=prompt,
                    config=types.GenerateImagesConfig(number_of_images=1),
                )
                generated = getattr(result, "generated_images", None) or []
                if generated and getattr(generated[0], "image", None):
                    img_bytes = getattr(generated[0].image, "image_bytes", None)
                    if img_bytes:
                        return img_bytes, f"Đã tạo ảnh bằng {img_model}"
            else:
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
                    for part in getattr(content, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            data = inline.data
                            if isinstance(data, bytes):
                                return data, f"Đã tạo ảnh bằng {img_model}"
        except Exception as e:
            last_err = f"{img_model}: {type(e).__name__}: {e}"
            print(f"[IMAGE GEN FALLBACK] {last_err}", flush=True)
            continue

    return None, last_err


def build_contents(chat_id: str, new_user_text: str, image_parts: list | None = None):
    history = conversation_history.get(chat_id, [])
    recent = history[-MAX_HISTORY_TURNS:]
    contents = []
    for item in recent:
        contents.append({"role": item["role"], "parts": [{"text": item["text"]}]})

    current_parts = []
    if image_parts:
        current_parts.extend(image_parts)
    current_parts.append({"text": new_user_text})
    contents.append({"role": "user", "parts": current_parts})
    return contents


def generate_ai_reply_auto(chat_id: str, user_text: str, image_parts: list | None = None) -> str:
    contents = build_contents(chat_id, user_text, image_parts=image_parts)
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
                history = conversation_history.setdefault(chat_id, [])
                logged_user_text = user_text if not image_parts else f"[Có gửi ảnh] {user_text}"
                history.append({"role": "user", "text": logged_user_text})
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
    raw_data = latest_raw_payloads.get(get_chat_id(update))
    chat_id = get_chat_id(update, raw_data)
    user = getattr(update, "effective_user", None)
    user_name = getattr(user, "display_name", None) or getattr(user, "first_name", None) or "bạn"
    send_reply_text(
        update,
        f"Xin chào {user_name}! Tôi là trợ lý AI giống Gemini trên Zalo.\n"
        "- Trò chuyện, giải bài tập, viết/tóm tắt tài liệu, giải thích & hướng dẫn\n"
        "- Gửi ảnh để tôi phân tích/tra cứu/giải bài trong ảnh\n"
        "- Nhắn 'tạo ảnh ...' hoặc '/anh ...' để tạo và gửi hình ảnh\n"
        "- Gõ /reset để xóa ngữ cảnh hội thoại cũ.",
        chat_id=chat_id,
    )


def reset_chat(update: Update, context):
    raw_data = latest_raw_payloads.get(get_chat_id(update))
    chat_id = get_chat_id(update, raw_data)
    conversation_history.pop(chat_id, None)
    send_reply_text(update, "Đã xóa lịch sử trò chuyện. Bắt đầu chủ đề mới nhé!", chat_id=chat_id)


def draw_command(update: Update, context):
    raw_data = latest_raw_payloads.get(get_chat_id(update))
    chat_id = get_chat_id(update, raw_data)
    args = getattr(context, "args", None) or []
    prompt = " ".join(args).strip()
    if not prompt:
        send_reply_text(update, "Hãy nhập mô tả ảnh sau lệnh. Ví dụ: /anh con mèo robot phong cách 3D", chat_id=chat_id)
        return

    img_bytes, info = generate_image_with_gemini(prompt)
    if img_bytes:
        sent = send_reply_photo(update, img_bytes, caption=prompt[:180], chat_id=chat_id)
        if not sent:
            send_reply_text(
                update,
                f"{info}, nhưng hiện kênh gửi ảnh trực tiếp của Zalo chưa nhận tệp từ bot. Mô tả chi tiết: {prompt}",
                chat_id=chat_id,
            )
    else:
        fallback_text = generate_ai_reply_auto(
            chat_id,
            f"Mô tả chi tiết bố cục, màu sắc, phong cách để vẽ hình ảnh sau: {prompt}",
        )
        send_reply_text(
            update,
            f"Chưa sinh được ảnh trực tiếp ({info}). Dưới đây là bản mô tả chi tiết cho bạn:\n\n{fallback_text}",
            chat_id=chat_id,
        )


def handle_message(update: Update, context):
    if not update:
        return

    raw_data = latest_raw_payloads.get(get_chat_id(update))
    chat_id = get_chat_id(update, raw_data)

    msg = getattr(update, "message", None)
    raw_text = (getattr(msg, "text", None) or getattr(msg, "caption", None) or "").strip()

    image_urls = extract_image_urls(update, raw_data)
    image_parts = []
    for url in image_urls[:2]:
        img_bytes, mime = download_image_bytes(url)
        if img_bytes:
            image_parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))

    if not raw_text and not image_parts:
        return

    # Nếu người dùng yêu cầu tạo ảnh (và không kèm ảnh gốc cần chỉnh sửa)
    if not image_parts and raw_text and is_image_generation_request(raw_text):
        img_bytes, info = generate_image_with_gemini(raw_text)
        if img_bytes:
            sent = send_reply_photo(update, img_bytes, caption=raw_text[:180], chat_id=chat_id)
            if sent:
                history = conversation_history.setdefault(chat_id, [])
                history.append({"role": "user", "text": raw_text})
                history.append({"role": "model", "text": f"[Đã gửi hình ảnh cho yêu cầu: {raw_text}]"})
                return
            send_reply_text(
                update,
                f"{info}, nhưng chưa gửi được tệp ảnh trực tiếp lên Zalo. Tôi sẽ mô tả chi tiết thay thế.",
                chat_id=chat_id,
            )

    prompt_text = raw_text if raw_text else (
        "Hãy phân tích chi tiết hình ảnh này: mô tả nội dung, đọc chữ/số liệu/bài tập nếu có và giải thích rõ ràng."
    )

    reply_text = generate_ai_reply_auto(chat_id, prompt_text, image_parts=image_parts or None)
    send_reply_text(update, reply_text, chat_id=chat_id)


dispatcher = Dispatcher(bot, None, workers=0)
dispatcher.add_handler(CommandHandler("start", start))
dispatcher.add_handler(CommandHandler("reset", reset_chat))
dispatcher.add_handler(CommandHandler("anh", draw_command))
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
    return "Zalo Gemini-like AI Bot is running!", 200


@app.route("/webhook", methods=["POST"])
def webhook():
    try:
        data = request.get_json(silent=True)
        if not data:
            return "ok", 200

        update = Update.de_json(data, bot)
        if update is not None:
            cid = get_chat_id(update, data)
            latest_raw_payloads[cid] = data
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
