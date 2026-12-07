import hashlib
import os
import random
import subprocess
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import requests
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-2.5-flash-image")
VEO_MODEL = os.getenv("VEO_MODEL", "veo-3.1-generate-preview")

app = FastAPI(title="OmniStudio AI - Python Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def has_valid_gemini_key() -> bool:
    return bool(GEMINI_API_KEY and GEMINI_API_KEY != "your_gemini_api_key_here")


def has_valid_hf_token() -> bool:
    return bool(HF_TOKEN and HF_TOKEN != "your_huggingface_token_here")


def translate_to_english(prompt: str) -> str:
    """Translate Marathi, Hindi, Romanized Marathi/Hindi, or other languages to English."""
    text = prompt.strip()
    if not text:
        return text

    if has_valid_gemini_key():
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=(
                    "If the following image/video prompt is already in clear English, return it unchanged. "
                    "If it is in Marathi, Hindi, Romanized Marathi/Hindi, or another language, translate it "
                    "into a clear, descriptive English prompt. Return ONLY the English prompt, nothing else.\n\n"
                    f"Prompt: {text}"
                ),
            )
            if resp.text and resp.text.strip():
                return resp.text.strip()
        except Exception:
            pass

    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text)
        if translated and translated.strip():
            return translated.strip()
    except Exception:
        pass

    return text


def generate_ad_script(prompt: str, img_path: Optional[Path], voice_lang: str) -> str:
    """Use Gemini (with vision if product photo is provided) to write a short branding voiceover script."""
    lang_names = {"en": "English", "mr": "Marathi", "hi": "Hindi"}
    target_lang = lang_names.get(voice_lang, "English")

    if has_valid_gemini_key():
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            instruction = (
                f"You are an expert commercial ad copywriter. Write a short, catchy, energetic 1-to-2 sentence "
                f"branding voiceover script in {target_lang} (around 15-25 words) for a promotional video based on "
                f"the user's request and product image (if provided). Return ONLY the spoken dialogue text, "
                f"with no quotes, no stage directions, and no hashtags.\n\nUser request: {prompt}"
            )
            contents = [instruction]
            if img_path and img_path.exists():
                contents.append(Image.open(img_path))
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
            )
            if resp.text and resp.text.strip():
                return resp.text.strip().strip('"').strip("'")
        except Exception:
            pass

    # Fallback script if Gemini text API is unavailable
    if voice_lang == "mr":
        return "नवीन स्टाइल आणि दमदार परफॉर्मन्सचा अनुभव घ्या. आजच आपली आवडती ब्रँड क्वालिटी निवडा!"
    if voice_lang == "hi":
        return "नए स्टाइल और दमदार परफॉर्मेंस का अनुभव करें। आज ही अपनी पसंदीदा क्वालिटी चुनें!"
    return f"Step into unmatched style and performance. Discover the power of {prompt[:60]} today!"


def merge_video_and_audio(video_path: Path, audio_path: Path, final_path: Path) -> None:
    """Merge silent MP4 video with MP3 voiceover using imageio-ffmpeg's bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(final_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or "FFmpeg merge failed")


class ImageRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"


class VideoRequest(BaseModel):
    prompt: str
    image_filename: Optional[str] = None
    include_voiceover: bool = True
    voice_lang: str = "en"


class AudioRequest(BaseModel):
    text: str
    lang: str = "en"


def generate_image_huggingface(prompt: str) -> bytes:
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=60)
    resp.raise_for_status()
    return resp.content


def generate_image_pollinations(prompt: str, aspect_ratio: str) -> bytes:
    dims = {
        "16:9": (1024, 576),
        "1:1": (768, 768),
        "9:16": (576, 1024),
    }.get(aspect_ratio, (1024, 576))
    encoded = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width={dims[0]}&height={dims[1]}&nologo=true"
    resp = requests.get(url, headers={"User-Agent": "OmniStudioAI/1.0"}, timeout=30)
    resp.raise_for_status()
    return resp.content


def generate_local_artwork_png(prompt: str, aspect_ratio: str, out_path: Path) -> None:
    dims = {
        "16:9": (1024, 576),
        "1:1": (768, 768),
        "9:16": (576, 1024),
    }.get(aspect_ratio, (1024, 576))
    w, h = dims

    seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    lower = prompt.lower()

    if any(k in lower for k in ("neon", "cyber", "futuristic", "city")):
        c1, c2, accent = (12, 10, 38), (68, 16, 102), (34, 211, 238)
    elif any(k in lower for k in ("sunset", "fire", "sun", "desert")):
        c1, c2, accent = (30, 27, 75), (194, 65, 12), (251, 191, 36)
    elif any(k in lower for k in ("forest", "waterfall", "nature", "ocean", "water")):
        c1, c2, accent = (6, 44, 48), (16, 120, 110), (110, 231, 183)
    else:
        c1 = (rng.randint(10, 40), rng.randint(15, 45), rng.randint(40, 90))
        c2 = (rng.randint(60, 140), rng.randint(30, 100), rng.randint(110, 190))
        accent = (rng.randint(140, 255), rng.randint(140, 255), rng.randint(180, 255))

    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(3):
        grad = np.linspace(c1[ch], c2[ch], h, dtype=np.float32)[:, None]
        arr[:, :, ch] = np.clip(grad, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    ox = int(w * rng.uniform(0.3, 0.7))
    oy = int(h * rng.uniform(0.22, 0.45))
    rad = int(min(w, h) * rng.uniform(0.18, 0.28))
    gdraw.ellipse((ox - rad, oy - rad, ox + rad, oy + rad), fill=(*accent, 190))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=rad // 2))
    img = Image.alpha_composite(img.convert("RGBA"), glow)

    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(90):
        sx, sy = rng.randint(0, w), rng.randint(0, int(h * 0.75))
        sr = rng.randint(1, 2)
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(255, 255, 255, rng.randint(90, 220)))

    for layer in range(3):
        base_y = int(h * (0.55 + layer * 0.13))
        pts = [(0, h)]
        for x in range(0, w + 24, 24):
            y = base_y + int(np.sin(x * (0.008 + layer * 0.003) + layer * 2) * (28 + rng.randint(0, 18)))
            pts.append((x, y))
        pts.append((w, h))
        shade = max(8, c1[0] - layer * 4), max(8, c1[1] - layer * 4), max(14, c1[2] - layer * 6), 210 + layer * 15
        draw.polygon(pts, fill=shade)

    img.convert("RGB").save(str(out_path), format="PNG")


def create_local_mp4_from_image(
    img_path: Optional[Path],
    output_path: Path,
    duration_sec: int = 6,
    fps: int = 24,
) -> None:
    width, height = 720, 405
    if img_path and img_path.exists():
        base_img = Image.open(img_path).convert("RGB")
    else:
        base_img = Image.new("RGB", (width, height), (15, 23, 42))

    # Preserve aspect ratio neatly on a dark studio canvas with smooth zoom
    scale_base = 1.25
    src_w, src_h = int(width * scale_base), int(height * scale_base)
    bg_blur = base_img.resize((src_w, src_h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(18))

    # Fit product image centered inside src_w x src_h
    img_ratio = base_img.width / max(1, base_img.height)
    target_h = int(src_h * 0.88)
    target_w = int(target_h * img_ratio)
    if target_w > int(src_w * 0.9):
        target_w = int(src_w * 0.9)
        target_h = int(target_w / max(0.1, img_ratio))

    fg = base_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    canvas = bg_blur.copy()
    canvas.paste(fg, ((src_w - target_w) // 2, (src_h - target_h) // 2))

    rng = np.random.default_rng(42)
    num_particles = 30
    px = rng.uniform(0, width, num_particles)
    py = rng.uniform(0, height, num_particles)
    pspeed = rng.uniform(0.6, 1.8, num_particles)

    total_frames = duration_sec * fps
    writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264")
    try:
        for i in range(total_frames):
            t = i / max(1, total_frames - 1)
            zoom = 1.0 + 0.14 * t
            crop_w = int(src_w / zoom)
            crop_h = int(src_h / zoom)
            max_dx = max(0, src_w - crop_w)
            max_dy = max(0, src_h - crop_h)
            left = int(max_dx * (0.35 + 0.3 * t))
            top = int(max_dy * 0.5)

            frame_img = canvas.crop((left, top, left + crop_w, top + crop_h)).resize(
                (width, height), Image.Resampling.BILINEAR
            )
            draw = ImageDraw.Draw(frame_img, "RGBA")
            for p in range(num_particles):
                cx = int((px[p] + i * pspeed[p] * 1.4) % width)
                cy = int((py[p] - i * pspeed[p] * 0.6) % height)
                draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 255, 255, 110))

            writer.append_data(np.array(frame_img))
    finally:
        writer.close()


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    ext = Path(file.filename or "upload.png").suffix.lower() or ".png"
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        ext = ".png"

    filename = f"upload_{uuid.uuid4().hex[:10]}{ext}"
    filepath = OUTPUT_DIR / filename
    content = await file.read()
    filepath.write_bytes(content)

    return {
        "filename": filename,
        "url": f"/outputs/{filename}",
    }


@app.post("/api/generate-image")
def generate_image(req: ImageRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    english_prompt = translate_to_english(req.prompt)
    filename = f"img_{uuid.uuid4().hex[:10]}.png"
    filepath = OUTPUT_DIR / filename
    image_bytes = None
    provider = "Local Python Engine"

    if has_valid_gemini_key():
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            response = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=english_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=req.aspect_ratio),
                ),
            )
            if response.candidates:
                for part in response.candidates[0].content.parts:
                    if part.inline_data is not None and part.inline_data.data:
                        image_bytes = part.inline_data.data
                        provider = "Gemini"
                        break
        except Exception:
            image_bytes = None

    if not image_bytes and has_valid_hf_token():
        try:
            image_bytes = generate_image_huggingface(english_prompt)
            provider = "Hugging Face FLUX"
        except Exception:
            image_bytes = None

    if not image_bytes:
        try:
            image_bytes = generate_image_pollinations(english_prompt, req.aspect_ratio)
            provider = "Pollinations AI"
        except Exception:
            image_bytes = None

    if image_bytes:
        filepath.write_bytes(image_bytes)
    else:
        generate_local_artwork_png(english_prompt, req.aspect_ratio, filepath)

    return {
        "filename": filename,
        "url": f"/outputs/{filename}",
        "prompt": req.prompt,
        "translated_prompt": english_prompt,
        "provider": provider,
    }


@app.post("/api/generate-video")
def generate_video(req: VideoRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    english_prompt = translate_to_english(req.prompt)
    img_path = None
    if req.image_filename:
        candidate = OUTPUT_DIR / Path(req.image_filename).name
        if candidate.exists():
            img_path = candidate

    raw_video_filename = f"raw_vid_{uuid.uuid4().hex[:10]}.mp4"
    raw_video_path = OUTPUT_DIR / raw_video_filename
    final_filename = f"vid_{uuid.uuid4().hex[:10]}.mp4"
    final_path = OUTPUT_DIR / final_filename
    provider = "Local Python Animator"

    veo_success = False
    if has_valid_gemini_key():
        try:
            client = genai.Client(api_key=GEMINI_API_KEY)
            kwargs = {"model": VEO_MODEL, "prompt": english_prompt}
            if img_path:
                kwargs["image"] = types.Image(
                    image_bytes=img_path.read_bytes(),
                    mime_type="image/png",
                )
            operation = client.models.generate_videos(**kwargs)
            elapsed = 0
            while not operation.done and elapsed < 240:
                time.sleep(8)
                elapsed += 8
                operation = client.operations.get(operation)
            if operation.done and operation.response and operation.response.generated_videos:
                generated_video = operation.response.generated_videos[0]
                client.files.download(file=generated_video.video)
                generated_video.video.save(str(raw_video_path))
                veo_success = True
                provider = "Gemini Veo"
        except Exception:
            veo_success = False

    if not veo_success:
        try:
            create_local_mp4_from_image(img_path, raw_video_path, duration_sec=6, fps=24)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Video generation failed: {exc}")

    ad_script = None
    if req.include_voiceover:
        try:
            ad_script = generate_ad_script(req.prompt, img_path, req.voice_lang)
            voice_path = OUTPUT_DIR / f"voice_{uuid.uuid4().hex[:10]}.mp3"
            tts = gTTS(text=ad_script, lang=req.voice_lang)
            tts.save(str(voice_path))
            merge_video_and_audio(raw_video_path, voice_path, final_path)
            raw_video_path.unlink(missing_ok=True)
            voice_path.unlink(missing_ok=True)
        except Exception:
            # If audio merge fails, still return the clean video
            raw_video_path.replace(final_path)
    else:
        raw_video_path.replace(final_path)

    return {
        "filename": final_filename,
        "url": f"/outputs/{final_filename}",
        "prompt": req.prompt,
        "translated_prompt": english_prompt,
        "from_image": req.image_filename,
        "ad_script": ad_script,
        "provider": provider,
    }


@app.post("/api/generate-audio")
def generate_audio(req: AudioRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        filename = f"aud_{uuid.uuid4().hex[:10]}.mp3"
        filepath = OUTPUT_DIR / filename
        tts = gTTS(text=req.text, lang=req.lang)
        tts.save(str(filepath))

        return {
            "filename": filename,
            "url": f"/outputs/{filename}",
            "text": req.text,
            "lang": req.lang,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio generation failed: {exc}")
