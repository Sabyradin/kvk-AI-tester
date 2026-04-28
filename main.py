import os
import sys
import base64
import mimetypes
import traceback
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from generator import generate_design, transcribe_audio

# Force UTF-8 output so emoji in logs don't crash on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="KVK AI Design Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_here = Path(__file__).parent
OUTPUT_DIR = _here / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(_here / "static")), name="static")
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")


# ── Global error handler (always returns JSON, never HTML) ────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    try:
        print(f"[ERROR] Unhandled exception: {exc}\n{tb}")
    except Exception:
        pass
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)}
    )


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = _here / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/generate")
async def generate(
    image: UploadFile = File(...),
    text: str = Form(""),
    audio: UploadFile = File(None),
):
    # 1. Read image
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image file is empty")

    # 2. Combine text + audio transcript
    final_text = text.strip()

    if audio and audio.filename:
        audio_bytes_data = await audio.read()
        if len(audio_bytes_data) > 0:
            mime = mimetypes.guess_type(audio.filename)[0] or "audio/webm"
            try:
                print(f"[INFO] Audio received: {audio.filename} ({len(audio_bytes_data)} bytes)")
            except Exception:
                pass
            transcript = await transcribe_audio(audio_bytes_data, mime_type=mime)
            if transcript:
                final_text = f"{final_text}. {transcript}".strip(". ") if final_text else transcript

    try:
        print(f"[INFO] User request: {final_text or '(no description)'}")
    except Exception:
        pass

    # 3. Generate design
    try:
        result_bytes = await generate_design(image_bytes, final_text)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI generation failed: {e}")

    # 4. Save to output folder
    counter = len(list(OUTPUT_DIR.glob("design_*.jpg"))) + 1
    out_path = OUTPUT_DIR / f"design_{counter:04d}.jpg"
    out_path.write_bytes(result_bytes)
    try:
        print(f"[INFO] Saved: {out_path.name}")
    except Exception:
        pass

    # 5. Return base64
    b64 = base64.b64encode(result_bytes).decode()
    return JSONResponse({
        "image": b64,
        "prompt": final_text,
        "filename": out_path.name,
    })


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
