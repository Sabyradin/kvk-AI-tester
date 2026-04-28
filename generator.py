import os
import sys
from google import genai
from google.genai import types

# Force UTF-8 so logs don't crash on Windows cp1251
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_ID = "gen-lang-client-0973918773"
LOCATION = "us-central1"

_here = os.path.dirname(os.path.abspath(__file__))
KEY_PATH = os.path.join(_here, "service_account.json")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = KEY_PATH


def _log(msg: str):
    try:
        print(msg)
    except Exception:
        pass


# ── Shared client ─────────────────────────────────────────────────────────────
def _get_client() -> genai.Client:
    return genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)


# ── Audio transcription ───────────────────────────────────────────────────────
async def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/webm") -> str:
    try:
        client = _get_client()
        response = client.models.generate_content(
            model="gemini-1.5-flash-001",
            contents=[
                types.Content(parts=[
                    types.Part(
                        inline_data=types.Blob(mime_type=mime_type, data=audio_bytes)
                    ),
                    types.Part(text=(
                        "Transcribe this audio recording accurately. "
                        "Output ONLY the transcription text, nothing else. "
                        "Keep the original language (Kazakh, Russian, or English)."
                    )),
                ])
            ]
        )
        transcript = response.text.strip()
        _log(f"[INFO] Transcription done: {transcript[:80]}")
        return transcript
    except Exception as e:
        _log(f"[WARN] Transcription failed: {e}")
        return ""


# ── Prompt builder (Advanced Universal Template) ────────────────────────
async def build_design_prompt(user_text: str) -> str:
    """
    Uses Gemini to expand the user's request into the exact detailed
    universal prompt format requested by the user.
    """
    if not user_text.strip():
        user_text = "Евро ремонт болғанын қалаймын қабырғаларын ақ түске боя, плинтус қой қара түсті, жиһаз қос, люстра қой, кілем төсе, қабырғаны әдемі етіп жаса телевизор қой"

    client = _get_client()
    sys_instruction = (
        "You are an expert AI prompt engineer for interior design. "
        "The user will give you a brief interior design request (in Kazakh or Russian). "
        "Your goal is to expand their request into a highly detailed, descriptive, photo-realistic prompt in English. "
        "You MUST use this exact narrative structure, filling in the details based on the user's request:\n\n"
        "'Photo-realistic interior visualization of a fully renovated, modern Euro-style [ROOM TYPE] based on the provided image. "
        "The walls are smoothly plastered and painted [WALL FINISH]. [BASEBOARD DETAILS] are installed along the perimeter. "
        "The concrete floor is replaced with a [FLOOR FINISH]. "
        "In the center, [RUG DETAILS]. "
        "All lighting is on, highlighting a [CHANDELIER/LIGHTING DETAILS] hanging from the center of the smooth white ceiling. "
        "Below the windows, the old radiators are replaced with stylish, integrated modern units. "
        "[ADDITIONAL FURNITURE like TV, console table, etc. based on user request]. "
        "The windows, their positions, and the overall perspective remain identical to the original image.'\n\n"
        "Expand the details creatively (e.g., if they ask for a chandelier, describe it as 'contemporary multi-armed geometric brass chandelier'). "
        "Output ONLY the final English prompt string, nothing else."
    )

    try:
        response = client.models.generate_content(
            model="gemini-1.5-flash-001",
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=sys_instruction,
                temperature=0.3
            )
        )
        final_prompt = response.text.strip()
    except Exception as e:
        _log(f"[WARN] Prompt enhancement failed: {e}")
        final_prompt = "Photo-realistic interior visualization of a fully renovated, modern Euro-style room based on the provided image. The walls are smoothly plastered and painted flat white. Black minimalist floor baseboards are installed. The concrete floor is replaced with clean grey tile. A large patterned area rug is placed. A contemporary chandelier hangs from the ceiling. A dark wood minimalist console table with a TV is placed. The windows, their positions, and the overall perspective remain identical to the original image."

    return final_prompt


# ── Main image generation ─────────────────────────────────────────────────────
async def generate_design(image_bytes: bytes, user_text: str) -> bytes:
    client = _get_client()
    prompt = await build_design_prompt(user_text)

    _log(f"[INFO] Starting Imagen edit...")
    _log(f"[INFO] Prompt ({len(prompt)} chars): {prompt[:100]}...")

    response = client.models.edit_image(
        model="imagen-3.0-capability-001",
        prompt=prompt,
        reference_images=[
            types.RawReferenceImage(
                reference_id=1,
                reference_image=types.Image(image_bytes=image_bytes)
            )
        ],
        config=types.EditImageConfig(
            number_of_images=1,
            edit_mode="EDIT_MODE_DEFAULT",
            output_mime_type="image/jpeg",
            guidance_scale=45.0,
        )
    )

    if not response.generated_images:
        raise RuntimeError(
            "Imagen returned no images. Possible reasons: "
            "safety filter blocked the request, or quota exceeded. "
            "Check GCP Console -> Vertex AI -> Imagen."
        )

    generated = response.generated_images[0]

    # Extract image bytes robustly
    result_bytes = None
    if hasattr(generated, "image") and generated.image:
        result_bytes = generated.image.image_bytes
    if not result_bytes and hasattr(generated, "image_bytes"):
        result_bytes = generated.image_bytes

    if not result_bytes:
        raise RuntimeError(
            f"Image was returned but bytes are empty. "
            f"Likely blocked by safety filters. Attributes: {dir(generated)}"
        )

    _log(f"[INFO] Image generated successfully ({len(result_bytes)} bytes)")
    return result_bytes
