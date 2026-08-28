
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
from difflib import SequenceMatcher
from pathlib import Path
import tempfile
import re
import os

app = FastAPI(title="IN1M Pronunciation API")

# For production, replace "*" with your exact GitHub Pages URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

model = WhisperModel("base.en", device="cpu", compute_type="int8")

def normalize(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def similarity(expected: str, heard: str) -> float:
    expected = normalize(expected)
    heard = normalize(heard)

    if not expected or not heard:
        return 0.0

    if expected == heard:
        return 1.0

    tokens = heard.split()
    if expected in tokens:
        return 1.0

    scores = [SequenceMatcher(None, expected, heard).ratio()]
    scores += [SequenceMatcher(None, expected, token).ratio() for token in tokens]
    return max(scores)

@app.get("/")
def health():
    return {"status": "ok", "service": "IN1M Pronunciation API"}

@app.post("/evaluate")
async def evaluate(
    audio: UploadFile = File(...),
    expected_word: str = Form(...)
):
    suffix = Path(audio.filename or "attempt.webm").suffix or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        temp_path = tmp.name

    try:
        segments, info = model.transcribe(
            temp_path,
            language="en",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False
        )

        transcript = " ".join(s.text.strip() for s in segments).strip()
        score = similarity(expected_word, transcript)
        passed = score >= 0.84

        return {
            "expected": expected_word,
            "transcript": transcript,
            "score": score,
            "pass": passed
        }
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass
