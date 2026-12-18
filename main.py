from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from difflib import SequenceMatcher
from pathlib import Path
import tempfile
import re
import json
import os
from threading import Lock
import asyncio
from starlette.concurrency import run_in_threadpool
from typing import Optional

app = FastAPI(title="IN1M Pronunciation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ranfery-ai.github.io",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_credentials=False,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Loading a Whisper model can take longer than Render's health-check window,
# especially after a free instance wakes up. Keep the API process lightweight
# until it has passed the health check; the model loads on the first evaluation.
MODEL_NAME = os.getenv("WHISPER_MODEL", "base.en")
model: Optional[WhisperModel] = None
model_lock = Lock()
# Limit inference memory while keeping the event loop available for health checks.
inference_slot = asyncio.Semaphore(1)

async def transcribe_async(path: str) -> str:
    async with inference_slot:
        return await run_in_threadpool(transcribe_file, path)


def get_model() -> WhisperModel:
    global model
    if model is None:
        with model_lock:
            if model is None:
                model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    return model

def normalize(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokens(text: str):
    return normalize(text).split()

def token_similarity(a: str, b: str) -> float:
    a = normalize(a)
    b = normalize(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()

def transcribe_file(path: str) -> str:
    segments, _ = get_model().transcribe(
        path,
        language="en",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()

async def save_upload(audio: UploadFile) -> str:
    suffix = Path(audio.filename or "attempt.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        return tmp.name

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "IN1M Pronunciation API",
        "version": "3.2",
        "model": "ready" if model is not None else "loads on first evaluation",
    }

@app.post("/evaluate-sentence")
async def evaluate_sentence(
    audio: UploadFile = File(...),
    target_word: str = Form(...)
):
    temp_path = await save_upload(audio)
    try:
        transcript = await transcribe_async(temp_path)
        heard_tokens = tokens(transcript)
        target = normalize(target_word)

        exact = target in heard_tokens
        fuzzy = any(token_similarity(target, t) >= 0.88 for t in heard_tokens)
        word_found = exact or fuzzy

        # Require at least 3 recognized words so simply reading the target does not count.
        word_count = len(heard_tokens)
        passed = bool(word_found and word_count >= 3)

        return {
            "target_word": target_word,
            "transcript": transcript,
            "word_found": word_found,
            "word_count": word_count,
            "pass": passed,
        }
    finally:
        try: os.remove(temp_path)
        except OSError: pass

def align_expected_to_transcript(expected_words, transcript_tokens):
    """
    Align the expected word list to the transcript while preserving order.

    Whisper can omit a word even when it recognises the words around it.  A
    greedy cursor would then advance past the next valid word and report two
    mistakes instead of one.  This dynamic-programming alignment allows either
    list to contain omissions, but matches a word only when its similarity is
    high enough.  Each transcript token can still match only one expected word.
    """
    expected_normalized = [normalize(word) for word in expected_words]
    heard = [normalize(word) for word in transcript_tokens]
    m, n = len(expected_normalized), len(heard)
    minimum_match = 0.84

    # best[i][j] is the total similarity of the best ordered matching for the
    # first i expected words and first j transcript tokens.
    best = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            score = token_similarity(expected_normalized[i - 1], heard[j - 1])
            match = best[i - 1][j - 1] + score if score >= minimum_match else -1.0
            best[i][j] = max(best[i - 1][j], best[i][j - 1], match)

    matches = {}
    i, j = m, n
    epsilon = 1e-9
    while i > 0 and j > 0:
        score = token_similarity(expected_normalized[i - 1], heard[j - 1])
        if score >= minimum_match and abs(best[i][j] - (best[i - 1][j - 1] + score)) < epsilon:
            matches[i - 1] = (heard[j - 1], score)
            i -= 1
            j -= 1
        elif abs(best[i][j] - best[i - 1][j]) < epsilon:
            i -= 1
        else:
            j -= 1

    return [
        {
            "expected": expected,
            "matched": matches[index][0] if index in matches else "",
            "score": matches[index][1] if index in matches else 0.0,
            "pass": index in matches,
        }
        for index, expected in enumerate(expected_words)
    ]

@app.post("/evaluate-batch")
async def evaluate_batch(
    audio: UploadFile = File(...),
    expected_words: str = Form(...)
):
    temp_path = await save_upload(audio)
    try:
        try:
            expected = json.loads(expected_words)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="expected_words must be a JSON list") from exc
        if not isinstance(expected, list) or not expected:
            raise HTTPException(status_code=400, detail="expected_words must be a non-empty JSON list")

        if not all(isinstance(word, str) and normalize(word) for word in expected):
            raise HTTPException(status_code=400, detail="Every expected word must be a non-empty string")

        transcript = await transcribe_async(temp_path)
        heard = tokens(transcript)
        results = align_expected_to_transcript(expected, heard)

        return {
            "transcript": transcript,
            "results": results,
        }
    finally:
        try: os.remove(temp_path)
        except OSError: pass
