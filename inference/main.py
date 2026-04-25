# inference/main.py
#
# FastAPI inference endpoint for multimodal song valence prediction.
# Compatible with both local development and Hugging Face Spaces Docker deployment.
#
# Local:   uvicorn inference.main:app --host 0.0.0.0 --port 8000 --reload
# HF Space: uvicorn inference.main:app --host 0.0.0.0 --port 7860 --workers 1

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# ── Path resolution — works both locally and inside Docker /app ───────────────
_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))   # inference/
_ROOT      = os.path.dirname(_THIS_DIR)                    # project root / /app

for _p in [_ROOT, _THIS_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# predictor.py lives in the same inference/ folder
from inference.predictor import ValencePredictor

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Globals ───────────────────────────────────────────────────────────────────
predictor:    Optional[ValencePredictor] = None
startup_time: Optional[float]           = None

AUDIO_DIM = 29
MAX_BATCH = 32


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, startup_time
    t0 = time.time()
    logger.info("Loading ValencePredictor …")
    try:
        # Resolve artifact and model paths relative to project root
        artifacts_dir = os.path.join(_ROOT, "preprocessing", "pipeline_outputs")
        model_path    = os.path.join(_ROOT, "model_training", "saved_models", "best_model.pt")

        predictor     = ValencePredictor(
            model_path    = model_path,
            artifacts_dir = artifacts_dir,
        )
        startup_time = time.time() - t0
        logger.info(f"Model ready in {startup_time:.1f}s")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    yield
    logger.info("Shutting down.")
    predictor = None


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Song Valence Predictor API",
    description = (
        "Multimodal sentiment analysis for songs.\n\n"
        "Predicts **valence** (0 = very negative → 1 = very positive) "
        "from lyrics + audio features using mBERT + audio MLP + domain embedding.\n\n"
        "Supports **English** (Spotify) and **Hindi Devanagari** (Bollywood) songs.\n\n"
        "Built at NITRA Technical Campus, Dept. of Computer Science and Engineering."
    ),
    version  = "1.0.0",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
AUDIO_DESC = (
    "29 raw (unscaled) Librosa audio features in this order: "
    "mfcc_1–13 (13), chroma_1–12 (12), "
    "spectral_centroid, spectral_bandwidth, zcr, rms."
)

class PredictRequest(BaseModel):
    lyrics: str = Field(
        ...,
        min_length  = 1,
        max_length  = 10_000,
        description = "Song lyrics. Structural tags like [Chorus] are fine.",
        examples    = ["I feel happy today, the sun is shining bright"],
    )
    audio_features: List[float] = Field(..., description=AUDIO_DESC)
    domain: int = Field(
        default=0, ge=0, le=1,
        description="0 = English/Spotify, 1 = Hindi/Bollywood",
    )

    @field_validator("audio_features")
    @classmethod
    def check_audio_dim(cls, v):
        if len(v) != AUDIO_DIM:
            raise ValueError(f"audio_features must have exactly {AUDIO_DIM} elements, got {len(v)}.")
        return v

    @field_validator("lyrics")
    @classmethod
    def check_lyrics(cls, v):
        if not v.strip():
            raise ValueError("lyrics must not be empty or whitespace-only.")
        return v


class BatchItem(BaseModel):
    lyrics:         str         = Field(..., min_length=1, max_length=10_000)
    audio_features: List[float] = Field(...)
    domain:         int         = Field(default=0, ge=0, le=1)

    @field_validator("audio_features")
    @classmethod
    def check_audio_dim(cls, v):
        if len(v) != AUDIO_DIM:
            raise ValueError(f"audio_features must have exactly {AUDIO_DIM} elements, got {len(v)}.")
        return v


class BatchRequest(BaseModel):
    songs: List[BatchItem] = Field(..., min_length=1)

    @field_validator("songs")
    @classmethod
    def check_batch_size(cls, v):
        if len(v) > MAX_BATCH:
            raise ValueError(f"Batch size must be ≤ {MAX_BATCH}, got {len(v)}.")
        return v


class PredictResponse(BaseModel):
    valence:        float
    valence_zscore: float
    domain:         str
    confidence:     str
    latency_ms:     float


class BatchPredictResponse(BaseModel):
    predictions:      List[PredictResponse]
    count:            int
    total_latency_ms: float


class HealthResponse(BaseModel):
    status:          str
    model_loaded:    bool
    startup_time_s:  Optional[float]
    audio_dim:       int
    max_batch_size:  int
    domains:         dict


# ── Guard ─────────────────────────────────────────────────────────────────────
def _guard():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Try again shortly.")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Utility"])
def health():
    return HealthResponse(
        status         = "ok" if predictor is not None else "loading",
        model_loaded   = predictor is not None,
        startup_time_s = round(startup_time, 2) if startup_time else None,
        audio_dim      = AUDIO_DIM,
        max_batch_size = MAX_BATCH,
        domains        = {"0": "English/Spotify", "1": "Hindi/Bollywood"},
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"],
          summary="Predict valence for a single song")
def predict(req: PredictRequest):
    _guard()
    t0 = time.perf_counter()
    try:
        result = predictor.predict(
            lyrics         = req.lyrics,
            audio_features = np.array(req.audio_features, dtype=np.float32),
            domain         = req.domain,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"/predict error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return PredictResponse(**result, latency_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"],
          summary=f"Predict valence for up to {MAX_BATCH} songs")
def predict_batch(req: BatchRequest):
    _guard()
    t0 = time.perf_counter()
    items = [
        {"lyrics": s.lyrics,
         "audio_features": np.array(s.audio_features, dtype=np.float32),
         "domain": s.domain}
        for s in req.songs
    ]
    try:
        results = predictor.predict_batch(items)
    except Exception as e:
        logger.error(f"/predict/batch error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")

    total_ms  = round((time.perf_counter() - t0) * 1000, 2)
    per_ms    = round(total_ms / len(results), 2)
    return BatchPredictResponse(
        predictions      = [PredictResponse(**r, latency_ms=per_ms) for r in results],
        count            = len(results),
        total_latency_ms = total_ms,
    )


# ── Global error handler ──────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error.", "error": str(exc)})
