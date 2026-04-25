# Dockerfile — Hugging Face Spaces (CPU, FastAPI)
# HF Spaces requires port 7860 and user 1000

FROM python:3.12-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    git-lfs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python deps first (cached layer) ──────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Project source code ───────────────────────────────────────────────────────
COPY inference/main.py          ./inference/main.py
COPY inference/predictor.py     ./inference/predictor.py
COPY model_training/config.py   ./model_training/config.py
COPY model_training/model.py    ./model_training/model.py

# ── Preprocessing artifacts ───────────────────────────────────────────────────
COPY preprocessing/pipeline_outputs/audio_scaler.pkl      ./preprocessing/pipeline_outputs/audio_scaler.pkl
COPY preprocessing/pipeline_outputs/label_normalizer.pkl  ./preprocessing/pipeline_outputs/label_normalizer.pkl
COPY preprocessing/pipeline_outputs/clip_bounds.pkl       ./preprocessing/pipeline_outputs/clip_bounds.pkl
COPY preprocessing/pipeline_outputs/col_medians.pkl       ./preprocessing/pipeline_outputs/col_medians.pkl
COPY preprocessing/pipeline_outputs/audio_cols.pkl        ./preprocessing/pipeline_outputs/audio_cols.pkl

# ── Model weights ─────────────────────────────────────────────────────────────
COPY model_training/saved_models/best_model.pt  ./model_training/saved_models/best_model.pt

# ── __init__.py files so Python treats folders as packages ────────────────────
RUN touch ./inference/__init__.py \
          ./model_training/__init__.py \
          ./preprocessing/__init__.py

# HF Spaces requires port 7860
EXPOSE 7860

# Cache mBERT download inside the container image
ENV HF_HOME=/app/.cache/huggingface
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

CMD ["uvicorn", "inference.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
