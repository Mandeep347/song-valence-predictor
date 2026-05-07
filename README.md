# 🎵 Song Valence Predictor

> **Multimodal sentiment analysis for music** — predicts emotional positivity (valence) of songs on a 0–1 scale using a fusion of lyrics (mBERT text encoder) and Librosa-derived audio features, with cross-lingual support for English and Hindi.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![HuggingFace](https://img.shields.io/badge/🤗_Transformers-4.x-FFD21E?style=flat-square)](https://huggingface.co/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Performance](#-performance)
- [Project Structure](#-project-structure)
- [Datasets](#-datasets)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [API Reference](#-api-reference)
- [Preprocessing Pipeline](#-preprocessing-pipeline)
- [Model Training](#-model-training)
- [Inference](#-inference)
- [Results](#-results)
- [Known Issues & Fixes](#-known-issues--fixes)
- [Roadmap](#-roadmap)

---

## 🧠 Overview

This project was developed at **NITRA Technical Campus, Department of Computer Science and Engineering** as a research initiative in multimodal music sentiment analysis.

**What it does:** Given the lyrics and audio features of a song, the model predicts its **valence** — a continuous score from `0.0` (very negative/sad) to `1.0` (very positive/happy), as defined in music psychology and used by Spotify's audio features API.

**What makes it interesting:**
- **Multimodal fusion** — lyrics (semantic) + audio (acoustic) + domain identity
- **Cross-lingual** — supports English (Spotify) and Hindi Devanagari (Bollywood) natively, without separate models
- **Domain-aware** — explicit domain embedding distinguishes algorithmically-labeled vs. human-annotated training data
- **Leakage-free design** — all scalers, normalizers, and statistics are fitted exclusively on the Spotify training split

---

## 🏗️ Architecture

The model is a **three-stream fusion network**:

```
┌─────────────────────────────────────────────────────────────┐
│                    MULTIMODAL VALENCE MODEL                  │
│                                                              │
│  ┌──────────────────────┐                                    │
│  │   STREAM 1: TEXT      │  mBERT (bert-base-multilingual-  │
│  │   lyrics (tokenized) │→ cased) → [CLS] token → (B, 768) │
│  └──────────────────────┘                                    │
│                                    ┐                         │
│  ┌──────────────────────┐          │                         │
│  │   STREAM 2: AUDIO     │  29-dim │→ MLP(29→128→128)       │
│  │   Librosa features   │  vector  │  (B, 128)               │
│  └──────────────────────┘          │ CONCAT → (B, 912)       │
│                                    │                         │
│  ┌──────────────────────┐          │                         │
│  │   STREAM 3: DOMAIN   │  0 or 1 →│ Embedding(2,16)        │
│  │   (0=EN / 1=HI)      │          │  (B, 16)               │
│  └──────────────────────┘          ┘                         │
│                                                              │
│  FUSION HEAD: Dropout(0.3) → Linear(912→256) → ReLU         │
│              → Dropout(0.2) → Linear(256→1) → raw float     │
│                                                              │
│  OUTPUT: z-scored valence → inverse transform → [0, 1]      │
└─────────────────────────────────────────────────────────────┘

Total parameters: ~178.1 M
Text encoder:     ~177.8 M (bert-base-multilingual-cased)
Audio MLP:           ~17 K
Domain embedding:    ~32 params
Fusion head:        ~237 K
```

### Audio Features (29-dim input vector)

| Feature Group | Columns | Count |
|---|---|---|
| MFCCs | `mfcc_1` … `mfcc_13` | 13 |
| Chroma | `chroma_1` … `chroma_12` | 12 |
| Spectral | `spectral_centroid`, `spectral_bandwidth` | 2 |
| Temporal | `zcr`, `rms` | 2 |
| **Total** | | **29** |

All features are pre-aggregated **means across frames** using Librosa with:
`SAMPLE_RATE=22050`, `N_MFCC=13`, `HOP_LENGTH=512`, `N_FFT=2048`, `N_CHROMA=12`

---

## 📊 Performance

| Approach | Pearson r | MAE (0–1) |
|---|---|---|
| Random baseline | ~0.00 | ~0.19 |
| Audio-only SVM | ~0.35 | ~0.18 |
| XLM-R + XGBoost (previous) | ~0.30 | ~0.15 |
| **This model — epoch 1, CPU, frozen** | 0.44 | 0.172 |
| **This model — final (Kaggle T4)** | **0.531** | **0.1596** |
| **Bollywood K-fold average** | **0.446 ± 0.085** | **0.1442 ± 0.008** |
| State-of-art MIREX systems | 0.55–0.65 | 0.11–0.13 |

### Spotify Test Set (best checkpoint — epoch 6)

```
MAE  (0–1 scale):  0.1596
RMSE (0–1 scale):  0.1956
Pearson r:         0.5314
```

### Bollywood 5-Fold Cross-Validation

| Fold | MAE | RMSE | Pearson r |
|---|---|---|---|
| 1 | 0.1466 | 0.1773 | 0.4829 |
| 2 | 0.1432 | 0.1868 | 0.3522 |
| 3 | 0.1552 | 0.1960 | 0.3836 |
| 4 | 0.1304 | 0.1662 | 0.4181 |
| 5 | 0.1455 | 0.1725 | 0.5907 |
| **Avg** | **0.1442 ± 0.008** | **0.1798 ± 0.011** | **0.4455 ± 0.085** |

---

## 📁 Project Structure

```
Multimodel_sentiment_analysis/
│
├── preprocessing/
│   ├── spotify.csv                          # 1,161 English songs (Spotify)
│   ├── bollywood.csv                        # 233 Hindi songs (human-annotated)
│   ├── audio_features_preprocessing.py      # Outlier clipping, scaling
│   ├── dataset_alignment.py                 # Domain labeling, alignment
│   ├── dataset_splitting.py                 # Stratified 70/15/15 split
│   ├── label_preprocessing.py              # Valence z-score normalization
│   ├── lyrics_preprocessing.py             # Language-specific text cleaning
│   ├── sanity_checks.py                    # Post-pipeline validation
│   ├── main.py                             # Runs full pipeline end-to-end
│   └── pipeline_outputs/                   # ← All saved artifacts
│       ├── audio_cols.pkl                  # Ordered list of 29 column names
│       ├── audio_scaler.pkl                # StandardScaler (fitted on train only)
│       ├── label_normalizer.pkl            # {'mean': 0.5290, 'std': 0.2334}
│       ├── clip_bounds.pkl                 # {'lower': array(29,), 'upper': array(29,)}
│       ├── col_medians.pkl                 # array(29,) for NaN imputation
│       ├── bw_kfolds.pkl                   # 5 × (train_idx, test_idx) arrays
│       ├── sp_train.parquet / sp_val.parquet / sp_test.parquet
│       ├── bw_processed.parquet
│       ├── sp_train_audio.npy  (811, 29)
│       ├── sp_val_audio.npy    (174, 29)
│       ├── sp_test_audio.npy   (175, 29)
│       ├── bw_audio.npy        (231, 29)
│       ├── sp_train_labels.npy (811,)
│       ├── sp_val_labels.npy   (174,)
│       ├── sp_test_labels.npy  (175,)
│       └── bw_labels.npy       (231,)
│
├── model_training/
│   ├── config.py                           # All hyperparameters
│   ├── dataset.py                          # PyTorch Dataset class
│   ├── model.py                            # MultimodalValenceModel
│   ├── train.py                            # Training loop (Spotify + Bollywood)
│   ├── evaluate.py                         # MAE, RMSE, Pearson r
│   ├── run.py                              # Entry point
│   └── saved_models/
│       └── best_model.pt                   # Best checkpoint (epoch 6, val MAE=0.1596)
│
└── predictor.py                            # Self-contained inference class
```

---

## 🗂️ Datasets

### Spotify Dataset
- **Size:** 1,161 songs (after dropping 19 missing lyrics rows from 1,180)
- **Language:** English
- **Valence:** Algorithmically assigned by Spotify
- **Distribution:** Mean=0.529, Std=0.232, Min=0.029, Max=0.970, Skew=−0.080
- **File:** `preprocessing/spotify.csv` (34 columns)

### Bollywood Dataset
- **Size:** 233 songs (after dropping 2 missing lyrics rows from 235)
- **Language:** Hindi (Devanagari script, Unicode U+0900–U+097F)
- **Valence:** Human-annotated
- **Distribution:** Mean=0.516, Std=0.184, Min=0.150, Max=0.933, Skew=+0.142
- **File:** `preprocessing/bollywood.csv` (same 34 columns as Spotify)

### KS Test Result
```
KS Statistic: 0.0963 | p-value: 0.0505
```
Distributions are marginally similar at α=0.05, but a ~19% std difference means the same numeric valence has different semantic meaning across datasets → **z-score normalization applied to both**.

---

## ⚙️ Installation

### Prerequisites
- Python 3.12
- CUDA-capable GPU recommended (Tesla T4 or equivalent) for training; CPU works for inference

### 1. Clone the repository

```bash
git clone https://github.com/Mandeep347/song-valence-predictor.git
cd song-valence-predictor
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# OR
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets
pip install librosa soundfile
pip install scikit-learn pandas numpy scipy
pip install fastapi uvicorn python-multipart
pip install joblib pyarrow thefuzz python-Levenshtein tqdm
```

Or install all at once:

```bash
pip install -r requirements.txt
```

### 4. Download the mBERT tokenizer & weights

The first run automatically downloads `bert-base-multilingual-cased` from HuggingFace (~700 MB). Ensure you have internet access or pre-download:

```bash
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('bert-base-multilingual-cased')"
```

---

## 🚀 Quick Start

### Run the preprocessing pipeline

```bash
cd preprocessing
python main.py
```

This will produce all `.pkl`, `.npy`, and `.parquet` artifacts in `pipeline_outputs/`.

### Train the model

```bash
cd model_training
python run.py
```

Best checkpoint saved to `saved_models/best_model.pt`.

### Run a single inference

```python
import numpy as np
from predictor import ValencePredictor

predictor = ValencePredictor()

result = predictor.predict(
    lyrics="Never gonna give you up, never gonna let you down",
    audio_features=np.array([...]),   # 29-dim raw Librosa features
    domain=0                           # 0 = English, 1 = Hindi
)
print(result)
# {"valence": 0.71, "valence_zscore": 0.87, "domain": "spotify", "confidence": "high"}
```

### Start the FastAPI server

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: **http://localhost:8000/docs**

---

## 📡 API Reference

### `POST /predict`

Predict valence for a single song.

**Request body:**

```json
{
  "lyrics": "I feel happy today, the sun is shining bright",
  "audio_features": [/* 29 floats — raw Librosa values */],
  "domain": 0
}
```

**Parameters:**

| Field | Type | Required | Description |
|---|---|---|---|
| `lyrics` | `string` | ✅ | Song lyrics (raw or pre-cleaned) |
| `audio_features` | `float[29]` | ✅ | Raw (unscaled) Librosa features in column order |
| `domain` | `int` | ✅ | `0` = English/Spotify, `1` = Hindi/Bollywood |

**Response:**

```json
{
  "valence": 0.7142,
  "valence_zscore": 0.8721,
  "domain": "spotify",
  "confidence": "high"
}
```

| Field | Type | Description |
|---|---|---|
| `valence` | `float` | Predicted emotional positivity in [0.0, 1.0] |
| `valence_zscore` | `float` | Raw model output before inverse transform |
| `domain` | `string` | `"spotify"` or `"bollywood"` |
| `confidence` | `string` | `"low"` / `"medium"` / `"high"` (distance from midpoint 0.5) |

**Confidence heuristic:**

```
|valence - 0.5| ≥ 0.25  →  "high"
|valence - 0.5| ≥ 0.12  →  "medium"
otherwise               →  "low"
```

---

### `POST /predict/batch`

Predict valence for multiple songs in a single forward pass.

**Request body:**

```json
[
  {
    "lyrics": "Dancing all night long",
    "audio_features": [/* 29 floats */],
    "domain": 0
  },
  {
    "lyrics": "आज मैं ऊपर, आसमाँ नीचे",
    "audio_features": [/* 29 floats */],
    "domain": 1
  }
]
```

**Response:** Array of prediction objects (same schema as `/predict`), in input order.

---

### Audio Feature Column Order

The `audio_features` array must follow this **exact 29-column order**:

```
Index  0–12  : mfcc_1, mfcc_2, ..., mfcc_13
Index 13–24  : chroma_1, chroma_2, ..., chroma_12
Index    25  : spectral_centroid
Index    26  : spectral_bandwidth
Index    27  : zcr
Index    28  : rms
```

---

## 🔧 Preprocessing Pipeline

The pipeline runs in **14 sequential steps**, strictly maintaining a no-leakage boundary — all statistics are computed from the Spotify training split only.

```
Step 1  → Load CSVs (spotify.csv, bollywood.csv)
Step 2  → Drop rows with missing lyrics
Step 3  → Valence distribution analysis (KS test, histograms)
Step 4  → Stratified split Spotify: Train(70%) / Val(15%) / Test(15%)
              → Train=811, Val=174, Test=175  [random_state=42]
Step 5  → Language-specific lyrics cleaning
              English: lowercase, remove tags, keep [a-z\s'], truncate 512 tokens
              Hindi:   remove tags, keep Devanagari U+0900–U+097F only
              Both:    deduplicate repeated lines (80% token overlap threshold)
Step 6  → Build audio matrices  [shape: (N, 29) float32]
Step 7  → NaN/Inf imputation using column medians from TRAIN ONLY
Step 8  → Outlier clipping at ±4σ — bounds from TRAIN ONLY
              Clipped: train=24, val=3, test=3, bollywood=253
Step 9  → StandardScaler — fitted on TRAIN ONLY, applied frozen to all
              Post-scale train: mean≈0, std≈1
              Post-scale bollywood: mean=−1.24, std=1.45  ← expected domain gap
Step 10 → Valence z-score normalization — mean=0.5290, std=0.2334 from TRAIN ONLY
Step 11 → Domain indicator (spotify=0, bollywood=1)
Step 12 → Bollywood 5-fold KFold(shuffle=True, random_state=42)
Step 13 → Sanity checks (NaN, shapes, label range, outliers, empty lyrics)
Step 14 → Save all artifacts to pipeline_outputs/
```

---

## 🏋️ Model Training

### Configuration (`model_training/config.py`)

```python
TEXT_MODEL_NAME    = "bert-base-multilingual-cased"
MAX_SEQ_LEN        = 512
AUDIO_INPUT_DIM    = 29
AUDIO_HIDDEN_DIM   = 128
NUM_DOMAINS        = 2
DOMAIN_EMBED_DIM   = 16
FUSION_INPUT_DIM   = 912         # 768 + 128 + 16
FUSION_HIDDEN_DIM  = 256
DROPOUT_1          = 0.3
DROPOUT_2          = 0.2

BATCH_SIZE         = 16
NUM_EPOCHS         = 30
PATIENCE           = 5           # early stopping

TEXT_LR            = 1e-5        # text encoder (fine-tune carefully)
OTHER_LR           = 1e-3        # audio MLP + domain embed + fusion
WEIGHT_DECAY       = 1e-4
FREEZE_TEXT_EPOCHS = 3           # freeze encoder for first 3 epochs
SEED               = 42
```

### Training Protocol

1. **Epochs 1–3:** Text encoder is **frozen** — only audio MLP, domain embedding, and fusion head train
2. **Epoch 4+:** Text encoder **unfrozen**, full fine-tuning at `lr=1e-5`
3. **Bollywood fine-tuning:** Load `best_model.pt`, unfreeze all layers, fine-tune 5 epochs at `lr=1e-5` per fold

### Loss, Optimizer, Scheduler

```python
loss      = nn.HuberLoss(delta=1.0)            # robust to label noise
optimizer = AdamW([
    {"params": text_params, "lr": 1e-5},
    {"params": other_params, "lr": 1e-3}
], weight_decay=1e-4)
scheduler = ReduceLROnPlateau(mode='min', factor=0.5, patience=2)
# Gradient clipping: max_norm=1.0
```

### Spotify Training Log

| Epoch | Train Loss | Val MAE | Val RMSE | Pearson r | Status |
|---|---|---|---|---|---|
| 1 | 0.3806 | 0.1659 | 0.2003 | 0.4933 | ✓ Best |
| 2 | 0.3562 | 0.1659 | 0.2016 | 0.5063 | No improvement 1/5 |
| 3 | 0.3466 | 0.1643 | 0.1990 | 0.5119 | ✓ Best |
| 4* | 0.3426 | 0.1598 | 0.1948 | 0.5284 | ✓ Best (*encoder unfrozen) |
| 5 | 0.3186 | 0.1602 | 0.1964 | 0.5288 | No improvement 1/5 |
| **6** | **0.2848** | **0.1596** | **0.1956** | **0.5314** | **✓ Best saved** |
| 7 | 0.2354 | 0.1688 | 0.2104 | 0.4971 | Overfitting begins |
| 11 | 0.0828 | 0.1814 | 0.2263 | 0.4452 | Early stop |

---

## 🔍 Inference

### `ValencePredictor` class (`predictor.py`)

The inference class loads all frozen artifacts once at construction and exposes two methods:

```python
from predictor import ValencePredictor
import numpy as np

# Initialize once (loads model + artifacts)
predictor = ValencePredictor(
    model_path    = "model_training/saved_models/best_model.pt",
    artifacts_dir = "preprocessing/pipeline_outputs/",
    device        = "cuda"     # or "cpu", or None for auto-detect
)

# Single prediction
result = predictor.predict(
    lyrics         = "तुम बिन जाऊँ कहाँ, ये दिल घबराए",
    audio_features = np.array([...]),    # shape (29,) — RAW unscaled
    domain         = 1                   # 1 = Hindi/Bollywood
)

# Batch prediction (efficient — single forward pass)
results = predictor.predict_batch([
    {"lyrics": "...", "audio_features": np.array([...]), "domain": 0},
    {"lyrics": "...", "audio_features": np.array([...]), "domain": 1},
])
```

### Extracting audio features for a new song

```python
import librosa
import numpy as np

def extract_features(audio_path: str) -> np.ndarray:
    y, sr = librosa.load(audio_path, sr=22050)

    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13,
                                   hop_length=512, n_fft=2048)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12,
                                          hop_length=512, n_fft=2048)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr,
                                                       hop_length=512)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr,
                                                         hop_length=512)
    zcr  = librosa.feature.zero_crossing_rate(y, hop_length=512)
    rms  = librosa.feature.rms(y=y, hop_length=512)

    features = np.concatenate([
        mfcc.mean(axis=1),             # 13 values
        chroma.mean(axis=1),           # 12 values
        spec_centroid.mean(keepdims=True).flatten(),   # 1
        spec_bandwidth.mean(keepdims=True).flatten(),  # 1
        zcr.mean(keepdims=True).flatten(),             # 1
        rms.mean(keepdims=True).flatten(),             # 1
    ])   # shape (29,)

    return features.astype(np.float32)
```

---

## 🐛 Known Issues & Fixes

| Bug | Error | Fix |
|---|---|---|
| `ReduceLROnPlateau` verbose | `TypeError: unexpected keyword argument 'verbose'` | Remove `verbose=True` — dropped in PyTorch 2.x |
| `label_normalizer.pkl` not portable | `ModuleNotFoundError: No module named 'label_preprocessing'` | Re-save as plain `dict {'mean': float, 'std': float}` |
| `bw_kfolds.pkl` not portable | Pandas internals serialized | Re-save as list of `(train_idx np.array, test_idx np.array)` |
| Missing imports in preprocessing modules | `NameError: pd/np/re undefined` | Add explicit imports to each module file |
| Audio matrix index mismatch | `NameError` on `sp_train_audio[sp_train.index]` | Build audio matrix *after* lyrics drop (Step 6 after Step 5) |
| `pin_memory` warning on CPU | `UserWarning: pin_memory set as true but no accelerator found` | Add `warnings.filterwarnings("ignore", message=".*pin_memory.*")` |
| mBERT UNEXPECTED keys warning | `cls.predictions.*` / `cls.seq_relationship.*` keys | **Safe to ignore** — these are MLM/NSP pre-training heads, not used in regression |

---

## 🗺️ Roadmap

Improvements in priority order:

1. **Switch to `xlm-roberta-base`** — strictly better than mBERT for both English and Hindi, same 768-dim output; one line change in `config.py`
2. **Expand Spotify dataset** to 10,000+ songs (original target) — biggest impact on baseline quality
3. **Add Deezer Mood Detection Dataset** (18,000 songs, 0–1 valence) as additional training data
4. **Selective unfreezing** — freeze only bottom 10 BERT layers during Bollywood fine-tuning (prevent catastrophic forgetting)
5. **Extended audio features** — add MFCC standard deviations (29 → 58-dim; captures dynamics)
6. **CLAP embeddings** — replace Librosa features with music-aware 512-dim CLAP embeddings
7. **Layer-wise LR decay** for BERT encoder
8. **MuRIL** — replace mBERT with MuRIL for better Hindi Devanagari representation

---

## 🧑‍💻 Development Environment

| Component | Spec |
|---|---|
| Training (final) | Kaggle Notebook, NVIDIA Tesla T4 16GB |
| Development | Windows PC, CPU only, Intel Core i-series, 16GB RAM |
| Python | 3.12 |
| PyTorch | 2.x |
| Transformers | 4.x |
| Librosa | 0.10.x |
| NumPy | 1.26.x |
| Pandas | 2.x |
| Scikit-learn | 1.4.x |

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Spotify Web API](https://developer.spotify.com/documentation/web-api) for audio features and valence annotations
- [bert-base-multilingual-cased](https://huggingface.co/google-bert/bert-base-multilingual-cased) by Google Research
- [Librosa](https://librosa.org/) for audio feature extraction
- [NITRA Technical Campus](https://nitra.ac.in/), Department of Computer Science and Engineering

---

<p align="center">
  Made with ❤️ for music and machine learning
</p>
