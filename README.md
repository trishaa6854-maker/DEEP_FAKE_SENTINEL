# Deep-Fake Sentinel

Deep-Fake Sentinel is a full-stack media forensics platform that evaluates images, videos, and audio for indicators of synthetic generation or manipulation. It combines neural detectors, visual heatmaps, temporal analysis, metadata inspection, evidence fusion, and downloadable forensic reports.

> Detector scores are investigative indicators, not definitive proof of authenticity or manipulation.

## Features

- **Image Analysis**
  - Whole-image AI-generation detection
  - Face manipulation detection
  - Face localization and bounding boxes
  - Grad-CAM visual attribution
  - Error Level Analysis heatmaps
  - Laplacian noise-residual analysis

- **Video Analysis**
  - FFmpeg frame sampling
  - Frame-level visual analysis
  - Temporal VideoGRU sequence analysis
  - Audio spoof detection
  - Timestamped frame timeline
  - Fallback analysis for videos without sufficient faces

- **Audio Analysis**
  - 16 kHz mono audio extraction
  - Synthetic or cloned speech detection
  - Timestamped chunk analysis
  - Silence and short-chunk filtering

- **Evidence Fusion**
  - Cross-detector agreement checks
  - Conflict and uncertainty detection
  - Suspicious, inconclusive, and no-indicator assessment states
  - Confidence and agreement summaries
  - Explicit model limitations in reports

- **Forensic Reports**
  - SHA-256 file hashes
  - Detector metadata and scores
  - EXIF and C2PA provenance fields
  - SQLite analysis history
  - Downloadable PDF dossiers
  - Optional Anthropic Claude explanations
  - Local explanation fallback

## Technology Stack

### Frontend

- React 19
- TypeScript
- Vite
- React Router
- Tailwind CSS
- Lucide React
- Oxlint

### Backend

- FastAPI
- Pydantic
- SQLite
- PyTorch
- OpenCV
- Pillow
- FFmpeg
- FFprobe
- FPDF2
- Hugging Face Transformers
- Anthropic SDK
- Aiosqlite

## Project Structure

```text
.
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── fixtures/
│   │   ├── lib/
│   │   └── assets/
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   ├── core/
│   │   ├── database/
│   │   ├── detectors/
│   │   ├── fusion/
│   │   ├── processors/
│   │   ├── reports/
│   │   └── schemas/
│   ├── ml_scripts/
│   ├── requirements.txt
│   └── .env.example
├── ml/
│   └── checkpoints/
├── Dockerfile
└── render.yaml
```

## Supported Media

| Media Type | Formats |
|---|---|
| Image | JPEG, PNG, WebP |
| Video | MP4, MOV, and formats supported by FFmpeg |
| Audio | WAV, MP3, M4A, OGG, FLAC |

Default upload limits:

- Images: 15 MB
- Videos: 100 MB
- Audio: 100 MB

## Prerequisites

- Python 3.11 or later
- Node.js 22 or later
- FFmpeg available on the system `PATH`
- Required ML model sources and checkpoints
- CUDA is optional; CPU execution is supported

## Local Setup

### 1. Configure the backend

```bash
cd backend
copy .env.example .env
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Example environment configuration:

```env
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-haiku-5-5
DEVICE=auto
```

### 2. Start the backend

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The backend API is available at:

```text
http://127.0.0.1:8000
```

API documentation:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 3. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

The Vite development server proxies `/api` requests to the backend on port `8000`.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Check service health |
| `GET` | `/api/v1/models` | List detector metadata |
| `POST` | `/api/v1/analyze/image` | Analyze an image |
| `POST` | `/api/v1/analyze/video` | Queue video analysis |
| `GET` | `/api/v1/jobs/{job_id}` | Retrieve video job status |
| `POST` | `/api/v1/analyze/audio` | Analyze an audio file |
| `GET` | `/api/v1/reports` | List stored reports |
| `GET` | `/api/v1/reports/{report_id}` | Retrieve a report |
| `GET` | `/api/v1/reports/{report_id}/pdf` | Download a PDF report |
| `POST` | `/api/v1/reports/{report_id}/explanation` | Generate a plain-language explanation |

## Model Layout

The application expects the ML assets to follow this structure:

```text
ml/
├── inference/
│   └── image_sentinel.py
└── checkpoints/
    ├── image_detection/
    │   └── clip_vit_b16_v2_best.pt
    ├── face_manipulation/
    │   └── effnetv2_s_ffpp_v5_sbi_best_bal_acc.pt
    ├── face_detection/
    │   └── blaze_face_short_range.tflite
    └── video_gru_best_v2.pt
```

The repository includes audio model configuration files, while the image and face weights must be supplied separately before full neural inference is available.

Full ML inference may require:

- PyTorch
- Torchvision
- Torchaudio
- Hugging Face Transformers
- OpenCLIP
- Timm
- OpenCV
- FFmpeg

## Docker Deployment

Build the image:

```bash
docker build -t deep-fake-sentinel .
```

Run the container:

```bash
docker run --rm -p 10000:10000 deep-fake-sentinel
```

Open:

```text
http://localhost:10000
```

The Docker image builds the frontend and serves it together with the FastAPI backend.

## Render Deployment

The included `render.yaml` configures a Docker web service with:

- Docker runtime
- Port `10000`
- `/api/v1/health` health check
- Anthropic API key configuration
- Anthropic model configuration

Required deployment configuration:

- `ANTHROPIC_API_KEY`
- `ANTHROPIC_MODEL`
- `DEVICE`
- `FRONTEND_DIST_DIR`
- Required ML sources and checkpoint files
- Persistent storage for the SQLite database and generated artifacts

## Frontend Commands

```bash
cd frontend
npm run dev
npm run build
npm run lint
npm run preview
```

## Assessment States

### No Strong Indicators

No active detector produced a result above the configured suspicion thresholds.

### Suspicious Indicators

One or more detectors produced suspicious outputs, or multiple independent detectors exceeded their thresholds.

### Inconclusive

The evidence is insufficient, detector coverage is incomplete, or conflicting signals prevent a reliable assessment.

## Architecture Overview

```text
Client
  │
  ▼
React Frontend
  │
  ▼
FastAPI REST API
  │
  ├── Security and upload validation
  ├── Image metadata extraction
  ├── FFmpeg frame and audio processing
  ├── Neural model inference
  ├── ELA and noise analysis
  ├── Temporal VideoGRU inference
  ├── Audio spoof inference
  ├── Multi-detector evidence fusion
  └── PDF report generation
  │
  ▼
SQLite
  │
  ├── Analysis records
  ├── Job status
  ├── Report payloads
  └── SHA-256 hashes
  │
  ▼
Storage
  ├── Uploaded media
  ├── Heatmaps
  └── PDF reports
```
