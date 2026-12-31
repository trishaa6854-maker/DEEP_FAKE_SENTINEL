# Deep-Fake Sentinel

**An AI-powered media forensics platform for detecting synthetic and manipulated images, videos, and audio.**

Deep-Fake Sentinel is a full-stack media forensics platform designed to identify potential indicators of AI-generated content, face manipulation, and synthetic speech. It combines neural network-based detectors with traditional forensic techniques, temporal analysis, metadata inspection, and multi-detector evidence fusion.

The platform provides visual attribution heatmaps, frame-level analysis, timestamped audio assessments, and downloadable forensic PDF reports to help users investigate potentially manipulated media.

> **Important:** Detector scores are investigative indicators, not definitive proof of authenticity or manipulation. Results should be interpreted alongside other available evidence.

---

## Key Features

### Image Analysis
- Whole-image AI-generation detection.
- Face manipulation detection.
- Face localization and bounding boxes.
- Grad-CAM visual attribution.
- Error Level Analysis (ELA) heatmaps.
- Laplacian noise-residual analysis.

### Video Analysis
- FFmpeg-based frame sampling.
- Frame-level visual analysis.
- Temporal VideoGRU sequence analysis.
- Audio spoof detection from extracted video audio.
- Timestamped frame analysis and timeline.
- Fallback analysis for videos with insufficient detectable faces.

### Audio Analysis
- 16 kHz mono audio extraction and processing.
- Synthetic and cloned speech detection.
- Timestamped audio chunk analysis.
- Silence detection and short-chunk filtering.

### Evidence Fusion
- Cross-detector agreement checks.
- Conflict and uncertainty detection.
- Suspicious, inconclusive, and no-indicator assessment states.
- Confidence and agreement summaries.
- Explicit model limitations and coverage information.

### Forensic Reports
- SHA-256 file hashing.
- Detector metadata and individual scores.
- EXIF metadata and C2PA provenance fields.
- SQLite-based analysis history.
- Downloadable PDF forensic dossiers.
- Optional Anthropic Claude-powered explanations.
- Local explanation fallback when the external API is unavailable.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite |
| Routing | React Router |
| Styling | Tailwind CSS |
| Icons | Lucide React |
| Code Quality | Oxlint |
| Backend | FastAPI, Python |
| Validation | Pydantic |
| Database | SQLite, Aiosqlite |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV, Pillow |
| Video Processing | FFmpeg, FFprobe |
| ML Ecosystem | Hugging Face Transformers |
| PDF Generation | FPDF2 |
| AI Explanations | Anthropic SDK |

---

## Project Structure

```text
Deep-Fake-Sentinel/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── fixtures/
│   │   ├── lib/
│   │   └── assets/
│   └── package.json
│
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
│   │
│   ├── ml_scripts/
│   ├── requirements.txt
│   └── .env.example
│
├── ml/
│   ├── inference/
│   └── checkpoints/
│
├── Dockerfile
└── render.yaml
```

---

## Model Downloads

The trained machine learning models and associated checkpoint files are hosted externally to keep the GitHub repository lightweight.

<**[Download ML Models – Google Drive](https://drive.google.com/drive/folders/1ib5bhW_HDdmxdZxUeSOiNXTNpTj7c0wY?usp=drive_link)**>

Download the required model assets and place them in the corresponding directories within the project.

### Expected Model Structure

```text
ml/
├── inference/
│   └── image_sentinel.py
│
└── checkpoints/
    ├── image_detection/
    │   └── clip_vit_b16_v2_best.pt
    │
    ├── face_manipulation/
    │   └── effnetv2_s_ffpp_v5_sbi_best_bal_acc.pt
    │
    ├── face_detection/
    │   └── blaze_face_short_range.tflite
    │
    └── video_gru_best_v2.pt
```

The repository also includes audio model configuration files. Refer to the model download folder for the associated model assets.

**Note:** Full neural inference requires the corresponding checkpoints and dependencies. Missing model weights may prevent the associated detector from running.

---

## Supported Media

| Media Type | Supported Formats |
|---|---|
| Images | JPEG, PNG, WebP |
| Videos | MP4, MOV, and formats supported by FFmpeg |
| Audio | WAV, MP3, M4A, OGG, FLAC |

### Default Upload Limits

- Images: 10 MB
- Videos: 100 MB
- Audio: 100 MB

---

## Prerequisites

Before running the application locally, ensure the following are installed:

- Python 3.11 or later
- Node.js 22 or later
- FFmpeg and FFprobe available in the system PATH
- Required machine learning model assets and checkpoints
- Git

CUDA is optional. CPU-based execution is supported, although inference performance may vary.

---

## Local Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Deep-Fake-Sentinel
```

Download the required ML assets from the [Google Drive Model Repository](https://drive.google.com/drive/folders/1ib5bhW_HDdmxdZxUeSOiNXTNpTj7c0wY?usp=drive_link) and arrange them according to the model structure described above.

### 2. Configure the Backend

Navigate to the backend directory:

```bash
cd backend
```

Create the environment file:

```powershell
copy .env.example .env
```

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Configure the environment variables in `.env`:

```env
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-haiku-5-5
DEVICE=auto
```

The Anthropic API key is optional. Without it, the application can use its local explanation fallback.

### 3. Start the Backend

From the `backend` directory, execute:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The backend API will be available at:

- API: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### 4. Start the Frontend

Open a second terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install the dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the application:

**http://localhost:5173**

The Vite development server proxies `/api` requests to the FastAPI backend running on port 8000.

---

## API Endpoints

The backend exposes the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Check service health |
| GET | `/api/v1/models` | Retrieve detector metadata |
| POST | `/api/v1/analyze/image` | Analyze an image |
| POST | `/api/v1/analyze/video` | Queue video analysis |
| GET | `/api/v1/jobs/{job_id}` | Retrieve video job status |
| POST | `/api/v1/analyze/audio` | Analyze an audio file |
| GET | `/api/v1/reports` | List stored reports |
| GET | `/api/v1/reports/{report_id}` | Retrieve a report |
| GET | `/api/v1/reports/{report_id}/pdf` | Download a PDF report |
| POST | `/api/v1/reports/{report_id}/explanation` | Generate a plain-language explanation |

---

## Assessment States

Deep-Fake Sentinel uses three assessment categories to communicate the available forensic evidence.

| Assessment | Description |
|---|---|
| **No Strong Indicators** | No active detector produced a result above the configured suspicion thresholds. |
| **Suspicious Indicators** | One or more detectors produced suspicious outputs, or multiple independent detectors exceeded their thresholds. |
| **Inconclusive** | Evidence is insufficient, detector coverage is incomplete, or conflicting signals prevent a reliable assessment. |

These categories describe the available detector evidence and should not be interpreted as definitive authenticity verdicts.

---

## Architecture Overview

The application follows a modular client-server architecture.

```text
                 CLIENT
                   │
                   ▼
             React Frontend
                   │
                   ▼
              FastAPI API
                   │
          ┌────────┴─────────┐
          │                  │
          ▼                  ▼
    Upload Validation   Metadata Extraction
          │                  │
          └────────┬─────────┘
                   │
                   ▼
            Media Processing
                   │
          ┌────────┼─────────┐
          │        │         │
          ▼        ▼         ▼
        Image    Video     Audio
       Analysis  Analysis  Analysis
          │        │         │
          └────────┼─────────┘
                   │
                   ▼
            Evidence Fusion
                   │
                   ▼
            Assessment Engine
                   │
          ┌────────┴─────────┐
          │                  │
          ▼                  ▼
      SQLite DB         PDF Reports
          │                  │
          └────────┬─────────┘
                   │
                   ▼
                Storage
          ┌────────┼─────────┐
          │        │         │
          ▼        ▼         ▼
       Uploaded  Heatmaps  Reports
        Media
```

### Processing Pipeline

1. **Upload and Validation:** Media files undergo upload validation and security checks.
2. **Preprocessing:** Metadata extraction, video frame sampling, and audio extraction.
3. **Detection:** Relevant neural models and traditional forensic techniques analyze the media.
4. **Evidence Fusion:** Detector outputs are evaluated for agreement, conflicts, and uncertainty.
5. **Assessment:** The platform generates an evidence-based assessment with confidence and coverage information.
6. **Reporting:** Results, file hashes, detector metadata, and visual evidence are stored and compiled into downloadable PDF reports.

---

## Docker Deployment

The application can also be deployed using Docker.

Build the Docker image:

```bash
docker build -t deep-fake-sentinel .
```

Run the container:

```bash
docker run --rm -p 10000:10000 deep-fake-sentinel
```

Open:

http://localhost:10000

The Docker image builds the frontend and serves it together with the FastAPI backend.

Ensure the required model assets and persistent storage are configured for the deployment environment.

---

## Render Deployment

The repository includes a `render.yaml` configuration for deploying the application as a Docker-based web service.

The deployment configuration includes:

- Docker runtime.
- Port 10000.
- `/api/v1/health` health-check endpoint.
- Anthropic API key configuration.
- Anthropic model configuration.

### Required Environment Variables

```env
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=
DEVICE=auto
FRONTEND_DIST_DIR=
```

### Deployment Requirements

Before deploying, ensure:

- Required ML source files and checkpoints are available.
- Environment variables are configured.
- Persistent storage is configured for the SQLite database and generated artifacts.
- FFmpeg is available in the deployment environment.
- The deployed application has sufficient resources for the selected inference workloads.

---

## Frontend Commands

Run these commands from the `frontend` directory.

| Command | Description |
|---|---|
| `npm run dev` | Start the development server |
| `npm run build` | Build the production frontend |
| `npm run lint` | Run Oxlint |
| `npm run preview` | Preview the production build |

---

## Limitations and Considerations

- Detection accuracy depends on the underlying models, their training datasets, and the quality of the input media.
- Different detectors may produce conflicting results.
- Some analysis features require specific model checkpoints to be available.
- Video analysis depends on successful frame sampling and sufficient visual evidence.
- Audio analysis may be affected by background noise, compression, and recording quality.
- EXIF and C2PA metadata can be missing, modified, or unavailable.
- Heatmaps and visual attribution methods indicate model attention, not definitive proof of manipulation.
- CPU inference may be slower than GPU-accelerated execution.

Deep-Fake Sentinel is intended as an investigative and analytical tool rather than a standalone authentication system.

---

## License

Add your chosen open-source license here before distributing the project.

---

**Deep-Fake Sentinel — Investigating the authenticity of digital media through AI-powered forensics.**
