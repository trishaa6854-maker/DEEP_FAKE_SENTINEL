# DEEP-Fake Sentinel

**AI-Powered Media Forensics & Deepfake Detection Platform**

Deep-Fake Sentinel is a full-stack media forensics platform designed to analyze images, videos, and audio for signs of AI-generated content, facial manipulation, and digital tampering.

It combines deep learning models, computer vision, temporal video analysis, audio spoof detection, explainable AI visualizations, metadata inspection, and evidence fusion into a unified forensic analysis workspace.

The platform provides an interactive dashboard, detailed detection results, visual forensic evidence, historical analysis records, and downloadable PDF reports.

---

## Key Features

### Image Forensics
- AI-generated image detection.
- Deepfake and facial manipulation detection.
- Face localization and bounding-box visualization.
- Grad-CAM heatmaps for model explainability.
- Error Level Analysis (ELA).
- Noise residual analysis.
- Image metadata inspection.
- SHA-256 file integrity verification.

### Video Forensics
- Automated video frame extraction.
- Frame-level AI-generation and manipulation analysis.
- Temporal video analysis using GRU-based embeddings.
- Detection of inconsistencies across video frames.
- Aggregated video authenticity assessment.
- Frame-level forensic evidence visualization.

### Audio Forensics
- Deepfake voice detection.
- Audio spoof detection.
- Chunk-based audio analysis.
- Voice authenticity assessment.
- Confidence-based detection results.

### Evidence Fusion
- Combines outputs from multiple forensic detectors.
- Conflict-aware evidence aggregation.
- Consolidated forensic assessment.
- Confidence scores and supporting evidence.
- Identification of disagreements between individual detection models.

### Forensic Reports
- Detailed analysis summaries.
- Detector-wise results and confidence scores.
- Visual forensic evidence.
- Downloadable PDF forensic reports.
- Historical analysis records.
- Optional Anthropic-powered report explanations.

### Interactive Dashboard
- Centralized media analysis workspace.
- Image, video, and audio analysis.
- Detection statistics and analysis history.
- Detector and model information.
- Report management.
- Interactive visualizations and heatmaps.

---

## Detection Capabilities

| Media | Detection & Analysis Techniques |
|---|---|
| Images | AI-generation detection, facial manipulation detection, ELA, noise residual analysis |
| Videos | Frame extraction, frame-level detection, temporal GRU analysis |
| Audio | Deepfake voice detection, audio spoof detection, chunk-based analysis |

---

## Technology Stack

**Frontend**
- React 19
- TypeScript
- Vite
- React Router
- Tailwind CSS
- Lucide Icons

**Backend**
- Python
- FastAPI
- Pydantic
- SQLite
- Uvicorn

**Machine Learning & Computer Vision**
- PyTorch
- OpenCV
- MediaPipe
- Timm
- GRU-based temporal analysis
- Grad-CAM
- Error Level Analysis (ELA)

**Processing & Reporting**
- FFmpeg
- FPDF
- SHA-256
- Anthropic API (optional)

**Deployment**
- Docker
- Render

---

## System Architecture

Deep-Fake Sentinel follows a modular full-stack architecture that separates the frontend, backend processing, machine learning inference, and forensic evidence aggregation.

```text
                    USER
                     |
                     v
             REACT FRONTEND
                     |
                     v
              FASTAPI BACKEND
                     |
          +----------+----------+
          |          |          |
          v          v          v
        IMAGE      VIDEO      AUDIO
       ANALYSIS   ANALYSIS   ANALYSIS
          |          |          |
          v          v          v
      IMAGE ML   TEMPORAL    AUDIO ML
       MODELS    ANALYSIS     MODELS
          |          |          |
          +----------+----------+
                     |
                     v
               EVIDENCE FUSION
                     |
                     v
            FORENSIC ASSESSMENT
                     |
             +-------+-------+
             |               |
             v               v
        SQLITE STORAGE   PDF REPORTS
             |
             v
       ANALYSIS HISTORY
```

---

## Machine Learning Models

Deep-Fake Sentinel uses dedicated machine learning models and supporting assets for its image, video, and audio forensic detection pipeline.

The model files are maintained separately from the main GitHub repository.

**Download all model assets:**

[Google Drive – Deep-Fake Sentinel Models](https://drive.google.com/drive/folders/1ib5bhW_HDdmxdZxUeSOiNXTNpTj7c0wY?usp=drive_link)

### Model Installation

1. Open the Google Drive folder.
2. Download the available model files.
3. Extract downloaded archives, if applicable.
4. Place the model files in their corresponding directories inside the project.
5. Ensure that the model paths match the backend detector configuration.
6. Restart the backend application.

The application expects model assets at the paths configured by its detection modules.

---

## Project Structure

The GitHub repository contains the complete application inside the `DEEPFAKE SENTINEL/` directory.

```text
DEEP_FAKE_SENTINEL/
│
├── README.md
|
├── deep_fake_sentinel_ppt.pdf
│
└── DEEPFAKE SENTINEL/
    │
    ├── backend/
    │   ├── app/
    │   │   ├── api/
    │   │   │   └── v1/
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
    │   └── sentinel.db
    │
    ├── frontend/
    │   ├── public/
    │   ├── src/
    │   │   ├── components/
    │   │   ├── pages/
    │   │   └── lib/
    │   ├── package.json
    │   └── vite.config.ts
    │
    ├── ml/
    │   ├── data/
    │   ├── checkpoints/
    │   ├── face_manipulation/
    │   ├── image_detection/
    │   ├── preprocessing/
    │   ├── inference/
    │   └── explainability/
    │
    ├── Dockerfile
    └── render.yaml
```

---

## Getting Started

### Prerequisites

Install the following before running the application:

- Python 3.11 or later
- Node.js 22 or later
- npm
- FFmpeg
- Git

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd DEEP_FAKE_SENTINEL
```

### 2. Navigate to the Application Directory

All application components are located inside `DEEPFAKE SENTINEL/`.

```bash
cd "DEEPFAKE SENTINEL"
```

### 3. Download Machine Learning Models

Download the required model assets from:

[Deep-Fake Sentinel – Google Drive Models](https://drive.google.com/drive/folders/1ib5bhW_HDdmxdZxUeSOiNXTNpTj7c0wY?usp=drive_link)

Extract and place the downloaded files in the directories expected by the backend detector configuration.

### 4. Backend Setup

Open a terminal inside the `DEEPFAKE SENTINEL/` directory.

Navigate to the backend:

```bash
cd backend
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Create the environment configuration file.

**Windows**

```powershell
Copy-Item .env.example .env
```

**Linux/macOS**

```bash
cp .env.example .env
```

Start the FastAPI backend:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend will be accessible at:

| Service | URL |
|---|---|
| Backend API | http://127.0.0.1:8000 |
| Swagger Documentation | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/api/v1/health |

### 5. Frontend Setup

Open another terminal.

Navigate to the application directory and then the frontend:

```bash
cd "DEEPFAKE SENTINEL/frontend"
```

Install dependencies:

```bash
npm ci
```

Start the frontend development server:

```bash
npm run dev
```

Open the application:

http://localhost:5173

The Vite development server proxies `/api` requests to the local FastAPI backend.

---

## Environment Configuration

Create a `.env` file inside `DEEPFAKE SENTINEL/backend/` using `.env.example` as a reference.

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Optional API key for AI-powered report explanations |
| `ANTHROPIC_MODEL` | Anthropic model used for report explanations |
| `DEVICE` | Machine learning runtime device: `auto`, `cpu`, or `cuda` |

Additional configuration options cover:

- File upload size limits.
- Detection thresholds.
- Storage directories.
- API version prefixes.
- Model execution settings.

---

## API Endpoints

The backend exposes RESTful endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Check backend health |
| GET | `/api/v1/models` | Retrieve available detector information |
| POST | `/api/v1/analyze/image` | Analyze an image |
| POST | `/api/v1/analyze/audio` | Analyze an audio file |
| POST | `/api/v1/analyze/video` | Submit a video analysis job |
| GET | `/api/v1/jobs/{job_id}` | Retrieve video analysis status |
| GET | `/api/v1/reports` | Retrieve analysis history |
| GET | `/api/v1/reports/{report_id}` | Retrieve a forensic report |
| GET | `/api/v1/reports/{report_id}/pdf` | Download a PDF report |
| POST | `/api/v1/reports/{report_id}/explanation` | Generate an AI-powered report explanation |

Interactive API documentation:

http://127.0.0.1:8000/docs

---

## Docker Deployment

The project supports containerized deployment using Docker.

**Important:** Run all Docker commands from inside the `DEEPFAKE SENTINEL/` directory, where the Dockerfile is located.

Build the Docker image:

```bash
docker build -t deep-fake-sentinel .
```

Run the application:

```bash
docker run --env-file backend/.env -p 10000:10000 deep-fake-sentinel
```

Access the application:

http://localhost:10000

The Docker configuration builds the React frontend and serves it alongside the FastAPI backend.

---

## Cloud Deployment

The project includes a `render.yaml` configuration for deployment on Render.

The deployment configuration supports:

- Docker-based application builds.
- Frontend and backend integration.
- Environment variable configuration.
- Health-check monitoring.
- Dynamic port configuration.

The `/api/v1/health` endpoint is used for application health monitoring.

---

## Screenshots

Screenshots of the application can be maintained in a `docs/` directory inside `DEEPFAKE SENTINEL/`.

Suggested screenshots:

```text
docs/
├── dashboard.png
├── analysis.png
├── reports.png
└── heatmaps.png
```

Add screenshots using Markdown:

```markdown
![Dashboard](docs/dashboard.png)
```

---

## Forensic Assessment

Deep-Fake Sentinel combines multiple detection techniques to generate a consolidated forensic assessment instead of relying on a single detection model.

The platform presents detector outputs, confidence scores, visual evidence, and supporting forensic indicators to assist in investigating potentially manipulated media.

Detection scores are investigative indicators and should not be interpreted as definitive proof of authenticity or manipulation.

---

## Acknowledgements

Deep-Fake Sentinel brings together technologies and concepts from:

- Artificial Intelligence and Deep Learning
- Digital Image Forensics
- Computer Vision
- Audio Signal Processing
- Video Analysis
- Explainable AI
- Full-Stack Application Development

---

**DEMO VIDEO LINK**
https://drive.google.com/file/d/1A3-QgstTCnP9xA7avc9mI3lFcJL0ACus/view?usp=sharing

**Deep-Fake Sentinel — Bringing transparency and intelligence to digital media forensics.**
