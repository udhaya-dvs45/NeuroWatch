# NeuroWatch & NeuroCar

**NeuroWatch** is an AI-powered cognitive state and driver drowsiness monitoring platform that combines **EEG brainwave classification** (`.edf` signal processing + MLP neural network) with **real-time computer vision** (MediaPipe Face Mesh + YOLOv3-tiny).

It supports two specialized operational modes: **NeuroStudy** (cognitive productivity & sleep prevention) and **NeuroCar** (real-time driver safety cockpit).

---

## Modes & Features

### 1. NeuroStudy Mode (`frontend/index.html`)
Designed for students and knowledge workers to track focus and prevent unintended sleep:
- **EEG Cognitive State Classification:** Upload 1–5 `.edf` recordings per cycle to classify mental state into **Focused**, **Relaxed**, **Drowsy**, or **Sleeping** (plus **Transition** / **Artifact/Noise** gating).
- **4-Band Spectral Breakdown:** Live relative power tracking across **Delta** (0.5–4 Hz), **Theta** (4–8 Hz), **Alpha** (8–13 Hz), and **Beta** (13–30 Hz).
- **3-Tier Escalating Alerts:** Progressive warnings on consecutive drowsy/sleeping detections with in-browser audio (`interstellar.mp3`) and visual alerts.
- **Automated Windows OS Actions (`backend/laptop_actions.py`):**
  - *Focused:* Sets screen brightness to 80%, restores volume, and announces mode via Windows TTS.
  - *Relaxed:* Sets screen brightness to 50% and plays calming audio.
  - *Drowsy:* Speaks a break reminder via Windows TTS.
  - *Sleeping:* Mutes system audio, pauses media playback, dims screen to 0%, and locks the Windows workstation (with cooldown protection), then restores brightness/volume upon recovery.
- **Friend Rescue Protocol (FRP):** Automatically dispatches a WhatsApp alert via `pywhatkit` when consecutive sleeping streaks cross the configured threshold.
- **Session Analytics & Export:** Tracks focus streaks, vision behavior stats, and session logs (persisted to MongoDB when available, with in-memory fallback and CSV export).

### 2. NeuroCar Driving Mode (`frontend/driver.html`)
Designed as an AI driver-assistance cockpit focused on road safety:
- **AI Cockpit HUD:** Displays vehicle status, simulated speed/road canvas, and an attention ring.
- **Real-Time Webcam Vision Monitoring:** Continuously analyzes driver frames for **eyes closed**, **yawning**, **head-pose distraction**, **face absence**, and **mobile phone usage**.
- **Safe Alerting:** Triggers cockpit visual/audio warnings and emergency-stop status transitions without executing desktop screen-lock or brightness-dimming actions.

### 3. Portal Landing (`frontend/landing.html`)
Unified entry point with animated neural canvas linking directly to **NeuroStudy** and **NeuroCar**.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.11, FastAPI, Uvicorn, Pydantic |
| **EEG Signal Processing** | MNE-Python, SciPy (`welch` PSD), NumPy |
| **Machine Learning** | scikit-learn (`MLPClassifier`, `StandardScaler`, `LabelEncoder`), pandas, joblib |
| **Computer Vision** | MediaPipe Face Mesh (`static_image_mode`), OpenCV DNN (`YOLOv3-tiny` + `coco.names`) |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript, HTML5 Canvas & Audio |
| **Database** | MongoDB (`pymongo`) with automatic in-memory fallback |
| **OS Automation (Windows)** | `ctypes` (`user32`), PowerShell WMI / `System.Speech`, `pywhatkit` |
| **Containerization** | Docker (`python:3.11-slim`) |

---

## Processing Pipelines

### EEG Classification Pipeline
1. **Preprocessing:** 50/60 Hz notch filter + 0.5–40.0 Hz FIR bandpass filter (`mne`), channel averaging, and Z-score normalization.
2. **Windowing & Artifact Rejection:** 1-second sliding windows with 50% overlap; segments with `|z| > 4.5` are rejected as movement/blink artifacts.
3. **Feature Extraction:** Relative power spectral density (`welch`) across Alpha, Beta, Theta, and Delta bands.
4. **Inference:** Scaled features are passed to the trained MLP model (`models/mlp_model_cognitive.joblib`). Predictions below `0.45` confidence are flagged as `Transition`. If the joblib model fails to load due to a scikit-learn version mismatch, the backend automatically retrains from `data/csv/eeg_cognitive_training_data.csv`.

### Vision Analysis Pipeline
- **Eye Aspect Ratio (EAR):** `EAR < 0.20` detects closed eyes.
- **Mouth Aspect Ratio (MAR):** `MAR > 0.45` detects yawning.
- **Head Pose Estimation:** Normalized nose-to-eye-midpoint yaw (`|yaw| > 0.35`) detects driver/user distraction.
- **Object Detection:** `YOLOv3-tiny` detects `cell phone` objects in frame.
- **Alert Cooldown:** 45-second per-alert-type cooldown prevents notification spam.

---

## Project Structure

```text
MINI_PROJ/
├── backend/
│   ├── main.py              # FastAPI server, EEG & Vision pipelines, session/report APIs
│   └── laptop_actions.py    # Windows OS automation & WhatsApp FRP (guarded for cross-platform)
├── frontend/
│   ├── landing.html         # Portal landing page
│   ├── index.html           # NeuroStudy cognitive monitor UI
│   ├── driver.html          # NeuroCar AI cockpit UI
│   ├── interstellar.mp3     # Audio asset
│   └── relax.mp3            # Audio asset
├── models/
│   ├── mlp_model_cognitive.joblib  # Pre-trained EEG MLP classifier + scaler + encoder
│   ├── coco.names                  # COCO class labels for YOLO
│   ├── yolov3-tiny.cfg             # YOLOv3-tiny network config
│   └── yolov3-tiny.weights         # YOLOv3-tiny pre-trained weights
├── data/
│   ├── edf/                 # 16 sample EEG .edf recordings (focus, relax, drowsy, sleep, pure bands)
│   └── csv/                 # eeg_cognitive_training_data.csv
├── docs/                    # Project presentation slides (.pptx)
├── Dockerfile               # Container image for cloud deployment
├── requirements.txt         # Python dependencies
└── START.bat                # Windows dual-server startup script
```

---

## Key API Endpoints

- `GET /` — Redirects to `/ui/landing.html`
- `GET /health` — Backend health, model status, MongoDB & vision availability
- `POST /monitoring/toggle` — Start/stop a `study` or `driving` session
- `POST /analyze` — Upload 1–5 `.edf` files for EEG classification & alert evaluation
- `POST /vision/analyze` — Analyze base64 webcam frame (MediaPipe + YOLO)
- `GET /vision/stats` & `GET /vision/behavior` — Real-time vision metrics and behavior analytics
- `GET /state`, `POST /alert/dismiss`, `POST /alert/threshold`, `POST /frp/config`, `POST /goals`
- `GET /report/current`, `GET /report/{session_id}`, `GET /sessions`, `GET /logs/{session_id}`
- `DELETE /session/reset` — Reset active session state

---

## Local Setup & Running

### 1. Create a Python 3.11 Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(macOS/Linux: `python3 -m venv venv && source venv/bin/activate`)*

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
- **Windows (dual-server launcher):** Double-click `START.bat` (starts FastAPI on `:8000` and static frontend on `:8001`, then opens `landing.html`).
- **Single-server (all OS):**
  ```bash
  cd backend
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
  ```
  Open `http://localhost:8000/` in your browser.

---

## Environment Variables & Cloud Deployment

| Variable | Description | Default |
| :--- | :--- | :--- |
| `MONGODB_URI` | MongoDB connection string (e.g., MongoDB Atlas) | `mongodb://localhost:27017/` (in-memory fallback) |
| `PORT` | Server listening port | `8000` |
| `FRP_TARGET_NUMBERS` | Comma-separated phone numbers for Windows WhatsApp FRP | *(none)* |

A `Dockerfile` is included for container platforms (such as **Hugging Face Spaces**, **Railway**, **Google Cloud Run**, or **Render** with ≥ 1 GB RAM).

### Local vs. Cloud-Deployed Features

| Feature | Local (Windows `START.bat`) | Cloud-Deployed (Linux Container) |
| :--- | :---: | :---: |
| **Portal, NeuroStudy & NeuroCar UIs** | Available | Available |
| **EEG `.edf` Classification & 4-Band PSD** | Available | Available |
| **Webcam Vision (MediaPipe + YOLOv3-tiny)** | Available | Available *(requires HTTPS)* |
| **In-Browser Visual Alerts & Alarm Audio** | Available | Available |
| **Session Analytics, Reports & CSV Export** | Available | Available *(MongoDB / in-memory)* |
| **Screen Brightness Dimming / Restore** | Available | Not Available *(browser sandbox / Linux)* |
| **System Volume / Mute & Media Pause** | Available | Not Available *(browser sandbox / Linux)* |
| **Windows Workstation Lock & Voice TTS** | Available | Not Available *(Windows-only APIs)* |
| **WhatsApp FRP (`pywhatkit`)** | Available | Not Available *(requires local desktop browser)* |

### Deployment Challenges & How We Resolved Them

1. **Windows-Only OS APIs on Linux Containers (`backend/laptop_actions.py`)**
   - *Problem:* `ctypes.windll.user32` (screen lock, volume, media keys), PowerShell WMI/TTS (`WmiMonitorBrightnessMethods`, `System.Speech`), and `pywhatkit` (desktop WhatsApp Web) crash on Linux servers (`AttributeError: module 'ctypes' has no attribute 'windll'`) and cannot control a remote user's laptop due to browser sandboxing.
   - *Solution:* Guarded all Windows-specific functions with `sys.platform == "win32"` (`IS_WINDOWS`) and scoped `pywhatkit` in `requirements.txt` to `sys_platform == "win32"`. Local Windows runs keep full OS automation, while cloud deployments skip OS calls cleanly and rely on in-browser visual/audio alerts.

2. **Frontend API URL Detection on Deployed Domains (`frontend/index.html`, `frontend/driver.html`)**
   - *Problem:* The frontend previously fell back to `http://127.0.0.1:8000` when accessed on standard HTTP/HTTPS ports (`''`), breaking API calls in cloud environments.
   - *Solution:* Updated `API` detection to use same-origin (`''`) over HTTP/HTTPS on any port (while preserving `:8001` → `:8000` for local dual-server runs) and added a root `/` redirect to `/ui/landing.html` in `backend/main.py`.

3. **Hardcoded Local Config & Missing Container Setup (`backend/main.py`, `Dockerfile`)**
   - *Problem:* MongoDB URI, server port (`8000`), and FRP phone numbers were hardcoded, and OpenCV/MediaPipe require Linux system libraries (`libgl1`, `libglib2.0-0`) inside Docker.
   - *Solution:* Added `MONGODB_URI`, `PORT`, and `FRP_TARGET_NUMBERS` environment variable support, plus a `Dockerfile` and pinned `requirements.txt`.

---

## Team

- [@udhaya-dvs45](https://github.com/udhaya-dvs45)
- [@devi-tebro](https://github.com/devi-tebro)
- [@sarathbabu1704](https://github.com/sarathbabu1704)
