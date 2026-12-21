# NeuroWatch & NeuroCar

Cognitive state and driver drowsiness monitoring system combining EEG signal analysis (EDF + MLP classifier) and real-time computer vision (MediaPipe + YOLOv3-tiny).

## Project Structure

```text
MINI_PROJ/
├── backend/
│   ├── main.py              # FastAPI server (EEG inference, vision analysis, session API)
│   └── laptop_actions.py    # Windows OS actions & WhatsApp FRP alerts
├── frontend/
│   ├── landing.html         # Portal landing page
│   ├── index.html           # NeuroStudy cognitive monitor UI
│   ├── driver.html          # NeuroCar driving mode UI
│   ├── interstellar.mp3     # Alert / relaxation audio
│   └── relax.mp3
├── models/
│   ├── mlp_model_cognitive.joblib
│   ├── coco.names
│   ├── yolov3-tiny.cfg
│   └── yolov3-tiny.weights
├── data/
│   ├── edf/                 # Sample EEG .edf recordings
│   └── csv/                 # Training dataset (eeg_cognitive_training_data.csv)
├── docs/                    # Project presentation slides
├── Dockerfile
├── requirements.txt
└── START.bat                # Windows local startup script
```

## Local Setup (Team Guide)

1. **Create and activate a Python 3.11 virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(macOS/Linux: `python3 -m venv venv && source venv/bin/activate`)*

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   - **Windows (quick start):** Double-click `START.bat` (starts backend on `:8000` and frontend on `:8001`).
   - **Manual / cross-platform:**
     ```bash
     cd backend
     uvicorn main:app --host 0.0.0.0 --port 8000 --reload
     ```
     Then open `http://localhost:8000/ui/landing.html` (or `http://localhost:8000/`).

## Environment Variables (Optional)

| Variable | Description | Default |
| :--- | :--- | :--- |
| `MONGODB_URI` | MongoDB connection string (e.g., MongoDB Atlas) | `mongodb://localhost:27017/` (falls back to in-memory) |
| `PORT` | Server port | `8000` |
| `FRP_TARGET_NUMBERS` | Comma-separated phone numbers for Windows WhatsApp FRP | *(none)* |

## Cloud Deployment

A `Dockerfile` is included for container-based hosting (e.g., **Hugging Face Spaces**, **Railway**, **Google Cloud Run**, or **Render** with >= 1 GB RAM).

> **Note:** Windows-specific OS actions in `backend/laptop_actions.py` (screen lock, brightness, volume, TTS, and `pywhatkit` WhatsApp Web) are automatically skipped on Linux/cloud servers; in-browser alerts and audio remain active.

## Team

- [@devi-tebro](https://github.com/devi-tebro)
- [@sarathbabu1704](https://github.com/sarathbabu1704)

