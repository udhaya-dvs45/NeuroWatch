"""
NeuroWatch Backend — FastAPI v2.1 (FIXED)
==========================================
Fixes applied:
  1. is_mixed_signal() — now accepts PURE signals (alpha-only, beta-only etc.)
     Pure EDF files with one dominant band are now correctly classified.
  2. Model loading — looks for model in same folder as main.py (not hardcoded path)
  3. Auto-retrains with current sklearn version if joblib version mismatch
  4. 30-second auto-batch interval — frontend polls every 30s automatically
  5. Batch now accepts 1–5 files (not strictly 5)

Run: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import io, time, math, datetime, os, base64, threading
from collections import Counter
from scipy.signal import welch
import laptop_actions

try:
    import mne
    MNE_OK = True
except ImportError:
    MNE_OK = False
    print("WARN: mne not installed — EDF processing uses raw scipy fallback")

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False

try:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.model_selection import train_test_split
    import pandas as pd
    SK_OK = True
except ImportError:
    SK_OK = False

try:
    import cv2
    CV_OK = True
except ImportError:
    CV_OK = False

try:
    import mediapipe as mp
    MP_OK = True
except ImportError:
    MP_OK = False

try:
    from pymongo import MongoClient
    _mongo_uri = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
    _mc = MongoClient(_mongo_uri, serverSelectionTimeoutMS=2000)
    _mc.server_info()
    DB = _mc["neurowatch"]
    SESSIONS_COL = DB["sessions"]
    LOG_COL      = DB["event_log"]
    VISION_COL   = DB["vision_events"]
    MONGO_OK = True
    print("SUCCESS: MongoDB connected")
except Exception as e:
    MONGO_OK = False
    print(f"WARN: MongoDB not available — using in-memory storage")

_mem_sessions, _mem_log, _mem_vision = [], [], []

def db_insert_session(doc):
    SESSIONS_COL.insert_one(doc) if MONGO_OK else _mem_sessions.append(doc)

def db_insert_log(doc):
    LOG_COL.insert_one(doc) if MONGO_OK else _mem_log.append(doc)

def db_insert_vision(doc):
    VISION_COL.insert_one(doc) if MONGO_OK else _mem_vision.append(doc)

def db_get_logs(session_id):
    if MONGO_OK:
        return list(LOG_COL.find({"session_id": session_id}, {"_id": 0}))
    return [e for e in _mem_log if e.get("session_id") == session_id]

def db_get_all_sessions():
    if MONGO_OK:
        return list(SESSIONS_COL.find({}, {"_id": 0}).sort("start_time", -1).limit(50))
    return list(reversed(_mem_sessions[-50:]))

STATE = {
    "monitoring": False, "last_state": "Awaiting Data", "last_confidence": 0.0,
    "lock_until": 0.0, "cycle": 0, "drowsy_streak": 0, "alert_active": False,
    "alert_ignored_count": 0, "last_eeg_alert_time": 0.0,
    "session_id": None, "session_start": None, "goals": "",
    "focus_streak": 0, "max_focus_streak_run": 0, "sleeping_streak": 0,
    "frp_number": "", "frp_threshold": 2, "frp_triggered": False,
    "band_means": {"alpha":0.0,"beta":0.0,"theta":0.0,"delta":0.0},
    "eyes_closed_frames":0,"phone_detected_frames":0,"face_absent_frames":0,
    "yawning_frames":0, "distraction_frames":0,
    "vision_alert":None,"vision_alert_time":0.0,
    "is_driving_mode": False, "car_status": "MANUAL",
    "was_sleeping": False,
}

# Vision behavior tracking for analytics
VISION_STATS = {
    "total_frames": 0, "face_detected_frames": 0, "eyes_open_frames": 0,
    "eyes_closed_events": 0, "yawning_events": 0, "distraction_events": 0,
    "phone_events": 0, "face_absent_events": 0, "head_drop_events": 0,
    "focus_frames": 0,  # face detected + eyes open + no distraction
}

# Per-type cooldown for vision alerts (prevents spam)
VISION_ALERT_COOLDOWNS = {}
VISION_ALERT_COOLDOWN_SEC = 45  # seconds between same-type alerts (reduced spam)

MODEL = {"mlp":None,"scaler":None,"le":None,"accuracy":None}

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
FRONTEND_DIR= os.path.join(BASE_DIR, "frontend")

def _find(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

JOBLIB_PATH = _find([
    os.path.join(MODELS_DIR, "mlp_model_cognitive.joblib"),
    os.path.join(BASE_DIR,   "mlp_model_cognitive.joblib"),
])
CSV_PATH = _find([
    os.path.join(BASE_DIR,   "data", "csv", "eeg_cognitive_training_data.csv"),
    os.path.join(BASE_DIR,   "data", "eeg_cognitive_training_data.csv"),
    os.path.join(MODELS_DIR, "eeg_cognitive_training_data.csv"),
    os.path.join(BASE_DIR,   "eeg_cognitive_training_data.csv"),
])

def load_or_train_model():
    # 1. Try loading existing joblib
    if JOBLIB_OK and JOBLIB_PATH:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                saved = joblib.load(JOBLIB_PATH)
            # Smoke test — catch sklearn version mismatch silently
            saved["scaler"].transform([[0.5,0.1,0.2,0.2]])
            saved["model"].predict_proba(saved["scaler"].transform([[0.5,0.1,0.2,0.2]]))
            MODEL["mlp"]      = saved["model"]
            MODEL["scaler"]   = saved["scaler"]
            MODEL["le"]       = saved["label_encoder"]
            MODEL["accuracy"] = saved.get("accuracy","loaded")
            print(f"SUCCESS: Model loaded  accuracy={MODEL['accuracy']}")
            return
        except Exception as e:
            print(f"WARN: Joblib load/smoke-test failed ({e}) — retraining from CSV")

    # 2. Train from CSV
    if SK_OK and CSV_PATH:
        try:
            df     = pd.read_csv(CSV_PATH)
            X      = df[["alpha","beta","theta","delta"]].values
            y      = df["label"].values
            le     = LabelEncoder(); y_enc = le.fit_transform(y)
            scaler = StandardScaler(); X_sc = scaler.fit_transform(X)
            X_tr,X_te,y_tr,y_te = train_test_split(X_sc,y_enc,test_size=0.2,random_state=42,stratify=y_enc)
            mlp = MLPClassifier(hidden_layer_sizes=(128,64,32),activation="relu",solver="adam",
                                max_iter=500,random_state=42,early_stopping=True,
                                validation_fraction=0.1,n_iter_no_change=20)
            mlp.fit(X_tr,y_tr)
            acc = mlp.score(X_te,y_te)
            MODEL.update({"mlp":mlp,"scaler":scaler,"le":le,"accuracy":round(acc*100,2)})
            save = os.path.join(MODELS_DIR,"mlp_model_cognitive.joblib") if os.path.isdir(MODELS_DIR) else os.path.join(BASE_DIR,"mlp_model_cognitive.joblib")
            if JOBLIB_OK:
                joblib.dump({"model":mlp,"scaler":scaler,"label_encoder":le,"accuracy":acc},save)
                print(f"SUCCESS: MLP retrained — accuracy: {acc:.2%}")
            return
        except Exception as e:
            print(f"WARN: Training failed: {e}")
    print("WARN: No model loaded — using band-dominant demo mode")

# ─────────────────────────────────────────────────────────────────────
#  EEG SIGNAL PROCESSING
# ─────────────────────────────────────────────────────────────────────
def extract_features_from_edf_bytes(edf_bytes: bytes) -> np.ndarray:
    if MNE_OK:
        try:
            raw = mne.io.read_raw_edf(io.BytesIO(edf_bytes), preload=True, verbose=False)
            raw.notch_filter([50,60], verbose=False)
            raw.filter(0.5,40.0,fir_design='firwin',verbose=False)
            data  = np.mean(raw.get_data(), axis=0)
            data  = (data - np.mean(data)) / (np.std(data) + 1e-8)
            sfreq = raw.info["sfreq"]
            win   = int(1.0 * sfreq)
            step  = win // 2
            feats = []
            for s in range(0, len(data)-win+1, step):
                seg = data[s:s+win]
                if np.max(np.abs(seg)) > 4.5:
                    continue
                f,Pxx = welch(seg, fs=sfreq, nperseg=win)
                d = np.sum(Pxx[(f>=0.5)&(f<4)])
                t = np.sum(Pxx[(f>=4) &(f<8)])
                a = np.sum(Pxx[(f>=8) &(f<13)])
                b = np.sum(Pxx[(f>=13)&(f<=30)])
                tot = d+t+a+b+1e-8
                feats.append([a/tot, b/tot, t/tot, d/tot])
            if feats:
                return np.array(feats)
        except Exception as e:
            print(f"MNE error: {e} — trying scipy")

    # Scipy raw EDF fallback
    return _extract_scipy(edf_bytes)


def _extract_scipy(edf_bytes: bytes) -> np.ndarray:
    try:
        import struct
        raw = edf_bytes
        hdr = raw[:256].decode('ascii', errors='replace')
        ns  = int(hdr[252:256].strip())
        nr  = int(hdr[236:244].strip())
        dur = float(hdr[244:252].strip())
        spr_off = 256 + ns*216
        spr = []
        for i in range(ns):
            spr.append(int(raw[spr_off+i*8:spr_off+i*8+8].decode('ascii','replace').strip()))
        sfreq = spr[0]/dur
        data_start = 256*(1+ns)
        rec_size   = sum(spr)*2
        samples    = []
        for rec in range(nr):
            off   = data_start + rec*rec_size
            n     = spr[0]
            chunk = raw[off:off+n*2]
            if len(chunk) < n*2: break
            samples.extend(struct.unpack(f'<{n}h', chunk))
        data  = np.array(samples, dtype=float)
        data  = (data - np.mean(data)) / (np.std(data) + 1e-8)
        win   = int(1.0*sfreq)
        step  = win//2
        feats = []
        for s in range(0, len(data)-win+1, step):
            seg = data[s:s+win]
            if np.max(np.abs(seg)) > 4.5: continue
            f,Pxx = welch(seg, fs=sfreq, nperseg=win)
            d = np.sum(Pxx[(f>=0.5)&(f<4)])
            t = np.sum(Pxx[(f>=4) &(f<8)])
            a = np.sum(Pxx[(f>=8) &(f<13)])
            b = np.sum(Pxx[(f>=13)&(f<=30)])
            tot = d+t+a+b+1e-8
            feats.append([a/tot, b/tot, t/tot, d/tot])
        return np.array(feats)
    except Exception as e:
        print(f"Scipy EDF error: {e}")
        return np.array([])


# ── FIX: is_valid_signal — replaces broken is_mixed_signal ──────────
def is_valid_signal(features: np.ndarray) -> bool:
    """
    FIXED replacement for is_mixed_signal().

    BUG IN ORIGINAL: required 2nd-highest band >= 0.05
    This rejected pure EDF files (Alpha=0.999, others~0) → "Invalid Signal"

    FIX: Only reject truly empty or flat signals.
    Pure single-band signals ARE valid and should be classified.
    """
    if len(features) < 1:
        return False
    avg = np.mean(features, axis=0)
    # Reject if no band has any power at all
    if np.max(avg) < 0.05:
        return False
    # Reject completely static signals (all zeros or constant)
    if len(features) > 1 and np.std(features) < 1e-6:
        return False
    return True


def predict_interval(features: np.ndarray):
    """Prediction — original EEG.py logic with is_valid_signal fix."""
    if len(features) == 0:
        return "Artifact/Noise", 0.0, None

    if not is_valid_signal(features):
        return "Invalid Signal", 0.0, None

    band_means = {
        "alpha": float(np.mean(features[:,0])),
        "beta":  float(np.mean(features[:,1])),
        "theta": float(np.mean(features[:,2])),
        "delta": float(np.mean(features[:,3])),
    }

    # Demo mode if no model
    if MODEL["mlp"] is None:
        labels = ["Relaxed","Focused","Drowsy","Sleeping"]
        label  = labels[int(np.argmax([band_means["alpha"],band_means["beta"],
                                       band_means["theta"],band_means["delta"]]))]
        return label, 0.92, band_means

    X      = MODEL["scaler"].transform(features)
    probs  = MODEL["mlp"].predict_proba(X)
    conf   = float(np.mean(np.max(probs, axis=1)))

    if conf < 0.45:
        return "Transition", conf, band_means

    preds = MODEL["mlp"].predict(X)
    final = Counter(preds).most_common(1)[0][0]
    label = MODEL["le"].inverse_transform([final])[0]
    return label, conf, band_means


# ─────────────────────────────────────────────────────────────────────
#  ALERT SYSTEM
# ─────────────────────────────────────────────────────────────────────
ALERT_STATES = {"Drowsy","Sleeping"}
ALERT_COOLDOWN = 60
DROWSY_THRESHOLD = 2

def evaluate_alert(state: str) -> dict:
    now = time.time()
    
    # ── FOCUSED STATE SMOOTHING ──
    if state == "Focused":
        STATE["focus_streak"] += 1
        STATE["max_focus_streak_run"] = max(STATE["max_focus_streak_run"], STATE["focus_streak"])
        # Trigger Focused actions ONLY in Study Mode
        if STATE["focus_streak"] == 1 and not STATE.get("is_driving_mode"):
            threading.Thread(target=laptop_actions.trigger_focused_actions, daemon=True).start()
        # Reset relaxed flag so it can re-trigger
        STATE["relaxed_active"] = False
    elif state == "Relaxed":
        # Trigger Relaxed hardware actions ONLY in Study Mode
        if not STATE.get("relaxed_active") and not STATE.get("is_driving_mode"):
            threading.Thread(target=laptop_actions.trigger_relaxed_actions, daemon=True).start()
            STATE["relaxed_active"] = True
    else:
        # Reset trackers
        STATE["focus_streak"] = 0
        STATE["relaxed_active"] = False
        
    # ── SLEEP & RECOVERY LOGIC ──
    if state == "Sleeping":
        STATE["sleeping_streak"] += 1
        STATE["was_sleeping"] = True
        
        # Trigger Sleep actions ONLY in Study Mode
        if not STATE.get("is_driving_mode"):
            threading.Thread(target=laptop_actions.trigger_sleep_actions, daemon=True).start()
        
        # Friend Rescue Protocol (WhatsApp)
        if STATE["sleeping_streak"] >= STATE["frp_threshold"] and not STATE["frp_triggered"]:
            laptop_actions.engage_frp(STATE["frp_number"])
            STATE["frp_triggered"] = True
    else:
        # Restore system ONLY in Study Mode
        if STATE["was_sleeping"] and state in {"Focused", "Relaxed"} and not STATE.get("is_driving_mode"):
            threading.Thread(target=laptop_actions.restore_after_sleep, daemon=True).start()
            STATE["was_sleeping"] = False
        
        STATE["sleeping_streak"] = 0
        STATE["frp_triggered"] = False
        
    # ── DROWSY ALERT LOGIC ──
    if state in ALERT_STATES:
        STATE["drowsy_streak"] += 1
    else:
        STATE["drowsy_streak"] = 0
        if STATE["alert_active"] and state in {"Focused","Relaxed"}:
            STATE["alert_active"] = False; STATE["alert_ignored_count"] = 0
        return {"alert":False,"recovered":state in {"Focused","Relaxed"},"tier":0}
        
    if STATE["drowsy_streak"] >= DROWSY_THRESHOLD and (now-STATE["last_eeg_alert_time"]) > ALERT_COOLDOWN:
        STATE["alert_active"] = True; STATE["last_eeg_alert_time"] = now
        tier = min(STATE["alert_ignored_count"]+1, 3)
        msgs = {1:"Drowsiness detected. Take a short break.",
                2:"⚠ Still drowsy. Stand up and stretch NOW.",
                3:"🚨 CRITICAL: Repeated sleeping. Stop session and rest."}
        
        # Only trigger hardware voice alert for Drowsy if in Study Mode
        if not STATE.get("is_driving_mode"):
            threading.Thread(target=laptop_actions.trigger_drowsy_actions, daemon=True).start()
        
        return {"alert":True,"tier":tier,"message":msgs[tier],"state":state,"streak":STATE["drowsy_streak"]}
    return {"alert":False,"recovered":False,"tier":0}


# ─────────────────────────────────────────────────────────────────────
#  MEDIAPIPE VISION
# ─────────────────────────────────────────────────────────────────────
FACE_MESH = None
MP_FACE_MESH = None
NET_PHONE    = None
COCO_NAMES   = []

def init_vision():
    global FACE_MESH, MP_FACE_MESH, NET_PHONE, COCO_NAMES
    if not MP_OK: return
    try:
        # ── YOLOv3-tiny for phone detection ──────────────────────
        yolo_cfg     = os.path.join(MODELS_DIR, "yolov3-tiny.cfg")
        yolo_weights = os.path.join(MODELS_DIR, "yolov3-tiny.weights")
        yolo_names   = os.path.join(MODELS_DIR, "coco.names")
        if CV_OK and os.path.exists(yolo_cfg) and os.path.exists(yolo_weights):
            NET_PHONE = cv2.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
            NET_PHONE.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            NET_PHONE.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            if os.path.exists(yolo_names):
                with open(yolo_names) as f:
                    COCO_NAMES = [l.strip() for l in f.readlines()]
            print("SUCCESS: YOLOv3-tiny loaded for mobile phone detection")
        else:
            print("WARN: YOLOv3-tiny not found - phone detection disabled")

        # ── MediaPipe FaceMesh in STATIC mode ───────────────────
        # static_image_mode=True: re-detects every frame. Slower but NEVER loses face.
        # tracking mode loses face then gives up until camera reset — BAD for our use.
        MP_FACE_MESH = mp.solutions.face_mesh
        FACE_MESH = MP_FACE_MESH.FaceMesh(
            static_image_mode=True,       # KEY FIX: no tracking state, detects every frame
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.30,  # lower = more detections at distance
        )
        print("SUCCESS: Mediapipe FaceMesh Vision ready (static mode)")
    except Exception as e:
        import traceback
        print(f"WARN: Mediapipe init failed: {e}\n{traceback.format_exc()}")


def get_ear(landmarks, eye_indices):
    """Eye Aspect Ratio (EAR). Below ~0.20 = closed."""
    try:
        pts = [(landmarks[i].x, landmarks[i].y) for i in eye_indices]
        v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
        v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
        h  = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
        return (v1 + v2) / (2.0 * h + 1e-6)
    except:
        return 0.3  # default open


def get_mouth_ratio(landmarks):
    """Mouth Aspect Ratio (MAR). Above ~0.45 = yawning."""
    try:
        top    = np.array([landmarks[13].x, landmarks[13].y])
        bottom = np.array([landmarks[14].x, landmarks[14].y])
        left   = np.array([landmarks[78].x, landmarks[78].y])
        right  = np.array([landmarks[308].x, landmarks[308].y])
        vert   = np.linalg.norm(top - bottom)
        horiz  = np.linalg.norm(left - right)
        return vert / (horiz + 1e-6)
    except:
        return 0.0


def get_head_pose(landmarks):
    """
    Simplified head-pose using nose & eye midpoint.
    yaw  > 0 = looking right, < 0 = left
    pitch > 0 = looking down,  < 0 = up
    Returns normalised values. abs(yaw)>0.35 = distracted.
    """
    try:
        nose  = np.array([landmarks[1].x, landmarks[1].y])
        le    = np.array([landmarks[33].x, landmarks[33].y])
        re    = np.array([landmarks[263].x, landmarks[263].y])
        mid   = (le + re) / 2.0
        eye_w = np.linalg.norm(re - le) + 1e-6
        yaw   = (nose[0] - mid[0]) / eye_w
        pitch = (nose[1] - mid[1]) / eye_w
        return float(yaw), float(pitch)
    except:
        return 0.0, 0.0


EYE_L = [362, 385, 387, 263, 373, 380]
EYE_R = [33,  160, 158, 133, 153, 144]

# EAR closed threshold — typical open ~0.25-0.35, closed ~0.10-0.18
EAR_CLOSED_THRESH = 0.20
# MAR yawn threshold
MAR_YAWN_THRESH   = 0.45
# Head yaw distraction threshold (fraction of eye-width)
YAW_DISTRACT_THRESH = 0.35


def _vision_alert_allowed(alert_type: str) -> bool:
    now  = time.time()
    last = VISION_ALERT_COOLDOWNS.get(alert_type, 0)
    if now - last < VISION_ALERT_COOLDOWN_SEC:
        return False
    VISION_ALERT_COOLDOWNS[alert_type] = now
    return True


def analyze_frame(frame_b64: str) -> dict:
    result = {
        "face_detected": False, "eyes_open": True, "phone_detected": False,
        "yawning": False, "distracted": False,
        "alert": None, "alert_message": "", "annotated_frame": None
    }
    if not MP_OK or FACE_MESH is None:
        return result
    try:
        # ── Decode frame ──────────────────────────────────────────
        img_data = base64.b64decode(frame_b64.split(",")[-1])
        img      = np.frombuffer(img_data, np.uint8)
        frame    = cv2.imdecode(img, cv2.IMREAD_COLOR)
        if frame is None:
            print("VISION: imdecode returned None — bad JPEG")
            return result

        h, w = frame.shape[:2]
        # Ensure at least 320px wide for MediaPipe
        if w < 320:
            scale = 320 / w
            frame = cv2.resize(frame, (320, int(h * scale)))
            h, w  = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        VISION_STATS["total_frames"] += 1

        # ── 1. MediaPipe FaceMesh ─────────────────────────────────
        face_res = FACE_MESH.process(rgb)

        if face_res.multi_face_landmarks:
            lm = face_res.multi_face_landmarks[0].landmark
            result["face_detected"] = True
            STATE["face_absent_frames"] = 0
            VISION_STATS["face_detected_frames"] += 1

            # Draw green dot overlay for eye & mouth landmarks
            for idx in EYE_L + EYE_R:
                cx, cy = int(lm[idx].x * w), int(lm[idx].y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 100), -1)
            for idx in [13, 14, 78, 308]:
                cx, cy = int(lm[idx].x * w), int(lm[idx].y * h)
                cv2.circle(frame, (cx, cy), 3, (100, 100, 255), -1)

            # ── Eyes closed ───────────────────────────────────────
            ear_l   = get_ear(lm, EYE_L)
            ear_r   = get_ear(lm, EYE_R)
            avg_ear = (ear_l + ear_r) / 2.0

            if avg_ear < EAR_CLOSED_THRESH:
                STATE["eyes_closed_frames"] += 1
                result["eyes_open"] = False
            else:
                STATE["eyes_closed_frames"] = max(0, STATE["eyes_closed_frames"] - 1)
                result["eyes_open"] = True
                VISION_STATS["eyes_open_frames"] += 1

            # ── Yawning ───────────────────────────────────────────
            mar = get_mouth_ratio(lm)
            if mar > MAR_YAWN_THRESH:
                STATE["yawning_frames"] += 1
                result["yawning"] = True
            else:
                STATE["yawning_frames"] = max(0, STATE["yawning_frames"] - 1)

            # ── Distraction (head-pose) ───────────────────────────
            yaw, pitch = get_head_pose(lm)
            if abs(yaw) > YAW_DISTRACT_THRESH or pitch > 0.6:
                STATE["distraction_frames"] += 1
                result["distracted"] = True
            else:
                STATE["distraction_frames"] = max(0, STATE["distraction_frames"] - 2)

            # ── Focus tracking ────────────────────────────────────
            if result["eyes_open"] and not result["distracted"]:
                VISION_STATS["focus_frames"] += 1

            # ── Alert logic ───────────────────────────────────────
            if STATE["eyes_closed_frames"] >= 20:
                if _vision_alert_allowed("eyes_closed"):
                    result.update({"alert": "eyes_closed",
                                   "alert_message": "Eyes closed! Stay awake."})
                    VISION_STATS["eyes_closed_events"] += 1
            elif STATE["yawning_frames"] >= 15:
                if _vision_alert_allowed("yawning"):
                    result.update({"alert": "yawning",
                                   "alert_message": "Yawning detected — take a breath!"})
                    VISION_STATS["yawning_events"] += 1
            elif STATE["distraction_frames"] >= 18:
                VISION_STATS["distraction_events"] += 1
                STATE["distraction_frames"] = 0
                # alert user face detected but looking away
                if _vision_alert_allowed("distracted"):
                    result.update({"alert": "distracted",
                                   "alert_message": "You seem distracted. Look at the screen."})

            # ── Head drop ─────────────────────────────────────────
            nose_y = lm[1].y
            if nose_y > 0.80:
                if _vision_alert_allowed("head_drop"):
                    result.update({"alert": "head_drop",
                                   "alert_message": "Head dropping! Wake up."})
                    VISION_STATS["head_drop_events"] += 1

            # ── Annotate frame ────────────────────────────────────
            eye_col = (0, 245, 100) if result["eyes_open"] else (0, 60, 255)
            eye_txt = f"EYES: {'OPEN' if result['eyes_open'] else 'CLOSED'}  EAR:{avg_ear:.2f}"
            cv2.putText(frame, eye_txt, (10, 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, eye_col, 2)

            info = f"MAR:{mar:.2f} YAW:{yaw:.2f} PTCH:{pitch:.2f}"
            cv2.putText(frame, info, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1)

            if result["yawning"]:
                cv2.putText(frame, "YAWNING", (10, 100), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 180, 255), 2)
            if result["distracted"]:
                cv2.putText(frame, "DISTRACTED", (10, 130), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 50, 255), 2)

        else:
            # No face found
            STATE["face_absent_frames"] += 1
            STATE["eyes_closed_frames"]  = 0
            STATE["yawning_frames"]       = 0
            STATE["distraction_frames"]   = 0
            cv2.putText(frame, "NO FACE DETECTED", (10, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 60, 255), 2)
            if STATE["face_absent_frames"] >= 40:
                if _vision_alert_allowed("face_absent"):
                    result.update({"alert": "face_absent",
                                   "alert_message": "No face detected — are you at your desk?"})
                    VISION_STATS["face_absent_events"] += 1

        # ── 2. YOLO phone detection ───────────────────────────────
        if NET_PHONE is not None and VISION_STATS["total_frames"] % 3 == 0:
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416),
                                         swapRB=True, crop=False)
            NET_PHONE.setInput(blob)
            outs = NET_PHONE.forward(NET_PHONE.getUnconnectedOutLayersNames())

            phone_found = False
            best_conf   = 0.0
            best_box    = None
            for out in outs:
                for det in out:
                    scores    = det[5:]
                    class_id  = int(np.argmax(scores))
                    confidence = float(scores[class_id])
                    # class 67 = cell phone in COCO
                    if class_id == 67 and confidence > 0.15:
                        phone_found = True
                        if confidence > best_conf:
                            best_conf = confidence
                            cx_n, cy_n, bw_n, bh_n = det[:4]
                            bx = int((cx_n - bw_n / 2) * w)
                            by = int((cy_n - bh_n / 2) * h)
                            bw2 = int(bw_n * w)
                            bh2 = int(bh_n * h)
                            best_box = (bx, by, bw2, bh2)

            if phone_found:
                STATE["phone_detected_frames"] += 1
                if best_box:
                    bx, by, bw2, bh2 = best_box
                    cv2.rectangle(frame, (bx, by), (bx + bw2, by + bh2), (0, 60, 255), 3)
                    cv2.putText(frame, f"PHONE {best_conf:.0%}", (bx, by - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 60, 255), 2)
            else:
                STATE["phone_detected_frames"] = max(0, STATE["phone_detected_frames"] - 1)

            if STATE["phone_detected_frames"] >= 2:
                result["phone_detected"] = True
                if _vision_alert_allowed("phone_detected"):
                    result.update({"alert": "phone_detected",
                                   "alert_message": "Phone detected! Stay focused."})
                    VISION_STATS["phone_events"] += 1

        # ── Encode annotated frame ────────────────────────────────
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        result["annotated_frame"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

        # Log vision alerts to DB
        if result.get("alert") and STATE.get("session_id"):
            db_insert_vision({
                "session_id": STATE["session_id"],
                "time": datetime.datetime.utcnow().isoformat(),
                "alert_type": result["alert"],
                "message": result.get("alert_message", "")
            })

    except Exception as e:
        import traceback
        print(f"VISION ERROR: {e}\n{traceback.format_exc()}")
    return result



# ─────────────────────────────────────────────────────────────────────
#  REPORT
# ─────────────────────────────────────────────────────────────────────
def generate_session_report(session_id: str) -> dict:
    logs = db_get_logs(session_id)
    if not logs: return {"error":"No data"}
    valid  = {"Focused","Relaxed","Drowsy","Sleeping"}
    states = [e["state"] for e in logs if e["state"] in valid]
    counts = Counter(states); total = len(states) or 1
    streak = max_streak = 0
    for e in logs:
        if e["state"]=="Focused": streak+=1; max_streak=max(max_streak,streak)
        else: streak=0
    fp,rp,dp,sp = [counts.get(s,0)/total for s in ["Focused","Relaxed","Drowsy","Sleeping"]]
    score = round(min(100,max(0,fp*100+rp*50-dp*80-sp*100)),1)
    avg_conf = np.mean([e.get("confidence",0) for e in logs if e["state"] in valid]) if states else 0
    try:
        t0=datetime.datetime.fromisoformat(logs[0]["timestamp"]); t1=datetime.datetime.fromisoformat(logs[-1]["timestamp"])
        ds=int((t1-t0).total_seconds()); dur=f"{ds//60}m {ds%60}s"
    except: dur="—"

    # Vision AI behavior summary
    total_v = VISION_STATS["total_frames"] or 1
    face_v = VISION_STATS["face_detected_frames"]
    vision_summary = {
        "vision_total_frames": VISION_STATS["total_frames"],
        "vision_face_detected_pct": round(face_v / total_v * 100, 1),
        "vision_focus_pct": round(VISION_STATS["focus_frames"] / total_v * 100, 1) if total_v > 1 else 0,
        "vision_eyes_open_pct": round(VISION_STATS["eyes_open_frames"] / max(face_v, 1) * 100, 1),
        "vision_eyes_closed_events": VISION_STATS["eyes_closed_events"],
        "vision_yawning_events": VISION_STATS["yawning_events"],
        "vision_distraction_events": VISION_STATS["distraction_events"],
        "vision_phone_events": VISION_STATS["phone_events"],
        "vision_face_absent_events": VISION_STATS["face_absent_events"],
        "vision_head_drop_events": VISION_STATS["head_drop_events"],
    }

    # Generate behavior text
    behavior_parts = []
    if vision_summary["vision_focus_pct"] >= 70:
        behavior_parts.append("User was highly focused throughout the session.")
    elif vision_summary["vision_focus_pct"] >= 40:
        behavior_parts.append("User showed moderate focus with some distractions.")
    else:
        behavior_parts.append("User was frequently distracted or disengaged.")
    if VISION_STATS["eyes_closed_events"] > 0:
        behavior_parts.append(f"{VISION_STATS['eyes_closed_events']} eye-closure event(s) detected — possible drowsiness.")
    if VISION_STATS["distraction_events"] > 0:
        behavior_parts.append(f"{VISION_STATS['distraction_events']} distraction episode(s) — user looked away from screen.")
    if VISION_STATS["phone_events"] > 0:
        behavior_parts.append(f"{VISION_STATS['phone_events']} phone usage event(s) detected.")
    if VISION_STATS["yawning_events"] > 0:
        behavior_parts.append(f"{VISION_STATS['yawning_events']} yawning episode(s) — fatigue indicator.")
    vision_summary["behavior_text"] = " ".join(behavior_parts) if behavior_parts else "No vision data collected."

    return {"session_id":session_id,"duration":dur,
            "total_cycles":max((e.get("cycle",0) for e in logs),default=0),
            "focus_pct":round(fp*100,1),"relaxed_pct":round(rp*100,1),
            "drowsy_pct":round(dp*100,1),"sleeping_pct":round(sp*100,1),
            "cognitive_score":score, "safety_score":score, "max_focus_streak":max_streak,
            "avg_confidence":round(float(avg_conf)*100,1),"total_events":len(logs),
            "recommendation":("Excellent!" if score>=80 else "Good. Try Pomodoro technique." if score>=60
                              else "High drowsiness. Ensure adequate sleep."),
            **vision_summary}


# ─────────────────────────────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────────────────────────────
app = FastAPI(title="NeuroWatch API", version="2.1")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

if os.path.isdir(FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui/landing.html")

@app.on_event("startup")
async def startup():
    load_or_train_model()
    init_vision()
    print("NeuroWatch API v2.1  ->  http://localhost:8000")

class MonitorToggle(BaseModel):
    enabled: bool
    mode: Optional[str] = "study" # "study" or "driving"

class GoalsUpdate(BaseModel):   goals: str
class AlertDismiss(BaseModel):  woke_up: bool
class FrameData(BaseModel):     frame: str
class AlertThreshold(BaseModel):threshold: int
class DrivingToggle(BaseModel): enabled: bool

@app.get("/")
def root():
    # Redirect to the selection portal
    return RedirectResponse(url="/ui/landing.html")

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":MODEL["mlp"] is not None,"model_accuracy":MODEL["accuracy"],
            "mne_available":MNE_OK,"opencv_available":CV_OK,"mongodb_connected":MONGO_OK,
            "monitoring":STATE["monitoring"]}

@app.post("/monitoring/toggle")
def toggle_monitoring(body: MonitorToggle):
    """Universal toggle for NeuroWatch/NeuroCar monitoring."""
    STATE["monitoring"] = body.enabled
    if body.enabled:
        if STATE["session_id"] is None:
            sid = f"ses_{int(time.time())}"
            is_driving = (body.mode == "driving")
            STATE.update({
                "session_id": sid,
                "session_start": datetime.datetime.utcnow().isoformat(),
                "cycle": 0,
                "is_driving_mode": is_driving
            })
            db_insert_session({"session_id":sid,"start_time":STATE["session_start"],"status":"active", "mode": body.mode})
            print(f"SESSION STARTED: id={sid} mode={body.mode} is_driving_mode={is_driving}")
            return {"ok":True, "session_id":sid, "mode": body.mode}
    else:
        # ── SESSION END CLEANUP ──
        print(f"SESSION ENDED: id={STATE['session_id']}")
        STATE.update({
            "monitoring": False,
            "session_id": None,
            "session_start": None,
            "goals": "",
            "cycle": 0,
            "drowsy_streak": 0,
            "sleeping_streak": 0,
            "focus_streak": 0,
            "relaxed_active": False,
            "frp_triggered": False,
            "alert_active": False,
            "alert_ignored_count": 0,
            "was_sleeping": False
        })
        # Reset Vision Stats for next session
        global VISION_STATS
        VISION_STATS = {
            "total_frames": 0, "face_detected_frames": 0, "eyes_open_frames": 0,
            "eyes_closed_events": 0, "yawning_events": 0, "distraction_events": 0,
            "phone_events": 0, "face_absent_events": 0, "head_drop_events": 0,
            "focus_frames": 0,
        }
        return {"ok":True, "message":"Session ended and streaks reset."}
    return {"ok":True}

@app.delete("/session/reset")
def hard_reset_session():
    """Manual endpoint to hard-reset the entire backend state."""
    STATE.update({
        "monitoring": False, "last_state": "Awaiting Data", "last_confidence": 0.0,
        "lock_until": 0.0, "cycle": 0, "drowsy_streak": 0, "alert_active": False,
        "alert_ignored_count": 0, "last_eeg_alert_time": 0.0,
        "session_id": None, "session_start": None, "goals": "",
        "focus_streak": 0, "max_focus_streak_run": 0, "sleeping_streak": 0,
        "frp_triggered": False, "is_driving_mode": False, "was_sleeping": False
    })
    print("HARD RESET: System state has been cleared.")
    return {"ok": True, "message": "System state hard-reset successfully."}

@app.post("/analyze")
def analyze(files: List[UploadFile] = File(...)):
    """Synchronous CPU-bound EEG analysis — runs in FastAPI thread pool."""
    if not STATE["monitoring"]:
        raise HTTPException(400,"Monitoring not active.")
    if not 1 <= len(files) <= 5:
        raise HTTPException(400,"Upload 1–5 EDF files.")

    now = time.time()
    if now < STATE["lock_until"]:
        remain = math.ceil(STATE["lock_until"]-now)
        return JSONResponse({"locked":True,"remain":remain,"message":f"Stability lock — {remain}s remaining."})

    per_file = []
    states,confs = [],[]

    for f in files:
        raw = f.file.read() # Blocking read in thread pool
        feats = extract_features_from_edf_bytes(raw)
        label,conf,bands = predict_interval(feats)
        per_file.append({"filename":f.filename,"state":label,"confidence":round(conf,3),
                         "band_means":bands,"segments":len(feats)})
        if label not in {"Artifact/Noise","Transition","Invalid Signal"}:
            states.append(label); confs.append(conf)

    if not states:
        return JSONResponse({"locked":False,"batch_rejected":True,"per_file":per_file,
                             "message":"No valid signals — check EDF files.",
                             "debug":[{"file":r["filename"],"state":r["state"],"segments":r["segments"]} for r in per_file]})

    final_state = Counter(states).most_common(1)[0][0]
    final_conf  = float(np.mean(confs))
    br = [r["band_means"] for r in per_file if r["band_means"]]
    avg_bands = {k:round(float(np.mean([b[k] for b in br])),4) for k in ["alpha","beta","theta","delta"]} if br else {}

    # Driving mode uses 15s lock, Study mode uses 25s
    lock_duration = 15 if STATE["is_driving_mode"] else 25
    
    STATE.update({"last_state":final_state,"last_confidence":final_conf,
                  "lock_until":now+lock_duration, "band_means":avg_bands})
    
    # Emergency Stop logic
    if STATE["is_driving_mode"] and final_state == "Sleeping":
        STATE["car_status"] = "ESTOP"
    STATE["cycle"] += 1

    alert_info = evaluate_alert(final_state)
    db_insert_log({"session_id":STATE["session_id"],"timestamp":datetime.datetime.utcnow().isoformat(),
                   "state":final_state,"confidence":round(final_conf,4),"cycle":STATE["cycle"],
                   "band_means":avg_bands,"alert_fired":alert_info.get("alert",False)})

    return {"locked":False,"batch_rejected":False,"final_state":final_state,
            "confidence":round(final_conf,3),"cycle":STATE["cycle"],"band_means":avg_bands,
            "per_file":per_file,"alert":alert_info,"lock_until":STATE["lock_until"]}

@app.get("/state")
def get_state():
    now = time.time()
    remain = max(0,math.ceil(STATE["lock_until"]-now))
    keys = ["monitoring","last_state","last_confidence","cycle",
            "band_means","alert_active","drowsy_streak","vision_alert",
            "session_id","session_start","focus_streak","max_focus_streak_run",
            "sleeping_streak","frp_number","frp_threshold","frp_triggered"]
    return {**{k:STATE[k] for k in set(keys).intersection(STATE.keys())},
            "locked":remain>0,"lock_remain":remain,"lock_progress":round((30-remain)/30,3) if remain>0 else 1.0,
            "model_accuracy":MODEL["accuracy"],"next_batch_in":remain}

@app.post("/alert/dismiss")
def dismiss_alert(body: AlertDismiss):
    if body.woke_up:
        STATE.update({"alert_active":False,"drowsy_streak":0,"alert_ignored_count":0,"vision_alert":None})
        return {"ok":True,"message":"Alert dismissed. Stay focused!"}
    STATE["alert_ignored_count"] += 1; STATE["alert_active"] = False
    return {"ok":True,"escalated":True}

@app.post("/alert/threshold")
def set_threshold(body: AlertThreshold):
    global DROWSY_THRESHOLD
    DROWSY_THRESHOLD = max(1,min(5,body.threshold))
    return {"ok":True,"threshold":DROWSY_THRESHOLD}

class FRPConfig(BaseModel):
    phone: str
    threshold: int

@app.post("/frp/config")
def update_frp(body: FRPConfig):
    STATE["frp_number"] = body.phone
    STATE["frp_threshold"] = max(1, body.threshold)
    return {"ok": True, "message": "FRP Configuration Updated"}

@app.post("/actions/sleep")
def take_sleep_action():
    laptop_actions.trigger_sleep_actions()
    return {"ok": True, "message": "Sleep actions triggered: mute, dim to 20%, pause (no lock)"}

@app.post("/actions/drowsy")
def take_drowsy_action():
    threading.Thread(target=laptop_actions.trigger_drowsy_actions, daemon=True).start()
    return {"ok": True, "message": "Drowsy actions triggered: voice warning"}

@app.post("/actions/focused")
def take_focused_action():
    threading.Thread(target=laptop_actions.trigger_focused_actions, daemon=True).start()
    return {"ok": True, "message": "Focus actions triggered: environment optimized"}

@app.post("/actions/test_frp")
def test_frp_action():
    # Directly invoke the FRP routine to test whatsapp sending
    laptop_actions.engage_frp(STATE["frp_number"])
    return {"ok": True, "message": "Test rescue protocol initiated. A browser tab will open momentarily to send the WhatsApp message."}

@app.post("/actions/relaxed")
def take_relaxed_action():
    """Trigger OS-level relaxed actions (TTS)."""
    threading.Thread(target=laptop_actions.trigger_relaxed_actions, daemon=True).start()
    return {"ok": True, "message": "Relaxed mode: OS-level audio triggered"}

@app.post("/vision/analyze")
def vision_analyze(body: FrameData):
    result = analyze_frame(body.frame)
    if result.get("alert") and STATE.get("session_id"):
        db_insert_log({"session_id":STATE["session_id"],"timestamp":datetime.datetime.utcnow().isoformat(),
                       "state":f"VISION:{result['alert']}","confidence":1.0,"cycle":STATE["cycle"]})
    return {"face_detected":result["face_detected"],"eyes_open":result["eyes_open"],
            "phone_detected":result["phone_detected"],"yawning":result.get("yawning",False),
            "distracted":result.get("distracted",False),"alert":result.get("alert"),
            "alert_message":result.get("alert_message",""),"annotated_frame":result.get("annotated_frame"),
            "eyes_closed_frames":STATE["eyes_closed_frames"],"face_absent_frames":STATE["face_absent_frames"],
            "yawning_frames":STATE["yawning_frames"],"distraction_frames":STATE["distraction_frames"]}

@app.get("/vision/stats")
def vision_stats():
    total = VISION_STATS["total_frames"] or 1
    face = VISION_STATS["face_detected_frames"]
    focus = VISION_STATS["focus_frames"]
    return {
        "total_frames": VISION_STATS["total_frames"],
        "face_detected_pct": round(face / total * 100, 1),
        "focus_pct": round(focus / total * 100, 1) if total > 1 else 0,
        "eyes_open_pct": round(VISION_STATS["eyes_open_frames"] / max(face, 1) * 100, 1),
        "eyes_closed_events": VISION_STATS["eyes_closed_events"],
        "yawning_events": VISION_STATS["yawning_events"],
        "distraction_events": VISION_STATS["distraction_events"],
        "phone_events": VISION_STATS["phone_events"],
        "face_absent_events": VISION_STATS["face_absent_events"],
        "head_drop_events": VISION_STATS["head_drop_events"],
    }

@app.get("/vision/behavior")
def vision_behavior():
    """Return a text summary of the user's vision-based behavior."""
    total = VISION_STATS["total_frames"] or 1
    face = VISION_STATS["face_detected_frames"]
    focus_pct = round(VISION_STATS["focus_frames"] / total * 100, 1) if total > 1 else 0
    eyes_open_pct = round(VISION_STATS["eyes_open_frames"] / max(face, 1) * 100, 1)

    parts = []
    if focus_pct >= 70:
        parts.append(f"Highly focused ({focus_pct}% focus rate).")
    elif focus_pct >= 40:
        parts.append(f"Moderately focused ({focus_pct}% focus rate).")
    else:
        parts.append(f"Frequently distracted ({focus_pct}% focus rate).")
    parts.append(f"Eyes open {eyes_open_pct}% of the time when face was visible.")
    if VISION_STATS["eyes_closed_events"] > 0:
        parts.append(f"{VISION_STATS['eyes_closed_events']} prolonged eye-closure event(s).")
    if VISION_STATS["distraction_events"] > 0:
        parts.append(f"{VISION_STATS['distraction_events']} distraction episode(s).")
    if VISION_STATS["phone_events"] > 0:
        parts.append(f"{VISION_STATS['phone_events']} phone usage event(s).")
    if VISION_STATS["yawning_events"] > 0:
        parts.append(f"{VISION_STATS['yawning_events']} yawning episode(s).")
    return {"behavior_summary": " ".join(parts), "focus_pct": focus_pct, "eyes_open_pct": eyes_open_pct}

@app.post("/goals")
def update_goals(body: GoalsUpdate):
    STATE["goals"] = body.goals
    if MONGO_OK and STATE["session_id"]:
        SESSIONS_COL.update_one({"session_id":STATE["session_id"]},{"$set":{"goals":body.goals}})
    return {"ok":True}

@app.get("/report/current")
def current_report():
    return generate_session_report(STATE["session_id"]) if STATE["session_id"] else {"error":"No active session"}

@app.get("/report/{session_id}")
def get_report(session_id: str):
    return generate_session_report(session_id)

@app.get("/sessions")
def list_sessions():
    return {"sessions":db_get_all_sessions()}

@app.get("/logs/{session_id}")
def get_logs(session_id: str):
    return {"logs":db_get_logs(session_id)}

@app.delete("/session/reset")
def reset_session():
    STATE.update({"last_state":"Awaiting Data","last_confidence":0.0,"lock_until":0.0,"cycle":0,
                  "drowsy_streak":0,"alert_active":False,"alert_ignored_count":0,"session_id":None,
                  "session_start":None,"band_means":{"alpha":0.0,"beta":0.0,"theta":0.0,"delta":0.0},
                  "eyes_closed_frames":0,"phone_detected_frames":0,"face_absent_frames":0,"vision_alert":None})
    return {"ok":True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
