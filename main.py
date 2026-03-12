"""
rPPG Live Heart Rate — FastAPI WebSocket Backend
=================================================
Browser sends base64 frames → server processes → returns BPM + waveform
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import base64
import json
import time
from collections import deque
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.linalg import eigh

try:
    import mediapipe as mp
    HAS_MP = True
except ImportError:
    HAS_MP = False

try:
    from PyEMD import EMD
    HAS_EMD = True
except ImportError:
    HAS_EMD = False

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
BUFFER_SEC     = 30
TARGET_FPS     = 30
BPM_LOW        = 55
BPM_HIGH       = 140
WINDOW_SEC     = 15
UPDATE_EVERY   = 2.0
MOTION_THRESH  = 8.0
BPM_SMOOTH_N   = 10
MAX_BPM_JUMP   = 8
COVER_DROP_PCT = 0.30

REGIONS = {
    "Glabella": [108, 151, 337, 336, 285, 8, 55, 107],
    "cheek1":   [349, 348, 347, 346, 345, 352, 280, 266, 371, 329],
    "cheek2":   [116, 117, 118, 119, 120, 100, 142, 36, 50, 123],
}

# ══════════════════════════════════════════════════════════════════════════════
#  SIGNAL PROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def normalize(sig):
    std = sig.std()
    return (sig - sig.mean()) / std if std > 1e-8 else sig - sig.mean()

def detrend(sig):
    t = np.arange(len(sig))
    p = np.polyfit(t, sig, 1)
    return sig - np.polyval(p, t)

def bandpass(sig, fps):
    if len(sig) < 15: return sig
    nyq  = fps / 2.0
    low  = np.clip(BPM_LOW  / 60.0 / nyq, 1e-4, 0.99)
    high = np.clip(BPM_HIGH / 60.0 / nyq, 1e-4, 0.99)
    if low >= high: return sig
    b, a = butter(4, [low, high], btype='band')
    return filtfilt(b, a, sig)

def chrom(rgb_n):
    R, G, B = rgb_n[:,0], rgb_n[:,1], rgb_n[:,2]
    X = 3*R - 2*G
    Y = 1.5*R + G - 1.5*B
    sx = X.std() if X.std() > 1e-8 else 1.0
    sy = Y.std() if Y.std() > 1e-8 else 1.0
    return X - (sx / sy) * Y

def pos(rgb_n):
    mean = rgb_n.mean(axis=0)
    mean[mean == 0] = 1e-8
    Cn   = rgb_n / mean
    S1   = Cn[:,0] - Cn[:,1]
    S2   = Cn[:,0] + Cn[:,1] - 2*Cn[:,2]
    std1 = S1.std() if S1.std() > 1e-8 else 1.0
    std2 = S2.std() if S2.std() > 1e-8 else 1.0
    return S1 + (std1/std2)*S2

def ica(rgb_n):
    X = rgb_n - rgb_n.mean(axis=0)
    _, vecs = eigh(np.cov(X.T))
    return (X @ vecs)[:, 1]

def compute_snr(sig, fps):
    if len(sig) < 8: return -np.inf
    fv    = np.abs(np.fft.rfft(sig))**2
    freqs = np.fft.rfftfreq(len(sig), d=1.0/fps)
    mask  = (freqs >= BPM_LOW/60.0) & (freqs <= BPM_HIGH/60.0)
    if not mask.any() or mask.all(): return -np.inf
    sp = fv[mask].sum(); noise = fv[~mask].sum()
    return float(sp/noise) if noise > 1e-12 else np.inf

def select_best(candidates, fps):
    snrs = {k: compute_snr(v, fps) for k, v in candidates.items()}
    best = max(snrs, key=snrs.get)
    return best, candidates[best], snrs

def bpm_from_welch(sig, fps):
    nperseg    = min(len(sig), int(fps*8))
    freqs, psd = welch(sig, fps, nperseg=nperseg)
    mask       = (freqs >= BPM_LOW/60.0) & (freqs <= BPM_HIGH/60.0)
    if not mask.any(): return None
    peak_freq  = freqs[mask][np.argmax(psd[mask])]
    bpm        = peak_freq * 60.0
    half_freq  = peak_freq / 2.0
    if half_freq * 60.0 >= BPM_LOW:
        hm = np.abs(freqs-half_freq) < 0.04
        pm = np.abs(freqs-peak_freq) < 0.04
        if hm.any() and pm.any():
            if psd[hm].max() > 0.25 * psd[pm].max():
                bpm = half_freq * 60.0
    return float(bpm)

def bpm_from_peaks(sig, fps):
    min_d      = max(int(fps*60.0/BPM_HIGH), 1)
    prominence = 0.15*(sig.max()-sig.min())
    peaks, _   = find_peaks(sig, distance=min_d, prominence=prominence)
    if len(peaks) < 3: return None
    ibi = np.median(np.diff(peaks)/fps)
    return float(60.0/ibi) if ibi > 0 else None

def estimate_bpm(sig, fps):
    fft_bpm   = bpm_from_welch(sig, fps)
    peaks_bpm = bpm_from_peaks(sig, fps)
    valid     = [b for b in [fft_bpm, peaks_bpm] if b and BPM_LOW <= b <= BPM_HIGH]
    if not valid: return None
    if len(valid) == 2:
        if abs(valid[0]-valid[1]) < 8: return float(np.mean(valid))
        return peaks_bpm if peaks_bpm else fft_bpm
    return valid[0]

# ══════════════════════════════════════════════════════════════════════════════
#  PER-CLIENT SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
class RPPGSession:
    def __init__(self):
        max_buf          = int(TARGET_FPS * BUFFER_SEC)
        win_buf          = int(TARGET_FPS * WINDOW_SEC)
        self.max_buf     = max_buf
        self.win_buf     = win_buf
        self.rgb_bufs    = {k: deque(maxlen=max_buf) for k in REGIONS}
        self.time_buf    = deque(maxlen=max_buf)
        self.baselines   = {k: deque(maxlen=90) for k in REGIONS}
        self.bpm_history = deque(maxlen=BPM_SMOOTH_N)
        self.wave_buf    = deque(maxlen=200)
        self.fps_est     = float(TARGET_FPS)
        self.last_update = 0.0
        self.prev_gray   = None
        self.bpm         = None
        self.best_algo   = "--"
        self.snr_vals    = {}

        if HAS_MP:
            mp_fm          = mp.solutions.face_mesh
            self.face_mesh = mp_fm.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.face_mesh = None

    def reset_buffers(self):
        self.bpm_history.clear()
        self.wave_buf.clear()
        self.time_buf.clear()
        for b in self.rgb_bufs.values(): b.clear()

    def landmarks_to_px(self, lm_list, w, h):
        return np.array([
            [int(min(max(p.x*w, 0), w-1)),
             int(min(max(p.y*h, 0), h-1))]
            for p in lm_list
        ], dtype=np.int32)

    def extract_rois(self, frame, pts):
        h, w        = frame.shape[:2]
        result      = {}
        any_covered = False
        for name, idxs in REGIONS.items():
            valid = [i for i in idxs if 0 <= i < len(pts)]
            if len(valid) < 3: continue
            poly = pts[np.array(valid)]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            ys, xs = np.where(mask == 255)
            if len(xs) == 0: continue
            b_ch = frame[ys, xs, 0].astype(float)
            g_ch = frame[ys, xs, 1].astype(float)
            r_ch = frame[ys, xs, 2].astype(float)
            brightness = (r_ch + g_ch + b_ch) / 3.0
            covered = False
            if len(self.baselines[name]) >= 10:
                base = float(np.mean(list(self.baselines[name])))
                if base > 0:
                    drop = (base - brightness.mean()) / base
                    covered = drop > COVER_DROP_PCT
            if not covered:
                self.baselines[name].append(brightness.mean())
            if covered:
                any_covered = True
            result[name] = {
                "rgb": (float(r_ch.mean()), float(g_ch.mean()), float(b_ch.mean())),
                "covered": covered
            }
        return result, any_covered

    def process_frame(self, frame):
        """Process one frame, return dict with results."""
        if self.face_mesh is None:
            return {"status": "error", "message": "MediaPipe not available"}

        now    = time.time()
        H, W   = frame.shape[:2]
        rgb_in = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = self.face_mesh.process(rgb_in)

        if not result.multi_face_landmarks:
            self.reset_buffers()
            for b in self.baselines.values(): b.clear()
            self.bpm      = None
            self.best_algo = "--"
            self.snr_vals  = {}
            return {"status": "no_face"}

        landmarks  = result.multi_face_landmarks[0].landmark
        pts        = self.landmarks_to_px(landmarks, W, H)
        roi_data, any_covered = self.extract_rois(frame, pts)

        if any_covered:
            self.reset_buffers()
            self.bpm = None
            return {"status": "covered"}

        # Motion check
        motion = False
        if self.prev_gray is not None:
            diff   = np.abs(gray.astype(np.float32) - self.prev_gray.astype(np.float32))
            motion = float(diff.mean()) > MOTION_THRESH
        self.prev_gray = gray.copy()

        if not motion:
            for name, data in roi_data.items():
                self.rgb_bufs[name].append(data["rgb"])
            self.time_buf.append(now)
            if len(self.time_buf) > 10:
                el = self.time_buf[-1] - self.time_buf[-10]
                if el > 0: self.fps_est = 9.0 / el

        n    = len(self.time_buf)
        need = max(int(self.fps_est * 10), 60)

        if (now - self.last_update) >= UPDATE_EVERY and n >= need:
            self.last_update = now
            win = min(self.win_buf, n)
            R = G = B = np.zeros(win)
            cnt = 0
            for buf in self.rgb_bufs.values():
                if len(buf) >= win:
                    arr  = np.array(list(buf)[-win:])
                    R   += arr[:,0]; G += arr[:,1]; B += arr[:,2]
                    cnt += 1
            if cnt > 0:
                R /= cnt; G /= cnt; B /= cnt
                rgb_n = np.stack([detrend(normalize(R)),
                                  detrend(normalize(G)),
                                  detrend(normalize(B))], axis=1)
                cands = {
                    "CHROM": bandpass(chrom(rgb_n), self.fps_est),
                    "POS"  : bandpass(pos(rgb_n),   self.fps_est),
                    "ICA"  : bandpass(ica(rgb_n),   self.fps_est),
                }
                self.best_algo, best_sig, self.snr_vals = select_best(cands, self.fps_est)
                final = bandpass(best_sig, self.fps_est)
                self.wave_buf.clear()
                for v in final[-200:]: self.wave_buf.append(float(v))
                bpm = estimate_bpm(final, self.fps_est)
                if bpm:
                    if len(self.bpm_history) == 0 or \
                       abs(bpm - np.mean(self.bpm_history)) < MAX_BPM_JUMP:
                        self.bpm_history.append(bpm)
                    self.bpm = float(np.mean(self.bpm_history))

        return {
            "status"    : "ok",
            "motion"    : motion,
            "bpm"       : round(self.bpm, 1) if self.bpm else None,
            "best_algo" : self.best_algo,
            "snr_vals"  : {k: round(v, 2) for k, v in self.snr_vals.items()},
            "wave"      : list(self.wave_buf)[-100:],
            "buffer_pct": min(int(n / need * 100), 100),
            "fps"       : round(self.fps_est, 1),
        }

    def close(self):
        if self.face_mesh:
            self.face_mesh.close()

# ══════════════════════════════════════════════════════════════════════════════
#  FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="rPPG Heart Rate Monitor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    with open("templates/index.html") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session = RPPGSession()
    print("Client connected")
    try:
        while True:
            data = await websocket.receive_text()
            msg  = json.loads(data)

            if msg.get("type") != "frame":
                continue

            # Decode base64 frame
            img_data = base64.b64decode(msg["frame"].split(",")[1])
            nparr    = np.frombuffer(img_data, np.uint8)
            frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            result = session.process_frame(frame)
            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        session.close()
