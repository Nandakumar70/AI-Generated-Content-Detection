import asyncio
import base64
from collections import deque
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

try:
    from scipy.signal import butter, detrend as scipy_detrend, filtfilt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from Backend.image_detector import MODEL_PATH, device, hf_detector, local_model, transform

router = APIRouter()

# Ensure local_model is in eval mode even if clip_model.pt was absent at import time
local_model.eval()
HAS_TRAINED_CLIP = os.path.exists(MODEL_PATH)

# Lazy zero-shot CLIP fallback when clip_model.pt is not present ("Zero Training Needed")
_zeroshot_clip_lock = asyncio.Lock()
_zeroshot_clip_model = None
_zeroshot_clip_processor = None
_zeroshot_clip_failed = False

# MediaPipe Face Mesh landmark indices (468-point topology)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
FOREHEAD_IDX = [109, 10, 338, 297, 336, 9, 107, 67]
LEFT_CHEEK_IDX = [50, 101, 36, 205, 187, 123]
RIGHT_CHEEK_IDX = [280, 330, 266, 425, 411, 352]
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

CHALLENGE_PHASE_STYLES = {
    "baseline": {"hex": "#0f172a", "label": "Calibrating Baseline", "duration_ms": 650},
    "red": {"hex": "#ff1744", "label": "Red Spectrum Flash", "duration_ms": 800},
    "blue": {"hex": "#1d4ed8", "label": "Blue Spectrum Flash", "duration_ms": 800},
    "green": {"hex": "#00e676", "label": "Green Spectrum Flash", "duration_ms": 800},
}


def _create_face_mesh():
    """Creates a MediaPipe FaceMesh instance with compatibility check."""
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        raise RuntimeError(
            "mediapipe.solutions.face_mesh is unavailable. Install mediapipe>=0.10.14,<0.10.30."
        )
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


async def _get_zeroshot_clip():
    """Loads openai/clip-vit-base-patch32 for zero-shot deepfake detection when fine-tuned weights are absent."""
    global _zeroshot_clip_model, _zeroshot_clip_processor, _zeroshot_clip_failed
    if _zeroshot_clip_model is not None:
        return _zeroshot_clip_model, _zeroshot_clip_processor
    if _zeroshot_clip_failed:
        return None, None

    async with _zeroshot_clip_lock:
        if _zeroshot_clip_model is not None:
            return _zeroshot_clip_model, _zeroshot_clip_processor
        if _zeroshot_clip_failed:
            return None, None

        def _load():
            from transformers import CLIPModel, CLIPProcessor

            proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            mdl = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32"
            ).to(device)
            mdl.eval()
            return mdl, proc

        try:
            _zeroshot_clip_model, _zeroshot_clip_processor = await asyncio.to_thread(_load)
        except Exception:
            _zeroshot_clip_failed = True
            return None, None

    return _zeroshot_clip_model, _zeroshot_clip_processor


def _run_clip_sync(
    face_rgb: np.ndarray,
    zeroshot_model=None,
    zeroshot_processor=None,
) -> Tuple[float, str]:
    """Runs CLIP deepfake inference on a cropped RGB face array."""
    pil_face = Image.fromarray(face_rgb)

    if HAS_TRAINED_CLIP:
        input_tensor = transform(pil_face).unsqueeze(0).to(device)
        with torch.no_grad():
            ai_prob = 1.0 - torch.sigmoid(local_model(input_tensor)).item()
        return float(np.clip(ai_prob, 0.01, 0.99)), "clip-vit-base-patch32 (fine-tuned)"

    if zeroshot_model is not None and zeroshot_processor is not None:
        prompts = [
            "a real natural webcam photo of a human face",
            "an AI generated deepfake face swap or synthetic digital face",
        ]
        inputs = zeroshot_processor(
            text=prompts,
            images=pil_face,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = zeroshot_model(**inputs).logits_per_image
            probs = logits.softmax(dim=-1)[0]
            ai_prob = float(probs[1].item())
        return float(np.clip(ai_prob, 0.02, 0.98)), "clip-vit-base-patch32 (zero-shot)"

    # Fallback to loaded ViT detector from image_detector if zero-shot CLIP couldn't load
    hf_res = hf_detector(pil_face)
    ai_prob = 0.50
    for res in hf_res:
        lbl = res["label"].lower()
        if lbl in ["artificial", "ai", "fake"]:
            ai_prob = float(res["score"])
            break
        if lbl in ["human", "real"]:
            ai_prob = 1.0 - float(res["score"])
            break
    return float(np.clip(ai_prob, 0.02, 0.98)), "vit-fallback"


def _compute_ear(landmarks, indices: List[int], width: int, height: int) -> float:
    """Computes Eye Aspect Ratio (EAR) from 6 MediaPipe eye landmarks."""
    pts = np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in indices],
        dtype=np.float32,
    )
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


def _extract_skin_roi_rgb(
    rgb_frame: np.ndarray,
    landmarks,
    width: int,
    height: int,
) -> Tuple[Optional[Tuple[float, float, float]], Dict[str, float]]:
    """Extracts mean RGB across forehead and cheek polygons plus face bounding box."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for region_indices in (FOREHEAD_IDX, LEFT_CHEEK_IDX, RIGHT_CHEEK_IDX):
        pts = np.array(
            [
                [
                    int(np.clip(landmarks[i].x * width, 0, width - 1)),
                    int(np.clip(landmarks[i].y * height, 0, height - 1)),
                ]
                for i in region_indices
            ],
            dtype=np.int32,
        )
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(mask, hull, 255)

    skin_pixels = rgb_frame[mask > 0]
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    bbox = {
        "x1": float(np.clip(min(xs), 0.0, 1.0)),
        "y1": float(np.clip(min(ys), 0.0, 1.0)),
        "x2": float(np.clip(max(xs), 0.0, 1.0)),
        "y2": float(np.clip(max(ys), 0.0, 1.0)),
    }

    if len(skin_pixels) < 25:
        return None, bbox

    mean_rgb = skin_pixels.mean(axis=0)
    return (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])), bbox


def _extract_hud_landmarks(landmarks) -> Dict[str, List[List[float]]]:
    """Returns compact normalized landmark polygons for the live AR face HUD."""
    def _pts(indices: List[int]) -> List[List[float]]:
        return [
            [round(float(landmarks[i].x), 4), round(float(landmarks[i].y), 4)]
            for i in indices
        ]

    return {
        "face_oval": _pts(FACE_OVAL_IDX[::2]),
        "forehead": _pts(FOREHEAD_IDX),
        "left_cheek": _pts(LEFT_CHEEK_IDX),
        "right_cheek": _pts(RIGHT_CHEEK_IDX),
        "left_eye": _pts(LEFT_EYE_IDX),
        "right_eye": _pts(RIGHT_EYE_IDX),
        "nose_tip": [round(float(landmarks[1].x), 4), round(float(landmarks[1].y), 4)],
    }


def _crop_face_with_padding(
    rgb_frame: np.ndarray, bbox: Dict[str, float], pad: float = 0.22
) -> np.ndarray:
    """Crops the detected face region with padding for CLIP inspection."""
    h, w, _ = rgb_frame.shape
    bw = bbox["x2"] - bbox["x1"]
    bh = bbox["y2"] - bbox["y1"]
    x1 = max(0, int((bbox["x1"] - bw * pad) * w))
    y1 = max(0, int((bbox["y1"] - bh * pad) * h))
    x2 = min(w, int((bbox["x2"] + bw * pad) * w))
    y2 = min(h, int((bbox["y2"] + bh * pad) * h))
    if x2 <= x1 + 10 or y2 <= y1 + 10:
        return rgb_frame
    return rgb_frame[y1:y2, x1:x2]


def _compute_rppg_metrics(samples: List[Tuple[float, float]]) -> Dict[str, Any]:
    """Computes green-channel rPPG FFT heart rate and biological pulse SNR over a 5s+ buffer."""
    if len(samples) < 2:
        return {
            "ready": False,
            "buffer_seconds": 0.0,
            "bpm": None,
            "snr_db": 0.0,
            "spectral_purity": 0.0,
            "pulse_detected": False,
            "status": "collecting",
            "waveform": [],
            "spectrum": [],
        }

    times = np.array([s[0] for s in samples], dtype=np.float64)
    greens = np.array([s[1] for s in samples], dtype=np.float64)
    duration = float(times[-1] - times[0])

    if duration < 4.8 or len(samples) < 40:
        return {
            "ready": False,
            "buffer_seconds": round(duration, 1),
            "bpm": None,
            "snr_db": 0.0,
            "spectral_purity": 0.0,
            "pulse_detected": False,
            "status": "collecting",
            "waveform": [],
            "spectrum": [],
        }

    # Uniform resampling to handle browser frame-interval jitter
    fs = 15.0
    n_uniform = max(64, int(round(duration * fs)))
    t_uniform = np.linspace(times[0], times[-1], n_uniform)
    g_uniform = np.interp(t_uniform, times, greens)

    # Normalize relative AC component and detrend slow drift
    mean_g = float(np.mean(g_uniform)) + 1e-6
    g_norm = (g_uniform - mean_g) / mean_g

    if HAS_SCIPY:
        g_detrended = scipy_detrend(g_norm, type="linear")
        nyq = 0.5 * fs
        b, a = butter(3, [0.75 / nyq, 3.0 / nyq], btype="band")
        if len(g_detrended) > 21:
            g_filtered = filtfilt(b, a, g_detrended)
        else:
            g_filtered = g_detrended
    else:
        poly = np.polyfit(t_uniform - t_uniform[0], g_norm, 1)
        g_filtered = g_norm - np.polyval(poly, t_uniform - t_uniform[0])

    # Apply Hann window & zero-padded FFT for crisp BPM resolution
    windowed = g_filtered * np.hanning(len(g_filtered))
    n_fft = max(512, 1 << int(math.ceil(math.log2(len(windowed) * 4))))
    fft_vals = np.fft.rfft(windowed, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(fft_vals) ** 2

    # Physiological cardiac band: 0.75 Hz – 3.0 Hz (45 – 180 BPM)
    band_mask = (freqs >= 0.75) & (freqs <= 3.0)
    band_freqs = freqs[band_mask]
    band_power = power[band_mask]

    if len(band_power) == 0 or float(np.sum(band_power)) <= 1e-15:
        return {
            "ready": True,
            "buffer_seconds": round(duration, 1),
            "bpm": None,
            "snr_db": -10.0,
            "spectral_purity": 0.0,
            "pulse_detected": False,
            "status": "weak_or_absent",
            "waveform": [],
            "spectrum": [],
        }

    peak_idx = int(np.argmax(band_power))
    peak_freq = float(band_freqs[peak_idx])
    bpm = round(peak_freq * 60.0, 1)

    sig_mask = np.abs(band_freqs - peak_freq) <= 0.15
    noise_mask = ~sig_mask
    sig_power = float(np.mean(band_power[sig_mask]))
    noise_power = float(np.mean(band_power[noise_mask])) if np.any(noise_mask) else 1e-12
    snr_db = round(float(10.0 * np.log10((sig_power + 1e-12) / (noise_power + 1e-12))), 2)
    spectral_purity = round(float(np.sum(band_power[sig_mask]) / (np.sum(band_power) + 1e-12)), 3)

    # Real human skin exhibits a rhythmic cardiac peak; deepfake smoothing flattens it
    pulse_detected = bool(snr_db >= 2.2 and spectral_purity >= 0.20 and 48.0 <= bpm <= 165.0)

    # Downsample waveform & FFT spectrum for lightweight UI visualization
    wf = g_filtered[-60:]
    wf_max = float(np.max(np.abs(wf))) + 1e-8
    waveform = [round(float(v / wf_max), 3) for v in wf]

    bp_max = float(np.max(band_power)) + 1e-12
    step = max(1, len(band_freqs) // 36)
    spectrum = [
        {"bpm": round(float(f * 60.0), 1), "power": round(float(p / bp_max), 3)}
        for f, p in zip(band_freqs[::step], band_power[::step])
    ]

    return {
        "ready": True,
        "buffer_seconds": round(duration, 1),
        "bpm": bpm,
        "snr_db": snr_db,
        "spectral_purity": spectral_purity,
        "pulse_detected": pulse_detected,
        "status": "pulse_detected" if pulse_detected else "weak_or_absent",
        "waveform": waveform,
        "spectrum": spectrum,
    }


def _evaluate_challenge(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verifies synchronous facial RGB reflection during the screen-flash challenge."""
    by_phase: Dict[str, List[Tuple[float, float, float]]] = {}
    for s in samples:
        phase = s["phase"]
        by_phase.setdefault(phase, []).append((s["r"], s["g"], s["b"]))

    required = ["baseline", "red", "blue", "green"]
    missing = [p for p in required if len(by_phase.get(p, [])) < 2]
    if missing:
        return {
            "status": "failed",
            "passed": False,
            "score": 0.0,
            "correlation": 0.0,
            "rb_swing": 0.0,
            "green_excess": 0.0,
            "reason": f"Insufficient face frames captured during phase(s): {', '.join(missing)}.",
            "deltas": {},
        }

    # Skip the very first frame of each flash phase when >=3 frames exist to allow camera exposure settling
    means: Dict[str, np.ndarray] = {}
    for phase in required:
        arr = np.array(by_phase[phase], dtype=np.float64)
        if phase != "baseline" and len(arr) >= 3:
            arr = arr[1:]
        means[phase] = arr.mean(axis=0)

    base = means["baseline"]
    d_red = means["red"] - base
    d_blue = means["blue"] - base
    d_green = means["green"] - base

    # Red-minus-Blue contrast shift between RED and BLUE phases (invariant to global brightness)
    rb_in_red = float(d_red[0] - d_red[2])
    rb_in_blue = float(d_blue[0] - d_blue[2])
    rb_swing = rb_in_red - rb_in_blue

    # Green excess during GREEN phase
    green_excess = float(d_green[1] - 0.5 * (d_green[0] + d_green[2]))

    # Frame-by-frame stimulus correlation across red/blue/green phases
    stim_vectors = {
        "red": np.array([1.0, -0.5, -0.5]),
        "blue": np.array([-0.5, -0.5, 1.0]),
        "green": np.array([-0.5, 1.0, -0.5]),
    }

    # Compute Pearson correlation across flattened RGB channels vs stimulus across non-baseline frames
    flat_stim: List[float] = []
    flat_meas: List[float] = []
    for s in samples:
        phase = s["phase"]
        if phase not in stim_vectors:
            continue
        rgb_delta = np.array([s["r"], s["g"], s["b"]], dtype=np.float64) - base
        rgb_delta = rgb_delta - np.mean(rgb_delta)
        flat_stim.extend(stim_vectors[phase].tolist())
        flat_meas.extend(rgb_delta.tolist())

    correlation = 0.0
    if len(flat_stim) >= 6:
        s_arr = np.array(flat_stim, dtype=np.float64)
        m_arr = np.array(flat_meas, dtype=np.float64)
        if np.std(s_arr) > 1e-6 and np.std(m_arr) > 1e-6:
            correlation = float(np.corrcoef(s_arr, m_arr)[0, 1])

    # Composite liveness score (0..1)
    rb_score = float(np.clip(rb_swing / 8.0, 0.0, 1.0))
    g_score = float(np.clip(green_excess / 4.0, 0.0, 1.0))
    corr_score = float(np.clip((correlation - 0.1) / 0.65, 0.0, 1.0))
    composite = round(0.45 * corr_score + 0.35 * rb_score + 0.20 * g_score, 3)

    passed = bool(
        (rb_swing >= 2.2 and correlation >= 0.30)
        or (rb_swing >= 1.5 and green_excess >= 1.2 and correlation >= 0.38)
    )

    reason = (
        "Face reflected the randomized screen colors synchronously."
        if passed
        else "Facial skin did not reflect the screen color flashes synchronously (possible virtual camera or replay loop)."
    )

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "score": round(composite * 100.0, 1),
        "correlation": round(correlation, 3),
        "rb_swing": round(rb_swing, 2),
        "green_excess": round(green_excess, 2),
        "reason": reason,
        "deltas": {
            "red_phase": [round(float(v), 2) for v in d_red],
            "blue_phase": [round(float(v), 2) for v in d_blue],
            "green_phase": [round(float(v), 2) for v in d_green],
        },
    }


class LivenessSession:
    """Maintains per-connection temporal buffers for rPPG, EAR blinks, CLIP, and challenges."""

    def __init__(self) -> None:
        self.face_mesh = _create_face_mesh()
        self.session_start = time.monotonic()

        # rPPG 5–8s rolling buffer: (monotonic_t, mean_g)
        self.rppg_buffer: deque[Tuple[float, float]] = deque()
        self.rppg_pause_until = 0.0
        self.last_rppg_result: Dict[str, Any] = _compute_rppg_metrics([])

        # EAR blink tracking
        self.ear_history: deque[float] = deque(maxlen=60)
        self.open_ear_samples: deque[float] = deque(maxlen=45)
        self.blink_timestamps: deque[float] = deque()
        self.blink_count = 0
        self.eyes_closed = False
        self.closed_start_t: Optional[float] = None
        self.last_ear = 0.0

        # CLIP live inference (throttled to ~2.5 FPS)
        self.last_clip_t = 0.0
        self.clip_interval = 0.40
        self.clip_ai_prob_ema: Optional[float] = None
        self.clip_model_label = "clip-vit-base-patch32"
        self.clip_in_flight = False

        # Active screen-reflection challenge
        self.challenge_active = False
        self.challenge_id: Optional[str] = None
        self.challenge_phases: List[Dict[str, Any]] = []
        self.challenge_started_at = 0.0
        self.challenge_samples: List[Dict[str, Any]] = []
        self.last_challenge_result: Optional[Dict[str, Any]] = None

    def close(self) -> None:
        self.face_mesh.close()

    def start_challenge(self) -> Dict[str, Any]:
        colors = ["red", "blue", "green"]
        random.shuffle(colors)
        ordered = ["baseline"] + colors
        phases = []
        cursor_ms = 0
        for name in ordered:
            cfg = CHALLENGE_PHASE_STYLES[name]
            phases.append(
                {
                    "name": name,
                    "hex": cfg["hex"],
                    "label": cfg["label"],
                    "duration_ms": cfg["duration_ms"],
                    "start_ms": cursor_ms,
                    "end_ms": cursor_ms + cfg["duration_ms"],
                }
            )
            cursor_ms += cfg["duration_ms"]

        self.challenge_active = True
        self.challenge_id = f"chg_{int(time.time() * 1000)}_{random.randint(100, 999)}"
        self.challenge_phases = phases
        self.challenge_started_at = time.monotonic()
        self.challenge_samples = []
        # Pause rPPG for the challenge duration + settling margin
        self.rppg_pause_until = self.challenge_started_at + (cursor_ms / 1000.0) + 0.7

        return {
            "type": "challenge_started",
            "challenge_id": self.challenge_id,
            "total_duration_ms": cursor_ms,
            "phases": phases,
        }

    def _expected_phase_at(self, now: float) -> Optional[str]:
        elapsed_ms = (now - self.challenge_started_at) * 1000.0
        for p in self.challenge_phases:
            if p["start_ms"] <= elapsed_ms <= p["end_ms"] + 350:
                return p["name"]
        return None

    def finish_challenge(self) -> Dict[str, Any]:
        self.challenge_active = False
        self.rppg_pause_until = time.monotonic() + 0.6
        result = _evaluate_challenge(self.challenge_samples)
        result["challenge_id"] = self.challenge_id
        self.last_challenge_result = result
        return {"type": "challenge_result", "result": result}

    def update_ear(self, ear: float, now: float) -> Dict[str, Any]:
        self.last_ear = round(ear, 3)
        self.ear_history.append(self.last_ear)

        # Adaptive open-eye baseline once eye is reasonably open
        if ear > 0.21:
            self.open_ear_samples.append(ear)

        baseline_ear = float(np.median(self.open_ear_samples)) if len(self.open_ear_samples) >= 8 else 0.28
        blink_threshold = float(np.clip(baseline_ear * 0.74, 0.17, 0.23))

        if ear < blink_threshold:
            if not self.eyes_closed:
                self.eyes_closed = True
                self.closed_start_t = now
        else:
            if self.eyes_closed and self.closed_start_t is not None:
                blink_dur = now - self.closed_start_t
                if 0.04 <= blink_dur <= 0.75:
                    self.blink_count += 1
                    self.blink_timestamps.append(now)
            self.eyes_closed = False
            self.closed_start_t = None

        # Keep rolling 60s blink window
        while self.blink_timestamps and (now - self.blink_timestamps[0]) > 60.0:
            self.blink_timestamps.popleft()

        elapsed_min = max((now - self.session_start) / 60.0, 0.25)
        blinks_per_min = round(len(self.blink_timestamps) / min(elapsed_min, 1.0), 1)
        ear_std = round(float(np.std(self.ear_history)), 4) if len(self.ear_history) >= 10 else 0.0

        session_elapsed = now - self.session_start
        if self.blink_count >= 1:
            blink_status = "natural"
        elif session_elapsed < 10.0:
            blink_status = "monitoring"
        else:
            blink_status = "no_blinks_detected"

        return {
            "ear": self.last_ear,
            "threshold": round(blink_threshold, 3),
            "blink_count": self.blink_count,
            "blinks_per_min": blinks_per_min,
            "ear_std": ear_std,
            "is_blinking": self.eyes_closed,
            "status": blink_status,
            "history": list(self.ear_history)[-40:],
        }

    def compute_overall_verdict(self, face_detected: bool, now: float) -> Dict[str, Any]:
        if not face_detected:
            return {
                "label": "No Face Detected",
                "level": "warning",
                "liveness_score": 0.0,
                "summary": "Position your face clearly inside the camera frame.",
            }

        flags: List[str] = []
        score = 65.0

        # 1. CLIP signal
        if self.clip_ai_prob_ema is not None:
            if self.clip_ai_prob_ema >= 0.65:
                flags.append("CLIP flagged synthetic facial textures")
                score -= 38.0
            elif self.clip_ai_prob_ema <= 0.35:
                score += 14.0

        # 2. Active screen reflection challenge
        if self.last_challenge_result is not None:
            if self.last_challenge_result["passed"]:
                score += 22.0
            else:
                flags.append("Failed synchronous screen-reflection challenge")
                score -= 42.0

        # 3. rPPG biological pulse
        rppg = self.last_rppg_result
        if rppg.get("ready"):
            if rppg.get("pulse_detected"):
                score += 18.0
            else:
                flags.append("No rhythmic rPPG biological pulse detected")
                score -= 18.0

        # 4. Blink rate check
        session_age = now - self.session_start
        if self.blink_count >= 1:
            score += 8.0
        elif session_age > 14.0:
            flags.append("Zero natural eye blinks observed")
            score -= 14.0

        score = round(float(np.clip(score, 5.0, 99.0)), 1)

        if (
            (self.last_challenge_result is not None and not self.last_challenge_result["passed"])
            or (self.clip_ai_prob_ema is not None and self.clip_ai_prob_ema >= 0.65)
            or score < 48.0
        ):
            return {
                "label": "Deepfake / Virtual Camera Suspected",
                "level": "danger",
                "liveness_score": score,
                "summary": "; ".join(flags) if flags else "Anomalous liveness signals detected.",
            }

        if not rppg.get("ready") and self.last_challenge_result is None:
            return {
                "label": "Calibrating Biometric Signals",
                "level": "calibrating",
                "liveness_score": score,
                "summary": "Collecting 5s rPPG pulse buffer. Run the Screen Reflection Challenge for instant verification.",
            }

        return {
            "label": "Verified Live Human",
            "level": "authentic",
            "liveness_score": score,
            "summary": "Biological pulse, facial textures, and liveness telemetry align with a real human.",
        }


def _decode_jpeg_b64(data_str: str) -> Optional[np.ndarray]:
    """Decodes a base64 or data-URI JPEG frame into an RGB numpy array."""
    if "," in data_str:
        data_str = data_str.split(",", 1)[1]
    raw = base64.b64decode(data_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@router.websocket("/ws/liveness")
async def websocket_liveness(websocket: WebSocket):
    await websocket.accept()

    try:
        session = LivenessSession()
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=1011)
        return

    zeroshot_model, zeroshot_processor = (None, None)
    if not HAS_TRAINED_CLIP:
        zeroshot_model, zeroshot_processor = await _get_zeroshot_clip()

    await websocket.send_json(
        {
            "type": "ready",
            "clip_mode": "fine-tuned" if HAS_TRAINED_CLIP else (
                "zero-shot" if zeroshot_model is not None else "vit-fallback"
            ),
            "scipy_enabled": HAS_SCIPY,
        }
    )

    try:
        while True:
            raw_msg = await websocket.receive_text()
            msg = json.loads(raw_msg)
            msg_type = msg.get("type", "frame")

            if msg_type == "start_challenge":
                payload = session.start_challenge()
                await websocket.send_json(payload)
                continue

            if msg_type == "finish_challenge":
                if session.challenge_active:
                    payload = session.finish_challenge()
                    await websocket.send_json(payload)
                continue

            if msg_type != "frame":
                continue

            image_b64 = msg.get("image")
            if not image_b64:
                continue

            rgb_frame = _decode_jpeg_b64(image_b64)
            if rgb_frame is None:
                continue

            now = time.monotonic()
            h, w, _ = rgb_frame.shape
            results = session.face_mesh.process(rgb_frame)

            if not results.multi_face_landmarks:
                await websocket.send_json(
                    {
                        "type": "telemetry",
                        "face_detected": False,
                        "bbox": None,
                        "rppg": session.last_rppg_result,
                        "blink": {
                            "ear": 0.0,
                            "threshold": 0.21,
                            "blink_count": session.blink_count,
                            "blinks_per_min": 0.0,
                            "ear_std": 0.0,
                            "status": "no_face",
                            "history": list(session.ear_history)[-40:],
                        },
                        "clip": {
                            "ready": session.clip_ai_prob_ema is not None,
                            "ai_probability": round(session.clip_ai_prob_ema * 100.0, 1)
                            if session.clip_ai_prob_ema is not None
                            else None,
                            "real_probability": round((1.0 - session.clip_ai_prob_ema) * 100.0, 1)
                            if session.clip_ai_prob_ema is not None
                            else None,
                            "model": session.clip_model_label,
                        },
                        "challenge": session.last_challenge_result,
                        "verdict": session.compute_overall_verdict(False, now),
                    }
                )
                continue

            landmarks = results.multi_face_landmarks[0].landmark

            # 1. MediaPipe EAR Blink Tracking
            left_ear = _compute_ear(landmarks, LEFT_EYE_IDX, w, h)
            right_ear = _compute_ear(landmarks, RIGHT_EYE_IDX, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            blink_data = session.update_ear(avg_ear, now)

            # 2. Skin ROI extraction (forehead + cheeks)
            skin_rgb, bbox = _extract_skin_roi_rgb(rgb_frame, landmarks, w, h)

            # 3. Record Challenge-Response sample if active
            reported_phase = msg.get("challenge_phase")
            reported_cid = msg.get("challenge_id")
            if (
                session.challenge_active
                and skin_rgb is not None
                and reported_cid == session.challenge_id
                and reported_phase in CHALLENGE_PHASE_STYLES
            ):
                expected = session._expected_phase_at(now)
                if expected is not None:
                    session.challenge_samples.append(
                        {
                            "t": now - session.challenge_started_at,
                            "phase": reported_phase,
                            "r": skin_rgb[0],
                            "g": skin_rgb[1],
                            "b": skin_rgb[2],
                        }
                    )

            # 4. rPPG 5-second Green-Channel FFT Buffer (paused during active flash challenge)
            if skin_rgb is not None and not session.challenge_active and now >= session.rppg_pause_until:
                session.rppg_buffer.append((now, skin_rgb[1]))
                while session.rppg_buffer and (now - session.rppg_buffer[0][0]) > 7.5:
                    session.rppg_buffer.popleft()
                session.last_rppg_result = _compute_rppg_metrics(list(session.rppg_buffer))

            # 5. Live CLIP check at ~2.5 FPS on cropped face (paused during flash challenge)
            if (
                not session.challenge_active
                and not session.clip_in_flight
                and (now - session.last_clip_t) >= session.clip_interval
            ):
                session.clip_in_flight = True
                session.last_clip_t = now
                cropped_face = _crop_face_with_padding(rgb_frame, bbox)
                try:
                    ai_prob, model_lbl = await asyncio.to_thread(
                        _run_clip_sync,
                        cropped_face,
                        zeroshot_model,
                        zeroshot_processor,
                    )
                    session.clip_model_label = model_lbl
                    if session.clip_ai_prob_ema is None:
                        session.clip_ai_prob_ema = ai_prob
                    else:
                        session.clip_ai_prob_ema = 0.65 * session.clip_ai_prob_ema + 0.35 * ai_prob
                finally:
                    session.clip_in_flight = False

            clip_payload = {
                "ready": session.clip_ai_prob_ema is not None,
                "ai_probability": round(session.clip_ai_prob_ema * 100.0, 1)
                if session.clip_ai_prob_ema is not None
                else None,
                "real_probability": round((1.0 - session.clip_ai_prob_ema) * 100.0, 1)
                if session.clip_ai_prob_ema is not None
                else None,
                "model": session.clip_model_label,
            }

            await websocket.send_json(
                {
                    "type": "telemetry",
                    "face_detected": True,
                    "bbox": bbox,
                    "hud_landmarks": _extract_hud_landmarks(landmarks),
                    "skin_rgb": [round(v, 1) for v in skin_rgb] if skin_rgb else None,
                    "rppg": session.last_rppg_result,
                    "blink": blink_data,
                    "clip": clip_payload,
                    "challenge": session.last_challenge_result,
                    "verdict": session.compute_overall_verdict(True, now),
                }
            )

    except WebSocketDisconnect:
        pass
    finally:
        session.close()
