"""Web test BISINDO — inference di server, browser di laptop via SSH tunnel.

Jalankan:
  cd ~/bisindo-training/webtest
  ../.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8801 --workers 1
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

import hand_detector as hd  # noqa: E402
from hand_detector import HandDetector  # noqa: E402
from normalize import frame_to_features  # noqa: E402
from train import (  # noqa: E402
    _augment,
    _clean_hand_count,
    _collect_static,
    _hand_invariant_expand,
)

DEBUG_DIR = Path(__file__).resolve().parent / "debug"
DEBUG_DIR.mkdir(exist_ok=True)
LOG_PATH = DEBUG_DIR / "predictions.log"
CALIB_DIR = Path(__file__).resolve().parent / "calib"
CALIB_DIR.mkdir(exist_ok=True)
_frame_ring = deque(maxlen=20)  # nama file frame live terakhir
_log_lock = threading.Lock()
_calib_lock = threading.Lock()
_train_lock = threading.Lock()

MODELS = {}
for cat in ("huruf", "angka"):
    p = BASE / "models" / f"bisindo_{cat}.joblib"
    if p.exists():
        MODELS[cat] = joblib.load(p)

detector = HandDetector()
detector_lock = threading.Lock()


def _gamma(bgr: np.ndarray, g: float) -> np.ndarray:
    lut = (np.clip(((np.arange(256) / 255.0) ** (1.0 / g)) * 255.0, 0, 255)).astype(np.uint8)
    return cv2.LUT(bgr, lut)


MIN_SECOND_HAND_SCORE = 0.7  # tangan ke-2 harus meyakinkan (anti tangan hantu)


def _is_duplicate(h1: dict, h2: dict) -> bool:
    """Deteksi 'tangan hantu': dua deteksi atas tangan fisik yang sama.

    Kalibrasi empiris (frame dataset): pasangan hantu punya >=11 landmark
    yang berimpit (nearest-neighbor < 0.02) dan overlap bbox 0.31-0.77;
    pasangan 2 tangan sungguhan selalu 0 keduanya.
    """
    A = np.array([[lm["x"], lm["y"]] for lm in h1["landmarks"]])
    B = np.array([[lm["x"], lm["y"]] for lm in h2["landmarks"]])
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    coincident = int((d.min(axis=1) < 0.02).sum())
    if coincident >= 5:
        return True
    amin, amax = A.min(0), A.max(0)
    bmin, bmax = B.min(0), B.max(0)
    inter = max(0.0, min(amax[0], bmax[0]) - max(amin[0], bmin[0])) * max(
        0.0, min(amax[1], bmax[1]) - max(amin[1], bmin[1])
    )
    area_a = (amax[0] - amin[0]) * (amax[1] - amin[1])
    area_b = (bmax[0] - bmin[0]) * (bmax[1] - bmin[1])
    return inter / max(min(area_a, area_b), 1e-9) >= 0.25


def _dedupe_hands(hands: list[dict]) -> list[dict]:
    """Gabungkan deteksi ganda tangan yang sama, simpan skor tertinggi."""
    kept: list[dict] = []
    for h in sorted(hands, key=lambda x: -x["score"]):
        if any(_is_duplicate(h, k) for k in kept):
            continue
        kept.append(h)
    return kept[:2]


def _result_quality(hands: list[dict]) -> tuple[int, float]:
    """Nilai hasil deteksi: (jumlah tangan sah, total skor).

    Tangan ke-2 hanya dihitung bila skornya >= MIN_SECOND_HAND_SCORE —
    deteksi confidence rendah rawan tangan hantu (wajah/bayangan) yang
    mengubah gestur 1 tangan ('3') menjadi 2 tangan ('13').
    """
    if not hands:
        return 0, 0.0
    n = 1
    if len(hands) > 1 and hands[1]["score"] >= MIN_SECOND_HAND_SCORE:
        n = 2
    return n, sum(h["score"] for h in hands[:n])


def detect_hands_best(bgr: np.ndarray) -> tuple[list[dict], float]:
    """Cari hasil deteksi terbaik (maks 2 tangan sah) + info kecerahan.

    detect_bgr lama berhenti pada hasil non-kosong pertama, sehingga tangan
    ke-2 (angka 11-19) sering tak ditemukan. Di sini semua varian dicoba
    (termasuk koreksi gamma utk ruangan gelap), hasil di-dedupe, dan tangan
    ke-2 harus meyakinkan agar tak muncul tangan hantu.
    """
    import mediapipe as mp

    brightness = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
    variants = [bgr, detector._equalize(bgr)]
    if brightness < 90:  # ruangan gelap: coba angkat exposure
        variants.append(_gamma(bgr, 1.8))
        variants.append(_gamma(bgr, 2.6))
    best: list[dict] = []
    best_q = (0, 0.0)
    for variant in variants:
        rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        for det in detector._detectors:
            result = det.detect(mp_image)
            hands = _dedupe_hands(hd._to_hands(result))
            q = _result_quality(hands)
            if q > best_q:
                best_q = q
                best = hands[: q[0]]
            if best_q[0] >= 2:
                return best, brightness
    return best, brightness


def _log_prediction(entry: dict) -> None:
    entry["t"] = time.strftime("%H:%M:%S")
    with _log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _save_debug_frame(bgr: np.ndarray, label: str, nhands: int) -> None:
    fname = f"{time.strftime('%H%M%S')}_{nhands}h_{label}.jpg"
    _frame_ring.append(fname)
    cv2.imwrite(str(DEBUG_DIR / fname), bgr)
    keep = set(_frame_ring)
    for p in DEBUG_DIR.glob("*.jpg"):
        if p.name not in keep:
            p.unlink(missing_ok=True)


def _fix_handedness(hands: list[dict]) -> list[dict]:
    """Pastikan 2 tangan menempati slot berbeda.

    Bila MediaPipe melabeli keduanya sama (mis. dua-duanya 'Right'),
    frame_to_features akan menimpa satu slot dan tangan ke-2 hilang.
    Perbaiki lewat posisi x: pada citra non-mirror, tangan kanan orang
    tampil di sisi kiri gambar (x kecil).
    """
    if len(hands) == 2 and hands[0]["handedness"] == hands[1]["handedness"]:
        xs = [float(np.mean([lm["x"] for lm in h["landmarks"]])) for h in hands]
        left_img = 0 if xs[0] < xs[1] else 1
        hands[left_img]["handedness"] = "Right"
        hands[1 - left_img]["handedness"] = "Left"
    return hands


app = FastAPI(title="BISINDO Web Test")


@app.get("/health")
def health():
    return {"ok": True, "models": {k: list(map(str, v["labels"])) for k, v in MODELS.items()}}


@app.post("/predict")
async def predict(category: str = Query("huruf"), file: UploadFile = File(...)):
    if category not in MODELS:
        return JSONResponse({"error": f"kategori tidak dikenal: {category}"}, status_code=400)
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"error": "gambar tidak bisa didecode"}, status_code=400)

    with detector_lock:
        hands, brightness = detect_hands_best(bgr)
    hands = _fix_handedness(hands)
    dark = brightness < 70
    if not hands:
        _log_prediction({"cat": category, "hands": 0, "bright": round(brightness), "top": []})
        _save_debug_frame(bgr, "nohand", 0)
        return {
            "hands_detected": 0,
            "label": None,
            "confidence": 0.0,
            "top3": [],
            "dark": dark,
            "edge": False,
        }

    # peringatan tangan terpotong tepi frame
    h_img, w_img = bgr.shape[:2]
    edge = False
    for hand in hands:
        for lm in hand["landmarks"]:
            if lm["x"] < 0.02 or lm["x"] > 0.98 or lm["y"] < 0.02 or lm["y"] > 0.98:
                edge = True
                break

    feats = frame_to_features(hands).reshape(1, -1)
    bundle = MODELS[category]
    clf = bundle["clf"]
    labels = [str(x) for x in bundle["labels"]]
    proba = clf.predict_proba(feats)[0]
    order = np.argsort(proba)[::-1]
    top = [{"label": labels[i], "confidence": round(float(proba[i]), 4)} for i in order[:5]]
    handedness = [h["handedness"] for h in hands]
    lm_pts = [
        [[round(lm["x"], 4), round(lm["y"], 4)] for lm in h["landmarks"]] for h in hands
    ]
    _log_prediction(
        {
            "cat": category,
            "hands": len(hands),
            "handedness": handedness,
            "bright": round(brightness),
            "edge": edge,
            "top": [[t["label"], t["confidence"]] for t in top[:3]],
        }
    )
    _save_debug_frame(bgr, top[0]["label"], len(hands))
    return {
        "hands_detected": len(hands),
        "handedness": handedness,
        "label": top[0]["label"],
        "confidence": top[0]["confidence"],
        "top3": top,
        "dark": dark,
        "edge": edge,
        "landmarks": lm_pts,
    }


@app.post("/calib/add")
async def calib_add(label: str = Query(...), category: str = Query("angka"), file: UploadFile = File(...)):
    """Simpan fitur landmark dari frame webcam user sebagai data kalibrasi."""
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"error": "gambar tidak bisa didecode"}, status_code=400)
    with detector_lock:
        hands, _ = detect_hands_best(bgr)
    hands = _fix_handedness(hands)
    if not hands:
        return {"ok": False, "reason": "tangan tidak terdeteksi", "count": _calib_count(category, label)}
    feats = frame_to_features(hands)
    with _calib_lock:
        fdir = CALIB_DIR / category
        fdir.mkdir(exist_ok=True)
        fname = fdir / f"{label}_{int(time.time()*1000)}.npy"
        np.save(fname, feats.astype(np.float32))
    return {"ok": True, "hands": len(hands), "count": _calib_count(category, label)}


def _calib_count(category: str, label: str | None = None) -> dict | int:
    fdir = CALIB_DIR / category
    if not fdir.exists():
        return 0 if label else {}
    if label:
        return len(list(fdir.glob(f"{label}_*.npy")))
    counts: dict[str, int] = {}
    for p in fdir.glob("*.npy"):
        lbl = p.name.rsplit("_", 1)[0]
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


@app.get("/calib/status")
def calib_status(category: str = Query("angka")):
    return {"counts": _calib_count(category)}


@app.post("/calib/reset")
def calib_reset(category: str = Query("angka"), label: str = Query(None)):
    fdir = CALIB_DIR / category
    n = 0
    if fdir.exists():
        pattern = f"{label}_*.npy" if label else "*.npy"
        for p in fdir.glob(pattern):
            p.unlink()
            n += 1
    return {"deleted": n}


@app.post("/calib/retrain")
def calib_retrain(category: str = Query("angka")):
    """Retrain model kategori dengan data dataset + data kalibrasi user.

    Data kalibrasi diberi bobot besar (direplikasi) agar distribusi kamera
    user terwakili meski jumlahnya kecil.
    """
    if not _train_lock.acquire(blocking=False):
        return JSONResponse({"error": "training sedang berjalan"}, status_code=409)
    try:
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        t0 = time.time()
        X, y, ts, src = _collect_static(category)
        X, y, ts, src = _clean_hand_count(X, y, ts, src)

        fdir = CALIB_DIR / category
        Xc_list, yc_list = [], []
        if fdir.exists():
            for p in sorted(fdir.glob("*.npy")):
                Xc_list.append(np.load(p))
                yc_list.append(p.name.rsplit("_", 1)[0])
        n_calib = len(Xc_list)
        if n_calib:
            Xc = np.stack(Xc_list)
            # bobot: tiap sampel kalibrasi ~ 25 sampel dataset
            reps = 25
            X = np.concatenate([X, np.repeat(Xc, reps, axis=0)], axis=0)
            y = list(y) + list(np.repeat(yc_list, reps))

        Xi, yi = _hand_invariant_expand(X, list(y))
        Xa, ya = _augment(Xi, list(yi), 3, 0.01, 63)
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier((128, 64), activation="relu", max_iter=1000,
                                      n_iter_no_change=20, random_state=42)),
            ]
        )
        clf.fit(Xa, ya)
        bundle = {
            "clf": clf,
            "labels": [str(c) for c in clf.classes_],
            "feature_dim": X.shape[1],
            "category": category,
            "dataset": "BISINDO+calib",
        }
        out = BASE / "models" / f"bisindo_{category}.joblib"
        joblib.dump(bundle, out)
        MODELS[category] = bundle
        return {
            "ok": True,
            "calib_samples": n_calib,
            "total_samples": int(X.shape[0]),
            "seconds": round(time.time() - t0, 1),
        }
    finally:
        _train_lock.release()


PAGE = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BISINDO Web Test</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0;
         display: flex; flex-direction: column; align-items: center; gap: 12px; padding: 20px; }
  h1 { margin: 0; font-size: 1.3rem; }
  .videowrap { position: relative; }
  video, #overlay { border-radius: 12px; transform: scaleX(-1); } /* mirror agar natural */
  video { background: #000; max-width: 100%; }
  #overlay { position: absolute; left: 0; top: 0; pointer-events: none; }
  #result { font-size: 6rem; font-weight: 800; min-height: 7rem; line-height: 1; }
  #conf { color: #94a3b8; }
  #hands { font-size: 1.05rem; font-weight: 700; }
  .h0 { color: #ef4444; } .h1 { color: #f59e0b; } .h2 { color: #22c55e; }
  #warn { color: #fbbf24; font-weight: 600; min-height: 1.2rem; }
  #top3 { color: #64748b; font-size: .9rem; }
  #raw { color: #475569; font-size: .8rem; min-height: 1rem; }
  select, button, input { font-size: 1rem; padding: 8px 14px; border-radius: 8px; border: 1px solid #334155;
           background: #1e293b; color: #e2e8f0; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; justify-content: center; }
  .muted { color: #64748b; font-size: .85rem; max-width: 640px; text-align: center; }
</style>
</head>
<body>
<h1>Tes Model BISINDO — <span id="mode">Huruf</span></h1>
<div class="row">
  <label>Kategori:
    <select id="category">
      <option value="huruf" selected>Huruf (A–Z)</option>
      <option value="angka">Angka (1–19)</option>
    </select>
  </label>
  <button id="toggle">Mulai Kamera</button>
  <label>atau upload: <input type="file" id="upload" accept="image/*"></label>
</div>
<div class="videowrap">
  <video id="video" width="640" height="480" autoplay playsinline muted></video>
  <canvas id="overlay" width="640" height="480"></canvas>
</div>
<div id="hands"></div>
<div id="warn"></div>
<div id="result">–</div>
<div id="conf"></div>
<div id="top3"></div>
<div id="raw"></div>
<div class="muted" id="status">Kamera belum aktif. Klik "Mulai Kamera" lalu peragakan isyarat.</div>
<div class="muted">Tips: cari tempat TERANG (hadap sumber cahaya), posisikan KEDUA tangan di dada —
jangan sampai terpotong tepi frame. Angka 11–19 wajib 2 tangan terlihat penuh. Tahan pose ±1 detik.</div>
<fieldset style="border:1px solid #334155; border-radius:10px; padding:12px; max-width:640px">
<legend style="color:#a5b4fc; font-weight:700">🎯 Kalibrasi kamera Anda (untuk akurasi 11–19)</legend>
<div class="row">
  <label>Angka: <input id="calibLabel" type="text" size="3" placeholder="17"></label>
  <button id="calibBtn" disabled>Rekam 15 frame</button>
  <button id="calibTrain">Latih Ulang Model</button>
  <button id="calibReset">Hapus Kalibrasi</button>
</div>
<div class="muted" id="calibStatus">Nyalakan kamera dulu. Lalu: ketik angka (mis. 17), peragakan gestur dgn mantap,
klik "Rekam 15 frame" (±5 dtk). Ulangi utk tiap angka yang salah baca. Terakhir klik "Latih Ulang Model" (±2-3 menit).</div>
</fieldset>
<canvas id="canvas" width="960" height="720" hidden></canvas>
<script>
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const overlay = document.getElementById('overlay');
const resultEl = document.getElementById('result');
const confEl = document.getElementById('conf');
const top3El = document.getElementById('top3');
const statusEl = document.getElementById('status');
const catEl = document.getElementById('category');
const toggleBtn = document.getElementById('toggle');
const rawEl = document.getElementById('raw');
const handsEl = document.getElementById('hands');
const warnEl = document.getElementById('warn');
let stream = null, timer = null, busy = false;
let ema = {};            // Temporal smoothing: EMA skor per label
const EMA_ALPHA = 0.25;
const MISS_DECAY = 0.7;

catEl.onchange = () => {
  document.getElementById('mode').textContent = catEl.options[catEl.selectedIndex].text.split(' ')[0];
  ema = {};
};

toggleBtn.onclick = async () => {
  if (stream) { stop(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth || 960;
      canvas.height = video.videoHeight || 720;
      overlay.width = video.clientWidth;
      overlay.height = video.clientHeight;
    };
    ema = {};
    toggleBtn.textContent = 'Stop Kamera';
    statusEl.textContent = 'Kamera aktif — tahan pose ±1 detik. Preview di-mirror seperti cermin.';
    timer = setInterval(captureAndSend, 250);
    calibBtn.disabled = false;
  } catch (e) { statusEl.textContent = 'Gagal akses kamera: ' + e.message; }
};

function stop() {
  if (timer) clearInterval(timer);
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; timer = null;
  video.srcObject = null;
  toggleBtn.textContent = 'Mulai Kamera';
  statusEl.textContent = 'Kamera dihentikan.';
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
  handsEl.textContent = ''; warnEl.textContent = '';
  calibBtn.disabled = true;
}

function captureAndSend() {
  if (busy || !stream) return;
  busy = true;
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(async (blob) => {
    try { await sendBlob(blob, true); } finally { busy = false; }
  }, 'image/jpeg', 0.9);
}

function smooth(top) {
  const seen = {};
  for (const t of top) seen[t.label] = t.confidence;
  for (const k of Object.keys(ema)) {
    ema[k] = ema[k] * (1 - EMA_ALPHA) + (seen[k] || 0) * EMA_ALPHA;
    if (ema[k] < 0.005) delete ema[k];
  }
  for (const k of Object.keys(seen)) {
    if (!(k in ema)) ema[k] = seen[k] * EMA_ALPHA;
  }
  const entries = Object.entries(ema).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((s, e) => s + e[1], 0) || 1;
  return entries.slice(0, 3).map(([label, s]) => ({ label, confidence: s / total }));
}

function decayEma() {
  for (const k of Object.keys(ema)) {
    ema[k] *= MISS_DECAY;
    if (ema[k] < 0.005) delete ema[k];
  }
}

function setHands(n, handedness) {
  handsEl.className = 'h' + Math.min(n, 2);
  const hh = handedness && handedness.length ? ' (' + handedness.join('+') + ')' : '';
  if (n === 0) handsEl.textContent = '✋ 0 tangan terdeteksi';
  else if (n === 1) handsEl.textContent = '✋ 1 tangan' + hh + (catEl.value === 'angka' ? ' — angka 11-19 butuh 2 tangan!' : '');
  else handsEl.textContent = '✋✋ 2 tangan' + hh;
}

function setWarn(j) {
  const w = [];
  if (j.dark) w.push('💡 TERLALU GELAP — nyalakan lampu / hadap cahaya');
  if (j.edge) w.push('⚠ tangan terpotong tepi frame — mundur sedikit');
  warnEl.textContent = w.join('   ');
}

function drawLandmarks(j) {
  const ctx = overlay.getContext('2d');
  overlay.width = video.clientWidth; overlay.height = video.clientHeight;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!j.landmarks) return;
  ctx.fillStyle = '#22d3ee';
  for (const hand of j.landmarks) {
    for (const [x, y] of hand) {
      ctx.beginPath();
      ctx.arc(x * overlay.width, y * overlay.height, 3, 0, 6.283);
      ctx.fill();
    }
  }
}

async function sendBlob(blob, live) {
  const fd = new FormData();
  fd.append('file', blob, 'frame.jpg');
  const r = await fetch('/predict?category=' + catEl.value, { method: 'POST', body: fd });
  if (!r.ok) { statusEl.textContent = 'Server error ' + r.status; return; }
  const j = await r.json();
  setHands(j.hands_detected, j.handedness);
  setWarn(j);
  if (live) drawLandmarks(j);
  if (j.hands_detected === 0) {
    if (live) decayEma();
    resultEl.textContent = '–';
    confEl.textContent = 'tangan tidak terdeteksi';
    top3El.textContent = ''; rawEl.textContent = '';
    return;
  }
  if (!live) {
    resultEl.textContent = j.label;
    confEl.textContent = 'confidence ' + (j.confidence * 100).toFixed(1) + '%  ·  ' + j.hands_detected + ' tangan';
    top3El.textContent = 'top: ' + j.top3.map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
    rawEl.textContent = '';
    return;
  }
  const sm = smooth(j.top3);
  resultEl.textContent = sm[0].label;
  confEl.textContent = 'stabil ' + (sm[0].confidence * 100).toFixed(1) + '%';
  top3El.textContent = 'top (halus): ' + sm.map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
  rawEl.textContent = 'frame ini: ' + j.top3.slice(0, 3).map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
}

document.getElementById('upload').onchange = async (e) => {
  const f = e.target.files[0];
  if (f) { statusEl.textContent = 'Memprediksi dari file: ' + f.name; await sendBlob(f, false); }
};

// ===== Kalibrasi =====
const calibBtn = document.getElementById('calibBtn');
const calibTrain = document.getElementById('calibTrain');
const calibReset = document.getElementById('calibReset');
const calibLabel = document.getElementById('calibLabel');
const calibStatus = document.getElementById('calibStatus');

function grabBlob() {
  return new Promise((res) => {
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((b) => res(b), 'image/jpeg', 0.9);
  });
}

calibBtn.onclick = async () => {
  const label = calibLabel.value.trim();
  if (!label) { calibStatus.textContent = 'Isi dulu angkanya (mis. 17).'; return; }
  if (!stream) { calibStatus.textContent = 'Nyalakan kamera dulu.'; return; }
  calibBtn.disabled = true;
  let saved = 0, missed = 0;
  for (let i = 0; i < 15; i++) {
    calibStatus.textContent = `Merekam "${label}" frame ${i+1}/15 — tahan pose!`;
    const blob = await grabBlob();
    const fd = new FormData();
    fd.append('file', blob, 'calib.jpg');
    try {
      const r = await fetch(`/calib/add?label=${encodeURIComponent(label)}&category=${catEl.value}`,
                            { method: 'POST', body: fd });
      const j = await r.json();
      if (j.ok) saved++; else missed++;
    } catch (e) { missed++; }
    await new Promise(r => setTimeout(r, 120));
  }
  const st = await (await fetch(`/calib/status?category=${catEl.value}`)).json();
  const total = Object.entries(st.counts).map(([k,v]) => `${k}:${v}`).sort().join('  ');
  calibStatus.textContent = `"${label}": ${saved} tersimpan, ${missed} gagal (tangan tak terdeteksi). Total kalibrasi -> ${total}`;
  calibBtn.disabled = false;
};

calibTrain.onclick = async () => {
  calibTrain.disabled = true;
  calibStatus.textContent = 'Melatih ulang model dengan data kalibrasi Anda... (±2-3 menit, jangan tutup halaman)';
  try {
    const r = await fetch(`/calib/retrain?category=${catEl.value}`, { method: 'POST' });
    const j = await r.json();
    if (j.ok) {
      calibStatus.textContent = `Selesai dalam ${j.seconds}s — ${j.calib_samples} sampel kalibrasi digabung (total ${j.total_samples}). Model AKTIF, langsung coba!`;
      ema = {};
    } else {
      calibStatus.textContent = 'Gagal: ' + (j.error || JSON.stringify(j));
    }
  } catch (e) { calibStatus.textContent = 'Error: ' + e.message; }
  calibTrain.disabled = false;
};

calibReset.onclick = async () => {
  const label = calibLabel.value.trim();
  const q = label ? `&label=${encodeURIComponent(label)}` : '';
  const r = await fetch(`/calib/reset?category=${catEl.value}${q}`, { method: 'POST' });
  const j = await r.json();
  calibStatus.textContent = `${j.deleted} rekaman kalibrasi dihapus${label ? ` utk "${label}"` : ''}. (Model tidak berubah sampai dilatih ulang.)`;
};
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
