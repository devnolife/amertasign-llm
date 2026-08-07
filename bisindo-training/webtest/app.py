"""Web test BISINDO — inference di server, browser di laptop via SSH tunnel.

Jalankan:
  cd ~/bisindo-training/webtest
  ../.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

from hand_detector import HandDetector  # noqa: E402
from normalize import frame_to_features  # noqa: E402

MODELS = {}
for cat in ("huruf", "angka"):
    p = BASE / "models" / f"bisindo_{cat}.joblib"
    if p.exists():
        MODELS[cat] = joblib.load(p)

detector = HandDetector()
detector_lock = threading.Lock()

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
        hands = detector.detect_bgr(bgr)
    if not hands:
        return {"hands_detected": 0, "label": None, "confidence": 0.0, "top3": []}

    feats = frame_to_features(hands).reshape(1, -1)
    bundle = MODELS[category]
    clf = bundle["clf"]
    labels = [str(x) for x in bundle["labels"]]
    proba = clf.predict_proba(feats)[0]
    order = np.argsort(proba)[::-1]
    top = [{"label": labels[i], "confidence": round(float(proba[i]), 4)} for i in order[:5]]
    return {
        "hands_detected": len(hands),
        "label": top[0]["label"],
        "confidence": top[0]["confidence"],
        "top3": top,
    }


PAGE = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BISINDO Web Test</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0;
         display: flex; flex-direction: column; align-items: center; gap: 16px; padding: 24px; }
  h1 { margin: 0; font-size: 1.3rem; }
  video { border-radius: 12px; background: #000; max-width: 100%; }
  #result { font-size: 6rem; font-weight: 800; min-height: 7rem; line-height: 1; }
  #conf { color: #94a3b8; }
  #top3 { color: #64748b; font-size: .9rem; }
  #raw { color: #475569; font-size: .8rem; min-height: 1rem; }
  select, button, input { font-size: 1rem; padding: 8px 14px; border-radius: 8px; border: 1px solid #334155;
           background: #1e293b; color: #e2e8f0; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; justify-content: center; }
  .muted { color: #64748b; font-size: .85rem; }
</style>
</head>
<body>
<h1>Tes Model BISINDO — <span id="mode">Huruf</span></h1>
<div class="row">
  <label>Kategori:
    <select id="category">
      <option value="huruf" selected>Huruf (A–Z)</option>
      <option value="angka">Angka</option>
    </select>
  </label>
  <button id="toggle">Mulai Kamera</button>
  <label>atau upload: <input type="file" id="upload" accept="image/*"></label>
</div>
<video id="video" width="480" height="360" autoplay playsinline muted></video>
<div id="result">–</div>
<div id="conf"></div>
<div id="top3"></div>
<div id="raw"></div>
<div class="muted" id="status">Kamera belum aktif. Klik "Mulai Kamera" lalu peragakan isyarat.</div>
<canvas id="canvas" width="640" height="480" hidden></canvas>
<script>
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const resultEl = document.getElementById('result');
const confEl = document.getElementById('conf');
const top3El = document.getElementById('top3');
const statusEl = document.getElementById('status');
const catEl = document.getElementById('category');
const toggleBtn = document.getElementById('toggle');
const rawEl = document.getElementById('raw');
let stream = null, timer = null, busy = false;
// Temporal smoothing: exponential moving average skor per label
let ema = {};            // label -> skor
const EMA_ALPHA = 0.25;  // ~8 frame efektif
const MISS_DECAY = 0.7;  // peluruhan saat tangan tidak terdeteksi

catEl.onchange = () => {
  document.getElementById('mode').textContent = catEl.options[catEl.selectedIndex].text.split(' ')[0];
  ema = {};
};

toggleBtn.onclick = async () => {
  if (stream) { stop(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    ema = {};
    toggleBtn.textContent = 'Stop Kamera';
    statusEl.textContent = 'Kamera aktif — hasil dihaluskan lintas beberapa frame (tahan pose ±1 detik).';
    timer = setInterval(captureAndSend, 250);
  } catch (e) { statusEl.textContent = 'Gagal akses kamera: ' + e.message; }
};

function stop() {
  if (timer) clearInterval(timer);
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; timer = null;
  video.srcObject = null;
  toggleBtn.textContent = 'Mulai Kamera';
  statusEl.textContent = 'Kamera dihentikan.';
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
  // EMA: naikkan skor label yang muncul, luruhkan sisanya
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

async function sendBlob(blob, live) {
  const fd = new FormData();
  fd.append('file', blob, 'frame.jpg');
  const r = await fetch('/predict?category=' + catEl.value, { method: 'POST', body: fd });
  if (!r.ok) { statusEl.textContent = 'Server error ' + r.status; return; }
  const j = await r.json();
  if (j.hands_detected === 0) {
    if (live) decayEma();
    resultEl.textContent = '–';
    confEl.textContent = 'tangan tidak terdeteksi';
    top3El.textContent = ''; rawEl.textContent = '';
    return;
  }
  if (!live) {
    // Upload file: tampilkan hasil mentah tanpa smoothing
    resultEl.textContent = j.label;
    confEl.textContent = 'confidence ' + (j.confidence * 100).toFixed(1) + '%  ·  ' + j.hands_detected + ' tangan';
    top3El.textContent = 'top: ' + j.top3.map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
    rawEl.textContent = '';
    return;
  }
  const sm = smooth(j.top3);
  resultEl.textContent = sm[0].label;
  confEl.textContent = 'stabil ' + (sm[0].confidence * 100).toFixed(1) + '%  ·  ' + j.hands_detected + ' tangan';
  top3El.textContent = 'top (halus): ' + sm.map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
  rawEl.textContent = 'frame ini: ' + j.top3.slice(0, 3).map(t => t.label + ' ' + (t.confidence * 100).toFixed(0) + '%').join('  ');
}

document.getElementById('upload').onchange = async (e) => {
  const f = e.target.files[0];
  if (f) { statusEl.textContent = 'Memprediksi dari file: ' + f.name; await sendBlob(f, false); }
};
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE
