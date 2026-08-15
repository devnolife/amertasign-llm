"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import CameraView from "@/components/CameraView";
import Controls from "@/components/Controls";
import RecognitionPanel from "@/components/RecognitionPanel";
import SentenceComposer from "@/components/SentenceComposer";
import { useHandTracking } from "@/hooks/useHandTracking";
import {
  RecognitionSocket,
  recognizeSequence,
  type SocketStatus,
} from "@/lib/api";
import {
  SEND_INTERVAL_MS,
  SEQ_GAP_FRAMES,
  SEQ_MAX_FRAMES,
  SEQ_MIN_FRAMES,
} from "@/lib/config";
import type { HandLandmarks, Mode, RecognitionResult, Stage } from "@/lib/types";

// Jendela majority-vote agar hasil abjad live tidak berkedip antar-huruf.
const SMOOTH_WINDOW = 5;

// Tahap gestur statis (per-frame): huruf & angka. Kata/kalimat bersifat dinamis.
const isStaticStage = (stage: Stage) => stage === "abjad" || stage === "angka";

export default function SignRecognizer() {
  const [mode, setMode] = useState<Mode>("BISINDO");
  const [stage, setStage] = useState<Stage>("abjad");
  const [socketStatus, setSocketStatus] = useState<SocketStatus>("closed");
  const [result, setResult] = useState<RecognitionResult | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [gloss, setGloss] = useState<string[]>([]);

  const socketRef = useRef<RecognitionSocket | null>(null);
  const modeRef = useRef<Mode>(mode);
  const stageRef = useRef<Stage>(stage);
  const lastSendRef = useRef(0);
  const smoothBufRef = useRef<{ text: string; confidence: number }[]>([]);

  // Buffer segmentasi untuk mode kata/kalimat.
  const seqBufferRef = useRef<HandLandmarks[][]>([]);
  const gapRef = useRef(0);
  const inflightRef = useRef(false);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  useEffect(() => {
    stageRef.current = stage;
  }, [stage]);

  const resetSegmentation = useCallback(() => {
    seqBufferRef.current = [];
    gapRef.current = 0;
    smoothBufRef.current = [];
    setCapturing(false);
  }, []);

  // Stabilkan hasil streaming statis (abjad/angka): tampilkan label mayoritas
  // dari beberapa frame terakhir (mengurangi kedipan antar-label saat transisi).
  const handleStreamResult = useCallback((res: RecognitionResult) => {
    if (!isStaticStage(stageRef.current) || !res.model_loaded || !res.text) {
      smoothBufRef.current = [];
      setResult(res);
      return;
    }
    const buf = smoothBufRef.current;
    buf.push({ text: res.text, confidence: res.confidence });
    if (buf.length > SMOOTH_WINDOW) buf.shift();

    const tally = new Map<string, { count: number; confSum: number }>();
    for (const item of buf) {
      const t = tally.get(item.text) ?? { count: 0, confSum: 0 };
      t.count += 1;
      t.confSum += item.confidence;
      tally.set(item.text, t);
    }
    let bestLabel = res.text;
    let best = { count: 0, confSum: 0 };
    for (const [labelKey, t] of tally) {
      if (t.count > best.count) {
        bestLabel = labelKey;
        best = t;
      }
    }
    setResult({
      ...res,
      text: bestLabel,
      confidence: best.count > 0 ? best.confSum / best.count : res.confidence,
      // Hint dihitung server untuk label frame terakhir; sembunyikan bila
      // label yang ditampilkan (hasil majority-vote) berbeda.
      expected_hands: bestLabel === res.text ? res.expected_hands : null,
      hand_hint: bestLabel === res.text ? res.hand_hint : null,
    });
  }, []);

  const handleStageChange = useCallback(
    (next: Stage) => {
      resetSegmentation();
      setResult(null);
      setStage(next);
    },
    [resetSegmentation],
  );

  // Kenali segmen gestur; untuk kata -> tampilkan hasil, untuk kalimat -> append gloss.
  const finalizeSegment = useCallback(async () => {
    const frames = seqBufferRef.current;
    seqBufferRef.current = [];
    gapRef.current = 0;
    setCapturing(false);
    if (frames.length < SEQ_MIN_FRAMES || inflightRef.current) return;
    inflightRef.current = true;
    try {
      // Mode kalimat memakai model kata untuk mengenali tiap isyarat.
      const res = await recognizeSequence(modeRef.current, "kata", frames);
      setResult(res);
      if (stageRef.current === "kalimat" && res.text) {
        setGloss((prev) => [...prev, res.text]);
      }
    } catch {
      /* backend mungkin belum jalan / model belum ada */
    } finally {
      inflightRef.current = false;
    }
  }, []);

  const handleFrame = useCallback(
    (hands: HandLandmarks[], now: number) => {
      const currentStage = stageRef.current;

      // Tahap statis (abjad/angka): streaming per-frame via WebSocket.
      if (isStaticStage(currentStage)) {
        if (now - lastSendRef.current < SEND_INTERVAL_MS) return;
        lastSendRef.current = now;
        socketRef.current?.send({
          mode: modeRef.current,
          stage: currentStage,
          hands,
          timestamp: now,
        });
        return;
      }

      // Mode kata & kalimat: segmentasi berbasis kehadiran tangan.
      if (hands.length > 0) {
        gapRef.current = 0;
        if (seqBufferRef.current.length < SEQ_MAX_FRAMES) {
          seqBufferRef.current.push(hands);
          setCapturing(true);
        } else {
          void finalizeSegment();
        }
      } else if (seqBufferRef.current.length > 0) {
        gapRef.current += 1;
        if (gapRef.current >= SEQ_GAP_FRAMES) {
          void finalizeSegment();
        }
      }
    },
    [finalizeSegment],
  );

  const tracking = useHandTracking({ onFrame: handleFrame });

  const startCamera = useCallback(async () => {
    const socket = new RecognitionSocket(handleStreamResult, setSocketStatus);
    socket.connect();
    socketRef.current = socket;
    resetSegmentation();
    await tracking.start();
  }, [tracking, resetSegmentation, handleStreamResult]);

  const stopCamera = useCallback(() => {
    tracking.stop();
    socketRef.current?.close();
    socketRef.current = null;
    resetSegmentation();
    setResult(null);
  }, [tracking, resetSegmentation]);

  const toggleCamera = useCallback(() => {
    if (tracking.cameraOn) stopCamera();
    else void startCamera();
  }, [tracking.cameraOn, startCamera, stopCamera]);

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_360px]">
      <CameraView tracking={tracking} />

      <div className="flex flex-col gap-6">
        <Controls
          mode={mode}
          stage={stage}
          cameraOn={tracking.cameraOn}
          loading={tracking.loading}
          socketStatus={socketStatus}
          onModeChange={setMode}
          onStageChange={handleStageChange}
          onToggleCamera={toggleCamera}
        />

        {stage === "kalimat" ? (
          <SentenceComposer
            mode={mode}
            gloss={gloss}
            onClear={() => setGloss([])}
            onRemoveLast={() => setGloss((prev) => prev.slice(0, -1))}
          />
        ) : (
          <RecognitionPanel
            result={result}
            handsDetected={tracking.handsDetected}
            capturing={stage === "kata" && capturing}
          />
        )}
      </div>
    </div>
  );
}
