import { useCallback, useEffect, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import { VisionPipeline, type Point2D } from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';

export function CameraPage() {
  const { sessionId = '' } = useParams();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const pipelineRef = useRef<VisionPipeline | null>(null);
  const rafRef = useRef<number>(0);
  const [running, setRunning] = useState(false);
  const [metrics, setMetrics] = useState({ fps: 0, latencyMs: 0, detections: 0, tracks: 0 });
  const [calibrated, setCalibrated] = useState(false);
  const [diag, setDiag] = useState('Idle');
  const [corners, setCorners] = useState<[Point2D, Point2D, Point2D, Point2D] | null>(null);
  const dragIndex = useRef<number | null>(null);

  const { connected, emitCard, emitMarker, emitMetrics, emitCalibration } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    return () => {
      cancelAnimationFrame(rafRef.current);
      pipelineRef.current = null;
    };
  }, []);

  const startCamera = useCallback(async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
      audio: false,
    });
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
    }
    setRunning(true);
  }, []);

  useEffect(() => {
    if (!running) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const overlay = overlayRef.current!;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const octx = overlay.getContext('2d')!;
    let lastMetricsEmit = 0;

    const loop = () => {
      rafRef.current = requestAnimationFrame(loop);
      if (video.readyState < 2) return;

      const targetW = 480;
      const scale = targetW / video.videoWidth;
      const w = targetW;
      const h = Math.round(video.videoHeight * scale);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        overlay.width = w;
        overlay.height = h;
      }
      ctx.drawImage(video, 0, 0, w, h);
      const frame = ctx.getImageData(0, 0, w, h);
      const pipe = pipelineRef.current;
      if (!pipe) return;

      // Auto-calibrate once if not yet done
      if (!pipe.getCalibration() && corners) {
        pipe.calibrateFromCorners(corners, { width: w, height: h });
        setCalibrated(true);
      }

      const result = pipe.processFrame(frame);
      setMetrics({
        fps: result.metrics.fps,
        latencyMs: result.metrics.latencyMs,
        detections: result.metrics.detections,
        tracks: result.metrics.tracks,
      });

      // Overlay
      octx.clearRect(0, 0, w, h);
      if (corners) {
        octx.strokeStyle = '#d4b56a';
        octx.lineWidth = 2;
        octx.beginPath();
        octx.moveTo(corners[0].x, corners[0].y);
        for (let i = 1; i < 4; i++) octx.lineTo(corners[i].x, corners[i].y);
        octx.closePath();
        octx.stroke();
        corners.forEach((c, i) => {
          octx.fillStyle = '#d4b56a';
          octx.beginPath();
          octx.arc(c.x, c.y, 8, 0, Math.PI * 2);
          octx.fill();
          octx.fillStyle = '#000';
          octx.font = '12px sans-serif';
          octx.fillText(String(i + 1), c.x - 3, c.y + 4);
        });
      }

      const cal = pipe.getCalibration();
      if (cal) {
        octx.strokeStyle = 'rgba(61,155,110,0.7)';
        for (const [zone, rect] of Object.entries(cal.zones)) {
          if (!rect || zone.startsWith('BET_')) continue;
          // project table rect corners roughly via inverse H center only — draw bbox via transform of corners
          const pts = [
            { x: rect.x, y: rect.y },
            { x: rect.x + rect.w, y: rect.y },
            { x: rect.x + rect.w, y: rect.y + rect.h },
            { x: rect.x, y: rect.y + rect.h },
          ].map((p) => {
            const H = cal.inverseHomography;
            const x = H[0] * p.x + H[1] * p.y + H[2];
            const y = H[3] * p.x + H[4] * p.y + H[5];
            const ww = H[6] * p.x + H[7] * p.y + H[8];
            return { x: x / ww, y: y / ww };
          });
          octx.beginPath();
          octx.moveTo(pts[0].x, pts[0].y);
          pts.slice(1).forEach((p) => octx.lineTo(p.x, p.y));
          octx.closePath();
          octx.stroke();
          octx.fillStyle = 'rgba(232,240,234,0.85)';
          octx.font = '11px Outfit, sans-serif';
          octx.fillText(zone.replace('PLAYER_', 'P'), pts[0].x + 4, pts[0].y + 14);
        }
      }

      for (const t of result.cards) {
        octx.strokeStyle =
          t.status === 'CONFIRMED'
            ? '#3d9b6e'
            : t.status === 'NEEDS_CONFIRMATION'
              ? '#c45c5c'
              : '#d4b56a';
        octx.strokeRect(t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h);
        const label = t.lastKnownCard
          ? `${t.lastKnownCard.rank}${t.lastKnownCard.suit[0]} ${Math.round(t.confidence * 100)}%`
          : `${t.status}`;
        octx.fillStyle = 'rgba(0,0,0,0.65)';
        octx.fillRect(t.bbox.x, t.bbox.y - 16, Math.min(140, t.bbox.w), 16);
        octx.fillStyle = '#e8f0ea';
        octx.font = '11px monospace';
        octx.fillText(`${t.trackingId} ${label}`, t.bbox.x + 2, t.bbox.y - 4);
      }

      for (const ev of result.events) {
        if (ev.type === 'CARD_UPDATE') {
          setDiag(
            `Card ${ev.status} ${ev.zone} ${ev.rank ?? '?'}${ev.suit ?? ''} conf ${Math.round(ev.confidence * 100)}% id ${ev.trackingId}`,
          );
          emitCard(ev);
        } else if (ev.type === 'MARKER_ACTION') {
          setDiag(`Marker ${ev.action} ${ev.zone}`);
          emitMarker(ev);
        }
      }

      const now = Date.now();
      if (now - lastMetricsEmit > 1000) {
        emitMetrics(result.metrics.fps, result.metrics.latencyMs);
        lastMetricsEmit = now;
      }
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [running, corners, emitCard, emitMarker, emitMetrics]);

  function onPointer(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!corners) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * e.currentTarget.width;
    const y = ((e.clientY - rect.top) / rect.height) * e.currentTarget.height;
    if (e.type === 'pointerdown') {
      let best = 0;
      let bestD = Infinity;
      corners.forEach((c, i) => {
        const d = Math.hypot(c.x - x, c.y - y);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      });
      if (bestD < 28) {
        dragIndex.current = best;
        e.currentTarget.setPointerCapture(e.pointerId);
      }
    } else if (e.type === 'pointermove' && dragIndex.current != null) {
      const next = [...corners] as [Point2D, Point2D, Point2D, Point2D];
      next[dragIndex.current] = { x, y };
      setCorners(next);
    } else if (e.type === 'pointerup') {
      dragIndex.current = null;
    }
  }

  function doCalibrate() {
    const pipe = pipelineRef.current;
    const canvas = canvasRef.current;
    if (!pipe || !canvas) return;
    let c = corners;
    if (!c) {
      const frame = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height);
      pipe.autoCalibrate(frame);
      const suggested = [
        { x: canvas.width * 0.08, y: canvas.height * 0.08 },
        { x: canvas.width * 0.92, y: canvas.height * 0.08 },
        { x: canvas.width * 0.92, y: canvas.height * 0.92 },
        { x: canvas.width * 0.08, y: canvas.height * 0.92 },
      ] as [Point2D, Point2D, Point2D, Point2D];
      setCorners(suggested);
      c = suggested;
    }
    const cal = pipe.calibrateFromCorners(c, {
      width: canvas.width,
      height: canvas.height,
    });
    if (cal) {
      setCalibrated(true);
      setDiag('Calibration OK');
      emitCalibration({
        homography: cal.homography,
        zones: cal.zones,
        imageSize: cal.imageSize,
      });
      pipe.resetTracking();
    } else {
      setDiag('Calibration échouée');
    }
  }

  return (
    <div className="camera-shell">
      <h1>CAMERA CONNECTED</h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          SESSION {sessionId.toUpperCase()}
        </span>
      </div>

      <div className="video-wrap">
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} style={{ display: 'none' }} />
        <canvas
          ref={overlayRef}
          className="overlay"
          onPointerDown={onPointer}
          onPointerMove={onPointer}
          onPointerUp={onPointer}
        />
      </div>

      <div className="metrics">
        <div>
          FPS
          <strong>{metrics.fps || '—'}</strong>
        </div>
        <div>
          LATENCE
          <strong>{metrics.latencyMs ? `${metrics.latencyMs} ms` : '—'}</strong>
        </div>
        <div>
          DETECTIONS
          <strong>{metrics.detections}</strong>
        </div>
        <div>
          TRACKS
          <strong>{metrics.tracks}</strong>
        </div>
      </div>

      <p style={{ margin: 0, color: 'var(--muted)', fontSize: '0.85rem' }}>{diag}</p>
      <p style={{ margin: 0, color: calibrated ? 'var(--ok)' : 'var(--gold)', fontSize: '0.85rem' }}>
        {calibrated
          ? 'Table calibrée — ROI actives'
          : 'Ajustez les 4 coins puis CALIBRER'}
      </p>

      <div className="actions">
        {!running && (
          <button className="btn btn-primary" onClick={() => void startCamera()}>
            Démarrer caméra
          </button>
        )}
        <button className="btn" onClick={doCalibrate}>
          CALIBRER
        </button>
        <button
          className="btn"
          onClick={() => {
            pipelineRef.current?.resetTracking();
            setDiag('Tracking reset — test détection');
          }}
        >
          TEST DÉTECTION
        </button>
        <button
          className="btn btn-ghost"
          onClick={() => {
            setCalibrated(false);
            setCorners(null);
            pipelineRef.current?.setCalibration(null);
            setDiag('Recalibration requise');
          }}
        >
          RECALIBRER
        </button>
      </div>
    </div>
  );
}
