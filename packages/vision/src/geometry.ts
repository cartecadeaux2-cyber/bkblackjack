import type { Point2D, Rect } from './types.js';

export type { Point2D, Rect };

/** Multiply 3x3 (row-major) by point in homogeneous coords. */
export function transformPoint(H: number[], p: Point2D): Point2D {
  const x = H[0] * p.x + H[1] * p.y + H[2];
  const y = H[3] * p.x + H[4] * p.y + H[5];
  const w = H[6] * p.x + H[7] * p.y + H[8];
  return { x: x / w, y: y / w };
}

export function invertHomography3x3(H: number[]): number[] | null {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h;
  const B = c * h - b * i;
  const C = b * f - c * e;
  const D = f * g - d * i;
  const E = a * i - c * g;
  const F = c * d - a * f;
  const G = d * h - e * g;
  const Hh = b * g - a * h;
  const I = a * e - b * d;
  const det = a * A + b * D + c * G;
  if (Math.abs(det) < 1e-12) return null;
  const invDet = 1 / det;
  return [
    A * invDet,
    B * invDet,
    C * invDet,
    D * invDet,
    E * invDet,
    F * invDet,
    G * invDet,
    Hh * invDet,
    I * invDet,
  ];
}

/**
 * 4-point homography (OpenCV-style getPerspectiveTransform).
 * Solves 8x8 system with h22 = 1.
 */
export function computeHomography(src: Point2D[], dst: Point2D[]): number[] | null {
  if (src.length < 4 || dst.length < 4) return null;

  // A (8x8) * h(8) = b(8), h = [h00,h01,h02,h10,h11,h12,h20,h21], h22=1
  const A: number[][] = Array.from({ length: 8 }, () => Array(8).fill(0));
  const b: number[] = Array(8).fill(0);

  for (let i = 0; i < 4; i++) {
    const { x, y } = src[i];
    const u = dst[i].x;
    const v = dst[i].y;
    const r1 = i * 2;
    const r2 = i * 2 + 1;
    A[r1][0] = x;
    A[r1][1] = y;
    A[r1][2] = 1;
    A[r1][6] = -u * x;
    A[r1][7] = -u * y;
    b[r1] = u;

    A[r2][3] = x;
    A[r2][4] = y;
    A[r2][5] = 1;
    A[r2][6] = -v * x;
    A[r2][7] = -v * y;
    b[r2] = v;
  }

  const h8 = solveLinearSystem(A, b);
  if (!h8) return null;
  return [h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1];
}

function solveLinearSystem(Ain: number[][], bin: number[]): number[] | null {
  const n = bin.length;
  const M = Ain.map((row, i) => [...row, bin[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

export function pointInRect(p: Point2D, r: Rect): boolean {
  return p.x >= r.x && p.y >= r.y && p.x <= r.x + r.w && p.y <= r.y + r.h;
}

export function iou(a: Rect, b: Rect): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union <= 0 ? 0 : inter / union;
}

export function centroid(r: Rect): Point2D {
  return { x: r.x + r.w / 2, y: r.y + r.h / 2 };
}

export function distance(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Default table layout in normalized virtual coords (0..1000 x 0..700) for 4×A4 felt. */
export function defaultTableZones(): {
  tableSize: { width: number; height: number };
  zones: Record<string, Rect>;
} {
  // Large zones: cards anywhere inside P1/P2/P3/DEALER (4×A4 felt).
  const tableSize = { width: 1000, height: 700 };
  return {
    tableSize,
    zones: {
      DEALER: { x: 80, y: 20, w: 840, h: 220 },
      PLAYER_1: { x: 20, y: 250, w: 310, h: 260 },
      PLAYER_2: { x: 345, y: 250, w: 310, h: 260 },
      PLAYER_3: { x: 670, y: 250, w: 310, h: 260 },
      BET_1: { x: 80, y: 530, w: 180, h: 120 },
      BET_2: { x: 410, y: 530, w: 180, h: 120 },
      BET_3: { x: 740, y: 530, w: 180, h: 120 },
    },
  };
}
