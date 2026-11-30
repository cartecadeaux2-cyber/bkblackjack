import type { Rank } from '@bk/shared';
import {
  cardCode,
  letterToSuit,
  type VisionCard,
  type VisionZoneKey,
  type VisionZoneResult,
  type VisionZoneStatus,
} from './types.js';

const RANKS: Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];

/**
 * Prompt for a TIGHT card-face crop (not full table).
 * Image is already cropped to one card — read corner index only.
 */
export const VISION_PROMPT = `This image is a CLOSE-UP of ONE standard playing card face (already cropped).
Read the rank and suit from the card INDEX in a corner (letter/number + suit symbol).
Return JSON only.
Ranks: A,2,3,4,5,6,7,8,9,10,J,Q,K
Suits: S=spades, H=hearts, D=diamonds, C=clubs
French index letters map: V→J, D→Q, R→K (still output J/Q/K).
If the face is readable: {"cards":[{"rank":"Q","suit":"C","confidence":0.95}],"status":"cards","confidence":0.95}
If blurry/unreadable: {"cards":[],"status":"unclear","confidence":0.2}
Do NOT return status empty when a card face fills most of the image.
Never invent. One card max.`;

export function buildUserPrompt(_zone: VisionZoneKey): string {
  return VISION_PROMPT;
}

/** @deprecated keep export name for providers */
export const VISION_SYSTEM_PROMPT = VISION_PROMPT;

export function parseVisionJson(
  text: string,
  zone: VisionZoneKey,
  provider: string,
  model: string,
): Omit<VisionZoneResult, 'latencyMs'> {
  const cleaned = text
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();

  let raw: unknown;
  try {
    raw = JSON.parse(cleaned);
  } catch {
    const m = cleaned.match(/\{[\s\S]*\}/);
    if (!m) {
      return {
        zone,
        status: 'unclear',
        cards: [],
        confidence: 0,
        provider,
        model,
        raw: { parseError: true, text: cleaned.slice(0, 500) },
      };
    }
    try {
      raw = JSON.parse(m[0]);
    } catch {
      return {
        zone,
        status: 'unclear',
        cards: [],
        confidence: 0,
        provider,
        model,
        raw: { parseError: true, text: cleaned.slice(0, 500) },
      };
    }
  }

  return validateVisionPayload(raw, zone, provider, model);
}

export function validateVisionPayload(
  raw: unknown,
  zone: VisionZoneKey,
  provider: string,
  model: string,
): Omit<VisionZoneResult, 'latencyMs'> {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Vision response not an object');
  }
  const obj = raw as Record<string, unknown>;
  let status = String(obj.status || '').toLowerCase() as VisionZoneStatus;
  if (status !== 'empty' && status !== 'cards' && status !== 'unclear') {
    status = Array.isArray(obj.cards) && obj.cards.length ? 'cards' : 'empty';
  }

  const cardsIn = Array.isArray(obj.cards) ? obj.cards : [];
  const cards: VisionCard[] = [];
  for (const c of cardsIn) {
    const parsed = parseOneCard(c);
    if (parsed) cards.push(parsed);
  }

  if (status === 'cards' && cards.length === 0) status = 'unclear';
  if (status === 'empty') cards.length = 0;

  let confidence = Number(obj.confidence);
  if (!Number.isFinite(confidence)) {
    confidence =
      cards.length > 0
        ? cards.reduce((s, c) => s + c.confidence, 0) / cards.length
        : status === 'empty'
          ? 0.9
          : 0.2;
  }
  confidence = Math.max(0, Math.min(1, confidence));

  return { zone, status, cards, confidence, provider, model, raw };
}

function parseOneCard(c: unknown): VisionCard | null {
  if (!c || typeof c !== 'object') {
    if (typeof c === 'string') return parseCode(c);
    return null;
  }
  const o = c as Record<string, unknown>;
  if (typeof o.code === 'string') {
    const fromCode = parseCode(o.code);
    if (fromCode) {
      const conf = Number(o.confidence);
      if (Number.isFinite(conf)) fromCode.confidence = clamp01(conf);
      return fromCode;
    }
  }
  const rankRaw = normalizeRankToken(String(o.rank || ''));
  const suitRaw = String(o.suit || '').toUpperCase();
  const rank = RANKS.includes(rankRaw as Rank) ? (rankRaw as Rank) : null;
  const suit = letterToSuit(suitRaw) ?? null;
  if (!rank || !suit) return null;
  const conf = Number(o.confidence);
  return {
    rank,
    suit,
    code: cardCode(rank, suit),
    confidence: Number.isFinite(conf) ? clamp01(conf) : 0.7,
  };
}

function parseCode(code: string): VisionCard | null {
  const cleaned = code.trim().toUpperCase().replace(/[^A-Z0-9]/g, '');
  // Accept French face letters in codes: DC → QC, VC → JC, RC → KC
  const fr = cleaned
    .replace(/^V([SHDC])$/, 'J$1')
    .replace(/^D([SHDC])$/, 'Q$1')
    .replace(/^R([SHDC])$/, 'K$1');
  const m = fr.match(/^(10|[A2-9JQK])([SHDC])$/);
  if (!m) return null;
  const rank = m[1] as Rank;
  const suit = letterToSuit(m[2]);
  if (!suit || !RANKS.includes(rank)) return null;
  return { rank, suit, code: `${rank}${m[2]}`, confidence: 0.75 };
}

/** Map French / verbose rank tokens → A..K */
function normalizeRankToken(raw: string): string {
  const t = raw.trim().toUpperCase();
  if (RANKS.includes(t as Rank)) return t;
  if (t === 'V' || t === 'VALET' || t === 'JACK') return 'J';
  if (t === 'D' || t === 'DAME' || t === 'QUEEN') return 'Q';
  if (t === 'R' || t === 'ROI' || t === 'KING') return 'K';
  if (t === 'AS' || t === 'ACE') return 'A';
  if (t === '10' || t === 'T') return '10';
  return t;
}

function clamp01(n: number): number {
  return Math.max(0, Math.min(1, n));
}
