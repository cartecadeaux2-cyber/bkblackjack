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

export const VISION_SYSTEM_PROMPT = `You are a playing-card reader for a physical Blackjack table camera.
You receive ONE cropped photo of a single table zone (dealer or one player).
Return ONLY valid JSON matching the schema. Do not invent cards.
Only report cards whose rank AND suit are clearly visible in the image.
If no cards are visible, return empty cards with status "empty".
If something looks like a card but is unreadable, return status "unclear" and cards [].
Ranks: A,2,3,4,5,6,7,8,9,10,J,Q,K
Suits letters: S=spades, H=hearts, D=diamonds, C=clubs
Order cards left-to-right / bottom-to-top as visible on the table.
Never guess. Never add narrative text outside JSON.`;

export function buildUserPrompt(zone: VisionZoneKey): string {
  return `Analyze this Blackjack zone crop: ${zone}.
Respond with JSON only:
{
  "zone": "${zone}",
  "status": "empty" | "cards" | "unclear",
  "cards": [ { "rank": "A|2|...|K", "suit": "S|H|D|C", "confidence": 0.0 } ],
  "confidence": 0.0
}`;
}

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
    // try extract first {...}
    const m = cleaned.match(/\{[\s\S]*\}/);
    if (!m) {
      return {
        zone,
        status: 'unclear',
        cards: [],
        confidence: 0,
        provider,
        model,
        raw: { parseError: true, text: cleaned.slice(0, 400) },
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
        raw: { parseError: true, text: cleaned.slice(0, 400) },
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
  if (status === 'empty') {
    // force empty list
    cards.length = 0;
  }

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

  return {
    zone,
    status,
    cards,
    confidence,
    provider,
    model,
    raw,
  };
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
  const rankRaw = String(o.rank || '').toUpperCase();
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
  const m = code.trim().toUpperCase().match(/^(10|[A2-9JQK])([SHDC])$/);
  if (!m) return null;
  const rank = m[1] as Rank;
  const suit = letterToSuit(m[2]);
  if (!suit || !RANKS.includes(rank)) return null;
  return { rank, suit, code: `${rank}${m[2]}`, confidence: 0.75 };
}

function clamp01(n: number): number {
  return Math.max(0, Math.min(1, n));
}
