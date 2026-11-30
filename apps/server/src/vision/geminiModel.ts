/**
 * Single source for Gemini model id.
 * Prefer GEMINI_MODEL; VISION_MODEL kept as alias.
 */
export const DEFAULT_GEMINI_MODEL = 'gemini-3.8-flash';

const OBSOLETE = [/gemini-2\.0-flash/i, /gemini-1\.5-flash/i];

export function resolveGeminiModel(): string {
  const raw = (
    process.env.GEMINI_MODEL ||
    process.env.VISION_MODEL ||
    DEFAULT_GEMINI_MODEL
  )
    .trim()
    .replace(/^models\//, '');

  if (OBSOLETE.some((re) => re.test(raw))) {
    console.warn(
      `[vision] Obsolete Gemini model "${raw}" rejected → ${DEFAULT_GEMINI_MODEL}. Set GEMINI_MODEL in env.`,
    );
    return DEFAULT_GEMINI_MODEL;
  }
  return raw || DEFAULT_GEMINI_MODEL;
}

/** GET models/{id} — confirms the key can use this model. */
export async function probeGeminiModel(
  apiKey: string,
  model: string,
): Promise<{ available: boolean; status: 'AVAILABLE' | 'ERROR'; detail: string }> {
  if (!apiKey) {
    return { available: false, status: 'ERROR', detail: 'GEMINI_API_KEY missing' };
  }
  const id = model.replace(/^models\//, '');
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(id)}?key=${encodeURIComponent(apiKey)}`;
  try {
    const res = await fetch(url);
    if (res.ok) {
      return { available: true, status: 'AVAILABLE', detail: 'ok' };
    }
    const text = await res.text().catch(() => '');
    return {
      available: false,
      status: 'ERROR',
      detail: `HTTP ${res.status}: ${text.slice(0, 280)}`,
    };
  } catch (err) {
    return {
      available: false,
      status: 'ERROR',
      detail: err instanceof Error ? err.message : String(err),
    };
  }
}
