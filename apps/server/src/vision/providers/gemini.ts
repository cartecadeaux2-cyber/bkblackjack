import { buildUserPrompt, parseVisionJson } from '../schema.js';
import type { VisionProvider, VisionZoneKey } from '../types.js';

/**
 * Gemini Flash via REST. Model: VISION_MODEL || GEMINI_MODEL || gemini-2.0-flash
 */
export class GeminiVisionProvider implements VisionProvider {
  readonly name = 'gemini';
  readonly model: string;
  private apiKey: string;

  constructor(apiKey: string, model?: string) {
    this.apiKey = apiKey;
    this.model =
      model ||
      process.env.VISION_MODEL ||
      process.env.GEMINI_MODEL ||
      'gemini-2.0-flash';
  }

  isReady(): boolean {
    return Boolean(this.apiKey);
  }

  async analyzeZoneCrop(
    imageBase64: string,
    mimeType: string,
    zone: VisionZoneKey,
  ) {
    if (!this.apiKey) throw new Error('GEMINI_API_KEY missing');

    const b64 = stripDataUrl(imageBase64);
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${this.model}:generateContent?key=${encodeURIComponent(this.apiKey)}`;

    const body = {
      contents: [
        {
          role: 'user',
          parts: [
            { text: buildUserPrompt(zone) },
            {
              inline_data: {
                mime_type: mimeType || 'image/jpeg',
                data: b64,
              },
            },
          ],
        },
      ],
      generationConfig: {
        temperature: 0,
        maxOutputTokens: 256,
        responseMimeType: 'application/json',
      },
    };

    const t0 = Date.now();
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const httpMs = Date.now() - t0;
    const errText = res.ok ? '' : await res.text().catch(() => '');

    if (!res.ok) {
      throw new Error(`Gemini HTTP ${res.status} (${httpMs}ms): ${errText.slice(0, 400)}`);
    }

    const json = (await res.json()) as {
      candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
    };
    const text =
      json.candidates?.[0]?.content?.parts?.map((p) => p.text || '').join('') ||
      '';
    if (!text) {
      throw new Error(`Gemini empty response (${httpMs}ms)`);
    }

    const parsed = parseVisionJson(text, zone, this.name, this.model);
    return {
      ...parsed,
      raw: {
        httpStatus: res.status,
        httpMs,
        text,
        parsed: parsed.raw,
      },
    };
  }
}

function stripDataUrl(s: string): string {
  const i = s.indexOf('base64,');
  return i >= 0 ? s.slice(i + 7) : s;
}
