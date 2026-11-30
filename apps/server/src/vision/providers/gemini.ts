import { buildUserPrompt, parseVisionJson } from '../schema.js';
import { resolveGeminiModel } from '../geminiModel.js';
import type { VisionProvider, VisionZoneKey } from '../types.js';

/**
 * Gemini Flash via REST. Model from GEMINI_MODEL (see resolveGeminiModel).
 */
export class GeminiVisionProvider implements VisionProvider {
  readonly name = 'gemini';
  readonly model: string;
  private apiKey: string;
  /** Set false after failed probe / 404 / 429 so we stop hammering. */
  private online = true;
  private quotaExceeded = false;
  private lastError = '';

  constructor(apiKey: string, model?: string) {
    this.apiKey = apiKey;
    this.model = model || resolveGeminiModel();
  }

  isReady(): boolean {
    return Boolean(this.apiKey) && this.online && !this.quotaExceeded;
  }

  isQuotaExceeded(): boolean {
    return this.quotaExceeded;
  }

  setOnline(online: boolean, detail = ''): void {
    this.online = online;
    this.lastError = detail;
  }

  setQuotaExceeded(exceeded: boolean, detail = ''): void {
    this.quotaExceeded = exceeded;
    if (exceeded) {
      this.online = false;
      this.lastError = detail || 'GEMINI_QUOTA_EXCEEDED';
    }
  }

  getLastError(): string {
    return this.lastError;
  }

  async analyzeZoneCrop(
    imageBase64: string,
    mimeType: string,
    zone: VisionZoneKey,
  ) {
    if (!this.apiKey) throw new Error('GEMINI_API_KEY missing');
    if (this.quotaExceeded) {
      throw new Error(
        `GEMINI_QUOTA_EXCEEDED — circuit open, no API calls. ${this.lastError}`,
      );
    }
    if (!this.online) {
      throw new Error(
        `VISION OFFLINE — model ${this.model} unavailable${this.lastError ? `: ${this.lastError}` : ''}`,
      );
    }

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
      if (res.status === 404) {
        this.online = false;
        this.lastError = errText.slice(0, 280);
      }
      if (res.status === 429) {
        this.quotaExceeded = true;
        this.online = false;
        this.lastError = errText.slice(0, 280);
      }
      throw new Error(
        `Gemini HTTP ${res.status} model=${this.model} (${httpMs}ms): ${errText.slice(0, 400)}`,
      );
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
        model: this.model,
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
