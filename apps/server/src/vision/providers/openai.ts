import { buildUserPrompt, parseVisionJson, VISION_SYSTEM_PROMPT } from '../schema.js';
import type { VisionProvider, VisionZoneKey } from '../types.js';

export class OpenAIVisionProvider implements VisionProvider {
  readonly name = 'openai';
  readonly model: string;
  private apiKey: string;

  constructor(apiKey: string, model?: string) {
    this.apiKey = apiKey;
    this.model = model || process.env.OPENAI_VISION_MODEL || 'gpt-4o';
  }

  isReady(): boolean {
    return Boolean(this.apiKey);
  }

  async analyzeZoneCrop(
    imageBase64: string,
    mimeType: string,
    zone: VisionZoneKey,
  ) {
    if (!this.apiKey) throw new Error('OPENAI_API_KEY missing');
    const b64 = stripDataUrl(imageBase64);
    const dataUrl = `data:${mimeType || 'image/jpeg'};base64,${b64}`;

    const res = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify({
        model: this.model,
        temperature: 0.1,
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: VISION_SYSTEM_PROMPT },
          {
            role: 'user',
            content: [
              { type: 'text', text: buildUserPrompt(zone) },
              { type: 'image_url', image_url: { url: dataUrl } },
            ],
          },
        ],
      }),
    });

    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw new Error(`OpenAI HTTP ${res.status}: ${errText.slice(0, 300)}`);
    }

    const json = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const text = json.choices?.[0]?.message?.content || '';
    if (!text) throw new Error('OpenAI empty response');
    return parseVisionJson(text, zone, this.name, this.model);
  }
}

function stripDataUrl(s: string): string {
  const i = s.indexOf('base64,');
  return i >= 0 ? s.slice(i + 7) : s;
}
