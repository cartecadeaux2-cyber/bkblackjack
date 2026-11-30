import type { VisionProvider, VisionZoneKey } from '../types.js';

/**
 * Offline stub — never invents cards. Returns unclear so the UI
 * never pretends a card was read without a real vision provider.
 */
export class LocalVisionProvider implements VisionProvider {
  readonly name = 'local';
  readonly model = 'none';

  isReady(): boolean {
    return true;
  }

  async analyzeZoneCrop(
    _imageBase64: string,
    _mimeType: string,
    zone: VisionZoneKey,
  ) {
    return {
      zone,
      status: 'unclear' as const,
      cards: [],
      confidence: 0,
      provider: this.name,
      model: this.model,
      raw: {
        note: 'Local provider cannot identify cards. Set GEMINI_API_KEY or OPENAI_API_KEY.',
      },
    };
  }
}
