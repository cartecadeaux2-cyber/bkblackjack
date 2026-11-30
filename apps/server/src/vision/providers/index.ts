import { GeminiVisionProvider } from './gemini.js';
import { LocalVisionProvider } from './local.js';
import { OpenAIVisionProvider } from './openai.js';
import type { VisionProvider } from '../types.js';

export function createVisionProvider(): {
  primary: VisionProvider;
  fallback: VisionProvider | null;
  providerName: string;
} {
  const pref = (process.env.VISION_PROVIDER || 'gemini').toLowerCase();
  const geminiKey = process.env.GEMINI_API_KEY || '';
  const openaiKey = process.env.OPENAI_API_KEY || '';
  const geminiModel =
    process.env.VISION_MODEL || process.env.GEMINI_MODEL || 'gemini-2.0-flash';
  const openaiModel = process.env.OPENAI_VISION_MODEL;

  const gemini = geminiKey
    ? new GeminiVisionProvider(geminiKey, geminiModel)
    : null;
  const openai = openaiKey
    ? new OpenAIVisionProvider(openaiKey, openaiModel)
    : null;
  const local = new LocalVisionProvider();

  if (pref === 'openai') {
    return {
      primary: openai ?? gemini ?? local,
      fallback: openai ? gemini : null,
      providerName: (openai ?? gemini ?? local).name,
    };
  }
  if (pref === 'local') {
    return { primary: local, fallback: null, providerName: 'local' };
  }
  // default gemini
  return {
    primary: gemini ?? openai ?? local,
    fallback: gemini ? openai : null,
    providerName: (gemini ?? openai ?? local).name,
  };
}

export { GeminiVisionProvider, OpenAIVisionProvider, LocalVisionProvider };
