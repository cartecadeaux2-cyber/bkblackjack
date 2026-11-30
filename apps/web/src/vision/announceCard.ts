/** Spoken value only — one short utterance per confirmed card. */
const RANK_SPEECH: Record<string, string> = {
  A: 'As',
  '2': '2',
  '3': '3',
  '4': '4',
  '5': '5',
  '6': '6',
  '7': '7',
  '8': '8',
  '9': '9',
  '10': '10',
  J: 'Valet',
  Q: 'Dame',
  K: 'Roi',
};

const spokenIds = new Set<string>();

/** Announce rank once per cardInstanceId (or label key). French voice if available. */
export function announceCardOnce(
  cardInstanceId: string,
  labelOrRank: string,
): void {
  if (!cardInstanceId || spokenIds.has(cardInstanceId)) return;
  spokenIds.add(cardInstanceId);

  const rank = labelOrRank === '??' ? null : labelOrRank.replace(/[SHDC]$/, '');
  if (!rank || rank === '??') return;
  const text = RANK_SPEECH[rank] ?? rank;

  try {
    if (typeof window === 'undefined' || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'fr-FR';
    u.rate = 1.05;
    u.pitch = 1;
    u.volume = 1;
    const voices = window.speechSynthesis.getVoices();
    const fr = voices.find((v) => v.lang.toLowerCase().startsWith('fr'));
    if (fr) u.voice = fr;
    window.speechSynthesis.speak(u);
  } catch {
    /* ignore */
  }
}

export function clearAnnouncedCards(): void {
  spokenIds.clear();
}
