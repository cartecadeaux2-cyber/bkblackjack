const origin =
  typeof window !== 'undefined' ? window.location.origin : 'http://localhost:8787';

/** Empty VITE_API_URL = same-origin (Render all-in-one). */
const api = (import.meta.env.VITE_API_URL || origin).replace(/\/$/, '');
const ws = (import.meta.env.VITE_WS_URL || api).replace(/\/$/, '');

export const CONFIG = {
  apiUrl: api,
  wsUrl: ws,
  publicWebUrl: (import.meta.env.VITE_PUBLIC_WEB_URL || origin).replace(/\/$/, ''),
};
