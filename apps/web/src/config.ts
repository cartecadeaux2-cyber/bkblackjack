const api = import.meta.env.VITE_API_URL || 'http://localhost:8787';
const ws = import.meta.env.VITE_WS_URL || api;

export const CONFIG = {
  apiUrl: api.replace(/\/$/, ''),
  wsUrl: ws.replace(/\/$/, ''),
  publicWebUrl: import.meta.env.VITE_PUBLIC_WEB_URL || window.location.origin,
};
