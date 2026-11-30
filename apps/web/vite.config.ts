import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@bk/shared': path.resolve(__dirname, '../../packages/shared/src'),
      '@bk/engine': path.resolve(__dirname, '../../packages/engine/src'),
      '@bk/vision': path.resolve(__dirname, '../../packages/vision/src'),
    },
  },
  server: {
    port: 5173,
    host: true,
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
  },
});
