import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';

export default defineConfig({
  plugins: [
    react(),
    {
      // onnxruntime-web WASM is loaded from jsDelivr at runtime — drop from bundle
      name: 'strip-ort-wasm',
      generateBundle(_opts, bundle) {
        for (const fileName of Object.keys(bundle)) {
          if (fileName.endsWith('.wasm')) delete bundle[fileName];
        }
      },
    },
  ],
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
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 900,
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
});
