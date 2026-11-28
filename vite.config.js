import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: '/tiny-chat/',
  plugins: [react()],
  // Bundle the worker as a classic script in production for the widest browser support.
  worker: { format: 'iife' },
});
