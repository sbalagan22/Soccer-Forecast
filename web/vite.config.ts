import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Optional server-only media URLs let the demo stream authorized originals
// without copying another 13 GB onto the laptop. Local public files remain the default.
const proxy = Object.fromEntries(([1, 2] as const).flatMap((half) => {
  const source = process.env[`SOCCER_HALF${half}_URL`];
  if (!source) return [];
  const url = new URL(source);
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error("Video source must be HTTP(S)");
  return [[`/half${half}.mp4`, { target: url.origin, changeOrigin: true, rewrite: () => url.pathname + url.search }]];
}));
export default defineConfig({ plugins: [react()], server: { proxy } });
