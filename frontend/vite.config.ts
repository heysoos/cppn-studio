import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The engine serves the built UI from src/cppn_studio/app/static.
// `npm run dev` proxies the engine (run `cppn-studio app --no-window --port 8765`).
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/cppn_studio/app/static", emptyOutDir: true, sourcemap: true },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
});
