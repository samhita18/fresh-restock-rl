import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run build` writes into api/static, which FastAPI serves. `npm run dev` proxies API calls to it.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../api/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:8000" } },
});
