import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Proxy API calls (including the SSE streams) to the FastAPI backend.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VITE_API_TARGET || "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
