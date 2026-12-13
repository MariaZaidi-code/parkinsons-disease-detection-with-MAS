import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
  server: { port: 5173, proxy: { "/api": { target: "http://localhost:8000", changeOrigin: true } } },
  build: {
    // three.js and recharts are single-vendor libraries that legitimately
    // exceed 500 kB minified; nothing in the app bundle itself is that big.
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        // Function form keeps every module in exactly one chunk, which avoids
        // the circular-chunk warnings the object form produced.
        manualChunks(id: string) {
          if (id.includes("node_modules/three")) return "three";
          if (
            id.includes("node_modules/recharts") ||
            id.includes("node_modules/d3-") ||
            id.includes("node_modules/internmap") ||
            id.includes("node_modules/delaunator") ||
            id.includes("node_modules/robust-predicates") ||
            id.includes("node_modules/victory-vendor")
          ) {
            return "recharts";
          }
          if (
            id.includes("node_modules/react") ||
            id.includes("node_modules/scheduler") ||
            id.includes("node_modules/lucide-react")
          ) {
            return "vendor";
          }
        },
      },
    },
  },
});
