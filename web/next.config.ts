import type { NextConfig } from "next";

// On Vercel, vercel.json sends /svc/api/* to the FastAPI service. Locally, forward
// it to `uv run uvicorn steward.api.app:app --port 8000`.
const config: NextConfig = {
  // Compression would hold back the chat stream until the whole reply is done.
  // On Vercel the chat does not pass through Next.js.
  compress: false,
  async rewrites() {
    if (process.env.VERCEL) return [];
    const api = process.env.STEWARD_API_URL ?? "http://127.0.0.1:8000";
    return [{ source: "/svc/api/:path*", destination: `${api}/svc/api/:path*` }];
  },
};

export default config;
