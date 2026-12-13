export default function MockBanner({ show }: { show: boolean }) {
  if (!show) return null;
  return (
    <div className="fixed top-0 left-0 right-0 bg-amber-500/90 text-white text-center px-4 py-2 text-sm font-medium z-50">
      MOCK mode is ON — no LLM API key; deterministic responses used. Set LLM_MODE=real in .env to use a live endpoint.
    </div>
  );
}
