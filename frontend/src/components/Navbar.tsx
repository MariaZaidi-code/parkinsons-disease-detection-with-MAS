export default function Navbar({ page, setPage }: { page: string; setPage: (p: string) => void }) {
  const nav = [
    { key: "run", label: "Run" },
    { key: "eval", label: "Evaluation" },
    { key: "arch", label: "Architecture" },
    { key: "report", label: "Report" },
  ];
  return (
    <nav className="sticky top-0 z-40 bg-white/90 backdrop-blur border-b border-gray-200">
      <div className="max-w-7xl mx-auto px-4 md:px-6 flex items-center justify-between h-12">
        <div className="flex items-center gap-2">
          <span className="font-bold text-indigo-700">parkinsons-mas</span>
          <span className="text-xs text-gray-500 uppercase tracking-wider">Rameen half</span>
        </div>
        <div className="hidden md:flex gap-1">
          {nav.map((n) => (
            <button
              key={n.key}
              onClick={() => setPage(n.key)}
              className={`px-3 py-1.5 rounded-md text-sm font-medium transition ${
                page === n.key ? "bg-indigo-600 text-white" : "text-gray-600 hover:bg-gray-100"
              }`}
            >
              {n.label}
            </button>
          ))}
        </div>
      </div>
    </nav>
  );
}
