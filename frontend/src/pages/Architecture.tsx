import { useState, useEffect } from "react";

export default function PageArchitecture() {
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch("/api/docs/architecture")
      .then((r) => r.ok ? r.json() : Promise.reject())
      .then((d: any) => { setContent(d.content ?? ""); setLoading(false); })
      .catch(() => setLoading(false));
  }, []);

  if (loading) return <div className="py-8 text-center text-gray-500">Loading architecture…</div>;

  return (
    <div className="bg-white border border-gray-200 rounded p-4 md:p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-2">Architecture</h2>
      <div className="bg-gray-900 text-gray-200 rounded p-4 font-mono text-xs overflow-auto max-h-[600px] whitespace-pre-wrap break-all">
        {content}
      </div>
    </div>
  );
}
