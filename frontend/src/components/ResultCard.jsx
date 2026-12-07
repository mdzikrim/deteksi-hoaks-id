// Renders one /api/check response: verdict badge, confidence meter,
// retrieval matches, and (if requested) LIME word highlights.

const VERDICT_LABEL = {
  hoaks_terverifikasi: { text: "Hoaks terverifikasi", cls: "hoaks" },
  indikasi_hoaks: { text: "Terindikasi hoaks", cls: "hoaks" },
  cenderung_valid: { text: "Cenderung valid", cls: "valid" },
};

export default function ResultCard({ result }) {
  const v = VERDICT_LABEL[result.verdict] || { text: result.verdict, cls: "degraded" };
  const pct = Math.round((result.confidence || 0) * 100);
  const isDegraded = result.stage === "degraded";

  return (
    <div className="card">
      <span className={`badge ${isDegraded ? "degraded" : v.cls}`}>{v.text}</span>
      <div className="meter">
        <div style={{ width: `${pct}%` }} />
      </div>
      <p>
        Keyakinan: <strong>{pct}%</strong> · sumber:{" "}
        <code>{result.stage}</code> · {result.latency_ms} ms
      </p>

      {result.note && <p style={{ color: "#5f5e5a" }}>{result.note}</p>}

      {result.matches?.length > 0 && (
        <div className="matches">
          <p>Cocok dengan cek-fakta yang sudah ada:</p>
          <ul>
            {result.matches.map((m, i) => (
              <li key={i}>
                <a href={m.url} target="_blank" rel="noreferrer">
                  {m.title || m.url}
                </a>{" "}
                ({Math.round(m.score * 100)}%)
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.highlights?.length > 0 && (
        <p>
          Kata pemicu:{" "}
          {result.highlights.map((h, i) => (
            <span
              key={i}
              className="token"
              style={{ background: h.weight > 0 ? "#fdeaea" : "#e6f5ee" }}
            >
              {h.token}
            </span>
          ))}
        </p>
      )}
    </div>
  );
}
