import { useState } from "react";
import { checkClaim } from "./api.js";
import ResultCard from "./components/ResultCard.jsx";

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function onSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await checkClaim({ text, explain: false }));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <h1>Deteksi Hoaks ID</h1>
      <p className="sub">Tempel teks berita atau klaim untuk diperiksa.</p>

      <form onSubmit={onSubmit}>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Contoh: Pemerintah membagikan bantuan Rp2 juta lewat link berikut..."
        />
        <button type="submit" disabled={loading || !text.trim()}>
          {loading ? "Memeriksa..." : "Periksa"}
        </button>
      </form>

      {error && <p style={{ color: "#a32d2d" }}>{error}</p>}
      {result && <ResultCard result={result} />}

      <p className="disclaimer">
        Alat ini memberi <strong>indikasi awal</strong> berbasis pola bahasa, bukan
        putusan benar/salah. Keputusan akhir tetap di tangan manusia.
      </p>
    </div>
  );
}
