// Thin client for the Django API. Vite proxies /api to localhost:8000 in dev.

export async function checkClaim({ text, url, explain = false }) {
  const res = await fetch("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, url, explain }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `Request gagal (${res.status})`);
  }
  return res.json();
}
