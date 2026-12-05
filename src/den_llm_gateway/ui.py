from __future__ import annotations

WEB_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DEN LLM Gateway — Self-Hosted OSS Runtime</title>
  <style>
    :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, sans-serif; }
    body { margin: 0; padding: 2rem; background: #090d16; color: #e2e8f0; }
    main { max-width: 780px; margin: 0 auto; background: #111827; padding: 1.75rem;
           border-radius: 12px; border: 1px solid #1f2937; }
    h1 { margin-top: 0; font-size: 1.35rem; }
    .badge { display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px;
             font-size: 0.78rem; background: #064e3b; color: #6ee7b7; margin-bottom: 1rem; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.85rem; margin: 1rem 0; }
    .card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 0.9rem; }
    code { color: #93c5fd; font-size: 0.84rem; }
    pre { background: #030712; padding: 0.85rem; border-radius: 8px; font-size: 0.8rem; overflow-x: auto; }
  </style>
</head>
<body>
  <main>
    <h1>DEN LLM Gateway (Self-Hosted OSS Inference)</h1>
    <div class="badge">DEN-63 Guardrail Active • Local OSS Only • Paid LLM APIs Blocked</div>
    <div class="grid">
      <div class="card">
        <strong>Primary Editorial Model</strong><br />
        <code>qwen2.5:7b-instruct-q4_K_M</code><br />
        <small>Qwen/Qwen2.5-7B-Instruct • Apache-2.0 • rev a09a3545</small>
      </div>
      <div class="card">
        <strong>CPU / Low-RAM Fallback</strong><br />
        <code>qwen2.5:1.5b-instruct-q4_K_M</code><br />
        <small>Qwen/Qwen2.5-1.5B-Instruct • Apache-2.0 • rev 989aa798</small>
      </div>
    </div>
    <pre id="status">Loading live /health and /ready probes...</pre>
  </main>
  <script>
    async function refresh() {
      const [h, r] = await Promise.all([fetch("/health"), fetch("/ready")]);
      const data = { health: await h.json(), ready: await r.json() };
      document.getElementById("status").textContent = JSON.stringify(data, null, 2);
    }
    refresh().catch((e) => { document.getElementById("status").textContent = String(e); });
  </script>
</body>
</html>
"""
