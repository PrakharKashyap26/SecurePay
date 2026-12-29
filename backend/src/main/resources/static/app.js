const ML_BASE = "http://127.0.0.1:8000";
const API_BASE = "";

let lastRoutineKey = null;
let lastRoutinePayload = null;

const $ = (id) => document.getElementById(id);

function fmtINR(value) {
  const num = Number(value ?? 0);
  return new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR" }).format(num);
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function tagFor(value) {
  const v = String(value ?? "").toUpperCase();
  if (["APPROVE", "APPROVED", "COMPLETED", "LOW"].includes(v)) return "ok";
  if (["STEP_UP", "STEP_UP_REQUIRED", "HOLD", "ON_HOLD", "PENDING", "MEDIUM", "HIGH"].includes(v)) return "warn";
  if (["REJECT", "REJECTED", "CRITICAL"].includes(v)) return "bad";
  return "info";
}

function showResult(title, level, obj) {
  const box = $("result-box");
  box.innerHTML = `<div class="result-title ${level}">${escapeHtml(title)}</div><pre>${escapeHtml(JSON.stringify(obj, null, 2))}</pre>`;
}

async function pollHealth() {
  const backendPill = $("backend-pill");
  const mlPill = $("ml-pill");
  const modelPill = $("model-pill");
  const banner = $("ml-down-banner");

  try {
    const r = await fetch(`${API_BASE}/api/demo/accounts`, { cache: "no-store" });
    if (r.ok) {
      backendPill.textContent = "Backend: UP (8080)";
      backendPill.className = "pill ok";
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch {
    backendPill.textContent = "Backend: DOWN";
    backendPill.className = "pill bad";
  }

  try {
    const [hr, mr] = await Promise.all([
      fetch(`${ML_BASE}/v1/health`, { cache: "no-store" }),
      fetch(`${ML_BASE}/v1/model`, { cache: "no-store" }),
    ]);
    if (!hr.ok) throw new Error(`health HTTP ${hr.status}`);
    const h = await hr.json();
    const m = mr.ok ? await mr.json() : null;
    if (h.model_loaded) {
      mlPill.textContent = "ML Service: UP (8000)";
      mlPill.className = "pill ok";
      modelPill.textContent = `Model: ${h.model_version}`;
      modelPill.title = m ? JSON.stringify(m.policy) : h.model_version;
      banner.classList.add("hidden");
    } else {
      throw new Error("Model not loaded");
    }
  } catch {
    mlPill.textContent = "ML Service: DOWN";
    mlPill.className = "pill bad";
    modelPill.textContent = "Model: FALLBACK_UNAVAILABLE";
    banner.classList.remove("hidden");
  }
}

async function loadAccounts() {
  const list = $("accounts-list");
  try {
    const [ar, br] = await Promise.all([
      fetch(`${API_BASE}/api/demo/accounts`, { cache: "no-store" }),
      fetch(`${API_BASE}/api/demo/beneficiaries`, { cache: "no-store" }),
    ]);
    const accounts = await ar.json();
    const bens = await br.json();
    list.innerHTML = accounts
      .map(
        (a) => `
      <div class="acct-tile">
        <div class="acct-ref">${escapeHtml(a.reference)}</div>
        <div class="acct-name">${escapeHtml(a.name)}</div>
        <div class="acct-bal">${escapeHtml(fmtINR(a.balance))}</div>
      </div>`
      )
      .join("");
    $("beneficiaries-summary").textContent = bens.map((b) => `${b.name} (${b.reference})`).join(" · ");
  } catch (err) {
    list.innerHTML = `<span class="muted">Failed to load accounts: ${escapeHtml(err.message)}</span>`;
  }
}

async function loadPayments() {
  const body = $("payments-body");
  try {
    const r = await fetch(`${API_BASE}/api/demo/payments`, { cache: "no-store" });
    const rows = await r.json();
    $("payments-count").textContent = `${rows.length} record${rows.length === 1 ? "" : "s"}`;
    if (!rows.length) {
      body.innerHTML = `<tr><td colspan="8" class="muted center">No payments yet.</td></tr>`;
      return;
    }
    body.innerHTML = rows
      .slice(0, 15)
      .map(
        (p) => `
      <tr>
        <td><code>${escapeHtml(String(p.id).slice(0, 14))}…</code></td>
        <td><code>${escapeHtml(p.accountReference)}</code></td>
        <td>${escapeHtml(p.beneficiaryName)}</td>
        <td>${escapeHtml(fmtINR(p.amount))}</td>
        <td><span class="tag ${tagFor(p.status)}">${escapeHtml(p.status)}</span></td>
        <td><span class="tag ${tagFor(p.riskBand)}">${escapeHtml(p.riskBand || "—")}</span></td>
        <td><span class="tag ${tagFor(p.recommendedAction)}">${escapeHtml(p.recommendedAction || "—")}</span></td>
        <td><code>${escapeHtml(p.modelVersion || "—")}</code></td>
      </tr>`
      )
      .join("");
  } catch (err) {
    body.innerHTML = `<tr><td colspan="8" class="muted center">Error: ${escapeHtml(err.message)}</td></tr>`;
  }
}

function genKey(prefix) {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

async function submitPayment(payload, idemKey, label) {
  const r = await fetch(`${API_BASE}/api/demo/payments`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Idempotency-Key": idemKey,
    },
    body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => ({ raw: "No JSON body" }));
  await Promise.all([loadAccounts(), loadPayments()]);
  return { status: r.status, ok: r.ok, data, label };
}

async function triggerRoutine() {
  const key = genKey("ui-routine");
  const payload = {
    accountReference: "SP100284",
    beneficiaryReference: "SP200381",
    amount: 150.0,
    deviceId: "dev_SP100284",
    productCd: "W",
  };
  lastRoutineKey = key;
  lastRoutinePayload = payload;
  const res = await submitPayment(payload, key, "Routine Transfer");
  showResult(
    `Routine Transfer → HTTP ${res.status} (${res.data.status || "error"})`,
    res.ok && res.data.status === "COMPLETED" ? "ok" : "warn",
    { idempotencyKey: key, response: res.data }
  );
  if ($("admin-key-input").value.trim()) loadFraudCases();
}

async function triggerAnomalous() {
  const key = genKey("ui-anom");
  const payload = {
    accountReference: "SP100284",
    beneficiaryReference: "SP200572",
    amount: 15000.0,
    deviceId: "dev_unknown_laptop",
    productCd: "C",
  };
  const res = await submitPayment(payload, key, "Anomalous Transfer");
  showResult(
    `Anomalous ₹15,000 Transfer → HTTP ${res.status} (${res.data.status || "error"} / ${res.data.recommendedAction || "—"})`,
    res.data.status === "COMPLETED" ? "warn" : "ok",
    { idempotencyKey: key, response: res.data }
  );
  if ($("admin-key-input").value.trim()) loadFraudCases();
}

async function triggerReplay() {
  if (!lastRoutineKey || !lastRoutinePayload) {
    await triggerRoutine();
  }
  const res = await submitPayment(lastRoutinePayload, lastRoutineKey, "Idempotency Replay");
  showResult(
    `Idempotency Replay (same key) → HTTP ${res.status} (id=${res.data.id || "—"})`,
    res.ok ? "ok" : "err",
    { reusedKey: lastRoutineKey, response: res.data }
  );
}

async function triggerConflict() {
  if (!lastRoutineKey) {
    await triggerRoutine();
  }
  const changed = {
    accountReference: "SP100284",
    beneficiaryReference: "SP200572",
    amount: 999.0,
    deviceId: "dev_SP100284",
    productCd: "W",
  };
  const res = await submitPayment(changed, lastRoutineKey, "Idempotency Conflict");
  showResult(
    `Idempotency Conflict (same key, changed payload) → HTTP ${res.status}`,
    res.status === 409 ? "ok" : "warn",
    { reusedKey: lastRoutineKey, modifiedPayload: changed, response: res.data }
  );
}

async function loadFraudCases() {
  const key = $("admin-key-input").value.trim();
  const statusEl = $("admin-status");
  const body = $("cases-body");
  if (!key) {
    statusEl.textContent = "Enter SECUREPAY_ADMIN_KEY first.";
    return;
  }
  try {
    const r = await fetch(`${API_BASE}/api/admin/fraud-cases`, {
      headers: { "X-Admin-Key": key },
      cache: "no-store",
    });
    if (r.status === 403) {
      statusEl.textContent = "HTTP 403 — Invalid admin key.";
      body.innerHTML = `<tr><td colspan="8" class="muted center">Access denied (403).</td></tr>`;
      return;
    }
    const cases = await r.json();
    statusEl.textContent = `Loaded ${cases.length} fraud assessment case(s).`;
    if (!cases.length) {
      body.innerHTML = `<tr><td colspan="8" class="muted center">Queue is empty.</td></tr>`;
      return;
    }
    body.innerHTML = cases
      .map((c) => {
        let reasonsText = escapeHtml(c.reasonCodesJson || "[]");
        try {
          const parsed = JSON.parse(c.reasonCodesJson || "[]");
          reasonsText = parsed.map((rc) => `<code>${escapeHtml(rc.code)}</code>`).join(" ");
        } catch {}
        const btns =
          c.reviewStatus === "PENDING"
            ? `<div class="resolve-btns">
                 <button class="btn approve small" onclick="resolveCase('${escapeHtml(c.id)}','APPROVE')">Approve</button>
                 <button class="btn danger small" onclick="resolveCase('${escapeHtml(c.id)}','REJECT')">Reject</button>
               </div>`
            : `<span class="muted">${escapeHtml(c.reviewedBy || "—")}</span>`;
        return `
        <tr>
          <td><code>${escapeHtml(String(c.id).slice(0, 12))}…</code></td>
          <td><code>${escapeHtml(String(c.paymentId).slice(0, 12))}…</code></td>
          <td><span class="tag ${tagFor(c.riskBand)}">${escapeHtml(c.riskBand)} (${Number(c.riskScore).toFixed(2)})</span></td>
          <td><span class="tag ${tagFor(c.recommendedAction)}">${escapeHtml(c.recommendedAction)}</span></td>
          <td><span class="tag ${tagFor(c.reviewStatus)}">${escapeHtml(c.reviewStatus)}</span></td>
          <td><code>${escapeHtml(c.modelVersion)}</code></td>
          <td>${reasonsText}</td>
          <td>${btns}</td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

async function resolveCase(id, resolution) {
  const key = $("admin-key-input").value.trim();
  if (!key) return;
  const r = await fetch(`${API_BASE}/api/admin/fraud-cases/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      "X-Admin-Key": key,
    },
    body: JSON.stringify({
      resolution,
      note: `Resolved via browser console (${resolution})`,
      reviewedBy: "console-admin",
    }),
  });
  const data = await r.json().catch(() => ({}));
  showResult(`Admin Case Resolution (${resolution}) → HTTP ${r.status}`, r.ok ? "ok" : "err", data);
  await Promise.all([loadAccounts(), loadPayments(), loadFraudCases()]);
}

window.resolveCase = resolveCase;

document.addEventListener("DOMContentLoaded", () => {
  $("btn-routine").addEventListener("click", triggerRoutine);
  $("btn-anomalous").addEventListener("click", triggerAnomalous);
  $("btn-replay").addEventListener("click", triggerReplay);
  $("btn-conflict").addEventListener("click", triggerConflict);
  $("btn-load-cases").addEventListener("click", loadFraudCases);
  $("refresh-all").addEventListener("click", () => {
    pollHealth();
    loadAccounts();
    loadPayments();
  });

  pollHealth();
  loadAccounts();
  loadPayments();
  setInterval(pollHealth, 5000);
});
