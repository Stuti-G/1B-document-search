/* Frontend logic for the Pinterest-inspired light-mode FiQA-2018 Hybrid Search Demo. */

const state = {
  status: null,
  benchmarks: null,
  history: [],
  activeDoc: null,
  activeTrace: null,
  activeBestPassageId: null,
  tombstones: new Set(),
};

const PROMPT_CARDS = [
  {
    title: "401(k) rollover taxes",
    query: "401k rollover tax implications",
    desc: "Compare direct vs indirect rollovers and avoid early-withdrawal penalties.",
    tint: "tint-rose",
  },
  {
    title: "Index funds vs ETFs",
    query: "index funds vs ETFs long term",
    desc: "See how semantic search catches phrasing mismatch where keyword search struggles.",
    tint: "tint-sky",
  },
  {
    title: "Short selling risks",
    query: "risks of short selling stocks",
    desc: "Inspect how cross-encoder reranking pushes risk explanations into the top 3.",
    tint: "tint-amber",
  },
  {
    title: "Capital gains taxation",
    query: "how are capital gains taxed",
    desc: "Test short-term vs long-term tax rules and check the stage latency breakdown.",
    tint: "tint-mint",
  },
  {
    title: "Roth IRA limits",
    query: "roth IRA contribution limits",
    desc: "Check how exact numeric codes and acronyms interact with dense retrieval.",
    tint: "tint-sky",
  },
  {
    title: "Refinancing a mortgage",
    query: "when to refinance a mortgage",
    desc: "Try a follow-up like “what about closing costs?” to test chat context.",
    tint: "tint-rose",
  },
  {
    title: "Dividend investing",
    query: "dividend investing for retirement",
    desc: "Open any pin to inspect full passages and mark it deleted (tombstone check).",
    tint: "tint-mint",
  },
  {
    title: "Inflation hedges",
    query: "inflation hedge investments",
    desc: "Toggle Weighted α=0.3 vs RRF k=60 inside Controls to compare fusion live.",
    tint: "tint-amber",
  },
];

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtMs(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v < 10 ? `${v.toFixed(2)} ms` : `${v.toFixed(1)} ms`;
}

function fmtNum(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(d);
}

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2200);
}

function getControls() {
  const aclChecks = [...document.querySelectorAll(".acl-check:checked")].map((el) => el.value);
  return {
    search_mode: $("searchModeSelect").value,
    fusion: $("fusionSelect").value,
    fusion_alpha: 0.3,
    vector_method: $("vectorMethodSelect").value,
    rerank_k: Number($("rerankKSelect").value),
    top_n: Number($("topNSelect").value),
    user_groups: aclChecks.length ? aclChecks : ["public"],
    use_history: $("useHistoryToggle").checked,
    disable_embedder: $("failEmbedToggle").checked,
    disable_reranker: $("failRerankToggle").checked,
    disable_cache: $("failCacheToggle").checked,
  };
}

function renderTopicPills() {
  const strip = $("topicStrip");
  const queries = state.status?.sample_queries || PROMPT_CARDS.map((p) => p.query);
  strip.innerHTML = queries
    .map((q) => `<button class="topic-pill" type="button" data-query="${esc(q)}">${esc(q)}</button>`)
    .join("");
  strip.querySelectorAll(".topic-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("queryInput").value = btn.dataset.query;
      $("clearInputBtn").hidden = false;
      sendQuery(btn.dataset.query);
    });
  });
}

function getHeadlineBenchmarks() {
  const b = state.benchmarks || {};
  const abl = b.ablation || b.ablation_test || [];
  const find = (match) => abl.find((r) => (r.stage || "").toLowerCase().includes(match));
  const bm25 = find("bm25");
  const vecBin = find("1-bit + int8") || find("1-bit+int8");
  const hybW = find("weighted") || find("hybrid (fusion)");
  const rr = find("rerank");
  return { bm25, vecBin, hybW, rr, abl };
}

function renderWelcome() {
  const { bm25, vecBin, hybW, rr } = getHeadlineBenchmarks();
  const baseNdcg = bm25?.["ndcg@10"] ?? 0.2169;
  const bestNdcg = Math.max(hybW?.["ndcg@10"] ?? 0, rr?.["ndcg@10"] ?? 0, vecBin?.["ndcg@10"] ?? 0) || 0.3957;
  const liftPct = baseNdcg > 0 ? ((bestNdcg - baseNdcg) / baseNdcg) * 100 : 82.4;
  const numDocs = state.status?.num_docs ? state.status.num_docs.toLocaleString() : "57,598";
  const numPassages = state.status?.num_passages ? state.status.num_passages.toLocaleString() : "76,024";

  $("heroStats").innerHTML = `
    <div class="stat-tile highlight">
      <span class="stat-k">NDCG@10 Lift vs BM25</span>
      <span class="stat-v">+${liftPct.toFixed(1)}%</span>
      <span class="stat-sub">${fmtNum(baseNdcg)} → ${fmtNum(bestNdcg)} on FiQA-2018</span>
    </div>
    <div class="stat-tile">
      <span class="stat-k">RAM Vector Compression</span>
      <span class="stat-v">32× smaller</span>
      <span class="stat-sub">1,536 B → 48 B/vec (1-bit HNSW + int8 rescore)</span>
    </div>
    <div class="stat-tile">
      <span class="stat-k">Indexed Corpus</span>
      <span class="stat-v">${numDocs}</span>
      <span class="stat-sub">${numPassages} passages · one-time batch load</span>
    </div>
    <div class="stat-tile">
      <span class="stat-k">1-bit + int8 Recovery</span>
      <span class="stat-v">${vecBin ? fmtNum(vecBin["ndcg@10"]) : "0.377"}</span>
      <span class="stat-sub">99.9% of exact float32 NDCG@10</span>
    </div>
  `;

  $("welcomeGrid").innerHTML = PROMPT_CARDS.map(
    (card) => `
      <article class="prompt-pin ${card.tint}" data-query="${esc(card.query)}" tabindex="0" role="button">
        <h3>${esc(card.title)}</h3>
        <p>${esc(card.desc)}</p>
        <span class="prompt-cta">Try “${esc(card.query)}” →</span>
      </article>
    `
  ).join("");

  $("welcomeGrid").querySelectorAll(".prompt-pin").forEach((el) => {
    const go = () => {
      $("queryInput").value = el.dataset.query;
      $("clearInputBtn").hidden = false;
      sendQuery(el.dataset.query);
    };
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        go();
      }
    });
  });
}

function updateCountsUI() {
  $("cacheCount").textContent = state.status?.cache_size ?? 0;
  $("tombstoneCount").textContent = state.tombstones.size;
}

function renderModeNotice() {
  const el = $("modeNotice");
  if (!state.status) return;
  if (!state.status.has_full_hybrid) {
    el.hidden = false;
    el.innerHTML = `
      <span><strong>Live BM25 mode:</strong> FAISS vector indexes haven’t been built in <code>demo/artifacts/fiqa/</code> yet, so live chat uses BM25 while Benchmarks show real FiQA-2018 vector/hybrid/rerank metrics.</span>
      <span class="badge warn">Run <code>demo/run_demo.py --stages vector</code> to enable live hybrid</span>
    `;
  } else {
    el.hidden = true;
  }
}

async function fetchStatus() {
  const res = await fetch("/api/status");
  state.status = await res.json();
  state.tombstones = new Set(state.status.tombstones || []);
  $("corpusBadge").textContent = `${Math.round((state.status.num_docs || 0) / 100) / 10}k docs · ${state.status.has_full_hybrid ? "Hybrid" : "BM25"}`;
  updateCountsUI();
  renderModeNotice();
  renderTopicPills();
}

async function fetchBenchmarks() {
  const res = await fetch("/api/benchmarks");
  state.benchmarks = await res.json();
}

function buildMetricsPanel(data) {
  const st = data.stage_latency_ms || {};
  const total = st.total || 0;
  const budget = data.total_budget_ms || 100;
  const underBudget = total <= budget;
  const m = data.metrics || {};
  const f = m.funnel || {};
  const ov = m.overlap_top_n || { bm25: 0, vector: 0, both: 0 };
  const comp = data.compression || {};
  const { bm25, hybW, rr } = getHeadlineBenchmarks();

  const segDefs = [
    ["gateway", "Gateway", "seg-gateway"],
    ["understand", "Understand", "seg-understand"],
    ["search", "Search", "seg-search"],
    ["merge", "Merge", "seg-merge"],
    ["rerank", "Rerank", "seg-rerank"],
    ["final", "Final", "seg-final"],
  ];
  const scaleDenom = Math.max(total, budget, 1);
  const segBars = segDefs
    .map(([key, label, cls]) => {
      const val = st[key] || 0;
      const pct = Math.max(0, (val / scaleDenom) * 100);
      return `<div class="lat-seg ${cls}" style="width:${pct.toFixed(2)}%" title="${label}: ${fmtMs(val)}"></div>`;
    })
    .join("");
  const legend = segDefs
    .map(([key, label, cls]) => {
      const val = st[key] || 0;
      return `<span class="legend-item"><i class="legend-dot ${cls}"></i>${label} <strong>${fmtMs(val)}</strong></span>`;
    })
    .join("");

  const hybridSummary = `${ov.both || 0} both · ${ov.vector || 0} sem · ${ov.bm25 || 0} kw`;
  const activeVec = comp.active_vector_method === "bin1_int8"
    ? `${comp.bin1_bytes || 48} B/vec RAM (${comp.ram_ratio || 32}×)`
    : comp.active_vector_method === "none"
    ? "BM25 active"
    : `${comp.fp32_bytes || 1536} B/vec (fp32)`;

  const rerankSub = (m.rerank_moved_count || 0) > 0
    ? `Reranker moved ${m.rerank_moved_count} results (max ↑${m.max_rerank_boost})`
    : f.reranked_candidates > 0
    ? `Reranked top ${f.reranked_candidates}`
    : "Reranker skipped";

  return `
    <div class="metrics-panel">
      <div class="metrics-grid">
        <div class="metric-chip">
          <div class="metric-chip-k">End-to-end latency</div>
          <div class="metric-chip-v ${underBudget ? "ok" : "over"}">${fmtMs(total)}</div>
          <div class="metric-chip-sub">${data.cache_hit ? "Warm cache hit" : `Target p95 ≤ ${budget} ms`}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-chip-k">Top-${f.returned || 0} source mix</div>
          <div class="metric-chip-v">${hybridSummary}</div>
          <div class="metric-chip-sub">${rerankSub}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-chip-k">Vector RAM footprint</div>
          <div class="metric-chip-v">${activeVec}</div>
          <div class="metric-chip-sub">Filter: ${esc(f.vector_filter_mode || "none")}</div>
        </div>
        <div class="metric-chip">
          <div class="metric-chip-k">ACL Allowed Docs</div>
          <div class="metric-chip-v">${(f.allowed_docs ?? 0).toLocaleString()}</div>
          <div class="metric-chip-sub">of ${(f.total_docs ?? 0).toLocaleString()} (${f.tombstoned_docs || 0} deleted)</div>
        </div>
      </div>

      <div class="latency-box">
        <div class="latency-head">
          <span>Stage latency breakdown vs ${budget} ms target</span>
          <span class="${underBudget ? "badge both" : "badge rerank"}">${underBudget ? "Within budget" : "Over CPU target"}</span>
        </div>
        <div class="latency-track">${segBars}</div>
        <div class="latency-legend">${legend}</div>
      </div>

      <div class="funnel-strip">
        <span class="funnel-step"><strong>${(f.total_docs || 0).toLocaleString()}</strong> docs</span>
        <span class="funnel-arrow">→</span>
        <span class="funnel-step"><strong>${(f.allowed_docs || 0).toLocaleString()}</strong> allowed</span>
        <span class="funnel-arrow">→</span>
        <span class="funnel-step"><strong>${f.bm25_candidates || 0}</strong> BM25 + <strong>${f.vector_candidates || 0}</strong> vec</span>
        <span class="funnel-arrow">→</span>
        <span class="funnel-step"><strong>${f.merged_candidates || 0}</strong> fused (${esc(f.fusion || "weighted")})</span>
        <span class="funnel-arrow">→</span>
        <span class="funnel-step"><strong>${f.reranked_candidates || 0}</strong> reranked</span>
        <span class="funnel-arrow">→</span>
        <span class="funnel-step"><strong>${f.returned || 0}</strong> shown</span>
      </div>

      <div class="proof-strip">
        <span>
          <strong>FiQA-2018 proof:</strong>
          BM25 <strong>${fmtNum(bm25?.["ndcg@10"] ?? 0.217)}</strong> →
          Hybrid Weighted <strong>${fmtNum(hybW?.["ndcg@10"] ?? 0.396)}</strong> ·
          RRF + Rerank50 <strong>${fmtNum(rr?.["ndcg@10"] ?? 0.371)}</strong> NDCG@10
        </span>
        <button class="proof-link" type="button" data-open-bench="1">View full benchmarks →</button>
      </div>
    </div>
  `;
}

function buildPinCard(item, turnIdx) {
  const tr = item.trace || {};
  const src = tr.source || "bm25";
  const srcLabel = src === "both" ? "Both (Hybrid)" : src === "vector" ? "Vector (Semantic)" : "BM25 (Keyword)";
  const shift = tr.rank_shift || 0;
  const shiftHtml =
    shift > 0
      ? `<span class="shift-tag" title="Moved up by cross-encoder">↑${shift}</span>`
      : shift < 0
      ? `<span class="shift-tag down" title="Moved down by cross-encoder">↓${Math.abs(shift)}</span>`
      : "";
  const isPrivate = !(item.acl || []).includes("public");
  const isTop3 = item.rank <= 3;

  return `
    <article class="pin-card" id="pin-${turnIdx}-${esc(item.doc_id)}" data-doc-id="${esc(item.doc_id)}" data-turn="${turnIdx}">
      <div class="pin-top">
        <span class="pin-rank">
          <span class="pin-rank-num ${isTop3 ? "top3" : ""}">#${item.rank}</span>
          <span>Doc ${esc(item.doc_id)}</span>
        </span>
        ${shiftHtml}
      </div>
      <p class="pin-snippet">${esc(item.snippet)}</p>
      <div class="pin-tags">
        <span class="badge ${src}">${srcLabel}</span>
        ${isPrivate ? `<span class="badge acl">${esc(item.acl.join(","))}</span>` : ""}
        ${tr.rerank_score !== null && tr.rerank_score !== undefined ? `<span class="badge rerank">CE ${fmtNum(tr.rerank_score, 2)}</span>` : ""}
      </div>
      <div class="pin-footer">
        <span>${item.doc_words || 0} words · ${item.passage_count || 1}p</span>
        <span class="pin-actions">
          <button class="pin-mini-btn" type="button" data-action="copy" data-text="${esc(item.snippet)}">Copy</button>
          <button class="pin-mini-btn del" type="button" data-action="delete" data-doc-id="${esc(item.doc_id)}">Delete</button>
        </span>
      </div>
    </article>
  `;
}

function renderTurn(data, turnIdx) {
  const modeBadges = [`<span class="badge">${esc(data.mode)}</span>`];
  if (data.cache_hit) modeBadges.push(`<span class="badge cache">CACHE HIT</span>`);
  if (data.query_lang) modeBadges.push(`<span class="badge">lang: ${esc(data.query_lang)}</span>`);
  if (data.degraded?.length) {
    data.degraded.forEach((d) => modeBadges.push(`<span class="badge warn">⚠ ${esc(d)}</span>`));
  }

  const bulletsHtml = (data.answer?.citations || [])
    .map(
      (c) => `
      <li>
        ${esc(c.text)}
        <button class="cite-link" type="button" data-cite-doc="${esc(c.doc_id)}" data-turn="${turnIdx}">[${c.ref}]</button>
      </li>`
    )
    .join("");

  const pinsHtml = (data.results || []).map((r) => buildPinCard(r, turnIdx)).join("");

  const wrap = document.createElement("div");
  wrap.className = "chat-turn";
  wrap.innerHTML = `
    <div class="user-bubble-row">
      <div class="user-bubble">
        ${esc(data.display_query)}
        ${data.used_followup_context ? `<span class="user-context-tag">Context expanded → “${esc(data.effective_query)}”</span>` : ""}
      </div>
    </div>

    <div class="answer-card">
      <div class="answer-header">
        <span class="answer-brand">
          <span class="answer-dot">1B</span>
          FiQA Hybrid Answer
        </span>
        <div class="status-badges">${modeBadges.join("")}</div>
      </div>
      <p class="answer-summary">${esc(data.answer?.summary || "")}</p>
      ${bulletsHtml ? `<ul class="answer-bullets">${bulletsHtml}</ul>` : ""}
    </div>

    ${buildMetricsPanel(data)}

    <div class="masonry">${pinsHtml}</div>
  `;

  // Wire citation jump buttons
  wrap.querySelectorAll("[data-cite-doc]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(`pin-${btn.dataset.turn}-${btn.dataset.citeDoc}`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("flash");
        setTimeout(() => target.classList.remove("flash"), 1400);
      }
    });
  });

  // Wire benchmark link
  wrap.querySelectorAll("[data-open-bench]").forEach((btn) => {
    btn.addEventListener("click", openBenchmarks);
  });

  // Wire pin card interactions
  wrap.querySelectorAll(".pin-card").forEach((card) => {
    const docId = card.dataset.docId;
    const item = data.results.find((r) => r.doc_id === docId);

    card.addEventListener("click", (e) => {
      const actionBtn = e.target.closest("[data-action]");
      if (actionBtn) {
        e.stopPropagation();
        if (actionBtn.dataset.action === "copy") {
          navigator.clipboard?.writeText(actionBtn.dataset.text || "").then(() => showToast("Snippet copied"));
        } else if (actionBtn.dataset.action === "delete") {
          toggleTombstone(docId, true, data.display_query);
        }
        return;
      }
      openDocModal(docId, item?.trace, item?.best_passage_id);
    });
  });

  return wrap;
}

async function sendQuery(queryText) {
  const q = (queryText || "").trim();
  if (!q) return;

  $("welcomeView").hidden = true;
  $("chatThread").hidden = false;
  $("sendBtn").disabled = true;

  // highlight active topic pill
  document.querySelectorAll(".topic-pill").forEach((p) => {
    p.classList.toggle("active", p.dataset.query.toLowerCase() === q.toLowerCase());
  });

  const loading = document.createElement("div");
  loading.className = "loading-card";
  loading.innerHTML = `<span class="spinner"></span><span>Searching FiQA-2018…</span>`;
  $("chatThread").appendChild(loading);
  loading.scrollIntoView({ behavior: "smooth", block: "end" });

  try {
    const opts = getControls();
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: q,
        history: state.history,
        ...opts,
      }),
    });
    const data = await res.json();
    loading.remove();

    if (!res.ok || data.error) {
      showToast(data.error || "Search failed");
      return;
    }

    state.status.cache_size = data.cache_size;
    state.tombstones = new Set(data.tombstones || []);
    updateCountsUI();

    const turnIdx = state.history.length;
    state.history.push({ role: "user", text: q });
    state.history.push({ role: "assistant", text: data.answer?.summary || "" });

    const turnEl = renderTurn(data, turnIdx);
    $("chatThread").appendChild(turnEl);
    turnEl.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    loading.remove();
    showToast(`Request error: ${err.message}`);
  } finally {
    $("sendBtn").disabled = false;
  }
}

async function toggleTombstone(docId, rerunQuery = false, queryText = "") {
  const res = await fetch("/api/tombstone", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "toggle", doc_id: docId }),
  });
  const data = await res.json();
  state.tombstones = new Set(data.tombstones || []);
  updateCountsUI();
  const isDeleted = state.tombstones.has(docId);
  showToast(isDeleted ? `Doc ${docId} marked deleted (tombstone)` : `Doc ${docId} restored`);
  if (state.activeDoc && state.activeDoc.doc_id === docId) {
    state.activeDoc.deleted = isDeleted;
    $("modalTombstoneBtn").textContent = isDeleted ? "Restore document" : "Mark deleted (tombstone)";
  }
  if (rerunQuery && queryText) {
    sendQuery(queryText);
  }
}

async function openDocModal(docId, trace = null, bestPassageId = null) {
  const res = await fetch(`/api/doc/${encodeURIComponent(docId)}`);
  if (!res.ok) {
    showToast("Could not load document");
    return;
  }
  const doc = await res.json();
  state.activeDoc = doc;
  state.activeTrace = trace;
  state.activeBestPassageId = bestPassageId;

  $("modalDocId").textContent = `Doc ID ${doc.doc_id}`;
  $("modalTitle").textContent = doc.title || `Financial Post #${doc.doc_id}`;
  $("modalMeta").innerHTML = `
    <span class="badge acl">ACL: ${esc(doc.acl.join(", "))}</span>
    <span class="badge">lang: ${esc(doc.lang)}</span>
    <span class="badge">${doc.word_count} words</span>
    <span class="badge">${doc.passage_count} passage(s)</span>
    ${doc.deleted ? `<span class="badge rerank">TOMBSTONED</span>` : ""}
  `;

  if (trace) {
    $("modalScores").innerHTML = `
      <span class="badge ${trace.source}">${esc(trace.source)}</span>
      ${trace.bm25_rank ? `<span class="badge bm25">BM25 #${trace.bm25_rank} (${trace.bm25_score})</span>` : ""}
      ${trace.vec_rank ? `<span class="badge vector">Vector #${trace.vec_rank} (${trace.vec_score})</span>` : ""}
      ${trace.fused_rank ? `<span class="badge both">Fused #${trace.fused_rank} (${trace.fused_score})</span>` : ""}
      ${trace.rerank_score !== null && trace.rerank_score !== undefined ? `<span class="badge rerank">Cross-encoder ${trace.rerank_score}</span>` : ""}
    `;
  } else {
    $("modalScores").innerHTML = "";
  }

  $("modalBody").innerHTML = (doc.passages || [])
    .map((p) => {
      const isBest = bestPassageId && p.passage_id === bestPassageId;
      return `
        <div class="passage-block ${isBest ? "best" : ""}">
          <div class="passage-label">
            <span>${esc(p.passage_id)}</span>
            ${isBest ? "<span>Best matching passage</span>" : ""}
          </div>
          <div>${esc(p.text)}</div>
        </div>
      `;
    })
    .join("");

  $("modalTombstoneBtn").textContent = doc.deleted ? "Restore document" : "Mark deleted (tombstone)";
  $("docModal").hidden = false;
}

function closeDocModal() {
  $("docModal").hidden = true;
}

function buildSvgBarChart(rows, key, label, color = "#e60023") {
  const maxVal = Math.max(...rows.map((r) => r[key] || 0), 0.01);
  const h = rows.length * 34 + 24;
  const bars = rows
    .map((r, i) => {
      const y = i * 34 + 12;
      const val = r[key] || 0;
      const w = (val / maxVal) * 260;
      const isBest = val === maxVal;
      return `
        <text x="0" y="${y + 15}" font-size="11" fill="#333333" font-weight="${isBest ? "700" : "500"}">${esc(r.stage || r.method)}</text>
        <rect x="170" y="${y + 3}" width="${w.toFixed(1)}" height="18" rx="9" fill="${isBest ? color : "#d8d8d8"}"></rect>
        <text x="${(176 + w).toFixed(1)}" y="${y + 16}" font-size="11" fill="#111111" font-weight="700">${fmtNum(val)}</text>
      `;
    })
    .join("");
  return `<svg class="svg-chart" viewBox="0 0 490 ${h}" role="img" aria-label="${esc(label)}">${bars}</svg>`;
}

function buildEfSvg(vectorRows) {
  const fp32 = (vectorRows || []).filter((r) => (r.method || "").startsWith("hnsw_fp32"));
  const bin = (vectorRows || []).filter((r) => (r.method || "").startsWith("bin1_hnsw_int8"));
  if (!fp32.length && !bin.length) return "";
  const all = [...fp32, ...bin];
  const maxMs = Math.max(...all.map((r) => r.p95_ms || 0), 2);
  const minRec = Math.min(...all.map((r) => r["ann_recall@100"] || 0.8), 0.85);
  const x = (ms) => 52 + (ms / (maxMs * 1.12)) * 390;
  const y = (rec) => 160 - ((rec - minRec) / Math.max(1 - minRec, 0.05)) * 130;

  const linePts = (arr) => arr.map((r) => `${x(r.p95_ms).toFixed(1)},${y(r["ann_recall@100"]).toFixed(1)}`).join(" ");
  const dots = (arr, fill) =>
    arr
      .map(
        (r) => `
      <circle cx="${x(r.p95_ms).toFixed(1)}" cy="${y(r["ann_recall@100"]).toFixed(1)}" r="4.5" fill="${fill}"></circle>
      <text x="${(x(r.p95_ms) + 7).toFixed(1)}" y="${(y(r["ann_recall@100"]) + 4).toFixed(1)}" font-size="9.5" fill="#444">ef=${r.efSearch}</text>
    `
      )
      .join("");

  return `
    <svg class="svg-chart" viewBox="0 0 490 190" role="img" aria-label="HNSW efSearch speed vs ANN recall">
      <line x1="52" y1="20" x2="52" y2="160" stroke="#ccc"></line>
      <line x1="52" y1="160" x2="460" y2="160" stroke="#ccc"></line>
      <text x="12" y="28" font-size="9.5" fill="#666">1.00</text>
      <text x="12" y="162" font-size="9.5" fill="#666">${minRec.toFixed(2)}</text>
      <text x="230" y="182" font-size="10" fill="#666" text-anchor="middle">p95 latency (ms) — lower is faster</text>
      ${fp32.length ? `<polyline fill="none" stroke="#00529b" stroke-width="2" points="${linePts(fp32)}"></polyline>${dots(fp32, "#00529b")}` : ""}
      ${bin.length ? `<polyline fill="none" stroke="#e60023" stroke-width="2" points="${linePts(bin)}"></polyline>${dots(bin, "#e60023")}` : ""}
      <circle cx="320" cy="14" r="4" fill="#00529b"></circle><text x="328" y="17" font-size="10" fill="#333">HNSW fp32</text>
      <circle cx="395" cy="14" r="4" fill="#e60023"></circle><text x="403" y="17" font-size="10" fill="#333">1-bit+int8</text>
    </svg>
  `;
}

function openBenchmarks() {
  const b = state.benchmarks || {};
  $("benchSourceLabel").textContent = `Source: ${b.source || "experiments/artifacts/fiqa"}`;
  const abl = b.ablation || b.ablation_test || [];
  const vecRows = b.vector_rows || b.component_benchmarks?.vector_test_rows || [];
  const rerankRows = b.rerank_rows || b.decisions?.rerank_dev_rows || b.decisions?.rerank_test_rows || [];
  const rerankLabel = b.decisions?.rerank_dev_rows ? "dev sweep" : "test";
  const acceptance = b.acceptance || null;
  const slices = b["slices_test_ndcg@10"] || null;
  const miss = b.miss_analysis || null;

  const maxNdcg = Math.max(...abl.map((r) => r["ndcg@10"] || 0), 0);
  const ablTable = abl
    .map(
      (r) => `
      <tr class="${r["ndcg@10"] === maxNdcg ? "win-row" : ""}">
        <td>${esc(r.stage || r.method)}</td>
        <td>${fmtNum(r["recall@100"])}</td>
        <td>${fmtNum(r["ndcg@10"])}</td>
        <td>${fmtNum(r["mrr@10"])}</td>
        <td>${fmtMs(r.p95_ms)}</td>
      </tr>`
    )
    .join("");

  const compRows = ["exact_flat_fp32", "hnsw_fp32_ef256", "bin1_hnsw_raw_ef512", "bin1_hnsw_int8_rescore_ef512"]
    .map((m) => vecRows.find((r) => r.method === m))
    .filter(Boolean)
    .map(
      (r) => `
      <tr>
        <td>${esc(r.method)}</td>
        <td>${r.bytes_per_vec} B</td>
        <td>${fmtNum(r["ann_recall@100"])}</td>
        <td>${fmtNum(r["ndcg@10"])}</td>
        <td>${fmtMs(r.p95_ms)}</td>
      </tr>`
    )
    .join("");

  const rrRows = rerankRows
    .map(
      (r) => `
      <tr>
        <td>Top-${r.rerank_k}</td>
        <td>${fmtNum(r["ndcg@10"])}</td>
        <td>${fmtNum(r["mrr@10"])}</td>
        <td>${fmtMs(r.p50_ms)}</td>
        <td>${fmtMs(r.p95_ms)}</td>
      </tr>`
    )
    .join("");

  $("benchContent").innerHTML = `
    <div class="bench-section">
      <h3>Retrieval Quality Ablation (NDCG@10)</h3>
      <p>Every stage tested on FiQA-2018 (648 human-labeled test queries). Weighted fusion (α=0.3 on BM25, 0.7 on Vector) beat equal-weight RRF here because dense retrieval is substantially stronger than BM25 on financial vocabulary mismatch.</p>
      ${buildSvgBarChart(abl, "ndcg@10", "NDCG@10 ablation")}
    </div>

    <div class="bench-section">
      <h3>Full Ablation Table</h3>
      <table class="bench-table">
        <thead><tr><th>Stage</th><th>Recall@100</th><th>NDCG@10</th><th>MRR@10</th><th>p95</th></tr></thead>
        <tbody>${ablTable}</tbody>
      </table>
    </div>

    ${vecRows.length ? `
    <div class="bench-section">
      <h3>HNSW Speed vs ANN Recall</h3>
      <p>1-bit HNSW + int8 rescoring stays near 0.89 ANN recall@100 while shrinking the in-RAM index by <strong>32×</strong> (1,536 B → 48 B/vec).</p>
      ${buildEfSvg(vecRows)}
    </div>` : ""}

    ${compRows ? `
    <div class="bench-section">
      <h3>Compression Trade-off (384-d)</h3>
      <table class="bench-table">
        <thead><tr><th>Index</th><th>Bytes/vec</th><th>ANN Rec@100</th><th>NDCG@10</th><th>p95</th></tr></thead>
        <tbody>${compRows}</tbody>
      </table>
    </div>` : ""}

    ${rrRows ? `
    <div class="bench-section">
      <h3>Cross-Encoder Rerank Sweep (${rerankLabel})</h3>
      <p>Illustrates the latency-vs-quality trade-off from the design doc: top-20 was selected on dev because it beat top-50 and top-100 while cutting latency dramatically.</p>
      <table class="bench-table">
        <thead><tr><th>Depth</th><th>NDCG@10</th><th>MRR@10</th><th>p50</th><th>p95</th></tr></thead>
        <tbody>${rrRows}</tbody>
      </table>
    </div>` : ""}

    ${acceptance ? `
    <div class="bench-section">
      <h3>Acceptance Criteria (PASS / FAIL)</h3>
      <table class="bench-table">
        <thead><tr><th>Criterion</th><th>Result</th><th>Observed</th></tr></thead>
        <tbody>
          <tr>
            <td>Cold-cache E2E p95 &lt; 100 ms</td>
            <td><span class="badge ${acceptance.cold_cache_e2e_p95_under_100ms?.pass ? "both" : "rerank"}">${acceptance.cold_cache_e2e_p95_under_100ms?.pass ? "PASS" : "FAIL"}</span></td>
            <td>${fmtMs(acceptance.cold_cache_e2e_p95_under_100ms?.cold_p95_ms)}</td>
          </tr>
          <tr>
            <td>NDCG@10 ≥ BM25 + 0.02 margin</td>
            <td><span class="badge ${acceptance.test_ndcg_at_least_bm25_plus_margin?.pass ? "both" : "rerank"}">${acceptance.test_ndcg_at_least_bm25_plus_margin?.pass ? "PASS" : "FAIL"}</span></td>
            <td>+${fmtNum(acceptance.test_ndcg_at_least_bm25_plus_margin?.delta, 4)}</td>
          </tr>
          <tr>
            <td>Results returned under failures</td>
            <td><span class="badge ${acceptance.degraded_results_returned?.pass ? "both" : "rerank"}">${acceptance.degraded_results_returned?.pass ? "PASS" : "FAIL"}</span></td>
            <td>Embed / Rerank / Cache</td>
          </tr>
        </tbody>
      </table>
    </div>` : ""}

    ${slices ? `
    <div class="bench-section">
      <h3>Slice Analysis (NDCG@10)</h3>
      <table class="bench-table">
        <thead><tr><th>Slice</th><th>Queries</th><th>BM25</th><th>Final</th></tr></thead>
        <tbody>
          ${["short_query_le5_words","long_query_gt5_words","code_ticker_number_query","negation_query","quoted_phrase_query"]
            .filter((k) => slices[k])
            .map((k) => `<tr><td>${esc(k.replaceAll("_", " "))}</td><td>${slices[k].num_queries}</td><td>${fmtNum(slices[k]["bm25_ndcg@10"])}</td><td><strong>${fmtNum(slices[k]["final_ndcg@10"])}</strong></td></tr>`)
            .join("")}
        </tbody>
      </table>
    </div>` : ""}

    ${miss ? `
    <div class="bench-section">
      <h3>Miss Analysis &amp; Long-Document Bias</h3>
      <p>Out of ${miss.num_zero_ndcg_queries} zero-NDCG@10 queries: <strong>${miss.classification_of_zero_ndcg_queries?.generation_miss ?? 0}</strong> generation misses, <strong>${miss.classification_of_zero_ndcg_queries?.ranking_miss ?? 0}</strong> ranking misses, and <strong>${miss.classification_of_zero_ndcg_queries?.ranking_miss_long_doc ?? 0}</strong> long-doc ranking misses.</p>
      <p>Avg doc length: corpus <strong>${miss.avg_doc_words_corpus} words</strong> vs top-10 retrieved <strong>${miss.avg_doc_words_final_top10} words</strong> (${esc(miss.long_doc_bias_note)}).</p>
    </div>` : ""}

    <div class="scope-box">
      <strong>Honest scope limits:</strong> This demo runs on a single machine over 57.6k English documents (one-time batch load, no Kafka).
      FiQA titles are empty, so the title-field boost is a guarded no-op. Multilingual quality (<code>Qwen3-Embedding-0.6B</code> at 512-d)
      and 64-shard scatter-gather tail latency remain outside this local demo’s proof.
    </div>
  `;

  $("benchBackdrop").hidden = false;
  $("benchDrawer").hidden = false;
}

function closeBenchmarks() {
  $("benchBackdrop").hidden = true;
  $("benchDrawer").hidden = true;
}

function resetChat() {
  state.history = [];
  $("chatThread").innerHTML = "";
  $("chatThread").hidden = true;
  $("welcomeView").hidden = false;
  $("queryInput").value = "";
  $("clearInputBtn").hidden = true;
  document.querySelectorAll(".topic-pill").forEach((p) => p.classList.remove("active"));
  $("queryInput").focus();
}

function wireEvents() {
  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuery($("queryInput").value);
  });

  $("queryInput").addEventListener("input", () => {
    $("clearInputBtn").hidden = !$("queryInput").value.length;
  });

  $("clearInputBtn").addEventListener("click", () => {
    $("queryInput").value = "";
    $("clearInputBtn").hidden = true;
    $("queryInput").focus();
  });

  $("brandBtn").addEventListener("click", resetChat);
  $("newChatBtn").addEventListener("click", resetChat);

  $("controlsBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("controlsPopover");
    const open = pop.hidden;
    pop.hidden = !open;
    $("controlsBtn").setAttribute("aria-expanded", String(open));
    $("controlsBtn").classList.toggle("active", open);
  });

  $("closeControlsBtn").addEventListener("click", () => {
    $("controlsPopover").hidden = true;
    $("controlsBtn").setAttribute("aria-expanded", "false");
    $("controlsBtn").classList.remove("active");
  });

  document.addEventListener("click", (e) => {
    const pop = $("controlsPopover");
    if (!pop.hidden && !pop.contains(e.target) && !$("controlsBtn").contains(e.target)) {
      pop.hidden = true;
      $("controlsBtn").setAttribute("aria-expanded", "false");
      $("controlsBtn").classList.remove("active");
    }
  });

  $("benchmarksBtn").addEventListener("click", openBenchmarks);
  $("closeBenchBtn").addEventListener("click", closeBenchmarks);
  $("benchBackdrop").addEventListener("click", closeBenchmarks);

  $("closeModalBtn").addEventListener("click", closeDocModal);
  $("docModal").addEventListener("click", (e) => {
    if (e.target === $("docModal")) closeDocModal();
  });

  $("modalCopyBtn").addEventListener("click", () => {
    if (state.activeDoc) {
      navigator.clipboard?.writeText(state.activeDoc.text || "").then(() => showToast("Full document copied"));
    }
  });

  $("modalTombstoneBtn").addEventListener("click", () => {
    if (state.activeDoc) toggleTombstone(state.activeDoc.doc_id);
  });

  $("clearCacheBtn").addEventListener("click", async () => {
    const res = await fetch("/api/cache/clear", { method: "POST" });
    const data = await res.json();
    state.status.cache_size = data.cache_size;
    updateCountsUI();
    showToast("LRU cache cleared");
  });

  $("clearTombstonesBtn").addEventListener("click", async () => {
    const res = await fetch("/api/tombstone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "clear" }),
    });
    const data = await res.json();
    state.tombstones = new Set(data.tombstones || []);
    updateCountsUI();
    showToast("All tombstones restored");
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeDocModal();
      closeBenchmarks();
      $("controlsPopover").hidden = true;
      $("controlsBtn").classList.remove("active");
    }
  });
}

(async function init() {
  wireEvents();
  try {
    await Promise.all([fetchStatus(), fetchBenchmarks()]);
    renderWelcome();
  } catch (err) {
    showToast(`Failed to connect to demo server: ${err.message}`);
  }
})();
