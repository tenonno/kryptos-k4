const CATEGORY_LABELS = {
  all: "すべて",
  statistics: "基礎統計",
  polyalphabetic: "多表式換字",
  keystream: "鍵ストリーム",
  transposition: "転置+換字",
  matrix_polygraphic: "行列・複字",
  structural: "構造・物理",
  other: "その他",
};

const STATUS_LABELS = {
  pending: "未実施",
  running: "実行中",
  ruled_out_standalone: "単層棄却（組合せ余地）",
  ruled_out: "棄却",
  promising: "有望",
  solved: "解読成功",
  reference: "基礎分析",
};

const EVIDENCE_LABELS = {
  exact: "厳密（範囲内全件）",
  heuristic_search: "探索で不検出（SA等）",
  statistical: "統計的に不検出",
  mixed: "部分により異なる",
  analysis: "分析",
};

function evidenceHtml(exp) {
  if (!exp.evidence) return "";
  const label = EVIDENCE_LABELS[exp.evidence] || exp.evidence;
  return `<span class="evidence evidence-${escapeHtml(exp.evidence)}">${escapeHtml(label)}</span>`;
}

const state = {
  data: null,
  k123: null,
  sculpture: null,
  clues: null,
  activeView: "k4",
  k123Section: "k1",
  panelScope: "all",
  panelShowCribs: true,
  overlayAlign: "row", // "row" | "stream"
  overlayMirror: false,
  overlayScope: "all", // "all" | "lower" | "k4"
  overlayHighlightEq: true,
  quagIndex: { k1: 0, k2: 0 },
  k3Step: 0,
  k3HighlightSlowly: true,
  k3TracedOrig: null,
  selectedId: null,
  category: "all",
  status: "all",
  search: "",
  sortKey: "id",
  sortAsc: true,
  timerId: null,
};

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatDate(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  return `${mm}/${dd} ${hh}:${mi}`;
}

function renderSummary(experiments) {
  const total = experiments.length;
  const running = experiments.filter((e) => e.status === "running").length;
  const promising = experiments.filter((e) => e.status === "promising" || e.status === "solved").length;
  const ruledStandalone = experiments.filter((e) => e.status === "ruled_out_standalone").length;
  const ruledOut = experiments.filter((e) => e.status === "ruled_out").length;
  const cribScores = experiments
    .map((e) => e.crib_best)
    .filter((v) => typeof v === "number");
  const bestCrib = cribScores.length ? Math.max(...cribScores) : null;

  document.getElementById("stat-total").textContent = String(total);
  document.getElementById("stat-running").textContent = String(running);
  document.getElementById("stat-promising").textContent = String(promising);
  document.getElementById("stat-ruled-standalone").textContent = String(ruledStandalone);
  document.getElementById("stat-ruled-out").textContent = String(ruledOut);
  document.getElementById("stat-best-crib").textContent =
    bestCrib === null ? "— / 24" : `${bestCrib} / 24`;
}

function renderCipherStrip(k4) {
  const grid = document.getElementById("cipher-grid");
  const cursor = document.getElementById("cipher-cursor");
  document.getElementById("k4-ioc").textContent = `IoC ${k4.ioc.toFixed(5)}`;

  if (grid.childElementCount === k4.length) {
    return;
  }

  const frag = document.createDocumentFragment();
  for (let i = 0; i < k4.ciphertext.length; i++) {
    const ch = k4.ciphertext[i];
    const pt = k4.crib_map[String(i)] || "";
    const pos1 = i + 1;

    const cell = document.createElement("div");
    cell.className = `cipher-cell mono${pt ? " is-crib" : ""}`;
    cell.setAttribute("role", "listitem");
    cell.innerHTML = `
      <span class="pos">${pos1 % 5 === 0 || pos1 === 1 || pt ? pos1 : ""}</span>
      <span class="ct">${ch}</span>
      <span class="pt">${pt || "·"}</span>
    `;

    cell.addEventListener("mouseenter", () => {
      cursor.textContent = pt
        ? `位置 ${pos1} (0-idx ${i}): 暗号文 ${ch} → 公式クリブ ${pt}`
        : `位置 ${pos1} (0-idx ${i}): 暗号文 ${ch}（平文未確定）`;
    });

    frag.appendChild(cell);
  }
  grid.innerHTML = "";
  grid.appendChild(frag);
}

function renderCategoryPills(experiments) {
  const container = document.getElementById("category-pills");
  const counts = { all: experiments.length };
  for (const exp of experiments) {
    const cat = exp.category || "other";
    counts[cat] = (counts[cat] || 0) + 1;
  }

  const ordered = Object.keys(CATEGORY_LABELS).filter(
    (k) => k === "all" || counts[k] > 0
  );

  container.innerHTML = ordered
    .map((key) => {
      const active = state.category === key ? " active" : "";
      const label = CATEGORY_LABELS[key] || key;
      const count = counts[key] || 0;
      return `<button type="button" class="pill-btn${active}" data-category="${key}" role="tab" aria-selected="${state.category === key}">${escapeHtml(label)} (${count})</button>`;
    })
    .join("");

  container.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.category = btn.dataset.category;
      renderAll();
    });
  });
}

function getFilteredExperiments(experiments) {
  const q = state.search.trim().toLowerCase();
  const filtered = experiments.filter((exp) => {
    if (state.category !== "all" && (exp.category || "other") !== state.category) {
      return false;
    }
    if (state.status !== "all" && exp.status !== state.status) {
      return false;
    }
    if (q) {
      const hay = [
        exp.id,
        exp.title,
        exp.summary,
        exp.details,
        exp.script,
        ...(exp.tags || []),
      ]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    let va = a[state.sortKey];
    let vb = b[state.sortKey];
    if (state.sortKey === "crib_best") {
      va = typeof va === "number" ? va : -1;
      vb = typeof vb === "number" ? vb : -1;
    } else {
      va = String(va ?? "");
      vb = String(vb ?? "");
    }
    if (va < vb) return state.sortAsc ? -1 : 1;
    if (va > vb) return state.sortAsc ? 1 : -1;
    return 0;
  });

  return filtered;
}

function renderTable(experiments) {
  const tbody = document.getElementById("exp-tbody");
  const empty = document.getElementById("empty-state");
  const rows = getFilteredExperiments(experiments);

  if (!rows.length) {
    tbody.innerHTML = "";
    empty.hidden = false;
    return;
  }
  empty.hidden = true;

  if (!state.selectedId || !experiments.some((e) => e.id === state.selectedId)) {
    state.selectedId = rows[0].id;
  }

  tbody.innerHTML = rows
    .map((exp) => {
      const selected = exp.id === state.selectedId ? " selected" : "";
      const catLabel = CATEGORY_LABELS[exp.category] || exp.category || "その他";
      const statusLabel = STATUS_LABELS[exp.status] || exp.status;
      const cribText =
        typeof exp.crib_best === "number" ? `${exp.crib_best} / 24` : "—";
      return `
        <tr class="${selected}" data-id="${escapeHtml(exp.id)}" tabindex="0">
          <td class="col-id mono">${escapeHtml(exp.id)}</td>
          <td>
            <div class="title-main">${escapeHtml(exp.title)}</div>
            <div class="title-sub">${escapeHtml(exp.summary)}</div>
          </td>
          <td class="cat-label">${escapeHtml(catLabel)}</td>
          <td>
            <span class="badge status-${escapeHtml(exp.status)}">
              <span class="badge-dot" aria-hidden="true"></span>
              ${escapeHtml(statusLabel)}
            </span>
            ${evidenceHtml(exp)}
          </td>
          <td class="crib-cell mono">${cribText}</td>
          <td class="updated-cell mono">${formatDate(exp.updated_at)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    const select = () => {
      state.selectedId = tr.dataset.id;
      renderTable(state.data.experiments);
      renderInspector(state.data.experiments);
    };
    tr.addEventListener("click", select);
    tr.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        select();
      }
    });
  });
}

function renderInspector(experiments) {
  const el = document.getElementById("inspector-content");
  const exp = experiments.find((e) => e.id === state.selectedId);
  if (!exp) {
    el.innerHTML = `<div class="inspector-empty">左の一覧から手法を選択すると、検証メモやスクリプト情報を表示します。</div>`;
    return;
  }

  const statusLabel = STATUS_LABELS[exp.status] || exp.status;
  const catLabel = CATEGORY_LABELS[exp.category] || exp.category || "その他";
  const cribText = typeof exp.crib_best === "number" ? `${exp.crib_best} / 24` : "未計測";
  const iocText = typeof exp.ioc === "number" ? exp.ioc.toFixed(5) : "—";
  const tagsHtml = (exp.tags || [])
    .map((t) => `<span class="tag">${escapeHtml(t)}</span>`)
    .join("");

  el.innerHTML = `
    <div class="inspector-head">
      <div>
        <div class="inspector-id mono">${escapeHtml(exp.id)} · ${escapeHtml(catLabel)}</div>
        <h2 class="inspector-title">${escapeHtml(exp.title)}</h2>
      </div>
      <span class="badge status-${escapeHtml(exp.status)}">
        <span class="badge-dot" aria-hidden="true"></span>
        ${escapeHtml(statusLabel)}
      </span>
    </div>

    <div class="inspector-metrics">
      <div class="metric-pair">
        <span>最大クリブ一致</span>
        <strong class="mono">${cribText}</strong>
      </div>
      <div class="metric-pair">
        <span>復号文 IoC</span>
        <strong class="mono">${iocText}</strong>
      </div>
      <div class="metric-pair">
        <span>最終更新</span>
        <strong class="mono">${formatDate(exp.updated_at)}</strong>
      </div>
    </div>

    <div class="inspector-section">
      <h3>概要</h3>
      <p>${escapeHtml(exp.summary)}</p>
      ${
        exp.evidence
          ? `<p class="evidence-line">証拠の種類: ${evidenceHtml(exp)}${
              exp.evidence_note ? ` ${escapeHtml(exp.evidence_note)}` : ""
            }</p>`
          : ""
      }
      <button type="button" class="paper-link" data-paper-id="${escapeHtml(exp.id)}">この手法の手計算での実行性を見る</button>
    </div>

    ${
      exp.details
        ? `<div class="inspector-section">
            <h3>詳細・検証ログ</h3>
            <p>${escapeHtml(exp.details)}</p>
          </div>`
        : ""
    }

    ${
      exp.candidate_preview
        ? `<div class="inspector-section">
            <h3>最良候補プレビュー</h3>
            <pre class="code-block mono">${escapeHtml(exp.candidate_preview)}</pre>
          </div>`
        : ""
    }

    <div class="inspector-section">
      <h3>検証スクリプト</h3>
      <pre class="code-block mono">${escapeHtml(exp.script || "未作成")}</pre>
    </div>

    ${
      tagsHtml
        ? `<div class="inspector-section">
            <h3>タグ</h3>
            <div class="tag-list">${tagsHtml}</div>
          </div>`
        : ""
    }
  `;
}

const paperRatings = {
  light: "軽い手順", heavy: "準備・転記が多い", impractical: "手作業では非現実的",
  unknown: "情報不足", na: "評価対象外",
};
const paperClues = { candidate: "手掛かり候補あり", unknown: "由来が未特定", na: "評価対象外" };
let lastPaperRender = "";

function renderPaper() {
  if (state.activeView !== "paper" || !state.data) return;
  const search = document.getElementById("paper-search").value.trim().toLowerCase();
  const load = document.getElementById("paper-load").value;
  const clue = document.getElementById("paper-clue").value;
  const experiments = state.data.experiments;
  const signature = JSON.stringify([search, load, clue, experiments.map(e => [e.id, e.title])]);
  if (signature === lastPaperRender) return;
  lastPaperRender = signature;
  let total = 0;
  let impractical = 0;
  const rows = [];
  for (const exp of experiments) {
    const methods = paperMethods.filter(m => m.ids.includes(exp.id));
    if (!methods.length) methods.push({
      name: exp.title, prep: "unknown", preparation: "準備手順は未評価。",
      work: "unknown", procedure: "この手法の復号手順は未評価。", clue: "unknown", origin: "評価の追加待ち。",
    });
    for (const m of methods) {
      total++;
      if (m.prep === "impractical" || m.work === "impractical") impractical++;
      if (load && load !== m.prep && load !== m.work) continue;
      if (clue && clue !== m.clue) continue;
      const words = [exp.id, exp.title, m.name, m.preparation, m.procedure, m.origin].join(" ").toLowerCase();
      if (search && !words.includes(search)) continue;
      rows.push({exp, m});
    }
  }
  const output = document.getElementById("paper-results");
  document.getElementById("paper-count").textContent =
    `表示 ${rows.length} / ${total} 件（登録仮説 ${experiments.length} 件） · 全体で手作業が非現実的と判定したもの ${impractical} 件`;
  if (!rows.length) {
    output.innerHTML = '<p class="paper-empty">この条件に該当する手法はありません。</p>';
    return;
  }
  function cell(column, label, tone, note) {
    return `<td data-column="${column}"><span class="paper-rating paper-${tone}">${label}</span>
      <span class="paper-note">${escapeHtml(note)}</span></td>`;
  }
  output.innerHTML = `<table class="paper-table" aria-label="派生手法別の手作業と鍵の手掛かり">
    <thead><tr><th>仮説・派生手法</th><th>鍵の準備</th><th>本文97文字の処理</th><th>鍵の手掛かり</th></tr></thead>
    <tbody>${rows.map(({exp, m}) => `<tr><th scope="row">
      <button type="button" class="paper-link mono" data-experiment="${escapeHtml(exp.id)}" aria-label="${escapeHtml(exp.id)} の検証詳細を見る">${escapeHtml(exp.id)}</button>
      <span class="paper-name">${escapeHtml(m.name)}</span></th>
      ${cell("鍵の準備", paperRatings[m.prep], m.prep, m.preparation)}
      ${cell("本文97文字の処理", paperRatings[m.work], m.work, m.procedure)}
      ${cell("鍵の手掛かり", paperClues[m.clue], "clue", m.origin)}
      </tr>`).join("")}</tbody></table>`;
}

function renderGitCommits(commits) {
  const list = document.getElementById("git-list");
  if (!commits || !commits.length) {
    list.innerHTML = `<li class="git-subject">コミット履歴はまだありません</li>`;
    return;
  }
  list.innerHTML = commits
    .map(
      (c) => `
      <li>
        <span class="git-hash mono">${escapeHtml(c.hash)}</span>
        <span class="git-subject" title="${escapeHtml(c.subject)}">${escapeHtml(c.subject)}</span>
        <span class="git-date mono">${escapeHtml(c.date)}</span>
      </li>
    `
    )
    .join("");
}

function renderAll() {
  if (!state.data) return;
  renderSummary(state.data.experiments);
  renderCipherStrip(state.data.k4);
  renderCategoryPills(state.data.experiments);
  renderTable(state.data.experiments);
  renderInspector(state.data.experiments);
  renderGitCommits(state.data.git_commits);
  renderPaper();
}

async function fetchState() {
  const conn = document.getElementById("connection-status");
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
    renderAll();
    conn.textContent = "ローカルサーバー接続済み (http://127.0.0.1:8404)";
    const now = new Date();
    document.getElementById("last-sync").textContent =
      `最終同期: ${now.toTimeString().slice(0, 8)}`;
  } catch (err) {
    conn.textContent = `接続エラー: ${err.message}`;
  }
}

function setupControls() {
  const paperSearch = document.getElementById("paper-search");
  const paperLoad = document.getElementById("paper-load");
  const paperClue = document.getElementById("paper-clue");
  paperSearch.addEventListener("input", renderPaper);
  paperLoad.addEventListener("change", renderPaper);
  paperClue.addEventListener("change", renderPaper);
  document.getElementById("paper-reset").addEventListener("click", () => {
    paperSearch.value = paperLoad.value = paperClue.value = "";
    renderPaper();
    paperSearch.focus();
  });
  document.getElementById("inspector-content").addEventListener("click", e => {
    const btn = e.target.closest("[data-paper-id]");
    if (!btn) return;
    paperSearch.value = btn.dataset.paperId;
    paperLoad.value = paperClue.value = "";
    switchView("paper");
    paperSearch.focus();
  });
  document.getElementById("paper-results").addEventListener("click", e => {
    const btn = e.target.closest("[data-experiment]");
    if (!btn) return;
    state.selectedId = btn.dataset.experiment;
    state.search = document.getElementById("search-input").value = state.selectedId;
    state.category = state.status = "all";
    document.getElementById("status-filter").value = "all";
    switchView("k4");
    renderAll();
    document.querySelector("#exp-tbody tr.selected")?.focus();
  });
  document.getElementById("search-input").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderTable(state.data ? state.data.experiments : []);
  });

  document.getElementById("status-filter").addEventListener("change", (e) => {
    state.status = e.target.value;
    renderTable(state.data ? state.data.experiments : []);
  });

  document.querySelectorAll(".sort-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.sort;
      if (state.sortKey === key) {
        state.sortAsc = !state.sortAsc;
      } else {
        state.sortKey = key;
        state.sortAsc = key !== "crib_best" && key !== "updated_at";
      }
      renderTable(state.data ? state.data.experiments : []);
    });
  });

  document.getElementById("refresh-btn").addEventListener("click", () => {
    fetchState();
  });

  const autoCheckbox = document.getElementById("auto-refresh");
  const syncTimer = () => {
    if (state.timerId) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    if (autoCheckbox.checked) {
      state.timerId = setInterval(fetchState, 5000);
    }
  };
  autoCheckbox.addEventListener("change", syncTimer);
  syncTimer();

  // Top view switcher (K4 vs K1-K3)
  document.querySelectorAll(".view-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchView(btn.dataset.view);
    });
  });

  // K1-K3 section tabs
  document.querySelectorAll("[data-ksec]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.k123Section = btn.dataset.ksec;
      document.querySelectorAll("[data-ksec]").forEach((b) => {
        const active = b.dataset.ksec === state.k123Section;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      renderK123();
    });
  });

  if (window.location.hash === "#paper") {
    switchView("paper");
  } else if (window.location.hash === "#k123") {
    switchView("k123");
  } else if (window.location.hash === "#panel") {
    switchView("panel");
  } else if (window.location.hash === "#matrix") {
    switchView("matrix");
  } else if (window.location.hash === "#clues") {
    switchView("clues");
  } else if (window.location.hash === "#berlin") {
    switchView("berlin");
  }
}

async function switchView(view) {
  const valid = ["k4", "k123", "panel", "matrix", "clues", "berlin", "paper"];
  state.activeView = valid.includes(view) ? view : "k4";
  document.getElementById("view-k4").hidden = state.activeView !== "k4";
  document.getElementById("view-paper").hidden = state.activeView !== "paper";
  document.getElementById("view-k123").hidden = state.activeView !== "k123";
  document.getElementById("view-panel").hidden = state.activeView !== "panel";
  document.getElementById("view-matrix").hidden = state.activeView !== "matrix";
  document.getElementById("view-clues").hidden = state.activeView !== "clues";
  document.getElementById("view-berlin").hidden = state.activeView !== "berlin";
  document.querySelectorAll(".view-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === state.activeView);
  });
  if (history.replaceState) {
    history.replaceState(null, "", `#${state.activeView}`);
  }
  if (state.activeView === "paper") {
    renderPaper();
  } else if (state.activeView === "k123") {
    if (!state.k123) {
      await fetchK123();
    }
    renderK123();
  } else if (state.activeView === "panel") {
    if (!state.sculpture) {
      await fetchSculpture();
    }
    renderSculpture();
  } else if (state.activeView === "matrix") {
    if (window.renderMatrixShiftsView) {
      await window.renderMatrixShiftsView();
    }
  } else if (state.activeView === "clues") {
    if (!state.clues) {
      await fetchClues();
    }
    renderClues();
  } else if (state.activeView === "berlin") {
    if (!state.clues) {
      await fetchClues(document.getElementById("berlin-body"));
    }
    if (state.clues) renderBerlinClock();
  }
}

async function fetchClues(body = document.getElementById("clues-body")) {
  try {
    const res = await fetch("/clues.json", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.clues = await res.json();
  } catch (err) {
    body.innerHTML = `<div class="k123-panel">前提データの読み込みに失敗しました: ${escapeHtml(err.message)}</div>`;
  }
}

function evidenceLinks(keys) {
  return keys.map((key) => {
    const [label, url] = state.clues.sources[key];
    return `<a href="${escapeHtml(url)}">${escapeHtml(label)}</a>`;
  }).join(" · ");
}

function laterClockEvidence() {
  const { heading, body, sources } = state.clues.later;
  return `<details class="k123-panel"><summary>後日の作者説明を読む（2025年11月）</summary>
    <h3>${escapeHtml(heading)}</h3><p>${escapeHtml(body)}</p>
    <small>${evidenceLinks(sources)}</small></details>`;
}

function renderClues() {
  if (!state.clues) return;
  const c = state.clues;
  const body = document.getElementById("clues-body");

  const statHtml = c.stat_facts
    .map(
      (f) => `
      <div class="stat-fact">
        <div class="stat-fact-label">${escapeHtml(f.label)}</div>
        <div class="stat-fact-val mono">${escapeHtml(f.value)}</div>
      </div>
    `
    )
    .join("");

  const tiersHtml = c.tiers
    .map(
      (t) => `
      <section class="k123-panel">
        <div class="tier-head">
          <span class="tier-badge ${escapeHtml(t.id)}">${escapeHtml(t.badge)}</span>
          <h3 style="margin:0; font-size:0.96rem;">${escapeHtml(t.title)}</h3>
          <span class="tier-subtitle">${escapeHtml(t.subtitle)}</span>
        </div>
        <div class="clue-list">
          ${t.items
            .map(
              (item) => `
              <div class="clue-item">
                <h4>${escapeHtml(item.heading)}</h4>
                <p>${escapeHtml(item.body)}</p>
                <small>${evidenceLinks(item.sources)}</small>
              </div>
            `
            )
            .join("")}
        </div>
      </section>
    `
    )
    .join("");

  const debunkRows = c.debunked
    .map(
      (d) => `
      <tr>
        <td><strong>${escapeHtml(d.claim)}</strong></td>
        <td><span class="badge">${escapeHtml(d.verdict)}</span></td>
        <td>${escapeHtml(d.reason)}<br><small>${evidenceLinks(d.sources)}</small></td>
      </tr>
    `
    )
    .join("");

  body.innerHTML = `
    <div class="k123-header">
      <div>
        <h2>K4 の前提とエビデンス</h2>
        <div class="k123-header-meta">
          <span>原資料の公開時期と、暗号文から再計算できる事実。既知の平文は作者公表の24文字を使用。</span>
        </div>
      </div>
    </div>

    <section class="k123-panel">
      <div class="k123-panel-head"><h3>97文字から再計算した値</h3></div>
      <div class="stat-fact-strip">${statHtml}</div>
      <p>間隔7で同じ文字が9組ある。文字の度数を保って10万回並べ替えると、間隔7だけで9組以上は477回。元の探索と同じく間隔1〜48のどれかで9組以上なら9,041回だった。再計算は <code>experiments/review_wave6.py</code>。</p>
    </section>

    ${tiersHtml}

    <section class="k123-panel">
      <div class="k123-panel-head"><h3>刻字と訂正記録で確かめられること</h3></div>
      <div class="table-scroll">
        <table class="debunk-table">
          <thead>
            <tr>
              <th style="width:34%;">よく見られる説</th>
              <th style="width:16%;">判定</th>
              <th>根拠</th>
            </tr>
          </thead>
          <tbody>${debunkRows}</tbody>
        </table>
      </div>
    </section>
    ${laterClockEvidence()}
  `;
}

async function fetchSculpture() {
  const body = document.getElementById("sculpture-body");
  try {
    const res = await fetch("/api/sculpture", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.sculpture = await res.json();
  } catch (err) {
    body.innerHTML = `<div class="k123-panel">彫刻パネルデータの読み込みに失敗しました: ${escapeHtml(err.message)}</div>`;
  }
}

function renderSculpture() {
  if (!state.sculpture) return;
  const s = state.sculpture;
  const body = document.getElementById("sculpture-body");

  const filteredRows = s.rows.filter((r) => {
    if (state.panelScope === "k4") return r.row >= 25;
    if (state.panelScope === "upper") return r.row <= 14;
    if (state.panelScope === "lower") return r.row >= 15;
    return true;
  });

  const colHeaders = Array.from({ length: s.max_cols }, (_, i) => {
    const c = i + 1;
    return `<div class="s-col-header mono">${c === 1 || c % 5 === 0 || c === 31 ? c : ""}</div>`;
  }).join("");

  const rowsHtml = filteredRows
    .map((r) => {
      const divider = state.panelScope === "all" && r.row === 15 ? " half-divider" : "";
      const cells = r.cells
        .map((c) => {
          const classes = ["s-cell", "mono", `sec-${c.section}`];
          if (c.is_question_mark) classes.push("is-qmark");
          if (c.is_raised) classes.push("is-raised");
          if (state.panelShowCribs && c.k4_crib_char) classes.push("is-crib");
          const sub =
            state.panelShowCribs && c.k4_crib_char
              ? `<span class="s-crib-sub">${c.k4_crib_char}</span>`
              : "";
          return `<div class="${classes.join(" ")}" data-r="${c.row}" data-c="${c.col}" data-sec="${c.section}" data-sidx="${c.section_index}" data-ch="${c.char}" data-k4i="${c.k4_index ?? ""}" data-crib="${c.k4_crib_char ?? ""}" data-cword="${c.k4_crib_word ?? ""}" data-raised="${c.is_raised ? "1" : ""}">${c.char}${sub}</div>`;
        })
        .join("");
      const padCount = s.max_cols - r.cells.length;
      const pads = padCount > 0 ? "<div></div>".repeat(padCount) : "";
      return `
        <div class="s-row${divider}">
          <div class="s-row-num mono">R${String(r.row).padStart(2, "0")}</div>
          ${cells}${pads}
          <div class="s-row-len mono">${r.length}</div>
        </div>
      `;
    })
    .join("");

  const scopeBtns = [
    ["all", "全体表示 (28行)"],
    ["k4", "K4周辺のみ (25〜28行)"],
    ["upper", "上半部 K1–K2 (1〜14行)"],
    ["lower", "下半部 K3–K4 (15〜28行)"],
  ]
    .map(
      ([k, label]) =>
        `<button type="button" class="pill-btn${state.panelScope === k ? " active" : ""}" data-pscope="${k}">${label}</button>`
    )
    .join("");

  body.innerHTML = `
    <div class="k123-header">
      <div>
        <h2>Kryptos 銅板彫刻 暗号文パネル実物配置（28行・全${s.total_chars}文字）</h2>
        <div class="k123-header-meta">
          <span>英字: <strong class="mono">${s.total_letters}</strong></span>
          <span>「?」記号: <strong class="mono">${s.total_question_marks}</strong></span>
          <span>K4開始位置: <strong class="mono">25行目 28列目（OBKR）</strong>＋26〜28行目 各31文字</span>
        </div>
      </div>
      <div class="stepper-controls">
        <label class="toggle-control">
          <input type="checkbox" id="panel-crib-toggle" ${state.panelShowCribs ? "checked" : ""} />
          <span>K4クリブを重ねて表示</span>
        </label>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head">
        <div class="stepper-controls">${scopeBtns}</div>
        <div class="cipher-cursor mono" id="panel-cursor">文字にカーソルを合わせると物理座標（行・列）を表示</div>
      </div>

      <div class="panel-legend" style="margin-bottom: 10px;">
        <span class="legend-item"><span class="legend-dot legend-k1"></span>K1 (1–2行)</span>
        <span class="legend-item"><span class="legend-dot legend-k2"></span>K2 (3–14行)</span>
        <span class="legend-item"><span class="legend-dot legend-k3"></span>K3 (15–25行27列)</span>
        <span class="legend-item"><span class="legend-dot legend-k4"></span>K4 (25行28列–28行)</span>
        <span class="legend-item"><span class="legend-dot legend-crib"></span>K4公式クリブ</span>
        <span class="legend-item"><span class="legend-dot legend-raised"></span>物理的隆起文字 (15行目 Y·A·R)</span>
      </div>

      <div class="sculpture-wrap">
        <div class="sculpture-grid" id="sculpture-grid">
          <div class="s-row">
            <div class="s-row-num"></div>
            ${colHeaders}
            <div class="s-row-len mono">文字数</div>
          </div>
          ${rowsHtml}
        </div>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head"><h3>物理配置から見えるポイント</h3></div>
      <ul class="k123-notes">
        <li><strong>K4の開始位置</strong>: 25行目の27列目（K3末尾の <code>?</code>）の直後から改行なしで <code>OBKR</code> が始まり、26〜28行目が各31文字でちょうど <code>4 + 31 + 31 + 31 = 97文字</code> になる。</li>
        <li><strong>BERLINCLOCK の行またぎ</strong>: 27行目末尾（29〜31列: <code>NYP</code> → <code>BER</code>）から28行目先頭（1〜8列: <code>VTTMZFPK</code> → <code>LINCLOCK</code>）へまたがって配置されている。</li>
        <li><strong>15行目の隆起文字</strong>: 下半部先頭（K3冒頭 <code>ENDYAHR</code>）の <code>Y</code>（4列）・<code>A</code>（5列）・<code>R</code>（7列）が実物の銅板上で約1cm上方にずれて彫られている。</li>
      </ul>
    </div>

    ${renderRightTableauSection()}
  `;

  document.querySelectorAll("[data-pscope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.panelScope = btn.dataset.pscope;
      renderSculpture();
    });
  });

  document.getElementById("panel-crib-toggle").addEventListener("change", (e) => {
    state.panelShowCribs = e.target.checked;
    renderSculpture();
  });

  const cursor = document.getElementById("panel-cursor");
  document.getElementById("sculpture-grid").addEventListener("mouseover", (ev) => {
    const cell = ev.target.closest(".s-cell");
    if (!cell) return;
    const r = cell.dataset.r;
    const c = cell.dataset.c;
    const sec = cell.dataset.sec;
    const sidx = Number(cell.dataset.sidx) + 1;
    const ch = cell.dataset.ch;
    let msg = `行 ${r} / 列 ${c} · ${sec} #${sidx} · 文字 "${ch}"`;
    if (cell.dataset.crib) {
      msg += ` → クリブ "${cell.dataset.crib}" (${cell.dataset.cword})`;
    }
    if (cell.dataset.raised) {
      msg += ` [物理的隆起文字]`;
    }
    cursor.textContent = msg;
  });

  const rCursor = document.getElementById("right-tableau-cursor");
  const rGrid = document.getElementById("right-tableau-grid");
  if (rGrid && rCursor) {
    rGrid.addEventListener("mouseover", (ev) => {
      const cell = ev.target.closest(".rt-cell");
      if (!cell) return;
      const r = cell.dataset.r;
      const c = cell.dataset.c;
      const ch = cell.dataset.ch;
      let msg = `右パネル 行 ${r} / 列 ${c} · 文字 "${ch === " " ? "空白" : ch}"`;
      if (cell.dataset.extraL) {
        msg += " ★ 理論表にない唯一の余分文字 L（左パネルの浮いた YAR と同じ15行目・左右869マス揃え）";
      } else if (cell.dataset.hill) {
        msg += ` [右端縦読み H-I-L-L の "${ch}"]`;
      } else if (cell.dataset.blank) {
        msg += " [見出し行左端の空白マス]";
      } else if (Number(r) === 15) {
        msg += " [15行目：左パネルの浮いた YAR と同じ高さ]";
      } else if (Number(r) >= 25) {
        msg += " [25〜28行目：左パネルの K4 と同じ高さ]";
      }
      rCursor.textContent = msg;
    });
  }

  // Bind 28x31 overlay controls
  document.querySelectorAll("[data-ov-align]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.overlayAlign = btn.dataset.ovAlign;
      renderSculpture();
    });
  });
  document.querySelectorAll("[data-ov-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.overlayScope = btn.dataset.ovScope;
      renderSculpture();
    });
  });
  const ovMirror = document.getElementById("ov-mirror-toggle");
  if (ovMirror) {
    ovMirror.addEventListener("change", (e) => {
      state.overlayMirror = e.target.checked;
      renderSculpture();
    });
  }
  const ovEq = document.getElementById("ov-eq-toggle");
  if (ovEq) {
    ovEq.addEventListener("change", (e) => {
      state.overlayHighlightEq = e.target.checked;
      renderSculpture();
    });
  }
  const ovGrid = document.getElementById("ov-grid");
  const ovCursor = document.getElementById("ov-cursor");
  if (ovGrid && ovCursor) {
    ovGrid.addEventListener("mouseover", (ev) => {
      const cell = ev.target.closest(".ov-cell");
      if (!cell) return;
      const r = cell.dataset.r;
      const c = cell.dataset.c;
      const lch = cell.dataset.lch;
      const rch = cell.dataset.rch;
      const eq = lch && rch && lch === rch && lch !== "?" && lch !== " ";
      let msg = `28×31 行 ${r} / 列 ${c} · 左="${lch || "—"}" / 右="${rch === " " ? "空白" : (rch || "—")}"`;
      if (eq) msg += " ★ 左右一致！";
      if (cell.dataset.crib) msg += ` · K4クリブ "${cell.dataset.crib}"`;
      if (cell.dataset.sec) msg += ` (${cell.dataset.sec})`;
      ovCursor.textContent = msg;
    });
  }
}

const RIGHT_TABLEAU_ROWS = [
  " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
  "AKRYPTOSABCDEFGHIJLMNQUVWXZKRYP",
  "BRYPTOSABCDEFGHIJLMNQUVWXZKRYPT",
  "CYPTOSABCDEFGHIJLMNQUVWXZKRYPTO",
  "DPTOSABCDEFGHIJLMNQUVWXZKRYPTOS",
  "ETOSABCDEFGHIJLMNQUVWXZKRYPTOSA",
  "FOSABCDEFGHIJLMNQUVWXZKRYPTOSAB",
  "GSABCDEFGHIJLMNQUVWXZKRYPTOSABC",
  "HABCDEFGHIJLMNQUVWXZKRYPTOSABCD",
  "IBCDEFGHIJLMNQUVWXZKRYPTOSABCDE",
  "JCDEFGHIJLMNQUVWXZKRYPTOSABCDEF",
  "KDEFGHIJLMNQUVWXZKRYPTOSABCDEFG",
  "LEFGHIJLMNQUVWXZKRYPTOSABCDEFGH",
  "MFGHIJLMNQUVWXZKRYPTOSABCDEFGHI",
  "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
  "OHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
  "PIJLMNQUVWXZKRYPTOSABCDEFGHIJLM",
  "QJLMNQUVWXZKRYPTOSABCDEFGHIJLMN",
  "RLMNQUVWXZKRYPTOSABCDEFGHIJLMNQ",
  "SMNQUVWXZKRYPTOSABCDEFGHIJLMNQU",
  "TNQUVWXZKRYPTOSABCDEFGHIJLMNQUV",
  "UQUVWXZKRYPTOSABCDEFGHIJLMNQUVW",
  "VUVWXZKRYPTOSABCDEFGHIJLMNQUVWX",
  "WVWXZKRYPTOSABCDEFGHIJLMNQUVWXZ",
  "XWXZKRYPTOSABCDEFGHIJLMNQUVWXZK",
  "YXZKRYPTOSABCDEFGHIJLMNQUVWXZKR",
  "ZZKRYPTOSABCDEFGHIJLMNQUVWXZKRY",
  " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
];

function renderRightTableauSection() {
  const maxC = 32;
  const colHeaders = Array.from({ length: maxC }, (_, i) => {
    const c = i + 1;
    const is32 = c === 32 ? " is-col32" : "";
    return `<div class="rt-col-num mono${is32}">${c % 5 === 0 || c === 1 || c === 31 || c === 32 ? c : ""}</div>`;
  }).join("");

  const rowsHtml = RIGHT_TABLEAU_ROWS.map((rowStr, idx) => {
    const r = idx + 1;
    const isRow15 = r === 15;
    const isK4Band = r >= 25;
    const gapClass = r === 15 ? " has-mid-gap" : "";
    const rowCls = `rt-row${gapClass}${isRow15 ? " is-row15" : ""}${isK4Band ? " is-k4-band" : ""}`;
    const cells = Array.from({ length: maxC }, (_, ci) => {
      const c = ci + 1;
      if (ci >= rowStr.length) {
        return `<div class="rt-cell is-empty"></div>`;
      }
      const ch = rowStr[ci];
      const isBlank = ch === " ";
      const isHeaderRow = r === 1 || r === 28;
      const isLabelCol = c === 1 && !isHeaderRow;
      const isExtraL = r === 15 && c === 32;
      const isHill = (r === 13 && c === 31) || (r === 14 && c === 31) || (r === 15 && c === 32) || (r === 16 && c === 31);
      const cls = [
        "rt-cell",
        "mono",
        isBlank ? "is-blank" : "",
        isHeaderRow ? "is-hdr" : "",
        isLabelCol ? "is-lbl" : "",
        isHill && !isExtraL ? "is-hill" : "",
        isExtraL ? "is-extra-l" : "",
      ].filter(Boolean).join(" ");
      return `<div class="${cls}" data-r="${r}" data-c="${c}" data-ch="${ch}"${isExtraL ? ' data-extra-l="1"' : ""}${isHill ? ' data-hill="1"' : ""}${isBlank ? ' data-blank="1"' : ""}>${isBlank ? "␣" : ch}</div>`;
    }).join("");

    return `<div class="${rowCls}">
      <div class="rt-row-num mono">${String(r).padStart(2, "0")}</div>
      ${cells}
      <div class="rt-row-len mono${rowStr.length === 32 ? " is-extra-len" : ""}">${rowStr.length}</div>
    </div>`;
  }).join("");

  return `
    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>右パネル：KRYPTOS Vigenère タブロー（全28行・867文字＋空白2マス＝869マス）</h3>
        <div class="rt-legend">
          <span class="rt-leg-extra">■ 15行32列: 唯一の余分な L</span>
          <span class="rt-leg-hill">■ 13–16行右端: H-I-L-L</span>
          <span class="rt-leg-row15">■ 15行目: 左パネル YAR と同じ高さ</span>
          <span class="rt-leg-k4">■ 25–28行目: K4 と同じ高さ</span>
        </div>
      </div>
      <div class="cipher-cursor mono" id="right-tableau-cursor">右パネルのマスにカーソルを合わせると、座標と理論表との照合情報を表示します</div>
      <div class="rt-grid-scroll">
        <div class="rt-grid" id="right-tableau-grid">
          <div class="rt-row rt-head-row">
            <div class="rt-row-num"></div>
            ${colHeaders}
            <div class="rt-row-len mono">文字数</div>
          </div>
          ${rowsHtml}
        </div>
      </div>
      <div class="rt-callout">
        <strong>15行目の左右対比（上下分割ギャップの直下）：</strong>
        左パネル <code class="mono">END<strong>Y A</strong>H<strong>R</strong>OHNLSRHEOCPTEOIBIDYSHNAIA</code>（4・5・7列が隆起した <strong>Y・A・R</strong>、32字）
        ↔ 右パネル <code class="mono">NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJ<strong>L</strong></code>（32列目が理論表にない唯一の余分な <strong>L</strong>、32字）。
        この <code>L</code> が1文字入ることで、左パネル（865英字＋<code>?</code>4個＝<strong>869</strong>）と右パネル（867英字＋空白2マス＝<strong>869</strong>）の総マス数が一致し、13〜16行目の右端が縦に <strong>H-I-L-L</strong> になります。
      </div>
    </div>

    ${renderPanelBalanceSection()}
    ${renderOverlay28x31Section()}
  `;
}

function renderOverlay28x31Section() {
  const leftRows = (state.sculpture && state.sculpture.rows) || [];
  if (leftRows.length !== 28) return "";

  const isStream = state.overlayAlign === "stream";
  const isMirror = state.overlayMirror;

  // Prepare 28 x 31 cells: each entry { lch, rch, sec, crib, raised }
  const leftStream = [];
  for (const row of leftRows) {
    for (const cell of row.cells) {
      leftStream.push(cell);
    }
  }
  const rightStream = [];
  for (let r = 0; r < 28; r++) {
    const str = RIGHT_TABLEAU_ROWS[r];
    for (let c = 0; c < str.length; c++) {
      rightStream.push(str[c]);
    }
  }

  let totalMatches = 0;
  let k4Matches = 0;
  const startRow = state.overlayScope === "k4" ? 25 : state.overlayScope === "lower" ? 15 : 1;

  const colHeaders = Array.from({ length: 31 }, (_, i) => {
    const c = i + 1;
    return `<div class="ov-col-num mono">${c % 5 === 0 || c === 1 || c === 31 ? c : ""}</div>`;
  }).join("");

  const rowsHtml = [];
  for (let r = 1; r <= 28; r++) {
    const cellsHtml = [];
    for (let c = 1; c <= 31; c++) {
      const idx = (r - 1) * 31 + (c - 1);
      let lCell = null;
      let rch = "";
      if (isStream) {
        lCell = leftStream[idx] || null;
        const rIdx = isMirror ? (r - 1) * 31 + (31 - c) : idx;
        rch = rightStream[rIdx] ?? "";
      } else {
        const lr = leftRows[r - 1];
        lCell = lr.cells[c - 1] || null;
        const rStr = RIGHT_TABLEAU_ROWS[r - 1];
        const rc = isMirror ? 31 - c : c - 1;
        rch = rc >= 0 && rc < rStr.length ? rStr[rc] : "";
      }
      const lch = lCell ? lCell.char : "";
      const sec = lCell ? lCell.section : "";
      const crib = lCell ? (lCell.k4_crib_char || "") : "";
      const raised = lCell ? Boolean(lCell.is_raised) : false;
      const isEq = Boolean(lch && rch && lch === rch && lch !== "?" && lch !== " ");
      if (isEq) {
        totalMatches++;
        if (sec === "K4") k4Matches++;
      }

      if (r >= startRow) {
        const cls = [
          "ov-cell",
          "mono",
          sec === "K4" ? "is-k4" : "",
          crib ? "is-crib" : "",
          raised ? "is-raised" : "",
          isEq && state.overlayHighlightEq ? "is-eq" : "",
          rch === " " ? "is-rblank" : "",
        ].filter(Boolean).join(" ");
        cellsHtml.push(
          `<div class="${cls}" data-r="${r}" data-c="${c}" data-lch="${lch}" data-rch="${rch}"${crib ? ` data-crib="${crib}"` : ""}${sec ? ` data-sec="${sec}"` : ""}>
            <span class="ov-l">${lch || "·"}</span>
            <span class="ov-r">${rch === " " ? "␣" : (rch || "·")}</span>
          </div>`
        );
      }
    }
    if (r >= startRow) {
      const gapCls = r === 15 && startRow < 15 ? " has-mid-gap" : "";
      rowsHtml.push(`<div class="ov-row${gapCls}">
        <div class="ov-row-num mono">${String(r).padStart(2, "0")}</div>
        ${cellsHtml.join("")}
      </div>`);
    }
  }

  const tailNote = isStream
    ? `※ 868マス（28×31）に入りきらない869文字目：左="${leftStream[868]?.char || ""}" / 右="${rightStream[868] || ""}"`
    : "※ 物理行モードでは各行の 1〜31 列を重ね合わせ（32〜33列目のはみ出しは除外）";

  return `
    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>28 × 31 整列：左パネル（上段）× 右パネル表（下段）同時表示</h3>
        <div class="ov-stats mono">左右同字一致: <strong>${totalMatches}</strong> / 868 マス（K4内: <strong>${k4Matches}</strong>）</div>
      </div>
      <div class="ov-toolbar">
        <div class="ov-btn-group">
          <span class="ov-lbl">整列:</span>
          <button type="button" class="pill-btn${!isStream ? " active" : ""}" data-ov-align="row">物理行揃え (1〜31列)</button>
          <button type="button" class="pill-btn${isStream ? " active" : ""}" data-ov-align="stream">連続 28×31 折り返し (868マス)</button>
        </div>
        <div class="ov-btn-group">
          <span class="ov-lbl">表示:</span>
          <button type="button" class="pill-btn${state.overlayScope === "all" ? " active" : ""}" data-ov-scope="all">全28行</button>
          <button type="button" class="pill-btn${state.overlayScope === "lower" ? " active" : ""}" data-ov-scope="lower">下半分 (15〜28行)</button>
          <button type="button" class="pill-btn${state.overlayScope === "k4" ? " active" : ""}" data-ov-scope="k4">K4行 (25〜28行)</button>
        </div>
        <label class="ov-chk"><input type="checkbox" id="ov-mirror-toggle"${isMirror ? " checked" : ""} /> 右パネルを左右反転（中央継ぎ目ミラー）</label>
        <label class="ov-chk"><input type="checkbox" id="ov-eq-toggle"${state.overlayHighlightEq ? " checked" : ""} /> 左右同字一致を強調</label>
      </div>
      <div class="cipher-cursor mono" id="ov-cursor">各マス上段＝左パネル（暗号文）、下段＝右パネル（KRYPTOS表）。カーソルを合わせると詳細を表示します</div>
      <div class="ov-grid-scroll">
        <div class="ov-grid" id="ov-grid">
          <div class="ov-row ov-head-row">
            <div class="ov-row-num"></div>
            ${colHeaders}
          </div>
          ${rowsHtml.join("")}
        </div>
      </div>
      <div class="k123-header-meta" style="margin-top:8px;">${tailNote}</div>
    </div>
  `;
}

function renderPanelBalanceSection() {
  const leftRows = (state.sculpture && state.sculpture.rows) || [];
  if (leftRows.length !== 28) return "";

  let lUp = 0, rUp = 0, lLo = 0, rLo = 0, cum = 0;
  const rowsHtml = leftRows.map((lr, i) => {
    const r = i + 1;
    const lLen = lr.length;
    const rLen = RIGHT_TABLEAU_ROWS[i].length;
    const diff = lLen - rLen;
    cum += diff;
    if (r <= 14) { lUp += lLen; rUp += rLen; } else { lLo += lLen; rLo += rLen; }

    const gapCls = r === 15 ? " has-mid-gap" : "";
    const rowCls = `bal-row${gapCls}${r === 15 ? " is-row15" : ""}${r >= 25 ? " is-k4-band" : ""}`;
    const leftBarW = diff > 0 ? diff * 45 : 0;
    const rightBarW = diff < 0 ? Math.abs(diff) * 45 : 0;
    const diffStr = diff > 0 ? `+${diff}` : String(diff);
    const cumStr = cum > 0 ? `+${cum}` : String(cum);
    const note =
      r === 15 ? "YAR行 & 余分なL (32=32)" :
      r === 23 ? "左最長 33 (+2)" :
      r === 24 ? "左最短 29 (-2で相殺)" :
      r === 25 ? "K4開始 (?OBKR)" :
      r >= 26 ? "K4 (31=31)" : "";

    return `<div class="${rowCls}">
      <span class="bal-rnum mono">${String(r).padStart(2, "0")}</span>
      <span class="bal-len mono${lLen !== 31 ? " is-diff" : ""}">${lLen}</span>
      <div class="bal-bar-wrap">
        <div class="bal-half bal-left-half">${leftBarW ? `<span class="bal-bar pos" style="width:${leftBarW}%"></span>` : ""}</div>
        <span class="bal-axis"></span>
        <div class="bal-half bal-right-half">${rightBarW ? `<span class="bal-bar neg" style="width:${rightBarW}%"></span>` : ""}</div>
      </div>
      <span class="bal-len mono${rLen === 32 ? " is-extra-l-len" : ""}">${rLen}</span>
      <span class="bal-diff mono ${diff > 0 ? "pos" : diff < 0 ? "neg" : "zero"}">${diffStr}</span>
      <span class="bal-cum mono ${cum === 0 ? "is-zero" : ""}">${cumStr}</span>
      <span class="bal-note">${note}</span>
    </div>`;
  }).join("");

  return `
    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>左右パネル マス数バランス可視化（全28行・合計 869 ＝ 869）</h3>
        <span class="k123-header-meta">上半分（435 vs 434）と下半分（434 vs 435）がテレコに釣り合い、総マス数が完全一致</span>
      </div>
      <div class="bal-kpi-grid">
        <div class="bal-kpi-card">
          <div class="bal-kpi-lbl">上半分（1〜14行）</div>
          <div class="bal-kpi-val mono">左 ${lUp} <span class="bal-vs">vs</span> 右 ${rUp}</div>
          <div class="bal-kpi-sub">差: <strong class="mono">+1</strong>（左が1マス多い）</div>
        </div>
        <div class="bal-kpi-card is-highlight">
          <div class="bal-kpi-lbl">下半分（15〜28行）</div>
          <div class="bal-kpi-val mono">左 ${lLo} <span class="bal-vs">vs</span> 右 ${rLo}</div>
          <div class="bal-kpi-sub">差: <strong class="mono">-1</strong>（15行目の余分な <strong>L</strong> で右が 434→435）</div>
        </div>
        <div class="bal-kpi-card is-match">
          <div class="bal-kpi-lbl">全28行 合計</div>
          <div class="bal-kpi-val mono">左 ${lUp + lLo} ＝ 右 ${rUp + rLo}</div>
          <div class="bal-kpi-sub">左: 865英字+<code>?</code>4 ／ 右: 867英字+空白2（<strong>差 0</strong>）</div>
        </div>
      </div>
      <div class="bal-table-wrap">
        <div class="bal-row bal-head">
          <span class="bal-rnum">行</span>
          <span class="bal-len">左</span>
          <span class="bal-bar-hdr">左が多い ◀ 0 ▶ 右が多い</span>
          <span class="bal-len">右</span>
          <span class="bal-diff">差</span>
          <span class="bal-cum">累積</span>
          <span class="bal-note">メモ</span>
        </div>
        ${rowsHtml}
      </div>
    </div>
  `;
}

async function fetchK123() {
  const body = document.getElementById("k123-body");
  try {
    const res = await fetch("/api/k123", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.k123 = await res.json();
  } catch (err) {
    body.innerHTML = `<div class="k123-panel">K1〜K3データの読み込みに失敗しました: ${escapeHtml(err.message)}</div>`;
  }
}

function renderK123() {
  if (!state.k123) return;
  if (state.k123Section === "k3") {
    renderK3Visualizer(state.k123.k3);
  } else {
    renderQuagmireVisualizer(state.k123[state.k123Section], state.k123.alphabet);
  }
}

function renderQuagmireVisualizer(sec, alphabet) {
  const body = document.getElementById("k123-body");
  const pos = Math.max(0, Math.min(state.quagIndex[state.k123Section] || 0, sec.length - 1));
  const ctChar = sec.ciphertext[pos];
  const keyChar = sec.key[pos % sec.key.length];
  const ptChar = sec.plaintext[pos];

  const keyShift = alphabet.indexOf(keyChar);
  const ctPosBase = alphabet.indexOf(ctChar);
  const ptPosBase = alphabet.indexOf(ptChar);
  const shiftedAlphabet = alphabet.slice(keyShift) + alphabet.slice(0, keyShift);

  const idxCells = Array.from({ length: 26 }, (_, i) => `<div class="t-cell idx-cell mono">${i}</div>`).join("");
  const baseRowCells = [...alphabet]
    .map((ch, i) => `<div class="t-cell mono${i === ptPosBase ? " is-pt-match" : ""}">${ch}</div>`)
    .join("");
  const shiftedRowCells = [...shiftedAlphabet]
    .map((ch, i) => {
      let cls = "t-cell mono";
      if (i === ptPosBase) cls += " is-ct-match";
      else if (i === 0) cls += " is-key-start";
      return `<div class="${cls}">${ch}</div>`;
    })
    .join("");

  const stripHtml = [...sec.ciphertext]
    .map((c, i) => {
      const k = sec.key[i % sec.key.length];
      const p = sec.plaintext[i];
      const active = i === pos ? " active" : "";
      return `
        <button type="button" class="align-cell mono${active}" data-qidx="${i}" title="位置 ${i + 1}: 暗号 ${c} / 鍵 ${k} → 平文 ${p}">
          <span class="a-ct">${c}</span>
          <span class="a-key">${k}</span>
          <span class="a-pt">${p}</span>
        </button>
      `;
    })
    .join("");

  body.innerHTML = `
    <div class="k123-header">
      <div>
        <h2>${escapeHtml(sec.title)}</h2>
        <div class="k123-header-meta">
          <span>方式: <strong>${escapeHtml(sec.method)}</strong></span>
          <span>鍵ワード: <strong class="mono">${escapeHtml(sec.key)}</strong>（${sec.key.length}文字周期）</span>
          <span>文字数: <strong class="mono">${sec.length}</strong></span>
        </div>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>1文字ずつの復号メカニズム（KRYPTOS表シフト）</h3>
        <div class="stepper-controls">
          <button type="button" class="btn-secondary" id="q-prev" ${pos === 0 ? "disabled" : ""}>← 前へ</button>
          <span class="mono">位置 ${pos + 1} / ${sec.length}</span>
          <button type="button" class="btn-secondary" id="q-next" ${pos === sec.length - 1 ? "disabled" : ""}>次へ →</button>
        </div>
      </div>

      <div class="formula-bar mono">
        <span>暗号文 <span class="hl-ct">${ctChar}</span>（表位置 ${ctPosBase}）</span>
        <span>−</span>
        <span>鍵 <span class="hl-key">${keyChar}</span>（シフト ${keyShift}）</span>
        <span>≡</span>
        <span>平文 <span class="hl-pt">${ptChar}</span>（表位置 ${ptPosBase}）</span>
        <span style="color: var(--ink-secondary); font-family: var(--font-sans); font-size: 12px;">※ 下段の「${keyChar}」始まり行から「${ctChar}」を探し、真上の平文を読む</span>
      </div>

      <div class="tableau-wrap">
        <div class="tableau-row">
          <div class="tableau-label">列番号</div>
          ${idxCells}
        </div>
        <div class="tableau-row">
          <div class="tableau-label">平文行（KRYPTOS）</div>
          ${baseRowCells}
        </div>
        <div class="tableau-row">
          <div class="tableau-label">暗号行（鍵 ${keyChar} 開始）</div>
          ${shiftedRowCells}
        </div>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>全文アライメント（上: 暗号文 / 中: 鍵 / 下: 平文）— クリックで上の表と連動</h3>
      </div>
      <div class="align-strip" id="align-strip">${stripHtml}</div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head"><h3>解読された平文（読みやすく区切ったもの）</h3></div>
      <div class="readable-box mono">${escapeHtml(sec.readable_plaintext)}</div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head"><h3>K4に活きるポイント</h3></div>
      <ul class="k123-notes">
        ${sec.notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}
      </ul>
    </div>
  `;

  document.getElementById("q-prev").addEventListener("click", () => {
    state.quagIndex[state.k123Section] = Math.max(0, pos - 1);
    renderK123();
  });
  document.getElementById("q-next").addEventListener("click", () => {
    state.quagIndex[state.k123Section] = Math.min(sec.length - 1, pos + 1);
    renderK123();
  });
  document.querySelectorAll("[data-qidx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.quagIndex[state.k123Section] = Number(btn.dataset.qidx);
      renderK123();
    });
  });
}

function renderK3Visualizer(k3) {
  const body = document.getElementById("k123-body");
  const stepIdx = Math.max(0, Math.min(state.k3Step, k3.steps.length - 1));
  const step = k3.steps[stepIdx];

  // Identify the `orig` indices corresponding to the first 6 plaintext chars ("SLOWLY")
  const finalStep = k3.steps[k3.steps.length - 1];
  const slowlyOrigs = new Set(
    finalStep.grid[0].slice(0, 6).map((cell) => cell.orig)
  );

  const stepTabs = k3.steps
    .map(
      (s, i) => `
      <button type="button" class="pill-btn${i === stepIdx ? " active" : ""}" data-k3step="${i}">
        ${escapeHtml(s.title.split(":")[0])} (${s.rows}×${s.cols})
      </button>
    `
    )
    .join("");

  const cellsHtml = step.grid
    .flat()
    .map((cell) => {
      let cls = "m-cell mono";
      if (state.k3TracedOrig === cell.orig) {
        cls += " is-traced";
      } else if (state.k3HighlightSlowly && slowlyOrigs.has(cell.orig)) {
        cls += " is-slowly";
      }
      return `<button type="button" class="${cls}" data-orig="${cell.orig}" title="元暗号文位置 ${cell.orig + 1}: ${cell.ch}">${cell.ch}</button>`;
    })
    .join("");

  body.innerHTML = `
    <div class="k123-header">
      <div>
        <h2>${escapeHtml(k3.title)}</h2>
        <div class="k123-header-meta">
          <span>方式: <strong>${escapeHtml(k3.method)}</strong></span>
          <span>文字数: <strong class="mono">${k3.length}</strong>（= 14×24 = 42×8）</span>
        </div>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head">
        <h3>${escapeHtml(step.title)}</h3>
        <div class="stepper-controls">
          <label class="toggle-control">
            <input type="checkbox" id="k3-slowly-toggle" ${state.k3HighlightSlowly ? "checked" : ""} />
            <span>先頭6文字「SLOWLY」を強調</span>
          </label>
          <button type="button" class="btn-secondary" id="k3-prev" ${stepIdx === 0 ? "disabled" : ""}>← 前のステップ</button>
          <button type="button" class="btn-secondary" id="k3-next" ${stepIdx === k3.steps.length - 1 ? "disabled" : ""}>次のステップ →</button>
        </div>
      </div>

      <div class="k3-steps-bar">${stepTabs}</div>
      <p class="k3-step-desc">${escapeHtml(step.description)}（任意の文字をクリックすると全4ステップでその1文字を緑色で追跡できます）</p>

      <div class="k3-matrix-wrap">
        <div class="k3-matrix" style="grid-template-columns: repeat(${step.cols}, 22px);">
          ${cellsHtml}
        </div>
      </div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head"><h3>解読された平文</h3></div>
      <div class="readable-box mono">${escapeHtml(k3.readable_plaintext)}</div>
    </div>

    <div class="k123-panel">
      <div class="k123-panel-head"><h3>K4に活きるポイント</h3></div>
      <ul class="k123-notes">
        ${k3.notes.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}
      </ul>
    </div>
  `;

  document.getElementById("k3-prev").addEventListener("click", () => {
    state.k3Step = Math.max(0, stepIdx - 1);
    renderK123();
  });
  document.getElementById("k3-next").addEventListener("click", () => {
    state.k3Step = Math.min(k3.steps.length - 1, stepIdx + 1);
    renderK123();
  });
  document.getElementById("k3-slowly-toggle").addEventListener("change", (e) => {
    state.k3HighlightSlowly = e.target.checked;
    renderK123();
  });
  document.querySelectorAll("[data-k3step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.k3Step = Number(btn.dataset.k3step);
      renderK123();
    });
  });
  document.querySelectorAll("[data-orig]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const orig = Number(btn.dataset.orig);
      state.k3TracedOrig = state.k3TracedOrig === orig ? null : orig;
      renderK123();
    });
  });
}

let berlinMinutes = 15 * 60 + 56;
let berlinSecondOn = true;

function renderBerlinClock() {
  const body = document.getElementById("berlin-body");
  const lampRows = [4, 4, 11, 4].map((count) =>
    `<div class="clock-row r${count}">${'<span class="clock-lamp"></span>'.repeat(count)}</div>`
  ).join("");
  body.innerHTML = `
    <div class="k123-header"><div>
      <h2>BERLINCLOCK とベルリンの時計</h2>
      <div class="k123-header-meta">作者が2014年に公表した CLOCK は、平文70–74字目に当たる。 ${evidenceLinks(["nyt14"])}</div>
    </div></div>
    ${laterClockEvidence()}
    <section class="k123-panel">
      <h3>世界時計（Weltzeituhr）｜アレクサンダー広場</h3>
      <p>Erich John が設計し、1969年に登場した。24面に刻まれた都市名と、その内側で回る時刻のリングを見合わせて各地の時刻を読む。足元には方位図のモザイクがある。
      ${evidenceLinks(["world"])} · <a href="https://denkmaldatenbank.berlin.de/daobj.php?obj_dok_nr=09020854">ベルリン州文化財台帳</a></p>
      <p>公開日には資料差がある。市の施設解説は9月30日、10月3日撮影の当時の報道写真の説明は10月2日と記録する。日付そのものを鍵にする場合は出典を指定する。 ${evidenceLinks(["world"])} · <a href="https://www.bild.bundesarchiv.de/dba/de/search/?query=Bild+183-E1003-0001-001#:~:text=Zentralbild-Koard">ドイツ連邦公文書館・撮影当時の説明</a></p>
      <p><strong>制作当時の文字盤を復元する際の注意。</strong>再統一後の修復で、誤った時間帯の割当てが直され、都市名も追加された。都市名を鍵にする実験には、採用する面・綴り・順序を確認できる当時の写真や図面が要る。 ${evidenceLinks(["world"])}</p>
      <p>1989年11月4日にはこの広場で民主化を求める集会があり、国境検問所が開いたのは11月9日。どちらの日付も、それだけでは暗号に使う時刻を特定しない。 <a href="https://www.hdg.de/lemo/jahreschronik/1989/">ドイツ歴史博物館などによる年表（LeMO）</a></p>
    </section>
    <section class="k123-panel">
      <h3>ほかの時計との見分け方</h3>
      <p><strong>集合論時計（Mengenlehreuhr）。</strong>Dieter Binninger が考案。1975年に西ベルリンの Kurfürstendamm と Uhlandstraße の交差点付近に設置され、1996年に Europa-Center 前へ移った。2014年の取材で Sanborn が Dieter に言及したため、当時この時計を調べる根拠があった。 ${evidenceLinks(["wired14"])} · <a href="https://www.math.berlin/orte/berlin-uhr.html">ベルリン数学会・写真と読み方</a></p>
      <p><strong>流れる時の時計（Uhr der fließenden Zeit）。</strong>Bernard Gitton が設計した1982年の水時計。Europa-Center の建物内にあり、集合論時計と同じ施設で見られる。 <a href="https://europa-center-berlin.de/timeline/die-uhr-der-fliessenden-zeit/">施設の設置記録</a> · <a href="https://europa-center-berlin.de/europa-center-shops/kunstwerke/">両時計の設置場所</a></p>
    </section>
    <section class="k123-panel">
      <div class="k123-panel-head"><h3>集合論時計の24灯を読む</h3>
        <div class="stepper-controls">
          <button type="button" class="pill-btn" data-bpreset="956">15:56（数学会の写真）</button>
          <button type="button" class="pill-btn" data-bpreset="0">00:00</button>
          <button type="button" class="pill-btn" data-bpreset="1439">23:59</button>
          <button type="button" class="pill-btn" id="berlin-now-btn">ベルリンの現在時刻を表示</button>
        </div></div>
      <div class="berlin-sim-grid">
        <div class="clock-housing">
          <button type="button" id="berlin-sec-btn" class="clock-sec-lamp" aria-label="秒灯の点灯・消灯" title="秒灯の点灯・消灯"></button>
          ${lampRows}<output class="clock-readout mono" id="berlin-count"></output>
        </div>
        <div class="berlin-controls">
          <div class="berlin-time-row"><label for="berlin-slider">表示時刻</label>
            <input type="range" id="berlin-slider" min="0" max="1439" step="1">
            <output class="mono" id="berlin-time" for="berlin-slider"></output></div>
          <div class="formula-bar mono" id="berlin-formula"></div>
          <p>上から5時間、1時間、5分、1分。5分の段の赤は15・30・45分の目印。丸い秒灯は実物では2秒周期で点滅する。ここでは押すと点灯と消灯を切り替えられる。</p>
          <p>1,440分 × 秒灯の2状態で、一日の表示は2,880通り。実験 H22 はこれに仮想的な 24:00 の2状態を足して探索した。既知24文字を照合すると時刻マスクは最大9文字、赤黄の別周期鍵では最大22文字（周期12と9）。いずれも完全一致には届かなかった。</p>
        </div>
      </div>
    </section>
    <section class="k123-panel">
      <h3>EASTNORTHEAST を地図に重ねると何が言えるか</h3>
      <p>旧調査の仮の起点（北緯52.50250°、東経13.32556°）から、世界時計の近似点（北緯52.52116°、東経13.41331°）までの大圏初期方位は約71°、距離は約6.3 km。16方位の東北東は中心67.5°、幅22.5°なので、この範囲に複数の地点が入る。</p>
      <p>世界時計の足元にも CIA の彫刻にも方位図がある。図像の共通点は実物資料で確認できるが、作者公表の文字は地図の起点や北の取り方を指定していない。24面、24灯、既知の24文字を同じ操作に結び付ける規則も仮説に属する。 ${evidenceLinks(["world","cia"])}</p>
    </section>
    <section class="k123-panel">
      <h3>追試結果｜世界時計を東北東の角度で回す</h3>
      <p>24面と16方位を重ね、1文字ごとに67.5°回す紙の円盤を検証した。面ごとのずらし量を自由に決めると、EASTNORTHEAST の13文字すべてに合う設定は1,072通り。そこから BERLINCLOCK の6〜10文字を予測できたが、異なる13種類の予測はすべて少なくとも1字外れた。暗号文字に応じて送り量を変える方式も既知24文字に完全一致しなかった。</p>
      <p><strong>文字の並べ方だけでは解消できない矛盾。</strong>2文字を素通しにし、残る24文字を円盤に自由に並べた。33・74字目の S → S と K → K を満たす東北東送りは4設定。そのすべてで、28・66字目の同じ P → R に異なる回転量が必要になった。</p>
      <small>再現コマンド　<code>python -m experiments.world_clock_compass</code></small>
    </section>
    <section class="k123-panel">
      <h3>追試結果｜時計で読む順番と鍵表の位置を決める</h3>
      <p>公表平文には E が3字、暗号文全体には2字ある。純粋な転置はどの順番でも成立しない。そこで24面を現地時刻に従って数え、読んだ面を消していく読み順に換字を加えた。異なる1,224通りの順列すべてで、一対一の単一換字を自由に選んでも公表24字には一致しなかった。</p>
      <p>次に、面番号を行、現地時刻を列として K1〜K3 の本文など7種類の参照文から鍵文字を引いた。行列を入れ替え、各参照文の全開始位置を試すと、鍵表単独は26,611,200設定、転置との併用は212,889,600設定。いずれも EASTNORTHEAST 全13字、BERLINCLOCK 全11字のどちらにも一致する設定はなかった。</p>
      <p>24面の鍵を自由に選べる方式と転置を組み合わせると、EASTNORTHEAST に合う設定は11,174通り。その鍵で BERLINCLOCK の2〜9字を予測できたが、すべての設定で少なくとも1字外れた。</p>
      <small>再現コマンド　<code>python -m experiments.world_clock_routes</code></small>
    </section>`;

  const slider = body.querySelector("#berlin-slider");
  const second = body.querySelector("#berlin-sec-btn");
  const rows = body.querySelectorAll(".clock-row");

  function updateDisplay() {
    const h = Math.floor(berlinMinutes / 60);
    const m = berlinMinutes % 60;
    const counts = [Math.floor(h / 5), h % 5, Math.floor(m / 5), m % 5];
    rows.forEach((row, r) => {
      Array.from(row.children).forEach((lamp, i) => {
        const red = r < 2 || (r === 2 && (i + 1) % 3 === 0);
        lamp.classList.toggle("on-red", i < counts[r] && red);
        lamp.classList.toggle("on-yellow", i < counts[r] && !red);
      });
    });
    second.classList.toggle("on", berlinSecondOn);
    second.setAttribute("aria-pressed", String(berlinSecondOn));
    slider.value = berlinMinutes;
    const clockTime = [h, m].map(v => String(v).padStart(2, "0")).join(":");
    slider.setAttribute("aria-valuetext", clockTime);
    body.querySelector("#berlin-time").textContent = clockTime;
    body.querySelector("#berlin-formula").textContent =
      `${counts[0]} × 5 ＋ ${counts[1]} ＝ ${h} 時 ／ ${counts[2]} × 5 ＋ ${counts[3]} ＝ ${m} 分`;
    const lit = counts.reduce((sum, n) => sum + n, Number(berlinSecondOn));
    body.querySelector("#berlin-count").textContent = `点灯 ${lit} / 24灯（秒灯を含む）`;
  }
  slider.addEventListener("input", () => {
    berlinMinutes = Number(slider.value);
    updateDisplay();
  });
  second.addEventListener("click", () => {
    berlinSecondOn = !berlinSecondOn;
    updateDisplay();
  });
  body.querySelectorAll("[data-bpreset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      berlinMinutes = Number(btn.dataset.bpreset);
      updateDisplay();
    });
  });
  body.querySelector("#berlin-now-btn").addEventListener("click", () => {
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: "Europe/Berlin", hourCycle: "h23", hour: "2-digit", minute: "2-digit", second: "2-digit"
    }).formatToParts(new Date());
    const part = (type) => Number(parts.find(p => p.type === type).value);
    berlinMinutes = part("hour") * 60 + part("minute");
    berlinSecondOn = part("second") % 2 === 0;
    updateDisplay();
  });
  updateDisplay();
}

setupControls();
fetchState();
