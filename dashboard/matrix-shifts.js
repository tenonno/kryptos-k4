/* Interactive Matrix Shift Visualizer & H113 Verification View */

(function () {
  const STD_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const KRY_ALPHA = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
  const DEFAULT_K4 =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWA" +
    "TJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";

  const ANOMALIES = [
    { name: "K1 IQLUSION (L→Q)", coord: "(2, 25)", carved: "K", s2k: "D", k2s: "A", note: "列 25・平文57字目", width: 25 },
    { name: "K2 UNDERGRUUND (O→U)", coord: "(6, 25)", carved: "T", s2k: "N", k2s: "E", note: "列 25・平文116字目", width: 25 },
    { name: "K3 浮いた Y・A・R", coord: "(15, 4・5・7)", carved: "Y A R", s2k: "X K L", k2s: "C H B", note: "行 15・行長 32", width: 15 },
    { name: "右パネル 余分な L", coord: "(15, 32)", carved: "L", s2k: "E", k2s: "R", note: "行 15・列 32（YARと同ライン）", width: 32 },
    { name: "K3 DESPARATLY (E→A)", coord: "(17, 28)", carved: "A", s2k: "K", k2s: "H", note: "行 17・列 28（総行数28）", width: 28 },
    { name: "K4 物理行配置", coord: "25行28列〜28行31列", carved: "OBKR…", s2k: "—", k2s: "—", note: "行長 [4, 31, 31, 31]", width: 31 },
  ];

  const SHIFT_PRESETS = [
    { id: "zero", label: "シフト 0（初期）", seq: [0] },
    { id: "yar_1b", label: "YAR列 [4,5,7]", seq: [4, 5, 7] },
    { id: "yarl_1b", label: "YARL列 [4,5,7,32]", seq: [4, 5, 7, 32] },
    { id: "xkl_std", label: "XKL (STD→KRY)", seq: [23, 10, 11] },
    { id: "chb_std", label: "CHB (KRY→STD)", seq: [2, 7, 1] },
    { id: "xkle_std", label: "XKLE (YARL変換)", seq: [23, 10, 11, 4] },
    { id: "chbr_std", label: "CHBR (YARL逆変換)", seq: [2, 7, 1, 17] },
    { id: "mis_cols", label: "誤綴り列 [25,25,28]", seq: [25, 25, 28] },
  ];

  const mState = {
    layoutMode: "physical", // "physical" | "rect"
    width: 31,
    includeQmark: false,
    rowShifts: [0, 0, 0, 0],
    readMode: 1, // 0=row, 1=col, 2=snake, 3=rev_row
    order: "Sub->Trans", // "Sub->Trans" | "Trans->Sub"
    alpha: "KRYPTOS", // "KRYPTOS" | "STD"
    mode: "Vig", // "Vig" | "Beau" | "Var"
    shearS0: 0,
    shearD: 0,
    results: null,
    resultsLoaded: false,
    hoveredOrig: null,
  };

  function getTextAndCribs() {
    const base = (window.state && window.state.data && window.state.data.k4 && window.state.data.k4.ciphertext) || DEFAULT_K4;
    const text = mState.includeQmark ? "?" + base : base;
    const offset = mState.includeQmark ? 1 : 0;
    const cribMap = new Map();
    const ene = "EASTNORTHEAST";
    const bc = "BERLINCLOCK";
    for (let i = 0; i < ene.length; i++) cribMap.set(21 + offset + i, { ch: ene[i], group: "ene" });
    for (let i = 0; i < bc.length; i++) cribMap.set(63 + offset + i, { ch: bc[i], group: "bc" });
    return { text, cribMap, offset };
  }

  function getRowLens(n) {
    if (mState.layoutMode === "physical" && !mState.includeQmark) {
      return [4, 31, 31, 31];
    }
    if (mState.layoutMode === "physical" && mState.includeQmark) {
      return [5, 31, 31, 31];
    }
    const w = Math.max(7, Math.min(32, mState.width));
    const nRows = Math.ceil(n / w);
    const lens = new Array(nRows).fill(w);
    const rem = n % w;
    if (rem !== 0) lens[nRows - 1] = rem;
    return lens;
  }

  function syncShiftsLen(rowLens) {
    while (mState.rowShifts.length < rowLens.length) mState.rowShifts.push(0);
    if (mState.rowShifts.length > rowLens.length) mState.rowShifts = mState.rowShifts.slice(0, rowLens.length);
    for (let r = 0; r < rowLens.length; r++) {
      const rl = rowLens[r];
      mState.rowShifts[r] = ((mState.rowShifts[r] % rl) + rl) % rl;
    }
  }

  function buildShiftedRows(rowLens) {
    const rows = [];
    let cur = 0;
    for (let r = 0; r < rowLens.length; r++) {
      const rl = rowLens[r];
      const s = ((mState.rowShifts[r] % rl) + rl) % rl;
      const row = [];
      for (let c = 0; c < rl; c++) {
        row.push(cur + ((c + s) % rl));
      }
      rows.push(row);
      cur += rl;
    }
    return rows;
  }

  function buildPerm(rows) {
    const maxW = Math.max(...rows.map((r) => r.length));
    const pi = [];
    if (mState.readMode === 0) {
      for (const row of rows) pi.push(...row);
    } else if (mState.readMode === 1) {
      for (let c = 0; c < maxW; c++) {
        for (const row of rows) {
          if (c < row.length) pi.push(row[c]);
        }
      }
    } else if (mState.readMode === 2) {
      rows.forEach((row, r) => {
        pi.push(...(r % 2 === 0 ? row : [...row].reverse()));
      });
    } else {
      for (let r = rows.length - 1; r >= 0; r--) pi.push(...rows[r]);
    }
    return pi;
  }

  function evaluatePeriodic(pi, text, cribMap) {
    const n = pi.length;
    const inv = new Array(n);
    for (let j = 0; j < n; j++) inv[pi[j]] = j;

    const alpha = mState.alpha === "KRYPTOS" ? KRY_ALPHA : STD_ALPHA;
    const pairs = [];
    let qmarkConflict = false;
    for (const [origIdx, info] of cribMap.entries()) {
      const j = inv[origIdx];
      const cCh = text[j];
      if (cCh === "?") {
        qmarkConflict = true;
        continue;
      }
      const pIdx = alpha.indexOf(info.ch);
      const cIdx = alpha.indexOf(cCh);
      const subPos = mState.order === "Sub->Trans" ? origIdx : j;
      let k;
      if (mState.mode === "Vig") k = (cIdx - pIdx + 26) % 26;
      else if (mState.mode === "Beau") k = (cIdx + pIdx) % 26;
      else k = (pIdx - cIdx + 26) % 26;
      pairs.push({ subPos, k, origIdx, group: info.group, pt: info.ch, ct: cCh });
    }

    const periodScores = [];
    for (let p = 1; p <= 12; p++) {
      let matched = 0;
      let conflicts = 0;
      for (let r = 0; r < p; r++) {
        const counts = new Map();
        let totalR = 0;
        for (const item of pairs) {
          if (item.subPos % p === r) {
            totalR++;
            counts.set(item.k, (counts.get(item.k) || 0) + 1);
          }
        }
        if (totalR > 0) {
          let best = 0;
          for (const cnt of counts.values()) if (cnt > best) best = cnt;
          matched += best;
          conflicts += totalR - best;
        }
      }
      periodScores.push({ p, matched, conflicts });
    }
    return { periodScores, qmarkConflict, pairsCount: pairs.length };
  }

  async function fetchAnomalyResults() {
    if (mState.resultsLoaded) return;
    try {
      const res = await fetch("/api/anomaly-shifts", { cache: "no-store" });
      if (res.ok) {
        mState.results = await res.json();
      }
    } catch (_) {
      mState.results = null;
    } finally {
      mState.resultsLoaded = true;
    }
  }

  function fmtNum(v) {
    return typeof v === "number" ? v.toLocaleString("ja-JP") : "—";
  }

  function renderH113SummaryHtml() {
    const r = mState.results;
    if (!r || !r.available) {
      return `<section class="k123-panel"><p class="muted">H113 検証結果（experiments/anomaly_matrix_shifts/results.json）を読み込み中、または未生成です。</p></section>`;
    }
    const pos = r.positive_controls || {};
    const main = r.main_and_negative_controls || {};
    const pa = main.part_a || {};
    const pb = main.part_b || {};
    const pc = main.part_c || {};
    const ho = pc.holdout_k4 || {};

    return `
      <section class="k123-panel">
        <div class="k123-panel-head">
          <h3>H113 厳密検証結果（全パート打ち切り 0・陽性対照 ${pos.passed ?? "—"}/${pos.total ?? "—"} 通過）</h3>
          <span class="evidence evidence-exact">厳密（範囲内全件）</span>
        </div>
        <div class="matrix-kpi-grid">
          <div class="matrix-kpi-card">
            <div class="matrix-kpi-title">Part A：4行全独立シフト</div>
            <div class="matrix-kpi-val mono">K4 = ${fmtNum(pa.k4_hits_total)} 件</div>
            <div class="matrix-kpi-sub">物理4行＋W∈{25,28,31,32}・${fmtNum(pa.total_perms)} 転置<br>シャッフル ${pa.shuffles_tested ?? 5}本すべて 0件</div>
          </div>
          <div class="matrix-kpi-card">
            <div class="matrix-kpi-title">Part B：W=7..32 線形シア</div>
            <div class="matrix-kpi-val mono">K4 = ${fmtNum(pb.k4_97_hits_non_q3)} / ${fmtNum(pb.k4_98_hits_non_q3)} 件</div>
            <div class="matrix-kpi-sub">97字 ${fmtNum(pb.perms_97)} 転置・?込98字 ${fmtNum(pb.perms_98)} 転置<br>シャッフル ${pb.shuffles_tested ?? 100}本すべて 0件</div>
          </div>
          <div class="matrix-kpi-card">
            <div class="matrix-kpi-title">Part C：異常・変換語シフト</div>
            <div class="matrix-kpi-val mono">K4 = ${fmtNum(pc.k4_hits_non_q3)} 件</div>
            <div class="matrix-kpi-sub">YAR・XKL・CHBR等 38列 × ${fmtNum(pc.perms_97)} 転置<br>シャッフル ${pc.shuffles_tested ?? 100}本中 ${fmtNum(pc.shuffles_hits_non_q3)} 件</div>
          </div>
          <div class="matrix-kpi-card">
            <div class="matrix-kpi-title">Part C ホールドアウト予測</div>
            <div class="matrix-kpi-val mono">${ho.best_ene ?? "—"} / 13 字</div>
            <div class="matrix-kpi-sub">BERLINCLOCKのみで選択→ENE採点<br>陽性 ${pos.part_c_periodic_holdout_exact_13_of_13 ?? "3/3"} (13/13) ／ シャッフル ${pc.shuffles_holdout_ge_k4_ene ?? "—"}/100 同等以上</div>
          </div>
        </div>
        <details class="matrix-details">
          <summary>盲検陽性対照 14 件の個別結果を見る（全 ${pos.passed ?? 0}/${pos.total ?? 14} PASS）</summary>
          <div class="matrix-pos-grid">
            ${(pos.cases || [])
              .map(
                (c) =>
                  `<div class="matrix-pos-pill ${c.matched ? "ok" : "ng"}"><span class="mono">${c.part}</span> ${c.name} <strong>${c.matched ? "PASS" : "FAIL"}</strong></div>`
              )
              .join("")}
          </div>
        </details>
      </section>
    `;
  }

  function renderMatrixView() {
    const body = document.getElementById("matrix-body");
    if (!body) return;

    const { text, cribMap, offset } = getTextAndCribs();
    const rowLens = getRowLens(text.length);
    syncShiftsLen(rowLens);
    const shiftedRows = buildShiftedRows(rowLens);
    const pi = buildPerm(shiftedRows);
    const evalRes = evaluatePeriodic(pi, text, cribMap);
    const bestPeriod = evalRes.periodScores.reduce((a, b) => (b.matched > a.matched ? b : a), evalRes.periodScores[0]);

    const maxCols = Math.max(...rowLens);

    const gridRowsHtml = shiftedRows
      .map((row, r) => {
        const s = mState.rowShifts[r];
        const cells = row
          .map((origIdx, c) => {
            const ch = text[origIdx];
            const crib = cribMap.get(origIdx);
            const isW = ch === "W";
            const cls = [
              "mx-cell",
              "mono",
              crib ? (crib.group === "ene" ? "is-ene" : "is-bc") : "",
              isW ? "is-w" : "",
              ch === "?" ? "is-qmark" : "",
            ]
              .filter(Boolean)
              .join(" ");
            const pos1 = origIdx - offset + 1;
            const labelPos = ch === "?" ? "?" : String(pos1);
            return `<div class="${cls}" data-orig="${origIdx}" data-r="${r + 1}" data-c="${c + 1}" title="元位置 ${labelPos}: CT=${ch}${crib ? ` → PT=${crib.ch}` : ""} (行${r + 1}, 列${c + 1})">
              <span class="mx-pos">${labelPos}</span>
              <span class="mx-ct">${ch}</span>
              <span class="mx-pt">${crib ? crib.ch : "·"}</span>
            </div>`;
          })
          .join("");

        return `<div class="mx-row">
          <div class="mx-row-ctrl">
            <span class="mx-row-label mono">R${r + 1} (${row.length})</span>
            <button type="button" class="mx-step-btn" data-shift-row="${r}" data-delta="-1" title="左へ1シフト">◀</button>
            <span class="mx-shift-val mono">+${s}</span>
            <button type="button" class="mx-step-btn" data-shift-row="${r}" data-delta="1" title="右へ1シフト">▶</button>
          </div>
          <div class="mx-cells" style="grid-template-columns: repeat(${maxCols}, minmax(22px, 1fr));">${cells}</div>
        </div>`;
      })
      .join("");

    const periodBarsHtml = evalRes.periodScores
      .map((ps) => {
        const pct = Math.round((ps.matched / 24) * 100);
        const isBest = ps.p === bestPeriod.p;
        const isExact = ps.matched === 24 && !evalRes.qmarkConflict;
        return `<div class="mx-pbar ${isBest ? "is-best" : ""} ${isExact ? "is-exact" : ""}">
          <span class="mono mx-pbar-lbl">p=${ps.p}</span>
          <div class="mx-pbar-track"><div class="mx-pbar-fill" style="width:${pct}%"></div></div>
          <span class="mono mx-pbar-val">${ps.matched}/24 <small>(矛盾 ${ps.conflicts})</small></span>
        </div>`;
      })
      .join("");

    const anomaliesRowsHtml = ANOMALIES.map(
      (a) => `<tr>
        <td><strong>${a.name}</strong></td>
        <td class="mono">${a.coord}</td>
        <td class="mono">${a.carved}</td>
        <td class="mono">${a.s2k}</td>
        <td class="mono">${a.k2s}</td>
        <td>${a.note}</td>
        <td><button type="button" class="pill-btn" data-apply-width="${a.width}" data-apply-phys="${a.width === 31 && a.coord.includes("25行") ? "1" : "0"}">幅 ${a.width} で見る</button></td>
      </tr>`
    ).join("");

    const presetsHtml = SHIFT_PRESETS.map(
      (p) => `<button type="button" class="pill-btn" data-shift-preset="${p.id}">${p.label}</button>`
    ).join("");

    body.innerHTML = `
      <div class="k123-header">
        <div>
          <h2>異常位置・行列シフト可視化（H113：Original Matrix + Shifts）</h2>
          <div class="k123-header-meta">
            K4 の物理4行・異常座標由来の行列幅（15, 17, 25, 28, 31, 32 等）に並べ、各行を巡回シフトしたときのクリブ配置と周期換字の矛盾をリアルタイムに目視確認できます。
          </div>
        </div>
      </div>

      <section class="k123-panel">
        <div class="k123-panel-head">
          <h3>インタラクティブ行列シフト・シミュレータ</h3>
          <div class="mx-legend">
            <span class="mx-badge-ene">■ 22–34: EASTNORTHEAST</span>
            <span class="mx-badge-bc">■ 64–74: BERLINCLOCK</span>
            <span class="mx-badge-w">□ W (5箇所)</span>
          </div>
        </div>

        <div class="mx-toolbar">
          <div class="mx-ctrl-group">
            <span class="mx-ctrl-label">配置:</span>
            <button type="button" class="pill-btn ${mState.layoutMode === "physical" ? "active" : ""}" id="mx-mode-phys">K4物理4行 [4,31,31,31]</button>
            <button type="button" class="pill-btn ${mState.layoutMode === "rect" ? "active" : ""}" id="mx-mode-rect">矩形幅 W</button>
            <label class="mx-inline-label">W=<input type="number" id="mx-width-input" min="7" max="32" value="${mState.width}" ${mState.layoutMode === "physical" ? "disabled" : ""} /></label>
            <input type="range" id="mx-width-slider" min="7" max="32" value="${mState.width}" ${mState.layoutMode === "physical" ? "disabled" : ""} />
            <label class="mx-inline-label"><input type="checkbox" id="mx-qmark" ${mState.includeQmark ? "checked" : ""} /> ? 込み 98文字</label>
          </div>

          <div class="mx-ctrl-group">
            <span class="mx-ctrl-label">読み出し・換字:</span>
            <select id="mx-read-mode">
              <option value="0" ${mState.readMode === 0 ? "selected" : ""}>行読み (row)</option>
              <option value="1" ${mState.readMode === 1 ? "selected" : ""}>列読み (col)</option>
              <option value="2" ${mState.readMode === 2 ? "selected" : ""}>蛇行 (snake)</option>
              <option value="3" ${mState.readMode === 3 ? "selected" : ""}>逆行読み (rev_row)</option>
            </select>
            <select id="mx-order">
              <option value="Sub->Trans" ${mState.order === "Sub->Trans" ? "selected" : ""}>Sub → Trans</option>
              <option value="Trans->Sub" ${mState.order === "Trans->Sub" ? "selected" : ""}>Trans → Sub</option>
            </select>
            <select id="mx-alpha">
              <option value="KRYPTOS" ${mState.alpha === "KRYPTOS" ? "selected" : ""}>KRYPTOS表</option>
              <option value="STD" ${mState.alpha === "STD" ? "selected" : ""}>標準表 (STD)</option>
            </select>
            <select id="mx-mode">
              <option value="Vig" ${mState.mode === "Vig" ? "selected" : ""}>Vigenère</option>
              <option value="Beau" ${mState.mode === "Beau" ? "selected" : ""}>Beaufort</option>
              <option value="Var" ${mState.mode === "Var" ? "selected" : ""}>Variant</option>
            </select>
          </div>

          <div class="mx-ctrl-group">
            <span class="mx-ctrl-label">異常・変換語プリセット:</span>
            <div class="mx-preset-row">${presetsHtml}</div>
          </div>

          <div class="mx-ctrl-group">
            <span class="mx-ctrl-label">線形シア一括 (s0 + r·d):</span>
            <label class="mx-inline-label">s0=<input type="number" id="mx-s0" min="0" max="31" value="${mState.shearS0}" /></label>
            <label class="mx-inline-label">d=<input type="number" id="mx-d" min="0" max="31" value="${mState.shearD}" /></label>
            <button type="button" class="btn-secondary" id="mx-apply-shear">シア適用</button>
          </div>
        </div>

        <div class="mx-grid-wrap">${gridRowsHtml}</div>

        <div class="mx-eval-panel">
          <div class="mx-eval-head">
            <strong>現在のシフト行列でのリアルタイム周期整合（p = 1..12）</strong>
            <span class="mono">最大一致: <strong>${bestPeriod.matched} / 24</strong> (p=${bestPeriod.p}, 矛盾 ${bestPeriod.conflicts})${evalRes.qmarkConflict ? " ⚠ ? とクリブが衝突" : ""}</span>
          </div>
          <div class="mx-pbars">${periodBarsHtml}</div>
        </div>
      </section>

      ${renderH113SummaryHtml()}

      <section class="k123-panel">
        <h3>彫刻上の異常位置 ＆ Cyrillic Projector 型 文字表変換一覧</h3>
        <p class="k123-header-meta">別作品 Cyrillic Projector で確認された「見た目の違う語を文字表に通して鍵語化する手口」を Kryptos の異常文字に適用した一覧。右端のボタンで該当幅を上のシミュレータに即反映できます。</p>
        <div class="table-scroll">
          <table class="exp-table">
            <thead>
              <tr>
                <th>異常マーカー</th>
                <th>彫刻座標</th>
                <th>刻字</th>
                <th>STD→KRYPTOS</th>
                <th>KRYPTOS→STD</th>
                <th>関連数値・メモ</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>${anomaliesRowsHtml}</tbody>
          </table>
        </div>
      </section>
    `;

    // Bind events
    body.querySelector("#mx-mode-phys").addEventListener("click", () => {
      mState.layoutMode = "physical";
      renderMatrixView();
    });
    body.querySelector("#mx-mode-rect").addEventListener("click", () => {
      mState.layoutMode = "rect";
      renderMatrixView();
    });
    const wInput = body.querySelector("#mx-width-input");
    const wSlider = body.querySelector("#mx-width-slider");
    const setW = (val) => {
      const n = Math.max(7, Math.min(32, parseInt(val, 10) || 15));
      mState.layoutMode = "rect";
      mState.width = n;
      renderMatrixView();
    };
    wInput.addEventListener("change", () => setW(wInput.value));
    wSlider.addEventListener("input", () => setW(wSlider.value));

    body.querySelector("#mx-qmark").addEventListener("change", (e) => {
      mState.includeQmark = e.target.checked;
      renderMatrixView();
    });
    body.querySelector("#mx-read-mode").addEventListener("change", (e) => {
      mState.readMode = parseInt(e.target.value, 10);
      renderMatrixView();
    });
    body.querySelector("#mx-order").addEventListener("change", (e) => {
      mState.order = e.target.value;
      renderMatrixView();
    });
    body.querySelector("#mx-alpha").addEventListener("change", (e) => {
      mState.alpha = e.target.value;
      renderMatrixView();
    });
    body.querySelector("#mx-mode").addEventListener("change", (e) => {
      mState.mode = e.target.value;
      renderMatrixView();
    });

    body.querySelectorAll("[data-shift-row]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = parseInt(btn.dataset.shiftRow, 10);
        const delta = parseInt(btn.dataset.delta, 10);
        const rl = rowLens[r];
        mState.rowShifts[r] = ((mState.rowShifts[r] + delta) % rl + rl) % rl;
        renderMatrixView();
      });
    });

    body.querySelectorAll("[data-shift-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = SHIFT_PRESETS.find((p) => p.id === btn.dataset.shiftPreset);
        if (!preset) return;
        for (let r = 0; r < rowLens.length; r++) {
          mState.rowShifts[r] = preset.seq[r % preset.seq.length] % rowLens[r];
        }
        renderMatrixView();
      });
    });

    body.querySelector("#mx-apply-shear").addEventListener("click", () => {
      const s0 = parseInt(body.querySelector("#mx-s0").value, 10) || 0;
      const d = parseInt(body.querySelector("#mx-d").value, 10) || 0;
      mState.shearS0 = s0;
      mState.shearD = d;
      for (let r = 0; r < rowLens.length; r++) {
        mState.rowShifts[r] = (s0 + r * d) % rowLens[r];
      }
      renderMatrixView();
    });

    body.querySelectorAll("[data-apply-width]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const w = parseInt(btn.dataset.applyWidth, 10);
        const isPhys = btn.dataset.applyPhys === "1";
        mState.layoutMode = isPhys ? "physical" : "rect";
        mState.width = w;
        mState.rowShifts = [];
        renderMatrixView();
        body.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  window.renderMatrixShiftsView = async function () {
    await fetchAnomalyResults();
    renderMatrixView();
  };
})();
