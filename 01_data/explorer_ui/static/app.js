(() => {
  "use strict";

  const state = {
    rulesMeta: null,
    adapters: [],
    datasetStats: null,
    browserPage: 1,
    browserPageSize: 20,
    browserTotal: 0,
    selectedPuzzleId: null,
    selectedPuzzleDetail: null,
    boardMode: "puzzle",
    activeEventSource: null,
    activeLiveRunId: null,
    selectedRunId: null,
    selectedRun: null,
    predsPage: 1,
    predsPageSize: 20,
    predsTotal: 0,
    selectedPredId: null,
  };

  // --- Safe DOM helpers (textContent + createElement only) ---
  function el(tag, attrs = null, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "className") {
          node.className = String(v);
        } else if (k === "textContent") {
          node.textContent = String(v);
        } else if (k === "dataset" && typeof v === "object") {
          for (const [dk, dv] of Object.entries(v)) {
            if (dv !== null && dv !== undefined) node.dataset[dk] = String(dv);
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function clear(node) {
    if (node) node.replaceChildren();
  }

  function $(id) {
    return document.getElementById(id);
  }

  let toastTimer = null;
  function showToast(message) {
    const toast = $("global-toast");
    if (!toast) return;
    toast.textContent = String(message);
    toast.hidden = false;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 3600);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await resp.json()
      : await resp.text();
    if (!resp.ok) {
      const detail =
        typeof data === "object" && data !== null && data.detail
          ? typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail)
          : String(data || resp.statusText);
      throw new Error(detail);
    }
    return data;
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${(Number(v) * 100).toFixed(1)}%`;
  }

  function fmtNum(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtInt(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "0";
    return Number(v).toLocaleString();
  }

  // --- Tabs: accessible tablist + focusgroup arrow-key fallback + beforematch ---
  function activateTab(tabName, moveFocus = false) {
    const tabs = Array.from(document.querySelectorAll('#main-tablist [role="tab"]'));
    const panels = Array.from(document.querySelectorAll(".tab-panel"));
    for (const tab of tabs) {
      const isSelected = tab.dataset.tab === tabName;
      tab.setAttribute("aria-selected", isSelected ? "true" : "false");
      tab.setAttribute("tabindex", isSelected ? "0" : "-1");
      if (isSelected && moveFocus) tab.focus();
    }
    for (const panel of panels) {
      if (panel.dataset.panel === tabName) {
        panel.removeAttribute("hidden");
      } else {
        panel.setAttribute("hidden", "until-found");
      }
    }
  }

  function initTabs() {
    const tablist = $("main-tablist");
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => activateTab(tab.dataset.tab, false));
    });

    // Arrow-key fallback for browsers without native focusgroup="tablist nomemory"
    tablist.addEventListener("keydown", (event) => {
      const idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;
      let nextIdx = -1;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== -1) {
        event.preventDefault();
        activateTab(tabs[nextIdx].dataset.tab, true);
      }
    });

    // Reveal matching tabpanel when browser in-page search hits hidden="until-found"
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.addEventListener("beforematch", () => {
        activateTab(panel.dataset.panel, false);
      });
    });
  }

  // --- Shared Bar Chart Renderer (2-line full-width .bar-row) ---
  function renderBarChart(container, rows, emptyText = "No data") {
    clear(container);
    if (!rows || rows.length === 0) {
      container.appendChild(el("p", { className: "muted", textContent: emptyText }));
      return;
    }
    for (const row of rows) {
      const pct = Math.max(0, Math.min(100, Number(row.pct || 0)));
      const fillClass = ["bar-fill", row.tone ? `is-${row.tone}` : ""].filter(Boolean).join(" ");
      const fill = el("div", { className: fillClass });
      fill.style.inlineSize = `${pct}%`;

      const barRow = el(
        "div",
        { className: "bar-row" },
        el(
          "div",
          { className: "bar-meta" },
          el("span", { className: "bar-label", textContent: row.label }),
          el("span", { className: "bar-value", textContent: row.valueText })
        ),
        el("div", { className: "bar-track" }, fill)
      );
      container.appendChild(barRow);
    }
  }

  function makeKpiCard(label, value, sub = "") {
    return el(
      "div",
      { className: "kpi-card" },
      el("span", { className: "kpi-label", textContent: label }),
      el("span", { className: "kpi-value", textContent: value }),
      sub ? el("span", { className: "kpi-sub", textContent: sub }) : null
    );
  }

  function populateRuleSelects(ruleKeys) {
    const selects = [$("filter-rule"), $("run-rule"), $("pred-filter-rule")];
    for (const sel of selects) {
      if (!sel) continue;
      const current = sel.value;
      clear(sel);
      sel.appendChild(el("option", { value: "", textContent: "All rules" }));
      for (const rk of ruleKeys) {
        sel.appendChild(el("option", { value: rk, textContent: rk }));
      }
      sel.value = current;
    }
  }

  // --- Hyper Window Helpers ---
  function getHyperCellSet() {
    const set = new Set();
    const windows = state.rulesMeta?.hyper_windows || [
      [1, 1],
      [1, 5],
      [5, 1],
      [5, 5],
    ];
    for (const w of windows) {
      if (Array.isArray(w) && w.length === 2 && typeof w[0] === "number") {
        const [r0, c0] = w;
        for (let dr = 0; dr < 3; dr++) {
          for (let dc = 0; dc < 3; dc++) {
            set.add((r0 + dr) * 9 + (c0 + dc));
          }
        }
      } else if (Array.isArray(w) && w.length === 9) {
        for (const idx of w) set.add(idx);
      }
    }
    return set;
  }

  function isDiagCell(idx) {
    const r = Math.floor(idx / 9);
    const c = idx % 9;
    return r === c || r + c === 8;
  }

  // --- Tab 1: Overview & Audit ---
  async function loadRulesAndOverview() {
    try {
      const [rulesData, statsData] = await Promise.all([
        apiFetch("/api/rules"),
        apiFetch("/api/dataset/stats"),
      ]);
      state.rulesMeta = rulesData;
      state.datasetStats = statsData;

      const ruleKeys = new Set(rulesData.default_rule_keys || []);
      if (statsData?.exists && statsData.by_rule) {
        Object.keys(statsData.by_rule).forEach((k) => ruleKeys.add(k));
      }
      populateRuleSelects(Array.from(ruleKeys));
      renderOverview(statsData);
    } catch (err) {
      showToast(`Failed to load overview: ${err.message}`);
    }
  }

  function renderOverview(stats) {
    const statusBadge = $("badge-dataset-status");
    const leakBadge = $("badge-leakage");
    const emptyBox = $("overview-empty");
    const contentBox = $("overview-content");

    if (!stats || !stats.exists) {
      statusBadge.className = "badge badge-warn";
      statusBadge.textContent = "Dataset Not Built";
      leakBadge.className = "badge badge-neutral";
      leakBadge.textContent = "No Audit Report";
      emptyBox.hidden = false;
      contentBox.hidden = true;
      return;
    }

    emptyBox.hidden = true;
    contentBox.hidden = false;

    const total = Number(stats.total_puzzles || 0);
    const leakageOverlap = Number(stats.leakage_overlap_count ?? 0);
    const oodCount = Number(stats.ood_puzzles || 0);
    const splits = stats.splits || {};

    statusBadge.className = "badge badge-info";
    statusBadge.textContent = `${fmtInt(total)} Puzzles Ready`;

    if (leakageOverlap === 0) {
      leakBadge.className = "badge badge-success";
      leakBadge.textContent = "0% Data Leakage Verified";
    } else {
      leakBadge.className = "badge badge-danger";
      leakBadge.textContent = `Leakage Detected: ${leakageOverlap}`;
    }

    const kpis = $("overview-kpis");
    clear(kpis);
    kpis.append(
      makeKpiCard("Total Puzzles", fmtInt(total), stats.profile ? `Profile: ${stats.profile}` : ""),
      makeKpiCard(
        "Train / Val / Test",
        `${fmtInt(splits.train?.count || 0)} / ${fmtInt(splits.val?.count || 0)} / ${fmtInt(splits.test?.count || 0)}`,
        "Group-split by canonical solution"
      ),
      makeKpiCard("Rule Families", fmtInt(Object.keys(stats.by_rule || {}).length), `${fmtInt(oodCount)} OOD test puzzles`),
      makeKpiCard(
        "Data Leakage",
        leakageOverlap === 0 ? "0.0%" : String(leakageOverlap),
        leakageOverlap === 0 ? "0 cross-split solution overlaps" : "Cross-split overlap found"
      )
    );

    // 1. Rule Families Chart (2-line rows prevent truncation of long OOD keys)
    const byRule = stats.by_rule || {};
    const maxRule = Math.max(1, ...Object.values(byRule).map((v) => Number(v.count ?? v ?? 0)));
    const ruleRows = Object.entries(byRule).map(([rk, info]) => {
      const count = Number(info?.count ?? info ?? 0);
      const isOod =
        info && typeof info === "object" && "is_ood_rules" in info
          ? Boolean(info.is_ood_rules)
          : rk === state.rulesMeta?.ood_rule_key || rk.split("+").length >= 3;
      const label = isOod ? `${rk} (OOD)` : rk;
      return {
        label,
        valueText: `${fmtInt(count)} (${total ? ((count / total) * 100).toFixed(1) : "0.0"}%)`,
        pct: (count / maxRule) * 100,
        tone: isOod ? "ood" : "",
      };
    });
    renderBarChart($("chart-rules"), ruleRows);

    // 2. Difficulty Tiers Chart
    const byDiff = stats.by_difficulty || {};
    const diffOrder = ["easy", "medium", "hard", "extreme"];
    const diffEntries = diffOrder
      .filter((d) => d in byDiff)
      .concat(Object.keys(byDiff).filter((d) => !diffOrder.includes(d)));
    const maxDiff = Math.max(1, ...diffEntries.map((d) => Number(byDiff[d] || 0)));
    renderBarChart(
      $("chart-difficulty"),
      diffEntries.map((d) => {
        const count = Number(byDiff[d] || 0);
        return {
          label: d,
          valueText: `${fmtInt(count)} (${total ? ((count / total) * 100).toFixed(1) : "0.0"}%)`,
          pct: (count / maxDiff) * 100,
        };
      })
    );

    // 3. Clue Histogram
    const cluesHist = stats.clue_histogram || {};
    const clueEntries = Object.entries(cluesHist).sort((a, b) => Number(a[0]) - Number(b[0]));
    const maxClue = Math.max(1, ...clueEntries.map(([, c]) => Number(c || 0)));
    renderBarChart(
      $("chart-clues"),
      clueEntries.map(([clues, count]) => ({
        label: `${clues} clues`,
        valueText: fmtInt(count),
        pct: (Number(count) / maxClue) * 100,
      }))
    );

    // 4. Digit Balance
    const digits = stats.digit_balance || {};
    const digitEntries = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
      .filter((d) => d in digits)
      .map((d) => [d, Number(digits[d] || 0)]);
    const digitTotal = Math.max(1, digitEntries.reduce((acc, [, c]) => acc + c, 0));
    const maxDigit = Math.max(1, ...digitEntries.map(([, c]) => c));
    renderBarChart(
      $("chart-digits"),
      digitEntries.map(([d, count]) => ({
        label: `Digit ${d}`,
        valueText: `${fmtInt(count)} (${((count / digitTotal) * 100).toFixed(2)}%)`,
        pct: (count / maxDigit) * 100,
        tone: "good",
      }))
    );

    // Splits table
    const tbody = $("overview-splits-body");
    clear(tbody);
    for (const splitName of ["train", "val", "test"]) {
      const s = splits[splitName];
      if (!s) continue;
      const tr = el(
        "tr",
        null,
        el("td", { dataset: { label: "Split" } }, el("span", { className: "badge badge-neutral", textContent: splitName })),
        el("td", { dataset: { label: "Puzzles" }, textContent: fmtInt(s.count) }),
        el("td", { dataset: { label: "Unique Solutions" }, textContent: fmtInt(s.unique_solutions ?? s.count) }),
        el("td", { dataset: { label: "OOD Rule Combos" }, textContent: fmtInt(s.ood_count ?? 0) }),
        el("td", { dataset: { label: "Mean Clues" }, textContent: fmtNum(s.mean_clues, 1) }),
        el(
          "td",
          { dataset: { label: "Leakage Overlap" } },
          el("span", {
            className: leakageOverlap === 0 ? "badge badge-success" : "badge badge-danger",
            textContent: leakageOverlap === 0 ? "0" : String(leakageOverlap),
          })
        )
      );
      tbody.appendChild(tr);
    }
  }

  // --- Tab 2: Dataset Browser & 9x9 Rule-Aware Inspector ---
  function getBrowserQueryParams() {
    const params = new URLSearchParams();
    const form = $("browser-filters");
    const fd = new FormData(form);
    for (const [k, v] of fd.entries()) {
      const s = String(v).trim();
      if (s !== "") params.set(k, s);
    }
    params.set("page", String(state.browserPage));
    params.set("page_size", String(state.browserPageSize));
    return params;
  }

  async function loadBrowserPuzzles() {
    try {
      const params = getBrowserQueryParams();
      const data = await apiFetch(`/api/dataset/puzzles?${params.toString()}`);
      state.browserTotal = Number(data.total || 0);
      $("browser-total-label").textContent = `${fmtInt(state.browserTotal)} puzzles`;
      const totalPages = Math.max(1, Math.ceil(state.browserTotal / state.browserPageSize));
      $("browser-page-info").textContent = `Page ${state.browserPage} of ${totalPages}`;
      $("btn-browser-prev").disabled = state.browserPage <= 1;
      $("btn-browser-next").disabled = state.browserPage >= totalPages;

      const tbody = $("browser-table-body");
      clear(tbody);
      const items = data.items || [];
      if (items.length === 0) {
        tbody.appendChild(
          el("tr", null, el("td", { colSpan: 6, className: "muted", textContent: "No matching puzzles found." }))
        );
        return;
      }

      for (const p of items) {
        const isSelected = p.id === state.selectedPuzzleId;
        const ruleText = p.is_ood_rules ? `${p.rule_key} (OOD)` : p.rule_key;
        const tr = el(
          "tr",
          {
            className: isSelected ? "is-selected" : "",
            tabindex: "0",
            onClick: () => selectPuzzle(p.id),
            onKeydown: (e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                selectPuzzle(p.id);
              }
            },
          },
          el("td", { dataset: { label: "ID" }, className: "mono", textContent: p.id }),
          el("td", { dataset: { label: "Split" }, textContent: p.split }),
          el(
            "td",
            { dataset: { label: "Rules" } },
            el("span", {
              className: p.is_ood_rules ? "badge badge-warn" : "badge badge-neutral",
              textContent: ruleText,
            })
          ),
          el("td", { dataset: { label: "Difficulty" }, textContent: p.difficulty }),
          el("td", { dataset: { label: "Clues" }, textContent: String(p.num_clues) }),
          el("td", { dataset: { label: "Backtracks" }, textContent: String(p.backtracks ?? 0) })
        );
        tbody.appendChild(tr);
      }
    } catch (err) {
      showToast(`Failed to query puzzles: ${err.message}`);
    }
  }

  async function selectPuzzle(puzzleId) {
    state.selectedPuzzleId = puzzleId;
    try {
      const detail = await apiFetch(`/api/dataset/puzzles/${encodeURIComponent(puzzleId)}`);
      state.selectedPuzzleDetail = detail;
      renderPuzzleInspector(detail);
      // Highlight selected row
      const rows = $("browser-table-body").querySelectorAll("tr");
      rows.forEach((tr) => {
        const idCell = tr.querySelector("td");
        tr.classList.toggle("is-selected", idCell && idCell.textContent === puzzleId);
      });
    } catch (err) {
      showToast(`Failed to load puzzle: ${err.message}`);
    }
  }

  function renderPuzzleInspector(detail) {
    $("inspector-empty").hidden = true;
    $("inspector-content").hidden = false;

    const p = detail.puzzle;
    $("inspector-title").textContent = p.id;

    const meta = $("inspector-meta");
    clear(meta);
    meta.append(
      el("span", { className: "chip", textContent: `split: ${p.split}` }),
      el("span", {
        className: p.is_ood_rules ? "badge badge-warn" : "chip",
        textContent: p.is_ood_rules ? `${p.rule_key} (OOD)` : p.rule_key,
      }),
      el("span", { className: "chip", textContent: `difficulty: ${p.difficulty}` }),
      el("span", { className: "chip", textContent: `${p.num_clues} clues` }),
      p.source ? el("span", { className: "chip", textContent: `source: ${p.source}` }) : null
    );

    renderInspectorBoard(detail);

    // Diffusion Rule Conditioning
    const enc = detail.diffusion_encoding || {};
    const diffBox = $("inspector-diffusion");
    clear(diffBox);
    diffBox.append(
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "rule_mask" }),
        el("div", { className: "kv-val", textContent: `[${(enc.rule_mask || []).join(", ")}]` })
      ),
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "rule_mask_int" }),
        el("div", { className: "kv-val", textContent: String(enc.rule_mask_int ?? 0) })
      ),
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "active_edge_count" }),
        el("div", { className: "kv-val", textContent: fmtInt(enc.active_edge_count ?? 0) })
      ),
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "edge_tensor_shape" }),
        el("div", { className: "kv-val", textContent: `[${(enc.edge_tensor_shape || [9, 81, 81]).join(", ")}]` })
      )
    );

    const chCounts = enc.channel_edge_counts || {};
    const maxCh = Math.max(1, ...Object.values(chCounts).map((v) => Number(v || 0)));
    renderBarChart(
      $("inspector-edge-channels"),
      Object.entries(chCounts).map(([name, count]) => ({
        label: name,
        valueText: fmtInt(count),
        pct: (Number(count) / maxCh) * 100,
        tone: Number(count) > 0 ? "" : "bad",
      }))
    );

    // Canonical LLM Prompt
    const promptBox = $("inspector-prompt");
    clear(promptBox);
    const messages = detail.llm_messages || [];
    for (const msg of messages) {
      promptBox.appendChild(
        el(
          "div",
          null,
          el("div", { className: "prompt-msg-role", textContent: msg.role || "message" }),
          el("pre", { className: "code-block", textContent: msg.content || "" })
        )
      );
    }
  }

  function renderInspectorBoard(detail) {
    const board = $("inspector-board");
    clear(board);
    const p = detail.puzzle;
    const ruleIds = new Set(p.rule_ids || []);
    const hasDiag = ruleIds.has("diagonal");
    const hasHyper = ruleIds.has("hyper");
    const hyperCells = hasHyper ? getHyperCellSet() : new Set();
    const peers = detail.peers || [];
    const candidates = detail.candidates || [];
    const mode = state.boardMode;

    const puzzleStr = p.puzzle || "";
    const solStr = p.solution || "";
    const cellEls = [];

    function highlightPeers(idx) {
      const peerSet = new Set(peers[idx] || []);
      cellEls.forEach((cellEl, i) => {
        cellEl.classList.toggle("is-active", i === idx);
        cellEl.classList.toggle("is-peer", peerSet.has(i));
      });
      const r = Math.floor(idx / 9) + 1;
      const c = (idx % 9) + 1;
      const ch = puzzleStr[idx];
      const isClue = ch && ch !== "0" && ch !== ".";
      const cands = candidates[idx] || [];
      $("inspector-cell-status").textContent = isClue
        ? `R${r}C${c} · Clue ${ch} · ${peerSet.size} rule-aware peers`
        : `R${r}C${c} · Blank (truth ${solStr[idx] || "?"}) · Candidates [${cands.join(", ")}] · ${peerSet.size} peers`;
    }

    function clearHighlight() {
      cellEls.forEach((cellEl) => {
        cellEl.classList.remove("is-active", "is-peer");
      });
      $("inspector-cell-status").textContent = "Hover or focus a cell to highlight rule-aware peers.";
    }

    for (let idx = 0; idx < 81; idx++) {
      const r = Math.floor(idx / 9);
      const c = idx % 9;
      const clueChar = puzzleStr[idx] || "0";
      const isClue = clueChar !== "0" && clueChar !== ".";
      const solChar = solStr[idx] || "";

      const classes = ["sudoku-cell"];
      if (c === 2 || c === 5) classes.push("box-right");
      if (r === 2 || r === 5) classes.push("box-bottom");
      if (c === 8) classes.push("edge-right");
      if (r === 8) classes.push("edge-bottom");
      if (hasDiag && isDiagCell(idx)) classes.push("is-diag");
      if (hasHyper && hyperCells.has(idx)) classes.push("is-hyper");
      if (isClue) classes.push("is-clue");

      const cell = el("div", {
        className: classes.join(" "),
        role: "gridcell",
        tabindex: "0",
        "aria-label": `Row ${r + 1} Column ${c + 1}`,
        onMouseenter: () => highlightPeers(idx),
        onFocus: () => highlightPeers(idx),
        onMouseleave: clearHighlight,
        onBlur: clearHighlight,
      });

      if (isClue) {
        cell.textContent = clueChar;
      } else if (mode === "solution") {
        cell.classList.add("is-solved-digit");
        cell.textContent = solChar;
      } else if (mode === "candidates") {
        const candSet = new Set((candidates[idx] || []).map(Number));
        const grid = el("div", { className: "cand-grid" });
        for (let d = 1; d <= 9; d++) {
          grid.appendChild(
            el("span", { className: "cand-slot", textContent: candSet.has(d) ? String(d) : "" })
          );
        }
        cell.appendChild(grid);
      }

      cellEls.push(cell);
      board.appendChild(cell);
    }
  }

  // --- Tab 3: Run Benchmark & Upload ---
  async function loadAdapters() {
    try {
      const data = await apiFetch("/api/benchmark/adapters");
      state.adapters = data.adapters || [];
      const sel = $("run-adapter");
      clear(sel);
      for (const a of state.adapters) {
        sel.appendChild(
          el("option", {
            value: a.type || a.id || a.adapter_type || a.name,
            textContent: a.label || a.display_name || a.type || a.id || a.name,
          })
        );
      }
      renderAdapterFields();
    } catch (err) {
      showToast(`Failed to load adapters: ${err.message}`);
    }
  }

  function getSelectedAdapterSchema() {
    const val = $("run-adapter").value;
    return state.adapters.find((a) => (a.type || a.id || a.adapter_type || a.name) === val) || null;
  }

  function renderAdapterFields() {
    const schema = getSelectedAdapterSchema();
    $("run-adapter-desc").textContent = schema?.description || "";
    const box = $("adapter-dynamic-fields");
    clear(box);
    const fields = schema?.fields || [];
    for (const f of fields) {
      const key = f.name || f.key;
      const inputId = `adapter-field-${key}`;
      const ftype = (f.type || "text").toLowerCase();

      if (ftype === "checkbox" || ftype === "boolean" || ftype === "bool") {
        const input = el("input", {
          id: inputId,
          name: key,
          type: "checkbox",
          checked: Boolean(f.default),
          dataset: { adapterField: key, fieldType: "boolean" },
        });
        box.appendChild(
          el(
            "div",
            { className: "field checkbox-field" },
            el("label", null, input, el("span", { textContent: f.label || key })),
            f.help || f.description ? el("span", { className: "field-hint", textContent: f.help || f.description }) : null
          )
        );
        continue;
      }

      let control;
      if (ftype === "select" && Array.isArray(f.options)) {
        control = el("select", {
          id: inputId,
          name: key,
          required: Boolean(f.required),
          dataset: { adapterField: key, fieldType: "select" },
        });
        for (const opt of f.options) {
          const val = typeof opt === "object" ? opt.value : opt;
          const lbl = typeof opt === "object" ? opt.label : String(opt);
          control.appendChild(el("option", { value: val, textContent: lbl }));
        }
        if (f.default !== undefined && f.default !== null) control.value = String(f.default);
      } else if (ftype === "textarea") {
        control = el("textarea", {
          id: inputId,
          name: key,
          rows: 3,
          required: Boolean(f.required),
          placeholder: f.placeholder || "",
          dataset: { adapterField: key, fieldType: "text" },
        });
        if (f.default !== undefined && f.default !== null) control.value = String(f.default);
      } else {
        const htmlType =
          ftype === "password" || ftype === "secret"
            ? "password"
            : ftype === "number" || ftype === "int" || ftype === "integer" || ftype === "float"
            ? "number"
            : "text";
        control = el("input", {
          id: inputId,
          name: key,
          type: htmlType,
          step: ftype === "float" ? "any" : undefined,
          required: Boolean(f.required),
          placeholder: f.placeholder || "",
          value: f.default !== undefined && f.default !== null ? String(f.default) : "",
          dataset: { adapterField: key, fieldType: ftype },
        });
      }

      box.appendChild(
        el(
          "div",
          { className: "field" },
          el("label", { for: inputId, textContent: f.label || key }),
          control,
          f.help || f.description ? el("span", { className: "field-hint", textContent: f.help || f.description }) : null
        )
      );
    }
  }

  function collectAdapterConfig() {
    const cfg = {};
    const inputs = $("adapter-dynamic-fields").querySelectorAll("[data-adapter-field]");
    for (const inp of inputs) {
      const key = inp.dataset.adapterField;
      const ftype = inp.dataset.fieldType;
      if (ftype === "boolean") {
        cfg[key] = inp.checked;
      } else if (ftype === "int" || ftype === "integer") {
        if (inp.value !== "") cfg[key] = parseInt(inp.value, 10);
      } else if (ftype === "float" || ftype === "number") {
        if (inp.value !== "") cfg[key] = Number(inp.value);
      } else {
        if (inp.value !== "") cfg[key] = inp.value;
      }
    }
    return cfg;
  }

  function closeLiveStream() {
    if (state.activeEventSource) {
      state.activeEventSource.close();
      state.activeEventSource = null;
    }
  }

  function updateLivePanel(snap) {
    const panel = $("live-run-panel");
    panel.hidden = false;

    const status = snap.status || "running";
    const completed = Number(snap.completed_tasks ?? snap.completed ?? 0);
    const total = Number(snap.total_tasks ?? snap.total ?? 0);
    const pct = total > 0 ? Math.round((completed / total) * 100) : status === "completed" ? 100 : 0;

    const badge = $("live-run-status");
    badge.textContent = status;
    badge.className =
      status === "completed"
        ? "badge badge-success"
        : status === "failed"
        ? "badge badge-danger"
        : status === "cancelled"
        ? "badge badge-warn"
        : "badge badge-info";

    $("live-run-label").textContent = snap.error
      ? `Error: ${snap.error}`
      : `${snap.model_name || snap.adapter_type || "Run"} (${snap.run_id || ""})`;
    $("live-run-counts").textContent = `${completed} / ${total} (${pct}%)`;
    $("live-progress-bar").setAttribute("aria-valuenow", String(pct));
    $("live-progress-fill").style.inlineSize = `${pct}%`;

    const kv = $("live-run-metrics");
    clear(kv);
    const overall = snap.metrics?.overall || {};
    const solved = Number(overall.solved_count ?? snap.solved ?? 0);
    const liveRate =
      overall.exact_board_solve_rate !== undefined
        ? overall.exact_board_solve_rate
        : completed > 0
        ? solved / completed
        : null;
    kv.append(
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "Solved So Far" }),
        el("div", { className: "kv-val", textContent: `${solved} (${fmtPct(liveRate)})` })
      ),
      el(
        "div",
        { className: "kv-item" },
        el("div", { className: "kv-key", textContent: "Mean Latency" }),
        el("div", { className: "kv-val", textContent: `${fmtNum(overall.latency_ms_mean ?? 0, 1)} ms` })
      )
    );

    const isTerminal = ["completed", "failed", "cancelled"].includes(status);
    $("btn-cancel-run").disabled = isTerminal;
    $("btn-open-live-run").hidden = !isTerminal;
  }

  async function handleStartRun(event) {
    event.preventDefault();
    const adapterType = $("run-adapter").value;
    const modelName = $("run-model-name").value.trim() || null;
    const split = $("run-split").value || null;
    const ruleKey = $("run-rule").value || null;
    const difficulty = $("run-difficulty").value || null;
    const oodRaw = $("run-ood").value;
    const isOod = oodRaw === "" ? null : oodRaw === "true";
    const limit = parseInt($("run-limit").value || "0", 10);
    const seed = parseInt($("run-seed").value || "42", 10);
    const stratified = $("run-stratified").checked;

    const payload = {
      adapter_type: adapterType,
      model_name: modelName,
      adapter_config: collectAdapterConfig(),
      split,
      rule_key: ruleKey,
      difficulty,
      is_ood_rules: isOod,
      limit,
      stratified,
      seed,
    };

    $("btn-start-run").disabled = true;
    try {
      const resp = await apiFetch("/api/benchmark/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const runId = resp.run_id;
      state.activeLiveRunId = runId;
      updateLivePanel({ ...resp, status: resp.status || "running" });

      closeLiveStream();
      const es = new EventSource(`/api/benchmark/runs/${encodeURIComponent(runId)}/stream`);
      state.activeEventSource = es;

      const onUpdate = (e) => {
        try {
          const snap = JSON.parse(e.data);
          updateLivePanel(snap);
          if (["completed", "failed", "cancelled"].includes(snap.status)) {
            closeLiveStream();
            $("btn-start-run").disabled = false;
            loadRuns();
            showToast(`Run ${runId} finished (${snap.status}).`);
          }
        } catch {
          // ignore malformed event chunk
        }
      };

      es.addEventListener("progress", onUpdate);
      es.addEventListener("done", onUpdate);
      es.onmessage = onUpdate;
      es.onerror = () => {
        closeLiveStream();
        $("btn-start-run").disabled = false;
        loadRuns();
      };
    } catch (err) {
      $("btn-start-run").disabled = false;
      showToast(`Failed to start run: ${err.message}`);
    }
  }

  async function handleCancelRun() {
    if (!state.activeLiveRunId) return;
    try {
      await apiFetch(`/api/benchmark/runs/${encodeURIComponent(state.activeLiveRunId)}/cancel`, {
        method: "POST",
      });
      showToast("Cancellation requested.");
    } catch (err) {
      showToast(`Cancel failed: ${err.message}`);
    }
  }

  async function handleUploadRun(event) {
    event.preventDefault();
    const form = $("upload-run-form");
    const fileInput = $("upload-file");
    if (!fileInput.files || fileInput.files.length === 0) {
      showToast("Please choose a predictions file.");
      return;
    }

    const fd = new FormData(form);
    $("btn-upload-run").disabled = true;
    try {
      const data = await apiFetch("/api/benchmark/runs/upload", {
        method: "POST",
        body: fd,
      });
      const box = $("upload-result-box");
      clear(box);
      const overall = data.metrics?.overall || {};
      box.append(
        el("h4", { textContent: `Evaluated: ${data.model_name || data.run_id}` }),
        el("p", {
          className: "muted",
          textContent: `Exact Solve: ${fmtPct(overall.exact_board_solve_rate)} · Cell Acc: ${fmtPct(
            overall.cell_accuracy
          )} · Clue Pres: ${fmtPct(overall.clue_preservation_rate)} · N=${fmtInt(overall.count ?? data.total_tasks ?? 0)}`,
        }),
        el(
          "div",
          { className: "form-actions" },
          el("button", {
            type: "button",
            className: "btn btn-secondary btn-sm",
            textContent: "Inspect in Leaderboard",
            onClick: () => {
              activateTab("leaderboard", false);
              selectRun(data.run_id);
            },
          })
        )
      );
      box.hidden = false;
      form.reset();
      loadRuns();
      showToast("Predictions uploaded & evaluated.");
    } catch (err) {
      showToast(`Upload failed: ${err.message}`);
    } finally {
      $("btn-upload-run").disabled = false;
    }
  }

  // --- Tab 4: Leaderboard & Error Inspector ---
  async function loadRuns() {
    try {
      const data = await apiFetch("/api/benchmark/runs");
      const runs = data.runs || [];
      const tbody = $("runs-table-body");
      clear(tbody);
      $("runs-empty").hidden = runs.length > 0;

      for (const r of runs) {
        const overall = r.metrics?.overall || {};
        const status = r.status || "completed";
        const statusTone =
          status === "completed"
            ? "badge-success"
            : status === "failed"
            ? "badge-danger"
            : status === "cancelled"
            ? "badge-warn"
            : "badge-info";

        const tr = el(
          "tr",
          {
            className: r.run_id === state.selectedRunId ? "is-selected" : "",
            onClick: () => selectRun(r.run_id),
          },
          el(
            "td",
            { dataset: { label: "Model / Run" } },
            el("div", { textContent: r.model_name || r.adapter_type }),
            el("div", { className: "muted mono", textContent: r.run_id })
          ),
          el("td", { dataset: { label: "Adapter" }, textContent: r.adapter_type }),
          el("td", { dataset: { label: "Status" } }, el("span", { className: `badge ${statusTone}`, textContent: status })),
          el("td", { dataset: { label: "N" }, textContent: fmtInt(overall.count ?? r.total_tasks ?? 0) }),
          el("td", { dataset: { label: "Exact Solve" }, textContent: fmtPct(overall.exact_board_solve_rate) }),
          el("td", { dataset: { label: "Cell Acc" }, textContent: fmtPct(overall.cell_accuracy) }),
          el("td", { dataset: { label: "Clue Pres" }, textContent: fmtPct(overall.clue_preservation_rate) }),
          el("td", { dataset: { label: "Validity" }, textContent: fmtPct(overall.constraint_validity_rate) }),
          el("td", { dataset: { label: "Parse OK" }, textContent: fmtPct(overall.parse_success_rate) }),
          el("td", { dataset: { label: "Mean ms" }, textContent: fmtNum(overall.latency_ms_mean, 1) }),
          el(
            "td",
            { dataset: { label: "Actions" } },
            el(
              "div",
              { className: "field-actions" },
              el("button", {
                type: "button",
                className: "btn btn-secondary btn-sm",
                textContent: "Inspect",
                onClick: (e) => {
                  e.stopPropagation();
                  selectRun(r.run_id);
                },
              }),
              el("button", {
                type: "button",
                className: "btn btn-danger btn-sm",
                textContent: "Delete",
                onClick: (e) => {
                  e.stopPropagation();
                  deleteRun(r.run_id);
                },
              })
            )
          )
        );
        tbody.appendChild(tr);
      }
    } catch (err) {
      showToast(`Failed to load runs: ${err.message}`);
    }
  }

  async function deleteRun(runId) {
    try {
      await apiFetch(`/api/benchmark/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
      if (state.selectedRunId === runId) {
        state.selectedRunId = null;
        state.selectedRun = null;
        $("run-detail-section").hidden = true;
      }
      showToast(`Deleted run ${runId}.`);
      loadRuns();
    } catch (err) {
      showToast(`Delete failed: ${err.message}`);
    }
  }

  async function selectRun(runId) {
    state.selectedRunId = runId;
    state.predsPage = 1;
    state.selectedPredId = null;
    try {
      const run = await apiFetch(`/api/benchmark/runs/${encodeURIComponent(runId)}`);
      state.selectedRun = run;
      renderRunDetail(run);
      await loadRunPredictions();
      await loadRuns();
    } catch (err) {
      showToast(`Failed to load run details: ${err.message}`);
    }
  }

  function renderRunDetail(run) {
    $("run-detail-section").hidden = false;
    $("run-detail-title").textContent = `${run.model_name || run.adapter_type} (${run.run_id})`;
    $("run-detail-subtitle").textContent = `Adapter: ${run.adapter_type} · Split: ${run.split || "all"} · Status: ${run.status}`;

    const metrics = run.metrics || {};
    const overall = metrics.overall || {};
    const inDist = metrics.in_distribution || {};
    const ood = metrics.ood_rules || {};

    const kpis = $("run-detail-kpis");
    clear(kpis);
    kpis.append(
      makeKpiCard("Exact Board Solve", fmtPct(overall.exact_board_solve_rate), `${fmtInt(overall.count || 0)} puzzles`),
      makeKpiCard("In-Distribution Solve", fmtPct(inDist.exact_board_solve_rate), `${fmtInt(inDist.count || 0)} puzzles`),
      makeKpiCard("OOD Rules Solve", fmtPct(ood.exact_board_solve_rate), `${fmtInt(ood.count || 0)} puzzles`),
      makeKpiCard("Cell Accuracy (Blanks)", fmtPct(overall.cell_accuracy), `Clue Pres: ${fmtPct(overall.clue_preservation_rate)}`),
      makeKpiCard("Constraint Validity", fmtPct(overall.constraint_validity_rate), `Avg Conflicts: ${fmtNum(overall.avg_conflicts, 2)}`),
      makeKpiCard(
        "Latency Mean / P95",
        `${fmtNum(overall.latency_ms_mean, 1)} ms`,
        `P50: ${fmtNum(overall.latency_ms_p50, 1)} ms · P95: ${fmtNum(overall.latency_ms_p95, 1)} ms`
      )
    );

    const byRule = metrics.by_rule || {};
    renderBarChart(
      $("run-chart-rules"),
      Object.entries(byRule).map(([rk, m]) => {
        const rate = Number(m?.exact_board_solve_rate || 0);
        const isOod = rk === state.rulesMeta?.ood_rule_key || rk.split("+").length >= 3;
        return {
          label: isOod ? `${rk} (OOD)` : rk,
          valueText: `${fmtPct(rate)} (${fmtInt(m?.count || 0)})`,
          pct: rate * 100,
          tone: isOod ? "ood" : rate >= 0.8 ? "good" : rate < 0.2 ? "bad" : "",
        };
      }),
      "No per-rule metrics"
    );

    const byDiff = metrics.by_difficulty || {};
    const diffOrder = ["easy", "medium", "hard", "extreme"];
    const diffKeys = diffOrder
      .filter((k) => k in byDiff)
      .concat(Object.keys(byDiff).filter((k) => !diffOrder.includes(k)));
    renderBarChart(
      $("run-chart-difficulty"),
      diffKeys.map((d) => {
        const m = byDiff[d] || {};
        const rate = Number(m.exact_board_solve_rate || 0);
        return {
          label: d,
          valueText: `${fmtPct(rate)} (${fmtInt(m.count || 0)})`,
          pct: rate * 100,
          tone: rate >= 0.8 ? "good" : rate < 0.2 ? "bad" : "",
        };
      }),
      "No per-difficulty metrics"
    );

    $("diff-empty").hidden = false;
    $("diff-content").hidden = true;
  }

  async function loadRunPredictions() {
    if (!state.selectedRunId) return;
    const params = new URLSearchParams();
    const outcome = $("pred-filter-outcome").value;
    const rk = $("pred-filter-rule").value;
    const diff = $("pred-filter-difficulty").value;
    if (outcome) params.set("outcome", outcome);
    if (rk) params.set("rule_key", rk);
    if (diff) params.set("difficulty", diff);
    params.set("page", String(state.predsPage));
    params.set("page_size", String(state.predsPageSize));

    try {
      const data = await apiFetch(
        `/api/benchmark/runs/${encodeURIComponent(state.selectedRunId)}/predictions?${params.toString()}`
      );
      state.predsTotal = Number(data.total || 0);
      $("preds-total-label").textContent = `${fmtInt(state.predsTotal)} items`;
      const totalPages = Math.max(1, Math.ceil(state.predsTotal / state.predsPageSize));
      $("preds-page-info").textContent = `Page ${state.predsPage} of ${totalPages}`;
      $("btn-preds-prev").disabled = state.predsPage <= 1;
      $("btn-preds-next").disabled = state.predsPage >= totalPages;

      const tbody = $("preds-table-body");
      clear(tbody);
      const items = data.items || [];
      if (items.length === 0) {
        tbody.appendChild(
          el("tr", null, el("td", { colSpan: 6, className: "muted", textContent: "No predictions match filter." }))
        );
        return;
      }

      for (const item of items) {
        const solved = Boolean(item.exact_match);
        const badgeClass = solved ? "badge-success" : item.parse_ok ? "badge-danger" : "badge-warn";
        const badgeText = solved ? "Solved" : item.parse_ok ? "Failed" : "Parse Err";
        const tr = el(
          "tr",
          {
            className: item.puzzle_id === state.selectedPredId ? "is-selected" : "",
            onClick: () => {
              state.selectedPredId = item.puzzle_id;
              renderErrorDiff(item);
              tbody.querySelectorAll("tr").forEach((row) => {
                const cell = row.querySelector("td");
                row.classList.toggle("is-selected", cell && cell.textContent === item.puzzle_id);
              });
            },
          },
          el("td", { dataset: { label: "Puzzle ID" }, className: "mono", textContent: item.puzzle_id }),
          el("td", { dataset: { label: "Rules" }, textContent: item.rule_key || "" }),
          el("td", { dataset: { label: "Outcome" } }, el("span", { className: `badge ${badgeClass}`, textContent: badgeText })),
          el("td", { dataset: { label: "Cell Acc" }, textContent: fmtPct(item.cell_accuracy) }),
          el("td", { dataset: { label: "Conflicts" }, textContent: String(item.conflict_count ?? (item.conflicts || []).length) }),
          el("td", { dataset: { label: "Latency" }, textContent: `${fmtNum(item.latency_ms, 1)} ms` })
        );
        tbody.appendChild(tr);
      }
    } catch (err) {
      showToast(`Failed to load predictions: ${err.message}`);
    }
  }

  function renderErrorDiff(item) {
    $("diff-empty").hidden = true;
    $("diff-content").hidden = false;

    const meta = $("diff-meta");
    clear(meta);
    meta.append(
      el("span", { className: "chip mono", textContent: item.puzzle_id }),
      el("span", { className: "chip", textContent: item.rule_key || "classic" }),
      el("span", { className: "chip", textContent: item.difficulty || "" }),
      el("span", {
        className: item.exact_match ? "badge badge-success" : "badge badge-danger",
        textContent: item.exact_match ? "Exact Solve" : item.parse_ok ? "Mismatch" : "Parse Error",
      }),
      el("span", {
        className: item.clues_preserved ? "badge badge-success" : "badge badge-danger",
        textContent: item.clues_preserved ? "Clues Preserved" : "Clue Violation",
      })
    );

    const puzzleStr = item.puzzle || "0".repeat(81);
    const solStr = item.solution || "0".repeat(81);
    const predStr = item.predicted_grid || "";
    const ruleIds = new Set(item.rule_ids || []);
    const hasDiag = ruleIds.has("diagonal");
    const hasHyper = ruleIds.has("hyper");
    const hyperCells = hasHyper ? getHyperCellSet() : new Set();

    const board = $("diff-board");
    clear(board);
    const cellEls = [];

    for (let idx = 0; idx < 81; idx++) {
      const r = Math.floor(idx / 9);
      const c = idx % 9;
      const clueCh = puzzleStr[idx] || "0";
      const isClue = clueCh !== "0" && clueCh !== ".";
      const truthCh = solStr[idx] || "";
      const predCh = predStr[idx] || "";

      const classes = ["sudoku-cell"];
      if (c === 2 || c === 5) classes.push("box-right");
      if (r === 2 || r === 5) classes.push("box-bottom");
      if (c === 8) classes.push("edge-right");
      if (r === 8) classes.push("edge-bottom");
      if (hasDiag && isDiagCell(idx)) classes.push("is-diag");
      if (hasHyper && hyperCells.has(idx)) classes.push("is-hyper");

      const cell = el("div", {
        className: classes.join(" "),
        role: "gridcell",
        "aria-label": `Row ${r + 1} Column ${c + 1}`,
      });

      if (isClue) {
        cell.classList.add("is-clue");
        if (predCh && predCh !== clueCh) {
          cell.classList.add("diff-wrong");
          cell.appendChild(document.createTextNode(predCh));
          cell.appendChild(el("span", { className: "truth-hint", textContent: clueCh }));
        } else {
          cell.textContent = clueCh;
        }
      } else {
        const displayPred = predCh && predCh !== "0" && predCh !== "." ? predCh : "·";
        if (predCh && predCh === truthCh) {
          cell.classList.add("diff-correct");
          cell.textContent = predCh;
        } else {
          cell.classList.add("diff-wrong");
          cell.appendChild(document.createTextNode(displayPred));
          if (truthCh) {
            cell.appendChild(el("span", { className: "truth-hint", textContent: truthCh }));
          }
        }
      }

      cellEls.push(cell);
      board.appendChild(cell);
    }

    // Rule-tagged conflicts list
    const conflictsList = $("diff-conflicts");
    clear(conflictsList);
    const conflicts = item.conflicts || [];
    if (conflicts.length === 0) {
      conflictsList.appendChild(el("li", { className: "muted", textContent: "No rule conflicts detected." }));
    } else {
      for (const cf of conflicts) {
        const cells = Array.isArray(cf.cells) ? cf.cells : [];
        const ruleTag = cf.rule || cf.rule_id || "rule";
        const detailText = cf.message || cf.description || (cf.digit ? `Duplicate digit ${cf.digit}` : "Constraint violation");
        const coordsText = cells
          .map((i) => `R${Math.floor(i / 9) + 1}C${(i % 9) + 1}`)
          .join(", ");

        const highlight = (on) => {
          for (const i of cells) {
            if (cellEls[i]) cellEls[i].classList.toggle("diff-conflict", on);
          }
        };

        conflictsList.appendChild(
          el(
            "li",
            {
              className: "conflict-item",
              onMouseenter: () => highlight(true),
              onMouseleave: () => highlight(false),
            },
            el("span", { className: "badge badge-warn", textContent: ruleTag }),
            el("span", { textContent: detailText }),
            coordsText ? el("span", { className: "muted mono", textContent: `[${coordsText}]` }) : null
          )
        );
      }
    }

    // XSS-safe raw output via textContent
    const rawParts = [];
    if (item.error) rawParts.push(`ERROR:\n${item.error}`);
    if (item.raw_output) rawParts.push(item.raw_output);
    else if (item.predicted_grid) rawParts.push(`Parsed Grid:\n${item.predicted_grid}`);
    else rawParts.push("(No raw output captured)");
    $("diff-raw-output").textContent = rawParts.join("\n\n");
  }

  // --- Wire Events & Bootstrap ---
  function initEvents() {
    $("btn-refresh-overview").addEventListener("click", loadRulesAndOverview);

    $("browser-filters").addEventListener("submit", (e) => {
      e.preventDefault();
      state.browserPage = 1;
      loadBrowserPuzzles();
    });

    $("btn-reset-filters").addEventListener("click", () => {
      $("browser-filters").reset();
      state.browserPage = 1;
      loadBrowserPuzzles();
    });

    $("btn-browser-prev").addEventListener("click", () => {
      if (state.browserPage > 1) {
        state.browserPage -= 1;
        loadBrowserPuzzles();
      }
    });

    $("btn-browser-next").addEventListener("click", () => {
      state.browserPage += 1;
      loadBrowserPuzzles();
    });

    $("board-mode-group").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mode]");
      if (!btn) return;
      state.boardMode = btn.dataset.mode;
      $("board-mode-group").querySelectorAll("[data-mode]").forEach((b) => {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      if (state.selectedPuzzleDetail) renderInspectorBoard(state.selectedPuzzleDetail);
    });

    $("btn-copy-prompt").addEventListener("click", async () => {
      const msgs = state.selectedPuzzleDetail?.llm_messages || [];
      const text = msgs.map((m) => `[${m.role}]\n${m.content}`).join("\n\n");
      try {
        await navigator.clipboard.writeText(text);
        showToast("Prompt copied to clipboard.");
      } catch {
        showToast("Clipboard unavailable in this browser context.");
      }
    });

    $("run-adapter").addEventListener("change", renderAdapterFields);
    $("benchmark-run-form").addEventListener("submit", handleStartRun);
    $("btn-cancel-run").addEventListener("click", handleCancelRun);
    $("btn-open-live-run").addEventListener("click", () => {
      if (state.activeLiveRunId) {
        activateTab("leaderboard", false);
        selectRun(state.activeLiveRunId);
      }
    });

    $("upload-run-form").addEventListener("submit", handleUploadRun);
    $("btn-refresh-runs").addEventListener("click", loadRuns);

    $("preds-filter-form").addEventListener("submit", (e) => {
      e.preventDefault();
      state.predsPage = 1;
      loadRunPredictions();
    });

    $("btn-preds-prev").addEventListener("click", () => {
      if (state.predsPage > 1) {
        state.predsPage -= 1;
        loadRunPredictions();
      }
    });

    $("btn-preds-next").addEventListener("click", () => {
      state.predsPage += 1;
      loadRunPredictions();
    });
  }

  async function bootstrap() {
    initTabs();
    initEvents();
    await Promise.all([loadRulesAndOverview(), loadAdapters(), loadRuns()]);
    await loadBrowserPuzzles();
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
