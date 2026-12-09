(() => {
  "use strict";

  const EMPTY_GRID = "0".repeat(81);
  const MAX_ENTROPY = Math.log(9);
  const HYPER_WINDOWS = [
    [10, 11, 12, 19, 20, 21, 28, 29, 30],
    [14, 15, 16, 23, 24, 25, 32, 33, 34],
    [46, 47, 48, 55, 56, 57, 64, 65, 66],
    [50, 51, 52, 59, 60, 61, 68, 69, 70],
  ];
  const HYPER_SET = new Set(HYPER_WINDOWS.flat());

  const LLM_PRESETS = {
    gemini: {
      url: "https://generativelanguage.googleapis.com/v1beta/openai",
      model: "gemini-2.5-flash",
    },
    openai: {
      url: "https://api.openai.com/v1",
      model: "gpt-4o-mini",
    },
    openrouter: {
      url: "https://openrouter.ai/api/v1",
      model: "amazon/ergo-1.0",
    },
    local: {
      url: "http://127.0.0.1:1234/v1",
      model: "local-model",
    },
  };

  const state = {
    view: "compare", // compare | vs_llm | masked | continuous
    theme: "auto",   // auto | light | dark
    samples: [],
    currentSampleId: "",
    puzzle: EMPTY_GRID,
    exactRef: "",
    rules: ["classic"],
    editMode: false,
    overlay: "clean", // clean | confidence | entropy | errors
    selectedCell: 0,
    hoveredCell: null,
    activeBoard: "primary",
    results: { masked: null, continuous: null, llm: null },
    llm: {
      serverConfigured: false,
      provider: "gemini",
      baseUrl: LLM_PRESETS.gemini.url,
      model: LLM_PRESETS.gemini.model,
      apiKey: "",
      error: "",
      pending: false,
      startMs: 0,
      timerId: null,
    },
    stepIndex: 0,
    playing: false,
    playTimer: null,
    busy: false,
    solveEpoch: 0,
  };

  const gridsDom = { primary: [], secondary: [], llm: [] };

  const qs = (id) => document.getElementById(id);

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function normalizeGrid(raw) {
    const s = String(raw || "").replace(/\s+/g, "").replace(/\./g, "0");
    let out = "";
    for (let i = 0; i < 81; i += 1) {
      const ch = s[i];
      out += ch >= "1" && ch <= "9" ? ch : "0";
    }
    return out;
  }

  function activeRulePeers(cellIdx, rules) {
    const r1 = Math.floor(cellIdx / 9);
    const c1 = cellIdx % 9;
    const b1 = Math.floor(r1 / 3) * 3 + Math.floor(c1 / 3);
    const hasDiag = rules.includes("diagonal");
    const hasKing = rules.includes("anti_king");
    const hasKnight = rules.includes("anti_knight");
    const hasHyper = rules.includes("hyper");
    const win1 = hasHyper ? HYPER_WINDOWS.find((w) => w.includes(cellIdx)) : null;

    const peers = [];
    for (let j = 0; j < 81; j += 1) {
      if (j === cellIdx) continue;
      const r2 = Math.floor(j / 9);
      const c2 = j % 9;
      const b2 = Math.floor(r2 / 3) * 3 + Math.floor(c2 / 3);
      const dr = Math.abs(r1 - r2);
      const dc = Math.abs(c1 - c2);

      let linked = r1 === r2 || c1 === c2 || b1 === b2;
      if (!linked && hasDiag) {
        linked = (r1 === c1 && r2 === c2) || (r1 + c1 === 8 && r2 + c2 === 8);
      }
      if (!linked && win1 && win1.includes(j)) linked = true;
      if (!linked && hasKing && dr === 1 && dc === 1) linked = true;
      if (!linked && hasKnight && ((dr === 1 && dc === 2) || (dr === 2 && dc === 1))) linked = true;
      if (linked) peers.push(j);
    }
    return peers;
  }

  async function fetchJson(url, opts) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function setNotice(msg, tone = "") {
    const node = qs("notice-line");
    node.textContent = msg;
    node.className = tone ? `notice is-${tone}` : "notice";
  }

  function buildGridDOM(container, key) {
    const cells = [];
    for (let i = 0; i < 81; i += 1) {
      const r = Math.floor(i / 9);
      const c = i % 9;
      const cell = el("div", "cell");
      cell.dataset.idx = String(i);
      cell.dataset.row = String(r);
      cell.dataset.col = String(c);
      cell.tabIndex = i === 0 ? 0 : -1;
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-label", `Row ${r + 1} Column ${c + 1}`);

      cell.addEventListener("click", () => {
        state.selectedCell = i;
        state.activeBoard = key;
        renderAll();
      });
      cell.addEventListener("mouseenter", () => {
        state.hoveredCell = i;
        renderPeerHighlight();
      });
      cell.addEventListener("mouseleave", () => {
        state.hoveredCell = null;
        renderPeerHighlight();
      });
      cells.push(cell);
    }
    gridsDom[key] = cells;
    container.replaceChildren(...cells);
  }

  function isCompareLayout() {
    return state.view === "compare" || state.view === "vs_llm";
  }

  function maxStepsAvailable() {
    const mLen = state.results.masked?.trajectory?.length || 0;
    const cLen = state.results.continuous?.trajectory?.length || 0;
    if (isCompareLayout()) return Math.max(mLen, cLen);
    return state.view === "masked" ? mLen : cLen;
  }

  function activeResultForBoard(boardKey) {
    if (boardKey === "llm") return state.results.llm;
    if (isCompareLayout()) {
      return boardKey === "primary" ? state.results.masked : state.results.continuous;
    }
    if (boardKey === "primary") {
      return state.view === "masked" ? state.results.masked : state.results.continuous;
    }
    return null;
  }

  function stepForResult(res) {
    if (!res?.trajectory?.length) return null;
    const idx = Math.min(state.stepIndex, res.trajectory.length - 1);
    return res.trajectory[idx];
  }

  function renderPeerHighlight() {
    const focus = state.hoveredCell ?? state.selectedCell;
    const peers = new Set(activeRulePeers(focus, state.rules));
    for (const key of ["primary", "secondary", "llm"]) {
      gridsDom[key].forEach((cell, idx) => {
        cell.classList.toggle("is-peer", peers.has(idx));
        cell.classList.toggle("is-selected", idx === state.selectedCell);
      });
    }
  }

  function renderBoard(boardKey, res) {
    const cells = gridsDom[boardKey];
    const isLlm = boardKey === "llm";
    const step = isLlm ? null : stepForResult(res);
    const displayGrid = isLlm ? (res?.parsed ? res.solution : state.puzzle) : (step ? step.grid : state.puzzle);
    const revealed = new Set(step?.newly_unmasked || []);
    const hasDiag = state.rules.includes("diagonal");
    const hasHyper = state.rules.includes("hyper");
    const isFinal = isLlm ? Boolean(res?.parsed) : Boolean(res && step && step === res.trajectory[res.trajectory.length - 1]);

    const conflictCells = new Set();
    if (isFinal && res?.conflicts) {
      for (const c of res.conflicts) {
        for (const ci of c.cells || []) conflictCells.add(ci);
      }
    }
    const llmErrorCells = new Set(isLlm && Array.isArray(res?.error_cells) ? res.error_cells : []);

    for (let i = 0; i < 81; i += 1) {
      const cell = cells[i];
      const r = Math.floor(i / 9);
      const c = i % 9;
      const clueCh = state.puzzle[i];
      const ch = displayGrid[i];
      const isClue = clueCh !== "0";

      const cls = ["cell"];
      if (hasDiag && (r === c || r + c === 8)) cls.push("is-diag");
      if (hasHyper && HYPER_SET.has(i)) cls.push("is-hyper");
      if (isClue) cls.push("is-clue");
      else if (ch !== "0") cls.push("is-pred");
      if (revealed.has(i)) cls.push("is-revealed");

      cell.style.backgroundColor = "";
      const refDigit = state.exactRef[i];
      const isWrong = !isClue && ch !== "0" && refDigit && refDigit !== "0" && ch !== refDigit;

      if (state.overlay === "errors" && (isWrong || llmErrorCells.has(i) || conflictCells.has(i))) {
        cls.push("is-error");
      } else if (step && !isClue && state.overlay === "confidence") {
        const conf = Number(step.confidence?.[i] ?? 0);
        cell.style.backgroundColor = `color-mix(in srgb, var(--ok) ${Math.round(conf * 28)}%, transparent)`;
      } else if (step && !isClue && state.overlay === "entropy") {
        const ent = Number(step.entropy?.[i] ?? 0) / MAX_ENTROPY;
        cell.style.backgroundColor = `color-mix(in srgb, var(--accent) ${Math.round(ent * 30)}%, transparent)`;
      }

      cell.className = cls.join(" ");
      cell.textContent = ch === "0" ? "" : ch;

      if (state.overlay === "errors" && isWrong) {
        cell.append(el("span", "cell-ref-mark", refDigit));
      }
    }
  }

  function renderLlmStat() {
    const stat = qs("stat-llm");
    qs("name-llm").textContent = state.llm.model || "Frontier LLM";
    if (state.llm.pending) {
      const sec = ((performance.now() - state.llm.startMs) / 1000).toFixed(1);
      stat.textContent = `Thinking… ${sec}s`;
      stat.className = "board-stat is-pending";
      stat.title = "Waiting for LLM response";
      return;
    }
    if (state.llm.error) {
      const shortErr = state.llm.error.length > 32 ? `${state.llm.error.slice(0, 29)}…` : state.llm.error;
      stat.textContent = shortErr;
      stat.className = "board-stat is-err";
      stat.title = state.llm.error;
      return;
    }
    const r = state.results.llm;
    if (!r) {
      stat.textContent = "Ready";
      stat.className = "board-stat";
      stat.title = "";
      return;
    }
    const formatLatency = (ms) => (ms >= 10000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(0)} ms`);
    if (!r.parsed) {
      stat.textContent = `${formatLatency(r.total_ms)} · Unparsed`;
      stat.className = "board-stat is-err";
      stat.title = "Could not extract 81 digits from LLM output";
      return;
    }
    const status = r.valid
      ? r.matches_reference
        ? "Valid · Match"
        : "Valid"
      : `${r.conflict_count ?? (r.conflicts?.length || 0)} conflicts`;
    stat.textContent = `${formatLatency(r.total_ms)} · ${status}`;
    stat.className = `board-stat ${r.valid ? "is-ok" : "is-err"}`;
    stat.title = typeof r.cell_accuracy === "number"
      ? `Cell accuracy: ${(r.cell_accuracy * 100).toFixed(1)}%`
      : "";
  }

  function renderBoardHeaders() {
    const boards = qs("boards");
    const showSecondary = isCompareLayout();
    const showLlm = state.view === "vs_llm";
    boards.className = showLlm ? "boards is-triple" : showSecondary ? "boards is-compare" : "boards is-single";
    qs("col-secondary").hidden = !showSecondary;
    qs("col-llm").hidden = !showLlm;

    const specs = [
      {
        col: "primary",
        name: showSecondary || state.view === "masked" ? "Masked-DiT" : "Continuous-DDPM",
        res: activeResultForBoard("primary"),
      },
      { col: "secondary", name: "Continuous-DDPM", res: activeResultForBoard("secondary") },
    ];

    for (const s of specs) {
      if (s.col === "secondary" && !showSecondary) continue;
      qs(`name-${s.col}`).textContent = s.name;
      const stat = qs(`stat-${s.col}`);
      if (!s.res) {
        stat.textContent = "Ready";
        stat.className = "board-stat";
        continue;
      }
      const status = s.res.valid
        ? s.res.matches_reference
          ? "Valid · Match"
          : "Valid"
        : `${s.res.conflicts?.length || 0} conflicts`;
      stat.textContent = `${s.res.total_ms.toFixed(0)} ms · ${status}`;
      stat.className = `board-stat ${s.res.valid ? "is-ok" : "is-err"}`;
    }

    if (showLlm) renderLlmStat();
  }

  function renderPlayback() {
    const total = maxStepsAvailable();
    const scrubber = qs("scrubber");
    const disabled = total === 0;
    qs("btn-play").disabled = disabled;
    qs("btn-prev").disabled = disabled || state.stepIndex <= 0;
    qs("btn-next").disabled = disabled || state.stepIndex >= total - 1;
    scrubber.disabled = disabled;
    scrubber.max = String(Math.max(0, total - 1));
    scrubber.value = String(Math.min(state.stepIndex, Math.max(0, total - 1)));
    qs("btn-play").textContent = state.playing ? "❚❚" : "▶";

    const refRes = activeResultForBoard("primary") || activeResultForBoard("secondary");
    const step = stepForResult(refRes);
    const tStr = step ? Number(step.t).toFixed(2) : "1.00";
    qs("step-readout").textContent = `${total ? state.stepIndex + 1 : 0} / ${total} · t=${tStr}`;
  }

  function renderInspector() {
    const idx = state.selectedCell;
    const r = Math.floor(idx / 9) + 1;
    const c = (idx % 9) + 1;
    const clue = state.puzzle[idx];
    const peers = activeRulePeers(idx, state.rules);
    const truth = state.exactRef[idx];

    qs("cell-title").textContent = `Cell R${r}C${c}`;
    const refPart = truth && truth !== "0" ? ` · Ref ${truth}` : "";
    qs("cell-meta").textContent = `${clue !== "0" ? `Clue ${clue}` : "Blank"} · ${peers.length} peers${refPart}`;

    const mStep = stepForResult(state.results.masked);
    const cStep = stepForResult(state.results.continuous);
    const mProbs = mStep?.probs?.[idx];
    const cProbs = cStep?.probs?.[idx];

    const rows = [];
    for (let d = 1; d <= 9; d += 1) {
      const mp = mProbs ? Number(mProbs[d - 1] || 0) : 0;
      const cp = cProbs ? Number(cProbs[d - 1] || 0) : 0;
      const isTruth = truth === String(d);

      const track = el("div", "prob-track");
      const showMasked = isCompareLayout() || state.view === "masked";
      const showCont = isCompareLayout() || state.view === "continuous";

      if (showMasked) {
        const bar = el("div", "prob-fill");
        bar.style.width = `${Math.round(mp * 100)}%`;
        track.append(bar);
      }
      if (showCont) {
        const bar = el("div", "prob-fill is-cont");
        bar.style.width = `${Math.round(cp * 100)}%`;
        track.append(bar);
      }

      const pctVal = state.view === "continuous" ? cp : mp;
      const pctText = mProbs || cProbs ? `${Math.round(pctVal * 100)}%` : "—";
      rows.push(
        el("div", "prob-row", ""),
      );
      const row = rows[rows.length - 1];
      row.append(
        el("span", isTruth ? "prob-digit is-truth" : "prob-digit", String(d)),
        track,
        el("span", "prob-pct", pctText),
      );
    }
    qs("prob-bars").replaceChildren(...rows);

    const inspectRes = activeResultForBoard(state.activeBoard) || activeResultForBoard("primary");
    const cellConfs = (inspectRes?.conflicts || []).filter((cf) => (cf.cells || []).includes(idx));
    const listEl = qs("cell-conflicts");
    if (cellConfs.length) {
      listEl.hidden = false;
      listEl.replaceChildren(...cellConfs.map((cf) => el("li", "", cf.description || cf.rule_id)));
    } else {
      listEl.hidden = true;
      listEl.replaceChildren();
    }
  }

  function renderLlmConfig() {
    qs("llm-provider-select").value = state.llm.provider;
    qs("llm-url-row").hidden = state.llm.provider !== "custom";
    qs("llm-url-input").value = state.llm.baseUrl;
    qs("llm-model-input").value = state.llm.model;

    const note = qs("llm-status-note");
    const keyInput = qs("llm-key-input");
    if (state.llm.apiKey) {
      note.textContent = "Session key";
      keyInput.placeholder = "Key entered";
    } else if (state.llm.serverConfigured) {
      note.textContent = "Server key";
      keyInput.placeholder = "Using server key";
    } else if (state.llm.provider === "local") {
      note.textContent = "Local HTTP";
      keyInput.placeholder = "Optional for local";
    } else {
      note.textContent = "No key";
      keyInput.placeholder = "Paste key or use env";
    }

    const rawPre = qs("llm-raw-pre");
    if (state.llm.pending) {
      rawPre.textContent = `Querying ${state.llm.model}…`;
    } else if (state.llm.error) {
      rawPre.textContent = `Error: ${state.llm.error}`;
    } else if (state.results.llm) {
      rawPre.textContent = state.results.llm.raw_output || "(empty response)";
    } else {
      rawPre.textContent = "No LLM run yet.";
    }
  }

  function renderRulesAndString() {
    const checks = qs("rule-checks").querySelectorAll("input[type=checkbox]");
    checks.forEach((cb) => {
      cb.checked = state.rules.includes(cb.value);
    });
    const isOod =
      state.rules.includes("diagonal") &&
      state.rules.includes("anti_king") &&
      !state.rules.includes("anti_knight") &&
      !state.rules.includes("hyper");
    qs("ood-note").hidden = !isOod;

    const clues = [...state.puzzle].filter((ch) => ch !== "0").length;
    qs("clue-note").textContent = `${clues} clues`;
    qs("grid-str-input").value = state.puzzle;
    qs("btn-edit").setAttribute("aria-pressed", String(state.editMode));
  }

  function renderAll() {
    renderBoardHeaders();
    renderBoard("primary", activeResultForBoard("primary"));
    if (isCompareLayout()) {
      renderBoard("secondary", activeResultForBoard("secondary"));
    }
    if (state.view === "vs_llm") {
      renderBoard("llm", state.results.llm);
    }
    renderPeerHighlight();
    renderPlayback();
    renderInspector();
    renderRulesAndString();
    renderLlmConfig();
  }

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function stopLlmTimer() {
    state.llm.pending = false;
    if (state.llm.timerId) {
      clearInterval(state.llm.timerId);
      state.llm.timerId = null;
    }
  }

  function clearResults() {
    state.solveEpoch += 1;
    stopPlayback();
    stopLlmTimer();
    state.results = { masked: null, continuous: null, llm: null };
    state.llm.error = "";
    state.stepIndex = 0;
  }

  function selectSample(sampleId) {
    const sample = state.samples.find((s) => s.id === sampleId);
    if (!sample) return;
    state.currentSampleId = sample.id;
    state.puzzle = normalizeGrid(sample.puzzle);
    state.exactRef = normalizeGrid(sample.solution);
    state.rules = Array.isArray(sample.rules) ? [...sample.rules] : ["classic"];
    clearResults();
    setNotice(`${sample.name} · ${sample.num_clues} clues`);
    renderAll();
  }

  async function runSolve() {
    if (state.busy) return;
    state.busy = true;
    const epoch = ++state.solveEpoch;
    stopPlayback();
    stopLlmTimer();
    qs("btn-solve").disabled = true;
    qs("btn-solve").textContent = "Solving…";

    const payload = {
      puzzle: state.puzzle,
      rules: state.rules,
      steps: Number(qs("steps-select").value),
      strategy: qs("strategy-select").value,
      constraint_guidance: qs("guidance-check").checked,
      seed: 42,
    };

    try {
      if (state.view === "vs_llm") {
        state.results.llm = null;
        state.llm.error = "";
        state.llm.pending = true;
        state.llm.startMs = performance.now();
        state.llm.timerId = setInterval(() => {
          if (state.view === "vs_llm") renderLlmStat();
        }, 100);
        renderBoardHeaders();
        renderLlmConfig();
        setNotice("Running C++20 diffusion + Frontier LLM…");

        const diffPromise = fetchJson("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }).then((data) => {
          if (epoch !== state.solveEpoch) return;
          state.results.masked = data.masked || null;
          state.results.continuous = data.continuous || null;
          if (data.exact_reference) state.exactRef = data.exact_reference;
          state.stepIndex = 0;
          renderAll();
          startPlayback();
        });

        const llmBody = {
          puzzle: state.puzzle,
          rules: state.rules,
          base_url: state.llm.baseUrl,
          model: state.llm.model,
        };
        if (state.llm.apiKey) llmBody.api_key = state.llm.apiKey;

        const llmPromise = fetchJson("/api/llm", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(llmBody),
        })
          .then((data) => {
            if (epoch !== state.solveEpoch) return;
            stopLlmTimer();
            state.results.llm = data;
            if (data.exact_reference && !state.exactRef) state.exactRef = data.exact_reference;
            renderBoardHeaders();
            renderBoard("llm", state.results.llm);
            renderInspector();
            renderLlmConfig();
          })
          .catch((err) => {
            if (epoch !== state.solveEpoch) return;
            stopLlmTimer();
            state.llm.error = err.message;
            renderBoardHeaders();
            renderLlmConfig();
          });

        const [diffSettled] = await Promise.allSettled([diffPromise, llmPromise]);
        if (epoch === state.solveEpoch) {
          if (diffSettled.status === "rejected") {
            setNotice(diffSettled.reason?.message || "Diffusion inference failed", "err");
          } else if (state.llm.error) {
            setNotice(`Diffusion ready · LLM error: ${state.llm.error}`, "err");
          } else {
            setNotice("Diffusion & Frontier LLM complete", "ok");
          }
        }
      } else if (state.view === "compare") {
        setNotice("Running C++20 inference…");
        const data = await fetchJson("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (epoch === state.solveEpoch) {
          state.results.masked = data.masked || null;
          state.results.continuous = data.continuous || null;
          if (data.exact_reference) state.exactRef = data.exact_reference;
          state.stepIndex = 0;
          setNotice("Ready — scrubbing trajectory", "ok");
          renderAll();
          startPlayback();
        }
      } else {
        setNotice("Running C++20 inference…");
        const data = await fetchJson("/api/solve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...payload, model: state.view }),
        });
        if (epoch === state.solveEpoch) {
          state.results[state.view] = data;
          if (data.exact_reference) state.exactRef = data.exact_reference;
          state.stepIndex = 0;
          setNotice("Ready — scrubbing trajectory", "ok");
          renderAll();
          startPlayback();
        }
      }
    } catch (err) {
      if (epoch === state.solveEpoch) setNotice(err.message, "err");
    } finally {
      state.busy = false;
      qs("btn-solve").disabled = false;
      qs("btn-solve").textContent = "Solve";
    }
  }

  function startPlayback() {
    const total = maxStepsAvailable();
    if (total <= 1) return;
    stopPlayback();
    if (state.stepIndex >= total - 1) state.stepIndex = 0;
    state.playing = true;
    renderPlayback();
    state.playTimer = setInterval(() => {
      const maxIdx = maxStepsAvailable() - 1;
      if (state.stepIndex >= maxIdx) {
        stopPlayback();
        renderPlayback();
        return;
      }
      state.stepIndex += 1;
      renderAll();
    }, 110);
  }

  async function validateCurrent() {
    try {
      const data = await fetchJson("/api/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ puzzle: state.puzzle, rules: state.rules }),
      });
      if (!data.valid_clues || data.solutions_count === 0) {
        setNotice("Invalid clues or 0 solutions under active rules", "err");
        return;
      }
      if (data.exact_solution) state.exactRef = data.exact_solution;
      if (data.solutions_count === 1) {
        setNotice("Valid · unique solution verified by C++ exact solver", "ok");
      } else {
        setNotice("Valid clues · multiple solutions exist (under-constrained)");
      }
      renderInspector();
    } catch (err) {
      setNotice(err.message, "err");
    }
  }

  function setCellDigit(idx, digitChar) {
    clearResults();
    state.exactRef = "";
    state.puzzle = state.puzzle.slice(0, idx) + digitChar + state.puzzle.slice(idx + 1);
    renderAll();
  }

  async function bootstrap() {
    buildGridDOM(qs("grid-primary"), "primary");
    buildGridDOM(qs("grid-secondary"), "secondary");
    buildGridDOM(qs("grid-llm"), "llm");

    try {
      const savedKey = sessionStorage.getItem("sdif_llm_key");
      if (savedKey) state.llm.apiKey = savedKey;
    } catch {
      // sessionStorage disabled
    }

    try {
      const info = await fetchJson("/api/info");
      const m = info.models?.masked;
      const spec = m?.loaded ? `${m.d_model}d·${m.n_layers}L` : "no model";
      const omp = info.openmp ? `${info.threads}T OpenMP` : "1T";
      qs("engine-meta").textContent = `C++20 · ${spec} · ${omp}`;

      if (info.llm) {
        state.llm.serverConfigured = Boolean(info.llm.configured);
        if (info.llm.base_url) state.llm.baseUrl = info.llm.base_url;
        if (info.llm.model) state.llm.model = info.llm.model;
        const matched = Object.entries(LLM_PRESETS).find(([, p]) => p.url === state.llm.baseUrl);
        state.llm.provider = matched ? matched[0] : "custom";
      }
    } catch {
      qs("engine-meta").textContent = "C++20 · offline";
    }

    qs("llm-key-input").value = state.llm.apiKey;
    renderLlmConfig();

    qs("llm-provider-select").addEventListener("change", (ev) => {
      const p = ev.target.value;
      state.llm.provider = p;
      if (LLM_PRESETS[p]) {
        state.llm.baseUrl = LLM_PRESETS[p].url;
        state.llm.model = LLM_PRESETS[p].model;
      }
      renderBoardHeaders();
      renderLlmConfig();
    });
    qs("llm-url-input").addEventListener("input", (ev) => {
      state.llm.baseUrl = ev.target.value.trim();
    });
    qs("llm-model-input").addEventListener("input", (ev) => {
      state.llm.model = ev.target.value.trim();
      renderBoardHeaders();
    });
    qs("llm-key-input").addEventListener("input", (ev) => {
      state.llm.apiKey = ev.target.value.trim();
      try {
        if (state.llm.apiKey) sessionStorage.setItem("sdif_llm_key", state.llm.apiKey);
        else sessionStorage.removeItem("sdif_llm_key");
      } catch {
        // sessionStorage disabled
      }
      renderLlmConfig();
    });

    try {
      const data = await fetchJson("samples.json");
      state.samples = data.samples || [];
      const sel = qs("preset-select");
      const groups = new Map();
      for (const s of state.samples) {
        if (!groups.has(s.rule_key)) groups.set(s.rule_key, []);
        groups.get(s.rule_key).push(s);
      }
      const frag = document.createDocumentFragment();
      for (const [rk, items] of groups.entries()) {
        const og = el("optgroup");
        og.label = rk;
        for (const item of items) {
          const opt = el("option", "", `${item.name} (${item.num_clues} clues)`);
          opt.value = item.id;
          og.append(opt);
        }
        frag.append(og);
      }
      sel.replaceChildren(frag);
      if (state.samples.length) {
        sel.value = state.samples[0].id;
        selectSample(state.samples[0].id);
      }
    } catch (err) {
      setNotice(`Failed to load samples.json: ${err.message}`, "err");
    }

    qs("preset-select").addEventListener("change", (ev) => selectSample(ev.target.value));
    qs("btn-solve").addEventListener("click", runSolve);

    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        document.querySelectorAll("[data-view]").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", String(on));
        });
        renderAll();
      });
    });

    document.querySelectorAll("[data-overlay]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.overlay = btn.dataset.overlay;
        document.querySelectorAll("[data-overlay]").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", String(on));
        });
        renderAll();
      });
    });

    qs("btn-theme").addEventListener("click", () => {
      const order = ["auto", "light", "dark"];
      state.theme = order[(order.indexOf(state.theme) + 1) % order.length];
      if (state.theme === "auto") document.documentElement.removeAttribute("data-theme");
      else document.documentElement.setAttribute("data-theme", state.theme);
      qs("btn-theme").textContent = state.theme === "light" ? "☀" : state.theme === "dark" ? "☾" : "◐";
      qs("btn-theme").setAttribute("aria-label", `Theme: ${state.theme}`);
    });

    qs("rule-checks").addEventListener("change", () => {
      const extras = [...qs("rule-checks").querySelectorAll("input:checked")].map((i) => i.value);
      state.rules = ["classic", ...extras];
      clearResults();
      renderAll();
    });

    qs("btn-edit").addEventListener("click", () => {
      state.editMode = !state.editMode;
      setNotice(state.editMode ? "Edit mode: type 1–9 or Backspace on selected cell" : "");
      renderRulesAndString();
    });
    qs("btn-validate").addEventListener("click", validateCurrent);
    qs("btn-reset").addEventListener("click", () => selectSample(state.currentSampleId));
    qs("btn-clear").addEventListener("click", () => {
      state.puzzle = EMPTY_GRID;
      state.exactRef = "";
      state.editMode = true;
      clearResults();
      setNotice("Cleared board — enter clues with 1–9");
      renderAll();
    });

    qs("btn-play").addEventListener("click", () => {
      if (state.playing) {
        stopPlayback();
        renderPlayback();
      } else {
        startPlayback();
      }
    });
    qs("btn-prev").addEventListener("click", () => {
      stopPlayback();
      state.stepIndex = Math.max(0, state.stepIndex - 1);
      renderAll();
    });
    qs("btn-next").addEventListener("click", () => {
      stopPlayback();
      state.stepIndex = Math.min(maxStepsAvailable() - 1, state.stepIndex + 1);
      renderAll();
    });
    qs("scrubber").addEventListener("input", (ev) => {
      stopPlayback();
      state.stepIndex = Number(ev.target.value);
      renderAll();
    });

    qs("btn-load-str").addEventListener("click", () => {
      state.puzzle = normalizeGrid(qs("grid-str-input").value);
      state.exactRef = "";
      clearResults();
      setNotice("Loaded 81-char grid");
      renderAll();
    });
    qs("btn-copy-str").addEventListener("click", () => {
      navigator.clipboard?.writeText(state.puzzle);
      setNotice("Copied 81-char string", "ok");
    });

    document.addEventListener("keydown", (ev) => {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      const r = Math.floor(state.selectedCell / 9);
      const c = state.selectedCell % 9;
      if (ev.key === "ArrowUp") { ev.preventDefault(); state.selectedCell = ((r + 8) % 9) * 9 + c; renderAll(); }
      else if (ev.key === "ArrowDown") { ev.preventDefault(); state.selectedCell = ((r + 1) % 9) * 9 + c; renderAll(); }
      else if (ev.key === "ArrowLeft") { ev.preventDefault(); state.selectedCell = r * 9 + ((c + 8) % 9); renderAll(); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); state.selectedCell = r * 9 + ((c + 1) % 9); renderAll(); }
      else if (ev.key === " " && maxStepsAvailable() > 0) {
        ev.preventDefault();
        qs("btn-play").click();
      } else if (ev.key === "[" && maxStepsAvailable() > 0) {
        qs("btn-prev").click();
      } else if (ev.key === "]" && maxStepsAvailable() > 0) {
        qs("btn-next").click();
      } else if (state.editMode || maxStepsAvailable() === 0) {
        if (ev.key >= "1" && ev.key <= "9") setCellDigit(state.selectedCell, ev.key);
        else if (ev.key === "Backspace" || ev.key === "Delete" || ev.key === "0") setCellDigit(state.selectedCell, "0");
      }
    });
  }

  bootstrap();
})();
