(() => {
  const state = {
    runs: [],
    compareIds: new Set(),
    activeSpeed: 1,
    markdown: "",
    activeSubdir: ".",
    seedFilter: "all",
    selectedSeed: null,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function fmtDraws(draws, passes) {
    if (draws == null) return "—";
    const s = draws >= 1_000_000 ? `${(draws / 1_000_000).toFixed(3)}M` : `${Math.round(draws / 1000)}K`;
    return passes != null ? `${s} (${passes.toFixed(2)}×)` : s;
  }

  function fmtParams(n) {
    if (n == null) return "—";
    if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    return String(n);
  }

  function fmtLatency(r) {
    const l = r.latency_ms || {};
    if (l.mean_ms == null) return "—";
    const cohort = l.cohort ? ` <span class="subline" style="display:inline;">(${esc(l.cohort)})</span>` : "";
    const p95 = l.p95_ms != null ? ` / ${l.p95_ms.toFixed(1)}` : "";
    const badge = l.realtime_ok === true
      ? `<span class="pill rt">${l.rt_ratio_mean.toFixed(2)}× ≤400ms</span>`
      : (l.rt_ratio_mean != null ? `<span class="pill slow">${l.rt_ratio_mean.toFixed(2)}× &gt;400ms</span>` : "");
    let html = `${l.mean_ms.toFixed(1)}${p95} ms${cohort} ${badge}`;
    if (l.cohort === "locked40" && l.preview_mean_ms != null) {
      const pp95 = l.preview_p95_ms != null ? ` / ${l.preview_p95_ms.toFixed(1)}` : "";
      html += `<div class="subline">${l.preview_mean_ms.toFixed(1)}${pp95} ms (4-seed)</div>`;
    }
    return html;
  }

  function fmtSmooth(r) {
    const s = r.smoothness || {};
    if (s.acc_l2_mean == null) return "—";
    const j = s.jerk_l2_mean != null ? ` · jerk ${s.jerk_l2_mean.toFixed(0)}` : "";
    return `acc ${s.acc_l2_mean.toFixed(2)}${j}`;
  }

  function scoreClass(pct) {
    if (pct >= 65) return "good";
    if (pct >= 45) return "mid";
    return "low";
  }

  function renderRecipeCardHtml(run) {
    const rec = run.training_recipe;
    if (!rec || !Object.keys(rec).length) {
      return `<div class="empty">Exact recipe unavailable for this historical checkpoint.</div>`;
    }
    const evalVramTxt = run.eval_peak_vram_mib != null
      ? `${Math.round(run.eval_peak_vram_mib).toLocaleString()} MiB`
      : (rec.eval_vram_total_gpu || "Not recorded");
    const srvVramTxt = run.policy_server_vram_mib != null
      ? `${Math.round(run.policy_server_vram_mib).toLocaleString()} MiB`
      : (rec.policy_server_vram || "Not recorded");
    const trPtTxt = rec.train_vram_pytorch || (run.train_pytorch_mem_gb != null ? `${run.train_pytorch_mem_gb.toFixed(2)} GiB` : "Not recorded");
    const trTotTxt = rec.train_total_gpu_mib != null
      ? `${Math.round(run.train_total_gpu_mib).toLocaleString()} MiB`
      : (rec.train_vram_total_gpu || "Not recorded");
    const kv = [
      ["Architecture", rec.architecture || run.policy_family],
      ["Base Model", rec.base_model || "Not recorded"],
      ["Trainable / Total Params", `${fmtParams(rec.trainable_params)} / ${fmtParams(rec.total_params)}`],
      ["LoRA / Adaptation", rec.lora || "None (full fine-tune)"],
      ["EMA / Precision", `${rec.ema || "None"} · ${rec.precision || "Not recorded"}`],
      ["Effective Batch / Updates", `${rec.effective_batch || "—"} · ${rec.optimizer_updates ?? "—"} updates`],
      ["Draws Seen (Passes)", fmtDraws(rec.draws_seen ?? run.exposure_draws, rec.passes ?? run.exposure_passes)],
      ["Hardware / Duration", `${rec.hardware || "—"} · ${rec.duration || "—"}`],
      ["Train VRAM (PyTorch / Total)", `${trPtTxt} / ${trTotTxt}`],
      ["Eval VRAM (w/ Sim) / Server", `${evalVramTxt} / ${srvVramTxt}`],
    ];
    const kvHtml = kv.map(([k, v]) => `<div class="recipe-kv"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join("");
    const kf = (rec.key_factors || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li>Not recorded</li>";
    const wb = (rec.what_breaks || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li>Not recorded</li>";
    const hfLink = rec.hf_repo ? `<a class="btn sm" href="${esc(rec.hf_repo)}" target="_blank" rel="noopener">Hugging Face ↗</a>` : "";
    const docBadge = rec.recipe_doc ? `<span class="badge">Doc: ${esc(rec.recipe_doc)}</span>` : "";

    const cmds = [];
    if (rec.train_cmd) {
      cmds.push(`<div class="cmd-block"><div class="cmd-head"><span>Recreate Training</span><button class="btn sm copy-text" data-text="${esc(rec.train_cmd)}" type="button">Copy</button></div><code>${esc(rec.train_cmd)}</code></div>`);
    }
    if (rec.eval_cmd) {
      cmds.push(`<div class="cmd-block"><div class="cmd-head"><span>Evaluate &amp; Capture Failed Videos</span><button class="btn sm copy-text" data-text="${esc(rec.eval_cmd)}" type="button">Copy</button></div><code>${esc(rec.eval_cmd)}</code></div>`);
    }
    return `
      <div class="recipe-grid">${kvHtml}</div>
      <div class="recipe-lists">
        <div class="recipe-box"><h4>Key Factors That Made It Work</h4><ul>${kf}</ul></div>
        <div class="recipe-box"><h4>What Breaks If Changed</h4><ul>${wb}</ul></div>
      </div>
      ${cmds.join("")}
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">${hfLink}${docBadge}</div>
    `;
  }

  function bindCopyText(container) {
    container.querySelectorAll(".copy-text").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(btn.dataset.text || ""); } catch {}
        const prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = prev; }, 900);
      });
    });
  }

  async function fetchSources(rescan = false) {
    const qs = new URLSearchParams();
    if (rescan) qs.set("rescan", "1");
    if (state.activeSubdir && state.activeSubdir !== ".") qs.set("subdir", state.activeSubdir);
    const resp = await fetch(`/api/sources?${qs.toString()}`);
    if (!resp.ok) return;
    const data = await resp.json();
    $("src-runs-dir").textContent = data.active_runs_dir;
    $("src-videos-dir").textContent = data.active_videos_dir;
    $("locked-count-badge").textContent = `${data.locked40_count} locked40 / ${data.total_runs_count} total`;
    $("local-url").textContent = data.local_url;
    $("lan-url").textContent = data.lan_url || "Not exposed (restart with --host 0.0.0.0)";

    const sel = $("sel-subdir");
    sel.innerHTML = "";
    for (const item of data.available_subdirs || []) {
      const opt = document.createElement("option");
      opt.value = item.rel;
      opt.textContent = item.label;
      if (item.rel === state.activeSubdir) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  async function fetchRuns(rescan = false) {
    const locked40 = $("chk-locked40").checked ? "1" : "0";
    const champs = $("chk-champions").checked ? "1" : "0";
    const qs = new URLSearchParams({ locked40_only: locked40, champions_only: champs });
    if (rescan) qs.set("rescan", "1");
    if (state.activeSubdir && state.activeSubdir !== ".") qs.set("subdir", state.activeSubdir);
    const resp = await fetch(`/api/runs?${qs.toString()}`);
    const data = await resp.json();
    state.runs = data.runs || [];
    $("btn-export-html").href = `/api/export/html?locked40_only=${locked40}`;
    renderKPIs();
    renderLeaderboard();
    renderCompare();
    renderInspectorSelectors();
    await fetchMarkdown(locked40);
  }

  async function fetchMarkdown(locked40) {
    const resp = await fetch(`/api/export/markdown?locked40_only=${locked40}`);
    state.markdown = await resp.text();
    $("md-preview").textContent = state.markdown;
  }

  function fmtTaskCompletionCell(r) {
    const b = r.rw_basket || r.rw_retreat;
    const base = `<strong>${b.passed}/${b.total}</strong> (${b.rate_pct.toFixed(1)}%)`;
    const ret = r.rw_retreat;
    if (ret && Number(ret.total) > 0) {
      return `${base}<div class="subline">${ret.passed}/${ret.total} (${ret.rate_pct.toFixed(1)}%) +retreat</div>`;
    }
    return base;
  }

  function renderKPIs() {
    const locked = state.runs.filter((r) => r.is_locked40);
    const bestRw = locked.reduce((acc, r) => ((r.rw_basket?.passed ?? 0) > (acc?.rw_basket?.passed ?? -1) ? r : acc), null);
    const measuredLat = locked.filter((r) => r.latency_ms?.mean_ms != null);
    const withinBudget = measuredLat.filter((r) => r.latency_ms?.realtime_ok === true).length;
    const families = new Set(state.runs.map((r) => r.policy_family)).size;
    const bestSub = bestRw
      ? `${bestRw.rw_basket.rate_pct.toFixed(1)}% · ${bestRw.rw_retreat.passed}/40 +retreat · ${esc(bestRw.label)}`
      : "No locked40 runs";
    $("kpi-grid").innerHTML = `
      <div class="kpi"><div class="label">Visible Runs</div><div class="value">${state.runs.length}</div><div class="sub">${families} policy families</div></div>
      <div class="kpi"><div class="label">Best Task Completion (Basket)</div><div class="value good">${bestRw ? `${bestRw.rw_basket.passed}/40` : "—"}</div><div class="sub">${bestSub}</div></div>
      <div class="kpi"><div class="label">Within 400 ms Budget</div><div class="value">${measuredLat.length ? `${withinBudget} / ${measuredLat.length}` : "—"}</div><div class="sub">cohort-labeled (locked40 / 4-seed)</div></div>
      <div class="kpi"><div class="label">Chunk Budget (H=8)</div><div class="value">400 ms</div><div class="sub">20 Hz control cadence</div></div>
    `;
  }

  function renderLeaderboard() {
    const tbody = $("leaderboard-body");
    tbody.innerHTML = "";
    if (!state.runs.length) {
      tbody.innerHTML = `<tr><td colspan="12" class="empty">No runs match the active filters.</td></tr>`;
      return;
    }
    for (const r of state.runs) {
      const tr = document.createElement("tr");
      const checked = state.compareIds.has(r.id) ? "checked" : "";
      const champ = r.is_champion ? `<span class="pill champ">Champion</span>` : "";
      const evVram = r.eval_peak_vram_mib ?? r.peak_vram_mib;
      const vram = evVram != null ? `${Math.round(evVram).toLocaleString()} MiB` : "—";
      const pickHo = `${r.stages?.pickup ?? "—"} / ${r.stages?.handover ?? "—"}`;
      const basketPct = (r.rw_basket || r.rw_retreat).rate_pct;
      const nomRnd = r.is_locked40 ? `${r.rw_basket.nominal}/20 · ${r.rw_basket.random}/20` : "—";
      const nomRndRet = r.is_locked40 ? `<div class="subline">${r.rw_retreat.nominal}/20 · ${r.rw_retreat.random}/20 +retreat</div>` : "";
      tr.innerHTML = `
        <td class="col-chk"><input type="checkbox" class="cmp-chk" data-id="${esc(r.id)}" ${checked}></td>
        <td><strong>${esc(r.label)}</strong>${champ}<div class="subline">${esc(r.checkpoint_id)} · ${esc(r.split)}</div></td>
        <td><code>${esc(r.policy_family)}</code></td>
        <td class="num ${scoreClass(basketPct)}">${fmtTaskCompletionCell(r)}</td>
        <td class="num">${r.strict1050.passed}/${r.strict1050.total} (${r.strict1050.rate_pct.toFixed(1)}%)</td>
        <td class="num">${nomRnd}${nomRndRet}</td>
        <td class="num">${pickHo}</td>
        <td class="num">${fmtLatency(r)}</td>
        <td class="num">${fmtSmooth(r)}</td>
        <td class="num">${vram}</td>
        <td class="num">${fmtDraws(r.exposure_draws, r.exposure_passes)}</td>
        <td class="num"><button class="btn sm btn-recipe" data-id="${esc(r.id)}" type="button">Recipe</button></td>
      `;
      tbody.appendChild(tr);
    }
    tbody.querySelectorAll(".cmp-chk").forEach((el) => {
      el.addEventListener("change", () => {
        const id = el.dataset.id;
        if (el.checked) {
          if (state.compareIds.size >= 4) { el.checked = false; return; }
          state.compareIds.add(id);
        } else {
          state.compareIds.delete(id);
        }
        renderCompare();
      });
    });
    tbody.querySelectorAll(".btn-recipe").forEach((btn) => {
      btn.addEventListener("click", () => {
        const run = state.runs.find((x) => x.id === btn.dataset.id);
        if (!run) return;
        $("recipe-drawer-title").textContent = `Policy & Training Recipe — ${run.label}`;
        $("recipe-drawer-body").innerHTML = renderRecipeCardHtml(run);
        bindCopyText($("recipe-drawer-body"));
        $("recipe-drawer").hidden = false;
        $("recipe-drawer").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
  }

  async function renderCompare() {
    $("compare-count").textContent = `(${state.compareIds.size} selected)`;
    const card = $("compare-card");
    if (state.compareIds.size < 2) { card.hidden = true; return; }
    const resp = await fetch(`/api/compare?ids=${encodeURIComponent([...state.compareIds].join(","))}`);
    const data = await resp.json();
    const runs = data.runs || [];
    if (runs.length < 2) { card.hidden = true; return; }
    card.hidden = false;
    const rows = [
      ["Policy Family", (r) => `<code>${esc(r.policy_family)}</code>`],
      ["Base Model", (r) => esc(r.training_recipe?.base_model || "—")],
      ["Trainable Params", (r) => fmtParams(r.training_recipe?.trainable_params)],
      ["Task Completion (RW1650 Basket)", (r) => fmtTaskCompletionCell(r)],
      ["Strict1050", (r) => `${r.strict1050.passed}/${r.strict1050.total} (${r.strict1050.rate_pct.toFixed(1)}%)`],
      ["Nom / Rnd (Basket)", (r) => (r.is_locked40 ? `${r.rw_basket.nominal}/20 · ${r.rw_basket.random}/20` : "—")],
      ["Pickup / Handover", (r) => `${r.stages?.pickup ?? "—"} / ${r.stages?.handover ?? "—"}`],
      ["Policy Latency (cohort-labeled)", (r) => fmtLatency(r)],
      ["Smoothness (acc / jerk)", (r) => fmtSmooth(r)],
      ["Train VRAM (PyTorch)", (r) => esc(r.training_recipe?.train_vram_pytorch || (r.train_pytorch_mem_gb != null ? `${r.train_pytorch_mem_gb.toFixed(2)} GiB` : "Not recorded"))],
      ["Train VRAM (Total GPU)", (r) => esc(r.training_recipe?.train_vram_total_gpu || (r.train_total_gpu_mib != null ? `${Math.round(r.train_total_gpu_mib).toLocaleString()} MiB` : "Not recorded"))],
      ["Eval Peak VRAM (w/ Sim)", (r) => ((r.eval_peak_vram_mib ?? r.peak_vram_mib) != null ? `${Math.round(r.eval_peak_vram_mib ?? r.peak_vram_mib).toLocaleString()} MiB` : "—")],
      ["Policy Server VRAM", (r) => (r.policy_server_vram_mib != null ? `${Math.round(r.policy_server_vram_mib).toLocaleString()} MiB` : esc(r.training_recipe?.policy_server_vram || "Not recorded"))],
      ["Training Exposure", (r) => fmtDraws(r.exposure_draws, r.exposure_passes)],
      ["Key Factor", (r) => esc((r.training_recipe?.key_factors || [])[0] || "Exact recipe unavailable")],
    ];
    const head = runs.map((r) => `<th class="num">${esc(r.label)}</th>`).join("");
    const body = rows.map(([name, fn]) => `<tr><th>${name}</th>${runs.map((r) => `<td class="num">${fn(r)}</td>`).join("")}</tr>`).join("");
    $("compare-table-wrap").innerHTML = `<table><thead><tr><th>Metric</th>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function findVideoForSeed(run, seedNum) {
    return (run.videos || []).find((v) => v.seed === seedNum) || null;
  }

  function renderInspectorSelectors() {
    const selRun = $("sel-run");
    const prev = selRun.value;
    selRun.innerHTML = "";
    for (const r of state.runs) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.label} (${r.rw_basket.passed}/${r.rw_basket.total})`;
      selRun.appendChild(opt);
    }
    if (state.runs.some((r) => r.id === prev)) selRun.value = prev;
    updateInspector();
  }

  function updateInspector() {
    const run = state.runs.find((r) => r.id === $("sel-run").value) || state.runs[0];
    const selMedia = $("sel-media");
    selMedia.innerHTML = "";
    state.selectedSeed = null;
    $("seed-detail-card").hidden = true;
    if (!run) {
      $("player-box").innerHTML = `<div class="empty">No runs loaded.</div>`;
      $("run-diagnostics").innerHTML = "";
      $("seed-groups").innerHTML = "";
      $("inspector-recipe-body").innerHTML = "";
      return;
    }
    for (const v of run.videos || []) {
      const opt = document.createElement("option");
      opt.value = JSON.stringify(v);
      opt.textContent = `${v.name} (${v.kind})`;
      selMedia.appendChild(opt);
    }
    renderMediaPreview();

    const g = run.guards || {};
    const st = run.stages || {};
    $("run-diagnostics").innerHTML = `
      <div class="diag-grid">
        <div class="diag-item"><span>RW1650 Basket</span><strong>${run.rw_basket.passed}/${run.rw_basket.total}</strong><div class="subline">${run.rw_retreat.passed}/${run.rw_retreat.total} (${run.rw_retreat.rate_pct.toFixed(1)}%) +retreat</div></div>
        <div class="diag-item"><span>Strict1050</span><strong>${run.strict1050.passed}/${run.strict1050.total}</strong></div>
        <div class="diag-item"><span>Pickup / Lift</span><strong>${st.pickup ?? "—"} / ${st.lift ?? "—"}</strong></div>
        <div class="diag-item"><span>Handover / Settle</span><strong>${st.handover ?? "—"} / ${st.basket_settled ?? "—"}</strong></div>
        <div class="diag-item"><span>Torque Guard</span><strong>${g.torque_guard ?? 0}</strong></div>
        <div class="diag-item"><span>Distractor</span><strong>${g.distractor_contact ?? 0}</strong></div>
      </div>
    `;
    renderSeedChips(run);
    $("inspector-recipe-body").innerHTML = renderRecipeCardHtml(run);
    bindCopyText($("inspector-recipe-body"));
  }

  function renderSeedChips(run) {
    const container = $("seed-groups");
    container.innerHTML = "";
    const allSeeds = run.seeds || [];
    if (!allSeeds.length) {
      container.innerHTML = `<div class="empty">Summary receipt only — no per-seed rows found.</div>`;
      return;
    }
    const filtered = allSeeds.filter((s) => {
      const basketOk = s.rw_basket != null ? Boolean(s.rw_basket) : Boolean(s.rw_retreat);
      if (state.seedFilter === "pass") return basketOk;
      if (state.seedFilter === "fail") return !basketOk;
      if (state.seedFilter === "video") return Boolean(findVideoForSeed(run, s.seed) || s.video_path);
      return true;
    });
    const nom = filtered.filter((s) => !s.randomized);
    const rnd = filtered.filter((s) => s.randomized);

    for (const [title, rows] of [["Nominal (5000–5019)", nom], ["Random (5100–5119)", rnd]]) {
      if (!rows.length) continue;
      const lbl = document.createElement("div");
      lbl.className = "seed-group-label";
      lbl.textContent = `${title} · ${rows.length} shown`;
      container.appendChild(lbl);
      const grid = document.createElement("div");
      grid.className = "seed-chips";
      for (const s of rows) {
        const hasVid = Boolean(findVideoForSeed(run, s.seed) || s.video_path);
        const basketOk = s.rw_basket != null ? Boolean(s.rw_basket) : Boolean(s.rw_retreat);
        const basketNoRetreat = basketOk && !s.rw_retreat;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `seed-chip ${basketOk ? "pass" : "fail"}${basketNoRetreat ? " basket-only" : ""}${state.selectedSeed === s.seed ? " selected" : ""}`;
        btn.title = basketNoRetreat ? "BASKET PASS (NO RETREAT)" : (s.reason || (s.rw_retreat ? "PASS" : "FAIL"));
        const sym = s.rw_retreat ? "✓" : (basketNoRetreat ? "◐" : "✗");
        btn.innerHTML = `<span>${s.seed}</span><span class="vid-dot">${hasVid ? "▶ " : ""}${sym}</span>`;
        btn.addEventListener("click", () => selectSeed(run, s));
        grid.appendChild(btn);
      }
      container.appendChild(grid);
    }
  }

  function selectSeed(run, s) {
    state.selectedSeed = s.seed;
    renderSeedChips(run);
    const detail = $("seed-detail-card");
    detail.hidden = false;
    const basketOk = s.rw_basket != null ? Boolean(s.rw_basket) : Boolean(s.rw_retreat);
    const statusLabel = s.rw_retreat
      ? "PASS RW1650+retreat"
      : (basketOk ? "BASKET PASS (NO RETREAT)" : "FAIL");
    const statusCls = basketOk ? "good" : "low";
    detail.innerHTML = `
      <strong>Seed ${s.seed} (${s.randomized ? "Random" : "Nominal"}) — <span class="${statusCls}">${statusLabel}</span></strong>
      <div class="seed-detail-grid">
        <div><span>RW1650 Basket</span><strong>${basketOk ? "PASS" : "FAIL"}</strong></div>
        <div><span>+Retreat Bonus</span><strong>${s.rw_retreat ? "YES" : "NO"}</strong></div>
        <div><span>Strict1050</span><strong>${s.strict1050 ? "PASS" : "FAIL"}</strong></div>
        <div><span>Pickup / Handover</span><strong>${s.pickup ? "Yes" : "No"} / ${s.handover ? "Yes" : "No"}</strong></div>
        <div><span>Control Steps</span><strong>${s.steps || "—"}</strong></div>
        <div><span>Outcome / Guard</span><strong>${esc(s.reason || (s.rw_retreat ? "success_with_retreat" : (basketOk ? "success_placed" : "failed")))}</strong></div>
      </div>
    `;
    const matched = findVideoForSeed(run, s.seed);
    const box = $("player-box");
    if (matched) {
      $("sel-media").value = JSON.stringify(matched);
      renderMediaPreview();
    } else {
      box.innerHTML = `
        <div class="no-video-banner">
          No video saved for seed <strong>${s.seed}</strong>.<br>
          Re-run with <code>--record-videos failed</code> or <code>--record-videos all</code> to capture rollout video into <code>videos/seed_${s.seed}.mp4</code>.
        </div>`;
    }
  }

  function renderMediaPreview() {
    const raw = $("sel-media").value;
    const box = $("player-box");
    if (!raw) {
      box.innerHTML = `<div class="empty">No matching preview videos/GIFs in active videos_dir.</div>`;
      return;
    }
    const v = JSON.parse(raw);
    if (v.kind === "video") {
      box.innerHTML = `<video id="active-video" controls muted playsinline src="${esc(v.url)}"></video><div class="subline">${esc(v.name)}</div>`;
      $("active-video").playbackRate = state.activeSpeed;
    } else {
      box.innerHTML = `<img src="${esc(v.url)}" alt="${esc(v.name)}"><div class="subline">${esc(v.name)}</div>`;
    }
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeSpeed = parseFloat(btn.dataset.speed);
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const vid = $("active-video");
      if (vid) vid.playbackRate = state.activeSpeed;
    });
  });
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.seedFilter = btn.dataset.filter;
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const run = state.runs.find((r) => r.id === $("sel-run").value) || state.runs[0];
      if (run) renderSeedChips(run);
    });
  });
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText($(btn.dataset.copy).textContent); } catch {}
    });
  });
  $("btn-copy-md").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.markdown); } catch {}
  });
  $("btn-close-recipe").addEventListener("click", () => { $("recipe-drawer").hidden = true; });
  $("btn-clear-compare").addEventListener("click", () => {
    state.compareIds.clear();
    renderLeaderboard();
    renderCompare();
  });
  $("btn-rescan").addEventListener("click", async () => {
    await fetchSources(true);
    await fetchRuns(false);
  });
  $("chk-locked40").addEventListener("change", () => fetchRuns(false));
  $("chk-champions").addEventListener("change", () => fetchRuns(false));
  $("sel-subdir").addEventListener("change", async (e) => {
    state.activeSubdir = e.target.value;
    await fetchSources(false);
    await fetchRuns(false);
  });
  $("sel-run").addEventListener("change", updateInspector);
  $("sel-media").addEventListener("change", renderMediaPreview);
  $("btn-theme").addEventListener("click", () => {
    const html = document.documentElement;
    const next = html.dataset.theme === "dark" ? "light" : "dark";
    html.dataset.theme = next;
    $("btn-theme").textContent = next === "dark" ? "Light" : "Dark";
  });

  (async () => {
    await fetchSources(false);
    await fetchRuns(false);
  })();
})();
