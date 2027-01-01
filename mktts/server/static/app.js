(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    selectedClipId: null,
    visibleClips: [],
    selectedRunId: null,
    activeRunId: null,
    runs: [],
    valClips: [],
    lastMetrics: [],
    lastTelemetry: [],
    hiddenSeries: new Set(),
    compareIds: new Set(),
    charts: {},
  };

  // ---- Utilities ----
  function toast(msg, ms = 3200) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function fmtTime(sec) {
    if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "—";
    const s = Math.max(0, Math.round(Number(sec)));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return h > 0 ? `${h}h ${m}m ${r}s` : m > 0 ? `${m}m ${r}s` : `${r}s`;
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  // ---- Sidebar Navigation ----
  function switchTab(tabName) {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + tabName));
    if (tabName === "compare") refreshCompare();
    if (tabName === "tester") refreshPreviews();
    if (tabName === "charts" && state.selectedRunId) loadRunDetails(state.selectedRunId);
    if (tabName === "runs") refreshRunsList(state.selectedRunId);
    if (tabName === "parametric") refreshParametric();
    if (tabName === "maika") refreshMaika();
    // Resize any Chart.js instances inside newly visible panel
    setTimeout(() => Object.values(state.charts).forEach((ch) => ch && ch.resize && ch.resize()), 40);
  }
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // ---- Canvas Audio Visuals (Waveform + Magma Spectrogram) ----
  function drawWaveform(canvas, mins, maxs) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#070b13";
    ctx.fillRect(0, 0, w, h);
    if (!mins || !mins.length) return;
    const mid = h / 2;
    ctx.strokeStyle = "#1e293b";
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.2;
    const n = mins.length;
    for (let i = 0; i < n; i++) {
      const x = (i / n) * w;
      const y1 = mid - maxs[i] * (mid - 4);
      const y2 = mid - mins[i] * (mid - 4);
      ctx.beginPath();
      ctx.moveTo(x, y1);
      ctx.lineTo(x, y2);
      ctx.stroke();
    }
  }

  function magmaColor(v) {
    // 0..255 -> deep navy -> purple -> orange -> yellow
    const t = v / 255;
    const r = Math.min(255, Math.round(255 * Math.pow(t, 0.75)));
    const g = Math.min(255, Math.round(255 * Math.pow(Math.max(0, t - 0.25) / 0.75, 1.4)));
    const b = Math.min(255, Math.round(220 * Math.sin(Math.PI * t)));
    return `rgb(${r},${g},${b})`;
  }

  function drawSpectrogram(canvas, matrix) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!matrix || !matrix.length || !matrix[0].length) return;
    const rows = matrix.length;
    const cols = matrix[0].length;
    const cw = w / cols;
    const ch = h / rows;
    for (let r = 0; r < rows; r++) {
      const y = h - (r + 1) * ch;
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = magmaColor(matrix[r][c]);
        ctx.fillRect(c * cw, y, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  // ---- Charts Helper ----
  function makeOrUpdateChart(key, canvasId, config) {
    if (typeof Chart === "undefined") return;
    if (state.charts[key]) {
      state.charts[key].data = config.data;
      if (config.options) state.charts[key].options = config.options;
      state.charts[key].update("none");
      return;
    }
    const ctx = $(canvasId).getContext("2d");
    state.charts[key] = new Chart(ctx, config);
  }

  function makeHistogram(values, bins = 14) {
    if (!values || !values.length) return { labels: [], counts: [] };
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const step = span / bins;
    const counts = new Array(bins).fill(0);
    values.forEach((v) => {
      const idx = Math.min(bins - 1, Math.floor((v - min) / step));
      counts[idx]++;
    });
    const labels = counts.map((_, i) => (min + i * step).toFixed(1));
    return { labels, counts };
  }

  // ---- Global Persistent Dual Visual Progress Dock ----
  function renderGlobalProgress(p) {
    const dot = $("gp-dot");
    const taskEl = $("gp-task");
    const detEl = $("gp-detail");
    const batchEl = $("gp-batch-info");
    const etaEl = $("gp-eta");
    const epLbl = $("gp-ep-lbl");
    const epFill = $("gp-ep-fill");
    const epPctEl = $("gp-ep-pct");
    const totLbl = $("gp-tot-lbl");
    const totFill = $("gp-fill");
    const totPctEl = $("gp-pct");
    if (!dot || !p) return;

    const stage = p.stage || "idle";
    const totPct = Math.max(0, Math.min(100, Number(p.pct || 0)));
    let epPct = p.epoch_pct !== undefined && p.epoch_pct !== null
      ? Math.max(0, Math.min(100, Number(p.epoch_pct)))
      : null;

    // Fallback: if an older backend instance is still running and omits epoch_pct during training,
    // derive current-epoch % from total % and total epochs (or Step X/Y in detail)
    if (epPct === null) {
      if (stage === "training" && p.total && Number(p.total) > 0) {
        const epFloat = (totPct / 100) * Number(p.total);
        const frac = epFloat - Math.floor(epFloat);
        epPct = Number((frac * 100).toFixed(1));
      } else {
        epPct = totPct;
      }
    }
    const isError = stage === "error";
    const isDone = stage === "done";
    const isVal = stage === "validating";
    const isActive = !isError && !isDone && stage !== "idle";

    dot.className = "gp-dot " + (isError ? "error" : isVal ? "validating" : isActive ? "active" : "idle");
    epFill.classList.toggle("val-fill", isVal);
    totFill.classList.toggle("val-fill", isVal);
    batchEl.classList.toggle("val-badge", isVal);
    taskEl.style.color = isVal ? "#fbbf24" : "";
    taskEl.textContent = p.task || (isVal ? "VALIDATING" : isActive ? stage.toUpperCase() : "Idle — Ready");
    detEl.textContent = p.detail || "";
    if ($("tel-run-status") && isVal) {
      $("tel-run-status").textContent = "Validating";
      $("tel-run-status").style.color = "#fbbf24";
    } else if ($("tel-run-status") && isActive) {
      $("tel-run-status").style.color = "";
    }

    if (isVal) {
      batchEl.classList.remove("hidden");
      batchEl.textContent = `VALIDATING · ${p.done ?? 0}/${p.total ?? "?"} val batches`;
      epLbl.textContent = `Val Ep ${p.epoch ?? ""}`;
      totLbl.textContent = `Total Ep ${p.epoch ?? ""}/${p.max_epochs ?? ""}`;
    } else if (p.batch_size && p.samples_total) {
      batchEl.classList.remove("hidden");
      const eff = Number(p.batch_size) * Number(p.grad_accum || 1);
      batchEl.textContent = `BS ${p.batch_size}×${p.grad_accum || 1} (eff ${eff}) · ${p.samples_done}/${p.samples_total} samples`;
      epLbl.textContent = `Ep ${p.epoch}/${p.max_epochs}`;
      totLbl.textContent = `Total (${p.remaining ?? 0} left)`;
    } else if (p.total && Number(p.total) > 0) {
      batchEl.classList.remove("hidden");
      const done = Number(p.done ?? 0);
      const total = Number(p.total);
      const rem = p.remaining !== undefined ? Number(p.remaining) : Math.max(0, total - done);
      batchEl.textContent = `${done}/${total} done · ${rem} left`;
      epLbl.textContent = "Stage";
      totLbl.textContent = "Overall";
    } else {
      batchEl.classList.add("hidden");
      epLbl.textContent = "Epoch";
      totLbl.textContent = "Total";
    }

    epFill.style.width = `${epPct}%`;
    epPctEl.textContent = `${epPct.toFixed(epPct % 1 === 0 ? 0 : 1)}%`;
    totFill.style.width = `${totPct}%`;
    totPctEl.textContent = `${totPct.toFixed(totPct % 1 === 0 ? 0 : 1)}%`;

    const parts = [];
    if (p.elapsed_sec !== undefined && p.elapsed_sec !== null) parts.push(`Elapsed ${fmtTime(p.elapsed_sec)}`);
    if (p.eta_sec !== undefined && p.eta_sec !== null && isActive) parts.push(`Remaining ${fmtTime(p.eta_sec)}`);
    etaEl.textContent = parts.length ? parts.join(" · ") : (isDone ? "Done" : "ETA —");
  }

  // ---- Top Telemetry ----
  function updateTelemetryUI(t) {
    if (!t) return;
    $("tel-gpu").textContent = t.gpu_available ? `${t.gpu_util}%` : "N/A";
    $("tel-gpu-name").textContent = t.gpu_name || "No NVIDIA GPU";
    const used = Math.round(t.gpu_mem_used_mb || 0);
    const total = Math.round(t.gpu_mem_total_mb || 0);
    $("tel-vram").textContent = total ? `${used} / ${total} MB` : "—";
    $("tel-vram-bar").style.width = total ? `${Math.min(100, (used / total) * 100)}%` : "0%";
    $("tel-temp").textContent = t.gpu_available ? `${t.gpu_temp_c}°C` : "—";
    $("tel-pwr").textContent = t.gpu_available ? `${t.gpu_power_w} W` : "—";
    $("tel-cpu").textContent = `${t.cpu_util ?? "—"}%`;
    $("tel-ram").textContent = `RAM ${t.ram_used_gb ?? "—"}/${t.ram_total_gb ?? "—"} GB`;
    if (t.active_run_id !== undefined) {
      state.activeRunId = t.active_run_id;
      $("tel-run-status").textContent = t.active_run_id ? "Running" : "Idle";
      $("tel-run-time").textContent = t.active_run_id || "Ready";
    }
  }

  // ---- Dataset Tab ----
  async function refreshDataset() {
    const [epData, stats] = await Promise.all([
      api("/api/dataset/episodes"),
      api("/api/dataset/stats"),
    ]);

    // Stats cards
    $("st-approved-hrs").textContent = `${((stats.approved_sec || 0) / 3600).toFixed(2)} h`;
    $("st-approved-cnt").textContent = `${stats.approved_clips || 0} approved / ${stats.total_clips || 0} total`;
    $("st-split").textContent = `${stats.train_clips || 0} / ${stats.val_clips || 0}`;
    $("st-val-sec").textContent = `Held-out Val: ${fmtTime(stats.val_sec || 0)}`;
    $("st-avg-dur").textContent = `${(stats.avg_dur || 0).toFixed(2)} s`;
    $("st-rejected-cnt").textContent = `${stats.rejected_clips || 0} auto/manual rejected`;
    $("st-avg-cps").textContent = `${(stats.avg_cps || 0).toFixed(1)} ch/s`;

    // Populate speaker filter dropdown
    const spkSel = $("flt-speaker");
    if (spkSel) {
      const curSpk = spkSel.value || "all";
      spkSel.innerHTML = `<option value="all">All Speakers</option>`;
      (stats.speakers || []).forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.speaker;
        opt.textContent = `${s.speaker} (${s.count} clips · ${fmtTime(s.sec)})`;
        spkSel.appendChild(opt);
      });
      if ([...spkSel.options].some((o) => o.value === curSpk)) spkSel.value = curSpk;
    }

    // Histograms
    const durH = makeHistogram(stats.durations || [], 12);
    makeOrUpdateChart("durHist", "chart-dur-hist", {
      type: "bar",
      data: { labels: durH.labels, datasets: [{ label: "Clip Duration (s)", data: durH.counts, backgroundColor: "#38bdf8" }] },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: "#cbd5e1" } } }, scales: { x: { ticks: { color: "#8fa3bf" } }, y: { ticks: { color: "#8fa3bf" } } } },
    });
    const cpsH = makeHistogram(stats.chars_per_sec || [], 12);
    makeOrUpdateChart("cpsHist", "chart-cps-hist", {
      type: "bar",
      data: { labels: cpsH.labels, datasets: [{ label: "Speaking Rate (chars/sec)", data: cpsH.counts, backgroundColor: "#818cf8" }] },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: "#cbd5e1" } } }, scales: { x: { ticks: { color: "#8fa3bf" } }, y: { ticks: { color: "#8fa3bf" } } } },
    });

    // Episodes table
    const tbody = $("episodes-tbody");
    tbody.innerHTML = "";
    if (!epData.episodes.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted">No podcast files found yet. Drop audio (.m4a/.mp3/.wav) + captions (.mk.srt/.json3) into D:\\MKtts\\input\\ and click Scan.</td></tr>`;
    } else {
      epData.episodes.forEach((ep) => {
        const tr = document.createElement("tr");
        const capBadge = ep.caption_format ? `<span class="pill ok">${ep.caption_format}</span>` : `<span class="pill err">missing</span>`;
        tr.innerHTML = `
          <td title="${ep.audio_path}">${ep.filename}</td>
          <td>${capBadge}</td>
          <td>${ep.duration_sec ? fmtTime(ep.duration_sec) : "—"}</td>
          <td>${ep.clip_count || 0}</td>
          <td><span class="pill ${ep.status}">${ep.status}</span></td>
          <td><button class="btn sm primary" data-proc="${ep.id}" data-tip="Convert to 24 kHz WAV, parse Macedonian captions, slice into 2–10s clips, filter outliers, and split train/val." ${ep.caption_path ? "" : "disabled"}>Process</button></td>
        `;
        tbody.appendChild(tr);
      });
      tbody.querySelectorAll("[data-proc]").forEach((btn) => {
        btn.addEventListener("click", async (e) => {
          e.stopPropagation();
          try {
            await api(`/api/dataset/episodes/${btn.dataset.proc}/process`, { method: "POST" });
            toast("Started podcast slicing & cleaning...");
          } catch (err) {
            toast(`Error: ${err.message}`);
          }
        });
      });
    }

    await refreshClips();
  }

  async function refreshClips() {
    const q = new URLSearchParams({
      status: $("flt-status").value,
      split: $("flt-split").value,
      speaker: $("flt-speaker") ? $("flt-speaker").value : "all",
      search: $("flt-search").value.trim(),
      limit: "150",
    });
    const data = await api(`/api/dataset/clips?${q.toString()}`);
    state.visibleClips = data.items || [];
    const tbody = $("clips-tbody");
    tbody.innerHTML = "";
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted">No clips match this filter. Process an episode above first.</td></tr>`;
      return;
    }
    data.items.forEach((c) => {
      const tr = document.createElement("tr");
      if (c.id === state.selectedClipId) tr.classList.add("selected");
      tr.innerHTML = `
        <td><code>${c.id}</code></td>
        <td>${c.duration_sec.toFixed(2)}s</td>
        <td>${c.chars_per_sec}</td>
        <td>${c.rms_db}</td>
        <td><span class="pill ${c.split}">${c.split}</span></td>
        <td><span class="pill ${c.status}">${c.status}</span></td>
        <td>${c.text.slice(0, 85)}${c.text.length > 85 ? "…" : ""}</td>
      `;
      tr.addEventListener("click", () => selectClip(c, tr));
      tbody.appendChild(tr);
    });
  }

  async function selectClip(clip, trEl) {
    state.selectedClipId = clip.id;
    document.querySelectorAll("#clips-tbody tr").forEach((r) => r.classList.remove("selected"));
    if (trEl) trEl.classList.add("selected");
    $("clip-edit-text").value = clip.text;
    $("clip-edit-split").value = clip.split;
    $("clip-meta-line").textContent =
      `ID: ${clip.id} | ${clip.start_sec}s–${clip.end_sec}s (${clip.duration_sec}s) | ${clip.chars_per_sec} ch/s | SNR≈${clip.snr_est_db} dB` +
      (clip.reject_reason ? ` | Flags: ${clip.reject_reason}` : "");
    const audio = $("clip-audio");
    audio.src = `/api/dataset/clips/${clip.id}/audio?t=${Date.now()}`;
    try {
      const viz = await api(`/api/dataset/clips/${clip.id}/visuals`);
      drawWaveform($("clip-wave"), viz.waveform_min, viz.waveform_max);
      drawSpectrogram($("clip-spec"), viz.spectrogram);
    } catch {}
  }

  async function saveClipDecision(status) {
    if (!state.selectedClipId) return toast("Select a clip first.");
    try {
      await api(`/api/dataset/clips/${state.selectedClipId}`, {
        method: "PATCH",
        body: JSON.stringify({
          text: $("clip-edit-text").value.trim(),
          split: $("clip-edit-split").value,
          status,
          reject_reason: status === "approved" ? "" : "manual_reject",
        }),
      });
      toast(`Clip ${state.selectedClipId} marked ${status}.`);
      await refreshDataset();
    } catch (err) {
      toast(`Error: ${err.message}`);
    }
  }

  $("btn-scan-input").addEventListener("click", async () => {
    const res = await api("/api/dataset/scan", { method: "POST" });
    toast(`Scanned input/: found ${res.count} episode(s).`);
    await refreshDataset();
  });
  $("btn-process-all").addEventListener("click", async () => {
    const res = await api("/api/dataset/process-all", { method: "POST" });
    if (res.queued === 0) toast("All episodes with captions are already processed. Use 'Re-Process All' to re-slice with the new cutter.");
    else toast(`Queued ${res.queued} pending episode(s) for processing...`);
  });
  $("btn-reprocess-all").addEventListener("click", async () => {
    if (!confirm("Re-slice ALL episodes in input/ with the upgraded cutter & crosstalk filter, then re-run ECAPA-TDNN speaker discovery?")) return;
    const res = await api("/api/dataset/process-all?force=true", { method: "POST" });
    if (res.queued === 0) toast("No episodes with captions found in input/.");
    else toast(`Re-processing all ${res.queued} episode(s)... Watch the top progress dock!`);
  });
  $("btn-auto-spk").addEventListener("click", async () => {
    renderGlobalProgress({
      task: "Speaker Discovery (ECAPA-TDNN)",
      stage: "loading",
      pct: 2,
      detail: "Starting ECAPA-TDNN cross-podcast speaker discovery...",
    });
    try {
      await api("/api/dataset/auto-discover-speakers", { method: "POST" });
      toast("ECAPA-TDNN speaker discovery started — watch the top progress bar.");
    } catch (err) {
      toast(`Auto-discover failed: ${err.message}`);
    }
  });
  $("btn-cluster-spk").addEventListener("click", async () => {
    const k = Number($("spk-k").value || 2);
    toast(`Clustering clips into ${k} speakers...`);
    try {
      const res = await api(`/api/dataset/cluster-speakers?n_speakers=${k}`, { method: "POST" });
      const summary = (res.speakers || []).map((s) => `${s.speaker}: ${s.clips} clips (${fmtTime(s.duration_sec)})`).join(" | ");
      toast(`Clustered ${res.clustered} clips — ${summary}`, 5500);
      await refreshDataset();
    } catch (err) {
      toast(`Cluster error: ${err.message}`);
    }
  });
  $("btn-keep-spk").addEventListener("click", async () => {
    const spk = $("flt-speaker").value === "all" ? "spk_0" : $("flt-speaker").value;
    if (!confirm(`Keep only speaker "${spk}" and reject all other speakers?`)) return;
    try {
      const res = await api(`/api/dataset/keep-speaker?speaker=${encodeURIComponent(spk)}`, { method: "POST" });
      toast(`Kept ${res.kept_speaker}: rejected ${res.rejected_other_clips} other-speaker clip(s).`);
      await refreshDataset();
    } catch (err) {
      toast(`Error: ${err.message}`);
    }
  });
  $("btn-export-lj").addEventListener("click", async () => {
    const res = await api("/api/dataset/export", { method: "POST" });
    toast(`Exported LJSpeech: ${res.train_clips} train + ${res.val_clips} val clips.`);
  });
  $("btn-refresh-clips").addEventListener("click", refreshClips);
  $("btn-clip-approve").addEventListener("click", () => saveClipDecision("approved"));
  $("btn-clip-reject").addEventListener("click", () => saveClipDecision("rejected"));
  $("btn-match-voice").addEventListener("click", async () => {
    if (!state.selectedClipId) return toast("Select a clean clip of your target speaker first.");
    const thrStr = prompt("ECAPA-TDNN voiceprint similarity threshold (0.38 = looser, 0.48 = balanced, 0.60 = strict):", "0.48");
    if (!thrStr) return;
    const thr = Number(thrStr);
    if (Number.isNaN(thr) || thr <= 0.1 || thr >= 1.0) return toast("Enter a threshold between 0.10 and 0.99.");
    toast("Matching target voice across all podcast clips...");
    try {
      const res = await api(`/api/dataset/match-voice/${state.selectedClipId}?threshold=${thr}`, { method: "POST" });
      toast(`Matched ${res.matched_clips} target-voice clips; rejected ${res.rejected_other_clips} other-speaker clips.`, 5500);
      await refreshDataset();
    } catch (err) {
      toast(`Voice match failed: ${err.message}`);
    }
  });

  // Rapid curation keyboard shortcuts on Clip Curator view
  document.addEventListener("keydown", async (e) => {
    if (!$("tab-curator").classList.contains("active")) return;
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (!state.visibleClips.length) return;
    const idx = state.visibleClips.findIndex((c) => c.id === state.selectedClipId);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const nextIdx = e.key === "ArrowDown"
        ? Math.min(state.visibleClips.length - 1, idx + 1)
        : Math.max(0, idx <= 0 ? 0 : idx - 1);
      const nextClip = state.visibleClips[nextIdx];
      const rows = document.querySelectorAll("#clips-tbody tr");
      selectClip(nextClip, rows[nextIdx]);
    } else if (e.key.toLowerCase() === "a" && idx >= 0) {
      e.preventDefault();
      await saveClipDecision("approved");
      if (state.visibleClips[idx]) selectClip(state.visibleClips[idx]);
    } else if (e.key.toLowerCase() === "r" && idx >= 0) {
      e.preventDefault();
      await saveClipDecision("rejected");
      if (state.visibleClips[idx]) selectClip(state.visibleClips[idx]);
    }
  });

  // ---- Training Tab ----
  function clearRunDetailsUI() {
    $("rc-status").textContent = "—";
    $("rc-progress").textContent = "—";
    $("rc-best-val").textContent = "—";
    $("rc-time").textContent = "—";
    $("rc-git").textContent = "—";
    $("rc-arch").textContent = "—";
    $("run-logs").textContent = "";
    renderRunCharts([], []);
  }

  function renderRunsHistoryTable() {
    const tbody = $("runs-history-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";
    if (!state.runs.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted">No saved runs yet. Configure parameters above and click Start Training Run.</td></tr>`;
      return;
    }
    state.runs.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.id === state.selectedRunId) tr.classList.add("selected");
      const isRunning = r.status === "running" || r.status === "pausing" || r.status === "stopping";
      const createdStr = r.created_at ? new Date(r.created_at * 1000).toLocaleString() : "—";
      const resumeLabel = r.status === "completed" ? "Resume (+25ep)" : "Resume";
      const resumeTip = r.status === "completed"
        ? "Continues training this completed run for +25 more epochs from its latest .pt checkpoint."
        : "Resumes this run from its latest saved checkpoint and optimizer state.";
      tr.innerHTML = `
        <td title="${r.id}"><strong>${r.name}</strong><br><small class="muted">${r.id}</small></td>
        <td><span class="pill ${r.status}">${r.status}</span></td>
        <td><strong>${r.current_epoch} / ${r.max_epochs} ep</strong><br><small class="muted">${r.current_step} steps</small></td>
        <td><strong>${fmtTime(r.elapsed_sec)}</strong></td>
        <td>${r.best_val_loss !== null && r.best_val_loss !== undefined ? Number(r.best_val_loss).toFixed(4) : "—"}</td>
        <td>${r.architecture} / ${r.mode}</td>
        <td><small class="muted">${createdStr}</small></td>
        <td>
          <div class="btn-row">
            <button class="btn sm" data-run-sel="${r.id}" data-tip="Select this run to inspect its loss curves, hardware trace, checkpoints, and logs.">Select</button>
            <button class="btn sm success" data-run-res="${r.id}" data-tip="${resumeTip}" ${isRunning || state.activeRunId ? "disabled" : ""}>${resumeLabel}</button>
            <button class="btn sm danger" data-run-del="${r.id}" data-tip="Permanently delete this run from SQLite and remove its checkpoints/logs from disk." ${isRunning ? "disabled" : ""}>Delete</button>
          </div>
        </td>
      `;
      tr.addEventListener("click", () => {
        state.selectedRunId = r.id;
        $("sel-run-view").value = r.id;
        renderRunsHistoryTable();
        loadRunDetails(r.id);
      });
      tbody.appendChild(tr);
    });

    tbody.querySelectorAll("[data-run-sel]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.selectedRunId = btn.dataset.runSel;
        $("sel-run-view").value = state.selectedRunId;
        renderRunsHistoryTable();
        loadRunDetails(state.selectedRunId);
        toast(`Selected run ${state.selectedRunId}`);
      });
    });

    tbody.querySelectorAll("[data-run-res]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = btn.dataset.runRes;
        try {
          await api(`/api/runs/${id}/resume`, { method: "POST" });
          toast(`Resumed run ${id} from latest checkpoint.`);
          await refreshRunsList(id);
        } catch (err) {
          toast(`Resume failed: ${err.message}`);
        }
      });
    });

    tbody.querySelectorAll("[data-run-del]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = btn.dataset.runDel;
        if (!confirm(`Delete run "${id}" and all its checkpoints, metrics, and previews?`)) return;
        try {
          await api(`/api/runs/${id}`, { method: "DELETE" });
          if (state.selectedRunId === id) state.selectedRunId = null;
          state.compareIds.delete(id);
          toast(`Deleted run ${id}.`);
          await refreshRunsList();
          await refreshPreviews();
        } catch (err) {
          toast(`Delete failed: ${err.message}`);
        }
      });
    });
  }

  async function refreshRunsList(selectId = null) {
    const data = await api("/api/runs");
    state.runs = data.runs;
    state.activeRunId = data.active_run_id;
    const sel = $("sel-run-view");
    sel.innerHTML = "";
    if (!state.runs.length) {
      sel.innerHTML = `<option value="">No runs yet</option>`;
      state.selectedRunId = null;
      renderRunsHistoryTable();
      clearRunDetailsUI();
      return;
    }
    state.runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.name} [${r.status}] · ${r.current_epoch}/${r.max_epochs} ep · ${fmtTime(r.elapsed_sec)}`;
      sel.appendChild(opt);
    });
    const exists = (id) => state.runs.some((r) => r.id === id);
    const target =
      (selectId && exists(selectId) && selectId) ||
      (state.selectedRunId && exists(state.selectedRunId) && state.selectedRunId) ||
      (state.activeRunId && exists(state.activeRunId) && state.activeRunId) ||
      state.runs[0].id;
    state.selectedRunId = target;
    sel.value = target;
    renderRunsHistoryTable();
    await loadRunDetails(target);
  }

  async function loadRunDetails(runId) {
    if (!runId) return;
    const data = await api(`/api/runs/${runId}`);
    const r = data.run;
    $("rc-status").innerHTML = `<span class="pill ${r.status}">${r.status}</span>`;
    $("rc-progress").textContent = `Ep ${r.current_epoch}/${r.max_epochs} · Step ${r.current_step}`;
    $("rc-best-val").textContent = r.best_val_loss !== null && r.best_val_loss !== undefined ? Number(r.best_val_loss).toFixed(4) : "—";
    $("rc-time").textContent = `${fmtTime(r.elapsed_sec)} / ETA ${fmtTime(r.eta_sec)}`;
    $("rc-git").textContent = `${r.git_commit || "—"}${r.git_dirty ? "*" : ""}`;
    $("rc-arch").textContent = `${r.architecture} (${r.mode})`;
    const pct = Math.min(100, Math.round(((r.current_epoch || 0) / Math.max(1, r.max_epochs || 1)) * 100));
    const fill = $("rc-progress-fill");
    if (fill) fill.style.width = `${pct}%`;
    const valEveryInput = $("rc-val-every");
    if (valEveryInput && r.config?.val_check_interval_epochs) {
      valEveryInput.value = r.config.val_check_interval_epochs;
    }
    $("btn-run-report").href = `/api/runs/${runId}/report`;

    const logEl = $("run-logs");
    logEl.textContent = (data.logs || []).join("\n");
    logEl.scrollTop = logEl.scrollHeight;

    state.lastMetrics = data.metrics || [];
    state.lastTelemetry = data.telemetry || [];
    renderRunCharts(state.lastMetrics, state.lastTelemetry);
  }

  function downsampleBuckets(items, maxPts) {
    if (!maxPts || maxPts <= 0 || items.length <= maxPts) return items;
    const bucketSize = items.length / maxPts;
    const out = [];
    for (let i = 0; i < maxPts; i++) {
      const lo = Math.floor(i * bucketSize);
      const hi = Math.max(lo + 1, Math.floor((i + 1) * bucketSize));
      const slice = items.slice(lo, hi);
      const avg = (k) => {
        const vals = slice.map((x) => x[k]).filter((v) => v !== null && v !== undefined && !Number.isNaN(Number(v)));
        return vals.length ? vals.reduce((a, b) => a + Number(b), 0) / vals.length : null;
      };
      const last = slice[slice.length - 1];
      out.push({
        step: last.step,
        epoch: last.epoch,
        ts: last.ts,
        loss_total: avg("loss_total"),
        loss_mel: avg("loss_mel"),
        loss_dur: avg("loss_dur"),
        loss_kl: avg("loss_kl"),
        gpu_util: avg("gpu_util"),
        cpu_util: avg("cpu_util"),
        gpu_temp_c: avg("gpu_temp_c"),
        gpu_mem_used_mb: avg("gpu_mem_used_mb"),
      });
    }
    return out;
  }

  function emaSmooth(values, alpha) {
    if (!alpha || alpha <= 0) return values;
    const out = [];
    let acc = null;
    for (const v of values) {
      if (v === null || v === undefined || Number.isNaN(v)) {
        out.push(null);
        continue;
      }
      acc = acc === null ? v : alpha * acc + (1 - alpha) * v;
      out.push(Number(acc.toFixed(4)));
    }
    return out;
  }

  function renderRunCharts(metrics, telemetry) {
    const smooth = Number($("ct-smooth")?.value ?? 0.75);
    const showRaw = Boolean($("ct-show-raw")?.checked ?? true);
    const yScaleType = $("ct-yscale")?.value || "linear";
    const yMaxStr = $("ct-ymax")?.value || "auto80";
    const maxPts = Number($("ct-maxpts")?.value ?? 250);

    const trainAll = metrics.filter((m) => m.split === "train");
    const valM = metrics.filter((m) => m.split === "val");
    const trainM = downsampleBuckets(trainAll, maxPts);
    const telM = downsampleBuckets(telemetry, maxPts);

    const seriesDefs = [
      { key: "loss_total", label: "Train Total", color: "#38bdf8" },
      { key: "loss_mel", label: "Train Mel", color: "#818cf8" },
      { key: "loss_dur", label: "Train Dur", color: "#a78bfa" },
      { key: "loss_kl", label: "Train Flow", color: "#34d399" },
    ];

    const lossDatasets = [];
    const last80Vals = [];
    for (const s of seriesDefs) {
      const rawVals = trainM.map((m) => m[s.key]);
      const smoothVals = emaSmooth(rawVals, smooth);
      const plottedVals = smooth > 0 ? smoothVals : rawVals;
      const isHidden = state.hiddenSeries.has(s.label);
      if (!isHidden && plottedVals.length) {
        const startIdx = Math.floor(plottedVals.length * 0.2);
        for (let i = startIdx; i < plottedVals.length; i++) {
          const v = plottedVals[i];
          if (v !== null && v !== undefined && !Number.isNaN(v)) last80Vals.push(Number(v));
        }
      }
      if (smooth > 0 && showRaw) {
        lossDatasets.push({
          label: `${s.label} (raw)`,
          data: trainM.map((m, i) => ({ x: m.step, y: rawVals[i] })),
          borderColor: s.color + "38",
          borderWidth: 1,
          tension: 0.1,
          pointRadius: 0,
          hidden: isHidden,
        });
      }
      lossDatasets.push({
        label: s.label,
        data: trainM.map((m, i) => ({ x: m.step, y: plottedVals[i] })),
        borderColor: s.color,
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0,
        hidden: isHidden,
      });
    }

    if (valM.length) {
      const valHidden = state.hiddenSeries.has("Val Total");
      if (!valHidden) {
        const vStart = Math.floor(valM.length * 0.2);
        for (let i = vStart; i < valM.length; i++) {
          const v = valM[i].loss_total;
          if (v !== null && v !== undefined && !Number.isNaN(v)) last80Vals.push(Number(v));
        }
      }
      lossDatasets.push({
        label: "Val Total",
        data: valM.map((v) => ({ x: v.step, y: v.loss_total })),
        borderColor: "#f59e0b",
        backgroundColor: "#f59e0b",
        borderWidth: 2.2,
        pointRadius: 4,
        tension: 0.15,
        hidden: valHidden,
      });
    }

    let yMax;
    if (yMaxStr === "auto80") {
      if (last80Vals.length) {
        yMax = Number((Math.max(...last80Vals) * 1.2).toFixed(3));
      }
    } else if (yMaxStr !== "auto") {
      yMax = Number(yMaxStr);
    }

    makeOrUpdateChart("losses", "chart-losses", {
      type: "line",
      data: { datasets: lossDatasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        parsing: false,
        interaction: { mode: "nearest", axis: "x", intersect: false },
        plugins: {
          legend: {
            labels: {
              color: "#cbd5e1",
              filter: (item) => !item.text.endsWith("(raw)"),
            },
            onClick: (e, legendItem, legend) => {
              const label = legendItem.text;
              if (state.hiddenSeries.has(label)) state.hiddenSeries.delete(label);
              else state.hiddenSeries.add(label);
              renderRunCharts(state.lastMetrics, state.lastTelemetry);
            },
          },
        },
        scales: {
          x: { type: "linear", title: { display: true, text: "Step", color: "#8fa3bf" }, ticks: { color: "#8fa3bf" } },
          y: { type: yScaleType, max: yMax, ticks: { color: "#8fa3bf" } },
        },
      },
    });

    makeOrUpdateChart("quality", "chart-quality", {
      type: "line",
      data: {
        labels: valM.map((m) => `ep${m.epoch}`),
        datasets: [
          { label: "Held-Out MCD (dB ↓)", data: valM.map((m) => m.mcd_db), borderColor: "#f43f5e", yAxisID: "y", tension: 0.2 },
          { label: "Real-Time Factor (RTF ↓)", data: valM.map((m) => m.rtf), borderColor: "#22c55e", yAxisID: "y1", tension: 0.2 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: {
          x: { ticks: { color: "#8fa3bf" } },
          y: { position: "left", ticks: { color: "#f43f5e" } },
          y1: { position: "right", grid: { drawOnChartArea: false }, ticks: { color: "#22c55e" } },
        },
      },
    });

    makeOrUpdateChart("telemetry", "chart-telemetry", {
      type: "line",
      data: {
        labels: telM.map((t) => new Date(t.ts * 1000).toLocaleTimeString()),
        datasets: [
          { label: "GPU %", data: telM.map((t) => t.gpu_util), borderColor: "#38bdf8", tension: 0.2, pointRadius: 0 },
          { label: "CPU %", data: telM.map((t) => t.cpu_util), borderColor: "#a78bfa", tension: 0.2, pointRadius: 0 },
          { label: "GPU Temp °C", data: telM.map((t) => t.gpu_temp_c), borderColor: "#f59e0b", tension: 0.2, pointRadius: 0 },
          { label: "VRAM (GB ×10)", data: telM.map((t) => Number(((t.gpu_mem_used_mb || 0) / 102.4).toFixed(1))), borderColor: "#22c55e", tension: 0.2, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: { x: { ticks: { color: "#8fa3bf" } }, y: { min: 0, max: 100, ticks: { color: "#8fa3bf" } } },
      },
    });
  }

  $("sel-run-view").addEventListener("change", (e) => {
    state.selectedRunId = e.target.value;
    renderRunsHistoryTable();
    loadRunDetails(state.selectedRunId);
  });

  $("btn-runs-refresh").addEventListener("click", async () => {
    await refreshRunsList(state.selectedRunId);
    toast("Refreshed saved runs.");
  });

  $("btn-runs-clear-all").addEventListener("click", async () => {
    if (!confirm("Delete ALL non-running old runs, their checkpoints, logs, and previews?")) return;
    try {
      const res = await api("/api/runs", { method: "DELETE" });
      state.compareIds.clear();
      toast(`Cleared ${res.deleted_count} old run(s).`);
      await refreshRunsList();
      await refreshPreviews();
    } catch (err) {
      toast(`Clear failed: ${err.message}`);
    }
  });

  $("run-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const payload = {
        name: $("run-name").value.trim() || undefined,
        architecture: $("run-arch").value,
        model_size: $("run-model-size")?.value || "medium",
        mode: $("run-mode").value,
        precision: $("run-precision").value,
        batch_size: Number($("run-batch").value),
        grad_accum_steps: Number($("run-accum").value),
        learning_rate: Number($("run-lr").value),
        max_epochs: Number($("run-epochs").value),
        val_check_interval_epochs: Number($("run-val-int").value),
        checkpoint_every_epochs: Number($("run-val-int").value),
        seed: Number($("run-seed").value),
        warm_start_checkpoint: $("run-warm").value.trim() || null,
        notes: $("run-notes").value.trim(),
      };
      const run = await api("/api/runs", { method: "POST", body: JSON.stringify(payload) });
      toast(`Started run ${run.name}`);
      await refreshRunsList(run.id);
    } catch (err) {
      toast(`Start failed: ${err.message}`);
    }
  });

  $("btn-run-pause").addEventListener("click", async () => {
    if (!state.selectedRunId) return;
    try {
      await api(`/api/runs/${state.selectedRunId}/pause`, { method: "POST" });
      toast("Pausing run & saving checkpoint...");
    } catch (err) {
      toast(err.message);
    }
  });

  $("btn-run-resume").addEventListener("click", async () => {
    if (!state.selectedRunId) return;
    try {
      await api(`/api/runs/${state.selectedRunId}/resume`, { method: "POST" });
      toast("Resumed run from latest checkpoint.");
      await loadRunDetails(state.selectedRunId);
    } catch (err) {
      toast(err.message);
    }
  });

  $("btn-run-stop").addEventListener("click", async () => {
    if (!state.selectedRunId) return;
    try {
      await api(`/api/runs/${state.selectedRunId}/stop`, { method: "POST" });
      toast("Stopped run.");
      await loadRunDetails(state.selectedRunId);
    } catch (err) {
      toast(err.message);
    }
  });

  $("btn-set-val-every").addEventListener("click", async () => {
    if (!state.selectedRunId) return toast("Select a run first.");
    const n = Math.max(1, Number($("rc-val-every").value || 5));
    try {
      await api(`/api/runs/${state.selectedRunId}`, {
        method: "PATCH",
        body: JSON.stringify({ val_check_interval_epochs: n }),
      });
      toast(`Validation & checkpoint interval updated to every ${n} epoch(s).`);
    } catch (err) {
      toast(`Update failed: ${err.message}`);
    }
  });

  // Live Chart Interactive Toolbar listeners
  ["ct-smooth", "ct-show-raw", "ct-yscale", "ct-ymax", "ct-maxpts"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => {
      if (id === "ct-smooth") $("ct-smooth-val").textContent = Number(el.value).toFixed(2);
      renderRunCharts(state.lastMetrics, state.lastTelemetry);
    });
    el.addEventListener("change", () => renderRunCharts(state.lastMetrics, state.lastTelemetry));
  });

  // ---- Macedonian Quality Tester Tab ----
  async function refreshPreviews() {
    const [data, valData] = await Promise.all([
      api("/api/tester/previews"),
      api("/api/dataset/clips?status=approved&split=val&limit=40"),
    ]);
    state.valClips = valData.items || [];
    const valSel = $("tester-val-clip");
    if (valSel) {
      const prevValClip = valSel.value;
      valSel.innerHTML = state.valClips.length
        ? state.valClips.map((c) => `<option value="${c.id}">${c.id} (${c.duration_sec}s) — ${c.text.slice(0, 62)}</option>`).join("")
        : `<option value="">No held-out val clips yet</option>`;
      if (prevValClip && state.valClips.some((c) => c.id === prevValClip)) valSel.value = prevValClip;
    }
    const ckptSel = $("tester-ckpt");
    const prevVal = ckptSel.value;
    ckptSel.innerHTML = `<option value="">Ad-hoc / Latest Calibration</option>`;
    (data.checkpoints || []).forEach((c) => {
      const opt = document.createElement("option");
      opt.value = `${c.run_id}|${c.id}`;
      opt.textContent = `${c.id} (ep ${c.epoch}${c.is_best ? " ★BEST" : ""}${c.mcd_db ? ` · MCD ${c.mcd_db}dB` : ""})`;
      ckptSel.appendChild(opt);
    });
    if (prevVal) ckptSel.value = prevVal;
    await refreshCheckpointSpeakers();

    const tbody = $("previews-tbody");
    tbody.innerHTML = "";
    (data.previews || []).forEach((p) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><span class="pill info">${p.kind}</span></td>
        <td><code>${p.checkpoint_id || "ad-hoc"}</code></td>
        <td>${p.rtf ?? "—"}</td>
        <td>${p.mcd_db ?? "—"}</td>
        <td>${p.text.slice(0, 58)}${p.text.length > 58 ? "…" : ""}</td>
        <td><button class="btn sm" data-play="${p.id}" data-tip="Play this synthesized Macedonian audio clip and display its waveform and spectrogram.">Play</button></td>
      `;
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll("[data-play]").forEach((btn) => {
      btn.addEventListener("click", () => playPreview(btn.dataset.play, data.previews));
    });
  }

  async function playPreview(previewId, list) {
    const p = (list || []).find((x) => x.id === previewId);
    $("tester-audio").src = `/api/tester/previews/${previewId}/audio?t=${Date.now()}`;
    $("tester-audio").play().catch(() => {});
    if (p) {
      $("tester-metrics").textContent = `RTF: ${p.rtf} | Duration: ${p.duration_sec}s | MCD: ${p.mcd_db ?? "—"} dB`;
      const refBox = $("tester-ref-box");
      if (p.ref_clip_id && refBox) {
        refBox.classList.remove("hidden");
        $("tester-ref-id").textContent = p.ref_clip_id;
        $("tester-ref-audio").src = `/api/dataset/clips/${p.ref_clip_id}/audio?t=${Date.now()}`;
      } else if (refBox) {
        refBox.classList.add("hidden");
      }
    }
    try {
      const viz = await api(`/api/tester/previews/${previewId}/visuals`);
      drawWaveform($("tester-wave"), viz.waveform_min, viz.waveform_max);
      drawSpectrogram($("tester-spec"), viz.spectrogram);
    } catch {}
  }

  async function refreshCheckpointSpeakers() {
    const spkSel = $("tester-speaker");
    if (!spkSel) return;
    const prevSpk = spkSel.value;
    const [, ckptId] = ($("tester-ckpt").value || "|").split("|");
    if (!ckptId) {
      spkSel.innerHTML = `<option value="">Default Voice</option>`;
      return;
    }
    try {
      const res = await api(`/api/tester/checkpoint-speakers/${encodeURIComponent(ckptId)}`);
      const details = res.speaker_details || (res.speakers || ["spk_0"]).map((s) => ({ speaker: s, count: null }));
      const synthetic = details.filter((d) => d.speaker.startsWith("__"));
      const trained = details.filter((d) => !d.speaker.startsWith("__"));
      const optHtml = (d) => {
        const label = d.label
          ? d.label
          : d.count !== null && d.count !== undefined
          ? `${d.speaker} (${d.count})`
          : d.speaker;
        return `<option value="${d.speaker}">${label}</option>`;
      };
      let html = "";
      if (synthetic.length) {
        html += `<optgroup label="Synthetic Generic &amp; NPC Voices">${synthetic.map(optHtml).join("")}</optgroup>`;
      }
      if (trained.length) {
        html += `<optgroup label="Trained Dataset Voices (by samples)">${trained.map(optHtml).join("")}</optgroup>`;
      }
      spkSel.innerHTML = html || `<option value="">Default Voice</option>`;
      if (prevSpk && details.some((d) => d.speaker === prevSpk)) {
        spkSel.value = prevSpk;
      }
    } catch {
      spkSel.innerHTML = `<option value="">Default Voice</option>`;
    }
  }

  $("tester-ckpt").addEventListener("change", refreshCheckpointSpeakers);

  function getTesterParams() {
    return {
      temperature: Number($("tester-temp")?.value ?? 0.5),
      cfg_scale: Number($("tester-cfg")?.value ?? 1.5),
      n_steps: Number($("tester-steps")?.value ?? 24),
      length_scale: Number($("tester-len")?.value ?? 1.0),
    };
  }

  [
    ["tester-temp", "t-temp-v", 2],
    ["tester-cfg", "t-cfg-v", 2],
    ["tester-steps", "t-steps-v", 0],
    ["tester-len", "t-len-v", 2],
  ].forEach(([id, lblId, dec]) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("input", () => {
      $(lblId).textContent = Number(el.value).toFixed(dec);
    });
  });

  $("btn-synthesize").addEventListener("click", async () => {
    const text = $("tester-text").value.trim();
    if (!text) return toast("Enter Macedonian text first.");
    const [runId, ckptId] = ($("tester-ckpt").value || "|").split("|");
    const speaker = $("tester-speaker")?.value || null;
    try {
      const p = await api("/api/tester/synthesize", {
        method: "POST",
        body: JSON.stringify({
          text,
          run_id: runId || null,
          checkpoint_id: ckptId || null,
          speaker,
          kind: speaker ? `custom_${speaker}` : "custom",
          ...getTesterParams(),
        }),
      });
      await refreshPreviews();
      await playPreview(p.id, [p]);
      toast(`Synthesized in RTF=${p.rtf}`);
    } catch (err) {
      toast(`Error: ${err.message}`);
    }
  });

  $("btn-val-batch").addEventListener("click", async () => {
    if (!state.valClips.length) {
      return toast("No held-out val clips yet. Process an episode first.");
    }
    const chosenId = $("tester-val-clip")?.value;
    const c = state.valClips.find((x) => x.id === chosenId) || state.valClips[0];
    $("tester-text").value = c.text;
    const [runId, ckptId] = ($("tester-ckpt").value || "|").split("|");
    const speaker = $("tester-speaker")?.value || c.speaker || null;
    const p = await api("/api/tester/synthesize", {
      method: "POST",
      body: JSON.stringify({
        text: c.text,
        run_id: runId || null,
        checkpoint_id: ckptId || null,
        speaker,
        kind: "held_out_val",
        ref_clip_id: c.id,
        ...getTesterParams(),
      }),
    });
    await refreshPreviews();
    await playPreview(p.id, [p]);
    toast(`Synthesized held-out clip ${c.id} — Ground-Truth A/B player loaded!`);
  });

  // ---- Experiment Compare Tab ----
  async function refreshCompare() {
    const data = await api("/api/runs");
    const tbody = $("compare-tbody");
    tbody.innerHTML = "";
    data.runs.forEach((r) => {
      if (state.compareIds.size < 3) state.compareIds.add(r.id);
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><input type="checkbox" data-cmp="${r.id}" data-tip="Toggle to overlay this experiment's held-out validation loss curve in the chart below." ${state.compareIds.has(r.id) ? "checked" : ""} /></td>
        <td><strong>${r.name}</strong></td>
        <td>${r.architecture} / ${r.mode}</td>
        <td><span class="pill ${r.status}">${r.status}</span></td>
        <td>${r.current_epoch}/${r.max_epochs}</td>
        <td>${r.best_val_loss !== null && r.best_val_loss !== undefined ? Number(r.best_val_loss).toFixed(4) : "—"}</td>
        <td>${fmtTime(r.elapsed_sec)}</td>
        <td><code>${r.git_commit || "—"}</code></td>
        <td>${r.notes || ""}</td>
      `;
      tbody.appendChild(tr);
    });
    tbody.querySelectorAll("[data-cmp]").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.compareIds.add(cb.dataset.cmp);
        else state.compareIds.delete(cb.dataset.cmp);
        renderCompareChart();
      });
    });
    await renderCompareChart();
  }

  async function renderCompareChart() {
    const palette = ["#38bdf8", "#f59e0b", "#22c55e", "#f43f5e", "#a78bfa", "#ec4899"];
    const datasets = [];
    let maxEpochs = 0;
    let idx = 0;
    for (const runId of state.compareIds) {
      try {
        const d = await api(`/api/runs/${runId}`);
        const vals = (d.metrics || []).filter((m) => m.split === "val");
        if (!vals.length) continue;
        maxEpochs = Math.max(maxEpochs, ...vals.map((v) => v.epoch));
        datasets.push({
          label: d.run.name,
          data: vals.map((v) => ({ x: v.epoch, y: v.loss_total })),
          borderColor: palette[idx % palette.length],
          tension: 0.2,
        });
        idx++;
      } catch {}
    }
    makeOrUpdateChart("compare", "chart-compare", {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        parsing: false,
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: {
          x: { type: "linear", title: { display: true, text: "Epoch", color: "#8fa3bf" }, ticks: { color: "#8fa3bf" } },
          y: { title: { display: true, text: "Val Loss", color: "#8fa3bf" }, ticks: { color: "#8fa3bf" } },
        },
      },
    });
  }
  $("btn-refresh-compare").addEventListener("click", refreshCompare);

  // ---- WebSocket Live Stream ----
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
    let refreshThrottle = 0;

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "system_telemetry") {
        updateTelemetryUI(msg);
      } else if (msg.type === "job_progress") {
        renderGlobalProgress(msg);
        if (msg.stage === "done" || msg.stage === "error") {
          refreshDataset();
        }
      } else if (msg.type === "dataset_progress") {
        renderGlobalProgress(msg);
        const banner = $("dataset-progress");
        banner.classList.remove("hidden");
        banner.textContent = `[${(msg.stage || "JOB").toUpperCase()} ${Math.round(msg.pct || 0)}%] ${msg.detail || ""}`;
        if (msg.stage === "done" || msg.stage === "error") {
          refreshDataset();
          setTimeout(() => banner.classList.add("hidden"), 6000);
        }
      } else if (msg.type === "spss_log") {
        const el = $("spss-logs");
        if (el) {
          el.textContent += (el.textContent ? "\n" : "") + msg.line;
          el.scrollTop = el.scrollHeight;
        }
      } else if (msg.type === "spss_update") {
        refreshParametric();
      } else if (msg.type === "maika_log") {
        const el = $("mk2-logs");
        if (el) {
          el.textContent += (el.textContent ? "\n" : "") + msg.line;
          el.scrollTop = el.scrollHeight;
        }
      } else if (msg.type === "maika_update") {
        refreshMaika();
      } else if (msg.type === "run_log" && msg.run_id === state.selectedRunId) {
        const logEl = $("run-logs");
        logEl.textContent += (logEl.textContent ? "\n" : "") + msg.line;
        logEl.scrollTop = logEl.scrollHeight;
      } else if (msg.type === "run_metric" || msg.type === "run_status") {
        const now = Date.now();
        if (msg.run_id === state.selectedRunId && (msg.type === "run_status" || now - refreshThrottle > 1200)) {
          refreshThrottle = now;
          loadRunDetails(state.selectedRunId);
        }
        if (msg.type === "run_status") {
          refreshRunsList(state.selectedRunId);
          refreshPreviews();
        }
      }
    };
    ws.onclose = () => setTimeout(connectWS, 2000);
  }

  // ---- RHVoice / WORLD Parametric SPSS Lab ----
  async function refreshParametric() {
    try {
      const d = await api("/api/parametric/summary");
      $("spss-m-hrs").textContent = `${((d.pool_male?.duration_sec || 0) / 3600).toFixed(2)} h`;
      $("spss-m-cnt").textContent = `${d.pool_male?.clips || 0} clips`;
      $("spss-f-hrs").textContent = `${((d.pool_female?.duration_sec || 0) / 3600).toFixed(2)} h`;
      $("spss-f-cnt").textContent = `${d.pool_female?.clips || 0} clips`;
      $("spss-voice-cnt").textContent = String((d.voices || []).length);

      const sel = $("spss-voice-sel");
      const prev = sel.value;
      sel.innerHTML = (d.voices || []).length
        ? d.voices.map((v) => `<option value="${v.id}">${v.id} (${v.size_mb} MB · ep ${v.epochs || "?"})</option>`).join("")
        : `<option value="">No parametric voices trained yet</option>`;
      if (prev && (d.voices || []).some((v) => v.id === prev)) sel.value = prev;

      const tbody = $("spss-voices-tbody");
      tbody.innerHTML = (d.voices || []).length
        ? d.voices
            .map(
              (v) =>
                `<tr><td><code>${v.filename}</code></td><td><strong>${v.size_mb} MB</strong></td><td>${v.epochs ?? "—"}</td><td>${v.clips_used ?? "—"}</td><td>${v.val_loss ?? "—"}</td></tr>`
            )
            .join("")
        : `<tr><td colspan="5" class="muted">Click Train Generic Male or Generic Female on the left to build your first ~2.5 MB voice.</td></tr>`;

      const logEl = $("spss-logs");
      if (logEl && d.logs) {
        logEl.textContent = d.logs.join("\n");
        logEl.scrollTop = logEl.scrollHeight;
      }

      const hist = d.history || [];
      makeOrUpdateChart("spssLoss", "chart-spss-loss", {
        type: "line",
        data: {
          labels: hist.map((h) => `ep${h.epoch}`),
          datasets: [
            { label: "SPSS Train", data: hist.map((h) => h.train_loss), borderColor: "#38bdf8", tension: 0.2, pointRadius: 0 },
            { label: "SPSS Val", data: hist.map((h) => h.val_loss), borderColor: "#f59e0b", tension: 0.2, pointRadius: 2 },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: { x: { ticks: { color: "#8fa3bf" } }, y: { ticks: { color: "#8fa3bf" } } },
        },
      });
    } catch {}
  }

  async function startParametricTrain(gender) {
    try {
      const f0Val = $("spss-f0").value.trim();
      await api("/api/parametric/train", {
        method: "POST",
        body: JSON.stringify({
          gender,
          max_epochs: Number($("spss-epochs").value || 50),
          batch_size: Number($("spss-batch").value || 24),
          max_clips: Number($("spss-maxclips").value || 4000),
          target_f0_hz: f0Val ? Number(f0Val) : null,
        }),
      });
      toast(`Started Generic ${gender} WORLD SPSS training — watch the top progress dock!`);
    } catch (err) {
      toast(`SPSS start failed: ${err.message}`);
    }
  }

  $("btn-spss-train-m")?.addEventListener("click", () => startParametricTrain("male"));
  $("btn-spss-train-f")?.addEventListener("click", () => startParametricTrain("female"));
  $("btn-spss-stop")?.addEventListener("click", async () => {
    await api("/api/parametric/stop", { method: "POST" });
    toast("Stopping parametric training...");
  });
  $("btn-spss-refresh")?.addEventListener("click", refreshParametric);

  [
    ["spss-pitch", "sp-pitch-v"],
    ["spss-speed", "sp-speed-v"],
    ["spss-breath", "sp-breath-v"],
  ].forEach(([id, lbl]) => {
    $(id)?.addEventListener("input", () => {
      $(lbl).textContent = Number($(id).value).toFixed(2);
    });
  });

  $("btn-spss-synth")?.addEventListener("click", async () => {
    const voiceId = $("spss-voice-sel").value;
    const text = $("spss-text").value.trim();
    if (!voiceId) return toast("Train a Generic Male or Generic Female voice first.");
    if (!text) return toast("Enter Macedonian text first.");
    try {
      const res = await api("/api/parametric/synthesize", {
        method: "POST",
        body: JSON.stringify({
          voice_id: voiceId,
          text,
          pitch_shift: Number($("spss-pitch").value || 1.0),
          speed: Number($("spss-speed").value || 1.0),
          breathiness: Number($("spss-breath").value || 1.0),
        }),
      });
      $("spss-audio").src = `${res.wav_url}?t=${Date.now()}`;
      $("spss-audio").play().catch(() => {});
      $("spss-metrics").textContent = `CPU RTF: ${res.rtf} (0 MB GPU VRAM) | Size: ${res.model_size_mb} MB | Duration: ${res.duration_sec}s`;
    } catch (err) {
      toast(`Synthesis failed: ${err.message}`);
    }
  });

  // ---- MAIKA v2 Single-Pass CPU Neural TTS Lab ----
  let _mk2BatchAutoSet = false;
  async function refreshMaikaSpeakers(modelId) {
    const spkSel = $("mk2-spk-sel");
    if (!spkSel) return;
    if (!modelId) {
      spkSel.innerHTML = `<option value="">Train a MAIKA v2 model first</option>`;
      return;
    }
    try {
      const prev = spkSel.value;
      const d = await api(`/api/maika/models/${encodeURIComponent(modelId)}/speakers`);
      const list = d.speakers || [];
      const synth = list.filter((x) => x.label);
      const real = list.filter((x) => !x.label);
      let html = "";
      if (synth.length) {
        html += `<optgroup label="Generic &amp; NPC Voices">${synth
          .map((x) => `<option value="${x.speaker}">${x.label}</option>`)
          .join("")}</optgroup>`;
      }
      if (real.length) {
        html += `<optgroup label="Trained Speakers (by clips)">${real
          .map((x) => `<option value="${x.speaker}">${x.speaker} (${x.count})</option>`)
          .join("")}</optgroup>`;
      }
      spkSel.innerHTML = html || `<option value="">Default speaker</option>`;
      if (prev && list.some((x) => x.speaker === prev)) {
        spkSel.value = prev;
      }
    } catch {}
  }

  async function refreshMaika() {
    try {
      const d = await api("/api/maika/summary");
      const ds = d.dataset || {};
      if (!_mk2BatchAutoSet && d.hardware?.recommended_batch_size && $("mk2-batch")) {
        $("mk2-batch").value = String(d.hardware.recommended_batch_size);
        _mk2BatchAutoSet = true;
      }
      $("mk2-hrs").textContent = `${((ds.duration_sec || 0) / 3600).toFixed(2)} h`;
      $("mk2-cnt").textContent = `${ds.clips || 0} clips`;
      $("mk2-spks").textContent = String(ds.num_speakers || 0);
      $("mk2-mf-cnt").textContent = `${ds.male_clips || 0} M · ${ds.female_clips || 0} F clips`;
      $("mk2-ckpt-cnt").textContent = String((d.models || []).length);

      const sel = $("mk2-ckpt-sel");
      const prev = sel.value;
      sel.innerHTML = (d.models || []).length
        ? d.models
            .map((m) => `<option value="${m.id}">${m.id} (${m.size_mb} MB · ep ${m.epochs ?? "?"} · val ${m.val_loss ?? "—"})</option>`)
            .join("")
        : `<option value="">No MAIKA v2 checkpoints yet</option>`;
      if (prev && (d.models || []).some((m) => m.id === prev)) {
        sel.value = prev;
      }
      if (sel.value) {
        await refreshMaikaSpeakers(sel.value);
      } else {
        await refreshMaikaSpeakers("");
      }

      const tbody = $("mk2-models-tbody");
      tbody.innerHTML = (d.models || []).length
        ? d.models
            .map(
              (m) =>
                `<tr><td><code>${m.filename}</code></td><td><strong>${m.size_mb} MB</strong></td><td>${m.epochs ?? "—"}</td><td>${m.val_loss ?? "—"}</td><td>${
                  m.onnx_filename
                    ? `<a href="/api/maika/onnx/${encodeURIComponent(m.onnx_filename)}" class="btn sm" style="padding:2px 6px">ONNX</a>`
                    : "—"
                }</td></tr>`
            )
            .join("")
        : `<tr><td colspan="5" class="muted">Click Start MAIKA v2 Training on the left to build your first CPU neural model.</td></tr>`;

      const logEl = $("mk2-logs");
      if (logEl && d.logs) {
        logEl.textContent = d.logs.join("\n");
        logEl.scrollTop = logEl.scrollHeight;
      }

      const hist = d.history || [];
      makeOrUpdateChart("maikaLoss", "chart-mk2-loss", {
        type: "line",
        data: {
          labels: hist.map((h) => `ep${h.epoch}`),
          datasets: [
            { label: "Train", data: hist.map((h) => h.train_loss), borderColor: "#38bdf8", tension: 0.2, pointRadius: 0 },
            { label: "Val (EMA)", data: hist.map((h) => h.val_loss), borderColor: "#f59e0b", tension: 0.2, pointRadius: 2 },
            { label: "Dur", data: hist.map((h) => h.dur_loss), borderColor: "#a78bfa", tension: 0.2, pointRadius: 0, hidden: true },
            { label: "Pitch", data: hist.map((h) => h.pitch_loss), borderColor: "#34d399", tension: 0.2, pointRadius: 0, hidden: true },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: { x: { ticks: { color: "#8fa3bf" } }, y: { ticks: { color: "#8fa3bf" } } },
        },
      });
    } catch {}
  }

  $("mk2-ckpt-sel")?.addEventListener("change", () => refreshMaikaSpeakers($("mk2-ckpt-sel").value));
  $("btn-mk2-refresh")?.addEventListener("click", refreshMaika);

  $("btn-mk2-train")?.addEventListener("click", async () => {
    try {
      await api("/api/maika/train", {
        method: "POST",
        body: JSON.stringify({
          run_name: $("mk2-name").value.trim() || null,
          speaker_filter: $("mk2-filter").value || "all",
          max_epochs: Number($("mk2-epochs").value || 80),
          batch_size: Number($("mk2-batch").value || 24),
          learning_rate: Number($("mk2-lr").value || 0.0005),
          save_every_epochs: Number($("mk2-save-every").value || 10),
        }),
      });
      toast("Started MAIKA v2 training — watch the top progress dock!");
    } catch (err) {
      toast(`MAIKA v2 start failed: ${err.message}`);
    }
  });

  $("btn-mk2-stop")?.addEventListener("click", async () => {
    await api("/api/maika/stop", { method: "POST" });
    toast("Stopping MAIKA v2 training...");
  });

  [
    ["mk2-speed", "mk2-speed-v", "×", 2],
    ["mk2-pitch", "mk2-pitch-v", " st", 1],
    ["mk2-intonation", "mk2-int-v", "×", 2],
    ["mk2-energy", "mk2-eng-v", "×", 2],
  ].forEach(([id, lbl, suf, dec]) => {
    $(id)?.addEventListener("input", () => {
      $(lbl).textContent = `${Number($(id).value).toFixed(dec)}${suf}`;
    });
  });

  $("btn-mk2-synth")?.addEventListener("click", async () => {
    const modelId = $("mk2-ckpt-sel").value;
    const text = $("mk2-text").value.trim();
    const speaker = $("mk2-spk-sel").value || null;
    if (!modelId) return toast("Train a MAIKA v2 model first.");
    if (!text) return toast("Enter Macedonian text first.");
    try {
      const res = await api("/api/maika/synthesize", {
        method: "POST",
        body: JSON.stringify({
          model_id: modelId,
          text,
          speaker,
          speed: Number($("mk2-speed").value || 1.0),
          pitch_semitones: Number($("mk2-pitch").value || 0.0),
          intonation_scale: Number($("mk2-intonation").value || 1.0),
          energy_scale: Number($("mk2-energy").value || 1.0),
        }),
      });
      $("mk2-audio").src = `${res.wav_url}?t=${Date.now()}`;
      $("mk2-audio").play().catch(() => {});
      $("mk2-metrics").textContent = `CPU RTF: ${res.rtf} (0 MB GPU VRAM) | Size: ${res.model_size_mb} MB | Duration: ${res.duration_sec}s`;
    } catch (err) {
      toast(`MAIKA v2 synthesis failed: ${err.message}`);
    }
  });

  $("btn-mk2-onnx")?.addEventListener("click", async () => {
    const modelId = $("mk2-ckpt-sel").value;
    if (!modelId) return toast("Select a MAIKA v2 checkpoint first.");
    try {
      toast("Exporting ONNX model + speaker JSON...");
      const res = await api("/api/maika/export_onnx", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      toast(`Exported ${res.onnx_filename} (${res.size_mb} MB)!`);
      refreshMaika();
    } catch (err) {
      toast(`ONNX export failed: ${err.message}`);
    }
  });

  // ---- Boot ----
  async function init() {
    const sys = await api("/api/system");
    updateTelemetryUI({ ...sys.telemetry, active_run_id: sys.active_run_id });
    if (sys.progress && sys.progress.stage && sys.progress.stage !== "idle") {
      renderGlobalProgress(sys.progress);
    }
    $("git-badge").textContent = `git: ${sys.git.git_commit}${sys.git.git_dirty ? "*" : ""}`;
    const mkflowInfo = sys.runners?.mkflow;
    const piperInfo = sys.runners?.piper;
    $("runner-env-badge").textContent = mkflowInfo?.ready
      ? `GPU Ready: ${mkflowInfo.message}`
      : piperInfo?.ready
      ? "Piper GPU Ready (CUDA)"
      : "Calibration Ready · Install PyTorch CUDA + Vocos";

    const presetSel = $("tester-presets");
    presetSel.innerHTML = "";
    (sys.test_sentences_mk || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      presetSel.appendChild(opt);
    });
    if (sys.test_sentences_mk?.length) {
      $("tester-text").value = sys.test_sentences_mk[0];
    }
    presetSel.addEventListener("change", () => {
      $("tester-text").value = presetSel.value;
    });

    await Promise.all([refreshDataset(), refreshRunsList(), refreshPreviews()]);
    connectWS();
  }

  // ---- Interactive Scientific Tooltip Engine ----
  (function initTooltips() {
    const tipEl = $("mk-tooltip");
    if (!tipEl) return;
    let activeTarget = null;

    function positionTip(e) {
      const pad = 14;
      const rect = tipEl.getBoundingClientRect();
      let x = e.clientX + pad;
      let y = e.clientY + pad;
      if (x + rect.width > window.innerWidth - 10) {
        x = Math.max(10, e.clientX - rect.width - pad);
      }
      if (y + rect.height > window.innerHeight - 10) {
        y = Math.max(10, e.clientY - rect.height - pad);
      }
      tipEl.style.left = `${x}px`;
      tipEl.style.top = `${y}px`;
    }

    document.addEventListener("mouseover", (e) => {
      const target = e.target.closest("[data-tip]");
      if (!target) return;
      const text = target.getAttribute("data-tip");
      if (!text) return;
      activeTarget = target;
      tipEl.textContent = text;
      tipEl.classList.remove("hidden");
      positionTip(e);
    });

    document.addEventListener("mousemove", (e) => {
      if (!activeTarget || tipEl.classList.contains("hidden")) return;
      positionTip(e);
    });

    document.addEventListener("mouseout", (e) => {
      if (!activeTarget) return;
      const related = e.relatedTarget ? e.relatedTarget.closest("[data-tip]") : null;
      if (related === activeTarget) return;
      if (related && related.getAttribute("data-tip")) {
        activeTarget = related;
        tipEl.textContent = related.getAttribute("data-tip");
        positionTip(e);
      } else {
        activeTarget = null;
        tipEl.classList.add("hidden");
      }
    });

    document.addEventListener("scroll", () => {
      activeTarget = null;
      tipEl.classList.add("hidden");
    }, true);
  })();

  init().catch((err) => toast(`Init error: ${err.message}`, 6000));
})();
