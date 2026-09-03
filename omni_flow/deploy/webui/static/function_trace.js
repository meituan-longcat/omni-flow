export function installFunctionTrace({ $, escapeHtml, switchTabExtras, captureUrl }) {
  const state = {
    traces: [], data: null, traceId: "", viewStart: 0, viewEnd: 1,
    hitboxes: [], rows: new Map(), collapsed: new Set(), selected: null, hovered: null,
    dragging: null, renderQueued: false, pendingCaptureId: "",
  };
  const captureInput = $("ft-capture-next");
  const canvas = $("ft-canvas");
  const viewer = $("ft-viewer");
  const labelResizer = $("ft-label-resizer");
  const ctx = canvas.getContext("2d");
  let labelWidth = 225;
  const rulerHeight = 28;
  const sliceHeight = 17;
  const rowPadding = 8;
  const depthPalette = [
    { fill: "#2563eb", border: "#1d4ed8", text: "#ffffff" },
    { fill: "#0891b2", border: "#0e7490", text: "#ffffff" },
    { fill: "#b45309", border: "#92400e", text: "#ffffff" },
    { fill: "#7c3aed", border: "#6d28d9", text: "#ffffff" },
    { fill: "#e11d48", border: "#be123c", text: "#ffffff" },
    { fill: "#16a34a", border: "#15803d", text: "#ffffff" },
    { fill: "#ea580c", border: "#c2410c", text: "#ffffff" },
    { fill: "#4f46e5", border: "#4338ca", text: "#ffffff" },
  ];
  const uiFont = "Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif";
  const monoFont = "ui-monospace, SFMono-Regular, Consolas, monospace";
  const number = (value, fallback = 0) => Number.isFinite(Number(value)) ? Number(value) : fallback;
  const formatDuration = (us) => us >= 1e6 ? `${(us / 1e6).toFixed(3)}s` : us >= 1e3 ? `${(us / 1e3).toFixed(3)}ms` : `${us.toFixed(1)}µs`;
  const formatBytes = (value) => value >= 1e6 ? `${(value / 1e6).toFixed(1)} MB` : value >= 1e3 ? `${(value / 1e3).toFixed(1)} KB` : `${value} B`;

  function colorForDepth(level) {
    const depth = Math.max(0, Number(level) || 0);
    return depthPalette[depth % depthPalette.length];
  }

  function roundedRectPath(context, x, y, width, height, radius = 4) {
    const r = Math.max(0, Math.min(radius, width / 2, height / 2));
    context.beginPath();
    context.moveTo(x + r, y);
    context.arcTo(x + width, y, x + width, y + height, r);
    context.arcTo(x + width, y + height, x, y + height, r);
    context.arcTo(x, y + height, x, y, r);
    context.arcTo(x, y, x + width, y, r);
    context.closePath();
  }

  function fitCanvasText(text, maxWidth) {
    const value = String(text);
    if (ctx.measureText(value).width <= maxWidth) return value;
    let low = 0;
    let high = value.length;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (ctx.measureText(`${value.slice(0, mid)}…`).width <= maxWidth) low = mid;
      else high = mid - 1;
    }
    return `${value.slice(0, low)}…`;
  }

  function resizeCanvas(height = null) {
    const width = Math.max(700, viewer.clientWidth - 2);
    const cssHeight = height ?? Math.max(320, viewer.clientHeight - 2);
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${cssHeight}px`;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    labelResizer.style.height = `${cssHeight}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width, height: cssHeight };
  }

  function setLabelWidth(value) {
    const maxWidth = Math.max(140, Math.min(520, viewer.clientWidth - 180));
    labelWidth = Math.round(Math.max(140, Math.min(maxWidth, value)));
    labelResizer.style.left = `${labelWidth - 5}px`;
    labelResizer.setAttribute("aria-valuemax", String(maxWidth));
    labelResizer.setAttribute("aria-valuenow", String(labelWidth));
    queueRender();
  }

  function filters() {
    return {
      search: $("ft-search").value.trim().toLowerCase(),
      role: $("ft-role-filter").value,
      thread: $("ft-thread-filter").value,
      minDur: Math.max(0, number($("ft-min-duration").value) * 1000),
      flows: $("ft-show-flows").checked,
    };
  }

  function visibleTracks() {
    if (!state.data) return [];
    const filter = filters();
    return state.data.tracks.flatMap((track) => {
      if (filter.role && track.role !== filter.role) return [];
      if (filter.thread && track.key !== filter.thread) return [];
      const slices = track.slices.filter((slice) => {
        if (slice.dur < filter.minDur) return false;
        return !filter.search || `${slice.name} ${slice.args?.file || ""} ${slice.args?.function || ""}`.toLowerCase().includes(filter.search);
      });
      return slices.length || (!filter.search && !filter.minDur) ? [{ ...track, visibleSlices: slices }] : [];
    });
  }

  function xFor(ts, width) {
    return labelWidth + (ts - state.viewStart) / Math.max(1, state.viewEnd - state.viewStart) * (width - labelWidth);
  }

  function queueRender() {
    if (state.renderQueued) return;
    state.renderQueued = true;
    requestAnimationFrame(() => { state.renderQueued = false; render(); });
  }

  function render() {
    if (!state.data) {
      resizeCanvas();
      ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
      return;
    }
    const tracks = visibleTracks();
    const rowSpecs = tracks.map((track) => ({
      track,
      height: state.collapsed.has(track.key) ? 29 : Math.max(31, track.depth * sliceHeight + rowPadding * 2),
    }));
    const contentHeight = Math.max(viewer.clientHeight - 2, rulerHeight + rowSpecs.reduce((sum, row) => sum + row.height, 0));
    const { width, height } = resizeCanvas(contentHeight);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    state.hitboxes = [];
    state.rows.clear();

    // Ruler.
    ctx.fillStyle = "#f5f5f8";
    ctx.fillRect(0, 0, width, rulerHeight);
    ctx.strokeStyle = "#d8d8df";
    ctx.beginPath(); ctx.moveTo(0, rulerHeight - .5); ctx.lineTo(width, rulerHeight - .5); ctx.stroke();
    ctx.font = `500 10px ${monoFont}`;
    ctx.fillStyle = "#6a6a76";
    const span = state.viewEnd - state.viewStart;
    for (let index = 0; index <= 8; index += 1) {
      const x = labelWidth + index / 8 * (width - labelWidth);
      const ts = state.viewStart + index / 8 * span;
      ctx.strokeStyle = "#e8e8ed";
      ctx.beginPath(); ctx.moveTo(x, rulerHeight); ctx.lineTo(x, height); ctx.stroke();
      ctx.fillText(formatDuration(ts - state.data.start), x + 3, 18);
    }
    ctx.fillStyle = "#1e1e24";
    ctx.font = `650 10.5px ${uiFont}`;
    ctx.fillText("role / process / thread", 9, 18);

    let y = rulerHeight;
    for (const { track, height: rowHeight } of rowSpecs) {
      state.rows.set(track.key, { y, height: rowHeight, track });
      ctx.fillStyle = Math.floor(y / Math.max(1, rowHeight)) % 2 ? "#fafbfc" : "#ffffff";
      ctx.fillRect(0, y, width, rowHeight);
      ctx.fillStyle = "#f6f6f8";
      ctx.fillRect(0, y, labelWidth, rowHeight);
      ctx.strokeStyle = "#e2e2e7";
      ctx.beginPath(); ctx.moveTo(0, y + rowHeight - .5); ctx.lineTo(width, y + rowHeight - .5); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(labelWidth - .5, y); ctx.lineTo(labelWidth - .5, y + rowHeight); ctx.stroke();
      ctx.fillStyle = "#1a86c8";
      ctx.font = `650 10.5px ${uiFont}`;
      ctx.fillText(state.collapsed.has(track.key) ? "▶" : "▼", 8, y + 18);
      ctx.fillStyle = "#1e1e24";
      const label = `${track.role} · ${track.processName} · ${track.name}`;
      ctx.fillText(fitCanvasText(label, labelWidth - 32), 24, y + 18);
      state.hitboxes.push({ type: "label", x: 0, y, width: labelWidth, height: rowHeight, track });

      if (!state.collapsed.has(track.key)) {
        for (const slice of track.visibleSlices) {
          if (slice.ts + slice.dur < state.viewStart || slice.ts > state.viewEnd) continue;
          const left = Math.max(labelWidth, xFor(slice.ts, width));
          const right = Math.min(width, xFor(slice.ts + slice.dur, width));
          if (right < labelWidth || left > width) continue;
          const barWidth = Math.max(1, right - left);
          const top = y + rowPadding + slice.level * sliceHeight;
          const color = colorForDepth(slice.level);
          const selected = state.selected === slice;
          const hovered = state.hovered === slice;
          ctx.fillStyle = color.fill;
          ctx.globalAlpha = selected || hovered ? 1 : .9;
          if (selected || hovered) {
            ctx.shadowColor = selected ? "rgba(17,24,39,.32)" : "rgba(37,99,235,.24)";
            ctx.shadowBlur = selected ? 7 : 5;
            ctx.shadowOffsetY = 1;
          }
          roundedRectPath(ctx, left, top, barWidth, sliceHeight - 2, 4);
          ctx.fill();
          ctx.shadowColor = "transparent";
          ctx.shadowBlur = 0;
          ctx.shadowOffsetY = 0;
          ctx.globalAlpha = 1;
          ctx.strokeStyle = selected ? "#111827" : hovered ? "#ffffff" : color.border;
          ctx.lineWidth = selected ? 2 : hovered ? 1.5 : 1;
          roundedRectPath(ctx, left + .5, top + .5, Math.max(0, barWidth - 1), sliceHeight - 3, 3.5);
          ctx.stroke();
          if (barWidth > 48) {
            ctx.save(); ctx.beginPath(); ctx.rect(left + 2, top, barWidth - 4, sliceHeight); ctx.clip();
            ctx.fillStyle = "#ffffff"; ctx.font = `400 10px ${uiFont}`;
            ctx.textBaseline = "middle";
            ctx.fillText(slice.args?.function || slice.name, left + 5, top + (sliceHeight - 2) / 2 + .5);
            ctx.textBaseline = "alphabetic";
            ctx.restore();
          }
          state.hitboxes.push({ type: "slice", x: left, y: top, width: barWidth, height: sliceHeight - 2, slice });
        }
      }
      y += rowHeight;
    }

    if (filters().flows) drawFlows(width);
    if (state.selected?.ts != null) {
      const x = xFor(state.selected.ts, width);
      ctx.strokeStyle = "#c02828"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, rulerHeight); ctx.lineTo(x, height); ctx.stroke();
    }
  }

  function drawFlows(width) {
    for (const endpoints of state.data.flows) {
      const visible = endpoints.filter((endpoint) => state.rows.has(endpoint.key) && endpoint.ts >= state.viewStart && endpoint.ts <= state.viewEnd);
      if (visible.length < 2) continue;
      for (let index = 1; index < visible.length; index += 1) {
        const from = visible[index - 1];
        const to = visible[index];
        const fromRow = state.rows.get(from.key);
        const toRow = state.rows.get(to.key);
        const x1 = xFor(from.ts, width); const y1 = fromRow.y + fromRow.height / 2;
        const x2 = xFor(to.ts, width); const y2 = toRow.y + toRow.height / 2;
        ctx.strokeStyle = "#9a5baf"; ctx.lineWidth = 1; ctx.globalAlpha = .7;
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.bezierCurveTo((x1 + x2) / 2, y1, (x1 + x2) / 2, y2, x2, y2); ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.fillStyle = "#9a5baf";
        ctx.beginPath(); ctx.arc(x1, y1, 2.5, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - 6, y2 - 3); ctx.lineTo(x2 - 6, y2 + 3); ctx.closePath(); ctx.fill();
        state.hitboxes.push({ type: "flow", x: x2 - 6, y: y2 - 6, width: 12, height: 12, endpoint: to, endpoints });
      }
    }
  }

  function hitAt(event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    return [...state.hitboxes].reverse().find((hit) => x >= hit.x && x <= hit.x + hit.width && y >= hit.y && y <= hit.y + hit.height);
  }

  function showDetail(hit) {
    if (!hit) return;
    if (hit.type === "slice") {
      const slice = hit.slice;
      state.selected = slice;
      $("ft-detail").innerHTML = `<h3>Function slice</h3><dl><dt>function</dt><dd>${escapeHtml(slice.args?.function || slice.name)}</dd><dt>nesting depth</dt><dd>${slice.level}</dd><dt>duration</dt><dd>${formatDuration(slice.dur)}</dd><dt>start</dt><dd>+${formatDuration(slice.ts - state.data.start)}</dd><dt>role / process / thread</dt><dd>${escapeHtml(`${slice.role} / ${slice.pid} / ${slice.tid}`)}</dd><dt>source</dt><dd>${escapeHtml(`${slice.args?.file || "-"}:${slice.args?.line || "-"}`)}</dd><dt>category</dt><dd>${escapeHtml(slice.cat || "-")}</dd><dt>trace / graph call</dt><dd>${escapeHtml(`${slice.args?.trace_id || "-"} / ${slice.args?.gc_id || "-"}`)}</dd><dt>session</dt><dd>${escapeHtml(slice.args?.session_id || "-")}</dd></dl>`;
    } else if (hit.type === "flow") {
      state.selected = hit.endpoint;
      $("ft-detail").innerHTML = `<h3>Flow</h3><dl><dt>name</dt><dd>${escapeHtml(hit.endpoint.name)}</dd><dt>flow id</dt><dd>${escapeHtml(hit.endpoint.id)}</dd><dt>endpoints</dt><dd>${hit.endpoints.length}</dd><dt>phase</dt><dd>${escapeHtml(hit.endpoint.ph)}</dd><dt>time</dt><dd>+${formatDuration(hit.endpoint.ts - state.data.start)}</dd></dl>`;
    }
    queueRender();
  }

  function resetZoom() {
    if (!state.data) return;
    state.viewStart = state.data.start;
    state.viewEnd = Math.max(state.data.start + 1, state.data.end);
    queueRender();
  }

  function populateFilters() {
    const roles = [...new Set(state.data.tracks.map((track) => track.role))].sort();
    $("ft-role-filter").innerHTML = '<option value="">all roles</option>' + roles.map((role) => `<option value="${escapeHtml(role)}">${escapeHtml(role)}</option>`).join("");
    $("ft-thread-filter").innerHTML = '<option value="">all threads</option>' + state.data.tracks.map((track) => `<option value="${escapeHtml(track.key)}">${escapeHtml(`${track.role} · ${track.name}`)}</option>`).join("");
  }

  async function refreshList() {
    $("ft-status").classList.remove("danger");
    $("ft-status").textContent = "loading function trace list…";
    try {
      const response = await fetch("api/function-traces");
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.error || `status ${response.status}`);
      state.traces = payload.traces || [];
      $("ft-trace-select").innerHTML = state.traces.length
        ? state.traces.map((trace) => `<option value="${escapeHtml(trace.trace_id)}">${escapeHtml(trace.trace_id)} · ${trace.event_count} events · ${formatBytes(trace.size_bytes)}</option>`).join("")
        : '<option value="">no traces found</option>';
      if (state.pendingCaptureId && state.traces.some((trace) => trace.trace_id === state.pendingCaptureId)) {
        $("ft-trace-select").value = state.pendingCaptureId;
        state.pendingCaptureId = "";
      }
      $("ft-perfetto").disabled = !$("ft-trace-select").value;
      $("ft-status").textContent = `${state.traces.length} trace(s) in ${payload.trace_dir}${payload.invalid_files ? `; ${payload.invalid_files} invalid file(s) skipped` : ""}`;
    } catch (error) {
      $("ft-status").textContent = `unable to list function traces: ${error}`;
    }
  }

  async function openInPerfetto() {
    const traceId = $("ft-trace-select").value;
    if (!traceId) return;
    const perfettoWindow = window.open("https://ui.perfetto.dev/#!/", "_blank");
    if (!perfettoWindow) {
      $("ft-status").classList.add("danger");
      $("ft-status").textContent = "unable to open Perfetto: allow popups for this WebUI";
      return;
    }
    $("ft-status").classList.remove("danger");
    $("ft-status").textContent = `preparing ${traceId} for Perfetto…`;
    try {
      const response = await fetch(`api/function-traces/${encodeURIComponent(traceId)}?download=true`);
      if (!response.ok) throw new Error(`trace download returned status ${response.status}`);
      const buffer = await response.arrayBuffer();
      let delivered = false;
      let attempts = 0;
      const sendTrace = () => {
        if (delivered || perfettoWindow.closed) return;
        const copy = buffer.slice(0);
        perfettoWindow.postMessage({ perfetto: { buffer: copy, title: traceId, fileName: `${traceId}.json` } }, "*", [copy]);
        attempts += 1;
      };
      const onMessage = (event) => {
        if (event.data !== "PONG") return;
        window.clearInterval(retryTimer);
        sendTrace();
        delivered = true;
        window.removeEventListener("message", onMessage);
        $("ft-status").classList.remove("danger");
        $("ft-status").textContent = `sent ${traceId} to Perfetto`;
      };
      window.addEventListener("message", onMessage);
      const retryTimer = window.setInterval(() => {
        perfettoWindow.postMessage("PING", "*");
        sendTrace();
        if (attempts < 60) return;
        window.clearInterval(retryTimer);
        window.removeEventListener("message", onMessage);
        $("ft-status").classList.add("danger");
        $("ft-status").textContent = `sent ${traceId} to Perfetto; check the Perfetto tab for an origin confirmation or parse error`;
      }, 500);
      perfettoWindow.postMessage("PING", "*");
    } catch (error) {
      $("ft-status").classList.add("danger");
      $("ft-status").textContent = `unable to open trace in Perfetto: ${error}`;
    }
  }

  async function loadTrace() {
    const traceId = $("ft-trace-select").value;
    if (!traceId) return;
    $("ft-status").classList.remove("danger");
    $("ft-status").textContent = `loading ${traceId}…`;
    $("ft-load").disabled = true;
    try {
      const response = await fetch(`api/function-traces/${encodeURIComponent(traceId)}`);
      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload.error || `status ${response.status}`);
      }
      const text = await response.text();
      const worker = new Worker("static/function_trace_worker.js?v=20260805", { type: "classic" });
      const parsed = await new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => data.ok ? resolve(data) : reject(new Error(data.error));
        worker.onerror = (event) => reject(new Error(event.message));
        worker.postMessage({ text });
      }).finally(() => worker.terminate());
      state.data = parsed;
      state.traceId = traceId;
      state.selected = null;
      state.collapsed.clear();
      populateFilters();
      resetZoom();
      $("ft-empty").classList.add("hidden");
      const trace = state.traces.find((item) => item.trace_id === traceId);
      const dropped = trace?.dropped_events || 0;
      $("ft-warning").classList.toggle("danger", dropped > 0);
      $("ft-warning").textContent = dropped > 0
        ? `Trace is incomplete: ${dropped} event(s) were dropped. Function Trace also changes Python execution timing.`
        : "Function Trace changes Python execution timing. Use it for call relationships and relative waits, not production TTFT, TPOT or throughput.";
      $("ft-download").href = `api/function-traces/${encodeURIComponent(traceId)}?download=true`;
      $("ft-download").classList.remove("disabled");
      $("ft-download").setAttribute("aria-disabled", "false");
      $("ft-status").textContent = `loaded ${parsed.eventCount} events, ${parsed.tracks.length} thread track(s), ${parsed.flows.length} flow(s)`;
    } catch (error) {
      $("ft-status").textContent = `unable to load trace: ${error}`;
    } finally {
      $("ft-load").disabled = false;
    }
  }

  async function setCapture(armed) {
    captureInput.disabled = true;
    try {
      const response = await fetch("api/function-traces/capture", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: armed ? "arm" : "cancel", url: captureUrl() }),
      });
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.data?.error || payload.error || `status ${response.status}`);
      captureInput.checked = Boolean(payload.data?.armed);
      state.pendingCaptureId = String(payload.data?.trace_id || "");
      $("ft-status").textContent = captureInput.checked
        ? `capture armed as ${state.pendingCaptureId} — the next direct Entry /request will be traced once`
        : "capture cancelled";
    } catch (error) {
      captureInput.checked = !armed;
      $("ft-status").textContent = `unable to ${armed ? "arm" : "cancel"} capture: ${error}`;
    } finally {
      captureInput.disabled = false;
    }
  }

  async function refreshCaptureStatus() {
    try {
      const query = new URLSearchParams({ url: captureUrl() });
      const response = await fetch(`api/function-traces/capture?${query}`);
      const payload = await response.json();
      if (!payload.ok) return;
      captureInput.checked = Boolean(payload.data?.armed);
      if (payload.data?.trace_id) state.pendingCaptureId = String(payload.data.trace_id);
    } catch {
      // Trace listing remains usable when an older Entry has no capture route.
    }
  }

  canvas.addEventListener("click", (event) => {
    const hit = hitAt(event);
    if (hit?.type === "label") {
      if (state.collapsed.has(hit.track.key)) state.collapsed.delete(hit.track.key); else state.collapsed.add(hit.track.key);
      queueRender();
    } else showDetail(hit);
  });
  canvas.addEventListener("mousemove", (event) => {
    if (state.dragging && state.data) {
      const dx = event.clientX - state.dragging.x;
      const shift = -dx / Math.max(1, canvas.clientWidth - labelWidth) * (state.dragging.end - state.dragging.start);
      const duration = state.dragging.end - state.dragging.start;
      state.viewStart = Math.max(state.data.start, Math.min(state.data.end - duration, state.dragging.start + shift));
      state.viewEnd = state.viewStart + duration;
      queueRender();
      return;
    }
    const hit = hitAt(event);
    const hovered = hit?.type === "slice" ? hit.slice : null;
    if (state.hovered !== hovered) {
      state.hovered = hovered;
      queueRender();
    }
    canvas.style.cursor = hit ? "pointer" : "grab";
  });
  canvas.addEventListener("mouseleave", () => {
    if (state.hovered) { state.hovered = null; queueRender(); }
  });
  canvas.addEventListener("mousedown", (event) => {
    if (event.offsetX <= labelWidth || hitAt(event)) return;
    state.dragging = { x: event.clientX, start: state.viewStart, end: state.viewEnd };
    canvas.style.cursor = "grabbing";
  });
  window.addEventListener("mouseup", () => { state.dragging = null; });
  canvas.addEventListener("wheel", (event) => {
    if (!state.data || event.offsetX <= labelWidth || (!event.ctrlKey && !event.metaKey)) return;
    event.preventDefault();
    const current = state.viewEnd - state.viewStart;
    const factor = Math.exp(event.deltaY * .0015);
    const duration = Math.max(10, Math.min(state.data.end - state.data.start, current * factor));
    const ratio = (event.offsetX - labelWidth) / Math.max(1, canvas.clientWidth - labelWidth);
    const anchor = state.viewStart + current * ratio;
    let start = anchor - duration * ratio;
    start = Math.max(state.data.start, Math.min(state.data.end - duration, start));
    state.viewStart = start; state.viewEnd = start + duration;
    queueRender();
  }, { passive: false });

  $("ft-refresh").addEventListener("click", () => void refreshList());
  $("ft-load").addEventListener("click", () => void loadTrace());
  $("ft-perfetto").addEventListener("click", () => void openInPerfetto());
  $("ft-trace-select").addEventListener("change", () => { $("ft-perfetto").disabled = !$("ft-trace-select").value; });
  labelResizer.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    labelResizer.setPointerCapture(event.pointerId);
    labelResizer.classList.add("dragging");
  });
  labelResizer.addEventListener("pointermove", (event) => {
    if (!labelResizer.hasPointerCapture(event.pointerId)) return;
    setLabelWidth(event.clientX - viewer.getBoundingClientRect().left + viewer.scrollLeft);
  });
  const stopLabelResize = (event) => {
    if (labelResizer.hasPointerCapture(event.pointerId)) labelResizer.releasePointerCapture(event.pointerId);
    labelResizer.classList.remove("dragging");
  };
  labelResizer.addEventListener("pointerup", stopLabelResize);
  labelResizer.addEventListener("pointercancel", stopLabelResize);
  labelResizer.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    setLabelWidth(labelWidth + (event.key === "ArrowLeft" ? -10 : 10));
  });
  ["ft-search", "ft-min-duration"].forEach((id) => $(id).addEventListener("input", queueRender));
  ["ft-role-filter", "ft-thread-filter", "ft-show-flows"].forEach((id) => $(id).addEventListener("change", queueRender));
  window.addEventListener("resize", () => setLabelWidth(labelWidth));
  captureInput.addEventListener("change", () => void setCapture(captureInput.checked));
  switchTabExtras.functionTrace = () => { $("topright-function-trace").classList.remove("hidden"); void refreshCaptureStatus(); void refreshList(); queueRender(); };
  switchTabExtras.leaveFunctionTrace = () => $("topright-function-trace").classList.add("hidden");
}
