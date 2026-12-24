// One view over aggregate statistics and retained request spans. No capture calls.
export function installTimelineView({ $, timelineUrl, renderReport }) {
  let source = null;
  let traces = [];
  let aggregate = null;
  let aggregateLabel = "All requests — aggregate statistics.";
  let generation = 0;
  let indexGeneration = 0;
  const selection = $("tl-request-select");
  const search = $("tl-request-search");
  const info = $("tl-request-info");
  const details = $("tl-request-details");
  const status = (text) => { $("tl-status").textContent = text; };
  const shared = (trace) => ["__compute_batch__", "__mm_background__"].includes(trace.session_id);
  function options() {
    const current = selection.value;
    const filter = search.value.trim().toLowerCase();
    const option = (value, text) => Object.assign(document.createElement("option"), { value, textContent: text });
    const visible = traces.filter((trace) => trace.trace_id === current ||
      [trace.trace_id, trace.session_id, trace.gc_id, trace.request_id].some((v) => String(v || "").toLowerCase().includes(filter)));
    selection.replaceChildren(option("", "All requests"), ...visible.map((trace) => option(trace.trace_id,
      `${shared(trace) ? "Shared batch · " : ""}${trace.trace_id}${trace.request_id ? ` · request_id=${trace.request_id}` : ""}`)));
    selection.value = current;
    // Never silently turn a missing request into an aggregate report.
    if (current && !visible.some((trace) => trace.trace_id === current)) {
      selection.append(option(current, `${current} (not retained)`));
      selection.value = current;
    }
    info.textContent = `${visible.length} / ${traces.length} retained entries. Search filters the view, not capture. Shared batches are reported separately.`;
  }
  function reset() {
    generation++; indexGeneration++;
    traces = []; aggregate = null; aggregateLabel = "All requests — aggregate statistics.";
    selection.value = ""; search.value = "";
    options(); details.replaceChildren(); renderReport({});
    source = timelineUrl();
  }
  function ensureSource() {
    if (source !== timelineUrl()) reset();
    return source;
  }
  async function get(path, url, traceId) {
    const query = new URLSearchParams({ url });
    if (traceId) query.set("trace_id", traceId);
    const response = await fetch(`${path}?${query}`);
    const payload = await response.json();
    if (!response.ok || !payload.ok) throw new Error(payload.data?.error || payload.error || `HTTP ${response.status}`);
    return payload.data || {};
  }
  async function refreshIndex() {
    const url = ensureSource();
    const version = ++indexGeneration;
    try {
      const data = await get("api/timeline/request", url);
      if (version !== indexGeneration || url !== timelineUrl()) return;
      traces = data.traces || [];
      options();
    } catch (error) {
      if (version === indexGeneration && url === timelineUrl()) info.textContent = `Request list unavailable: ${error.message}`;
    }
  }
  function showDetails(data) {
    details.replaceChildren();
    const holders = data.traces || [];
    const parents = new Set();
    for (const holder of holders) for (const span of holder.trace?.spans || []) {
      for (const event of span.events || []) for (const link of (event.attrs?.shared_work ? event.attrs.request_links || [] : [])) {
        const parent = link.parent_span;
        if (parent?.session_id && parent?.gc_id) parents.add(`${parent.session_id}:${parent.gc_id}`);
      }
    }
    if (parents.size) {
      const links = document.createElement("div");
      links.textContent = "Shared work — linked requests (batch time is not added to each request): ";
      for (const id of parents) {
        const button = document.createElement("button");
        button.className = "btn sm"; button.textContent = id;
        button.addEventListener("click", () => {
          if (!traces.some((trace) => trace.trace_id === id)) selection.append(Object.assign(document.createElement("option"), {value: id, textContent: id}));
          selection.value = id; void select();
        });
        links.append(button);
      }
      details.append(links);
    }
    const raw = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = `Raw spans and events (${holders.reduce((n, h) => n + (h.trace?.spans?.length || 0), 0)})`;
    const content = document.createElement("pre");
    raw.append(summary, content);
    raw.addEventListener("toggle", () => { if (raw.open && !content.textContent) content.textContent = JSON.stringify(holders, null, 2); });
    details.append(raw);
    const rows = [];
    let minTs = Infinity;
    let maxTs = -Infinity;
    for (const holder of holders) {
      const role = holder.role || holder.trace?.role || "unknown";
      for (const span of holder.trace?.spans || []) {
        const events = (span.events || []).filter((e) => typeof e.ts === "number" && Number.isFinite(e.ts));
        if (!events.length) continue;
        const start = events[0].ts;
        const end = events[events.length - 1].ts;
        if (end < start) continue;
        minTs = Math.min(minTs, start);
        maxTs = Math.max(maxTs, end);
        const node = span.span_key?.node || "?";
        rows.push({ role, node, start, end, durationMs: (end - start) * 1000, events: events.length });
      }
    }
    if (rows.length && Number.isFinite(minTs) && maxTs >= minTs) {
      rows.sort((a, b) => a.start - b.start || b.durationMs - a.durationMs);
      const spanTotal = Math.max(maxTs - minTs, 1e-6);
      const waterfall = document.createElement("details");
      waterfall.className = "tl-waterfall";
      const wfSummary = document.createElement("summary");
      wfSummary.textContent = `Span waterfall (${rows.length} spans, ${(spanTotal * 1000).toFixed(2)}ms window)`;
      const list = document.createElement("div");
      list.className = "tl-wf-list";
      for (const item of rows.slice(0, 128)) {
        const rowEl = document.createElement("div");
        rowEl.className = "tl-wf-row";
        const label = document.createElement("span");
        label.className = "tl-wf-label";
        label.textContent = `${item.role} · ${item.node} (${item.durationMs.toFixed(2)}ms)`;
        const track = document.createElement("span");
        track.className = "tl-wf-track";
        const bar = document.createElement("span");
        bar.className = "tl-wf-bar";
        const leftPct = ((item.start - minTs) / spanTotal) * 100;
        const widthPct = Math.max(((item.end - item.start) / spanTotal) * 100, 0.8);
        if (bar.style) {
          bar.style.left = `${leftPct.toFixed(2)}%`;
          bar.style.width = `${Math.min(widthPct, 100 - leftPct).toFixed(2)}%`;
        }
        track.append(bar);
        rowEl.append(label, track);
        list.append(rowEl);
      }
      waterfall.append(wfSummary, list);
      details.append(waterfall);
    }
  }
  async function select({ reloadAggregate = false } = {}) {
    const url = ensureSource();
    const id = selection.value;
    const version = ++generation;
    details.replaceChildren();
    renderReport({}); // Do not show a previous request under the new label.
    status(id ? `Loading request ${id}…` : "Loading all requests…");
    try {
      let data;
      if (!id && aggregate !== null && !reloadAggregate) data = {report: aggregate};
      else data = await get(id ? "api/timeline/request" : "api/timeline", url, id);
      if (version !== generation || url !== timelineUrl()) return;
      if (!id) {
        aggregate = data.report || {};
        if (reloadAggregate) aggregateLabel = "All requests — aggregate statistics.";
      }
      renderReport(data.report || {});
      status(id ? `Request ${id} — retained spans only; missing or evicted spans cannot be reconstructed.` : aggregateLabel);
      if (id) showDetails(data);
    } catch (error) {
      if (version === generation && url === timelineUrl()) status(`Timeline unavailable: ${error.message}`);
    }
  }
  function setAggregate(report) {
    reset(); aggregate = report; aggregateLabel = "All requests — completed capture window."; renderReport(report);
    void refreshIndex();
  }
  selection.addEventListener("change", () => void select());
  search.addEventListener("input", options);
  return {
    reset,
    invalidate: () => { generation++; indexGeneration++; },
    setAggregate,
    refreshIndex,
    refresh: async () => { ensureSource(); await Promise.all([select({reloadAggregate: true}), refreshIndex()]); },
    enter: () => { ensureSource(); if (aggregate === null) void select(); void refreshIndex(); },
  };
}
