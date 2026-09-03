export function installRequestTimeline({ $, escapeHtml, switchTabExtras, timelineUrl }) {
  const requestTimeline = { traces: [], loaded: new Map() };
  const number = (value, fallback = 0) => { const parsed = Number(value); return Number.isFinite(parsed) ? parsed : fallback; };
  const formatSeconds = (value) => {
    if (value == null || Number.isNaN(value)) return "-";
    const ms = value * 1000;
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${ms.toFixed(2)}ms`;
  };
  const formatValue = (value) => {
    if (value == null || Number.isNaN(value)) return "-";
    if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
    if (value >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
    return value >= 10 ? value.toFixed(1) : value.toFixed(2);
  };
  const formatCount = (value) => value >= 1e3 ? `${(value / 1e3).toFixed(1)}k` : String(value);
  const isValueMetric = (name) => name.startsWith("#") || name.includes("/#");
  const metricLabel = (name) => {
    const match = name.match(/^(.+)_begin→\1_end$/);
    return match ? `${match[1]} (begin→end)` : name;
  };
  const quantile = (digest, q) => {
    const centroids = digest?.centroids || [];
    if (!centroids.length) return Number.NaN;
    const total = centroids.reduce((sum, item) => sum + item[1], 0);
    const target = q * total;
    let cumulative = 0;
    for (let index = 0; index < centroids.length; index += 1) {
      const center = cumulative + centroids[index][1] * 0.5;
      if (target <= center) {
        if (index === 0) return centroids[0][0];
        const previous = cumulative - centroids[index - 1][1] * 0.5;
        return centroids[index - 1][0] + (center === previous ? 1 : (target - previous) / (center - previous)) * (centroids[index][0] - centroids[index - 1][0]);
      }
      cumulative += centroids[index][1];
    }
    return centroids.at(-1)[0];
  };
  const stats = (stat) => {
    const count = stat.count || 0;
    return { count, avg: count ? (stat.total || 0) / count : 0, p10: quantile(stat.digest, 0.1), p50: quantile(stat.digest, 0.5), p90: quantile(stat.digest, 0.9), p99: quantile(stat.digest, 0.99), max: stat.vmax ?? Number.NaN };
  };

  function enableSorting(table, body) {
    let key = "avg";
    let direction = -1;
    const headers = [...table.querySelectorAll("th[data-sort]")];
    const apply = () => {
      [...body.rows].sort((left, right) => (Number(left.dataset[key]) - Number(right.dataset[key])) * direction).forEach((row) => body.appendChild(row));
      headers.forEach((header) => header.classList.toggle("sorted", header.dataset.sort === key));
    };
    headers.forEach((header) => header.addEventListener("click", () => { direction = key === header.dataset.sort ? -direction : -1; key = header.dataset.sort; apply(); }));
    apply();
  }

  function appendReport(root, report) {
    for (const role of Object.keys(report || {}).sort()) {
      const roleCard = document.createElement("section");
      roleCard.className = "tl-role-card";
      roleCard.innerHTML = `<h3>${escapeHtml(role)}</h3>`;
      for (const group of Object.keys(report[role] || {}).sort()) {
        const card = document.createElement("div");
        card.className = "tl-card";
        const title = document.createElement("h4");
        title.textContent = group || "(ungrouped)";
        const table = document.createElement("table");
        table.className = "tl-table";
        table.innerHTML = '<thead><tr><th>metric</th><th data-sort="count">count</th><th data-sort="avg">avg</th><th data-sort="p10">p10</th><th data-sort="p50">p50</th><th data-sort="p90">p90</th><th data-sort="p99">p99</th><th data-sort="max">max</th></tr></thead>';
        const body = document.createElement("tbody");
        for (const metric of Object.keys(report[role][group] || {}).sort()) {
          const stat = report[role][group][metric]?.cum;
          if (!stat?.count) continue;
          const rowStats = stats(stat);
          const format = isValueMetric(metric) ? formatValue : formatSeconds;
          const row = document.createElement("tr");
          Object.assign(row.dataset, Object.fromEntries(Object.entries(rowStats).map(([key, value]) => [key, String(value)])));
          row.innerHTML = `<td class="tl-m" title="${escapeHtml(metric)}">${escapeHtml(metricLabel(metric))}</td><td>${formatCount(rowStats.count)}</td><td>${format(rowStats.avg)}</td><td>${format(rowStats.p10)}</td><td>${format(rowStats.p50)}</td><td>${format(rowStats.p90)}</td><td>${format(rowStats.p99)}</td><td>${format(rowStats.max)}</td>`;
          body.appendChild(row);
        }
        table.appendChild(body);
        enableSorting(table, body);
        card.append(title, table);
        roleCard.appendChild(card);
      }
      root.appendChild(roleCard);
    }
  }

  async function loadTrace(trace, content) {
    if (requestTimeline.loaded.has(trace.trace_id)) {
      content.replaceChildren();
      appendReport(content, requestTimeline.loaded.get(trace.trace_id));
      return;
    }
    content.innerHTML = '<div class="tl-empty">loading request timeline…</div>';
    const url = timelineUrl();
    try {
      const query = new URLSearchParams({ trace_id: trace.trace_id, url });
      const response = await fetch(`api/timeline/request?${query}`);
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.data?.error || payload.error || `status ${payload.status ?? response.status}`);
      const report = payload.data?.report || {};
      requestTimeline.loaded.set(trace.trace_id, report);
      content.replaceChildren();
      if (Object.keys(report).length) appendReport(content, report);
      else content.innerHTML = '<div class="tl-empty">No closed or active spans were retained for this trace.</div>';
    } catch (error) {
      content.innerHTML = `<div class="tl-empty">Unable to load this trace: ${escapeHtml(String(error))}</div>`;
    }
  }

  function renderTraces(traces) {
    const root = $("rtl-report");
    const summary = $("rtl-summary");
    const filter = $("rtl-trace-id").value.trim().toLowerCase();
    const selected = filter ? traces.filter((trace) => trace.trace_id.toLowerCase().includes(filter)) : traces;
    root.innerHTML = "";
    summary.innerHTML = `<span>${selected.length} / ${traces.length} cached trace(s)</span><span>expand one trace to load its independent metrics</span>`;
    if (!selected.length) {
      root.innerHTML = '<div class="tl-empty">No retained request traces match this filter.</div>';
      return;
    }
    for (const trace of selected) {
      const section = document.createElement("details");
      section.className = "rtl-trace-report";
      const roles = (trace.roles || []).map((role) => role.role).filter(Boolean).join(", ") || "unknown";
      const header = document.createElement("summary");
      header.innerHTML = `<strong>${escapeHtml(trace.trace_id)}</strong><span>${trace.span_count || 0} span(s) · ${escapeHtml(roles)}</span>`;
      const content = document.createElement("div");
      content.className = "rtl-trace-content";
      section.append(header, content);
      section.addEventListener("toggle", () => { if (section.open) void loadTrace(trace, content); });
      root.appendChild(section);
    }
  }

  async function fetchRequestTimelines() {
    const url = timelineUrl();
    $("rtl-status").textContent = `loading cached trace list from ${url} ...`;
    try {
      // 列表仅是轻量摘要；原始 spans/指标在用户展开该 trace 时才单独拉取。
      const response = await fetch(`api/timeline/request?${new URLSearchParams({ url })}`);
      const payload = await response.json();
      if (!payload.ok) throw new Error(payload.data?.error || payload.error || `status ${payload.status ?? response.status}`);
      requestTimeline.traces = payload.data?.traces || [];
      requestTimeline.loaded.clear();
      $("rtl-status").innerHTML = `loaded ${requestTimeline.traces.length} cached trace(s) @ ${new Date().toLocaleTimeString()}<span class="tl-from">source: ${escapeHtml(payload.url || url)}</span>`;
      renderTraces(requestTimeline.traces);
    } catch (error) {
      $("rtl-status").textContent = `fetch failed: ${error}`;
    }
  }

  function resetRequestTimelines(enabled = true) {
    requestTimeline.traces = [];
    requestTimeline.loaded.clear();
    $("rtl-status").textContent = enabled
      ? "profiling started — waiting for requests"
      : "request timeline is disabled for this profile";
    renderTraces([]);
  }

  $("rtl-refresh").addEventListener("click", () => void fetchRequestTimelines());
  $("rtl-trace-id").addEventListener("input", () => renderTraces(requestTimeline.traces));
  switchTabExtras.requestTimeline = () => { $("topright-request-tl").classList.remove("hidden"); void fetchRequestTimelines(); };
  switchTabExtras.leaveRequestTimeline = () => $("topright-request-tl").classList.add("hidden");
  switchTabExtras.resetRequestTimeline = resetRequestTimelines;
}
