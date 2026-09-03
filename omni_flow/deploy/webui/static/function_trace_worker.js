self.onmessage = ({ data }) => {
  try {
    const payload = JSON.parse(data.text);
    if (!Array.isArray(payload.traceEvents)) throw new Error("traceEvents must be an array");
    const processNames = new Map();
    const threadNames = new Map();
    const threadOrder = new Map();
    const tracks = new Map();
    const flows = new Map();
    let start = Infinity;
    let end = -Infinity;

    for (const event of payload.traceEvents) {
      if (!event || typeof event !== "object") continue;
      const pid = String(event.pid ?? "unknown");
      const tid = String(event.tid ?? "0");
      const key = `${pid}/${tid}`;
      if (event.ph === "M") {
        const name = String(event.args?.name ?? "");
        if (event.name === "process_name" && name) processNames.set(pid, name);
        if (event.name === "thread_name" && name) threadNames.set(key, name);
        if (event.name === "thread_sort_index") threadOrder.set(key, Number(event.args?.sort_index ?? 0));
        continue;
      }
      const ts = Number(event.ts);
      if (!Number.isFinite(ts)) continue;
      if (event.ph === "X") {
        const dur = Number(event.dur);
        if (!(dur > 0)) continue;
        const role = String(event.args?.role || String(event.cat || "").split(",").at(-1) || "unknown");
        const track = tracks.get(key) || { key, pid, tid, role, slices: [] };
        track.slices.push({
          name: String(event.name || "(anonymous)"), cat: String(event.cat || ""),
          ts, dur, pid, tid, role, args: event.args || {}, level: 0,
        });
        tracks.set(key, track);
        start = Math.min(start, ts);
        end = Math.max(end, ts + dur);
      } else if (["s", "t", "f"].includes(event.ph)) {
        const id = String(event.id2?.global ?? event.id ?? "");
        if (!id) continue;
        const endpoints = flows.get(id) || [];
        endpoints.push({ name: String(event.name || "flow"), ph: event.ph, ts, pid, tid, key, args: event.args || {}, id });
        flows.set(id, endpoints);
        start = Math.min(start, ts);
        end = Math.max(end, ts);
      }
    }

    const resultTracks = [...tracks.values()];
    for (const track of resultTracks) {
      track.name = threadNames.get(track.key) || `thread ${track.tid}`;
      track.processName = processNames.get(track.pid) || `process ${track.pid}`;
      track.sortIndex = threadOrder.get(track.key) ?? (Number(track.tid) || 0);
      track.slices.sort((a, b) => a.ts - b.ts || b.dur - a.dur);
      const stack = [];
      for (const slice of track.slices) {
        while (stack.length && stack.at(-1) <= slice.ts) stack.pop();
        slice.level = stack.length;
        stack.push(slice.ts + slice.dur);
      }
      track.depth = Math.max(1, ...track.slices.map((slice) => slice.level + 1));
    }
    resultTracks.sort((a, b) => a.role.localeCompare(b.role) || a.processName.localeCompare(b.processName) || a.sortIndex - b.sortIndex);
    const resultFlows = [...flows.values()].map((items) => items.sort((a, b) => a.ts - b.ts));
    self.postMessage({ ok: true, tracks: resultTracks, flows: resultFlows, start, end, eventCount: payload.traceEvents.length });
  } catch (error) {
    self.postMessage({ ok: false, error: String(error) });
  }
};
