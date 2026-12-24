export function installProfiler({ $, switchTabExtras, entryUrl }) {
  let busy = false;
  const saved = (() => { try { return JSON.parse(sessionStorage.getItem('omni-profiler') || 'null'); } catch { return null; } })();
  let captureEntry = saved?.url || null;
  let captureSession = saved?.session || null;
  let files = [];
  const status = (text) => { $("ct-status").textContent = text; };
  const selected = () => files.find((file) => file.id === $("ct-files").value);
  function updateDownload() {
    const file = selected();
    $("ct-download").classList.toggle("hidden", !file);
    if (file) $("ct-download").href = `api/profiler/traces/${encodeURIComponent(file.id)}`;
  }
  async function refresh() {
    try {
      const response = await fetch("api/profiler/traces");
      if (!response.ok) throw new Error(`File listing failed (${response.status})`);
      const data = await response.json();
      files = data.traces || [];
      const previous = $("ct-files").value;
      $("ct-files").replaceChildren(...files.map((file) => {
        const option = document.createElement("option");
        option.value = file.id;
        option.textContent = `${file.name} (${(file.size / 1048576).toFixed(1)} MiB)`;
        return option;
      }));
      if (files.some((file) => file.id === previous)) $("ct-files").value = previous;
      updateDownload();
      return data;
    } catch (error) { status(error.message); }
  }
  async function control(action) {
    if (busy) return;
    if (action === "start" && captureSession) {
      status('Use stop / export to finish the previous capture session before starting another.');
      return;
    }
    busy = true;
    $("ct-start").disabled = true;
    $("ct-stop").disabled = true;
    // Retain the original Entry even if Connect changes or a start ACK is lost.
    if (action === "start") {
      captureEntry = entryUrl();
      captureSession = 'profiler-' + crypto.randomUUID();
      sessionStorage.setItem('omni-profiler', JSON.stringify({url: captureEntry, session: captureSession}));
    }
    if (!captureSession) {
      status('No capture session in this tab. Start a capture first.');
      busy = false; $("ct-start").disabled = false; $("ct-stop").disabled = false;
      return;
    }
    status(action === "start" ? "Starting Profiler capture…" : "Stopping and exporting…");
    try {
      const response = await fetch("api/profiler/control", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, session: captureSession, url: captureEntry || entryUrl(),
          duration_s: Number($("ct-duration").value),
          activities: $("ct-activities").value === "cpu"
            ? ["CPU"]
            : ($("ct-activities").value === "npu" ? ["CPU", "NPU"] : ["CPU", "GPU"]) }),
      });
      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(`${action} incomplete: ${data.error || JSON.stringify(data.data)}. Use stop / export to clean up any started backends.`);
      }
      if (action === "stop") {
        captureEntry = null; captureSession = null; sessionStorage.removeItem('omni-profiler');
      }
      status(action === "start"
        ? "Capture requested. Send workload requests; refresh files after the capture window, or stop / export."
        : "Stop acknowledged. Exported traces are available below when the directory is shared.");
      await refresh();
    } catch (error) { status(error.message); }
    finally { busy = false; $("ct-start").disabled = false; $("ct-stop").disabled = false; }
  }
  async function openPerfetto(load, name) {
    const origin = "https://ui.perfetto.dev";
    const viewer = window.open(`${origin}/#!/`, "_blank");
    if (!viewer) { status("Allow popups to open Perfetto, or download the trace."); return; }
    let timer;
    let timeout;
    let listener;
    const cleanup = () => {
      clearInterval(timer); clearTimeout(timeout);
      if (listener) window.removeEventListener("message", listener);
    };
    try {
      let blob = await load();
      if (name.endsWith(".gz")) {
        blob = await new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).blob();
      }
      const buffer = await blob.arrayBuffer();
      listener = (event) => {
        if (event.origin !== origin || event.source !== viewer || event.data !== "PONG") return;
        cleanup();
        viewer.postMessage({ perfetto: { buffer, title: name, fileName: name.replace(/\.gz$/, "") } }, origin, [buffer]);
        status("Trace opened in Perfetto.");
      };
      window.addEventListener("message", listener);
      timer = setInterval(() => {
        if (viewer.closed) { cleanup(); status("Perfetto window closed."); }
        else viewer.postMessage("PING", origin);
      }, 300);
      timeout = setTimeout(() => { cleanup(); status("Perfetto did not respond. Download the trace and open it manually."); }, 60000);
      viewer.postMessage("PING", origin);
    } catch (error) { cleanup(); viewer.close(); status(`Cannot open trace: ${error.message}`); }
  }
  $("ct-start").addEventListener("click", () => void control("start"));
  $("ct-stop").addEventListener("click", () => void control("stop"));
  $("ct-refresh").addEventListener("click", () => void refresh());
  $("ct-files").addEventListener("change", updateDownload);
  $("ct-open").addEventListener("click", () => {
    const file = selected();
    if (!file) { status("No trace selected. Refresh files or open a local trace."); return; }
    void openPerfetto(async () => {
      const response = await fetch(`api/profiler/traces/${encodeURIComponent(file.id)}`);
      if (!response.ok) throw new Error(`Download failed (${response.status})`);
      return response.blob();
    }, file.name);
  });
  $("ct-local").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) void openPerfetto(async () => file, file.name);
    event.target.value = "";
  });
  switchTabExtras.profiler = () => void refresh();
}
