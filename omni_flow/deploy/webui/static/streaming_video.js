// Incremental fMP4 playback and a separate latest-state camera control channel.
const SCHEMA = "omni.video.stream.v1";

export async function* readVideoEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      if (pending.length > 32 * 1024 * 1024) throw new Error("Video event exceeds 32 MiB");
      let split;
      while ((split = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, split).trim();
        pending = pending.slice(split + 1);
        if (line) yield JSON.parse(line);
      }
      if (done) break;
    }
    if (pending.trim()) yield JSON.parse(pending);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function waitFor(target, name, signal) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      target.removeEventListener(name, success);
      target.removeEventListener("error", failure);
      signal?.removeEventListener("abort", failure);
    };
    const success = () => { cleanup(); resolve(); };
    const failure = () => { cleanup(); reject(signal?.aborted ? new DOMException("Stopped", "AbortError") : new Error("Video decoder error")); };
    if (signal?.aborted) { failure(); return; }
    target.addEventListener(name, success, { once: true });
    target.addEventListener("error", failure, { once: true });
    signal?.addEventListener("abort", failure, { once: true });
  });
}

export class StreamVideoPlayer {
  constructor(video, signal) {
    this.video = video;
    this.signal = signal;
    this.sequence = 0;
    this.frames = 0;
    this.source = null;
    this.buffer = null;
    this.url = null;
  }

  async append(event) {
    if (event.sequence_no !== this.sequence || event.frame_start !== this.frames) throw new Error("Out-of-order video segment");
    if (!Number.isInteger(event.frame_count) || event.frame_count <= 0 || !Number.isFinite(event.fps) || event.fps <= 0 || event.encoding !== "base64") throw new Error("Invalid video segment metadata");
    if (!this.source) {
      if (!globalThis.MediaSource?.isTypeSupported(event.mime_type)) throw new Error("This browser cannot play the generated H264 stream. Use a browser with MediaSource H264 support.");
      this.mime = event.mime_type;
      this.source = new MediaSource();
      const opened = waitFor(this.source, "sourceopen", this.signal);
      this.url = URL.createObjectURL(this.source);
      this.video.src = this.url;
      await opened;
      this.buffer = this.source.addSourceBuffer(this.mime);
      this.buffer.mode = "sequence";
    }
    if (event.mime_type !== this.mime) throw new Error("Video codec changed within the stream");
    // Keep at most a short playback history; release old MSE buffers rather
    // than keeping a multi-minute video in browser memory.
    const cutoff = this.video.currentTime - 10;
    if (cutoff > 0 && this.buffer.buffered.length && this.buffer.buffered.start(0) < cutoff) {
      const removed = waitFor(this.buffer, "updateend", this.signal);
      this.buffer.remove(0, cutoff);
      await removed;
    }
    // Await consumption without blocking camera updates (separate HTTP calls).
    while (this.buffer.buffered.length && this.buffer.buffered.end(this.buffer.buffered.length - 1) - this.video.currentTime > 8) {
      await waitFor(this.video, "timeupdate", this.signal);
    }
    const bytes = Uint8Array.from(atob(event.data), (ch) => ch.charCodeAt(0));
    this.buffer.timestampOffset = event.frame_start / event.fps;
    const appended = waitFor(this.buffer, "updateend", this.signal);
    this.buffer.appendBuffer(bytes);
    await appended;
    this.sequence += 1;
    this.frames += event.frame_count;
    this.video.play().catch(() => {}); // Native controls remain available.
  }

  finish() {
    if (this.source?.readyState === "open" && !this.buffer?.updating) this.source.endOfStream();
  }

  dispose() {
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.load();
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = null;
  }
}

export function cameraMovement(keys) {
  return [Number(keys.has("KeyD")) - Number(keys.has("KeyA")),
    Number(keys.has("KeyQ")) - Number(keys.has("KeyE")),
    Number(keys.has("KeyW")) - Number(keys.has("KeyS"))];
}

export function installStreamingVideo({ getConnection } = {}) {
  const $ = (id) => document.getElementById(`sv-${id}`);
  const keys = new Set();
  const clientId = `video-${crypto.randomUUID()}`;
  const headers = { "Content-Type": "application/json", "x-omni-client-id": clientId };
  let run = null, player = null, yaw = 0, pitch = 0, pointer = null, anchorUrl = null;
  let selectedModel = null;
  const status = (message) => {
    $("status").textContent = message;
    $("action-feedback").textContent = message;
  };

  function applyModelDefaults(model) {
    selectedModel = model || null;
    const defaults = model?.request_defaults || {};
    if (defaults.num_frames) $("frames").value = defaults.num_frames;
    if (defaults.fps) $("fps").value = defaults.fps;
    const fixed = model?.capabilities?.fixed_camera_trajectory !== false;
    const pausable = model?.capabilities?.pause_when_idle === true;
    if (!fixed) $("interactive").checked = true;
    $("interactive").disabled = !fixed;
    $("camera-field").classList.toggle("hidden", !fixed);
    $("camera").disabled = !fixed || $("interactive").checked;
    $("pause-field").classList.toggle("hidden", !pausable);
    $("pause-idle").disabled = !pausable;
    $("frames").min = model?.constraints?.min_frames || 22;
    $("frames").max = model?.constraints?.max_frames || 9600;
  }

  async function refresh() {
    if (run) return;
    try {
      const connection = getConnection?.() || { connected: false, model: null };
      const model = connection.connected ? connection.model : null;
      if (!model?.capabilities?.streaming_video) {
        selectedModel = null;
        $("model").replaceChildren();
        $("start").disabled = true;
        status(connection.connected ? "The connected model does not support streaming video." :
          "Connect to an Entry with a streaming video model above before generating.");
        return;
      }
      $("model").replaceChildren(new Option(model.label || model.id, model.id));
      applyModelDefaults(model);
      $("start").disabled = false;
      status(`Connected to ${model.label || model.id}. Upload a first frame, then generate.`);
    } catch (error) { status(error.message); $("start").disabled = true; }
  }

  async function upload(input, kind, signal) {
    const file = input.files[0];
    if (!file) return "";
    if (file.size > 32 * 1024 * 1024) throw new Error("Input file must be at most 32 MiB");
    const form = new FormData();
    form.append("file", file); form.append("kind", kind);
    const response = await fetch("api/upload", { method: "POST", body: form, signal });
    if (!response.ok) throw new Error("Upload failed");
    return (await response.json()).path;
  }

  async function sendControl(current) {
    if (run !== current || !current.ready || current.controlBusy || !current.interactive || current.completed) return;
    current.controlBusy = true;
    try {
      const sequence = current.controlSequence++;
      const response = await fetch("api/video/control", {
        method: "POST", headers, signal: current.abort.signal,
        body: JSON.stringify({ model: current.model, session_id: current.session,
          camera_command: { generation_id: current.id, sequence_no: sequence,
            move: cameraMovement(keys), yaw, pitch,
            played_frames: Math.floor($("player").currentTime * current.fps) } }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Camera update failed");
      if (run === current) $("control").textContent = `Input ${result.sequence_no} · earliest chunk ${result.earliest_chunk}`;
    } catch (error) {
      if (run === current && !current.abort.signal.aborted && !current.completed) $("control").textContent = error.message;
    } finally { current.controlBusy = false; }
  }

  function releaseKeys() {
    keys.clear(); pointer = null;
    if (run) void sendControl(run);
  }

  async function interrupt(current) {
    try {
      const response = await fetch("api/interrupt", { method: "POST", headers,
        body: JSON.stringify({ model: current.model, session_id: current.session }),
        signal: AbortSignal.timeout(12000) });
      const result = await response.json();
      if (!response.ok || result.ok !== true) return { ok: false,
        detail: result.error || `interrupt HTTP ${response.status}` };
      return { ok: true };
    } catch (error) {
      return { ok: false, detail: error.name === "TimeoutError"
        ? "interrupt confirmation timed out" : error.message };
    }
  }

  async function stop() {
    const current = run;
    if (!current || current.stopRequested) return;
    current.stopRequested = true;
    keys.clear(); pointer = null;
    current.abort.abort();
    status("Stopped locally; requesting backend cancellation…");
    const result = await interrupt(current);
    if (run === current || run === null) status(result.ok ? "Stopped · backend accepted interrupt" :
      `Stopped locally; backend cancellation unconfirmed (${result.detail})`);
  }

  async function start() {
    if (run) return;
    const interactive = $("interactive").checked;
    if (!$("image").files.length) { status("Select a first-frame image."); return; }
    if (!$("prompt").value.trim()) { status("Enter a scene prompt."); return; }
    if (!interactive && !$("camera").files.length) { status("Select a C2W .npy camera trajectory."); return; }
    const current = { id: crypto.randomUUID(), session: `video-${crypto.randomUUID()}`,
      model: $("model").value, abort: new AbortController(), interactive,
      pauseWhenIdle: selectedModel?.capabilities?.pause_when_idle === true && $("pause-idle").checked,
      fps: Number($("fps").value), controlSequence: 0, ready: false, completed: false,
      startedAt: performance.now(), firstSegmentMs: null };
    run = current;
    keys.clear(); yaw = pitch = 0;
    player?.dispose();
    player = new StreamVideoPlayer($("player"), current.abort.signal);
    if (anchorUrl) URL.revokeObjectURL(anchorUrl);
    anchorUrl = URL.createObjectURL($("image").files[0]);
    $("anchor").src = anchorUrl;
    $("anchor").classList.remove("hidden");
    $("start").disabled = true; $("stop").disabled = false;
    $("metrics").textContent = ""; $("control").textContent = "";
    status("Preparing first frame…");
    let timer, finished = false;
    try {
      const image = await upload($("image"), "image", current.abort.signal);
      const camera = interactive ? "" : await upload($("camera"), "file", current.abort.signal);
      const response = await fetch("api/video/stream", {
        method: "POST", headers, signal: current.abort.signal,
        body: JSON.stringify({ model: current.model, session_id: current.session, input_request: {
          generation_id: current.id, prompt: $("prompt").value, image, camera, interactive,
          num_frames: Number($("frames").value), fps: current.fps, seed: Number($("seed").value),
          ...(selectedModel?.capabilities?.pause_when_idle === true ? { pause_when_idle: current.pauseWhenIdle } : {}),
        } }),
      });
      if (!response.ok) throw new Error((await response.json()).error || "Generation failed");
      timer = setInterval(() => void sendControl(current), 250);
      for await (const event of readVideoEvents(response.body)) {
        if (event.schema !== SCHEMA || event.generation_id !== current.id) throw new Error("Video stream identity mismatch");
        if (event.type === "error") throw new Error(event.message);
        if (event.type === "started") {
          current.ready = true;
          status(current.pauseWhenIdle ? "Waiting for camera input. Hold W/A/S/D or Q/E, or drag the player." : "Generating…");
          void sendControl(current);
        }
        if (event.type === "progress") {
          status(`Generating chunk ${event.chunk_index + 1}/${event.chunk_count} · input ${event.control_sequence}`);
        }
        if (event.type === "segment") {
          $("anchor").classList.add("hidden");
          await player.append(event);
          current.firstSegmentMs ??= performance.now() - current.startedAt;
          $("metrics").textContent = `${player.frames} frames · first segment ${(current.firstSegmentMs / 1000).toFixed(2)} s · elapsed ${((performance.now() - current.startedAt) / 1000).toFixed(1)} s`;
        }
        if (event.type === "completed") {
          current.completed = true;
          if (event.frame_count !== player.frames || event.segment_count !== player.sequence) throw new Error("Incomplete video");
        }
        if (event.type === "finish") {
          if (!current.completed) throw new Error("Video finished without completion");
          finished = true;
        }
      }
      if (!finished) throw new Error("Video connection closed before completion");
      player.finish(); status("Generation complete. Buffered video will continue playing.");
    } catch (error) {
      if (!current.stopRequested) status(error.name === "AbortError" ? "Stopped" : error.message);
      if (!current.abort.signal.aborted) {
        current.abort.abort();
        const result = await interrupt(current);
        if (!result.ok) status(`${error.message}; backend cancellation unconfirmed (${result.detail})`);
      }
      player.finish();
    } finally {
      clearInterval(timer);
      keys.clear();
      if (run === current) run = null;
      $("start").disabled = false; $("stop").disabled = true;
    }
  }

  $("start").addEventListener("click", () => void start());
  $("stop").addEventListener("click", () => void stop());
  $("interactive").addEventListener("change", () => { $("camera").disabled = $("interactive").checked; });
  const stage = $("stage");
  const accepted = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
  function acceptsGlobalKey(event) {
    if (!accepted.has(event.code) || !run?.interactive || event.ctrlKey || event.metaKey || event.altKey) return false;
    if (document.getElementById("pane-streaming-video")?.classList.contains("hidden")) return false;
    return !event.target?.closest?.("input, textarea, select, [contenteditable=true]");
  }
  window.addEventListener("keydown", (event) => {
    if (!acceptsGlobalKey(event)) return;
    event.preventDefault();
    keys.add(event.code);
    status(`Camera input: ${[...keys].map((code) => code.replace("Key", "")).join(" + ")}. Applying to upcoming chunks…`);
    void sendControl(run);
  });
  window.addEventListener("keyup", (event) => {
    if (!accepted.has(event.code) || !run?.interactive) return;
    event.preventDefault(); keys.delete(event.code); void sendControl(run);
    if (run.pauseWhenIdle && !keys.size) status("Camera released. Waiting before the next chunk…");
  });
  stage.addEventListener("blur", releaseKeys);
  stage.addEventListener("pointerdown", (event) => {
    if (!run?.interactive || event.button !== 0) return;
    // Preserve the native video controls at the bottom. Elsewhere prevent
    // the video element taking focus after stage.focus() and clearing drag
    // state through the stage blur handler.
    if (event.clientY > stage.getBoundingClientRect().bottom - 48) return;
    event.preventDefault();
    stage.focus(); pointer = event.pointerId; stage.setPointerCapture(pointer);
  });
  stage.addEventListener("pointermove", (event) => {
    if (pointer !== event.pointerId || !run?.interactive) return;
    yaw = ((yaw + event.movementX * .003 + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    pitch = Math.max(-1.5, Math.min(1.5, pitch - event.movementY * .003));
    void sendControl(run);
  });
  stage.addEventListener("pointerup", () => { pointer = null; });
  stage.addEventListener("lostpointercapture", () => { pointer = null; });
  window.addEventListener("blur", releaseKeys);
  document.addEventListener("visibilitychange", () => { if (document.hidden) releaseKeys(); });
  window.addEventListener("pagehide", () => { run?.abort.abort(); player?.dispose(); if (anchorUrl) URL.revokeObjectURL(anchorUrl); });
  return { enter: refresh, leave: releaseKeys };
}
