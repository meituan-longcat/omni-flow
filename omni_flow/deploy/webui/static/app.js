// omni-flow webui — single-page client
//
// Bridges browser ↔ FastAPI proxy (server.py) ↔ omni_flow backend at 8181.
// NDJSON streaming protocol matches omni_flow/examples/deepseek_v2_llm_only/entry.py.

const $ = (id) => document.getElementById(id);
const chatEl = $("chat");

const state = {
  sessionId: crypto.randomUUID(),
  attachments: [],
  inflight: null,
  speaking: false,
  realtime: false,
  recorder: null,
  camStream: null,
  camTimer: null,
  audioFormat: "pcm16_24k",
  vadActive: false,
};

// ── Status bar ──────────────────────────────────────────────────────────────
async function pollHealth() {
  try {
    const r = await fetch("/api/health");
    const j = await r.json();
    $("status-backend").textContent = j.backend_ok ? "ok" : "down";
    $("status-backend").className = j.backend_ok ? "ok" : "err";
  } catch {
    $("status-backend").textContent = "down";
    $("status-backend").className = "err";
  }
}
pollHealth();
setInterval(pollHealth, 5000);

// ── Chat rendering ──────────────────────────────────────────────────────────
function addMsg(role, parts = []) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = role === "user" ? "you" : "assistant";
  const body = document.createElement("div");
  body.className = "body";
  for (const p of parts) body.appendChild(p);
  const text = document.createElement("div");
  text.className = "text";
  body.appendChild(text);
  wrap.appendChild(meta);
  wrap.appendChild(body);
  chatEl.appendChild(wrap);
  chatEl.scrollTop = chatEl.scrollHeight;
  return { wrap, body, text };
}

function partImage(url) {
  const img = document.createElement("img");
  img.src = url;
  img.className = "attach-thumb";
  return img;
}
function partAudio(url) {
  const a = document.createElement("audio");
  a.src = url;
  a.controls = true;
  a.className = "attach-audio";
  return a;
}
function partVideo(url) {
  const v = document.createElement("video");
  v.src = url;
  v.controls = true;
  v.className = "attach-video";
  return v;
}
function partTag(text) {
  const t = document.createElement("span");
  t.className = "attach-tag";
  t.textContent = text;
  return t;
}

// ── Attachments (composer chips) ────────────────────────────────────────────
function renderAttachments() {
  const box = $("attachments");
  box.innerHTML = "";
  state.attachments.forEach((a, i) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${a.kind}: ${a.name}`;
    const x = document.createElement("span");
    x.className = "x";
    x.textContent = "✕";
    x.onclick = () => {
      state.attachments.splice(i, 1);
      renderAttachments();
    };
    chip.appendChild(x);
    box.appendChild(chip);
  });
}

async function uploadFile(file, kind) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("kind", kind);
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  return await r.json();
}

async function pickAndUpload(inputId, kind) {
  const input = $(inputId);
  input.value = "";
  await new Promise((res) => {
    input.onchange = res;
    input.click();
  });
  const file = input.files[0];
  if (!file) return;
  const info = await uploadFile(file, kind);
  state.attachments.push({
    kind,
    name: info.name,
    served_url: info.served_url,
    backend_url: info.url, // file:// path the backend will read
  });
  renderAttachments();
}

$("btn-image").onclick = () => pickAndUpload("file-image", "image");
$("btn-audio").onclick = () => pickAndUpload("file-audio", "audio");
$("btn-video").onclick = () => pickAndUpload("file-video", "video");

// ── AudioQueue: streaming PCM/WAV/MP3 playback ──────────────────────────────
class AudioQueue {
  constructor() {
    this.ctx = null;
    this.cursor = 0; // next scheduled start time
    this.sources = [];
  }
  ensureCtx() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      this.cursor = this.ctx.currentTime;
    } else if (this.ctx.currentTime > this.cursor) {
      this.cursor = this.ctx.currentTime;
    }
  }
  async push(b64) {
    this.ensureCtx();
    const bytes = b64ToBytes(b64);
    const fmt = pickFormat(state.audioFormat, bytes);
    const buf = await decodeChunk(this.ctx, bytes, fmt);
    if (!buf) return;
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    src.start(this.cursor);
    this.cursor += buf.duration;
    this.sources.push(src);
    src.onended = () => {
      this.sources = this.sources.filter((s) => s !== src);
    };
  }
  flush() {
    for (const s of this.sources) {
      try { s.stop(); } catch {}
    }
    this.sources = [];
    if (this.ctx) this.cursor = this.ctx.currentTime;
  }
}
const audioQueue = new AudioQueue();

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function pickFormat(setting, bytes) {
  if (setting !== "auto") return setting;
  // sniff first 4 bytes
  if (
    bytes.length > 4 &&
    bytes[0] === 0x52 && bytes[1] === 0x49 &&
    bytes[2] === 0x46 && bytes[3] === 0x46
  ) return "wav"; // RIFF
  if (bytes.length > 3 && bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) return "mp3"; // ID3
  if (bytes.length > 2 && bytes[0] === 0xff && (bytes[1] & 0xe0) === 0xe0) return "mp3"; // mpeg sync
  return "pcm16_24k";
}

async function decodeChunk(ctx, bytes, fmt) {
  if (fmt === "wav" || fmt === "mp3") {
    try {
      // decodeAudioData wants its own ArrayBuffer
      const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      return await ctx.decodeAudioData(ab);
    } catch (e) {
      console.warn("decodeAudioData failed", e);
      return null;
    }
  }
  // raw PCM 16-bit LE mono
  const sampleRate = fmt === "pcm16_16k" ? 16000 : 24000;
  const samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
  const buf = ctx.createBuffer(1, samples.length, sampleRate);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < samples.length; i++) ch[i] = samples[i] / 32768;
  return buf;
}

$("audio-format").onchange = (e) => {
  state.audioFormat = e.target.value;
};

// ── Transport: NDJSON streaming ─────────────────────────────────────────────
async function sendChat({ messages, raw_text, sampling_params }, onChunk) {
  const ctrl = new AbortController();
  state.inflight = ctrl;
  const req = {
    session_id: state.sessionId,
    messages,
    raw_text,
    sampling_params: sampling_params || { max_new_tokens: 512, temperature: 0.7 },
  };
  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal: ctrl.signal,
  });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    const lines = pending.split("\n");
    pending = lines.pop();
    for (const line of lines) {
      const t = line.trim();
      if (!t) continue;
      try {
        const obj = JSON.parse(t);
        await onChunk(obj);
      } catch (e) {
        console.warn("bad ndjson line", line, e);
      }
    }
  }
  state.inflight = null;
}

async function interrupt() {
  if (state.inflight) {
    try { state.inflight.abort(); } catch {}
    state.inflight = null;
  }
  audioQueue.flush();
  try {
    await fetch("/api/interrupt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
  } catch (e) {
    console.warn("interrupt failed", e);
  }
}

// ── Build OpenAI-style messages with multimodal payloads ────────────────────
function buildUserMessage(text) {
  const content = [];
  for (const a of state.attachments) {
    if (a.kind === "image") content.push({ type: "image_url", image_url: { url: a.backend_url } });
    else if (a.kind === "audio") content.push({ type: "audio_url", audio_url: { url: a.backend_url } });
    else if (a.kind === "video") content.push({ type: "video_url", video_url: { url: a.backend_url } });
  }
  if (text && text.trim()) content.push({ type: "text", text });
  // sglang's process_content_for_template_format supports both list-content
  // and string-content; list keeps multimodal ordering explicit.
  return { role: "user", content };
}

// ── Send button flow ────────────────────────────────────────────────────────
async function doSend() {
  const text = $("msg").value;
  if (!text.trim() && state.attachments.length === 0) return;
  $("msg").value = "";
  // user bubble
  const userParts = [];
  for (const a of state.attachments) {
    if (a.kind === "image") userParts.push(partImage(a.served_url));
    else if (a.kind === "audio") userParts.push(partAudio(a.served_url));
    else if (a.kind === "video") userParts.push(partVideo(a.served_url));
    else userParts.push(partTag(a.kind));
  }
  const userBubble = addMsg("user", userParts);
  userBubble.text.textContent = text;

  const message = buildUserMessage(text);
  const attachmentsSnapshot = state.attachments.slice();
  state.attachments = [];
  renderAttachments();

  await runTurn([message]);
  void attachmentsSnapshot; // (kept for future multi-turn history extension)
}

async function runTurn(messages) {
  const bubble = addMsg("assistant", []);
  bubble.text.classList.add("cursor");
  $("btn-send").classList.add("hidden");
  $("btn-stop").classList.remove("hidden");
  state.speaking = true;

  const t0 = performance.now();
  let firstTokenAt = null;
  let tokens = 0;

  try {
    await sendChat({ messages }, async (obj) => {
      if (obj.kind === "wait") {
        const d = obj.data || {};
        if (d.output_text) {
          if (!firstTokenAt) {
            firstTokenAt = performance.now();
            $("status-ttft").textContent = `${(firstTokenAt - t0).toFixed(0)}ms`;
          }
          bubble.text.textContent += String(d.output_text);
          tokens++;
          $("status-tok").textContent = String(tokens);
          chatEl.scrollTop = chatEl.scrollHeight;
        }
        if (d.audio_base64) {
          await audioQueue.push(d.audio_base64);
        }
      } else if (obj.kind === "finish") {
        const d = obj.data || {};
        if (d.full_output_text) bubble.text.textContent = d.full_output_text;
      } else if (obj.kind === "error") {
        bubble.text.textContent += `\n[error] ${obj.data}`;
      }
    });
  } catch (e) {
    if (e.name !== "AbortError") {
      bubble.text.textContent += `\n[client error] ${e.message}`;
    }
  } finally {
    bubble.text.classList.remove("cursor");
    $("btn-send").classList.remove("hidden");
    $("btn-stop").classList.add("hidden");
    state.speaking = false;
  }
}

$("btn-send").onclick = doSend;
$("btn-stop").onclick = interrupt;
$("msg").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    doSend();
  }
});

// ── MediaRecorder voice clip ────────────────────────────────────────────────
$("btn-record").onclick = async () => {
  const btn = $("btn-record");
  if (state.recorder) {
    state.recorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mime = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      btn.classList.remove("recording");
      state.recorder = null;
      const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      const file = new File([blob], `rec-${Date.now()}.webm`, { type: blob.type });
      const info = await uploadFile(file, "audio");
      state.attachments.push({
        kind: "audio",
        name: info.name,
        served_url: info.served_url,
        backend_url: info.url,
      });
      renderAttachments();
    };
    rec.start();
    state.recorder = rec;
    btn.classList.add("recording");
  } catch (e) {
    alert(`mic error: ${e.message}`);
  }
};

// ── Camera 1fps frame extraction ────────────────────────────────────────────
$("btn-camera").onclick = async () => {
  const btn = $("btn-camera");
  const preview = $("cam-preview");
  if (state.camStream) {
    clearInterval(state.camTimer);
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
    state.camTimer = null;
    preview.classList.add("hidden");
    btn.classList.remove("on");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 512, height: 384 } });
    preview.srcObject = stream;
    preview.classList.remove("hidden");
    state.camStream = stream;
    btn.classList.add("on");
    const canvas = document.createElement("canvas");
    state.camTimer = setInterval(() => {
      const w = preview.videoWidth, h = preview.videoHeight;
      if (!w || !h) return;
      canvas.width = w;
      canvas.height = h;
      canvas.getContext("2d").drawImage(preview, 0, 0, w, h);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.7);
      // Replace any previous "live frame" attachment so we don't pile up.
      state.attachments = state.attachments.filter((a) => a.name !== "live-frame");
      state.attachments.push({
        kind: "image",
        name: "live-frame",
        served_url: dataUrl,
        backend_url: dataUrl, // backend accepts data URIs
      });
      renderAttachments();
    }, 1000);
  } catch (e) {
    alert(`camera error: ${e.message}`);
  }
};

// ── Realtime mode: RMS VAD + auto send + barge-in ───────────────────────────
class RmsVad {
  constructor(stream, onSegment) {
    this.stream = stream;
    this.onSegment = onSegment;
    this.ctx = new AudioContext({ sampleRate: 16000 });
    this.src = this.ctx.createMediaStreamSource(stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.src.connect(this.analyser);
    this.buf = new Float32Array(this.analyser.fftSize);
    this.recording = false;
    this.chunks = [];
    this.silenceMs = 0;
    this.voiceMs = 0;
    this.startedAt = 0;
    this.openThreshold = 0.025;
    this.closeMs = 800;
    this.minVoiceMs = 250;
    // Use a separate MediaRecorder to capture audio while we VAD on
    // analyser energy. Keeping these separate avoids pumping PCM by hand.
    const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : MediaRecorder.isTypeSupported("audio/webm")
      ? "audio/webm"
      : "";
    this.rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    this.rec.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.rec.onstop = async () => {
      const blob = new Blob(this.chunks, { type: this.rec.mimeType || "audio/webm" });
      this.chunks = [];
      if (blob.size > 800) await this.onSegment(blob);
      this._restartIfNeeded();
    };
    this.tick = this.tick.bind(this);
    this._raf = null;
    this._stop = false;
  }
  start() {
    this._raf = requestAnimationFrame(this.tick);
  }
  stop() {
    this._stop = true;
    if (this._raf) cancelAnimationFrame(this._raf);
    if (this.rec.state !== "inactive") {
      try { this.rec.stop(); } catch {}
    }
    this.stream.getTracks().forEach((t) => t.stop());
    try { this.ctx.close(); } catch {}
  }
  _restartIfNeeded() {
    if (this._stop) return;
    // stay armed for the next utterance
    this.recording = false;
    this.silenceMs = 0;
    this.voiceMs = 0;
  }
  rms() {
    this.analyser.getFloatTimeDomainData(this.buf);
    let s = 0;
    for (let i = 0; i < this.buf.length; i++) s += this.buf[i] * this.buf[i];
    return Math.sqrt(s / this.buf.length);
  }
  tick() {
    if (this._stop) return;
    const e = this.rms();
    const dt = 16; // ~60fps; rough but fine for VAD
    if (e > this.openThreshold) {
      this.silenceMs = 0;
      this.voiceMs += dt;
      if (!this.recording && this.voiceMs > 50) {
        this.recording = true;
        this.startedAt = performance.now();
        // Barge-in: if model is currently speaking, abort it now.
        if (state.speaking) interrupt();
        try { this.rec.start(); } catch {}
      }
    } else {
      this.voiceMs = 0;
      if (this.recording) {
        this.silenceMs += dt;
        if (
          this.silenceMs > this.closeMs &&
          performance.now() - this.startedAt > this.minVoiceMs
        ) {
          if (this.rec.state === "recording") {
            try { this.rec.stop(); } catch {}
          }
        }
      }
    }
    this._raf = requestAnimationFrame(this.tick);
  }
}

let realtimeVad = null;

$("realtime-toggle").onchange = async (e) => {
  state.realtime = e.target.checked;
  if (state.realtime) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      realtimeVad = new RmsVad(stream, async (blob) => {
        const file = new File([blob], `seg-${Date.now()}.webm`, { type: blob.type });
        const info = await uploadFile(file, "audio");
        const msg = {
          role: "user",
          content: [{ type: "audio_url", audio_url: { url: info.url } }],
        };
        // Show user bubble with audio playback for this segment.
        const ub = addMsg("user", [partAudio(info.served_url)]);
        ub.text.textContent = "";
        await runTurn([msg]);
      });
      realtimeVad.start();
    } catch (err) {
      alert(`realtime mic error: ${err.message}`);
      e.target.checked = false;
      state.realtime = false;
    }
  } else if (realtimeVad) {
    realtimeVad.stop();
    realtimeVad = null;
  }
};

// keyboard: ctrl+/ to toggle realtime
window.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "/") {
    $("realtime-toggle").click();
  }
});
