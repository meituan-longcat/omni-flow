import { installResources } from "./resources.js?v=20261217-v7";
import { installProfiler } from "./profiler.js?v=20260916";
import { installTimelineView } from "./timeline_view.js?v=20260916";
import { installStreamingVideo } from "./streaming_video.js?v=20260915-stop-v7";

import { encodeRealtimeVideoFrame, realtimeVideoSignature } from "./realtime_media.js?v=20261125-media-front-v1";
import { RealtimeAudioDenoiser } from "./realtime_audio.js?v=20260903-mobile-media-fix-v18";
import {
  PcmWavRecorder,
  RealtimeBargeInGate,
  createBrowserVad,
  registerBrowserVadProvider,
} from "./realtime_vad.js";

const $ = (id) => document.getElementById(id);

const els = {
  catalogIssues: $("catalog-issues"),
  entryUrl: $("entry-url"),
  entryStatusDot: $("entry-status-dot"),
  btnEntryConnect: $("btn-entry-connect"),
  composerModebar: $("composer-modebar"),
  composerSelectionControls: $("composer-selection-controls"),
  composerSelectionDescription: $("composer-selection-description"),
  taskSegmented: $("task-segmented"),
  taskSelect: $("task-select"),
  familySelect: $("family-select"),
  modelStatusLabel: $("model-status-label"),
  modeSelect: $("mode-select"),
  btnModelSettings: $("btn-model-settings"),
  btnToggleAdvanced: $("btn-toggle-advanced"),
  btnNewChat: $("btn-new-chat"),
  btnHistoryOpen: $("btn-history-open"),
  btnHistoryClose: $("btn-history-close"),
  conversationSidebar: $("conversation-sidebar"),
  conversationBackdrop: $("conversation-backdrop"),
  btnImage: $("btn-image"),
  btnAudio: $("btn-audio"),
  btnVideo: $("btn-video"),
  btnRecord: $("btn-record"),
  btnRecordStop: $("btn-record-stop"),
  recordingTime: $("recording-time"),
  btnCamera: $("btn-camera"),
  btnRealtime: $("btn-realtime"),
  btnRealtimeCamera: $("btn-realtime-camera"),
  btnRealtimeCameraSwitch: $("btn-realtime-camera-switch"),
  btnRealtimeClear: $("btn-realtime-clear"),
  realtimeToggle: $("realtime-toggle"),
  realtimeVadOption: $("realtime-vad-option"),
  realtimeVadToggle: $("realtime-vad-toggle"),
  realtimeVadProfileOption: $("realtime-vad-profile-option"),
  realtimeVadProfile: $("realtime-vad-profile"),
  realtimeStatus: $("realtime-status"),
  realtimeStage: $("realtime-stage"),
  realtimeVideoPreview: $("realtime-video-preview"),
  realtimeMeterBar: $("realtime-meter-bar"),
  realtimeLevelLabel: $("realtime-level-label"),
  realtimeInputCapability: $("realtime-input-capability"),
  realtimeOutputCapability: $("realtime-output-capability"),
  realtimeError: $("realtime-error"),
  realtimeTurns: $("realtime-turns"),
  btnSend: $("btn-send"),
  btnStop: $("btn-stop"),
  modelSettings: $("model-settings"),
  conversationList: $("conversation-list"),
  parameterGrid: $("parameter-grid"),
  parameterAdvanced: $("parameter-advanced"),
  chat: $("chat"),
  attachments: $("attachments"),
  composerError: $("composer-error"),
  msg: $("msg"),
  camPreview: $("cam-preview"),
  fileImage: $("file-image"),
  fileAudio: $("file-audio"),
  fileVideo: $("file-video"),
};

const CONVERSATION_DB = "omni-flow-webui";
const CONVERSATION_STORE = "conversations";
const BACKEND_INSTANCE_KEY = "omni-flow-backend-instance";
const ENTRY_URL_KEY = "omni-flow-entry-url";
const CLIENT_ID_KEY = "omni-flow-browser-client-id";
const DEFAULT_ENTRY_URL = "http://127.0.0.1:8181";
const ENTRY_POLL_MS = 3000;
const CHAT_BOTTOM_THRESHOLD = 72;
const SERVICE_RUNNING_STATE = "running";
const UI_ONLY_PAYLOAD_KEYS = new Set([
  "ui",
  "ui_only",
  "uionly",
  "x_ui",
  "x-ui",
  "advanced",
  "readonly",
  "read_only",
]);

function uid() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") return window.crypto.randomUUID();
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function loadBrowserClientId() {
  try {
    const stored = String(localStorage.getItem(CLIENT_ID_KEY) || "").trim();
    if (/^[A-Za-z0-9._-]{16,128}$/.test(stored)) return stored;
    const created = uid();
    localStorage.setItem(CLIENT_ID_KEY, created);
    return created;
  } catch {
    // Storage can be disabled by browser privacy policy. The page lifetime
    // still gets an independent namespace and never uses a shared session.
    return uid();
  }
}

const BROWSER_CLIENT_ID = loadBrowserClientId();

function newSessionId() {
  return `${BROWSER_CLIENT_ID}.${uid()}`;
}

function rotateConversationSession(conversation) {
  if (!conversation) return newSessionId();
  conversation.sessionId = newSessionId();
  if (conversation.id === state.activeConversationId) {
    state.sessionId = conversation.sessionId;
  }
  return conversation.sessionId;
}

function sessionBelongsToBrowser(sessionId) {
  return String(sessionId || "").startsWith(`${BROWSER_CLIENT_ID}.`);
}

function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

function asNumber(value) {
  if (isFiniteNumber(value)) return value;
  if (typeof value === "string" && value.trim()) {
    const num = Number(value);
    if (Number.isFinite(num)) return num;
  }
  return null;
}

function deepClone(value) {
  if (value === null || value === undefined) return value;
  if (typeof structuredClone === "function") {
    try {
      return structuredClone(value);
    } catch {
      return JSON.parse(JSON.stringify(value));
    }
  }
  return JSON.parse(JSON.stringify(value));
}

function deepMerge(target, source) {
  if (!source || typeof source !== "object") return target;
  for (const [key, value] of Object.entries(source)) {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      if (!target[key] || typeof target[key] !== "object" || Array.isArray(target[key])) target[key] = {};
      deepMerge(target[key], value);
    } else {
      target[key] = value;
    }
  }
  return target;
}

function setByPath(target, path, value) {
  const parts = String(path || "").split(".").filter(Boolean);
  if (!parts.length) return;
  let cursor = target;
  for (const part of parts.slice(0, -1)) {
    if (!cursor[part] || typeof cursor[part] !== "object" || Array.isArray(cursor[part])) cursor[part] = {};
    cursor = cursor[part];
  }
  cursor[parts[parts.length - 1]] = value;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function classToken(value, fallback = "") {
  const token = String(value || "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "");
  return token || fallback;
}

function normalizeMediaUrl(url) {
  try {
    const resolved = new URL(url, window.location.href);
    if (!["http:", "https:", "data:", "blob:"].includes(resolved.protocol)) return "";
    return resolved.href;
  } catch {
    return "";
  }
}

function asBoolean(value) {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  if (typeof value === "string") {
    const lower = value.trim().toLowerCase();
    if (["1", "true", "yes", "on"].includes(lower)) return true;
    if (["0", "false", "no", "off", ""].includes(lower)) return false;
  }
  return Boolean(value);
}

function isPhoneLayout() {
  if (navigator.userAgentData?.mobile === true) return true;
  const coarsePointer = Boolean(window.matchMedia?.("(pointer: coarse)").matches);
  const narrowViewport = Boolean(window.matchMedia?.("(max-width: 600px)").matches);
  const screenWidth = Number(window.screen?.width || 0);
  const screenHeight = Number(window.screen?.height || 0);
  const shortScreenEdge = Math.min(screenWidth, screenHeight);
  // Keep the mobile capture profile while a phone rotates to landscape. The
  // viewport alone becomes wider than 600px on many modern phones.
  return coarsePointer && (narrowViewport || (shortScreenEdge > 0 && shortScreenEdge <= 600));
}

let viewportSyncFrame = null;

function syncMobileViewportHeight() {
  if (viewportSyncFrame !== null) cancelAnimationFrame(viewportSyncFrame);
  viewportSyncFrame = requestAnimationFrame(() => {
    viewportSyncFrame = null;
    const viewportHeight = Number(window.visualViewport?.height || window.innerHeight || 0);
    if (viewportHeight > 0) {
      document.documentElement.style.setProperty(
        "--mobile-viewport-height",
        `${Math.round(viewportHeight)}px`,
      );
    }
  });
}

function normalizePayloadKey(key) {
  return String(key || "").toLowerCase().replace(/[^a-z0-9]+/g, "_");
}

function isUiOnlyKey(key) {
  const normalized = normalizePayloadKey(key);
  return UI_ONLY_PAYLOAD_KEYS.has(normalized) || normalized.startsWith("ui_");
}

function hasUiOnlyPathSegment(path) {
  return String(path || "")
    .split(".")
    .some((segment) => isUiOnlyKey(segment));
}

function sanitizePayloadForOpenAi(value) {
  if (value === undefined) return undefined;
  if (Array.isArray(value)) {
    return value
      .map((item) => sanitizePayloadForOpenAi(item))
      .filter((item) => item !== undefined);
  }
  if (value && typeof value === "object") {
    const out = {};
    for (const [key, inner] of Object.entries(value)) {
      if (isUiOnlyKey(key)) continue;
      const next = sanitizePayloadForOpenAi(inner);
      if (next !== undefined) out[key] = next;
    }
    return out;
  }
  return value;
}

function ensureDomBindings() {
  const missing = Object.entries(els)
    .filter(([, element]) => !element)
    .map(([name]) => name);
  if (missing.length) {
    throw new Error(`Missing required DOM nodes: ${missing.join(", ")}`);
  }
}

ensureDomBindings();

const state = {
  ready: false,
  entryConnected: false,
  allowEntrySwitch: true,
  authRequired: false,
  entryUrl: "",
  catalog: null,
  catalogStatus: null,
  models: [],
  services: [],
  statusByServiceId: {},
  selectedTaskId: "",
  selectedFamilyId: "",
  selectedModelId: "",
  parameterDefs: [],
  parameterValues: {},
  attachmentPolicy: {
    textEnabled: true,
    perKind: {
      image: { enabled: true, min: 0, max: Number.POSITIVE_INFINITY },
      audio: { enabled: true, min: 0, max: Number.POSITIVE_INFINITY },
      video: { enabled: true, min: 0, max: Number.POSITIVE_INFINITY },
    },
    total: { min: 0, max: Number.POSITIVE_INFINITY },
  },
  attachments: [],
  conversations: [],
  activeConversationId: null,
  deletedConversationIds: new Set(),
  clientId: BROWSER_CLIENT_ID,
  sessionId: newSessionId(),
  conversationWriteQueue: Promise.resolve(),
  inflight: null,
  pendingSettingsCommit: null,
  turnDone: null,
  speaking: false,
  activeTab: "resources",
  realtime: false,
  realtimeVad: null,
  realtimeDuplex: null,
  realtimeTransition: 0,
  realtimeTransitioning: false,
  realtimeTransitionQueue: Promise.resolve(),
  realtimeQueue: Promise.resolve(),
  realtimeVideoRequested: false,
  realtimeCameraFacing: "user",
  realtimeVideoRecorder: null,
  realtimePlaybackQueue: Promise.resolve(),
  realtimeAudioElement: null,
  streamAudioPlayer: null,
  realtimeRenderFrame: null,
  chatAutoFollow: true,
  recorder: null,
  recordingStartedAt: 0,
  recordingTimer: null,
  camStream: null,
  camTimer: null,
  showSettings: false,
  showAdvanced: false,
};

function currentConversation() {
  return state.conversations.find((item) => item.id === state.activeConversationId) || null;
}

function selectedModel() {
  return state.models.find((item) => item.id === state.selectedModelId) || null;
}

function modelModalities(model, direction) {
  const capabilities = model?.capabilities && typeof model.capabilities === "object"
    ? model.capabilities
    : {};
  const values = capabilities[`${direction}_modalities`];
  return new Set(Array.isArray(values) ? values.map((item) => String(item).toLowerCase()) : []);
}

function realtimeVideoSupported(model = selectedModel()) {
  return Boolean(
    model?.realtime?.enabled
      && model?.realtime?.video?.enabled
      && modelModalities(model, "input").has("video"),
  );
}

function realtimeAudioConstraints() {
  const supported = navigator.mediaDevices?.getSupportedConstraints?.() || {};
  const processing = selectedModel()?.realtime?.audio_processing || {};
  const constraints = {
    echoCancellation: true,
    noiseSuppression: true,
    // Mobile microphones vary widely in level. Keep browser AGC enabled and
    // apply only a modest bounded software gain downstream.
    autoGainControl: true,
    channelCount: { ideal: 1 },
  };
  // Voice Isolation can suppress quiet or off-axis speech on phones. Models
  // must explicitly opt in instead of enabling it for every mobile device.
  if (processing.voice_isolation === true && supported.voiceIsolation) {
    constraints.voiceIsolation = true;
  }
  if (processing.suppress_local_audio_playback === true && supported.suppressLocalAudioPlayback) {
    constraints.suppressLocalAudioPlayback = true;
  }
  return constraints;
}

function realtimeDeviceProfileOptions(config = {}) {
  const base = config && typeof config === "object" ? config : {};
  const mobile = isPhoneLayout() && base.mobile && typeof base.mobile === "object"
    ? base.mobile
    : {};
  return { ...base, ...mobile };
}

function realtimeCameraConstraints(facingMode = state.realtimeCameraFacing) {
  return {
    // Ask for a normal camera mode and preserve the sensor's delivered aspect
    // ratio. Forcing 9:16 makes several Android rear cameras digitally crop.
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 24, max: 30 },
    facingMode: { ideal: facingMode },
  };
}

async function openFacingCamera(facingMode, releaseCurrent = () => {}) {
  const base = realtimeCameraConstraints(facingMode);
  const exact = { ...base, facingMode: { exact: facingMode } };
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: exact });
  } catch (firstError) {
    // Mobile Safari commonly keeps the camera device exclusive. Release the
    // current track, retry the requested lens, then allow an ideal fallback
    // for browsers that do not implement exact facingMode constraints.
    releaseCurrent();
    try {
      return await navigator.mediaDevices.getUserMedia({ audio: false, video: exact });
    } catch {
      try {
        return await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { ...base, facingMode: { ideal: facingMode } },
        });
      } catch {
        throw firstError;
      }
    }
  }
}

function setRealtimePreviewStream(stream, videoConfig = selectedModel()?.realtime?.video || {}) {
  const track = stream?.getVideoTracks?.()[0];
  const actualFacing = String(track?.getSettings?.().facingMode || "");
  if (["user", "environment"].includes(actualFacing)) state.realtimeCameraFacing = actualFacing;
  els.realtimeVideoPreview.srcObject = stream;
  const mirror = state.realtimeCameraFacing === "user" && videoConfig.mirror_preview !== false;
  els.realtimeVideoPreview.style.transform = track && mirror ? "scaleX(-1)" : "";
  els.realtimeVideoPreview.classList.toggle("hidden", !track);
  els.realtimeStage.classList.toggle("has-video", Boolean(track));
}

function realtimeOutputAudioSupported(model = selectedModel()) {
  return modelModalities(model, "output").has("audio");
}

function realtimeTransportConfig(model = selectedModel()) {
  const realtime = model?.realtime;
  if (!realtime?.enabled) return null;
  const raw = realtime.transport;
  const transport = raw && typeof raw === "object" ? { ...raw } : { mode: String(raw || "") };
  if (transport.mode === "websocket_pcm_f32le") transport.mode = "full_duplex";
  return { ...realtime, ...transport, transportConfig: transport };
}

function continuousRealtimeConfig(model = selectedModel()) {
  const config = realtimeTransportConfig(model);
  return ["full_duplex", "websocket_turns"].includes(config?.mode) ? config : null;
}

function nativeDuplexConfig(model = selectedModel()) {
  const config = continuousRealtimeConfig(model);
  return config?.mode === "full_duplex" ? config : null;
}

function realtimeModeEnabled(model = selectedModel()) {
  return Boolean(continuousRealtimeConfig(model) || realtimeVadEnabled(model));
}

function chatModeEnabled(model = selectedModel()) {
  const capabilities = model?.capabilities && typeof model.capabilities === "object"
    ? model.capabilities
    : {};
  return !asBoolean(capabilities.realtime_only ?? false)
    && asBoolean(capabilities.chat ?? true);
}

function nativeVadSelected(model = selectedModel()) {
  const config = continuousRealtimeConfig(model);
  if (!config) return false;
  const vad = config.vad && typeof config.vad === "object" ? config.vad : {};
  if (String(vad.location || "browser") !== "browser") return false;
  return vad.selectable ? Boolean(els.realtimeVadToggle.checked) : Boolean(vad.enabled);
}

function realtimeVadActive(model = selectedModel()) {
  const config = realtimeTransportConfig(model);
  const vad = config?.vad && typeof config.vad === "object" ? config.vad : {};
  return Boolean(vad.enabled && String(vad.location || "browser") !== "none");
}

function showRealtimeError(message) {
  els.realtimeError.textContent = message ? String(message) : "";
  els.realtimeError.classList.toggle("hidden", !message);
}

function setRealtimeStatus(label, kind = "idle") {
  els.realtimeStatus.textContent = label;
  els.realtimeStatus.className = `realtime-status ${kind}`;
}

function setRealtimeLevel(energy = 0, recording = false) {
  const threshold = selectedRealtimeConfig().energyThreshold;
  const percent = Math.min(100, Math.max(0, (energy / Math.max(threshold * 3, 0.001)) * 100));
  els.realtimeMeterBar.style.width = `${percent}%`;
  if (state.realtime && nativeDuplexConfig() && !nativeVadSelected()) {
    els.realtimeLevelLabel.textContent = "Streaming continuously";
    setRealtimeStatus("Live", "listening");
    return;
  }
  els.realtimeLevelLabel.textContent = !state.realtime
    ? "Microphone is off"
    : recording ? "Speech detected — recording turn" : "Listening for speech";
  if (state.realtime) setRealtimeStatus(recording ? "Speaking" : "Listening", recording ? "speaking" : "listening");
}

function stopRealtimePlayback() {
  const audio = state.realtimeAudioElement;
  state.realtimeAudioElement = null;
  if (!audio) return;
  try { audio.pause(); } catch { /* ignore */ }
  if (typeof audio._omniResolve === "function") audio._omniResolve();
}

function createPcmStreamPlayer() {
  let context = null;
  let nextStartTime = 0;
  let stopped = false;
  let finished = false;
  let playbackEnded = false;
  let closeTimer = null;
  let firstStartTime = null;
  let totalPcmBytes = 0;
  let pcmBlob = null;
  const sources = new Set();
  const energyTimeline = [];
  let format = null;
  let pendingByte = null;

  const closeContext = () => {
    if (closeTimer !== null) window.clearTimeout(closeTimer);
    closeTimer = null;
    if (context && context.state !== "closed") context.close().catch(() => {});
  };
  const completePlayback = () => {
    playbackEnded = true;
    closeContext();
  };
  const stop = () => {
    stopped = true;
    for (const source of sources) {
      try { source.stop(); } catch { /* ignore */ }
    }
    sources.clear();
    completePlayback();
  };
  const finish = () => {
    if (finished) return;
    finished = true;
    stopped = true;
    if (!context || !sources.size) {
      completePlayback();
      return;
    }
    const remainingMs = Math.max(0, nextStartTime - context.currentTime) * 1000;
    closeTimer = window.setTimeout(completePlayback, remainingMs + 1000);
  };
  const append = ({ data, sampleRate, channels = 1, bitDepth = 16, onPlayed = null }) => {
    if (stopped || !(data instanceof Uint8Array) || !data.byteLength) return;
    if (channels !== 1 || bitDepth !== 16 || !Number.isFinite(sampleRate) || sampleRate <= 0) {
      throw new Error("Unsupported streamed TTS audio format");
    }
    if (format && (format.sampleRate !== sampleRate || format.channels !== channels || format.bitDepth !== bitDepth)) {
      throw new Error("Streamed TTS audio format changed mid-response");
    }
    format ||= { sampleRate, channels, bitDepth };
    const pcmPart = data.slice();
    pcmBlob = pcmBlob
      ? new Blob([pcmBlob, pcmPart], { type: "audio/pcm" })
      : new Blob([pcmPart], { type: "audio/pcm" });
    totalPcmBytes += data.byteLength;
    if (pendingByte !== null) {
      const combined = new Uint8Array(data.byteLength + 1);
      combined[0] = pendingByte;
      combined.set(data, 1);
      data = combined;
      pendingByte = null;
    }
    if (data.byteLength % 2) {
      pendingByte = data[data.byteLength - 1];
      data = data.slice(0, -1);
    }
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("Web Audio is unavailable in this browser");
    context ||= new AudioContextClass({ sampleRate });
    const samples = new Int16Array(data.buffer, data.byteOffset, data.byteLength / 2);
    if (!samples.length) return;
    const buffer = context.createBuffer(1, samples.length, sampleRate);
    const output = buffer.getChannelData(0);
    let energySquared = 0;
    for (let index = 0; index < samples.length; index += 1) {
      output[index] = samples[index] / 32768;
      energySquared += output[index] * output[index];
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    sources.add(source);
    source.onended = () => {
      const completedNormally = sources.delete(source);
      try { source.disconnect(); } catch { /* ignore */ }
      if (completedNormally && typeof onPlayed === "function") onPlayed();
      if (finished && !sources.size) completePlayback();
    };
    const startAt = Math.max(context.currentTime + 0.03, nextStartTime);
    firstStartTime ??= startAt;
    energyTimeline.push({
      start: startAt,
      end: startAt + buffer.duration,
      energy: Math.sqrt(energySquared / Math.max(1, samples.length)),
    });
    source.start(startAt);
    nextStartTime = startAt + buffer.duration;
    if (context.state === "suspended") context.resume().catch(() => {});
  };
  const toWavBlob = () => {
    if (!format || !pcmBlob || !totalPcmBytes) return null;
    const wavHeader = new ArrayBuffer(44);
    const view = new DataView(wavHeader);
    const write = (offset, text) => [...text].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
    write(0, "RIFF"); view.setUint32(4, 36 + totalPcmBytes, true); write(8, "WAVE");
    write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, format.channels, true); view.setUint32(24, format.sampleRate, true);
    view.setUint32(28, format.sampleRate * format.channels * (format.bitDepth / 8), true);
    view.setUint16(32, format.channels * (format.bitDepth / 8), true); view.setUint16(34, format.bitDepth, true);
    write(36, "data"); view.setUint32(40, totalPcmBytes, true);
    return new Blob([wavHeader, pcmBlob], { type: "audio/wav" });
  };
  const progress = () => {
    if (!format) return { currentTime: 0, duration: 0, ended: playbackEnded };
    const bytesPerSecond = format.sampleRate * format.channels * (format.bitDepth / 8);
    const duration = totalPcmBytes / bytesPerSecond;
    const elapsed = context && firstStartTime !== null
      ? Math.max(0, context.currentTime - firstStartTime)
      : 0;
    return {
      currentTime: playbackEnded && finished ? duration : Math.min(duration, elapsed),
      duration,
      ended: playbackEnded,
    };
  };
  const referenceEnergy = () => {
    if (!context || context.state === "closed") return 0;
    const now = context.currentTime;
    while (energyTimeline.length && energyTimeline[0].end <= now) {
      energyTimeline.shift();
    }
    const current = energyTimeline.find((item) => item.start <= now && now < item.end);
    return current?.energy || 0;
  };
  return { append, finish, progress, referenceEnergy, stop, toWavBlob };
}

function queueRealtimeAudio(url) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl || state.activeTab !== "realtime" || !realtimeOutputAudioSupported()) return;
  const play = () => new Promise((resolve) => {
    const audio = new Audio(safeUrl);
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (state.realtimeAudioElement === audio) state.realtimeAudioElement = null;
      resolve();
    };
    audio._omniResolve = finish;
    audio.addEventListener("ended", finish, { once: true });
    audio.addEventListener("error", finish, { once: true });
    state.realtimeAudioElement = audio;
    audio.play().catch(finish);
  });
  state.realtimePlaybackQueue = state.realtimePlaybackQueue.then(play, play);
}

function scheduleRenderRealtimeTurns() {
  if (state.realtimeRenderFrame) return;
  state.realtimeRenderFrame = requestAnimationFrame(() => {
    state.realtimeRenderFrame = null;
    renderRealtimeTurns();
  });
}

function partRealtimeAudioButton(url, label) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl) return null;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "realtime-audio-play";
  button.textContent = `▶ ${label}`;
  button.setAttribute("aria-label", `Play ${label.toLowerCase()} audio`);
  const audio = new Audio(safeUrl);
  const reset = () => {
    button.textContent = `▶ ${label}`;
    button.classList.remove("playing");
    if (state.realtimeAudioElement === audio) state.realtimeAudioElement = null;
  };
  audio.addEventListener("ended", reset);
  audio.addEventListener("error", reset);
  button.addEventListener("click", () => {
    if (!audio.paused) {
      audio.pause();
      reset();
      return;
    }
    const previous = state.realtimeAudioElement;
    if (previous && previous !== audio) {
      previous.pause();
      previous._omniResolve?.();
    }
    state.realtimeAudioElement = audio;
    button.textContent = `❚❚ ${label}`;
    button.classList.add("playing");
    audio.play().catch(reset);
  });
  return button;
}

function renderRealtimeTurns() {
  const conversation = currentConversation();
  const turns = [];
  const byId = new Map();
  for (const entry of conversation?.entries || []) {
    if (!entry.realtimeTurn) continue;
    let turn = byId.get(entry.realtimeTurn);
    if (!turn) {
      turn = { id: entry.realtimeTurn, user: null, assistant: null };
      byId.set(entry.realtimeTurn, turn);
      turns.push(turn);
    }
    if (entry.role === "user") turn.user = entry;
    if (entry.role === "assistant") turn.assistant = entry;
  }

  els.realtimeTurns.innerHTML = "";
  if (!turns.length) {
    const empty = document.createElement("div");
    empty.className = "realtime-empty";
    empty.textContent = "Start realtime and speak. Model responses will appear here.";
    els.realtimeTurns.appendChild(empty);
    return;
  }

  const appendMedia = (container, mediaRows, audioLabel) => {
    for (const media of mediaRows || []) {
      const element = media.type === "audio"
        ? partRealtimeAudioButton(media.url, audioLabel)
        : media.type === "video" ? partVideo(media.url) : partImage(media.url);
      if (element) container.appendChild(element);
    }
  };

  turns.forEach((turn, index) => {
    const card = document.createElement("article");
    card.className = "realtime-turn";
    const head = document.createElement("div");
    head.className = "realtime-turn-head";
    const sequence = document.createElement("span");
    sequence.className = "realtime-turn-index";
    sequence.textContent = `Turn ${index + 1}`;
    const time = document.createElement("span");
    time.className = "realtime-turn-time";
    time.textContent = turn.user?.createdAt
      ? new Date(turn.user.createdAt).toLocaleTimeString()
      : "";
    head.append(sequence, time);
    card.appendChild(head);

    const entry = turn.assistant;
    const content = document.createElement("div");
    content.className = "realtime-turn-content";
    appendMedia(content, turn.user?.media, "Input");
    appendMedia(content, entry?.media, "Output");
    if (entry?.text) {
      const textNode = document.createElement("div");
      textNode.textContent = entry.text;
      content.appendChild(textNode);
    }
    if (entry?.error) {
      const errorNode = document.createElement("div");
      errorNode.className = "realtime-turn-error";
      errorNode.textContent = entry.error;
      content.appendChild(errorNode);
    }
    if (entry?.realtimeStatus === "interrupted") {
      const statusNode = document.createElement("div");
      statusNode.className = "realtime-turn-pending";
      statusNode.textContent = "Interrupted";
      content.appendChild(statusNode);
    }
    if (!content.childNodes.length) {
      const pending = document.createElement("span");
      pending.className = "realtime-turn-pending";
      pending.textContent = "Waiting for response…";
      content.appendChild(pending);
    }
    card.appendChild(content);
    els.realtimeTurns.appendChild(card);
  });
  els.realtimeTurns.scrollTop = els.realtimeTurns.scrollHeight;
}

function setMobileHistoryOpen(open) {
  els.conversationSidebar.classList.toggle("mobile-open", open);
  els.conversationBackdrop.classList.toggle("visible", open);
  els.btnHistoryOpen.setAttribute("aria-expanded", String(open));
  document.body.classList.toggle("mobile-history-open", open);
}

async function ensureRealtimeSelection() {
  if (realtimeModeEnabled(selectedModel())) {
    showRealtimeError("");
    return true;
  }
  if (!state.models.length) {
    showRealtimeError("");
    setRealtimeStatus("Connecting", "idle");
    return false;
  }
  const preferred = state.models.find((model) => (
    realtimeModeEnabled(model)
      && model.familyId === state.selectedFamilyId
      && model.taskId === state.selectedTaskId
  ));
  const candidate = preferred || state.models.find((model) => realtimeModeEnabled(model));
  if (!candidate) {
    showRealtimeError("The connected Entry does not advertise a realtime model.");
    setRealtimeStatus("Not supported", "idle");
    return false;
  }
  if (state.inflight) await interrupt();
  if (state.turnDone) await state.turnDone;
  state.selectedFamilyId = candidate.familyId;
  state.selectedTaskId = candidate.taskId;
  state.selectedModelId = candidate.id;
  const conversation = currentConversation();
  if (conversation?.entries?.length) await startNewConversation();
  else syncSelection(true);
  showRealtimeError("");
  return true;
}

function isChatNearBottom() {
  return els.chat.scrollHeight - els.chat.scrollTop - els.chat.clientHeight <= CHAT_BOTTOM_THRESHOLD;
}

function scrollChatToBottom(force = false) {
  if (!force && !state.chatAutoFollow) return;
  els.chat.scrollTop = els.chat.scrollHeight;
  state.chatAutoFollow = true;
}

els.chat.addEventListener("wheel", (event) => {
  if (event.deltaY < 0) state.chatAutoFollow = false;
}, { passive: true });

els.chat.addEventListener("scroll", () => {
  state.chatAutoFollow = isChatNearBottom();
}, { passive: true });

function showComposerError(message) {
  if (!message) {
    els.composerError.textContent = "";
    els.composerError.classList.add("hidden");
    return;
  }
  els.composerError.textContent = message;
  els.composerError.classList.remove("hidden");
}

async function copyText(text, hint = "Copied") {
  try {
    await navigator.clipboard.writeText(String(text || ""));
    showComposerError(hint);
    window.setTimeout(() => {
      if (els.composerError.textContent === hint) showComposerError("");
    }, 1300);
  } catch (error) {
    showComposerError(`Copy failed: ${error.message || error}`);
  }
}

const MODE_LOCK_MESSAGE = "Mode is fixed for this conversation. Start a new chat to change it.";

function conversationModeLocked(conversation = currentConversation()) {
  return Boolean(conversation && (conversation.modeLocked || (Array.isArray(conversation.entries) && conversation.entries.length)));
}

function lockConversationMode(conversation = currentConversation()) {
  if (!conversation || conversationModeLocked(conversation)) return;
  conversation.modeLocked = true;
  conversation.settings = {
    ...(conversation.settings || {}),
    taskId: state.selectedTaskId,
    familyId: state.selectedFamilyId,
    modelId: state.selectedModelId,
    parameterValues: { ...state.parameterValues },
  };
  conversation.model = state.selectedModelId;
  conversation.modelFamily = state.selectedFamilyId;
  els.familySelect.disabled = true;
  els.familySelect.title = selectedFamilyModels().length > 1 ? MODE_LOCK_MESSAGE : "Model Family";
  els.taskSelect.disabled = true;
  els.modeSelect.disabled = true;
  renderEmptyState();
}

function makeChoicePill(label, active, onClick, disabled = false, options = {}) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `choice-pill${options.tab ? " mode-tab" : ""}${active ? " active" : ""}`;
  button.textContent = label;
  button.disabled = disabled;
  if (options.tab) {
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(active));
  }
  if (disabled) button.title = options.disabledTitle || MODE_LOCK_MESSAGE;
  button.addEventListener("click", () => {
    if (!conversationModeLocked()) onClick();
  });
  return button;
}

function selectedFamilyModels() {
  return state.models.filter((model) => model.familyId === state.selectedFamilyId);
}

function selectionDescription() {
  const model = selectedModel();
  return String(model?.description || "").trim();
}

function renderSelectionUi(controls, description) {
  controls.innerHTML = "";
  controls.removeAttribute("role");
  controls.removeAttribute("aria-label");
  description.textContent = selectionDescription();
  const familyTasks = tasksForFamily(state.selectedFamilyId);
  const familyModels = selectedFamilyModels();
  if (familyModels.length <= 1) return;

  const locked = conversationModeLocked();
  if (locked) {
    const hint = document.createElement("span");
    hint.className = "selection-lock-hint";
    hint.textContent = MODE_LOCK_MESSAGE;
    controls.appendChild(hint);
  }

  if (familyTasks.length > 1) {
    for (const task of familyTasks) {
      controls.appendChild(makeChoicePill(task.label, task.id === state.selectedTaskId, () => {
        state.selectedTaskId = task.id;
        syncSelection(true);
      }, locked));
    }
  }

  const taskModels = modelsForTaskFamily(state.selectedTaskId, state.selectedFamilyId);
  if (taskModels.length > 1) {
    if (familyTasks.length <= 1) {
      controls.setAttribute("role", "tablist");
      controls.setAttribute("aria-label", "Inference mode");
    }
    if (controls.childElementCount) {
      const divider = document.createElement("span");
      divider.className = "selection-divider";
      divider.setAttribute("aria-hidden", "true");
      controls.appendChild(divider);
    }
    for (const model of taskModels) {
      const available = modelIsAvailable(model);
      controls.appendChild(makeChoicePill(model.modeLabel, model.id === state.selectedModelId, () => {
        state.selectedModelId = model.id;
        renderModeSelect(model.id, state.parameterValues);
        persistActiveConversationSettings(true);
        renderFamilyStatus();
        renderEmptyState();
        updateSendState();
      }, locked || !available, {
        tab: true,
        disabledTitle: locked ? MODE_LOCK_MESSAGE : "This configured mode is not served by the active backend.",
      }));
    }
  }
}

function renderEmptyState() {
  const hasMessage = els.chat.querySelector(".msg") !== null;
  const existing = els.chat.querySelector(".chat-empty");
  const hasModeChoice = selectedFamilyModels().length > 1;
  if (hasMessage) {
    // A conversation is mode-locked after its first turn. A new conversation
    // exposes the configured mode tabs again.
    els.composerModebar.classList.add("hidden");
    els.composerSelectionControls.innerHTML = "";
    els.composerSelectionDescription.textContent = "";
    if (existing) existing.remove();
    return;
  }
  renderSelectionUi(els.composerSelectionControls, els.composerSelectionDescription);
  els.composerModebar.classList.toggle("hidden", !hasModeChoice);
  if (existing) existing.remove();
  const node = document.createElement("div");
  node.className = "chat-empty";
  const h3 = document.createElement("h3");
  const family = normalizeFamilyRows().find((item) => item.id === state.selectedFamilyId);
  h3.textContent = family ? `How can ${family.label} help?` : "How can I help?";
  const p = document.createElement("p");
  p.textContent = hasModeChoice
    ? "Choose a mode to start this conversation."
    : "This model is ready for a new conversation.";
  node.append(h3, p);
  els.chat.appendChild(node);
}

function openConversationDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(CONVERSATION_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(CONVERSATION_STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function loadStoredConversations() {
  const db = await openConversationDb();
  return await new Promise((resolve, reject) => {
    const req = db.transaction(CONVERSATION_STORE).objectStore(CONVERSATION_STORE).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

function queueConversationWrite(operation) {
  state.conversationWriteQueue = state.conversationWriteQueue.then(operation, operation);
  return state.conversationWriteQueue;
}

async function persistConversation(conversation) {
  if (!conversation || state.deletedConversationIds.has(conversation.id)) return;
  await queueConversationWrite(async () => {
    if (state.deletedConversationIds.has(conversation.id) || !state.conversations.includes(conversation)) return;
    try {
      const db = await openConversationDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(CONVERSATION_STORE, "readwrite");
        tx.objectStore(CONVERSATION_STORE).put(conversation);
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch (error) {
      console.warn("persist conversation failed", error);
    }
  });
}

async function removeStoredConversation(id) {
  await queueConversationWrite(async () => {
    try {
      const db = await openConversationDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(CONVERSATION_STORE, "readwrite");
        tx.objectStore(CONVERSATION_STORE).delete(id);
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch (error) {
      console.warn("remove conversation failed", error);
    }
  });
}

async function clearStoredConversations() {
  await queueConversationWrite(async () => {
    try {
      const db = await openConversationDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(CONVERSATION_STORE, "readwrite");
        tx.objectStore(CONVERSATION_STORE).clear();
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch (error) {
      console.warn("clear conversation failed", error);
    }
  });
}

function makeConversation() {
  const now = Date.now();
  return {
    id: uid(),
    sessionId: newSessionId(),
    title: "New conversation",
    createdAt: now,
    updatedAt: now,
    entries: [],
    settings: {
      taskId: state.selectedTaskId,
      familyId: state.selectedFamilyId,
      modelId: state.selectedModelId,
      parameterValues: { ...state.parameterValues },
    },
    model: state.selectedModelId,
    modelFamily: state.selectedFamilyId,
    parameters: { ...state.parameterValues },
  };
}

function messageTitle(message, attachments = []) {
  const textPart = Array.isArray(message.content)
    ? message.content.find((item) => item.type === "text" && item.text)
    : null;
  const text = textPart ? String(textPart.text).trim() : "";
  if (text) return text.length > 42 ? `${text.slice(0, 42)}...` : text;
  if (attachments.length) {
    const names = attachments.map((item) => item.name).join(", ");
    return names.length > 42 ? `${names.slice(0, 42)}...` : names;
  }
  return "Multimodal conversation";
}

function renderConversationList() {
  els.conversationList.innerHTML = "";
  const sorted = [...state.conversations].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const conv of sorted) {
    const row = document.createElement("div");
    row.className = `conversation-item${conv.id === state.activeConversationId ? " active" : ""}`;

    const open = document.createElement("button");
    open.className = "conversation-open";
    open.type = "button";
    const title = document.createElement("span");
    title.className = "conversation-title";
    title.textContent = conv.title || "Untitled";
    const time = document.createElement("span");
    time.className = "conversation-time";
    time.textContent = new Date(conv.updatedAt).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    open.append(title, time);
    open.addEventListener("click", () => {
      setMobileHistoryOpen(false);
      void switchConversation(conv.id);
    });

    const del = document.createElement("button");
    del.className = "conversation-delete";
    del.type = "button";
    del.textContent = "×";
    del.title = "Delete conversation";
    del.addEventListener("click", (event) => {
      event.stopPropagation();
      void deleteConversation(conv.id);
    });

    row.append(open, del);
    els.conversationList.appendChild(row);
  }
}

function partImage(url) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl) return null;
  const img = document.createElement("img");
  img.src = safeUrl;
  img.className = "attach-thumb";
  img.loading = "lazy";
  img.alt = "Image";
  img.addEventListener("click", () => {
    window.open(safeUrl, "_blank", "noopener,noreferrer");
  });
  return img;
}

function partAudio(url) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl) return null;
  const el = document.createElement("audio");
  el.src = safeUrl;
  el.controls = true;
  el.preload = "metadata";
  el.setAttribute("aria-label", "Audio attachment");
  el.className = "attach-audio";
  return el;
}

function partVideo(url) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl) return null;
  const el = document.createElement("video");
  el.src = safeUrl;
  el.controls = true;
  el.preload = "metadata";
  el.playsInline = true;
  el.setAttribute("aria-label", "Video attachment");
  el.className = "attach-video";
  return el;
}

function appendErrorPanel(body, error, label = "Error") {
  if (!error) return null;
  const panel = document.createElement("div");
  panel.className = "message-error-panel";
  const heading = document.createElement("div");
  heading.className = "message-error-title";
  heading.textContent = label;
  const content = document.createElement("pre");
  content.textContent = String(error);
  panel.append(heading, content);
  body.appendChild(panel);
  return panel;
}

function partAction(value) {
  if (!value || typeof value !== "object" || !Array.isArray(value.actions) || !value.actions.length) return null;
  const horizon = Number(value.action_horizon || value.actions.length);
  const dimension = Number(value.action_dim || (Array.isArray(value.actions[0]) ? value.actions[0].length : 0));
  const card = document.createElement("article");
  card.className = "action-card";
  const head = document.createElement("div");
  head.className = "action-card-head";
  const title = document.createElement("strong");
  title.textContent = "Action chunk";
  const shape = document.createElement("span");
  shape.textContent = `${horizon} × ${dimension}${value.normalized ? " normalized" : " physical"}`;
  head.append(title, shape);
  card.appendChild(head);

  const viewport = document.createElement("div");
  viewport.className = "action-table-viewport";
  const table = document.createElement("table");
  table.className = "action-table";
  const tableHead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  ["step", ...Array.from({ length: dimension }, (_, index) => `a${index}`)].forEach((label) => {
    const cell = document.createElement("th");
    cell.textContent = label;
    headerRow.appendChild(cell);
  });
  tableHead.appendChild(headerRow);
  const body = document.createElement("tbody");
  value.actions.forEach((row, index) => {
    const tr = document.createElement("tr");
    const step = document.createElement("td");
    step.textContent = String(index);
    tr.appendChild(step);
    (Array.isArray(row) ? row : []).forEach((item) => {
      const cell = document.createElement("td");
      const numeric = Number(item);
      cell.textContent = Number.isFinite(numeric) ? numeric.toPrecision(7) : String(item);
      tr.appendChild(cell);
    });
    body.appendChild(tr);
  });
  table.append(tableHead, body);
  viewport.appendChild(table);
  card.appendChild(viewport);

  const metadata = value.metadata && typeof value.metadata === "object" ? value.metadata : {};
  if (Object.keys(metadata).length) {
    const details = document.createElement("details");
    details.className = "action-metadata";
    const summary = document.createElement("summary");
    summary.textContent = "Metadata";
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(metadata, null, 2);
    details.append(summary, pre);
    card.appendChild(details);
  }
  return card;
}

function addMsg(role, parts = []) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = role === "user" ? "you" : "assistant";

  const body = document.createElement("div");
  const mediaParts = parts.filter(Boolean);
  body.className = mediaParts.length ? "body has-media" : "body";
  for (const part of mediaParts) body.appendChild(part);

  const text = document.createElement("div");
  text.className = "text";
  body.appendChild(text);

  wrap.append(meta, body);
  els.chat.appendChild(wrap);
  renderEmptyState();
  scrollChatToBottom();
  return { wrap, body, text };
}

function createReasoningPanel() {
  const details = document.createElement("details");
  details.className = "reasoning-panel";
  details.open = true;
  const summary = document.createElement("summary");
  summary.textContent = "Thinking";
  const content = document.createElement("div");
  content.className = "reasoning-content cursor";
  details.append(summary, content);
  return { details, summary, content };
}

function renderConversation(conversation) {
  els.chat.innerHTML = "";
  for (const entry of conversation?.entries || []) {
    const mediaParts = (entry.media || [])
      .map((item) => {
        if (item.type === "audio") return partAudio(item.url);
        if (item.type === "video") return partVideo(item.url);
        return partImage(item.url);
      })
      .filter(Boolean);
    const bubble = addMsg(entry.role, mediaParts);
    bubble.text.textContent = entry.text || "";
    for (const action of entry.actions || []) {
      const actionNode = partAction(action);
      if (actionNode) {
        bubble.body.classList.add("has-action");
        bubble.body.insertBefore(actionNode, bubble.text);
      }
    }
    if (entry.reasoning) {
      const panel = createReasoningPanel();
      panel.content.textContent = entry.reasoning;
      panel.content.classList.remove("cursor");
      panel.summary.textContent = "Thought process";
      panel.details.open = false;
      bubble.body.insertBefore(panel.details, bubble.text);
    }
    if (entry.error) appendErrorPanel(bubble.body, entry.error);
  }
  renderEmptyState();
  scrollChatToBottom(true);
  scheduleRenderRealtimeTurns();
}

function modelsForTaskFamily(taskId, familyId) {
  return state.models
    .filter((item) => item.taskId === taskId && item.familyId === familyId)
    .sort((left, right) => left.order - right.order);
}

function normalizeModel(model) {
  const row = { ...(model || {}) };
  row.id = String(row.id || "").trim();
  row.taskId = String(row.task || "default").trim() || "default";
  row.taskLabel = String(row.task_label || row.task || "default");
  row.familyId = String(row.family || row.id || "").trim() || row.id;
  row.familyLabel = String(row.family_label || row.family || row.id || "");
  row.modeId = String(row.mode || "default").trim() || "default";
  row.modeLabel = String(row.mode_label || row.mode || "Default");
  row.order = Number.isFinite(Number(row.order)) ? Number(row.order) : Number.MAX_SAFE_INTEGER;
  row.description = String(row.description || "").trim();
  row.task_description = String(row.task_description || "").trim();
  row.mode_description = String(row.mode_description || "").trim();
  const capabilities = row.capabilities && typeof row.capabilities === "object" ? row.capabilities : {};
  row.multiTurn = asBoolean(capabilities.multi_turn ?? row.multi_turn ?? true);
  row.realtime = row.realtime && typeof row.realtime === "object" ? row.realtime : { enabled: false, vad: { enabled: false }, video: { enabled: false } };
  row.parameters = Array.isArray(row.parameters) ? row.parameters : [];
  return row;
}

function normalizeTaskRows() {
  if (state.catalog && Array.isArray(state.catalog.tasks) && state.catalog.tasks.length) {
    return state.catalog.tasks.map((task) => ({
      id: String(task.id || "default") || "default",
      label: String(task.label || task.id || "default"),
    }));
  }
  const map = new Map();
  for (const model of state.models) {
    if (!map.has(model.taskId)) map.set(model.taskId, model.taskLabel || model.taskId);
  }
  if (!map.size) map.set("default", "Default");
  return [...map.entries()].map(([id, label]) => ({ id, label }));
}

function normalizeFamilyRows() {
  const map = new Map();
  for (const model of state.models) {
    if (!map.has(model.familyId)) map.set(model.familyId, model.familyLabel || model.familyId);
  }
  return [...map.entries()].map(([id, label]) => ({ id, label }));
}

function tasksForFamily(familyId) {
  const familyModels = state.models
    .filter((model) => model.familyId === familyId)
    .sort((left, right) => left.order - right.order);
  const labels = new Map(normalizeTaskRows().map((task) => [task.id, task.label]));
  const tasks = [];
  const seen = new Set();
  for (const model of familyModels) {
    if (seen.has(model.taskId)) continue;
    seen.add(model.taskId);
    tasks.push({ id: model.taskId, label: labels.get(model.taskId) || model.taskLabel || model.taskId });
  }
  return tasks;
}

function paramKind(parameter) {
  const type = String(parameter.type || "").toLowerCase();
  const widget = String(parameter.widget || parameter.ui || "").toLowerCase();
  if (type === "textarea" || widget === "textarea") return "textarea";
  if (type === "slider" || widget === "slider" || widget === "range" || parameter.slider === true) return "slider";
  if (type === "enum" || Array.isArray(parameter.options) || Array.isArray(parameter.enum)) return "enum";
  if (type === "integer") return "integer";
  if (type === "number") return "number";
  if (type === "boolean") return "boolean";
  return "string";
}

function normalizeParam(parameter) {
  const options = Array.isArray(parameter.options)
    ? parameter.options
    : Array.isArray(parameter.enum)
    ? parameter.enum
    : [];
  const uiConfig = parameter && typeof parameter.ui === "object" ? parameter.ui : {};
  return {
    ...parameter,
    id: String(parameter.id || "").trim(),
    label: String(parameter.label || parameter.id || ""),
    description: String(parameter.description || ""),
    kind: paramKind(parameter),
    options: options.map((item) => {
      if (item && typeof item === "object" && "value" in item) {
        return { value: item.value, label: String(item.label ?? item.value), description: String(item.description || "") };
      }
      return { value: item, label: String(item), description: "" };
    }),
    requestPath: String(parameter.request_path || parameter.requestPath || parameter.id || "").trim() || String(parameter.id || ""),
    readonly: asBoolean(parameter.readonly ?? parameter.read_only ?? uiConfig.readonly ?? uiConfig.read_only),
    advanced: asBoolean(parameter.advanced ?? uiConfig.advanced),
    min: asNumber(parameter.min),
    max: asNumber(parameter.max),
    step: asNumber(parameter.step),
  };
}

function coerceParamValue(parameter, rawValue) {
  if (rawValue === undefined || rawValue === null || rawValue === "") return parameter.default;
  if (parameter.kind === "boolean") {
    return asBoolean(rawValue);
  }
  if (parameter.kind === "integer") {
    const val = Number.parseInt(String(rawValue), 10);
    if (!Number.isFinite(val)) return parameter.default;
    let out = val;
    if (isFiniteNumber(parameter.min)) out = Math.max(parameter.min, out);
    if (isFiniteNumber(parameter.max)) out = Math.min(parameter.max, out);
    return out;
  }
  if (parameter.kind === "number" || parameter.kind === "slider") {
    const val = Number.parseFloat(String(rawValue));
    if (!Number.isFinite(val)) return parameter.default;
    let out = val;
    if (isFiniteNumber(parameter.min)) out = Math.max(parameter.min, out);
    if (isFiniteNumber(parameter.max)) out = Math.min(parameter.max, out);
    return out;
  }
  return rawValue;
}

function extractRange(constraints, names) {
  let min = null;
  let max = null;
  for (const name of names) {
    if (!name) continue;
    const nested = constraints[name];
    if (nested && typeof nested === "object") {
      if (min === null) min = asNumber(nested.min ?? nested.minimum ?? nested.min_count);
      if (max === null) max = asNumber(nested.max ?? nested.maximum ?? nested.max_count);
    }
    if (min === null) min = asNumber(constraints[`min_${name}`] ?? constraints[`${name}_min`] ?? constraints[`min_${name}_count`]);
    if (max === null) max = asNumber(constraints[`max_${name}`] ?? constraints[`${name}_max`] ?? constraints[`max_${name}_count`]);
  }
  return { min, max };
}

function deriveAttachmentPolicy(model) {
  const capabilities = model && typeof model.capabilities === "object" ? model.capabilities : {};
  const constraints = model && typeof model.constraints === "object" ? model.constraints : {};
  const rawModalities = Array.isArray(capabilities.input_modalities)
    ? capabilities.input_modalities
    : Array.isArray(model?.input_modalities)
    ? model.input_modalities
    : [];
  const modalities = new Set(rawModalities.map((item) => String(item || "").toLowerCase()));

  const policy = {
    textEnabled: modalities.has("text"),
    perKind: {
      image: { enabled: modalities.has("image"), min: 0, max: Number.POSITIVE_INFINITY },
      audio: { enabled: modalities.has("audio"), min: 0, max: Number.POSITIVE_INFINITY },
      video: { enabled: modalities.has("video"), min: 0, max: Number.POSITIVE_INFINITY },
    },
    total: { min: 0, max: Number.POSITIVE_INFINITY },
  };

  const totalRange = extractRange(constraints, ["attachments", "attachment", "files", "inputs"]);
  const attachmentConstraints = constraints.attachments && typeof constraints.attachments === "object"
    ? constraints.attachments
    : constraints;
  const imageRange = extractRange(attachmentConstraints, ["image", "images"]);
  const audioRange = extractRange(attachmentConstraints, ["audio", "audios"]);
  const videoRange = extractRange(attachmentConstraints, ["video", "videos"]);

  if (totalRange.min !== null) policy.total.min = Math.max(0, totalRange.min);
  if (totalRange.max !== null) policy.total.max = Math.max(0, totalRange.max);

  if (imageRange.min !== null) policy.perKind.image.min = Math.max(0, imageRange.min);
  if (imageRange.max !== null) policy.perKind.image.max = Math.max(0, imageRange.max);

  if (audioRange.min !== null) policy.perKind.audio.min = Math.max(0, audioRange.min);
  if (audioRange.max !== null) policy.perKind.audio.max = Math.max(0, audioRange.max);

  if (videoRange.min !== null) policy.perKind.video.min = Math.max(0, videoRange.min);
  if (videoRange.max !== null) policy.perKind.video.max = Math.max(0, videoRange.max);

  if (policy.total.max < policy.total.min) policy.total.max = policy.total.min;
  for (const kind of ["image", "audio", "video"]) {
    if (policy.perKind[kind].max < policy.perKind[kind].min) policy.perKind[kind].max = policy.perKind[kind].min;
  }

  return policy;
}

function attachmentCounts(includeChainedArtifact = false) {
  const counts = { image: 0, audio: 0, video: 0 };
  for (const item of state.attachments) {
    if (Object.prototype.hasOwnProperty.call(counts, item.kind)) counts[item.kind] += 1;
  }
  if (includeChainedArtifact) {
    const chained = latestEditArtifact();
    if (chained && Object.prototype.hasOwnProperty.call(counts, chained.type)) {
      counts[chained.type] += 1;
    }
  }
  return counts;
}

function validateAttachments(forSend = false) {
  const errors = [];
  // An edit continuation has one effective media input even when the user
  // does not upload it again: buildUserMessage injects the latest artifact
  // from the same model/session.  Count that artifact for send validation so
  // manifests can truthfully require one input on the first edit turn.
  const counts = attachmentCounts(forSend);
  const policy = state.attachmentPolicy;

  for (const kind of ["image", "audio", "video"]) {
    const conf = policy.perKind[kind];
    const actual = counts[kind] || 0;
    if (!conf.enabled && actual > 0) errors.push(`Current mode does not support ${kind} attachments.`);
    if (actual < conf.min) errors.push(`Current mode requires at least ${conf.min} ${kind} attachment(s).`);
    if (actual > conf.max) errors.push(`Current mode allows at most ${conf.max} ${kind} attachment(s).`);
  }

  const total = counts.image + counts.audio + counts.video;
  if (total < policy.total.min) errors.push(`At least ${policy.total.min} attachment(s) required by current mode.`);
  if (total > policy.total.max) errors.push(`Current mode allows at most ${policy.total.max} total attachment(s).`);

  if (forSend && !policy.textEnabled && els.msg.value.trim()) {
    errors.push("Current mode does not accept text input. Clear text and send media only.");
  }

  return errors;
}

function addAttachmentGuard(kind) {
  const policy = state.attachmentPolicy;
  const counts = attachmentCounts();
  const conf = policy.perKind[kind];
  if (!conf.enabled) return `Current mode does not support ${kind} input.`;
  if (counts[kind] >= conf.max) return `${kind} attachment limit reached (max ${conf.max}).`;
  if (state.attachments.length >= policy.total.max) return `Total attachment limit reached (max ${policy.total.max}).`;
  return "";
}

function updateRecorderControl() {
  const recording = Boolean(state.recorder?.recording);
  els.btnRecordStop.classList.toggle("hidden", !recording);
  els.btnRecordStop.disabled = !recording;
  els.btnRecord.classList.toggle("recording", recording);
  if (!recording) {
    if (state.recordingTimer) window.clearInterval(state.recordingTimer);
    state.recordingTimer = null;
    state.recordingStartedAt = 0;
    els.recordingTime.textContent = "00:00";
    return;
  }
  const updateTime = () => {
    const elapsed = Math.max(0, Math.floor((Date.now() - state.recordingStartedAt) / 1000));
    const minutes = String(Math.floor(elapsed / 60)).padStart(2, "0");
    const seconds = String(elapsed % 60).padStart(2, "0");
    els.recordingTime.textContent = `${minutes}:${seconds}`;
  };
  updateTime();
  if (state.recordingTimer) window.clearInterval(state.recordingTimer);
  state.recordingTimer = window.setInterval(updateTime, 1000);
}

function stopRecorderCapture() {
  if (!state.recorder) return;
  els.btnRecordStop.disabled = true;
  try {
    void state.recorder.stop();
    updateRecorderControl();
  } catch {
    state.recorder = null;
    updateRecorderControl();
  }
}

function stopCameraCapture(removeLiveFrame = true) {
  if (state.camTimer) {
    window.clearInterval(state.camTimer);
    state.camTimer = null;
  }
  if (state.camStream) {
    state.camStream.getTracks().forEach((track) => track.stop());
    state.camStream = null;
  }
  els.camPreview.srcObject = null;
  els.camPreview.classList.add("hidden");
  els.btnCamera.classList.remove("on");
  if (removeLiveFrame) {
    state.attachments = state.attachments.filter((item) => item.name !== "live-frame");
    renderAttachments();
  }
}

function renderTaskSelectors() {
  const tasks = tasksForFamily(state.selectedFamilyId);
  const validTask = new Set(tasks.map((item) => item.id));
  if (!validTask.has(state.selectedTaskId)) state.selectedTaskId = tasks[0] ? tasks[0].id : "default";

  els.taskSegmented.innerHTML = "";
  for (const task of tasks) {
    const button = document.createElement("button");
    button.className = `seg-btn${task.id === state.selectedTaskId ? " active" : ""}`;
    button.type = "button";
    button.textContent = task.label;
    button.addEventListener("click", () => {
      if (task.id === state.selectedTaskId) return;
      state.selectedTaskId = task.id;
      syncSelection(true);
    });
    els.taskSegmented.appendChild(button);
  }

  els.taskSelect.innerHTML = "";
  for (const task of tasks) {
    const option = document.createElement("option");
    option.value = task.id;
    option.textContent = task.label;
    els.taskSelect.appendChild(option);
  }
  els.taskSelect.value = state.selectedTaskId;
  els.taskSelect.disabled = conversationModeLocked();
}

function serviceEndpointsOk(row) {
  return Boolean(row?.health?.ok && row?.models?.ok);
}

function familyServiceState(familyId) {
  if (!familyId || !state.catalogStatus) return "unknown";
  const familyModels = state.models.filter((model) => model.familyId === familyId);
  const familyIds = new Set(familyModels.map((model) => String(model.id)));
  let explicitFailure = false;

  for (const model of familyModels) {
    const row = model.service_id ? state.statusByServiceId[model.service_id] : null;
    if (!row) continue;
    const remoteIds = Array.isArray(row.models?.remote_model_ids)
      ? row.models.remote_model_ids.map(String)
      : [];
    if (serviceEndpointsOk(row) && remoteIds.some((id) => familyIds.has(id))) return "running";
    if (["stopped", "unhealthy", "mismatch"].includes(String(row.status || ""))) explicitFailure = true;
    if (row.models?.ok && !remoteIds.some((id) => familyIds.has(id))) explicitFailure = true;
  }
  return explicitFailure ? "stopped" : "unknown";
}

function familyIsRunning(familyId) {
  return familyServiceState(familyId) === SERVICE_RUNNING_STATE;
}

function modelIsAvailable(model) {
  if (!model || !state.catalogStatus) return true;
  const row = model.service_id ? state.statusByServiceId[model.service_id] : null;
  if (!row) return true;
  const remoteIds = Array.isArray(row.models?.remote_model_ids)
    ? row.models.remote_model_ids.map(String)
    : [];
  return serviceEndpointsOk(row) && remoteIds.includes(String(model.id));
}

function renderFamilyStatus() {
  const familyState = familyServiceState(state.selectedFamilyId);
  const picker = els.familySelect.closest(".family-picker");
  picker.classList.remove("status-running", "status-stopped", "status-unknown");
  picker.classList.add(`status-${familyState}`);
}

function modelStatusText() {
  const model = selectedModel();
  if (model) return `${model.familyLabel || model.id} · ${model.modeLabel || model.id}`;
  return state.entryConnected ? "Connected · No model available" : "";
}

function renderEntryConnectionUI() {
  const connected = state.entryConnected;
  const locked = !state.allowEntrySwitch;
  els.entryUrl.disabled = connected || locked;
  els.entryUrl.value = connected ? modelStatusText() : (state.entryUrl || DEFAULT_ENTRY_URL);
  els.entryUrl.title = connected
    ? (selectedModel()?.id || "Entry connected, but no model is available")
    : (locked ? "Entry URL switching is disabled (OMNI_WEBUI_ALLOW_ENTRY_SWITCH=0)" : "OmniFlow Entry URL");
  els.entryStatusDot.classList.toggle("connected", connected);
  els.btnEntryConnect.textContent = connected ? "Disconnect" : "Connect";
  els.btnEntryConnect.setAttribute("aria-pressed", String(connected));
}

function renderModelStatus() {
  const model = selectedModel();
  if (model) {
    els.modelStatusLabel.textContent = `${model.familyLabel || model.id} · ${model.modeLabel || model.id}`;
    els.modelStatusLabel.title = model.id;
  } else {
    els.modelStatusLabel.textContent = state.ready ? "No model available" : "Connecting to Entry…";
    els.modelStatusLabel.title = "";
  }
  renderEntryConnectionUI();
}

function renderFamilySelect(preferred = "") {
  const families = normalizeFamilyRows();
  const valid = new Set(families.map((item) => item.id));
  if (preferred && valid.has(preferred)) state.selectedFamilyId = preferred;
  if (!valid.has(state.selectedFamilyId)) state.selectedFamilyId = families[0] ? families[0].id : "";

  els.familySelect.innerHTML = "";
  if (!families.length) {
    const option = document.createElement("option");
    option.textContent = "Waiting for Entry...";
    els.familySelect.appendChild(option);
  }
  for (const family of families) {
    const option = document.createElement("option");
    option.value = family.id;
    option.textContent = family.label;
    els.familySelect.appendChild(option);
  }
  if (state.selectedFamilyId) els.familySelect.value = state.selectedFamilyId;
  const locked = conversationModeLocked();
  els.familySelect.disabled = locked || !families.length;
  els.familySelect.title = locked && selectedFamilyModels().length > 1 ? MODE_LOCK_MESSAGE : "Model Family";
  renderFamilyStatus();
  renderModelStatus();
}

function renderModeSelect(preferredModel = "", preferredParams = null) {
  const candidates = modelsForTaskFamily(state.selectedTaskId, state.selectedFamilyId);
  const valid = new Set(candidates.map((item) => item.id));
  if (preferredModel && valid.has(preferredModel)) state.selectedModelId = preferredModel;
  if (!valid.has(state.selectedModelId)) state.selectedModelId = candidates[0] ? candidates[0].id : "";

  els.modeSelect.innerHTML = "";
  for (const model of candidates) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = model.modeLabel;
    els.modeSelect.appendChild(option);
  }
  if (state.selectedModelId) els.modeSelect.value = state.selectedModelId;
  els.modeSelect.disabled = conversationModeLocked();

  const model = selectedModel();
  if (model) {
    state.parameterDefs = model.parameters.map(normalizeParam).filter((item) => item.id);
    const values = {};
    for (const parameter of state.parameterDefs) {
      const hasSaved = preferredParams && Object.prototype.hasOwnProperty.call(preferredParams, parameter.id);
      const baseValue = hasSaved ? preferredParams[parameter.id] : parameter.default;
      values[parameter.id] = coerceParamValue(parameter, baseValue);
    }
    state.parameterValues = values;
    state.attachmentPolicy = deriveAttachmentPolicy(model);
  } else {
    state.parameterDefs = [];
    state.parameterValues = {};
    state.attachmentPolicy = deriveAttachmentPolicy(null);
  }

  renderParameterPanels();
  updateMediaButtons();
  renderModelStatus();
  renderEmptyState();
}

function renderParameterField(parameter) {
  const field = document.createElement("div");
  field.className = `parameter-field${parameter.readonly ? " readonly" : ""}`;

  const top = document.createElement("div");
  top.className = "parameter-top";
  const label = document.createElement("label");
  label.textContent = parameter.label || parameter.id;
  const tags = document.createElement("div");
  tags.className = "parameter-tags";
  if (parameter.advanced) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "advanced";
    tags.appendChild(tag);
  }
  if (parameter.readonly) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "readonly";
    tags.appendChild(tag);
  }
  top.append(label, tags);
  field.appendChild(top);

  if (parameter.description) {
    const desc = document.createElement("p");
    desc.className = "parameter-desc";
    desc.textContent = parameter.description;
    field.appendChild(desc);
  }

  const onCommit = (value) => {
    state.parameterValues[parameter.id] = coerceParamValue(parameter, value);
    persistActiveConversationSettings(false);
    updateSendState();
  };

  const current = Object.prototype.hasOwnProperty.call(state.parameterValues, parameter.id)
    ? state.parameterValues[parameter.id]
    : parameter.default;

  if (parameter.kind === "boolean") {
    const wrap = document.createElement("label");
    wrap.className = "bool-control";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(current);
    input.disabled = parameter.readonly;
    const status = document.createElement("span");
    status.textContent = input.checked ? "Enabled" : "Disabled";
    input.addEventListener("change", () => {
      status.textContent = input.checked ? "Enabled" : "Disabled";
      onCommit(input.checked);
    });
    wrap.append(input, status);
    field.appendChild(wrap);
    return field;
  }

  if (parameter.kind === "textarea") {
    const input = document.createElement("textarea");
    input.rows = 3;
    input.value = current ?? "";
    input.readOnly = parameter.readonly;
    input.addEventListener("change", () => onCommit(input.value));
    field.appendChild(input);
    return field;
  }

  if (parameter.kind === "enum") {
    const input = document.createElement("select");
    const map = new Map();
    parameter.options.forEach((option, index) => {
      const key = `opt_${index}`;
      map.set(key, option.value);
      const node = document.createElement("option");
      node.value = key;
      node.textContent = option.label;
      if (option.description) node.title = option.description;
      input.appendChild(node);
    });
    const matched = [...map.entries()].find(([, value]) => value === current);
    if (matched) input.value = matched[0];
    else if (map.size) input.value = map.keys().next().value;
    input.disabled = parameter.readonly;
    input.addEventListener("change", () => onCommit(map.get(input.value)));
    if (!matched && map.size) onCommit(map.get(input.value));
    field.appendChild(input);
    return field;
  }

  if (parameter.kind === "slider") {
    const wrap = document.createElement("div");
    wrap.className = "slider-control";
    const range = document.createElement("input");
    const number = document.createElement("input");
    range.type = "range";
    number.type = "number";
    range.min = isFiniteNumber(parameter.min) ? String(parameter.min) : "0";
    range.max = isFiniteNumber(parameter.max) ? String(parameter.max) : "100";
    range.step = isFiniteNumber(parameter.step) ? String(parameter.step) : "1";
    number.min = range.min;
    number.max = range.max;
    number.step = range.step;
    const value = coerceParamValue(parameter, current);
    range.value = value ?? range.min;
    number.value = String(value ?? range.min);
    range.disabled = parameter.readonly;
    number.readOnly = parameter.readonly;
    range.addEventListener("input", () => {
      number.value = range.value;
      onCommit(range.value);
    });
    number.addEventListener("change", () => {
      const next = coerceParamValue(parameter, number.value);
      range.value = String(next ?? range.min);
      number.value = String(next ?? "");
      onCommit(next);
    });
    wrap.append(range, number);
    field.appendChild(wrap);
    return field;
  }

  const input = document.createElement("input");
  input.type = parameter.kind === "integer" || parameter.kind === "number" ? "number" : "text";
  input.value = current ?? "";
  input.readOnly = parameter.readonly;
  if (isFiniteNumber(parameter.min)) input.min = String(parameter.min);
  if (isFiniteNumber(parameter.max)) input.max = String(parameter.max);
  if (isFiniteNumber(parameter.step)) input.step = String(parameter.step);
  input.addEventListener("change", () => {
    const next = coerceParamValue(parameter, input.value);
    input.value = next ?? "";
    onCommit(next);
  });
  field.appendChild(input);
  return field;
}

function renderParameterPanels() {
  els.parameterGrid.innerHTML = "";
  els.parameterAdvanced.innerHTML = "";

  if (!state.parameterDefs.length) {
    const empty = document.createElement("div");
    empty.className = "parameter-empty";
    empty.textContent = "No configurable parameters for this mode.";
    els.parameterGrid.appendChild(empty);
    return;
  }

  for (const parameter of state.parameterDefs) {
    const field = renderParameterField(parameter);
    if (parameter.advanced) els.parameterAdvanced.appendChild(field);
    else els.parameterGrid.appendChild(field);
  }

  els.parameterAdvanced.classList.toggle("hidden", !state.showAdvanced);
  els.btnToggleAdvanced.setAttribute("aria-expanded", String(state.showAdvanced));
  els.btnToggleAdvanced.textContent = state.showAdvanced ? "Hide advanced" : "Show advanced";
}

function updateRealtimeControl() {
  const browserAudioSupported = Boolean(
    navigator.mediaDevices?.getUserMedia
      && (window.AudioContext || window.webkitAudioContext),
  );
  const model = selectedModel();
  const realtimeSupported = realtimeModeEnabled(model);
  const chatSupported = chatModeEnabled(model);
  const videoSupported = realtimeVideoSupported(model)
    && (Boolean(continuousRealtimeConfig(model)) || typeof MediaRecorder !== "undefined");
  const enabled = state.ready && realtimeSupported && browserAudioSupported;
  const controlsEnabled = enabled && !state.realtimeTransitioning;
  const anyRealtime = state.models.some((item) => realtimeModeEnabled(item));
  $("tab-chat").disabled = !chatSupported;
  $("tab-chat").title = chatSupported ? "" : "Selected model is realtime-only";
  if (!chatSupported && state.activeTab === "chat") switchTab("realtime");
  // Realtime stays discoverable before and after Entry connects.
  $("tab-realtime").disabled = false;
  $("tab-realtime").title = state.ready && !anyRealtime
    ? "Connected Entry has no realtime model"
    : "";

  els.realtimeToggle.disabled = !controlsEnabled;
  els.btnRealtime.disabled = !controlsEnabled;
  els.btnRealtime.classList.toggle("on", state.realtime);
  els.btnRealtime.setAttribute("aria-pressed", String(state.realtime));
  els.btnRealtime.textContent = state.realtime ? "Stop" : "Start";
  els.btnRealtime.title = !browserAudioSupported
    ? "Realtime audio is not supported by this browser"
    : !realtimeSupported
      ? "Select a realtime-capable model"
      : !state.ready ? "Models are still loading" : "";

  if (!videoSupported) state.realtimeVideoRequested = false;
  els.btnRealtimeCamera.classList.toggle("hidden", !videoSupported);
  els.btnRealtimeCamera.classList.toggle("on", videoSupported && state.realtimeVideoRequested);
  els.btnRealtimeCamera.disabled = !controlsEnabled || !videoSupported;
  els.btnRealtimeCamera.setAttribute("aria-pressed", String(state.realtimeVideoRequested));
  els.btnRealtimeCamera.textContent = state.realtimeVideoRequested ? "Disable video" : "Enable video";
  // Keep lens switching on top of the live preview so it does not consume the
  // narrow mobile control row or look like a camera-mode label.
  els.btnRealtimeCameraSwitch.classList.toggle(
    "hidden",
    !videoSupported || !state.realtimeVideoRequested,
  );
  els.btnRealtimeCameraSwitch.disabled = !controlsEnabled || !videoSupported || !state.realtimeVideoRequested;
  const cameraSwitchLabel = state.realtimeCameraFacing === "environment"
    ? "Switch to front camera"
    : "Switch to rear camera";
  els.btnRealtimeCameraSwitch.title = cameraSwitchLabel;
  els.btnRealtimeCameraSwitch.setAttribute("aria-label", cameraSwitchLabel);

  const nativeConfig = nativeDuplexConfig(model);
  const nativeVad = nativeConfig?.vad && typeof nativeConfig.vad === "object"
    ? nativeConfig.vad
    : {};
  const vadSelectable = Boolean(
    nativeConfig
      && String(nativeVad.location || "browser") === "browser"
      && nativeVad.selectable,
  );
  const vadModelId = vadSelectable ? String(model.id) : "";
  if (els.realtimeVadOption.dataset.modelId !== vadModelId) {
    els.realtimeVadOption.dataset.modelId = vadModelId;
    els.realtimeVadToggle.checked = Boolean(nativeVad.default_enabled ?? nativeVad.enabled);
  }
  els.realtimeVadOption.classList.toggle("hidden", !vadSelectable);
  els.realtimeVadToggle.disabled = !enabled || !vadSelectable;

  const serverVad = continuousRealtimeConfig(model)?.vad;
  const serverVadSelectable = Boolean(
    serverVad?.enabled && String(serverVad.location || "browser") === "server",
  );
  const serverVadModelId = serverVadSelectable ? String(model.id) : "";
  if (els.realtimeVadProfileOption.dataset.modelId !== serverVadModelId) {
    els.realtimeVadProfileOption.dataset.modelId = serverVadModelId;
    els.realtimeVadProfile.value = "auto";
  }
  els.realtimeVadProfileOption.classList.toggle("hidden", !serverVadSelectable);
  els.realtimeVadProfile.disabled = !enabled || state.realtime || !serverVadSelectable;

  const inputModes = [...modelModalities(model, "input")];
  const outputModes = [...modelModalities(model, "output")];
  els.realtimeInputCapability.textContent = inputModes.join(" + ") || "none";
  els.realtimeOutputCapability.textContent = outputModes.join(" + ") || "none";
  if (!state.realtime) {
    const idleLabel = !state.ready
      ? "Connecting"
      : realtimeSupported
        ? "Ready"
        : anyRealtime
          ? "Select realtime model"
          : "Not supported";
    setRealtimeStatus(idleLabel, "idle");
    setRealtimeLevel(0, false);
  }
}

function updateMediaButtons() {
  const policy = state.attachmentPolicy;

  if (!policy.perKind.audio.enabled && state.recorder) {
    stopRecorderCapture();
  }
  const model = selectedModel();
  const capabilities = model && typeof model.capabilities === "object" ? model.capabilities : {};
  const realtimeSupported = realtimeModeEnabled(model);
  if (!realtimeSupported && state.realtime) {
    els.realtimeToggle.checked = false;
    void toggleRealtime(false).finally(updateRealtimeControl);
  }
  updateRealtimeControl();
  if (!policy.perKind.image.enabled && state.camStream) {
    stopCameraCapture();
  }

  const apply = (button, kind, reason) => {
    const enabled = Boolean(policy.perKind[kind]?.enabled);
    if (!enabled) {
      button.disabled = true;
      button.title = reason;
      return;
    }
    const guard = addAttachmentGuard(kind);
    button.disabled = !state.ready || Boolean(guard);
    button.title = !state.ready ? "Models are still loading" : guard || "";
  };

  apply(els.btnImage, "image", "Current mode does not accept image input");
  apply(els.btnAudio, "audio", "Current mode does not accept audio input");
  apply(els.btnVideo, "video", "Current mode does not accept video input");
  apply(els.btnRecord, "audio", "Current mode does not accept audio input");
  apply(els.btnCamera, "image", "Current mode does not accept image input");
  updateRecorderControl();
}

function renderCatalogIssues() {
  const issues = Array.isArray(state.catalog?.issues) ? state.catalog.issues : [];
  els.catalogIssues.innerHTML = "";
  if (!issues.length) {
    els.catalogIssues.classList.add("hidden");
    return;
  }
  for (const issue of issues.slice(0, 6)) {
    const item = document.createElement("div");
    item.className = "issue-item";

    const level = document.createElement("span");
    const levelToken = classToken(issue.level, "info");
    level.className = `level ${levelToken}`;
    level.textContent = levelToken;

    const msg = document.createElement("span");
    msg.textContent = String(issue.message || issue.code || "catalog issue");

    item.append(level, msg);
    els.catalogIssues.appendChild(item);
  }
  els.catalogIssues.classList.remove("hidden");
}

function serviceStateText(status) {
  switch (status) {
    case "running": return "running";
    case "stopped": return "not started";
    case "unhealthy": return "unhealthy";
    case "mismatch": return "model mismatch";
    default: return "unknown";
  }
}

function selectedServiceStatus() {
  const model = selectedModel();
  if (!model || !model.service_id) return null;
  return state.statusByServiceId[model.service_id] || null;
}

function multiTurnBlocker(conversation = currentConversation(), model = selectedModel()) {
  if (!conversation || !model || model.multiTurn) return "";
  const hasCompletedUserTurn = (conversation.entries || []).some(
    (entry) => entry?.role === "user",
  );
  return hasCompletedUserTurn
    ? "This mode does not support multi-turn conversations. Start a new conversation to send another message."
    : "";
}

function sendBlocker() {
  const model = selectedModel();
  if (!model) return "No mode available for current task/family.";
  if (!chatModeEnabled(model)) {
    return "This model is realtime-only. Use Start realtime in the Realtime tab.";
  }
  const multiTurnError = multiTurnBlocker(currentConversation(), model);
  if (multiTurnError) return multiTurnError;
  const row = selectedServiceStatus();
  const remoteIds = Array.isArray(row?.models?.remote_model_ids) ? row.models.remote_model_ids.map(String) : [];
  const concreteServiceAvailable = serviceEndpointsOk(row) && remoteIds.includes(String(model.id));
  if (concreteServiceAvailable || familyIsRunning(model.familyId)) return "";
  return row
    ? `Cannot send: model service is ${serviceStateText(row.status)}.`
    : "Service status unavailable. Re-check status before sending.";
}

function updateSendState() {
  const blocking = sendBlocker();
  const attachmentErrors = validateAttachments(true);
  const validationError = blocking || attachmentErrors[0] || "";
  const canSend = state.ready && !state.inflight && !validationError && Boolean(state.selectedModelId);
  els.btnSend.disabled = !canSend;
  if (attachmentErrors[0]) showComposerError(attachmentErrors[0]);
  else {
    const multiTurnError = multiTurnBlocker();
    if (multiTurnError) showComposerError(multiTurnError);
    else if (!state.inflight) showComposerError("");
  }
}

function persistActiveConversationSettings(resetSession) {
  const conversation = currentConversation();
  if (!conversation) return;
  if (state.inflight) {
    const prev = state.pendingSettingsCommit;
    state.pendingSettingsCommit = {
      conversationId: conversation.id,
      resetSession: Boolean(resetSession) || Boolean(prev?.resetSession),
    };
    return;
  }
  const locked = conversationModeLocked(conversation);
  const previous = conversation.settings || {};
  conversation.settings = {
    taskId: locked ? String(previous.taskId || state.selectedTaskId) : state.selectedTaskId,
    familyId: locked ? String(previous.familyId || conversation.modelFamily || state.selectedFamilyId) : state.selectedFamilyId,
    modelId: locked ? String(previous.modelId || conversation.model || state.selectedModelId) : state.selectedModelId,
    parameterValues: { ...state.parameterValues },
  };
  conversation.model = conversation.settings.modelId;
  conversation.modelFamily = conversation.settings.familyId;
  conversation.parameters = { ...state.parameterValues };
  if (resetSession && !locked) {
    conversation.sessionId = newSessionId();
    state.sessionId = conversation.sessionId;
  }
  conversation.updatedAt = Date.now();
  void persistConversation(conversation);
  renderConversationList();
}

function flushPendingSettingsCommit() {
  const pending = state.pendingSettingsCommit;
  if (!pending) return;
  state.pendingSettingsCommit = null;
  const conversation = state.conversations.find((item) => item.id === pending.conversationId);
  if (!conversation) return;
  if (conversation.id !== state.activeConversationId) return;
  persistActiveConversationSettings(pending.resetSession);
}

function applyConversationSelection(conversation) {
  const settings = conversation?.settings || {};
  const preferredFamily = String(settings.familyId || conversation?.modelFamily || state.selectedFamilyId || "");
  const preferredModel = String(settings.modelId || conversation?.model || state.selectedModelId || "");
  const storedModel = state.models.find((model) => model.id === preferredModel && model.familyId === preferredFamily);
  const preferredTask = String(settings.taskId || storedModel?.taskId || state.selectedTaskId || "");
  const preferredParams = settings.parameterValues || conversation?.parameters || {};

  renderFamilySelect(preferredFamily);
  if (preferredTask) state.selectedTaskId = preferredTask;
  renderTaskSelectors();
  renderModeSelect(preferredModel, preferredParams);
  renderCatalogIssues();
  updateSendState();
}

function syncSelection(resetSession) {
  renderFamilySelect();
  renderTaskSelectors();
  renderModeSelect();
  renderCatalogIssues();
  persistActiveConversationSettings(resetSession);
  updateSendState();
}

async function switchConversation(id) {
  if (id === state.activeConversationId) return;
  const conversation = state.conversations.find((item) => item.id === id);
  if (!conversation) return;
  if (state.inflight) await interrupt();
  if (state.turnDone) await state.turnDone;
  state.activeConversationId = conversation.id;
  state.sessionId = conversation.sessionId;
  state.attachments = [];
  renderAttachments();
  renderConversation(conversation);
  renderConversationList();
  applyConversationSelection(conversation);
}

function isEmptyConversation(conversation) {
  return Boolean(conversation && !(conversation.entries || []).length);
}

async function retainLatestEmptyConversation() {
  const emptyConversations = state.conversations
    .filter(isEmptyConversation)
    .sort((a, b) => b.updatedAt - a.updatedAt);
  const [latest, ...duplicates] = emptyConversations;
  if (!latest) return null;

  state.conversations = state.conversations.filter((conversation) => !duplicates.includes(conversation));
  for (const duplicate of duplicates) {
    state.deletedConversationIds.add(duplicate.id);
    await removeStoredConversation(duplicate.id);
  }
  latest.updatedAt = Date.now();
  await persistConversation(latest);
  return latest;
}

async function startNewConversation() {
  const restartRealtime = await pauseRealtimeForSessionBoundary();
  if (state.inflight) await interrupt();
  if (state.turnDone) await state.turnDone;
  const reusable = await retainLatestEmptyConversation();
  if (reusable) {
    // Clicking New chat is an explicit backend conversation boundary even if
    // we reuse an empty IndexedDB/UI row to avoid sidebar clutter.
    rotateConversationSession(reusable);
    reusable.updatedAt = Date.now();
    await persistConversation(reusable);
    if (state.activeConversationId !== reusable.id) await switchConversation(reusable.id);
    else {
      state.sessionId = reusable.sessionId;
      renderConversation(reusable);
      renderConversationList();
      applyConversationSelection(reusable);
    }
    await resumeRealtimeAfterSessionBoundary(restartRealtime);
    els.msg.focus();
    return;
  }
  const conversation = makeConversation();
  state.conversations.unshift(conversation);
  state.activeConversationId = conversation.id;
  state.sessionId = conversation.sessionId;
  state.attachments = [];
  renderConversation(conversation);
  renderAttachments();
  renderConversationList();
  applyConversationSelection(conversation);
  await persistConversation(conversation);
  await resumeRealtimeAfterSessionBoundary(restartRealtime);
  els.msg.focus();
}

async function deleteConversation(id) {
  state.deletedConversationIds.add(id);
  const wasActive = state.activeConversationId === id;
  if (wasActive && state.inflight) await interrupt();
  if (wasActive && state.turnDone) await state.turnDone;
  state.conversations = state.conversations.filter((item) => item.id !== id);
  await removeStoredConversation(id);
  if (wasActive) {
    if (state.conversations.length) await switchConversation(state.conversations[0].id);
    else await startNewConversation();
  } else {
    renderConversationList();
  }
}

async function initializeConversations() {
  try {
    state.conversations = await loadStoredConversations();
  } catch (error) {
    console.warn("load history failed", error);
    state.conversations = [];
  }
  for (const conversation of state.conversations) {
    if (sessionBelongsToBrowser(conversation.sessionId)) continue;
    // Legacy WebUI versions stored an unscoped session ID. Re-key it locally
    // instead of attaching this browser to a possibly foreign backend cache.
    conversation.sessionId = newSessionId();
    await persistConversation(conversation);
  }
  if (!state.conversations.length) return;
  const latestEmpty = await retainLatestEmptyConversation();
  const latest = latestEmpty || [...state.conversations].sort((a, b) => b.updatedAt - a.updatedAt)[0];
  state.activeConversationId = latest.id;
  state.sessionId = latest.sessionId;
  renderConversation(latest);
  renderConversationList();
}

async function setEntryUrl(entryUrl) {
  // The browser only submits configuration to WebUI. WebUI itself connects to
  // Entry, so a loopback URL refers to the WebUI host instead of the browser.
  // Keep the URL in a JSON body: query strings may be percent-encoded again by
  // an ingress proxy before they reach Uvicorn.
  const resp = await fetch("api/entry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entry_url: entryUrl }),
    cache: "no-store",
  });
  const responseText = await resp.text();
  let payload = {};
  try {
    payload = responseText ? JSON.parse(responseText) : {};
  } catch (_error) {
    const detail = responseText.trim().slice(0, 256) || "non-JSON response";
    throw new Error(`Entry URL update failed (${resp.status}): ${detail}`);
  }
  if (!resp.ok) throw new Error(payload.error || `Entry URL update failed (${resp.status})`);
  const normalizeOrigin = (value) => {
    try { return new URL(value).href.replace(/\/$/, ""); } catch { return String(value || "").replace(/\/$/, ""); }
  };
  if (normalizeOrigin(payload.entry_url) !== normalizeOrigin(entryUrl)) {
    throw new Error(`WebUI backend is still connected to ${payload.entry_url}; restart it to change Entry URL`);
  }
  state.entryUrl = payload.entry_url;
  localStorage.setItem(ENTRY_URL_KEY, payload.entry_url);
  return payload;
}

function hasRunningEntryService() {
  return Object.values(state.statusByServiceId).some((row) => row?.status === "running");
}

async function connectEntry() {
  const value = els.entryUrl.value.trim() || state.entryUrl || DEFAULT_ENTRY_URL;
  const result = await setEntryUrl(value);
  if (!result.ok) throw new Error("Entry did not publish any available models");
  await loadCatalog(true);
  await loadStatus(true);
  if (!hasRunningEntryService()) {
    throw new Error("Entry is not running or did not pass its health check");
  }
  state.entryConnected = true;
  renderEntryConnectionUI();
  if (state.activeTab === "streaming-video") void streamingVideoTab.enter();
  if (state.activeTab === "resources") resourcesView.refresh();
}

function disconnectEntry() {
  state.entryConnected = false;
  state.catalog = null;
  state.catalogStatus = null;
  state.models = [];
  state.services = [];
  state.statusByServiceId = {};
  state.selectedTaskId = "";
  state.selectedFamilyId = "";
  state.selectedModelId = "";
  renderEntryConnectionUI();
  renderFamilySelect();
  renderEmptyState();
  updateSendState();
  if (state.activeTab === "streaming-video") void streamingVideoTab.enter();
  resourcesView.reset();
}

async function loadCatalog(forceReload = false) {
  const suffix = forceReload ? "?force_reload=true" : "";
  const resp = await fetch(`api/catalog${suffix}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`catalog request failed (${resp.status})`);
  const payload = await resp.json();
  state.catalog = payload;
  state.models = Array.isArray(payload.models) ? payload.models.map(normalizeModel).filter((item) => item.id) : [];
  state.services = Array.isArray(payload.services) ? payload.services : [];

  const fingerprint = String(payload.fingerprint || "");
  const previous = localStorage.getItem(BACKEND_INSTANCE_KEY) || "";
  if (fingerprint && previous && fingerprint !== previous && state.conversations.length) {
    state.deletedConversationIds = new Set(state.conversations.map((item) => item.id));
    state.conversations = [];
    state.activeConversationId = null;
    await clearStoredConversations();
    els.chat.innerHTML = "";
    renderConversationList();
    renderEmptyState();
  }
  if (fingerprint) localStorage.setItem(BACKEND_INSTANCE_KEY, fingerprint);

  if (!currentConversation()) await startNewConversation();
  applyConversationSelection(currentConversation());
  if (state.activeTab === "realtime") await ensureRealtimeSelection();
}

async function loadStatus(refresh = true) {
  if (!state.catalogStatus) {
    state.statusByServiceId = {};
    renderFamilySelect(state.selectedFamilyId);
    updateSendState();
  }
  const resp = await fetch(`api/catalog/status?refresh=${refresh ? "true" : "false"}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(`status request failed (${resp.status})`);
  const payload = await resp.json();
  state.catalogStatus = payload;
  state.statusByServiceId = {};
  for (const row of Array.isArray(payload.services) ? payload.services : []) {
    state.statusByServiceId[row.id] = row;
  }
  renderFamilySelect(state.selectedFamilyId);
  renderEmptyState();
  updateSendState();
}

function renderAttachments() {
  els.attachments.innerHTML = "";
  for (const [index, attachment] of state.attachments.entries()) {
    const card = document.createElement("div");
    card.className = "attachment-card attachment-" + classToken(attachment.kind, "file");

    const header = document.createElement("div");
    header.className = "attachment-card-header";
    const label = document.createElement("span");
    label.className = "attachment-card-label";
    label.textContent = attachment.kind + ": " + attachment.name;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "x";
    remove.textContent = "×";
    remove.title = "Remove " + attachment.name;
    remove.setAttribute("aria-label", "Remove " + attachment.name);
    remove.addEventListener("click", () => {
      state.attachments.splice(index, 1);
      renderAttachments();
      updateMediaButtons();
      updateSendState();
    });

    header.append(label, remove);
    card.appendChild(header);

    const mediaUrl = attachment.served_url || attachment.preview_url;
    const preview = attachment.kind === "audio"
      ? partAudio(mediaUrl)
      : attachment.kind === "video"
        ? partVideo(mediaUrl)
        : null;
    if (preview) {
      preview.classList.add("composer-media-preview");
      card.appendChild(preview);
    }
    els.attachments.appendChild(card);
  }
}

async function uploadFile(file, kind) {
  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);
  const resp = await fetch("api/upload", { method: "POST", body: form });
  const payload = await resp.json();
  if (!resp.ok || !payload.ok) throw new Error(payload.error || `upload failed (${resp.status})`);
  return payload;
}

async function pickAndUpload(inputEl, kind) {
  const guard = addAttachmentGuard(kind);
  if (guard) {
    showComposerError(guard);
    return;
  }
  inputEl.value = "";
  await new Promise((resolve) => {
    inputEl.onchange = resolve;
    inputEl.click();
  });
  const file = inputEl.files[0];
  if (!file) return;
  try {
    const info = await uploadFile(file, kind);
    state.attachments.push({
      kind,
      name: info.name,
      served_url: info.served_url,
      backend_url: info.url,
    });
    renderAttachments();
    updateMediaButtons();
    updateSendState();
  } catch (error) {
    showComposerError(`Upload failed: ${error.message || error}`);
  }
}

async function materializeLiveFrame() {
  const index = state.attachments.findIndex((item) => item.name === "live-frame");
  if (index < 0) return;
  const attachment = state.attachments[index];
  if (!attachment.preview_url || attachment.backend_url) return;

  const response = await fetch(attachment.preview_url);
  const blob = await response.blob();
  const file = new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
  const info = await uploadFile(file, "image");
  state.attachments[index] = {
    kind: "image",
    name: info.name,
    served_url: info.served_url,
    backend_url: info.url,
  };
  renderAttachments();
}

function latestEditArtifact() {
  const model = selectedModel();
  const conversation = currentConversation();
  if (
    !model?.multiTurn
    || model.taskId !== "editing"
    || !conversation
    || conversation.model !== model.id
    || conversation.sessionId !== state.sessionId
    || state.attachments.some((item) => item.kind === "image" || item.kind === "video")
  ) return null;

  const inputs = modelModalities(model, "input");
  const mode = String(model.modeId || "").toLowerCase();
  const preferredType = inputs.has("video") && (!inputs.has("image") || mode.includes("video"))
    ? "video"
    : inputs.has("image") ? "image" : "";
  if (!preferredType) return null;

  for (let entryIndex = conversation.entries.length - 1; entryIndex >= 0; entryIndex -= 1) {
    const entry = conversation.entries[entryIndex];
    if (entry?.role !== "assistant") continue;
    const media = Array.isArray(entry.media) ? entry.media : [];
    for (let mediaIndex = media.length - 1; mediaIndex >= 0; mediaIndex -= 1) {
      const candidate = media[mediaIndex];
      if (
        candidate?.type === preferredType
        && /^[0-9a-f]{32}$/.test(String(candidate.artifactId || ""))
      ) return candidate;
    }
  }
  return null;
}

function buildUserMessage(text) {
  const content = [];
  for (const attachment of state.attachments) {
    if (attachment.kind === "image") content.push({ type: "image_url", image_url: { url: attachment.backend_url } });
    if (attachment.kind === "audio") content.push({ type: "audio_url", audio_url: { url: attachment.backend_url } });
    if (attachment.kind === "video") content.push({ type: "video_url", video_url: { url: attachment.backend_url } });
  }
  const chained = latestEditArtifact();
  if (chained) {
    const partType = `${chained.type}_url`;
    content.push({
      type: partType,
      [partType]: { url: `omni-artifact:${chained.artifactId}` },
      omni_artifact_id: chained.artifactId,
    });
  }
  if (text && text.trim()) content.push({ type: "text", text });
  return { role: "user", content };
}

function buildRequestPayload(messages) {
  const model = selectedModel();
  if (!model) throw new Error("No model selected");
  const defaults = model && model.request_defaults && typeof model.request_defaults === "object"
    ? deepClone(model.request_defaults)
    : {};

  const req = deepMerge({}, defaults);
  req.model = model.id;
  req.messages = messages;
  if (req.stream === undefined) req.stream = true;
  const metadata = req.metadata && typeof req.metadata === "object" ? req.metadata : {};
  req.metadata = {
    ...metadata,
    session_id: state.sessionId,
  };

  for (const parameter of state.parameterDefs) {
    const value = state.parameterValues[parameter.id];
    if (value === undefined || value === "") continue;
    const targetPath = parameter.requestPath || parameter.id;
    if (!targetPath || hasUiOnlyPathSegment(targetPath)) continue;
    setByPath(req, targetPath, value);
  }

  return sanitizePayloadForOpenAi(req);
}

async function sendChat(messages, onChunk) {
  const req = buildRequestPayload(messages);
  const ctrl = new AbortController();
  state.inflight = ctrl;

  const resp = await fetch("api/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Omni-Client-Id": state.clientId,
    },
    body: JSON.stringify(req),
    signal: ctrl.signal,
  });

  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(`request failed (${resp.status}): ${body}`);
  }
  if (!resp.body) throw new Error("stream body unavailable");

  const decoder = new TextDecoder();
  const reader = resp.body.getReader();
  let pending = "";

  const splitSseEvents = (buffer) => {
    const events = [];
    let cursor = 0;
    while (cursor < buffer.length) {
      const idxDoubleLf = buffer.indexOf("\n\n", cursor);
      const idxDoubleCrLf = buffer.indexOf("\r\n\r\n", cursor);
      let splitIndex = -1;
      let delimiterLength = 0;
      if (idxDoubleLf >= 0 && (idxDoubleCrLf < 0 || idxDoubleLf < idxDoubleCrLf)) {
        splitIndex = idxDoubleLf;
        delimiterLength = 2;
      } else if (idxDoubleCrLf >= 0) {
        splitIndex = idxDoubleCrLf;
        delimiterLength = 4;
      }
      if (splitIndex < 0) break;
      events.push(buffer.slice(cursor, splitIndex));
      cursor = splitIndex + delimiterLength;
    }
    return { events, rest: buffer.slice(cursor) };
  };

  const handleEvent = async (eventText) => {
    const data = eventText
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (!data || data === "[DONE]") return;

    let chunk;
    try {
      chunk = JSON.parse(data);
    } catch {
      if (data.includes("\"error\"")) {
        await onChunk({ error: `Malformed SSE JSON: ${data.slice(0, 180)}` });
      }
      return;
    }

    if (chunk.error) {
      await onChunk({ error: chunk.error.message || JSON.stringify(chunk.error) });
      return;
    }

    const choice = chunk.choices && chunk.choices[0];
    if (!choice) return;
    const delta = choice.delta || {};

    const audioDelta = delta.audio ?? delta.output_audio;
    if (audioDelta) {
      if (typeof audioDelta === "object" && audioDelta.mime_type === "audio/pcm" && audioDelta.data) {
        const binary = atob(audioDelta.data);
        const pcm = new Uint8Array(binary.length);
        for (let index = 0; index < binary.length; index += 1) pcm[index] = binary.charCodeAt(index);
        await onChunk({ pcmAudio: {
          data: pcm,
          sampleRate: Number(audioDelta.sample_rate),
          channels: Number(audioDelta.channels || 1),
          bitDepth: Number(audioDelta.bit_depth || 16),
        } });
      } else {
        const audioUrl = typeof audioDelta === "string"
          ? audioDelta
          : audioDelta.url || (audioDelta.data
            ? `data:${audioDelta.mime_type || "audio/wav"};base64,${audioDelta.data}`
            : "");
        if (audioUrl) await onChunk({ media: { type: "audio", url: String(audioUrl) } });
      }
    }

    if (choice.finish_reason === "stop") await onChunk({ pcmAudioEnd: true });

    const reasoning = delta.reasoning_content ?? delta.reasoning;
    if (reasoning) await onChunk({ reasoning: String(reasoning) });

    const content = delta.content;
    if (typeof content === "string") {
      await onChunk({ text: content });
      return;
    }

    if (Array.isArray(content)) {
      for (const part of content) {
        if (part.type === "text" && part.text) await onChunk({ text: String(part.text) });
        if (part.type === "action" && part.action && typeof part.action === "object") await onChunk({ action: part.action });
        if (part.type === "image_url" && part.image_url?.url) await onChunk({ media: { type: "image", url: String(part.image_url.url), artifactId: String(part.omni_artifact_id || "") } });
        if (part.type === "audio_url" && part.audio_url?.url) await onChunk({ media: { type: "audio", url: String(part.audio_url.url) } });
        if (part.type === "video_url" && part.video_url?.url) await onChunk({ media: { type: "video", url: String(part.video_url.url), artifactId: String(part.omni_artifact_id || "") } });
      }
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });
    const { events, rest } = splitSseEvents(pending);
    pending = rest;
    for (const eventText of events) await handleEvent(eventText);
  }

  pending += decoder.decode();
  const { events: finalEvents, rest } = splitSseEvents(pending);
  for (const eventText of finalEvents) await handleEvent(eventText);
  if (rest.trim()) {
    await handleEvent(rest);
  }
}

async function interrupt() {
  if (state.streamAudioPlayer) {
    state.streamAudioPlayer.stop();
    state.streamAudioPlayer = null;
  }
  if (state.inflight) {
    try {
      state.inflight.abort();
    } catch {
      // ignore
    }
    state.inflight = null;
  }
  const payload = { session_id: state.sessionId };
  const model = selectedModel();
  if (model?.id) payload.model = model.id;
  try {
    await fetch("api/interrupt", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Omni-Client-Id": state.clientId,
      },
      body: JSON.stringify(payload),
    });
  } catch (error) {
    console.warn("interrupt failed", error);
  }
}

function runTurn(messages, conversationId, options = {}) {
  const execution = runTurnInternal(messages, conversationId, options);
  const completion = execution.finally(() => {
    if (state.turnDone === completion) state.turnDone = null;
  });
  state.turnDone = completion;
  return completion;
}

async function runTurnInternal(messages, conversationId, options = {}) {
  const conversation = state.conversations.find((item) => item.id === conversationId);
  if (!conversation) return;

  const assistantEntry = {
    role: "assistant", text: "", reasoning: "", media: [], actions: [], error: "",
    realtimeTurn: options.realtimeTurn || null,
    createdAt: Date.now(),
  };
  conversation.entries.push(assistantEntry);
  if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();

  const bubble = addMsg("assistant", []);
  bubble.text.textContent = "Generating...";
  bubble.text.classList.add("generating");

  els.btnSend.classList.add("hidden");
  els.btnStop.classList.remove("hidden");
  state.speaking = true;

  const renderedMedia = new Set();
  let reasoningPanel = null;
  let pendingText = "";
  let reasoningMode = false;
  let hasVisibleOutput = false;
  let pcmPlayer = null;
  let pcmFinished = false;
  let pcmAudioElement = null;
  let pcmAudioUrl = "";
  let pcmProgressFrame = null;

  const clearGenerating = () => {
    if (hasVisibleOutput) return;
    bubble.text.textContent = "";
    bubble.text.classList.remove("generating");
    hasVisibleOutput = true;
  };

  const appendReasoning = (value) => {
    if (!value) return;
    clearGenerating();
    if (!reasoningPanel) {
      reasoningPanel = createReasoningPanel();
      bubble.body.insertBefore(reasoningPanel.details, bubble.text);
    }
    reasoningPanel.content.textContent += value;
    assistantEntry.reasoning += value;
    scrollChatToBottom();
    if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
  };

  const appendAnswer = (value) => {
    if (!value) return;
    clearGenerating();
    bubble.text.textContent += value;
    assistantEntry.text += value;
    scrollChatToBottom();
    if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
  };

  const appendAction = (value) => {
    const actionNode = partAction(value);
    if (!actionNode) return;
    clearGenerating();
    bubble.body.classList.add("has-action");
    bubble.body.insertBefore(actionNode, bubble.text);
    assistantEntry.actions.push(deepClone(value));
    scrollChatToBottom();
  };

  const consumeText = (value) => {
    pendingText += value;
    while (pendingText) {
      const marker = reasoningMode ? "</think>" : "<think>";
      const idx = pendingText.indexOf(marker);
      if (idx >= 0) {
        const segment = pendingText.slice(0, idx);
        if (reasoningMode) appendReasoning(segment);
        else appendAnswer(segment);
        pendingText = pendingText.slice(idx + marker.length);
        reasoningMode = !reasoningMode;
        continue;
      }
      const keep = Math.min(pendingText.length, marker.length - 1);
      const segment = pendingText.slice(0, pendingText.length - keep);
      if (reasoningMode) appendReasoning(segment);
      else appendAnswer(segment);
      pendingText = pendingText.slice(pendingText.length - keep);
      return;
    }
  };

  try {
    await sendChat(messages, async ({ text, reasoning, media, action, pcmAudio, pcmAudioEnd, error }) => {
      if (error) {
        clearGenerating();
        assistantEntry.error = String(error);
        appendErrorPanel(bubble.body, assistantEntry.error);
        if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
        return;
      }
      if (pcmAudio) {
        pcmPlayer ||= createPcmStreamPlayer();
        state.streamAudioPlayer = pcmPlayer;
        pcmPlayer.append(pcmAudio);
        renderProgressivePcmAudio();
        clearGenerating();
      }
      if (pcmAudioEnd && pcmPlayer) {
        const audioBlob = pcmPlayer.toWavBlob();
        pcmFinished = true;
        pcmPlayer.finish();
        if (audioBlob) {
          const info = await uploadFile(
            new File([audioBlob], `tts-${Date.now()}.wav`, { type: "audio/wav" }),
            "audio",
          );
          if (pcmAudioUrl) URL.revokeObjectURL(pcmAudioUrl);
          pcmAudioUrl = "";
          await onStreamedMedia(
            { type: "audio", url: info.served_url },
            { existingElement: pcmAudioElement, queueAudio: false },
          );
        }
      }
      if (reasoning) appendReasoning(reasoning);
      if (text) consumeText(text);
      if (action) appendAction(action);
      if (media?.url) await onStreamedMedia(media);
    });
  } catch (error) {
    if (error.name !== "AbortError") {
      clearGenerating();
      assistantEntry.error = error.message || String(error);
      appendErrorPanel(bubble.body, assistantEntry.error, "Request error");
      if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
    } else {
      bubble.text.textContent = "";
      bubble.text.classList.remove("generating");
    }
  } finally {
    if (pcmPlayer && !pcmFinished) pcmPlayer.stop();
    if (!pcmFinished && pcmProgressFrame !== null) cancelAnimationFrame(pcmProgressFrame);
    if (!pcmFinished && pcmAudioUrl) URL.revokeObjectURL(pcmAudioUrl);
    if (!pcmFinished && pcmAudioElement) pcmAudioElement.remove();
    if (state.streamAudioPlayer === pcmPlayer) state.streamAudioPlayer = null;
    if (pendingText) {
      if (reasoningMode) appendReasoning(pendingText);
      else appendAnswer(pendingText);
    }
    if (reasoningPanel) {
      reasoningPanel.content.classList.remove("cursor");
      reasoningPanel.summary.textContent = "Thought process";
      reasoningPanel.details.open = false;
    }

    bubble.text.classList.remove("generating");
    if (!hasVisibleOutput && !assistantEntry.error) bubble.text.textContent = "";

    els.btnSend.classList.remove("hidden");
    els.btnStop.classList.add("hidden");

    state.speaking = false;
    state.inflight = null;
    flushPendingSettingsCommit();

    const hasOutput = Boolean(assistantEntry.text || assistantEntry.reasoning || assistantEntry.media.length || assistantEntry.actions.length || assistantEntry.error);
    if (!hasOutput) {
      const idx = conversation.entries.indexOf(assistantEntry);
      if (idx >= 0) conversation.entries.splice(idx, 1);
      bubble.wrap.remove();
      renderEmptyState();
    } else {
      conversation.updatedAt = Date.now();
    }

    if (!state.deletedConversationIds.has(conversation.id) && state.conversations.includes(conversation)) {
      await persistConversation(conversation);
      renderConversationList();
    }
    updateSendState();
    if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
  }

  function syncProgressivePcmAudio() {
    if (!pcmAudioElement || !pcmPlayer) {
      pcmProgressFrame = null;
      return;
    }
    const playback = updateProgressivePcmAudioPosition();
    if (!playback) {
      pcmProgressFrame = null;
      return;
    }
    if (playback.ended) {
      pcmProgressFrame = null;
      return;
    }
    pcmProgressFrame = requestAnimationFrame(syncProgressivePcmAudio);
  }

  function updateProgressivePcmAudioPosition() {
    if (!pcmAudioElement || !pcmPlayer) return null;
    const playback = pcmPlayer.progress();
    if (pcmAudioElement.readyState >= 1 && Number.isFinite(pcmAudioElement.duration)) {
      const displayedTime = Math.min(playback.currentTime, pcmAudioElement.duration);
      if (Math.abs(pcmAudioElement.currentTime - displayedTime) >= 0.08) {
        try { pcmAudioElement.currentTime = displayedTime; } catch { /* metadata is still refreshing */ }
      }
    }
    return playback;
  }

  function renderProgressivePcmAudio() {
    const audioBlob = pcmPlayer.toWavBlob();
    if (!audioBlob) return;
    const nextUrl = URL.createObjectURL(audioBlob);
    const previousUrl = pcmAudioUrl;
    pcmAudioUrl = nextUrl;
    if (!pcmAudioElement) {
      pcmAudioElement = partAudio(nextUrl);
      if (!pcmAudioElement) throw new Error("Unable to render streamed audio");
      clearGenerating();
      bubble.body.classList.add("has-media");
      bubble.body.insertBefore(pcmAudioElement, bubble.text);
    } else {
      pcmAudioElement.src = nextUrl;
      pcmAudioElement.load();
    }
    pcmAudioElement.onloadedmetadata = updateProgressivePcmAudioPosition;
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    if (pcmProgressFrame === null) pcmProgressFrame = requestAnimationFrame(syncProgressivePcmAudio);
    scrollChatToBottom();
  }

  async function onStreamedMedia(media, { existingElement = null, queueAudio = true } = {}) {
    const type = ["image", "audio", "video"].includes(media?.type) ? media.type : "image";
    const normalized = {
      type,
      url: normalizeMediaUrl(media?.url),
      artifactId: /^[0-9a-f]{32}$/.test(String(media?.artifactId || ""))
        ? String(media.artifactId)
        : "",
    };
    if (!normalized.url) {
      clearGenerating();
      assistantEntry.error = `Unsupported ${type} URL`;
      appendErrorPanel(bubble.body, assistantEntry.error);
      return;
    }
    if (!renderedMedia.has(normalized.url)) {
      const element = existingElement || (type === "audio"
        ? partAudio(normalized.url)
        : type === "video"
        ? partVideo(normalized.url)
        : partImage(normalized.url));
      if (!element) {
        clearGenerating();
        assistantEntry.error = `Unable to render ${type}`;
        appendErrorPanel(bubble.body, assistantEntry.error);
        return;
      }
      clearGenerating();
      renderedMedia.add(normalized.url);
      bubble.body.classList.add("has-media");
      if (existingElement) {
        existingElement.src = normalized.url;
        existingElement.load();
      } else {
        bubble.body.insertBefore(element, bubble.text);
        if (type === "audio" && queueAudio) queueRealtimeAudio(normalized.url);
      }
      if (!assistantEntry.media.some((item) => item.url === normalized.url)) assistantEntry.media.push(normalized);
    }
    scrollChatToBottom();
    if (assistantEntry.realtimeTurn) scheduleRenderRealtimeTurns();
  }
}

async function doSend() {
  if (!state.ready || state.inflight || state.turnDone) return;
  const conversation = currentConversation();
  if (!conversation) return;

  const blocker = sendBlocker();
  if (blocker) {
    showComposerError(blocker);
    return;
  }

  const text = els.msg.value;
  const attachmentErrors = validateAttachments(true);
  if (attachmentErrors.length) {
    showComposerError(attachmentErrors[0]);
    return;
  }

  if (!text.trim() && !state.attachments.length) return;
  els.msg.value = "";

  if (state.camStream) stopCameraCapture(false);
  try {
    await materializeLiveFrame();
  } catch (error) {
    els.msg.value = text;
    showComposerError(`Camera frame upload failed: ${error.message || error}`);
    return;
  }

  const userParts = [];
  for (const attachment of state.attachments) {
    if (attachment.kind === "image") userParts.push(partImage(attachment.served_url));
    if (attachment.kind === "audio") userParts.push(partAudio(attachment.served_url));
    if (attachment.kind === "video") userParts.push(partVideo(attachment.served_url));
  }
  const userBubble = addMsg("user", userParts);
  userBubble.text.textContent = text;

  const message = buildUserMessage(text);
  const snapshot = state.attachments.slice();
  lockConversationMode(conversation);
  if (!conversation.entries.length) conversation.title = messageTitle(message, snapshot);
  conversation.entries.push({
    role: "user",
    text,
    media: snapshot.map((item) => ({ type: item.kind, url: item.served_url })),
  });
  conversation.updatedAt = Date.now();
  persistActiveConversationSettings(false);
  await persistConversation(conversation);
  renderConversationList();

  state.attachments = [];
  renderAttachments();
  updateMediaButtons();
  showComposerError("");

  await runTurn([message], conversation.id);
}

async function toggleRecorder() {
  if (!state.attachmentPolicy.perKind.audio.enabled) {
    showComposerError("Current mode does not support audio input.");
    return;
  }
  if (state.recorder) {
    stopRecorderCapture();
    return;
  }
  const guard = addAttachmentGuard("audio");
  if (guard) {
    showComposerError(guard);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const context = new AudioContextClass({ sampleRate: 16000 });
    const source = context.createMediaStreamSource(stream);
    const recorder = new PcmWavRecorder(source, context, async (blob) => {
      stream.getTracks().forEach((track) => track.stop());
      try { recorder.disconnect(); } catch { /* ignore */ }
      try { await context.close(); } catch { /* ignore */ }
      if (state.recorder === recorder) state.recorder = null;
      updateRecorderControl();
      const file = new File([blob], `rec-${Date.now()}.wav`, { type: "audio/wav" });
      try {
        const info = await uploadFile(file, "audio");
        state.attachments.push({ kind: "audio", name: info.name, served_url: info.served_url, backend_url: info.url });
        renderAttachments();
        updateSendState();
      } catch (error) {
        showComposerError(`Audio upload failed: ${error.message || error}`);
      }
    });
    stream.getAudioTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        if (state.recorder === recorder && recorder.recording) stopRecorderCapture();
      }, { once: true });
    });
    recorder.start();
    state.recorder = recorder;
    state.recordingStartedAt = Date.now();
    updateRecorderControl();
  } catch (error) {
    showComposerError(`Mic error: ${error.message || error}`);
  }
}

async function toggleCamera() {
  if (!state.attachmentPolicy.perKind.image.enabled) {
    showComposerError("Current mode does not support image input.");
    return;
  }
  if (state.camStream) {
    stopCameraCapture(false);
    return;
  }

  const guard = addAttachmentGuard("image");
  if (guard) {
    showComposerError(guard);
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 512, height: 384 } });
    state.camStream = stream;
    els.camPreview.srcObject = stream;
    els.camPreview.classList.remove("hidden");
    els.btnCamera.classList.add("on");

    const canvas = document.createElement("canvas");
    state.camTimer = window.setInterval(() => {
      const width = els.camPreview.videoWidth;
      const height = els.camPreview.videoHeight;
      if (!width || !height) return;
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(els.camPreview, 0, 0, width, height);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
      state.attachments = state.attachments.filter((item) => item.name !== "live-frame");
      state.attachments.push({ kind: "image", name: "live-frame", preview_url: dataUrl });
      renderAttachments();
      updateSendState();
    }, 1000);
  } catch (error) {
    showComposerError(`Camera error: ${error.message || error}`);
  }
}

function realtimeVadEnabled(model) {
  const realtime = model?.realtime;
  return Boolean(realtime?.enabled && realtime?.vad?.enabled);
}

function selectedRealtimeConfig() {
  const model = selectedModel();
  const raw = model?.realtime?.vad && typeof model.realtime.vad === "object"
    ? model.realtime.vad
    : {};
  const options = raw.options && typeof raw.options === "object" ? raw.options : {};
  const number = (key, fallback, min, max) => {
    const parsed = asNumber(raw[key] ?? options[key]);
    return Math.min(max, Math.max(min, parsed === null ? fallback : parsed));
  };
  return {
    sampleRateHz: number("sample_rate_hz", 16000, 8000, 48000),
    energyThreshold: number("energy_threshold", 0.025, 0.001, 1.0),
    minSpeechMs: number("min_speech_ms", 64, 0, 2000),
    silenceMs: number("silence_ms", 800, 50, 10000),
    minSegmentMs: number("min_segment_ms", 250, 0, 10000),
    maxSegmentMs: number("max_segment_ms", 15000, 1000, 120000),
    interruptOnSpeech: asBoolean(raw.interrupt_on_speech ?? true),
  };
}

function bytesToBase64(bytes) {
  let binary = "";
  const block = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += block) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + block));
  }
  return btoa(binary);
}

function base64ToBytes(value) {
  const binary = atob(String(value || ""));
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

function pcm16WavBlob(data, sampleRate, channels = 1) {
  if (!(data instanceof Uint8Array) || !data.byteLength) return null;
  if (data.byteLength % 2 || !Number.isFinite(sampleRate) || sampleRate <= 0 || channels !== 1) {
    throw new Error("Invalid realtime PCM audio");
  }
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const write = (offset, value) => {
    [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + data.byteLength, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, data.byteLength, true);
  return new Blob([header, data], { type: "audio/wav" });
}

function floatPcmToInt16Bytes(encoded) {
  const bytes = base64ToBytes(encoded);
  if (bytes.byteLength % 4) throw new Error("PersonaPlex returned truncated pcm_f32le audio");
  const input = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const output = new Int16Array(bytes.byteLength / 4);
  for (let index = 0; index < output.length; index += 1) {
    const value = Math.max(-1, Math.min(1, input.getFloat32(index * 4, true)));
    output[index] = value < 0 ? value * 0x8000 : value * 0x7fff;
  }
  return new Uint8Array(output.buffer);
}

function floatArrayToInt16Bytes(values) {
  const output = new Int16Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    const value = Math.max(-1, Math.min(1, values[index]));
    output[index] = value < 0 ? value * 0x8000 : value * 0x7fff;
  }
  return new Uint8Array(output.buffer);
}

const AUTH_TOKEN_STORAGE_KEY = "omni_webui_auth_token";
let authFetchInstalled = false;

function readWebUIAuthToken() {
  try {
    return String(sessionStorage.getItem(AUTH_TOKEN_STORAGE_KEY) || "").trim();
  } catch (_error) {
    return "";
  }
}

function writeWebUIAuthToken(token) {
  try {
    if (token) sessionStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token);
    else sessionStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
  } catch (_error) {
    // Ignore storage unavailability in restricted browser contexts.
  }
}

function promptWebUIAuthToken() {
  const entered = window.prompt("Enter WebUI auth token (OMNI_WEBUI_AUTH_TOKEN):", "");
  const token = String(entered || "").trim();
  if (token) writeWebUIAuthToken(token);
  return token;
}

function installAuthFetchBridge() {
  if (authFetchInstalled) return;
  authFetchInstalled = true;
  const rawFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const rawUrl = typeof input === "string" ? input : (input instanceof Request ? input.url : String(input));
    let resolved;
    try {
      resolved = new URL(rawUrl, window.location.href);
    } catch (_error) {
      return rawFetch(input, init);
    }
    if (resolved.origin !== window.location.origin) return rawFetch(input, init);
    const basePath = new URL(".", window.location.href).pathname;
    const relPath = resolved.pathname.startsWith(basePath)
      ? resolved.pathname.slice(basePath.length)
      : resolved.pathname.replace(/^\/+/, "");
    const isProtectedPath = relPath.startsWith("api/") || relPath.startsWith("v1/");
    if (!isProtectedPath) return rawFetch(input, init);
    const withToken = (token) => {
      const headers = new Headers(
        init?.headers || (input instanceof Request ? input.headers : undefined)
      );
      if (token && !headers.has("X-Omni-WebUI-Token") && !headers.has("Authorization")) {
        headers.set("X-Omni-WebUI-Token", token);
      }
      return { ...(init || {}), headers };
    };
    let token = readWebUIAuthToken();
    let response = await rawFetch(input, withToken(token));
    if (response.status === 401) {
      const latest = readWebUIAuthToken();
      if (latest && latest !== token) {
        token = latest;
      } else {
        writeWebUIAuthToken("");
        token = promptWebUIAuthToken();
      }
      if (token) response = await rawFetch(input, withToken(token));
    }
    return response;
  };
}

function nativeDuplexUrl(config) {
  // Realtime uses the WebUI's same-origin bridge. Entry URLs such as
  // 127.0.0.1 or container hostnames are meaningful to the WebUI server, not
  // necessarily to the user's browser, and direct ws:// is blocked on HTTPS.
  const url = new URL("api/realtime", window.location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("session_id", state.sessionId);
  url.searchParams.set("client_id", state.clientId);
  url.searchParams.set("generation_id", `webui-${uid()}`);
  url.searchParams.set("client_profile", isPhoneLayout() ? "mobile" : "desktop");
  const vadProfile = String(els.realtimeVadProfile?.value || "auto");
  if (["auto", "standard", "noise_resistant"].includes(vadProfile)) {
    url.searchParams.set("vad_profile", vadProfile);
  }
  if (state.authRequired) {
    const token = readWebUIAuthToken();
    if (token) url.searchParams.set("token", token);
  }
  const model = selectedModel();
  if (model?.id) url.searchParams.set("model", model.id);
  return url.toString();
}

class StreamingLinearResampler {
  constructor(sourceRate, targetRate) {
    this.ratio = sourceRate / targetRate;
    this.position = 0;
    this.pending = new Float32Array(0);
  }

  push(input) {
    const combined = new Float32Array(this.pending.length + input.length);
    combined.set(this.pending);
    combined.set(input, this.pending.length);
    const values = [];
    while (this.position + 1 < combined.length) {
      const left = Math.floor(this.position);
      const fraction = this.position - left;
      values.push(combined[left] * (1 - fraction) + combined[left + 1] * fraction);
      this.position += this.ratio;
    }
    const consumed = Math.min(Math.floor(this.position), Math.max(0, combined.length - 1));
    this.pending = combined.slice(consumed);
    this.position -= consumed;
    return Float32Array.from(values);
  }
}

function createNativeRealtimeTurns({ segmented = false } = {}) {
  const conversation = currentConversation();
  if (!conversation) {
    return {
      speechStopped() {}, created() {}, appendText() {}, done() {}, cancelled() {}, finish() {}, fail() {},
    };
  }
  const responses = new Map();
  const pendingByTurn = new Map();
  let latest = null;

  const responseKey = (event = {}) => segmented
    ? String(event.generation_id || "")
    : "__continuous__";
  const ensure = (event = {}) => {
    const sequence = Number(event.turn ?? event.unit_sequence_no);
    const generationId = String(event.generation_id || "");
    let key = responseKey(event);
    if (!key && segmented && Number.isFinite(sequence)) key = `turn-${sequence}`;
    key ||= `pending-${uid()}`;
    let response = responses.get(key);
    if (response) return response;

    // Server VAD reports the turn boundary before graph scheduling assigns a
    // generation id. Re-key that visible pending row instead of creating a
    // second row when response.created arrives.
    if (segmented && Number.isFinite(sequence)) {
      response = pendingByTurn.get(sequence);
      if (response) {
        if (generationId) {
          responses.delete(response.key);
          response.key = key;
          response.user.generationId = generationId;
          response.assistant.generationId = generationId;
          responses.set(key, response);
        }
        latest = response;
        return response;
      }
    }
    const turnId = uid();
    const user = {
      role: "user",
      text: segmented && Number.isFinite(sequence)
        ? `Live microphone turn ${sequence}`
        : "Live microphone stream",
      media: [],
      realtimeTurn: turnId,
      generationId: String(event.generation_id || ""),
      createdAt: Date.now(),
    };
    const assistant = {
      role: "assistant",
      text: "",
      media: [],
      realtimeTurn: turnId,
      generationId: String(event.generation_id || ""),
      realtimeStatus: "active",
      createdAt: Date.now(),
    };
    response = { key, user, assistant };
    responses.set(key, response);
    if (segmented && Number.isFinite(sequence)) {
      pendingByTurn.set(sequence, response);
    }
    latest = response;
    conversation.entries.push(user, assistant);
    conversation.updatedAt = Date.now();
    scheduleRenderRealtimeTurns();
    return response;
  };
  if (!segmented) ensure();

  const persist = () => {
    conversation.updatedAt = Date.now();
    scheduleRenderRealtimeTurns();
    void persistConversation(conversation);
  };

  const archiveAudio = (response, role, audioBlob) => {
    if (!audioBlob?.size || !response) return;
    response.audioArchives ||= {};
    if (response.audioArchives[role]) return;
    response.audioArchives[role] = true;
    const target = role === "user" ? response.user : response.assistant;
    const label = role === "user" ? "input" : "output";
    const finalize = async () => {
      try {
        const file = new File(
          [audioBlob],
          `realtime-${label}-${Date.now()}.wav`,
          { type: "audio/wav" },
        );
        const info = await uploadFile(file, "audio");
        target.media = [
          ...(Array.isArray(target.media) ? target.media : []).filter((item) => item.type !== "audio"),
          { type: "audio", url: normalizeMediaUrl(info.served_url) },
        ];
      } catch (error) {
        response.assistant.error = `Could not archive realtime ${label} audio: ${error.message || error}`;
      }
      conversation.updatedAt = Date.now();
      scheduleRenderRealtimeTurns();
      await persistConversation(conversation);
      if (state.activeTab === "chat" && currentConversation()?.id === conversation.id) {
        renderConversation(conversation);
      }
    };
    void finalize();
  };

  return {
    speechStopped(event, audioBlob = null) {
      if (event?.discarded_reason) return;
      const response = ensure(event);
      archiveAudio(response, "user", audioBlob);
    },
    created(event) {
      ensure(event);
    },
    appendText(delta, event = {}) {
      const response = ensure(event);
      response.assistant.text += String(delta || "");
      conversation.updatedAt = Date.now();
      scheduleRenderRealtimeTurns();
    },
    done(event = {}, audioBlob = null) {
      const response = ensure(event);
      response.assistant.realtimeStatus = "done";
      persist();
      archiveAudio(response, "assistant", audioBlob);
    },
    cancelled(event = {}, audioBlob = null) {
      const response = ensure(event);
      response.assistant.realtimeStatus = "interrupted";
      persist();
      archiveAudio(response, "assistant", audioBlob);
    },
    finish(audioBlob) {
      if (segmented) {
        if (latest) persist();
        return;
      }
      const finalize = async () => {
        const response = latest || ensure();
        if (audioBlob?.size) {
          try {
            const file = new File([audioBlob], `personaplex-${Date.now()}.wav`, { type: "audio/wav" });
            const info = await uploadFile(file, "audio");
            response.assistant.media = [{ type: "audio", url: normalizeMediaUrl(info.served_url) }];
          } catch (error) {
            response.assistant.error = `Could not archive realtime audio: ${error.message || error}`;
          }
        }
        response.assistant.realtimeStatus = "done";
        conversation.updatedAt = Date.now();
        scheduleRenderRealtimeTurns();
        await persistConversation(conversation);
      };
      void finalize();
    },
    fail(error) {
      const response = latest || ensure();
      response.assistant.error = String(error?.message || error || "Realtime session failed");
      response.assistant.realtimeStatus = "failed";
      scheduleRenderRealtimeTurns();
    },
  };
}

class NativePcmDuplex {
  constructor(config, handlers = {}) {
    this.config = config;
    this.handlers = handlers;
    this.sampleRate = Number(config.sample_rate_hz || 24000);
    this.frameSamples = Number(config.frame_samples || 1920);
    this.inputFormat = String(config.input_format || (config.mode === "full_duplex" ? "pcm_f32le" : "pcm_s16le"));
    this.interruptOnSpeech = asBoolean(
      config.interruptOnSpeech ?? config.vad?.interrupt_on_speech ?? true,
    );
    this.bargeInConfirmation = String(
      config.vad?.client_barge_in?.confirmation || "client_energy",
    );
    if (!["client_energy", "server_vad"].includes(this.bargeInConfirmation)) {
      throw new Error(`Unsupported realtime barge-in confirmation ${this.bargeInConfirmation}`);
    }
    this.bargeInGate = new RealtimeBargeInGate(
      realtimeDeviceProfileOptions(config.vad?.client_barge_in),
      (generationId) => this.interruptPlaybackImmediately(generationId),
    );
    this.denoiser = new RealtimeAudioDenoiser(
      realtimeDeviceProfileOptions(config.audio_processing?.denoise),
      this.sampleRate,
    );
    this.player = createPcmStreamPlayer();
    this.playerGenerationId = "";
    this.stream = null;
    this.context = null;
    this.source = null;
    this.processor = null;
    this.websocket = null;
    this.resampler = null;
    this.stopping = false;
    this.overflowed = false;
    this.speaking = false;
    this.voiceMs = 0;
    this.silenceMs = 0;
    this.flushResolve = null;
    this.videoTimer = null;
    this.startReject = null;
    this.activeGenerationId = null;
    this.bargeInCandidateGenerationId = "";
    this.cancelledGenerations = new Set();
    this.cancelNotified = new Set();
    this.doneGenerations = new Set();
    this.pendingPlayback = new Map();
    this.flushDone = new Promise((resolve) => {
      this.flushResolve = resolve;
    });
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: realtimeAudioConstraints(),
      video: realtimeVideoSupported() && state.realtimeVideoRequested
        ? realtimeCameraConstraints()
        : false,
    });
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.context = new AudioContextClass({ sampleRate: this.sampleRate });
    if (this.context.sampleRate !== this.sampleRate) {
      this.resampler = new StreamingLinearResampler(this.context.sampleRate, this.sampleRate);
    }

    await new Promise((resolve, reject) => {
      this.startReject = reject;
      let settled = false;
      const timer = window.setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error("Timed out waiting for realtime session.created"));
        }
      }, 120000);
      const ready = () => {
        if (settled) return;
        settled = true;
        this.startReject = null;
        window.clearTimeout(timer);
        resolve();
      };
      const fail = (error) => {
        if (settled) {
          this.handlers.onError?.(error);
          return;
        }
        settled = true;
        this.startReject = null;
        window.clearTimeout(timer);
        reject(error);
      };
      const websocket = new WebSocket(nativeDuplexUrl(this.config));
      this.websocket = websocket;
      websocket.addEventListener("message", (message) => {
        try {
          const event = JSON.parse(String(message.data));
          const type = String(event.type || "");
          if (type === "session.created") {
            if (Number(event.sample_rate) !== this.sampleRate || Number(event.frame_samples) !== this.frameSamples) {
              throw new Error("Realtime server audio contract does not match WebUI config");
            }
            const sessionUpdate = {
              type: "session.update",
              voice: String(state.parameterValues.voice || this.config.voice || "Ethan"),
            };
            // Persona/instructions are sent only when the selected model
            // explicitly exposes a user-editable persona parameter. A fixed
            // model system prompt remains private Entry configuration.
            if (Object.prototype.hasOwnProperty.call(state.parameterValues, "persona")) {
              const persona = String(state.parameterValues.persona || "");
              sessionUpdate.persona = persona;
              sessionUpdate.instructions = persona;
            }
            websocket.send(JSON.stringify(sessionUpdate));
            ready();
          } else if (type === "response.created") {
            const generationId = String(event.generation_id || "");
            if (generationId) {
              this.bargeInCandidateGenerationId = "";
              this.bargeInGate.reset();
              const superseded = String(this.activeGenerationId || "");
              if (
                this.config.mode === "websocket_turns"
                  && superseded
                  && superseded !== generationId
              ) {
                // One physical player must never contain audio from two
                // turns. A new server generation is an ownership fence even
                // if the previous cancellation acknowledgement arrived late.
                this.cancelPlayback(superseded, { type: "response.superseded" });
              }
              this.activeGenerationId = generationId;
              if (this.config.mode === "websocket_turns") {
                if (this.playerGenerationId && this.playerGenerationId !== generationId) {
                  this.player.stop();
                  this.player = createPcmStreamPlayer();
                }
                this.playerGenerationId = generationId;
              }
              this.cancelledGenerations.delete(generationId);
              this.cancelNotified.delete(generationId);
              this.doneGenerations.delete(generationId);
              this.pendingPlayback.set(generationId, 0);
            }
            this.handlers.onResponseCreated?.(event);
          } else if (type === "response.text.delta") {
            const generationId = String(event.generation_id || "");
            if (generationId && this.cancelledGenerations.has(generationId)) return;
            this.handlers.onText?.(String(event.text || ""), event);
          } else if (type === "response.audio.delta") {
            const generationId = String(event.generation_id || "");
            if (generationId && this.cancelledGenerations.has(generationId)) return;
            if (
              this.config.mode === "websocket_turns"
                && generationId
                && generationId !== this.activeGenerationId
            ) return;
            const format = String(event.format || "pcm_s16le");
            const outputRate = Number(event.sample_rate || this.sampleRate);
            const data = format === "pcm_f32le"
              ? floatPcmToInt16Bytes(event.audio)
              : format === "pcm_s16le" ? base64ToBytes(event.audio) : null;
            if (!data) throw new Error(`Unsupported realtime output format ${format}`);
            if (generationId) {
              this.pendingPlayback.set(
                generationId,
                (this.pendingPlayback.get(generationId) || 0) + 1,
              );
            }
            this.player.append({
              data,
              sampleRate: outputRate,
              channels: 1,
              bitDepth: 16,
              onPlayed: () => this.acknowledgePlayback(event, data.byteLength / 2),
            });
          } else if (type === "input_audio_buffer.speech_started") {
            this.speaking = true;
            if (this.config.mode === "websocket_turns" && this.interruptOnSpeech) {
              const candidate = String(event.barge_in_candidate_generation_id || "");
              const interrupted = String(event.interrupted_generation_id || "");
              const ownsPlayback = (generationId) => Boolean(
                generationId
                  && generationId === this.activeGenerationId
                  && this.playerGenerationId === generationId,
              );
              this.bargeInCandidateGenerationId = ownsPlayback(candidate)
                ? candidate
                : "";
              if (
                this.bargeInConfirmation === "server_vad"
                  && this.bargeInCandidateGenerationId
              ) {
                // Silero has already established a speech-start transition.
                // Headset/echo-cancelled deployments can make that transition
                // authoritative instead of waiting for a second RMS threshold,
                // which otherwise leaves the next turn queued behind a slow
                // Token2Wav tail.
                this.requestCancellation(
                  this.bargeInCandidateGenerationId,
                  "server_vad_barge_in",
                );
              } else if (this.bargeInCandidateGenerationId) {
                // Local energy has been tracked while waiting for the server
                // VAD nomination. Reuse that streak so short commands such as
                // "stop" do not pay both thresholds serially.
                this.bargeInGate.confirm(this.bargeInCandidateGenerationId);
              } else {
                this.bargeInGate.reset();
              }
              if (ownsPlayback(interrupted)) {
                // Entry has already accepted and cancelled this no-PCM
                // generation. Fence locally while waiting for its idempotent
                // response.cancelled acknowledgement; do not send a second
                // reset that could overtake the incoming user audio.
                this.cancelPlayback(interrupted, event);
              }
            }
            this.handlers.onLevel?.(Math.max(0.03, Number(event.probability || 0)), true);
          } else if (type === "input_audio_buffer.speech_stopped") {
            this.speaking = false;
            this.bargeInCandidateGenerationId = "";
            this.bargeInGate.reset();
            let inputAudioBlob = null;
            if (event.audio) {
              const format = String(event.format || "pcm_s16le");
              const sampleRate = Number(event.sample_rate || this.sampleRate);
              if (format !== "pcm_s16le") throw new Error(`Unsupported archived input format ${format}`);
              inputAudioBlob = pcm16WavBlob(base64ToBytes(event.audio), sampleRate);
            }
            this.handlers.onSpeechStopped?.(event, inputAudioBlob);
            this.handlers.onLevel?.(0, false);
          } else if (type === "response.done") {
            const generationId = String(event.generation_id || "");
            if (generationId && this.cancelledGenerations.has(generationId)) return;
            const outputAudioBlob = this.config.mode === "websocket_turns"
              && generationId
              && this.playerGenerationId === generationId
              ? this.player.toWavBlob()
              : null;
            if (generationId) {
              // Seal against late appends while allowing every already
              // scheduled AudioBufferSource to play and ACK normally.
              // stop() remains reserved for cancel/superseding generations.
              if (this.playerGenerationId === generationId) this.player.finish();
              this.doneGenerations.add(generationId);
              this.releasePlayedGeneration(generationId);
            }
            this.handlers.onResponseDone?.(event, outputAudioBlob);
          } else if (type === "response.cancelled") {
            const generationId = String(event.generation_id || this.activeGenerationId || "");
            if (generationId) {
              if (this.bargeInCandidateGenerationId === generationId) {
                this.bargeInCandidateGenerationId = "";
              }
              this.cancelPlayback(generationId, event);
            }
          } else if (type === "response.frame.done" && event.operation === "flush") {
            this.flushResolve?.();
          } else if (type === "input_audio_buffer.drained") {
            this.flushResolve?.();
          } else if (type === "input_audio_buffer.committed" && this.config.mode === "full_duplex") {
            // Backwards-compatible full-duplex servers may use commit itself
            // as their terminal acknowledgement. Turn-segmenting servers emit
            // drained only after their response queue finishes.
            this.flushResolve?.();
          } else if (type === "error") {
            const error = new Error(String(event.message || "Realtime transport error"));
            if (event.fatal === false) {
              this.handlers.onRecoverableError?.(error, event);
              return;
            }
            this.flushResolve?.();
            fail(error);
          }
        } catch (error) {
          fail(error);
        }
      });
      websocket.addEventListener("error", () => fail(new Error("Realtime WebSocket connection failed")));
      websocket.addEventListener("close", () => {
        if (!this.stopping) fail(new Error("Realtime WebSocket closed unexpectedly"));
      });
    });
    if (this.stopping) throw new Error("Realtime connection was stopped");

    this.source = this.context.createMediaStreamSource(this.stream);
    this.processor = this.context.createScriptProcessor(2048, 1, 1);
    this.processor.onaudioprocess = (event) => {
      if (this.stopping || this.websocket?.readyState !== WebSocket.OPEN) return;
      if (this.websocket.bufferedAmount > 4 * 1024 * 1024) {
        if (!this.overflowed) {
          this.overflowed = true;
          this.handlers.onError?.(new Error("Realtime WebSocket backpressure limit exceeded"));
        }
        return;
      }
      const captured = new Float32Array(event.inputBuffer.getChannelData(0));
      const resampled = this.resampler ? this.resampler.push(captured) : captured;
      if (!resampled.length) return;
      const elapsedMs = resampled.length / this.sampleRate * 1000;
      const playbackEnergy = this.player.referenceEnergy?.() || 0;
      const cleaned = this.denoiser.process(resampled, playbackEnergy);
      const pcm = cleaned.samples;
      const energy = cleaned.energy;
      // Local RMS is only a confirmation signal. Server VAD must first
      // nominate the playback-overlapping generation, otherwise ordinary
      // microphone noise can stop a response locally without rolling the
      // model history back.
      const armedGeneration = this.interruptOnSpeech
        && this.activeGenerationId
        && this.playerGenerationId === this.activeGenerationId
        ? this.activeGenerationId
        : "";
      this.bargeInGate.update(
        energy,
        elapsedMs,
        armedGeneration,
        playbackEnergy,
        Boolean(
          armedGeneration
            && this.bargeInCandidateGenerationId === armedGeneration
        ),
      );
      this.updateVad(energy, elapsedMs);
      this.handlers.onLevel?.(energy, this.speaking);
      const bytes = this.inputFormat === "pcm_s16le"
        ? floatArrayToInt16Bytes(pcm)
        : new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
      this.websocket.send(JSON.stringify({
        type: "input_audio_buffer.append",
        format: this.inputFormat,
        sample_rate: this.sampleRate,
        audio: bytesToBase64(bytes),
      }));
    };
    this.source.connect(this.processor);
    this.processor.connect(this.context.destination);
    const videoTrack = this.stream.getVideoTracks()[0];
    if (videoTrack) this.startVideoSampling(videoTrack);
    if (this.context.state === "suspended") await this.context.resume();
  }

  startVideoSampling(videoTrack) {
    if (this.videoTimer) window.clearInterval(this.videoTimer);
    setRealtimePreviewStream(new MediaStream([videoTrack]), this.config.video);
    const canvas = document.createElement("canvas");
    const featureCanvas = document.createElement("canvas");
    const fps = Math.max(0.1, Number(this.config.video?.sample_fps || 1));
    this.videoTimer = window.setInterval(() => {
      if (this.stopping || this.websocket?.readyState !== WebSocket.OPEN) return;
      const video = els.realtimeVideoPreview;
      const encoded = encodeRealtimeVideoFrame(video, canvas, this.config.video);
      if (encoded) this.websocket.send(JSON.stringify({
        type: "input_video_frame.append",
        format: "jpeg",
        timestamp_ms: Math.round(performance.now()),
        image: encoded,
        signature: realtimeVideoSignature(canvas, featureCanvas),
      }));
    }, 1000 / fps);
  }

  async setVideoEnabled(enabled) {
    if (this.stopping || !this.stream) return;
    const currentTracks = this.stream.getVideoTracks();
    if (enabled) {
      if (currentTracks.some((track) => track.readyState === "live")) return;
      const camera = await openFacingCamera(state.realtimeCameraFacing);
      const track = camera.getVideoTracks()[0];
      if (!track || this.stopping) {
        camera.getTracks().forEach((item) => item.stop());
        return;
      }
      this.stream.addTrack(track);
      this.startVideoSampling(track);
      return;
    }

    if (this.videoTimer) window.clearInterval(this.videoTimer);
    this.videoTimer = null;
    for (const track of currentTracks) {
      this.stream.removeTrack(track);
      track.stop();
    }
    setRealtimePreviewStream(null);
    // Drop frames sampled before Disable video. This changes only the visual
    // input buffer; the realtime socket, audio turn and model KV stay alive.
    if (this.websocket?.readyState === WebSocket.OPEN) {
      this.websocket.send(JSON.stringify({ type: "input_video_buffer.clear" }));
    }
  }

  async switchCamera(facingMode) {
    if (this.stopping || !this.stream) return;
    const releaseCurrent = () => {
      for (const current of this.stream.getVideoTracks()) {
        this.stream.removeTrack(current);
        current.stop();
      }
    };
    const camera = await openFacingCamera(facingMode, releaseCurrent);
    const replacement = camera.getVideoTracks()[0];
    if (!replacement || this.stopping) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    releaseCurrent();
    state.realtimeCameraFacing = facingMode;
    this.stream.addTrack(replacement);
    this.startVideoSampling(replacement);
    if (this.websocket?.readyState === WebSocket.OPEN) {
      this.websocket.send(JSON.stringify({ type: "input_video_buffer.clear" }));
    }
  }

  releasePlayedGeneration(generationId) {
    if (!generationId || !this.doneGenerations.has(generationId)) return;
    if ((this.pendingPlayback.get(generationId) || 0) > 0) return;
    this.pendingPlayback.delete(generationId);
    this.doneGenerations.delete(generationId);
    if (this.activeGenerationId === generationId) this.activeGenerationId = null;
  }

  acknowledgePlayback(event, fallbackSamples) {
    const generationId = String(event.generation_id || "");
    if (generationId) {
      const remaining = Math.max(0, (this.pendingPlayback.get(generationId) || 1) - 1);
      this.pendingPlayback.set(generationId, remaining);
      this.releasePlayedGeneration(generationId);
    }
    if (this.websocket?.readyState !== WebSocket.OPEN) return;
    const ack = { type: "playback.ack" };
    if (generationId) ack.generation_id = generationId;
    if (event.playback_step !== undefined && event.playback_step !== null) {
      ack.playback_step = Number(event.playback_step);
    } else if (event.audio_seq !== undefined && event.audio_seq !== null) {
      ack.audio_seq = Number(event.audio_seq);
      ack.played_samples = Number(event.pcm_end_sample || fallbackSamples);
      ack.played_ms = Number(
        event.audio_end_ms
          || (ack.played_samples / Number(event.sample_rate || this.sampleRate) * 1000),
      );
    } else {
      return;
    }
    this.websocket.send(JSON.stringify(ack));
  }

  interruptPlaybackImmediately(generationId) {
    const interrupted = String(generationId || this.activeGenerationId || "");
    this.requestCancellation(interrupted, "client_barge_in");
  }

  requestCancellation(generationId, reason = "client_barge_in") {
    const interrupted = String(generationId || "");
    if (
      !interrupted
        || this.cancelledGenerations.has(interrupted)
        || this.cancelNotified.has(interrupted)
    ) return;
    // Fence locally before the WebSocket round trip, but always pair that
    // fence with exactly one backend cancellation so Thinker/Talker history
    // cannot advance invisibly after playback has stopped.
    this.cancelNotified.add(interrupted);
    this.cancelPlayback(interrupted, { type: reason });
    if (this.websocket?.readyState === WebSocket.OPEN) {
      this.websocket.send(JSON.stringify({
        type: "response.cancel",
        generation_id: interrupted,
        reason,
      }));
    }
  }

  cancelPlayback(generationId, event = {}) {
    if (!generationId) return;
    if (this.cancelledGenerations.has(generationId)) return;
    const outputAudioBlob = this.config.mode === "websocket_turns"
      && this.playerGenerationId === generationId
      ? this.player.toWavBlob()
      : null;
    this.cancelledGenerations.add(generationId);
    this.pendingPlayback.delete(generationId);
    this.doneGenerations.delete(generationId);
    if (this.activeGenerationId === generationId) this.activeGenerationId = null;
    this.bargeInGate.reset();
    // A delayed cancellation for generation N must not stop generation N+1.
    // Only the generation that owns the current WebAudio graph may tear it
    // down and replace it.
    if (!this.playerGenerationId || this.playerGenerationId === generationId) {
      this.player.stop();
      this.player = createPcmStreamPlayer();
      this.playerGenerationId = "";
    }
    this.handlers.onResponseCancelled?.(
      { ...event, generation_id: generationId },
      outputAudioBlob,
    );
  }

  updateVad(energy, elapsedMs) {
    const vad = this.config.vad || {};
    const location = String(vad.location || "browser");
    // Server VAD owns the speaking state through speech_started/stopped
    // events. Keep showing local energy, but never let a second RMS decision
    // overwrite the server's state machine.
    if (location === "server") return;
    if (!nativeVadSelected()) {
      this.speaking = false;
      this.voiceMs = 0;
      this.silenceMs = 0;
      return;
    }
    const threshold = Number(vad.energy_threshold || 0.025);
    if (energy > threshold) {
      this.silenceMs = 0;
      this.voiceMs += elapsedMs;
      if (this.voiceMs >= Number(vad.min_speech_ms || 64)) this.speaking = true;
    } else {
      this.voiceMs = 0;
      if (this.speaking) this.silenceMs += elapsedMs;
      if (this.silenceMs >= Number(vad.silence_ms || 800)) this.speaking = false;
    }
  }

  async stop({ graceful = true } = {}) {
    if (this.stopping) return;
    this.stopping = true;
    if (this.startReject) {
      this.startReject(new Error("Realtime connection was stopped"));
      this.startReject = null;
    }
    if (this.processor) {
      this.processor.onaudioprocess = null;
      try { this.processor.disconnect(); } catch { /* ignore */ }
    }
    try { this.source?.disconnect(); } catch { /* ignore */ }
    this.stream?.getTracks().forEach((track) => track.stop());
    if (this.videoTimer) window.clearInterval(this.videoTimer);
    this.videoTimer = null;
    try { await this.context?.close(); } catch { /* ignore */ }

    const cancellationGenerationId = String(this.activeGenerationId || "");
    if (this.websocket?.readyState === WebSocket.OPEN) {
      if (graceful) {
        this.websocket.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
        try {
          await Promise.race([
            this.flushDone,
            new Promise((_, reject) => window.setTimeout(() => reject(new Error("Realtime flush timed out")), 30000)),
          ]);
        } catch (error) {
          this.handlers.onError?.(error);
        }
      } else {
        this.websocket.send(JSON.stringify({
          type: "response.cancel",
          ...(cancellationGenerationId ? { generation_id: cancellationGenerationId } : {}),
        }));
      }
    }
    if (!graceful && cancellationGenerationId) {
      this.cancelPlayback(cancellationGenerationId, { type: "client_stop" });
    }
    if (graceful) this.player.finish();
    else this.player.stop();
    this.handlers.onComplete?.(this.player.toWavBlob());
    const websocket = this.websocket;
    if (websocket && websocket.readyState !== WebSocket.CLOSED) {
      const closed = new Promise((resolve) => {
        websocket.addEventListener("close", resolve, { once: true });
      });
      try { websocket.close(1000, "client stop"); } catch { /* ignore */ }
      await Promise.race([
        closed,
        new Promise((resolve) => window.setTimeout(resolve, 5000)),
      ]);
    }
    if (this.websocket === websocket) this.websocket = null;
  }
}

class VadVideoRecorder {
  constructor(stream) {
    this.stream = new MediaStream(stream.getVideoTracks());
    this.recorder = null;
    this.chunks = [];
  }

  start() {
    if (!this.stream.getVideoTracks().length || typeof MediaRecorder === "undefined") return;
    if (this.recorder && this.recorder.state !== "inactive") return;
    this.chunks = [];
    const candidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = candidates.find((type) => MediaRecorder.isTypeSupported(type));
    this.recorder = mimeType ? new MediaRecorder(this.stream, { mimeType }) : new MediaRecorder(this.stream);
    this.recorder.ondataavailable = (event) => {
      if (event.data?.size) this.chunks.push(event.data);
    };
    this.recorder.start(200);
  }

  stop() {
    const recorder = this.recorder;
    if (!recorder || recorder.state === "inactive") return Promise.resolve(null);
    return new Promise((resolve) => {
      recorder.onstop = () => {
        const blob = this.chunks.length
          ? new Blob(this.chunks, { type: recorder.mimeType || "video/webm" })
          : null;
        this.chunks = [];
        if (this.recorder === recorder) this.recorder = null;
        resolve(blob?.size ? blob : null);
      };
      recorder.stop();
    });
  }
}

window.OmniFlowRealtime = {
  ...(window.OmniFlowRealtime || {}),
  registerBrowserVadProvider,
};

async function processRealtimeSegment(blob, conversationId, videoBlob = null) {
  const conversation = state.conversations.find((item) => item.id === conversationId);
  if (!state.realtime || !conversation || state.activeConversationId !== conversationId) return;
  if (state.turnDone) await state.turnDone;
  if (!state.realtime || state.activeConversationId !== conversationId) return;

  setRealtimeStatus("Processing", "processing");
  const audioFile = new File([blob], `seg-${Date.now()}.wav`, { type: "audio/wav" });
  const audioInfo = await uploadFile(audioFile, "audio");
  const content = [{ type: "audio_url", audio_url: { url: audioInfo.url } }];
  const media = [{ type: "audio", url: normalizeMediaUrl(audioInfo.served_url) }];
  if (videoBlob?.size) {
    const videoFile = new File([videoBlob], `seg-${Date.now()}.webm`, { type: videoBlob.type || "video/webm" });
    const videoInfo = await uploadFile(videoFile, "video");
    content.push({ type: "video_url", video_url: { url: videoInfo.url } });
    media.push({ type: "video", url: normalizeMediaUrl(videoInfo.served_url) });
  }

  const multiTurnError = multiTurnBlocker(conversation, selectedModel());
  if (multiTurnError) {
    showRealtimeError(multiTurnError);
    state.realtime = false;
    els.realtimeToggle.checked = false;
    await toggleRealtime(false);
    updateRealtimeControl();
    return;
  }

  const turnId = uid();
  const message = { role: "user", content };
  lockConversationMode(conversation);
  if (!conversation.entries.length) conversation.title = "Realtime conversation";
  conversation.entries.push({
    role: "user", text: "", media,
    realtimeTurn: turnId,
    createdAt: Date.now(),
  });
  persistActiveConversationSettings(false);
  conversation.updatedAt = Date.now();
  await persistConversation(conversation);
  renderConversationList();
  scheduleRenderRealtimeTurns();
  if (state.activeConversationId === conversationId) {
    const bubble = addMsg("user", media.map((item) => (
      item.type === "video" ? partVideo(item.url) : partAudio(item.url)
    )).filter(Boolean));
    bubble.text.textContent = "";
  }
  await runTurn([message], conversation.id, { realtimeTurn: turnId });
  if (state.realtime) setRealtimeStatus("Listening", "listening");
}

async function applyRealtimeState(enabled) {
  const transition = ++state.realtimeTransition;
  state.realtime = enabled;

  const previousDuplex = state.realtimeDuplex;
  state.realtimeDuplex = null;
  // Start/stop and camera changes are UI control operations, not a request to
  // wait for an arbitrarily long model turn. Fence the old generation and
  // close promptly; VAD already commits completed utterances independently.
  if (previousDuplex) await previousDuplex.stop({ graceful: false });
  const previousVideoRecorder = state.realtimeVideoRecorder;
  state.realtimeVideoRecorder = null;
  if (previousVideoRecorder) await previousVideoRecorder.stop();
  const previousVad = state.realtimeVad;
  state.realtimeVad = null;
  if (previousVad) await previousVad.stop();
  setRealtimePreviewStream(null);

  if (!enabled) {
    stopRealtimePlayback();
    setRealtimeLevel(0, false);
    setRealtimeStatus("Ready", "idle");
    return;
  }
  const model = selectedModel();
  if (!realtimeModeEnabled(model)) {
    state.realtime = false;
    throw new Error("Current mode does not support realtime audio.");
  }

  showRealtimeError("");
  const nativeConfig = continuousRealtimeConfig(model);
  if (nativeConfig) {
    const turns = createNativeRealtimeTurns({ segmented: nativeConfig.mode === "websocket_turns" });
    let duplex = null;
    duplex = new NativePcmDuplex(nativeConfig, {
      onSpeechStopped: (event, audioBlob) => turns.speechStopped(event, audioBlob),
      onResponseCreated: (event) => turns.created(event),
      onText: (delta, event) => turns.appendText(delta, event),
      onResponseDone: (event, audioBlob) => turns.done(event, audioBlob),
      onResponseCancelled: (event, audioBlob) => turns.cancelled(event, audioBlob),
      onRecoverableError: (error) => turns.fail(error),
      onLevel: (energy, speaking) => setRealtimeLevel(energy, speaking),
      onComplete: (audioBlob) => turns.finish(audioBlob),
      onError: (error) => {
        turns.fail(error);
        showRealtimeError(`Native duplex error: ${error.message || error}`);
        if (state.realtimeDuplex === duplex) {
          state.realtime = false;
          els.realtimeToggle.checked = false;
          void toggleRealtime(false).finally(updateRealtimeControl);
        }
      },
    });
    state.realtimeDuplex = duplex;
    try {
      await duplex.start();
    } catch (error) {
      if (state.realtimeDuplex === duplex) state.realtimeDuplex = null;
      await duplex.stop({ graceful: false });
      turns.fail(error);
      throw error;
    }
    if (transition !== state.realtimeTransition || !state.realtime) {
      if (state.realtimeDuplex === duplex) state.realtimeDuplex = null;
      await duplex.stop({ graceful: false });
      return;
    }
    setRealtimeStatus(realtimeVadActive(model) ? "Listening" : "Live", "listening");
    return;
  }

  const includeVideo = realtimeVideoSupported(model) && state.realtimeVideoRequested;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: realtimeAudioConstraints(),
    video: includeVideo ? realtimeCameraConstraints() : false,
  });
  if (transition !== state.realtimeTransition || !state.realtime) {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }

  if (includeVideo) {
    setRealtimePreviewStream(stream, model?.realtime?.video);
    state.realtimeVideoRecorder = new VadVideoRecorder(stream);
  }

  const vadConfig = model?.realtime?.vad || {};
  const vad = createBrowserVad(
    vadConfig.provider || vadConfig.strategy,
    stream,
    async (audioBlob) => {
      const conversationId = state.activeConversationId;
      const videoBlob = state.realtimeVideoRecorder
        ? await state.realtimeVideoRecorder.stop()
        : null;
      const operation = () => processRealtimeSegment(audioBlob, conversationId, videoBlob);
      state.realtimeQueue = state.realtimeQueue.then(operation, operation);
      return state.realtimeQueue;
    },
    selectedRealtimeConfig(),
    (energy, recording) => setRealtimeLevel(energy, recording),
    () => {
      state.realtimeVideoRecorder?.start();
      if (selectedRealtimeConfig().interruptOnSpeech) {
        stopRealtimePlayback();
        if (state.speaking) void interrupt();
      }
    },
    (error) => showRealtimeError(`Realtime segment failed: ${error.message || error}`),
  );
  if (transition !== state.realtimeTransition || !state.realtime) {
    await vad.stop();
    return;
  }
  state.realtimeVad = vad;
  vad.start();
  setRealtimeStatus("Listening", "listening");
}

function toggleRealtime(enabled) {
  const run = async () => {
    state.realtimeTransitioning = true;
    updateRealtimeControl();
    try {
      return await applyRealtimeState(enabled);
    } finally {
      state.realtimeTransitioning = false;
      updateRealtimeControl();
    }
  };
  const operation = state.realtimeTransitionQueue.then(run, run);
  // Preserve serialization after a failed transition while returning the
  // original promise so the initiating caller still observes that failure.
  state.realtimeTransitionQueue = operation.catch(() => {});
  return operation;
}

async function toggleRealtimeVideo() {
  if (!realtimeVideoSupported()) return;
  const enabled = !state.realtimeVideoRequested;
  if (state.realtimeDuplex) {
    await state.realtimeDuplex.setVideoEnabled(enabled);
  } else if (state.realtime) {
    if (enabled) {
      const camera = await openFacingCamera(state.realtimeCameraFacing);
      setRealtimePreviewStream(camera);
      state.realtimeVideoRecorder = new VadVideoRecorder(camera);
    } else {
      const recorder = state.realtimeVideoRecorder;
      state.realtimeVideoRecorder = null;
      if (recorder) await recorder.stop();
      const camera = els.realtimeVideoPreview.srcObject;
      camera?.getTracks?.().forEach((track) => track.stop());
      setRealtimePreviewStream(null);
    }
  }
  state.realtimeVideoRequested = enabled;
  updateRealtimeControl();
}

async function switchRealtimeCamera() {
  if (!realtimeVideoSupported()) return;
  const nextFacing = state.realtimeCameraFacing === "environment" ? "user" : "environment";
  if (state.realtimeDuplex && state.realtimeVideoRequested) {
    await state.realtimeDuplex.switchCamera(nextFacing);
  } else if (state.realtime && state.realtimeVideoRequested) {
    await state.realtimeVideoRecorder?.stop();
    const stream = state.realtimeVad?.stream;
    if (!stream) {
      throw new Error("Realtime media stream is not available");
    }
    const releaseCurrent = () => {
      for (const current of stream.getVideoTracks()) {
        stream.removeTrack(current);
        current.stop();
      }
    };
    const camera = await openFacingCamera(nextFacing, releaseCurrent);
    const replacement = camera.getVideoTracks()[0];
    if (!replacement) throw new Error("Selected camera did not provide a video track");
    releaseCurrent();
    state.realtimeCameraFacing = nextFacing;
    stream.addTrack(replacement);
    setRealtimePreviewStream(stream);
    state.realtimeVideoRecorder = new VadVideoRecorder(stream);
    if (state.realtimeVad?.recording) state.realtimeVideoRecorder.start();
  } else {
    state.realtimeCameraFacing = nextFacing;
  }
  updateRealtimeControl();
}

async function pauseRealtimeForSessionBoundary() {
  const restartRealtime = Boolean(state.realtime);
  if (restartRealtime) {
    // The WebSocket captures state.sessionId when opened. Close that transport
    // before changing the backend history/KV namespace.
    state.realtime = false;
    els.realtimeToggle.checked = false;
    await toggleRealtime(false);
  }
  return restartRealtime;
}

async function resumeRealtimeAfterSessionBoundary(restartRealtime) {
  if (!restartRealtime) return;
  state.realtime = true;
  els.realtimeToggle.checked = true;
  try {
    await toggleRealtime(true);
  } catch (error) {
    state.realtime = false;
    els.realtimeToggle.checked = false;
    throw error;
  } finally {
    updateRealtimeControl();
  }
}

async function clearRealtimeTurns() {
  const previousConversation = currentConversation();
  if (!previousConversation) return;
  const restartRealtime = await pauseRealtimeForSessionBoundary();
  if (state.inflight) await interrupt();
  if (state.turnDone) await state.turnDone;

  // Clear is a visible conversation boundary: retain the completed realtime
  // transcript in its Chat row and always open a distinct Chat/session.
  previousConversation.updatedAt = Date.now();
  await persistConversation(previousConversation);
  const nextConversation = makeConversation();
  state.conversations.unshift(nextConversation);
  state.activeConversationId = nextConversation.id;
  state.sessionId = nextConversation.sessionId;
  state.attachments = [];
  renderConversation(nextConversation);
  renderAttachments();
  renderConversationList();
  applyConversationSelection(nextConversation);
  await persistConversation(nextConversation);
  await resumeRealtimeAfterSessionBoundary(restartRealtime);
}

function bindEvents() {
  syncMobileViewportHeight();
  window.addEventListener("resize", syncMobileViewportHeight, { passive: true });
  window.addEventListener("orientationchange", syncMobileViewportHeight, { passive: true });
  window.visualViewport?.addEventListener("resize", syncMobileViewportHeight, { passive: true });

  els.btnEntryConnect.addEventListener("click", () => {
    if (state.entryConnected) {
      disconnectEntry();
      return;
    }
    els.btnEntryConnect.disabled = true;
    void connectEntry()
      .catch((error) => showComposerError(`Entry connection failed: ${error.message || error}`))
      .finally(() => { els.btnEntryConnect.disabled = false; });
  });
  els.entryUrl.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      els.btnEntryConnect.click();
    }
  });

  els.taskSelect.addEventListener("change", () => {
    if (conversationModeLocked()) return applyConversationSelection(currentConversation());
    state.selectedTaskId = els.taskSelect.value;
    syncSelection(true);
  });

  els.familySelect.addEventListener("change", () => {
    if (conversationModeLocked()) return applyConversationSelection(currentConversation());
    state.selectedFamilyId = els.familySelect.value;
    renderTaskSelectors();
    renderModeSelect("", null);
    persistActiveConversationSettings(true);
    renderFamilyStatus();
    renderEmptyState();
    updateSendState();
  });

  els.modeSelect.addEventListener("change", () => {
    if (conversationModeLocked()) return applyConversationSelection(currentConversation());
    state.selectedModelId = els.modeSelect.value;
    renderModeSelect(state.selectedModelId, state.parameterValues);
    persistActiveConversationSettings(true);
    renderFamilyStatus();
    renderEmptyState();
    updateSendState();
    if (state.activeTab === "streaming-video") void streamingVideoTab.enter();
  });

  els.btnModelSettings.addEventListener("click", () => {
    state.showSettings = !state.showSettings;
    els.modelSettings.classList.toggle("hidden", !state.showSettings);
    els.btnModelSettings.setAttribute("aria-expanded", String(state.showSettings));
  });

  $("btn-model-settings-close").addEventListener("click", () => {
    state.showSettings = false;
    els.modelSettings.classList.add("hidden");
    els.btnModelSettings.setAttribute("aria-expanded", "false");
  });


  els.btnRealtime.addEventListener("click", () => {
    if (!els.btnRealtime.disabled) els.realtimeToggle.click();
  });

  els.btnRealtimeCamera.addEventListener("click", () => {
    void toggleRealtimeVideo().catch((error) => showRealtimeError(`Realtime video error: ${error.message || error}`));
  });

  els.btnRealtimeCameraSwitch.addEventListener("click", () => {
    void switchRealtimeCamera().catch((error) => showRealtimeError(`Camera switch error: ${error.message || error}`));
  });

  els.btnRealtimeClear.addEventListener("click", () => {
    void clearRealtimeTurns().catch((error) => {
      showRealtimeError(`Realtime clear failed: ${error.message || error}`);
    });
  });

  els.realtimeToggle.addEventListener("change", async (event) => {
    try {
      await toggleRealtime(event.target.checked);
    } catch (error) {
      event.target.checked = false;
      state.realtime = false;
      showRealtimeError(`Realtime error: ${error.message || error}`);
    } finally {
      updateRealtimeControl();
    }
  });

  els.realtimeVadToggle.addEventListener("change", () => {
    if (state.realtime && nativeDuplexConfig()) {
      setRealtimeLevel(0, false);
    }
  });

  els.realtimeVadProfile.addEventListener("change", () => {
    showRealtimeError("");
  });

  els.btnToggleAdvanced.addEventListener("click", () => {
    state.showAdvanced = !state.showAdvanced;
    renderParameterPanels();
  });

  els.btnNewChat.addEventListener("click", () => {
    setMobileHistoryOpen(false);
    void startNewConversation();
  });

  els.btnHistoryOpen.addEventListener("click", () => setMobileHistoryOpen(true));
  els.btnHistoryClose.addEventListener("click", () => setMobileHistoryOpen(false));
  els.conversationBackdrop.addEventListener("click", () => setMobileHistoryOpen(false));

  els.btnImage.addEventListener("click", () => {
    void pickAndUpload(els.fileImage, "image");
  });

  els.btnAudio.addEventListener("click", () => {
    void pickAndUpload(els.fileAudio, "audio");
  });

  els.btnVideo.addEventListener("click", () => {
    void pickAndUpload(els.fileVideo, "video");
  });

  els.btnRecord.addEventListener("click", () => {
    void toggleRecorder();
  });
  els.btnRecordStop.addEventListener("click", () => {
    stopRecorderCapture();
  });

  els.btnCamera.addEventListener("click", () => {
    void toggleCamera();
  });

  els.btnSend.addEventListener("click", () => {
    void doSend();
  });

  els.btnStop.addEventListener("click", () => {
    void interrupt();
  });

  let isComposing = false;
  let compositionEndedAt = 0;
  els.msg.addEventListener("compositionstart", () => {
    isComposing = true;
  });
  els.msg.addEventListener("compositionend", () => {
    isComposing = false;
    compositionEndedAt = performance.now();
  });
  els.msg.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    const compositionJustEnded = performance.now() - compositionEndedAt < 40;
    if (event.isComposing || isComposing || event.keyCode === 229 || compositionJustEnded) return;
    event.preventDefault();
    void doSend();
  });

  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setMobileHistoryOpen(false);
    if (state.activeTab === "realtime" && event.ctrlKey && event.key === "/" && !els.realtimeToggle.disabled) els.realtimeToggle.click();
  });

  els.msg.addEventListener("input", () => {
    els.msg.style.height = "auto";
    els.msg.style.height = `${Math.min(210, Math.max(44, els.msg.scrollHeight))}px`;
    updateSendState();
  });
}

async function bootstrap() {
  bindEvents();
  renderEmptyState();
  try {
    // The server-side configured URL is authoritative after a WebUI restart.
    // localStorage is only a fallback when the discovery request itself fails.
    let initialEntryUrl = "";
    try {
      const response = await fetch("api/entry", { cache: "no-store" });
      if (response.ok) {
        const payload = await response.json();
        initialEntryUrl = String(payload.entry_url || "").trim();
        state.allowEntrySwitch = payload.allow_entry_switch !== false;
        state.authRequired = Boolean(payload.auth_required);
        if (state.authRequired) installAuthFetchBridge();
      }
    } catch (_error) {
      // setEntryUrl below reports the actionable connection error.
    }
    state.entryUrl = initialEntryUrl || localStorage.getItem(ENTRY_URL_KEY) || DEFAULT_ENTRY_URL;
    renderEntryConnectionUI();
    await initializeConversations();
    if (!currentConversation()) await startNewConversation();
    state.ready = true;
    updateMediaButtons();
    updateSendState();
  } catch (error) {
    showComposerError(`Bootstrap failed: ${error.message || error}`);
    state.ready = true;
    updateSendState();
  }
  window.setInterval(async () => {
    if (!state.entryConnected) return;
    try {
      if (!state.models.length) await loadCatalog(true);
      await loadStatus(true);
    } catch (error) {
      console.debug("Entry polling failed", error);
    }
  }, ENTRY_POLL_MS);
}

void bootstrap();

// Timeline remains independent from chat initialization so it is always reachable.
const timeline = {
  profileSession: null,
  profileUrl: null,
  profileBusy: false,
};

function timelineFormatSeconds(value) {
  if (value == null || Number.isNaN(value)) return "-";
  const ms = value * 1000;
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${ms.toFixed(2)}ms`;
}

function timelineFormatValue(value) {
  if (value == null || Number.isNaN(value)) return "-";
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
  if (value === 0) return "0";
  return value >= 10 ? value.toFixed(1) : value.toFixed(2);
}

function timelineFormatCount(value) {
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
  return String(value);
}

function isValueMetric(name) {
  return name.startsWith("#") || name.includes("/#");
}

function timelineMetricLabel(name) {
  const beginEnd = name.match(/^(.+)_begin→\1_end$/);
  if (beginEnd) return `${beginEnd[1]} (begin→end)`;
  return name;
}

function sortTimelineMetrics(metrics) {
  const pipeline = metrics.filter((name) => !isValueMetric(name) && (name.includes("→") || name.includes(":"))).sort();
  const values = metrics.filter(isValueMetric).sort();
  const others = metrics.filter((name) => !pipeline.includes(name) && !values.includes(name)).sort();
  return [...pipeline, ...values, ...others];
}

function timelineQuantile(digest, quantile) {
  const centroids = digest?.centroids || [];
  if (!centroids.length) return Number.NaN;
  const total = centroids.reduce((sum, item) => sum + item[1], 0);
  if (centroids.length === 1) return centroids[0][0];
  const target = quantile * total;
  let cumulative = 0;
  for (let index = 0; index < centroids.length; index += 1) {
    const center = cumulative + centroids[index][1] * 0.5;
    if (target <= center) {
      if (index === 0) return centroids[0][0];
      const previousCenter = cumulative - centroids[index - 1][1] * 0.5;
      const span = center - previousCenter;
      const fraction = span > 0 ? (target - previousCenter) / span : 1;
      return centroids[index - 1][0] + fraction * (centroids[index][0] - centroids[index - 1][0]);
    }
    cumulative += centroids[index][1];
  }
  return centroids.at(-1)[0];
}

function timelineStats(stat) {
  const count = stat.count || 0;
  return {
    count,
    avg: count ? (stat.total || 0) / count : 0,
    p10: timelineQuantile(stat.digest, 0.1),
    p50: timelineQuantile(stat.digest, 0.5),
    p90: timelineQuantile(stat.digest, 0.9),
    p99: timelineQuantile(stat.digest, 0.99),
    max: stat.vmax ?? Number.NaN,
  };
}

function sortTimelineRows(body, key, direction) {
  const multiplier = direction === "asc" ? 1 : -1;
  const rows = Array.from(body.rows);
  rows.sort((left, right) => {
    const a = Number(left.dataset[key]);
    const b = Number(right.dataset[key]);
    if (!Number.isFinite(a)) return Number.isFinite(b) ? 1 : 0;
    if (!Number.isFinite(b)) return -1;
    return (a - b) * multiplier;
  });
  rows.forEach((row) => body.appendChild(row));
}

function enableTimelineTableSorting(table, body) {
  let activeKey = "avg";
  let direction = "desc";
  const headers = Array.from(table.querySelectorAll("th[data-sort]"));
  const apply = () => {
    sortTimelineRows(body, activeKey, direction);
    headers.forEach((header) => {
      const active = header.dataset.sort === activeKey;
      header.classList.toggle("sorted", active);
      header.classList.toggle("asc", active && direction === "asc");
      header.classList.toggle("desc", active && direction === "desc");
      header.setAttribute("aria-sort", active ? (direction === "asc" ? "ascending" : "descending") : "none");
    });
  };
  headers.forEach((header) => header.addEventListener("click", () => {
    const key = header.dataset.sort;
    if (key === activeKey) direction = direction === "desc" ? "asc" : "desc";
    else {
      activeKey = key;
      direction = "desc";
    }
    apply();
  }));
  apply();
}

function renderTimelineReport(report) {
  const root = $("tl-report");
  root.innerHTML = "";
  const roles = Object.keys(report || {}).sort();
  if (!roles.length) {
    root.innerHTML = '<div class="tl-empty">no data yet — run some requests first, then refresh</div>';
    return;
  }
  for (const role of roles) {
    const roleCard = document.createElement("section");
    roleCard.className = "tl-role-card";
    const roleTitle = document.createElement("h3");
    roleTitle.textContent = role;
    roleCard.appendChild(roleTitle);
    for (const group of Object.keys(report[role] || {}).sort()) {
      const metrics = report[role][group] || {};
      const card = document.createElement("div");
      card.className = "tl-card";
      const title = document.createElement("h4");
      title.textContent = group || "(ungrouped)";
      const table = document.createElement("table");
      table.className = "tl-table";
      table.innerHTML = '<thead><tr><th>metric</th><th data-sort="count">count</th><th data-sort="avg">avg</th><th data-sort="p10">p10</th><th data-sort="p50">p50</th><th data-sort="p90">p90</th><th data-sort="p99">p99</th><th data-sort="max">max</th></tr></thead>';
      const body = document.createElement("tbody");
      for (const metric of sortTimelineMetrics(Object.keys(metrics))) {
        const stat = metrics[metric]?.cum;
        if (!stat?.count) continue;
        const cells = timelineStats(stat);
        const format = isValueMetric(metric) ? timelineFormatValue : timelineFormatSeconds;
        const row = document.createElement("tr");
        Object.assign(row.dataset, {
          count: String(cells.count), avg: String(cells.avg), p10: String(cells.p10),
          p50: String(cells.p50), p90: String(cells.p90), p99: String(cells.p99),
          max: String(cells.max),
        });
        row.innerHTML = `<td class="tl-m" title="${escapeHtml(metric)}">${escapeHtml(timelineMetricLabel(metric))}</td><td>${timelineFormatCount(cells.count)}</td><td>${format(cells.avg)}</td><td>${format(cells.p10)}</td><td>${format(cells.p50)}</td><td>${format(cells.p90)}</td><td>${format(cells.p99)}</td><td>${format(cells.max)}</td>`;
        body.appendChild(row);
      }
      table.appendChild(body);
      enableTimelineTableSorting(table, body);
      card.append(title, table);
      roleCard.appendChild(card);
    }
    root.appendChild(roleCard);
  }
}

function entryFeatureUrl(path) {
  const entryUrl = state.entryUrl || DEFAULT_ENTRY_URL;
  return `${entryUrl.replace(/\/+$/, "")}/${String(path).replace(/^\/+/, "")}`;
}

function timelineUrl() {
  return entryFeatureUrl("timeline");
}


async function fetchTimeline() {
  if (timeline.profileSession || timeline.profileBusy) return;
  await timelineView.refresh();
}

function setTimelineProfileControls() {
  const active = Boolean(timeline.profileSession);
  $("tl-profile-start").disabled = active || timeline.profileBusy;
  $("tl-profile-end").disabled = !active || timeline.profileBusy;
  $("tl-refresh").disabled = active || timeline.profileBusy;
  $("tl-request-timeline").disabled = active || timeline.profileBusy;
  $("tl-request-select").disabled = timeline.profileBusy;
  $("tl-request-search").disabled = timeline.profileBusy;
}

async function timelineProfile(action) {
  if (timeline.profileBusy) return;
  const url = timeline.profileUrl || timelineUrl();
  const session = timeline.profileSession;
  timelineView.invalidate();
  const requestTimelineEnabled = $("tl-request-timeline").checked;
  timeline.profileBusy = true;
  setTimelineProfileControls();
  $("tl-status").textContent = action === "start"
    ? `starting profile at ${url} ...`
    : `ending profile ${session} ...`;
  try {
    const response = await fetch("api/timeline/profile", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        url, action, ...(session ? {session} : {}),
        ...(action === "start" ? {request_timeline: requestTimelineEnabled} : {}),
      }),
    });
    const payload = await response.json();
    if (!payload.ok) {
      if (action === "stop") {
        const partialReport = payload.data?.report || {};
        timeline.profileSession = null;
        timeline.profileUrl = null;
        if (Object.keys(partialReport).length && url === timelineUrl()) {
          timelineView.setAggregate(partialReport);
        }
        const ack = payload.data?.acknowledged_instances;
        const total = payload.data?.discovered_instances;
        const coverage = Number.isFinite(ack) && Number.isFinite(total) ? ` (${ack}/${total} instances)` : "";
        $("tl-status").textContent = `profile stop incomplete${coverage}: ${payload.data?.error || payload.error || `status ${payload.status}`}`;
        return;
      }
      $("tl-status").textContent = `profile ${action} failed: ${payload.data?.error || payload.error || `status ${payload.status}`}`;
      return;
    }
    if (action === "start") {
      timeline.profileSession = payload.data.session;
      timeline.profileUrl = url;
      // 后端已清空上一轮 request traces；同步清掉浏览器缓存，避免展示旧结果。
      timelineView.reset();
      const requestStatus = requestTimelineEnabled ? "request timeline enabled" : "request timeline disabled";
      $("tl-status").innerHTML = `profiling — session ${escapeHtml(timeline.profileSession)}; ${requestStatus}; run workload, then click end profile<span class="tl-from">source: ${escapeHtml(payload.url || url)}</span>`;
    } else {
      const report = payload.data?.report || {};
      timeline.profileSession = null;
      timeline.profileUrl = null;
      const download = payload.data.download_url
        ? ` · <a class="tl-download" href="${escapeHtml(payload.data.download_url)}" download>download JSON</a>`
        : "";
      $("tl-status").innerHTML = `profile complete — ${Object.keys(report).length} role(s) @ ${new Date().toLocaleTimeString()}; JSON: ${escapeHtml(payload.data.output_path || "unknown")}${download}<span class="tl-from">directory: ${escapeHtml(payload.data.output_dir || "unknown")}</span>`;
      if (url === timelineUrl()) timelineView.setAggregate(report);
      else { timelineView.reset(); $("tl-status").textContent = `Capture finished at ${url}; refresh to view the connected Entry.`; }
    }
  } catch (error) {
    $("tl-status").textContent = `profile ${action} failed: ${error}`;
  } finally {
    timeline.profileBusy = false;
    setTimelineProfileControls();
  }
}

const switchTabExtras = {};
const resourcesView = installResources({
  $,
  getEntryUrl: () => String(state.entryUrl || "").trim(),
  isConnected: () => Boolean(state.entryConnected),
});

const streamingVideoTab = installStreamingVideo({
  getConnection: () => ({ connected: state.entryConnected, model: selectedModel() }),
});

function switchTab(name) {
  setMobileHistoryOpen(false);
  const previous = state.activeTab;
  state.activeTab = name;
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  $("pane-chat").classList.toggle("hidden", name !== "chat");
  $("pane-realtime").classList.toggle("hidden", name !== "realtime");
  $("pane-streaming-video").classList.toggle("hidden", name !== "streaming-video");
  document.querySelector(".topbar-secondary")?.classList.toggle("hidden", name === "streaming-video" || name === "resources");
  if (name === "streaming-video") void streamingVideoTab.enter();
  else streamingVideoTab.leave();
  $("pane-timeline").classList.toggle("hidden", name !== "timeline");
  $("timeline-actions").classList.toggle("hidden", name !== "timeline");
  $("model-settings-entry").classList.toggle("hidden", ["streaming-video", "timeline", "profiler", "resources"].includes(name));
  if (["streaming-video", "timeline", "profiler", "resources"].includes(name) && state.showSettings) {
    state.showSettings = false;
    els.modelSettings.classList.add("hidden");
    els.btnModelSettings.setAttribute("aria-expanded", "false");
  }
  if (previous === "realtime" && name !== "realtime" && state.realtime) {
    state.realtime = false;
    els.realtimeToggle.checked = false;
    void toggleRealtime(false).finally(updateRealtimeControl);
  }
  if (name === "realtime") {
    void ensureRealtimeSelection().then(() => {
      renderRealtimeTurns();
      updateRealtimeControl();
    });
  }
  $("pane-resources").classList.toggle("hidden", name !== "resources");
  if (name === "resources") resourcesView.enter(); else resourcesView.leave();
  $("pane-profiler").classList.toggle("hidden", name !== "profiler");
  if (name === "profiler") switchTabExtras.profiler?.();
  if (name === "timeline") timelineView.enter();
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => switchTab(tab.dataset.tab)));
$("tl-refresh").addEventListener("click", () => void fetchTimeline());
$("tl-profile-start").addEventListener("click", () => void timelineProfile("start"));
$("tl-profile-end").addEventListener("click", () => void timelineProfile("stop"));
setTimelineProfileControls();
const timelineView = installTimelineView({ $, timelineUrl, renderReport: renderTimelineReport });

installProfiler({ $, switchTabExtras, entryUrl: () => state.entryUrl || DEFAULT_ENTRY_URL });
switchTab("resources");
