const $ = (id) => document.getElementById(id);

const els = {
  catalogIssues: $("catalog-issues"),
  composerModebar: $("composer-modebar"),
  composerSelectionControls: $("composer-selection-controls"),
  composerSelectionDescription: $("composer-selection-description"),
  btnAddMedia: $("btn-add-media"),
  mediaMenu: $("media-menu"),
  taskSegmented: $("task-segmented"),
  taskSelect: $("task-select"),
  familySelect: $("family-select"),
  modeSelect: $("mode-select"),
  btnModelSettings: $("btn-model-settings"),
  btnToggleAdvanced: $("btn-toggle-advanced"),
  btnNewChat: $("btn-new-chat"),
  btnImage: $("btn-image"),
  btnAudio: $("btn-audio"),
  btnVideo: $("btn-video"),
  btnRecord: $("btn-record"),
  btnRecordStop: $("btn-record-stop"),
  recordingTime: $("recording-time"),
  btnCamera: $("btn-camera"),
  btnRealtime: $("btn-realtime"),
  realtimeToggle: $("realtime-toggle"),
  realtimeState: $("realtime-state"),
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
  clientId: uid(),
  sessionId: uid(),
  conversationWriteQueue: Promise.resolve(),
  inflight: null,
  pendingSettingsCommit: null,
  turnDone: null,
  speaking: false,
  realtime: false,
  realtimeVad: null,
  realtimeTransition: 0,
  realtimeQueue: Promise.resolve(),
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

function makeChoicePill(label, active, onClick, disabled = false) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = `choice-pill${active ? " active" : ""}`;
  button.textContent = label;
  button.disabled = disabled;
  if (disabled) button.title = MODE_LOCK_MESSAGE;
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
    if (controls.childElementCount) {
      const divider = document.createElement("span");
      divider.className = "selection-divider";
      divider.setAttribute("aria-hidden", "true");
      controls.appendChild(divider);
    }
    for (const model of taskModels) {
      controls.appendChild(makeChoicePill(model.modeLabel, model.id === state.selectedModelId, () => {
        state.selectedModelId = model.id;
        renderModeSelect(model.id, state.parameterValues);
        persistActiveConversationSettings(true);
        renderFamilyStatus();
        renderEmptyState();
        updateSendState();
      }, locked));
    }
  }
}

function renderEmptyState() {
  const hasMessage = els.chat.querySelector(".msg") !== null;
  const existing = els.chat.querySelector(".chat-empty");
  const hasModeChoice = selectedFamilyModels().length > 1;
  // Mode selection only belongs to a new, empty conversation. Once a turn
  // exists the conversation is mode-locked, so the selector is removed.
  els.composerModebar.classList.add("hidden");
  if (hasMessage) {
    els.composerSelectionControls.innerHTML = "";
    els.composerSelectionDescription.textContent = "";
    if (existing) existing.remove();
    return;
  }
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
  const selectors = document.createElement("div");
  selectors.className = "welcome-selectors";
  const controls = document.createElement("div");
  controls.className = "selection-controls";
  const description = document.createElement("div");
  description.className = "selection-description";
  renderSelectionUi(controls, description);
  selectors.append(controls, description);
  node.append(h3, p, selectors);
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
    sessionId: uid(),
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
  el.className = "attach-audio";
  return el;
}

function partVideo(url) {
  const safeUrl = normalizeMediaUrl(url);
  if (!safeUrl) return null;
  const el = document.createElement("video");
  el.src = safeUrl;
  el.controls = true;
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

function addMsg(role, parts = []) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = role === "user" ? "you" : "assistant";

  const body = document.createElement("div");
  body.className = "body";
  for (const part of parts) body.appendChild(part);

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
    : ["text", "image", "audio", "video"];
  const modalities = new Set(rawModalities.map((item) => String(item || "").toLowerCase()));

  const policy = {
    textEnabled: modalities.has("text") || modalities.size === 0,
    perKind: {
      image: { enabled: modalities.has("image") || modalities.size === 0, min: 0, max: Number.POSITIVE_INFINITY },
      audio: { enabled: modalities.has("audio") || modalities.size === 0, min: 0, max: Number.POSITIVE_INFINITY },
      video: { enabled: modalities.has("video") || modalities.size === 0, min: 0, max: Number.POSITIVE_INFINITY },
    },
    total: { min: 0, max: Number.POSITIVE_INFINITY },
  };

  const totalRange = extractRange(constraints, ["attachments", "attachment", "files", "inputs"]);
  const imageRange = extractRange(constraints, ["image", "images"]);
  const audioRange = extractRange(constraints, ["audio", "audios"]);
  const videoRange = extractRange(constraints, ["video", "videos"]);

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

function attachmentCounts() {
  const counts = { image: 0, audio: 0, video: 0 };
  for (const item of state.attachments) {
    if (Object.prototype.hasOwnProperty.call(counts, item.kind)) counts[item.kind] += 1;
  }
  return counts;
}

function validateAttachments(forSend = false) {
  const errors = [];
  const counts = attachmentCounts();
  const policy = state.attachmentPolicy;

  for (const kind of ["image", "audio", "video"]) {
    const conf = policy.perKind[kind];
    const actual = counts[kind] || 0;
    if (!conf.enabled && actual > 0) errors.push(`Current mode does not support ${kind} attachments.`);
    if (actual < conf.min) errors.push(`Current mode requires at least ${conf.min} ${kind} attachment(s).`);
    if (actual > conf.max) errors.push(`Current mode allows at most ${conf.max} ${kind} attachment(s).`);
  }

  const total = state.attachments.length;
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

function renderFamilyStatus() {
  const familyState = familyServiceState(state.selectedFamilyId);
  const picker = els.familySelect.closest(".family-picker");
  picker.classList.remove("status-running", "status-stopped", "status-unknown");
  picker.classList.add(`status-${familyState}`);
}

function renderFamilySelect(preferred = "") {
  const families = normalizeFamilyRows();
  const valid = new Set(families.map((item) => item.id));
  if (preferred && valid.has(preferred)) state.selectedFamilyId = preferred;
  if (!valid.has(state.selectedFamilyId)) state.selectedFamilyId = families[0] ? families[0].id : "";

  els.familySelect.innerHTML = "";
  for (const family of families) {
    const option = document.createElement("option");
    option.value = family.id;
    option.textContent = family.label;
    els.familySelect.appendChild(option);
  }
  if (state.selectedFamilyId) els.familySelect.value = state.selectedFamilyId;
  const locked = conversationModeLocked();
  els.familySelect.disabled = locked;
  els.familySelect.title = locked && selectedFamilyModels().length > 1 ? MODE_LOCK_MESSAGE : "Model Family";
  renderFamilyStatus();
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
  const audioSupported = Boolean(
    navigator.mediaDevices?.getUserMedia
      && (window.AudioContext || window.webkitAudioContext),
  );

  const model = selectedModel();
  const capabilities = model && typeof model.capabilities === "object" ? model.capabilities : {};
  const realtimeSupported = asBoolean(capabilities.realtime ?? model?.realtime);
  const enabled = state.ready && realtimeSupported && audioSupported;
  els.realtimeToggle.disabled = !enabled;
  els.btnRealtime.disabled = !enabled;
  els.btnRealtime.classList.toggle("hidden", !enabled && !state.realtime);
  els.btnRealtime.classList.toggle("on", state.realtime);
  els.btnRealtime.setAttribute("aria-pressed", String(state.realtime));
  els.realtimeState.textContent = "";
  els.btnRealtime.setAttribute(
    "aria-label",
    state.realtime ? "End realtime voice call" : "Start realtime voice call",
  );
  els.btnRealtime.title = !audioSupported
    ? "Realtime audio is not supported by this browser"
    : !realtimeSupported
      ? "Current mode does not support realtime voice"
      : !state.ready ? "Models are still loading" : state.realtime
        ? "End realtime voice call"
        : "Start realtime voice call";
}

function updateMediaButtons() {
  const policy = state.attachmentPolicy;

  if (!policy.perKind.audio.enabled && state.recorder) {
    stopRecorderCapture();
  }
  const model = selectedModel();
  const capabilities = model && typeof model.capabilities === "object" ? model.capabilities : {};
  const realtimeSupported = asBoolean(capabilities.realtime ?? model?.realtime);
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
    conversation.sessionId = uid();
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

async function startNewConversation() {
  if (state.inflight) await interrupt();
  if (state.turnDone) await state.turnDone;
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
  if (!state.conversations.length) return;
  const latest = [...state.conversations].sort((a, b) => b.updatedAt - a.updatedAt)[0];
  state.activeConversationId = latest.id;
  state.sessionId = latest.sessionId;
  renderConversation(latest);
  renderConversationList();
}

async function loadCatalog(forceReload = false) {
  const suffix = forceReload ? "?force_reload=true" : "";
  const resp = await fetch(`/api/catalog${suffix}`);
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
}

async function loadStatus(refresh = true) {
  state.catalogStatus = null;
  state.statusByServiceId = {};
  renderFamilySelect(state.selectedFamilyId);
  updateSendState();
  const resp = await fetch(`/api/catalog/status?refresh=${refresh ? "true" : "false"}`);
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
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${attachment.kind}: ${attachment.name}`;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "x";
    remove.textContent = "×";
    remove.title = "Remove";
    remove.addEventListener("click", () => {
      state.attachments.splice(index, 1);
      renderAttachments();
      updateMediaButtons();
      updateSendState();
    });

    chip.appendChild(remove);
    els.attachments.appendChild(chip);
  }
}

async function uploadFile(file, kind) {
  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);
  const resp = await fetch("/api/upload", { method: "POST", body: form });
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

function buildUserMessage(text) {
  const content = [];
  for (const attachment of state.attachments) {
    if (attachment.kind === "image") content.push({ type: "image_url", image_url: { url: attachment.backend_url } });
    if (attachment.kind === "audio") content.push({ type: "audio_url", audio_url: { url: attachment.backend_url } });
    if (attachment.kind === "video") content.push({ type: "video_url", video_url: { url: attachment.backend_url } });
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
  req.metadata = { ...metadata, session_id: state.sessionId };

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

  const resp = await fetch("/v1/chat/completions", {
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
        if (part.type === "image_url" && part.image_url?.url) await onChunk({ media: { type: "image", url: String(part.image_url.url) } });
        if (part.type === "audio_url" && part.audio_url?.url) await onChunk({ media: { type: "audio", url: String(part.audio_url.url) } });
        if (part.type === "video_url" && part.video_url?.url) await onChunk({ media: { type: "video", url: String(part.video_url.url) } });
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
    await fetch("/api/interrupt", {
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

function runTurn(messages, conversationId) {
  const execution = runTurnInternal(messages, conversationId);
  const completion = execution.finally(() => {
    if (state.turnDone === completion) state.turnDone = null;
  });
  state.turnDone = completion;
  return completion;
}

async function runTurnInternal(messages, conversationId) {
  const conversation = state.conversations.find((item) => item.id === conversationId);
  if (!conversation) return;

  const assistantEntry = { role: "assistant", text: "", reasoning: "", media: [], error: "" };
  conversation.entries.push(assistantEntry);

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
  };

  const appendAnswer = (value) => {
    if (!value) return;
    clearGenerating();
    bubble.text.textContent += value;
    assistantEntry.text += value;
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
    await sendChat(messages, async ({ text, reasoning, media, error }) => {
      if (reasoning) appendReasoning(reasoning);
      if (text) consumeText(text);
      if (media?.url) {
        clearGenerating();
        const normalized = { ...media, url: normalizeMediaUrl(media.url) };
        if (!renderedMedia.has(normalized.url)) {
          renderedMedia.add(normalized.url);
          const element = normalized.type === "audio"
            ? partAudio(normalized.url)
            : normalized.type === "video"
            ? partVideo(normalized.url)
            : partImage(normalized.url);
          bubble.body.insertBefore(element, bubble.text);
          if (!assistantEntry.media.some((item) => item.url === normalized.url)) assistantEntry.media.push(normalized);
        }
        scrollChatToBottom();
      }
      if (error) {
        clearGenerating();
        assistantEntry.error = String(error);
        appendErrorPanel(bubble.body, assistantEntry.error);
      }
    });
  } catch (error) {
    if (error.name !== "AbortError") {
      clearGenerating();
      assistantEntry.error = error.message || String(error);
      appendErrorPanel(bubble.body, assistantEntry.error, "Request error");
    } else {
      bubble.text.textContent = "";
      bubble.text.classList.remove("generating");
    }
  } finally {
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

    const hasOutput = Boolean(assistantEntry.text || assistantEntry.reasoning || assistantEntry.media.length || assistantEntry.error);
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

function encodePcm16Wav(chunks, sampleRate) {
  const sampleCount = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const buffer = new ArrayBuffer(44 + sampleCount * 2);
  const view = new DataView(buffer);
  const writeText = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + sampleCount * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, "data");
  view.setUint32(40, sampleCount * 2, true);
  let offset = 44;
  for (const chunk of chunks) {
    for (const value of chunk) {
      const sample = Math.max(-1, Math.min(1, value));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

class PcmWavRecorder {
  constructor(source, context, onstop) {
    this.context = context;
    this.onstop = onstop;
    this.chunks = [];
    this.recording = false;
    this.processor = context.createScriptProcessor(4096, 1, 1);
    this.processor.onaudioprocess = (event) => {
      if (this.recording) this.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    };
    source.connect(this.processor);
    this.processor.connect(context.destination);
  }

  start() {
    this.chunks = [];
    this.recording = true;
  }

  async stop() {
    if (!this.recording) return;
    this.recording = false;
    const blob = encodePcm16Wav(this.chunks, this.context.sampleRate);
    this.chunks = [];
    await this.onstop(blob);
  }

  disconnect() {
    this.processor.disconnect();
    this.processor.onaudioprocess = null;
  }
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

class RmsVad {
  constructor(stream, onSegment) {
    this.stream = stream;
    this.onSegment = onSegment;
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.context = new AudioContextClass({ sampleRate: 16000 });
    this.source = this.context.createMediaStreamSource(stream);
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 1024;
    this.source.connect(this.analyser);
    this.buffer = new Float32Array(this.analyser.fftSize);
    this.recording = false;
    this.silenceMs = 0;
    this.voiceMs = 0;
    this.startedAt = 0;
    this.stopped = false;
    this.wavRecorder = new PcmWavRecorder(this.source, this.context, async (blob) => {
      if (blob.size > 844) await this.onSegment(blob);
      this.recording = false;
      this.silenceMs = 0;
      this.voiceMs = 0;
    });
    this.tick = this.tick.bind(this);
  }

  start() { this.frame = requestAnimationFrame(this.tick); }

  async stop() {
    if (this.stopped) return;
    this.stopped = true;
    if (this.frame) cancelAnimationFrame(this.frame);
    if (this.wavRecorder.recording) {
      try { await this.wavRecorder.stop(); } catch { /* ignore */ }
    }
    this.wavRecorder.disconnect();
    this.stream.getTracks().forEach((track) => track.stop());
    try { await this.context.close(); } catch { /* ignore */ }
  }

  tick() {
    if (this.stopped) return;
    this.analyser.getFloatTimeDomainData(this.buffer);
    let sum = 0;
    for (const sample of this.buffer) sum += sample * sample;
    const energy = Math.sqrt(sum / this.buffer.length);
    if (energy > 0.025) {
      this.silenceMs = 0;
      this.voiceMs += 16;
      if (!this.recording && this.voiceMs > 50) {
        this.recording = true;
        this.startedAt = performance.now();
        if (state.speaking) void interrupt();
        try { this.wavRecorder.start(); } catch { /* ignore */ }
      }
    } else {
      this.voiceMs = 0;
      if (this.recording) {
        this.silenceMs += 16;
        if (this.silenceMs > 800 && performance.now() - this.startedAt > 250 && this.wavRecorder.recording) {
          void this.wavRecorder.stop();
        }
      }
    }
    this.frame = requestAnimationFrame(this.tick);
  }
}

async function processRealtimeSegment(blob, conversationId) {
  const conversation = state.conversations.find((item) => item.id === conversationId);
  if (!state.realtime || !conversation || state.activeConversationId !== conversationId) return;
  if (state.turnDone) await state.turnDone;
  if (!state.realtime || state.activeConversationId !== conversationId) return;
  const file = new File([blob], `seg-${Date.now()}.wav`, { type: "audio/wav" });
  const info = await uploadFile(file, "audio");
  const mediaUrl = normalizeMediaUrl(info.served_url);
  const multiTurnError = multiTurnBlocker(conversation, selectedModel());
  if (multiTurnError) {
    showComposerError(multiTurnError);
    state.realtime = false;
    els.realtimeToggle.checked = false;
    await toggleRealtime(false);
    updateRealtimeControl();
    return;
  }
  const message = { role: "user", content: [{ type: "audio_url", audio_url: { url: info.url } }] };
  lockConversationMode(conversation);
  if (!conversation.entries.length) conversation.title = "Voice conversation";
  conversation.entries.push({ role: "user", text: "", media: [{ type: "audio", url: mediaUrl }] });
  persistActiveConversationSettings(false);
  conversation.updatedAt = Date.now();
  await persistConversation(conversation);
  renderConversationList();
  if (state.activeConversationId === conversationId) {
    const bubble = addMsg("user", [partAudio(mediaUrl)]);
    bubble.text.textContent = "";
  }
  await runTurn([message], conversation.id);
}

async function toggleRealtime(enabled) {
  const transition = ++state.realtimeTransition;
  state.realtime = enabled;

  const previousVad = state.realtimeVad;
  state.realtimeVad = null;
  if (previousVad) await previousVad.stop();

  if (!enabled) return;
  const model = selectedModel();
  const capabilities = model && typeof model.capabilities === "object" ? model.capabilities : {};
  if (!asBoolean(capabilities.realtime ?? model?.realtime)) {
    state.realtime = false;
    throw new Error("Current mode does not support realtime voice.");
  }

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  if (transition !== state.realtimeTransition || !state.realtime) {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }

  const vad = new RmsVad(stream, (blob) => {
    const conversationId = state.activeConversationId;
    const operation = () => processRealtimeSegment(blob, conversationId);
    state.realtimeQueue = state.realtimeQueue.then(operation, operation);
    return state.realtimeQueue;
  });
  if (transition !== state.realtimeTransition || !state.realtime) {
    await vad.stop();
    return;
  }
  state.realtimeVad = vad;
  vad.start();
}

function bindEvents() {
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

  els.btnAddMedia.addEventListener("click", (event) => {
    event.stopPropagation();
    const hidden = els.mediaMenu.classList.toggle("hidden");
    els.btnAddMedia.setAttribute("aria-expanded", String(!hidden));
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".add-menu-wrap")) {
      els.mediaMenu.classList.add("hidden");
      els.btnAddMedia.setAttribute("aria-expanded", "false");
    }
  });
  els.mediaMenu.addEventListener("click", () => {
    els.mediaMenu.classList.add("hidden");
    els.btnAddMedia.setAttribute("aria-expanded", "false");
  });

  els.btnRealtime.addEventListener("click", () => {
    if (!els.btnRealtime.disabled) els.realtimeToggle.click();
  });

  els.realtimeToggle.addEventListener("change", async (event) => {
    try {
      await toggleRealtime(event.target.checked);
    } catch (error) {
      event.target.checked = false;
      state.realtime = false;
      showComposerError(`Realtime mic error: ${error.message || error}`);
    } finally {
      updateRealtimeControl();
    }
  });

  els.btnToggleAdvanced.addEventListener("click", () => {
    state.showAdvanced = !state.showAdvanced;
    renderParameterPanels();
  });

  els.btnNewChat.addEventListener("click", () => {
    void startNewConversation();
  });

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
    if (event.ctrlKey && event.key === "/" && !els.realtimeToggle.disabled) els.realtimeToggle.click();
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
    await initializeConversations();
    if (!currentConversation()) await startNewConversation();
    await loadCatalog(false);
    await loadStatus(true);
    state.ready = true;
    updateMediaButtons();
    updateSendState();
  } catch (error) {
    showComposerError(`Bootstrap failed: ${error.message || error}`);
    state.ready = true;
    updateSendState();
  }
}

void bootstrap();

// Timeline remains independent from chat initialization so it is always reachable.
const timeline = {
  defaultUrl: "/timeline",
  auto: null,
  windows: ["cum", "w60", "w300", "w900"],
  activeWindows: new Set(["cum", "w60"]),
  last: null,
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

function renderTimelineWindows() {
  const box = $("tl-wins");
  box.innerHTML = "";
  for (const windowName of timeline.windows) {
    const button = document.createElement("button");
    button.className = `tl-chip${timeline.activeWindows.has(windowName) ? " on" : ""}`;
    button.textContent = windowName;
    button.addEventListener("click", () => {
      if (timeline.activeWindows.has(windowName)) timeline.activeWindows.delete(windowName);
      else timeline.activeWindows.add(windowName);
      renderTimelineWindows();
      if (timeline.last) renderTimelineReport(timeline.last);
    });
    box.appendChild(button);
  }
}

function renderTimelineReport(report) {
  const root = $("tl-report");
  root.innerHTML = "";
  const roles = Object.keys(report || {}).sort();
  if (!roles.length) {
    root.innerHTML = '<div class="tl-empty">no data yet — run some requests first, then refresh</div>';
    return;
  }
  const windows = timeline.windows.filter((name) => timeline.activeWindows.has(name));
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
      table.innerHTML = "<thead><tr><th>metric</th><th>win</th><th>count</th><th>avg</th><th>p10</th><th>p50</th><th>p90</th><th>p99</th><th>max</th></tr></thead>";
      const body = document.createElement("tbody");
      for (const metric of sortTimelineMetrics(Object.keys(metrics))) {
        let first = true;
        for (const windowName of windows) {
          const stat = metrics[metric]?.[windowName];
          if (!stat?.count) continue;
          const cells = timelineStats(stat);
          const format = isValueMetric(metric) ? timelineFormatValue : timelineFormatSeconds;
          const row = document.createElement("tr");
          row.innerHTML = `<td class="tl-m">${first ? escapeHtml(metric) : ""}</td><td class="tl-w">${windowName}</td><td>${timelineFormatCount(cells.count)}</td><td>${format(cells.avg)}</td><td>${format(cells.p10)}</td><td>${format(cells.p50)}</td><td>${format(cells.p90)}</td><td>${format(cells.p99)}</td><td>${format(cells.max)}</td>`;
          body.appendChild(row);
          first = false;
        }
      }
      table.appendChild(body);
      card.append(title, table);
      roleCard.appendChild(card);
    }
    root.appendChild(roleCard);
  }
}

async function fetchTimeline() {
  const url = $("tl-url").value.trim() || timeline.defaultUrl;
  $("tl-url").value = url;
  $("tl-status").textContent = `loading ${url} ...`;
  try {
    const response = await fetch(`api/timeline?url=${encodeURIComponent(url)}`);
    const payload = await response.json();
    if (!payload.ok) {
      $("tl-status").textContent = `error: ${payload.error || `status ${payload.status}`}`;
      return;
    }
    const report = payload.data?.report || {};
    timeline.last = report;
    $("tl-status").innerHTML = `ok — ${Object.keys(report).length} role(s) @ ${new Date().toLocaleTimeString()}<span class="tl-from">source: ${escapeHtml(payload.url || url)}</span>`;
    renderTimelineReport(report);
  } catch (error) {
    $("tl-status").textContent = `fetch failed: ${error}`;
  }
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  $("pane-chat").classList.toggle("hidden", name !== "chat");
  $("pane-timeline").classList.toggle("hidden", name !== "timeline");
  $("topright-chat").classList.toggle("hidden", name !== "chat");
  $("topright-tl").classList.toggle("hidden", name !== "timeline");
  if (name === "timeline" && timeline.last == null) void fetchTimeline();
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => switchTab(tab.dataset.tab)));
$("tl-refresh").addEventListener("click", () => void fetchTimeline());
$("tl-auto").addEventListener("change", (event) => {
  if (timeline.auto) window.clearInterval(timeline.auto);
  timeline.auto = event.target.checked ? window.setInterval(fetchTimeline, 5000) : null;
});
$("tl-url").addEventListener("keydown", (event) => {
  if (event.key === "Enter") void fetchTimeline();
});
renderTimelineWindows();
fetch("api/timeline/default")
  .then((response) => response.json())
  .then((payload) => { $("tl-url").value = payload.url || timeline.defaultUrl; })
  .catch(() => { $("tl-url").value = timeline.defaultUrl; });
