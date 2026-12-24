const NS = 'http://www.w3.org/2000/svg';
const unknown = '-';

const STATE_LABELS = {
  busy: '繁忙',
  backpressured: '反压',
  normal: '正常',
  idle: '空闲',
  unknown: '未知',
};

function hslRoleTheme(hue) {
  const h = ((Math.round(hue) % 360) + 360) % 360;
  // Avoid muddy yellow-green lightness traps by slightly tuning lightness for warm yellow/lime hues
  const isWarmYellow = h >= 42 && h <= 80;
  const accentL = isWarmYellow ? 42 : 46;
  const textL = isWarmYellow ? 30 : 34;
  const tintL = isWarmYellow ? 93 : 94;
  const borderL = isWarmYellow ? 74 : 78;
  return {
    accent: `hsl(${h} 78% ${accentL}%)`,
    tint: `hsl(${h} 78% ${tintL}%)`,
    border: `hsl(${h} 66% ${borderL}%)`,
    text: `hsl(${h} 74% ${textL}%)`,
  };
}

const DEFAULT_ROLE_THEME = hslRoleTheme(220);

export function buildRoleColorMap(roleNames) {
  // Dynamically distribute hues maximally apart across the 360-degree wheel based on actual role count N.
  const unique = [...new Set((roleNames || []).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  const count = Math.max(1, unique.length);
  const colorMap = new Map();
  // Curated perceptual anchor hues for small N (maximally distinct across blue/orange/green/purple/rose/cyan/amber)
  // and uniform 360/N wheel separation for arbitrary N.
  const step = 360 / count;
  const startHue = 220;
  for (let index = 0; index < unique.length; index++) {
    // Interleave opposite sides of the wheel so adjacent alphabetical roles (e.g. llm, llm_prefill, llm_prefill_long)
    // never land on neighboring hues!
    const permuted = count <= 2
      ? index
      : (index % 2 === 0 ? index / 2 : Math.ceil(count / 2) + Math.floor(index / 2));
    const hue = (startHue + permuted * step) % 360;
    colorMap.set(unique[index], hslRoleTheme(hue));
  }
  return colorMap;
}

function truncateText(text, maxChars) {
  const str = String(text || '');
  return str.length > maxChars ? `${str.slice(0, maxChars - 1)}…` : str;
}

function inferGenericMetricUnit(metricKey) {
  const key = String(metricKey || '');
  if (key.endsWith('_pct') || key.endsWith('_percent')) return '%';
  if (key.endsWith('_ms')) return ' ms';
  if (key.endsWith('_s') || key.endsWith('_sec')) return ' s';
  return '';
}

function resolveInstanceInterfaceMetrics(inst, ifaceNode) {
  if (!inst || !inst.fresh) return {};
  const merged = {};
  if (inst.metrics && typeof inst.metrics === 'object') {
    Object.assign(merged, inst.metrics);
  }
  const byIface = inst.interface_metrics;
  if (byIface && typeof byIface === 'object') {
    const candidates = ifaceNode
      ? [ifaceNode.interface, `${ifaceNode.role}.${ifaceNode.interface}`, ifaceNode.id]
      : Object.keys(byIface);
    for (const key of candidates) {
      const bucket = byIface[key];
      if (bucket && typeof bucket === 'object') {
        Object.assign(merged, bucket);
      }
    }
  }
  return merged;
}

export function parseValidatedNumber(raw, {
  min = null,
  exclusiveMin = null,
  max = null,
  integer = false,
  label = '数值',
} = {}) {
  const text = String(raw ?? '').trim();
  if (!text) return { ok: false, error: `${label}不能为空` };
  const pattern = integer ? /^-?\d+$/ : /^-?(?:\d+\.?\d*|\.\d+)$/;
  if (!pattern.test(text)) {
    return { ok: false, error: `${label}必须为${integer ? '整数' : '合法数字'}` };
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    return { ok: false, error: `${label}必须为有限数字` };
  }
  if (integer && !Number.isInteger(value)) {
    return { ok: false, error: `${label}必须为整数` };
  }
  if (exclusiveMin != null && !(value > exclusiveMin)) {
    return { ok: false, error: `${label}必须大于 ${exclusiveMin}` };
  }
  if (min != null && value < min) {
    return { ok: false, error: `${label}不能小于 ${min}` };
  }
  if (max != null && value > max) {
    return { ok: false, error: `${label}不能大于 ${max}` };
  }
  return { ok: true, value };
}

function resolveEffectiveInterfaceOverride(scheduling, node) {
  if (!scheduling || !node) return { roleOverride: {}, interfaceOverride: {}, overrideKey: null };
  const roleOverrides = scheduling.role_overrides || {};
  const ifaceOverrides = scheduling.interface_overrides || {};
  const roleOverride = roleOverrides[node.role] || {};
  const shortKey = `${node.role}.${node.interface}`;
  const canonicalKey = node.id;
  const interfaceOverride = {
    ...(ifaceOverrides[shortKey] || {}),
    ...(ifaceOverrides[canonicalKey] || {}),
  };
  const overrideKey = ifaceOverrides[canonicalKey]
    ? canonicalKey
    : (ifaceOverrides[shortKey] ? shortKey : null);
  return { roleOverride, interfaceOverride, overrideKey };
}

export function roleSummary(role) {
  const rows = (role.instances || []).flatMap(instance => instance.dp || []);
  const complete = rows.length > 0 && rows.every(dp => dp.fresh && Number.isFinite(dp.running_requests));
  return {
    replicas: (role.instances || []).length,
    dps: rows.length,
    running: complete ? rows.reduce((sum, dp) => sum + dp.running_requests, 0) : null,
  };
}

export function computeStats(values) {
  const nums = values.filter(v => Number.isFinite(v)).sort((a, b) => a - b);
  if (!nums.length) return null;
  const n = nums.length;
  const mean = nums.reduce((s, v) => s + v, 0) / n;
  const variance = nums.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
  const pct = p => {
    if (n === 1) return nums[0];
    const idx = (p / 100) * (n - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return nums[lo] + (nums[hi] - nums[lo]) * (idx - lo);
  };
  return { count: n, min: nums[0], max: nums[n - 1], mean, variance, std: Math.sqrt(variance), p50: pct(50), p90: pct(90), p95: pct(95), p99: pct(99) };
}

function fmtNum(v, digits = 2) {
  return Number.isFinite(v) ? (Math.abs(v - Math.round(v)) < 1e-6 ? String(Math.round(v)) : v.toFixed(digits)) : '-';
}

function dpKvUtilPct(dp) {
  const pools = dp?.resources && typeof dp.resources === 'object' ? Object.values(dp.resources) : [];
  let maxUtil = null;
  for (const pool of pools) {
    const kinds = Array.isArray(pool?.kinds) ? pool.kinds : [];
    if (kinds.length && !kinds.includes('kv')) continue;
    const load = pool?.load || pool;
    const cap = Number(load?.capacity);
    const avail = Number(load?.effective_available ?? load?.available);
    if (cap > 0 && Number.isFinite(avail)) {
      const u = Math.max(0, Math.min(100, ((cap - Math.min(avail, cap)) / cap) * 100));
      maxUtil = maxUtil === null ? u : Math.max(maxUtil, u);
    }
  }
  return maxUtil;
}

function computeRoleStages(roles, edges) {
  const roleNames = new Set(roles.map(r => r.role));
  const ingress = new Set(roles.filter(r => r.is_ingress).map(r => r.role));
  const adj = new Map();
  const indeg = new Map([...roleNames].map(r => [r, 0]));
  const hasReturnToIngress = new Set();
  for (const e of edges || []) {
    if (!e || e.source === e.target || !roleNames.has(e.source) || !roleNames.has(e.target)) continue;
    if (ingress.has(e.target) && !ingress.has(e.source)) {
      hasReturnToIngress.add(e.source);
      continue;
    }
    if (!adj.has(e.source)) adj.set(e.source, new Set());
    if (!adj.get(e.source).has(e.target)) {
      adj.get(e.source).add(e.target);
      indeg.set(e.target, (indeg.get(e.target) || 0) + 1);
    }
  }
  const allZero = roles.length > 1 && roles.every(r => !r.stage);
  const stages = new Map(
    roles.map(r => [r.role, !allZero && Number.isFinite(r.stage) ? r.stage : 0]),
  );
  if (allZero) {
    const queue = [...indeg.entries()].filter(([, d]) => d === 0).map(([r]) => r).sort();
    const visited = new Set();
    while (queue.length) {
      const cur = queue.shift();
      if (visited.has(cur)) continue;
      visited.add(cur);
      const s = stages.get(cur) || 0;
      for (const nxt of adj.get(cur) || []) {
        if ((stages.get(nxt) || 0) <= s) stages.set(nxt, s + 1);
        indeg.set(nxt, (indeg.get(nxt) || 1) - 1);
        if (indeg.get(nxt) === 0) queue.push(nxt);
      }
    }
  }
  // Pure graph-topology refinement (zero role-name hardcoding): a role with an
  // edge from an ingress root that returns to that ingress root with 0 direct
  // outgoing edges is a pre-stage feeding back into the ingress router.
  const preStages = [...hasReturnToIngress].filter(
    r => (adj.get(r)?.size || 0) === 0 && [...ingress].some(root => adj.get(root)?.has(r)),
  );
  if (preStages.length > 0 && preStages.length < roleNames.size - ingress.size) {
    const preSet = new Set(preStages);
    const snapshotStages = new Map(stages);
    for (const [r, st] of snapshotStages.entries()) {
      if (!ingress.has(r) && !preSet.has(r) && st >= 1) {
        stages.set(r, st + 1);
      }
    }
  }
  return stages;
}

export function graphLayout(roles, edges = []) {
  const stageMap = computeRoleStages(roles, edges);
  const columns = new Map();
  for (const role of [...roles].sort((a, b) => a.role.localeCompare(b.role))) {
    const stage = stageMap.get(role.role) ?? 0;
    if (!columns.has(stage)) columns.set(stage, []);
    columns.get(stage).push(role);
  }
  const stages = [...columns.keys()].sort((a, b) => a - b);
  const maxRows = Math.max(1, ...stages.map(s => columns.get(s).length));
  const nodeW = 196, nodeH = 82, colGap = 76, rowGap = 24;
  const totalH = maxRows * nodeH + (maxRows - 1) * rowGap;
  const laidOut = [];
  for (let colIndex = 0; colIndex < stages.length; colIndex++) {
    const stage = stages[colIndex];
    const group = columns.get(stage);
    const colH = group.length * nodeH + (group.length - 1) * rowGap;
    const startY = 34 + Math.round((totalH - colH) / 2);
    for (let rowIndex = 0; rowIndex < group.length; rowIndex++) {
      laidOut.push({
        ...group[rowIndex],
        stage,
        w: nodeW,
        h: nodeH,
        x: 24 + colIndex * (nodeW + colGap),
        y: startY + rowIndex * (nodeH + rowGap),
      });
    }
  }
  return laidOut;
}

export function interfaceGraphLayout(nodes, edges = [], selectedGraph = '') {
  const nodeIds = new Set(nodes.map(node => node.id));
  const forwardEdges = (edges || []).filter(
    edge => edge && edge.source !== edge.target
      && (!edge.signal_kind || edge.signal_kind === 'DATA_FORWARD')
      && nodeIds.has(edge.source)
      && nodeIds.has(edge.target),
  );
  const preds = new Map([...nodeIds].map(id => [id, []]));
  const succs = new Map([...nodeIds].map(id => [id, []]));
  const indeg = new Map([...nodeIds].map(id => [id, 0]));
  const seenPairs = new Set();
  for (const edge of forwardEdges) {
    const pair = `${edge.source}->${edge.target}`;
    if (seenPairs.has(pair)) continue;
    seenPairs.add(pair);
    succs.get(edge.source).push(edge.target);
    preds.get(edge.target).push(edge.source);
    indeg.set(edge.target, (indeg.get(edge.target) || 0) + 1);
  }
  const stageMap = new Map();
  const hasPrecomputed = nodes.some(node => {
    const val = selectedGraph && node.graph_stages ? node.graph_stages[selectedGraph] : node.stage;
    return Number.isFinite(val) && val > 0;
  });
  if (hasPrecomputed) {
    for (const node of nodes) {
      const val = selectedGraph && node.graph_stages && Number.isFinite(node.graph_stages[selectedGraph])
        ? node.graph_stages[selectedGraph]
        : (Number.isFinite(node.stage) ? node.stage : 0);
      stageMap.set(node.id, val);
    }
  } else {
    for (const id of nodeIds) stageMap.set(id, 0);
    const queue = [...indeg.entries()].filter(([, deg]) => deg === 0).map(([id]) => id).sort();
    const visited = new Set();
    while (queue.length) {
      const cur = queue.shift();
      if (visited.has(cur)) continue;
      visited.add(cur);
      const curStage = stageMap.get(cur) || 0;
      for (const nxt of succs.get(cur) || []) {
        if ((stageMap.get(nxt) || 0) <= curStage) stageMap.set(nxt, curStage + 1);
        indeg.set(nxt, (indeg.get(nxt) || 1) - 1);
        if (indeg.get(nxt) === 0) queue.push(nxt);
      }
    }
  }
  const columns = new Map();
  for (const node of nodes) {
    const st = stageMap.get(node.id) ?? 0;
    if (!columns.has(st)) columns.set(st, []);
    columns.get(st).push(node);
  }
  const stages = [...columns.keys()].sort((a, b) => a - b);
  const rankInCol = new Map();
  for (const st of stages) {
    const list = columns.get(st);
    list.sort((a, b) => a.role.localeCompare(b.role) || a.interface.localeCompare(b.interface) || a.id.localeCompare(b.id));
    list.forEach((node, idx) => rankInCol.set(node.id, idx));
  }
  // Two-pass barycenter ordering to minimize edge crossings generically for any DAG
  for (let pass = 0; pass < 2; pass++) {
    for (let colIdx = 1; colIdx < stages.length; colIdx++) {
      const list = columns.get(stages[colIdx]);
      const score = node => {
        const parents = (preds.get(node.id) || []).filter(pid => rankInCol.has(pid));
        if (!parents.length) return rankInCol.get(node.id) || 0;
        return parents.reduce((sum, pid) => sum + rankInCol.get(pid), 0) / parents.length;
      };
      list.sort((a, b) => (score(a) - score(b)) || a.role.localeCompare(b.role) || a.interface.localeCompare(b.interface));
      list.forEach((node, idx) => rankInCol.set(node.id, idx));
    }
    for (let colIdx = stages.length - 2; colIdx >= 0; colIdx--) {
      const list = columns.get(stages[colIdx]);
      const score = node => {
        const children = (succs.get(node.id) || []).filter(cid => rankInCol.has(cid));
        if (!children.length) return rankInCol.get(node.id) || 0;
        return children.reduce((sum, cid) => sum + rankInCol.get(cid), 0) / children.length;
      };
      list.sort((a, b) => (score(a) - score(b)) || a.role.localeCompare(b.role) || a.interface.localeCompare(b.interface));
      list.forEach((node, idx) => rankInCol.set(node.id, idx));
    }
  }
  const maxRows = Math.max(1, ...stages.map(st => columns.get(st).length));
  const nodeW = 204, nodeH = 94, colGap = 72, rowGap = 28;
  const totalH = maxRows * nodeH + (maxRows - 1) * rowGap;
  const laidOut = [];
  for (let colIdx = 0; colIdx < stages.length; colIdx++) {
    const st = stages[colIdx];
    const list = columns.get(st);
    const colH = list.length * nodeH + (list.length - 1) * rowGap;
    const startY = 58 + Math.round((totalH - colH) / 2);
    for (let rowIdx = 0; rowIdx < list.length; rowIdx++) {
      laidOut.push({
        ...list[rowIdx],
        stage: st,
        colIndex: colIdx,
        w: nodeW,
        h: nodeH,
        x: 24 + colIdx * (nodeW + colGap),
        y: startY + rowIdx * (nodeH + rowGap),
      });
    }
  }
  return laidOut;
}

function html(tag, text, cls) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}

function svg(tag, attrs, text) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, String(value));
  if (text !== undefined) element.textContent = text;
  return element;
}

function countMemberAccelerators(member, templates) {
  const quantities = member?.resources?.quantities;
  if (quantities && typeof quantities === 'object') {
    let sum = 0;
    for (const [resKey, qty] of Object.entries(quantities)) {
      if (String(resKey).includes('"accelerator"') && Number.isFinite(Number(qty))) {
        sum += Number(qty);
      }
    }
    if (sum > 0) return sum;
  }
  const tpl = templates && member?.role ? templates[member.role] : null;
  const count = Number(tpl?.accelerator_count);
  return Number.isFinite(count) && count > 0 ? count : 0;
}

function extractMemberNodeId(instId, member) {
  const quantities = member?.resources?.quantities;
  if (quantities && typeof quantities === 'object') {
    for (const resKey of Object.keys(quantities)) {
      try {
        const parsed = JSON.parse(resKey);
        if (Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] === 'string' && parsed[0]) {
          return parsed[0];
        }
      } catch {}
    }
  }
  return String(instId || '').split(':')[0] || 'unknown';
}

function deriveResourceGroups(snap) {
  // Group managed instances by logical deployment Resource Group
  // (`<group_name>_<grp_idx>_<rep_idx>`) and keep scaling strictly at
  // Resource Group granularity even after partial-host GPU conversion where
  // shared CPU companions remain alive on a converted node.
  const rawRecords = [];
  const roleGroups = new Map();
  let groupedInstances = 0;
  let totalAllocatedAccel = 0;
  for (const scopeEntry of snap?.resource_groups || []) {
    const inv = scopeEntry?.inventory;
    if (!inv || !inv.instances) continue;
    const scopeJson = scopeEntry.scope ? JSON.stringify(scopeEntry.scope) : '';
    const templates = inv.templates || {};
    for (const [instId, member] of Object.entries(inv.instances)) {
      const memberAccel = countMemberAccelerators(member, templates);
      totalAllocatedAccel += memberAccel;
      const execId = member.execution?.id ? String(member.execution.id) : '';
      const [prefix, suffix = ''] = execId.split(':replica:');
      const roleKey = prefix || member.role;
      if (!roleGroups.has(roleKey)) {
        roleGroups.set(roleKey, { key: roleKey, replicas: new Set(), roles: new Map(), accelTotal: 0, scope: scopeJson });
      }
      const rg = roleGroups.get(roleKey);
      rg.replicas.add(execId || instId);
      rg.roles.set(member.role, (rg.roles.get(member.role) || 0) + 1);
      rg.accelTotal += memberAccel;

      const m = suffix.match(/^(.+)_(\d+)_(\d+)$/);
      if (m) groupedInstances += 1;
      rawRecords.push({
        instId,
        role: member.role,
        accel: memberAccel,
        nodeId: extractMemberNodeId(instId, member),
        scopeJson,
        depGroup: m ? m[1] : null,
        depReplica: m ? m[2] : null,
      });
    }
  }
  const roleRows = [...roleGroups.values()]
    .map(g => ({
      key: g.key,
      replicas: g.replicas.size,
      roleMap: g.roles,
      perGroupAccel: g.replicas.size > 0 ? Math.round(g.accelTotal / g.replicas.size) : 0,
      scope: g.scope,
      mode: 'target_group_counts',
    }))
    .sort((a, b) => a.key.localeCompare(b.key));

  if (rawRecords.length === 0 || groupedInstances < rawRecords.length) {
    return { depRows: [], roleRows, totalAllocatedAccel };
  }

  // Determine each node's accelerator-owning Resource Group(s) so retained CPU
  // companions on a converted node stay attached to that node's current group
  // instead of breaking homogeneity and falling back to per-role rows.
  const nodeAccelGroups = new Map();
  for (const rec of rawRecords) {
    if (rec.accel > 0 && rec.depGroup) {
      const nk = `${rec.scopeJson}|${rec.nodeId}`;
      if (!nodeAccelGroups.has(nk)) nodeAccelGroups.set(nk, new Set());
      nodeAccelGroups.get(nk).add(rec.depGroup);
    }
  }
  const singleGroupPerNode = nodeAccelGroups.size > 0
    && [...nodeAccelGroups.values()].every(set => set.size === 1);

  const deploymentGroups = new Map();
  for (const rec of rawRecords) {
    const nk = `${rec.scopeJson}|${rec.nodeId}`;
    const nodeGroup = singleGroupPerNode && nodeAccelGroups.has(nk)
      ? [...nodeAccelGroups.get(nk)][0]
      : rec.depGroup;
    const replicaKey = singleGroupPerNode && nodeAccelGroups.has(nk)
      ? rec.nodeId
      : `${rec.nodeId}:${rec.depReplica}`;
    if (!deploymentGroups.has(nodeGroup)) {
      deploymentGroups.set(nodeGroup, {
        name: nodeGroup,
        replicas: new Set(),
        perReplicaRoles: new Map(),
        perReplicaAccel: new Map(),
        scope: rec.scopeJson,
      });
    }
    const dg = deploymentGroups.get(nodeGroup);
    dg.replicas.add(replicaKey);
    if (!dg.perReplicaRoles.has(replicaKey)) dg.perReplicaRoles.set(replicaKey, new Map());
    const rm = dg.perReplicaRoles.get(replicaKey);
    rm.set(rec.role, (rm.get(rec.role) || 0) + 1);
    dg.perReplicaAccel.set(replicaKey, (dg.perReplicaAccel.get(replicaKey) || 0) + rec.accel);
  }

  const depRows = [...deploymentGroups.values()]
    .map(g => {
      // Pick the most complete replica (highest accelerator count, then most roles) as template
      let bestKey = null;
      let bestScore = -1;
      for (const [rk, rm] of g.perReplicaRoles.entries()) {
        const accel = g.perReplicaAccel.get(rk) || 0;
        const score = accel * 1000 + rm.size;
        if (score > bestScore) {
          bestScore = score;
          bestKey = rk;
        }
      }
      const templateMap = bestKey ? g.perReplicaRoles.get(bestKey) : new Map();
      const templateAccel = bestKey ? (g.perReplicaAccel.get(bestKey) ?? 0) : 0;
      const rolesPerGroup = [...templateMap.entries()]
        .sort((a, b) => a[0].localeCompare(b[0]))
        .map(([r, c]) => `${r}×${c}`);
      return {
        key: g.name,
        replicas: g.replicas.size,
        rolesPerGroup,
        perReplicaMap: templateMap,
        perGroupAccel: Number.isFinite(templateAccel) ? templateAccel : 0,
        scope: g.scope,
        mode: 'deployment_group',
      };
    })
    .sort((a, b) => a.key.localeCompare(b.key));

  return { depRows, roleRows, totalAllocatedAccel };
}

export function installResources({ $, fetcher = fetch, getEntryUrl = () => '', isConnected = () => true }) {
  let active = false, timer = null, controller = null, revision = 0, snapshot = null, selected = null;
  const editedCounts = new Map();
  let dirtyTarget = null;
  let dirtyClusterPool = false;
  let selectedGraph = '';
  let activeOpState = null;
  let completedBanner = null;
  let progressTicker = null;
  const rememberedGroupSpecs = new Map();

  function entryIsConnected() {
    return typeof isConnected === 'function' ? Boolean(isConnected()) : true;
  }

  function renderDisconnectedState() {
    snapshot = null;
    selected = null;
    dirtyTarget = null;
    dirtyClusterPool = false;
    activeOpState = null;
    completedBanner = null;
    editedCounts.clear();
    stopProgressTicker();
    if ($('resources-status')) $('resources-status').textContent = '未连接 Entry（请点击顶部 Connect）';
    const graphEl = $('resources-graph');
    if (graphEl) {
      graphEl.replaceChildren();
      graphEl.setAttribute('viewBox', '0 0 720 150');
      graphEl.append(svg('text', { x: 360, y: 80, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 13 }, '请先在顶部输入 Entry URL 并点击 Connect 连接，再查看链路图与操作集群。'));
    }
    if ($('resources-role-legend')) $('resources-role-legend').replaceChildren();
    if ($('resources-role-title')) $('resources-role-title').textContent = '接口路由策略与角色 DP 均衡';
    if ($('resources-role-badge')) {
      $('resources-role-badge').textContent = '未连接';
      $('resources-role-badge').className = 'res-pill';
    }
    if ($('resources-role-routing')) $('resources-role-routing').replaceChildren();
    if ($('resources-dp-stats')) {
      $('resources-dp-stats').replaceChildren(html('p', '请先点击顶部 Connect 连接 Entry。', 'res-note'));
    }
    if ($('resources-cluster-pool')) {
      $('resources-cluster-pool').replaceChildren();
      $('resources-cluster-pool').style.display = 'none';
    }
    if ($('resources-counts')) {
      $('resources-counts').replaceChildren(html('p', '连接 Entry 后可查看各资源组实时状态并执行扩缩容。', 'res-note'));
    }
    if ($('resources-submit')) $('resources-submit').disabled = true;
    if ($('resources-plan-status')) {
      delete $('resources-plan-status').dataset.sticky;
      $('resources-plan-status').textContent = '未连接 Entry，暂不可操作集群。';
      $('resources-plan-status').className = 'res-note';
    }
  }

  function stopProgressTicker() {
    if (progressTicker) {
      clearInterval(progressTicker);
      progressTicker = null;
    }
  }

  function ensureProgressTicker() {
    if (progressTicker) return;
    progressTicker = setInterval(() => {
      const elapsedEl = document.getElementById('resources-op-elapsed');
      if (!elapsedEl || !activeOpState) {
        stopProgressTicker();
        return;
      }
      const secs = Math.max(0, (Date.now() - activeOpState.startedAt) / 1000);
      elapsedEl.textContent = `已耗时 ${secs.toFixed(1)}s`;
    }, 200);
  }

  function computeConversionProgress(activeOp, activePhase, activeControl, snap) {
    const removeList = activeOp?.plan?.remove || [];
    const addList = activeOp?.plan?.add || [];
    const removeIds = new Set(
      removeList.map(item => item?.identity?.instance_id || item?.instance_id || item?.instance?.instance_id).filter(Boolean),
    );
    const liveIds = new Set();
    for (const role of snap?.roles || []) {
      for (const inst of role.instances || []) {
        if (inst?.instance_id) liveIds.add(inst.instance_id);
      }
    }
    let stillAlive = 0;
    for (const id of removeIds) {
      if (liveIds.has(id)) stillAlive += 1;
    }
    const removeTotal = removeIds.size;
    const releasedCount = Math.max(0, removeTotal - stillAlive);
    const addTotal = addList.length;
    const baselineIds = new Set(Object.keys(activeOp?.inventory?.instances || {}));
    let addedOnline = 0;
    for (const id of liveIds) {
      if (!baselineIds.has(id)) addedOnline += 1;
    }
    addedOnline = Math.min(addTotal, addedOnline);

    const backendPhase = activePhase?.phase || '';
    const quietSec = Number(activePhase?.quiet_period_seconds ?? activeOp?.plan?.drain_policy?.quiet_period_seconds ?? 0);
    const quietDeadlineAt = Number(activePhase?.quiet_deadline_at || 0);
    const nowSec = Date.now() / 1000;
    const quietLeft = quietDeadlineAt > 0 ? Math.max(0, Math.ceil(quietDeadlineAt - nowSec)) : null;
    const ctrlAction = activeControl?.action || '';

    let phaseKey = 'draining_wait';
    let phaseIndex = 0;
    let pct = 18;
    let detail = quietLeft != null && quietSec > 0
      ? `下线等待中：排空静默剩余约 ${quietLeft}s / ${quietSec}s（待下线 ${stillAlive}/${removeTotal}）`
      : `下线等待中：等待旧副本排空确认（待下线 ${stillAlive}/${removeTotal}）`;

    if (backendPhase === 'committing') {
      phaseKey = 'committing';
      phaseIndex = 3;
      pct = 92;
      detail = '上线就绪，正在原子提交新拓扑与清单…';
    } else if (backendPhase === 'launching' || (removeTotal === 0 && addTotal > 0) || (removeTotal > 0 && stillAlive === 0 && addTotal > 0 && addedOnline < addTotal)) {
      phaseKey = 'scaling_up';
      phaseIndex = 2;
      pct = 58 + Math.round((addedOnline / Math.max(1, addTotal)) * 30);
      detail = `上线扩容中：拉起目标资源组新副本（已就绪 ${addedOnline}/${addTotal}）`;
    } else if (backendPhase === 'tearing_down' || (releasedCount > 0 && stillAlive > 0)) {
      phaseKey = 'scaling_down';
      phaseIndex = 1;
      pct = 38 + Math.round((releasedCount / Math.max(1, removeTotal)) * 22);
      detail = `下线释放中：终止旧进程并回收 GPU/KV（已释放 ${releasedCount}/${removeTotal}）`;
    } else if (removeTotal > 0 && stillAlive === 0) {
      phaseKey = 'committing';
      phaseIndex = 3;
      pct = 92;
      detail = '旧副本已下线，正在同步集群拓扑与清单…';
    }
    if (ctrlAction === 'force_teardown' && phaseIndex === 0) {
      detail = '已下发强制下线指令，正在跳过静默等待进入下线释放…';
    } else if (ctrlAction === 'abort') {
      detail = '已下发终止取消指令，正在中止并清理本次转换…';
    }
    const removeRoles = new Set(
      activePhase?.remove_roles || removeList.map(item => {
        const iid = item?.instance?.instance_id || item?.identity?.instance_id || item?.instance_id;
        return activeOp?.inventory?.instances?.[iid]?.role;
      }).filter(Boolean),
    );
    const addRoles = new Set(
      activePhase?.add_roles || addList.map(item => item?.role).filter(Boolean),
    );
    return { phaseKey, phaseIndex, pct, detail, removeTotal, addTotal, removeRoles, addRoles, ctrlAction };
  }

  function refreshIntervalMs() {
    const raw = Number($('resources-interval')?.value ?? 3);
    const sec = Number.isFinite(raw) ? Math.max(1, Math.min(60, raw)) : 3;
    return sec * 1000;
  }

  function targetEntryUrl() {
    const raw = (typeof getEntryUrl === 'function' ? getEntryUrl() : '') || '';
    const trimmed = String(raw).trim();
    if (!trimmed || !/^https?:\/\//i.test(trimmed)) return '';
    return trimmed;
  }

  function targetEntryQuery() {
    const raw = targetEntryUrl();
    return raw ? `?entry_url=${encodeURIComponent(raw)}` : '';
  }

  function activeInterfaceView() {
    const rawInterfaces = Array.isArray(snapshot?.interfaces) ? snapshot.interfaces : [];
    const rawIfaceEdges = Array.isArray(snapshot?.interface_edges) ? snapshot.interface_edges : [];
    const graphs = Array.isArray(snapshot?.graphs) ? snapshot.graphs : [];
    const selectWrap = $('resources-graph-select-wrap');
    const selectEl = $('resources-graph-select');
    if (selectWrap && selectEl) {
      if (graphs.length > 1) {
        selectWrap.classList.remove('hidden');
        if (selectedGraph && !graphs.includes(selectedGraph)) selectedGraph = '';
        const currentOpts = [...selectEl.options].map(opt => opt.value);
        const expectedOpts = ['', ...graphs];
        if (currentOpts.length !== expectedOpts.length || currentOpts.some((v, i) => v !== expectedOpts[i])) {
          selectEl.replaceChildren();
          const allOpt = document.createElement('option');
          allOpt.value = '';
          allOpt.textContent = `全部 (${graphs.length})`;
          selectEl.append(allOpt);
          for (const gname of graphs) {
            const opt = document.createElement('option');
            opt.value = gname;
            opt.textContent = gname;
            selectEl.append(opt);
          }
        }
        if (!selectedGraph && graphs.length > 1 && !selectEl.dataset.userPicked) {
          selectedGraph = graphs[0];
        }
        selectEl.value = selectedGraph;
      } else {
        selectWrap.classList.add('hidden');
        selectedGraph = graphs[0] || '';
      }
    }
    if (!rawInterfaces.length) {
      return { isInterfaceMode: false, nodes: [], edges: [], graphFilter: '' };
    }
    const filter = graphs.length > 1 ? selectedGraph : '';
    const nodes = filter
      ? rawInterfaces.filter(node => Array.isArray(node.graphs) && node.graphs.includes(filter))
      : rawInterfaces;
    const edges = filter
      ? rawIfaceEdges.filter(edge => edge.graph === filter)
      : rawIfaceEdges;
    return { isInterfaceMode: true, nodes, edges, graphFilter: filter };
  }

  function routeEdgePath(src, dst, allNodes, skipLanes) {
    const x1 = src.x + src.w;
    const y1 = src.y + src.h / 2;
    const x2 = dst.x;
    const y2 = dst.y + dst.h / 2;
    const colSpan = (dst.colIndex ?? dst.stage) - (src.colIndex ?? src.stage);
    if (colSpan > 1) {
      const minCol = (src.colIndex ?? src.stage) + 1;
      const maxCol = (dst.colIndex ?? dst.stage) - 1;
      const between = allNodes.filter(node => {
        const col = node.colIndex ?? node.stage;
        return col >= minCol && col <= maxCol;
      });
      const midY = (y1 + y2) / 2;
      const blockers = between.filter(node => midY >= node.y - 12 && midY <= node.y + node.h + 12);
      if (blockers.length > 0 && between.length > 0) {
        const minTop = Math.min(...between.map(node => node.y));
        const maxBottom = Math.max(...between.map(node => node.y + node.h));
        const betweenCenter = (minTop + maxBottom) / 2;
        const goBelow = midY > betweenCenter;
        const arcY = goBelow
          ? maxBottom + 18 + (skipLanes.bottom++) * 14
          : Math.max(24, minTop - 16 - (skipLanes.top++) * 10);
        skipLanes.maxY = Math.max(skipLanes.maxY, arcY + 12);
        const c1x = x1 + 36;
        const c2x = x2 - 36;
        return `M ${x1} ${y1} C ${c1x} ${arcY}, ${c2x} ${arcY}, ${x2} ${y2}`;
      }
    }
    const dx = Math.max(32, Math.abs(x2 - x1) * 0.45);
    return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
  }

  function renderRoleLegend(roleNames, colorMap, roleByName, nodes) {
    const legendEl = $('resources-role-legend');
    if (!legendEl) return;
    legendEl.replaceChildren();
    if (!roleNames.length) return;
    const activeNode = nodes.find(node => node.id === selected);
    for (const roleName of roleNames) {
      const palette = colorMap.get(roleName) || DEFAULT_ROLE_THEME;
      const roleInfo = roleByName.get(roleName);
      const replicas = roleInfo ? (roleInfo.instances || []).length : (roleInfo?.summary?.replicas ?? 0);
      const countIfaces = nodes.filter(node => node.role === roleName).length;
      const chip = html('button', undefined, `res-role-chip${activeNode?.role === roleName ? ' active' : ''}`);
      chip.type = 'button';
      chip.style.borderColor = palette.border;
      chip.style.background = palette.tint;
      chip.style.color = palette.text;
      const swatch = html('span', undefined, 'res-role-swatch');
      swatch.style.background = palette.accent;
      chip.append(swatch, html('span', `${roleName} (${replicas}副本 · ${countIfaces}接口)`));
      chip.addEventListener('click', () => {
        const target = nodes.find(node => node.role === roleName && node.node_kind !== 'graph_call')
          || nodes.find(node => node.role === roleName);
        if (target && selected !== target.id) {
          selected = target.id;
          dirtyTarget = null;
          render();
        }
      });
      legendEl.append(chip);
    }
  }

  function renderGraph() {
    const graph = $('resources-graph');
    if (!graph) return;
    graph.replaceChildren();
    const rawRoles = snapshot?.roles || [];
    const roleByName = new Map(rawRoles.map(role => [role.role, role]));
    const view = activeInterfaceView();

    if (!view.isInterfaceMode) {
      const rawEdges = snapshot?.edges || [];
      const roles = graphLayout(rawRoles, rawEdges);
      const colorMap = buildRoleColorMap(roles.map(r => r.role));
      renderRoleLegend([], colorMap, roleByName, []);
      if (!selected && roles.length) {
        selected = (roles.find(r => !r.is_ingress) || roles[0]).role;
      } else if (selected && !roles.some(r => r.role === selected)) {
        selected = roles[0]?.role || null;
      }
      const positions = new Map(roles.map(r => [r.role, r]));
      const maxX = roles.reduce((m, r) => Math.max(m, r.x + r.w + 28), 720);
      const maxY = roles.reduce((m, r) => Math.max(m, r.y + r.h + 26), 190);
      graph.setAttribute('viewBox', `0 0 ${maxX} ${maxY}`);
      const defs = svg('defs', {});
      const marker = svg('marker', { id: 'res-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' });
      marker.append(svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#94a3b8' }));
      defs.append(marker);
      graph.append(defs);
      for (const edge of rawEdges) {
        if (edge.source === edge.target) continue;
        const src = positions.get(edge.source), dst = positions.get(edge.target);
        if (!src || !dst || dst.stage < src.stage) continue;
        const x1 = src.x + src.w, y1 = src.y + src.h / 2, x2 = dst.x, y2 = dst.y + dst.h / 2;
        const dx = Math.max(32, Math.abs(x2 - x1) * 0.45);
        graph.append(svg('path', { d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`, fill: 'none', stroke: '#94a3b8', 'stroke-width': 1.8, 'marker-end': 'url(#res-arrow)' }));
      }
      for (const role of roles) {
        const palette = colorMap.get(role.role) || DEFAULT_ROLE_THEME;
        const summary = roleSummary(role);
        const st = role.load_state || 'unknown';
        const stLabel = STATE_LABELS[st] || unknown;
        const g = svg('g', { tabindex: 0, role: 'button', class: `resource-node state-${st}${selected === role.role ? ' selected' : ''}` });
        g.append(svg('rect', { x: role.x, y: role.y, width: role.w, height: role.h, rx: 10, class: 'rn-card', style: `fill:${palette.tint}` }));
        g.append(svg('rect', { x: role.x, y: role.y, width: 5, height: role.h, rx: 2, fill: palette.accent }));
        g.append(svg('text', { x: role.x + 14, y: role.y + 24, class: 'rn-title' }, role.role));
        g.append(svg('text', { x: role.x + role.w - 12, y: role.y + 24, 'text-anchor': 'end', class: 'rn-badge' }, stLabel));
        g.append(svg('text', { x: role.x + 14, y: role.y + 48, class: 'rn-sub' }, `副本 ${summary.replicas} · DP ${summary.dps}`));
        g.addEventListener('click', () => { if (selected !== role.role) { selected = role.role; dirtyTarget = null; render(); } });
        graph.append(g);
      }
      return;
    }

    const nodes = interfaceGraphLayout(view.nodes, view.edges, view.graphFilter);
    const allRoleNames = [...new Set(nodes.map(node => node.role))].sort((a, b) => a.localeCompare(b));
    const colorMap = buildRoleColorMap(allRoleNames);

    if (!selected && nodes.length) {
      const preferred = nodes.find(node => node.node_kind !== 'graph_call' && node.load_balance)
        || nodes.find(node => node.node_kind !== 'graph_call')
        || nodes[0];
      selected = preferred.id;
    } else if (selected && !nodes.some(node => node.id === selected)) {
      selected = nodes[0]?.id || null;
    }
    renderRoleLegend(allRoleNames, colorMap, roleByName, nodes);

    const positions = new Map(nodes.map(node => [node.id, node]));
    const baseBottom = nodes.reduce((maxVal, node) => Math.max(maxVal, node.y + node.h + 26), 210);
    const maxX = nodes.reduce((maxVal, node) => Math.max(maxVal, node.x + node.w + 28), 760);
    const maxY = baseBottom;
    graph.setAttribute('viewBox', `0 0 ${maxX} ${maxY}`);

    const defs = svg('defs', {});
    const fwdMarker = svg('marker', { id: 'res-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' });
    fwdMarker.append(svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#64748b' }));
    defs.append(fwdMarker);
    graph.append(defs);

    const stageXs = new Map();
    for (const node of nodes) {
      if (!stageXs.has(node.stage)) stageXs.set(node.stage, node.x);
    }
    for (const [st, x] of [...stageXs.entries()].sort((a, b) => a[0] - b[0])) {
      graph.append(svg('text', { x: x + 2, y: 18, class: 'resource-stage-label' }, `Stage ${st}`));
    }

    const drawnForward = new Set();
    const skipLanes = { top: 0, bottom: 0, maxY: baseBottom };
    for (const edge of view.edges) {
      if (edge.source === edge.target) continue;
      if (edge.signal_kind && edge.signal_kind !== 'DATA_FORWARD') continue;
      const src = positions.get(edge.source);
      const dst = positions.get(edge.target);
      if (!src || !dst) continue;
      const edgeKey = `${edge.source}->${edge.target}`;
      if (drawnForward.has(edgeKey)) continue;
      drawnForward.add(edgeKey);
      const colSpan = (dst.colIndex ?? dst.stage) - (src.colIndex ?? src.stage);
      let d;
      if (colSpan < 0) {
        const arcY = baseBottom - 8;
        d = `M ${src.x + src.w / 2} ${src.y + src.h} C ${src.x + src.w / 2} ${arcY}, ${dst.x + dst.w / 2} ${arcY}, ${dst.x + dst.w / 2} ${dst.y + dst.h}`;
      } else {
        d = routeEdgePath(src, dst, nodes, skipLanes);
      }
      const path = svg('path', {
        d,
        fill: 'none',
        stroke: colSpan > 1 ? '#94a3b8' : '#64748b',
        'stroke-width': colSpan > 1 ? 1.5 : 1.8,
        'stroke-dasharray': colSpan < 0 ? '5 3' : 'none',
        'marker-end': 'url(#res-arrow)',
      });
      const fieldHint = Array.isArray(edge.fields) && edge.fields.length
        ? ` (${edge.fields.slice(0, 6).join(', ')}${edge.fields.length > 6 ? '…' : ''})`
        : '';
      path.append(svg('title', {}, `${edge.source} → ${edge.target}${fieldHint}`));
      graph.append(path);
    }
    if (skipLanes.maxY > maxY) {
      graph.setAttribute('viewBox', `0 0 ${maxX} ${Math.ceil(skipLanes.maxY)}`);
    }

    const sched = snapshot?.scheduling || {};
    for (const node of nodes) {
      const roleInfo = roleByName.get(node.role);
      const palette = colorMap.get(node.role) || DEFAULT_ROLE_THEME;
      const st = node.load_state || roleInfo?.load_state || 'unknown';
      const stLabel = STATE_LABELS[st] || unknown;
      const sum = node.summary || roleInfo?.summary || {};
      const replicas = sum.replicas ?? (roleInfo?.instances || []).length;
      const selfAct = sum.self_active_total ?? 0;
      const queued = sum.queued_total ?? 0;
      const waitDown = sum.waiting_downstream_total ?? 0;
      const kvPct = Number.isFinite(sum.pool_utilization) ? ` · KV ${Math.round(sum.pool_utilization * 100)}%` : '';
      const { interfaceOverride } = resolveEffectiveInterfaceOverride(sched, node);
      const hasCustomOverride = Object.keys(interfaceOverride).length > 0;
      const isSel = selected === node.id;

      let routeTag = '默认负载均衡';
      if (node.has_branch_routing) {
        routeTag = '分支 / 二次调度';
      } else if (node.load_balance_label) {
        routeTag = node.load_balance_label;
      } else if (node.is_local_only) {
        routeTag = '本地执行';
      }
      if (hasCustomOverride && !node.is_local_only) {
        routeTag = `${routeTag} · 已覆写`;
      }

      const g = svg('g', {
        tabindex: 0,
        role: 'button',
        class: `resource-node state-${st}${isSel ? ' selected' : ''}`,
      });
      g.append(svg('rect', {
        x: node.x,
        y: node.y,
        width: node.w,
        height: node.h,
        rx: 10,
        class: 'rn-card',
        style: `fill:${palette.tint}`,
      }));
      g.append(svg('rect', {
        x: node.x,
        y: node.y + 1,
        width: 6,
        height: node.h - 2,
        rx: 2,
        fill: palette.accent,
      }));
      const tooltipParts = [
        `${node.role}.${node.interface} [${node.node_kind}]`,
        `状态：${stLabel}${node.load_reason ? `（${node.load_reason}）` : ''}`,
        `路由：${routeTag}`,
      ];
      if (node.emits_graph_output) tooltipParts.push('输出：返回 Graph 响应');
      g.append(svg('title', {}, tooltipParts.join('\n')));

      // Row 1: role badge + state pill
      g.append(svg('text', { x: node.x + 13, y: node.y + 19, class: 'rn-role', fill: palette.text }, truncateText(node.role, 18)));
      const badgeW = stLabel.length >= 2 ? 38 : 30;
      g.append(svg('rect', {
        x: node.x + node.w - badgeW - 8,
        y: node.y + 7,
        width: badgeW,
        height: 16,
        rx: 8,
        class: 'rn-badge-bg',
      }));
      g.append(svg('text', {
        x: node.x + node.w - badgeW / 2 - 8,
        y: node.y + 18.5,
        'text-anchor': 'middle',
        class: 'rn-badge',
      }, stLabel));

      // Row 2: interface name
      const titleSuffix = node.emits_graph_output ? ' ↩' : '';
      g.append(svg('text', { x: node.x + 13, y: node.y + 39, class: 'rn-title' }, truncateText(`${node.interface}${titleSuffix}`, 20)));

      // Row 3: interface routing policy summary
      g.append(svg('text', { x: node.x + 13, y: node.y + 58, class: 'rn-lb' }, truncateText(routeTag, 26)));

      // Row 4: role runtime telemetry
      g.append(svg('text', { x: node.x + 13, y: node.y + 78, class: 'rn-sub' }, truncateText(`副本${replicas} · 活${selfAct} · 排${queued} · 等${waitDown}${kvPct}`, 29)));

      const selectNode = () => {
        if (selected !== node.id) {
          selected = node.id;
          dirtyTarget = null;
          render();
        }
      };
      g.addEventListener('click', selectNode);
      g.addEventListener('keydown', evt => { if (evt.key === 'Enter' || evt.key === ' ') { evt.preventDefault(); selectNode(); } });
      graph.append(g);
    }
  }

  function renderRoleDetail() {
    const titleEl = $('resources-role-title');
    const badgeEl = $('resources-role-badge');
    const statsEl = $('resources-dp-stats');
    const routingEl = $('resources-role-routing');
    if (!statsEl || !routingEl) return;

    const rawInterfaces = Array.isArray(snapshot?.interfaces) ? snapshot.interfaces : [];
    const rawRoles = Array.isArray(snapshot?.roles) ? snapshot.roles : [];
    const ifaceNode = rawInterfaces.find(node => node.id === selected) || null;
    const role = ifaceNode
      ? rawRoles.find(r => r.role === ifaceNode.role)
      : rawRoles.find(r => r.role === selected);
    const targetKey = ifaceNode ? ifaceNode.id : role?.role;
    const displayName = ifaceNode ? `${ifaceNode.role}.${ifaceNode.interface}` : role?.role;

    if (!ifaceNode && !role) {
      if (titleEl) titleEl.textContent = '接口路由策略与角色 DP 均衡';
      if (badgeEl) { badgeEl.textContent = ''; badgeEl.className = 'res-pill'; }
      statsEl.replaceChildren(html('p', '点击上方链路图中的任意 Interface 节点查看接口路由策略与所属角色 DP 负载。', 'res-note'));
      routingEl.replaceChildren();
      return;
    }

    const st = ifaceNode?.load_state || role?.load_state || 'unknown';
    const replicaCount = (role?.instances || []).length || (ifaceNode?.summary?.replicas ?? 0);
    if (titleEl) {
      titleEl.textContent = ifaceNode
        ? `${displayName} · 接口路由策略与角色负载`
        : `${displayName} · DP 负载均衡与路由策略`;
    }
    if (badgeEl) {
      badgeEl.textContent = `${STATE_LABELS[st] || st} · ${ifaceNode ? `${ifaceNode.role} ` : ''}${replicaCount} 副本`;
      badgeEl.className = `res-pill ${st}`;
    }

    // Collect per-DP metrics across all replicas (merged across resource groups)
    const dpRows = [];
    const customMetricBuckets = new Map();
    for (const inst of role?.instances || []) {
      const ifaceMetrics = resolveInstanceInterfaceMetrics(inst, ifaceNode);
      for (const [metricKey, metricVal] of Object.entries(ifaceMetrics)) {
        const num = Number(metricVal);
        if (!Number.isFinite(num)) continue;
        if (!customMetricBuckets.has(metricKey)) customMetricBuckets.set(metricKey, []);
        customMetricBuckets.get(metricKey).push(num);
      }
      for (const dp of inst.dp || []) {
        const running = dp.fresh && Number.isFinite(dp.running_requests) ? dp.running_requests : null;
        const kvPct = dp.fresh ? dpKvUtilPct(dp) : null;
        dpRows.push({
          label: `${inst.ip}:${inst.port}#dp${dp.dp_index}`,
          running,
          kvPct,
          queued: inst.fresh ? (inst.queued_requests ?? 0) : null,
          waitDown: inst.fresh ? (inst.waiting_downstream ?? 0) : null,
          ifaceMetrics,
        });
      }
    }
    const runStats = computeStats(dpRows.map(d => d.running));
    const kvStats = computeStats(dpRows.map(d => d.kvPct));
    const qStats = computeStats(dpRows.map(d => d.queued));

    statsEl.replaceChildren();
    const dpHead = html('div', undefined, 'res-dp-section-head');
    const ownerRoleName = ifaceNode ? ifaceNode.role : role.role;
    dpHead.append(
      html(
        'h4',
        ifaceNode
          ? `所属角色 ${ownerRoleName} · 接口 ${ifaceNode.interface} 负载与指标`
          : `所属角色 ${ownerRoleName} · DP 负载均衡`,
      ),
    );
    if (ifaceNode) {
      const siblings = rawInterfaces.filter(node => node.role === ifaceNode.role);
      if (siblings.length > 1) {
        const sibWrap = html('div', undefined, 'res-siblings');
        sibWrap.append(html('span', '同角色接口：'));
        for (const sib of siblings) {
          const btn = html('button', sib.interface, `res-sibling-btn${sib.id === ifaceNode.id ? ' active' : ''}`);
          btn.type = 'button';
          btn.addEventListener('click', () => {
            if (selected !== sib.id) {
              selected = sib.id;
              dirtyTarget = null;
              render();
            }
          });
          sibWrap.append(btn);
        }
        dpHead.append(sibWrap);
      }
    }
    statsEl.append(dpHead);

    const loadReason = ifaceNode?.load_reason || role?.load_reason;
    if (loadReason) {
      statsEl.append(html('p', `状态评估：${loadReason}`, `res-note res-reason ${st}`));
    }
    const wrap = html('div', undefined, 'res-tbl-wrap');
    const tbl = html('table', undefined, 'res-tbl');
    const thead = document.createElement('thead');
    const htr = document.createElement('tr');
    for (const h of ['指标 (按 DP 统计)', '均值', '方差', 'P50', 'P90', 'P95', 'P99', '范围']) {
      htr.append(html('th', h));
    }
    thead.append(htr);
    tbl.append(thead);
    const tbody = document.createElement('tbody');
    const addRow = (name, stObj, unit = '') => {
      const tr = document.createElement('tr');
      tr.append(html('td', name));
      if (!stObj) {
        for (let i = 0; i < 7; i++) tr.append(html('td', '-'));
      } else {
        tr.append(html('td', `${fmtNum(stObj.mean)}${unit}`));
        tr.append(html('td', fmtNum(stObj.variance)));
        tr.append(html('td', `${fmtNum(stObj.p50)}${unit}`));
        tr.append(html('td', `${fmtNum(stObj.p90)}${unit}`));
        tr.append(html('td', `${fmtNum(stObj.p95)}${unit}`));
        tr.append(html('td', `${fmtNum(stObj.p99)}${unit}`));
        tr.append(html('td', `${fmtNum(stObj.min, 0)}~${fmtNum(stObj.max, 0)}${unit}`));
      }
      tbody.append(tr);
    };
    addRow('DP 在途请求', runStats);
    if (kvStats) addRow('资源池占用率', kvStats, '%');
    if (qStats && qStats.max > 0) addRow('排队请求', qStats);
    const serverSummaries = ifaceNode?.metric_summaries && typeof ifaceNode.metric_summaries === 'object'
      ? ifaceNode.metric_summaries
      : null;
    if (serverSummaries && Object.keys(serverSummaries).length > 0) {
      const summaryKeys = Object.keys(serverSummaries).sort((a, b) => a.localeCompare(b));
      for (const key of summaryKeys) {
        const sumObj = serverSummaries[key];
        if (!sumObj || !Number.isFinite(sumObj.mean)) continue;
        const winMin = Math.round((Number(sumObj.window_seconds) || 300) / 60);
        const countTag = Number.isFinite(sumObj.count) ? ` · ${winMin}m N=${sumObj.count}` : '';
        addRow(`${key}${countTag}`, sumObj, inferGenericMetricUnit(key));
      }
    } else {
      const metricKeys = [...customMetricBuckets.keys()].sort((a, b) => a.localeCompare(b));
      for (const key of metricKeys) {
        const stObj = computeStats(customMetricBuckets.get(key));
        if (stObj) addRow(key, stObj, inferGenericMetricUnit(key));
      }
    }
    tbl.append(tbody);
    wrap.append(tbl);
    statsEl.append(wrap);

    const bars = html('div', undefined, 'res-dp-bars');
    for (const d of dpRows) {
      const chip = html('span', undefined, 'res-dp-chip');
      const shortHost = d.label.replace(/^(\d+\.\d+\.)/, '..');
      const kvText = Number.isFinite(d.kvPct) ? ` KV ${Math.round(d.kvPct)}%` : '';
      const qText = Number.isFinite(d.queued) && d.queued > 0 ? ` q=${d.queued}` : '';
      chip.append(
        html('span', shortHost),
        html('b', `req=${d.running ?? '-'}`),
      );
      if (qText) chip.append(document.createTextNode(qText));
      if (kvText) chip.append(document.createTextNode(kvText));
      bars.append(chip);
    }
    statsEl.append(bars);

    // Per-interface routing policy editor (skip rerendering inputs while editing this target)
    if (dirtyTarget === targetKey) return;
    routingEl.replaceChildren();
    const sched = snapshot?.scheduling || {};
    const baseSec = sched.secondary_dispatch || {};
    const isLocalOnly = Boolean(ifaceNode?.is_local_only);
    const { roleOverride, overrideKey } = ifaceNode
      ? resolveEffectiveInterfaceOverride(sched, ifaceNode)
      : { roleOverride: (sched.role_overrides || {})[role.role] || {}, overrideKey: null };
    const hasBranchRouting = Boolean(ifaceNode ? ifaceNode.has_branch_routing : role?.has_branch_routing);
    const rawSecTargets = ifaceNode ? ifaceNode.secondary_dispatch_targets : role?.secondary_dispatch_targets;
    const secTargets = rawSecTargets && typeof rawSecTargets === 'object' ? rawSecTargets : null;
    const declaredParams = Array.isArray(ifaceNode?.tunable_params) ? ifaceNode.tunable_params : [];

    const box = html('div', undefined, 'res-route-box');
    const head = html('div', undefined, 'res-route-head');
    const declaredParts = [
      ...(ifaceNode
        ? [
            ifaceNode.load_balance_label,
            ifaceNode.batching_strategy ? `Batch=${ifaceNode.batching_strategy}` : null,
            ifaceNode.load_policy,
          ].filter(Boolean)
        : [
            ...(role?.graph_load_balance || []),
            ...(role?.load_policy ? [role.load_policy] : []),
          ]),
    ];
    const declaredLb = declaredParts.length
      ? declaredParts.join(' · ')
      : (isLocalOnly ? '本地执行' : 'Graph 默认 (RoundRobin)');
    const titleWrap = html('div', undefined, 'res-route-title-wrap');
    let headingText = `接口入向路由策略（${displayName}）`;
    if (hasBranchRouting) {
      headingText = `接口分支 / 二次调度策略（${displayName}）`;
    } else if (isLocalOnly) {
      headingText = `本地接口（${displayName}）`;
    }
    titleWrap.append(html('h4', headingText));
    if (hasBranchRouting) {
      const chainParts = [
        secTargets?.primary_role,
        secTargets?.secondary_role,
        secTargets?.downstream_role,
      ].filter(Boolean);
      const policyTag = secTargets?.route_policy_implementation || 'entry.secondary_dispatch_route';
      const targetSummary = chainParts.length ? chainParts.join(' → ') : '主/备/下游角色';
      titleWrap.append(html('span', `Graph 链路（只读）：${targetSummary} · ${policyTag}`, 'res-strategy-tag'));
    } else if (isLocalOnly) {
      titleWrap.append(html('span', '本地执行（无跨副本负载均衡）', 'res-strategy-tag'));
    } else {
      const sourceLabel = overrideKey
        ? '接口独立覆写'
        : (Object.keys(roleOverride).length ? '继承角色默认' : '继承集群默认');
      titleWrap.append(html('span', `Graph 策略：${declaredLb} · ${sourceLabel}`, 'res-strategy-tag'));
    }
    head.append(titleWrap);

    if ((isLocalOnly && !hasBranchRouting) || (ifaceNode && declaredParams.length === 0)) {
      box.append(head);
      box.append(html('p', '该接口未暴露需要调节的跨副本负载均衡参数。', 'res-note'));
      routingEl.append(box);
      return;
    }

    const actionsWrap = html('div', undefined, 'res-route-actions');
    let resetBtn = null;
    if (ifaceNode && !hasBranchRouting && overrideKey) {
      resetBtn = html('button', '重置为继承', 'btn sm');
      resetBtn.type = 'button';
      actionsWrap.append(resetBtn);
    }
    const applyBtn = html('button', '保存参数', 'btn sm primary');
    applyBtn.type = 'button';
    actionsWrap.append(applyBtn);
    head.append(actionsWrap);
    box.append(head);

    const grid = html('div', undefined, 'res-route-grid');
    const mkField = (label, el) => { const l = html('label'); l.append(html('span', label), el); return l; };
    const dirtyWatch = [];
    const paramControls = [];

    for (const spec of declaredParams) {
      const input = html('input');
      input.type = 'number';
      if (spec.min != null) input.min = String(spec.min);
      if (spec.max != null) input.max = String(spec.max);
      if (spec.step != null) input.step = String(spec.step);
      input.value = String(spec.value ?? '');
      grid.append(mkField(spec.label || spec.key, input));
      dirtyWatch.push(input);
      paramControls.push({ spec, input });
    }
    box.append(grid);

    const statusNote = html(
      'p',
      '参数由对应负载均衡/路由策略自动暴露；支持手动输入或箭头调节，保存后全集群实时同步。',
      'res-note',
    );
    box.append(statusNote);
    const defaultStatusText = statusNote.textContent;

    const validateRoutingInputs = () => {
      const checks = [];
      for (const { spec, input } of paramControls) {
        checks.push([
          input,
          parseValidatedNumber(input.value, {
            min: spec.exclusive_min != null ? null : (spec.min ?? null),
            exclusiveMin: spec.exclusive_min ?? null,
            max: spec.max ?? null,
            integer: Boolean(spec.integer),
            label: spec.label || spec.key,
          }),
        ]);
      }
      let firstErr = null;
      for (const [el, res] of checks) {
        if (!el) continue;
        el.classList.toggle('invalid', !res.ok);
        if (!res.ok && !firstErr) firstErr = res.error;
      }
      applyBtn.disabled = Boolean(firstErr);
      if (firstErr) {
        statusNote.textContent = `参数格式错误：${firstErr}`;
        statusNote.className = 'res-note err';
        return { ok: false, error: firstErr };
      }
      if (statusNote.classList.contains('err')) {
        statusNote.textContent = defaultStatusText;
        statusNote.className = 'res-note';
      }
      return { ok: true, values: new Map(checks.map(([el, res]) => [el, res.value])) };
    };

    const markDirty = () => {
      dirtyTarget = targetKey;
      validateRoutingInputs();
    };
    for (const el of dirtyWatch) {
      el.addEventListener('change', markDirty);
      el.addEventListener('input', markDirty);
    }
    validateRoutingInputs();

    if (resetBtn && ifaceNode) {
      resetBtn.addEventListener('click', async () => {
        const clearMap = { [ifaceNode.id]: null };
        const shortKey = `${ifaceNode.role}.${ifaceNode.interface}`;
        if ((sched.interface_overrides || {})[shortKey]) clearMap[shortKey] = null;
        const payload = { scheduling: { interface_overrides: clearMap } };
        const entry = targetEntryUrl();
        if (entry) payload.entry_url = entry;
        resetBtn.disabled = true;
        applyBtn.disabled = true;
        statusNote.textContent = '正在恢复继承策略…';
        statusNote.className = 'res-note';
        try {
          const resp = await fetcher('api/resources/scheduling', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const body = await resp.json();
          if (!resp.ok || !body.ok) throw new Error(body.error || '重置失败');
          dirtyTarget = null;
          statusNote.textContent = `已清除 ${displayName} 独立覆写，恢复继承默认。`;
          statusNote.className = 'res-note ok';
          void refresh();
        } catch (err) {
          statusNote.textContent = `重置失败：${err.message}`;
          statusNote.className = 'res-note err';
          resetBtn.disabled = false;
          applyBtn.disabled = false;
        }
      });
    }

    applyBtn.addEventListener('click', async () => {
      const checked = validateRoutingInputs();
      if (!checked.ok) return;
      const schedPatch = {};
      const ifacePatch = {};
      const secPatch = {};
      for (const { spec, input } of paramControls) {
        const val = checked.values.get(input);
        if (spec.scope === 'secondary_dispatch') {
          secPatch[spec.key] = val;
        } else {
          ifacePatch[spec.key] = val;
        }
      }
      if (Object.keys(secPatch).length > 0) {
        const preservedRules = baseSec.rules && typeof baseSec.rules === 'object'
          ? baseSec.rules
          : (sched.branch_routing && typeof sched.branch_routing === 'object' ? sched.branch_routing : null);
        schedPatch.secondary_dispatch = {
          ...baseSec,
          enabled: baseSec.enabled !== false,
          pin_evaluated_target: baseSec.pin_evaluated_target !== false,
          transfer_downstream_route_to_selected: Boolean(baseSec.transfer_downstream_route_to_selected),
          rules: preservedRules,
          ...secPatch,
        };
        const cacheSync = {};
        if (secPatch.max_primary_uncached_tokens != null) {
          cacheSync.short_max_uncached_tokens = secPatch.max_primary_uncached_tokens;
        }
        if (secPatch.min_primary_hit_ratio != null) {
          cacheSync.warm_hit_ratio_threshold = secPatch.min_primary_hit_ratio;
        }
        if (Object.keys(cacheSync).length > 0) schedPatch.cache_affinity = cacheSync;
        if (preservedRules) schedPatch.branch_routing = preservedRules;
      }
      if (Object.keys(ifacePatch).length > 0) {
        if (ifaceNode) {
          schedPatch.interface_overrides = { [ifaceNode.id]: ifacePatch };
        } else {
          schedPatch.role_overrides = { [role.role]: ifacePatch };
        }
      }
      const payload = { scheduling: schedPatch };
      const entry = targetEntryUrl();
      if (entry) payload.entry_url = entry;
      applyBtn.disabled = true;
      statusNote.textContent = '正在下发策略…';
      statusNote.className = 'res-note';
      try {
        const resp = await fetcher('api/resources/scheduling', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const body = await resp.json();
        if (!resp.ok || !body.ok) throw new Error(body.error || '保存失败');
        dirtyTarget = null;
        statusNote.textContent = `已保存 ${displayName} 接口路由参数，全集群实时同步。`;
        statusNote.className = 'res-note ok';
        void refresh();
      } catch (err) {
        statusNote.textContent = `保存失败：${err.message}`;
        statusNote.className = 'res-note err';
        applyBtn.disabled = false;
      }
    });

    routingEl.append(box);
  }

  function renderResourceGroups() {
    const container = $('resources-counts');
    if (!container) return;
    const clusterPool = snapshot?.cluster_pool || null;
    renderClusterPool(clusterPool);
    if (document.activeElement && container.contains(document.activeElement) && document.activeElement.tagName === 'INPUT') {
      return;
    }
    container.replaceChildren();
    const canConvert = Boolean(snapshot?.capabilities?.conversion);
    const groupsMeta = snapshot?.resource_groups || [];
    const quotaByGroup = new Map(
      (clusterPool?.group_quotas || []).map(q => [q.group_name, q]),
    );
    const activeGroupEntry = groupsMeta.find(g => g.active) || null;
    const activeOp = activeGroupEntry?.active || null;
    const activePhase = activeGroupEntry?.active_phase || null;
    const activeControl = activeGroupEntry?.active_control || null;
    const activeScope = activeGroupEntry?.scope || null;
    const lastFail = groupsMeta.find(g => g.last_failure)?.last_failure;
    const restartPending = groupsMeta.find(g => g.restart_pending)?.restart_pending || null;
    let activeProg = null;

    if (activeOp) {
      completedBanner = null;
      if (!activeOpState || activeOpState.operationId !== activeOp.operation_id) {
        const startedMs = Number(activePhase?.started_at) > 0 ? Number(activePhase.started_at) * 1000 : Date.now();
        activeOpState = { operationId: activeOp.operation_id, startedAt: startedMs };
      }
      ensureProgressTicker();
      const prog = computeConversionProgress(activeOp, activePhase, activeControl, snapshot);
      activeProg = prog;
      const card = html('div', undefined, 'res-progress-card');
      const headRow = html('div', undefined, 'res-progress-head');
      const titleSpan = html('span', undefined, 'res-progress-title');
      titleSpan.append(
        html('span', undefined, 'res-pulse-dot'),
        html('span', `资源组调度切换中 · ${activeOp.operation_id}`),
      );
      const elapsedEl = html('span', `已耗时 ${((Date.now() - activeOpState.startedAt) / 1000).toFixed(1)}s`, 'res-meta');
      elapsedEl.id = 'resources-op-elapsed';
      headRow.append(titleSpan, elapsedEl);
      const track = html('div', undefined, 'res-progress-track');
      const fill = html('div', undefined, 'res-progress-fill');
      fill.style.width = `${prog.pct}%`;
      track.append(fill);
      const stepsEl = html('div', undefined, 'res-progress-steps');
      const stepNames = ['1. 下线等待', '2. 下线释放', '3. 上线扩容', '4. 就绪同步'];
      stepNames.forEach((label, idx) => {
        const cls = idx < prog.phaseIndex ? 'res-step done' : (idx === prog.phaseIndex ? 'res-step active' : 'res-step');
        stepsEl.append(html('span', label, cls));
      });
      const ctrlRow = html('div', undefined, 'res-progress-actions');
      const ctrlStatus = html('span', '', 'res-note');
      const sendControl = async (action, btnEl, labelTxt) => {
        btnEl.disabled = true;
        ctrlStatus.textContent = `正在下发${labelTxt}…`;
        ctrlStatus.className = 'res-note';
        try {
          const payload = { action, operation_id: activeOp.operation_id };
          if (activeScope) payload.scope = activeScope;
          const entry = targetEntryUrl();
          if (entry) payload.entry_url = entry;
          const resp = await fetcher('api/resources/operations/control', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const body = await resp.json();
          if (!resp.ok || !body.ok) throw new Error(body.error || '操作失败');
          ctrlStatus.textContent = `已下发${labelTxt}，执行器正在处理…`;
          ctrlStatus.className = 'res-note ok';
          void refresh();
        } catch (err) {
          ctrlStatus.textContent = `${labelTxt}失败：${err.message}`;
          ctrlStatus.className = 'res-note err';
          btnEl.disabled = false;
        }
      };
      if (prog.phaseIndex === 0 && prog.removeTotal > 0) {
        const forceBtn = html('button', '立即强制下线（跳过等待）', 'btn sm');
        forceBtn.type = 'button';
        forceBtn.disabled = prog.ctrlAction === 'force_teardown' || prog.ctrlAction === 'abort';
        forceBtn.addEventListener('click', () => void sendControl('force_teardown', forceBtn, '强制下线'));
        ctrlRow.append(forceBtn);
      }
      const abortBtn = html('button', '终止并取消转换', 'btn sm danger');
      abortBtn.type = 'button';
      const pastPointOfNoReturn = prog.phaseIndex >= 1;
      abortBtn.disabled = prog.ctrlAction === 'abort' || pastPointOfNoReturn;
      if (pastPointOfNoReturn) {
        abortBtn.title = '已进入物理下线/重建阶段，为避免双杀副本不可取消';
      }
      abortBtn.addEventListener('click', () => void sendControl('abort', abortBtn, '终止取消'));
      ctrlRow.append(abortBtn, ctrlStatus);
      card.append(headRow, track, stepsEl, html('p', `${prog.detail}（下线 ${prog.removeTotal} → 上线 ${prog.addTotal}）`, 'res-note'), ctrlRow);
      container.append(card);
    } else {
      if (activeOpState) {
        const totalSec = Math.max(0.1, (Date.now() - activeOpState.startedAt) / 1000);
        completedBanner = {
          operationId: activeOpState.operationId,
          durationSec: totalSec,
          until: Date.now() + 8000,
        };
        activeOpState = null;
        stopProgressTicker();
      }
      if (completedBanner && Date.now() < completedBanner.until && !lastFail) {
        const card = html('div', undefined, 'res-progress-card done');
        const headRow = html('div', undefined, 'res-progress-head');
        headRow.append(
          html('span', `资源组切换已完成 · ${completedBanner.operationId}`),
          html('span', `耗时 ${completedBanner.durationSec.toFixed(1)}s`, 'res-meta'),
        );
        const track = html('div', undefined, 'res-progress-track');
        const fill = html('div', undefined, 'res-progress-fill');
        fill.style.width = '100%';
        track.append(fill);
        card.append(headRow, track);
        container.append(card);
      }
    }
    if (!activeOp && restartPending) {
      container.append(html('p', `集群待对账/恢复（restart_pending）：${restartPending}`, 'res-note err'));
    }
    if (!activeOp && lastFail) {
      container.append(html('p', `最近失败 (${lastFail.operation_id})：${lastFail.error || '-'}`, 'res-note err'));
    }

    const { depRows, roleRows, totalAllocatedAccel } = deriveResourceGroups(snapshot);
    for (const grp of depRows) {
      rememberedGroupSpecs.set(grp.key, {
        rolesPerGroup: grp.rolesPerGroup,
        perReplicaMap: grp.perReplicaMap,
        perGroupAccel: grp.perGroupAccel,
        scope: grp.scope,
      });
    }
    // Always keep scaling grouped at Resource Group granularity (including groups currently at 0).
    const rows = depRows.length > 0 ? [...depRows] : [...roleRows];
    if (depRows.length > 0 && quotaByGroup.size > 0) {
      const presentKeys = new Set(rows.map(r => r.key));
      for (const [gname, quota] of quotaByGroup.entries()) {
        if (presentKeys.has(gname)) continue;
        const cached = rememberedGroupSpecs.get(gname);
        if (!cached) continue;
        const quotaAccel = (Number(quota.nodes_needed) || 1) * (Number(quota.accelerators_per_node) || 0);
        rows.push({
          key: gname,
          replicas: Number(quota.current) || 0,
          rolesPerGroup: cached.rolesPerGroup,
          perReplicaMap: cached.perReplicaMap,
          perGroupAccel: cached.perGroupAccel || quotaAccel,
          scope: cached.scope,
          mode: 'deployment_group',
        });
      }
      rows.sort((a, b) => a.key.localeCompare(b.key));
    }
    for (const grp of rows) {
      const quota = quotaByGroup.get(grp.key);
      if ((!grp.perGroupAccel || grp.perGroupAccel <= 0) && quota) {
        const qAccel = (Number(quota.nodes_needed) || 1) * (Number(quota.accelerators_per_node) || 0);
        if (qAccel > 0) grp.perGroupAccel = qAccel;
      }
    }
    if (!rows.length) {
      container.append(html('p', '暂无已注册资源组。', 'res-note'));
    }

    const freeAccel = Number.isFinite(Number(clusterPool?.accelerators_free))
      ? Math.max(0, Number(clusterPool.accelerators_free))
      : 0;
    const currentSumAccel = rows.reduce((sum, grp) => sum + grp.replicas * (grp.perGroupAccel || 0), 0);
    const baseUsedAccel = currentSumAccel > 0 ? currentSumAccel : totalAllocatedAccel;
    const totalBudgetAccel = Number.isFinite(Number(clusterPool?.accelerators_total)) && Number(clusterPool.accelerators_total) > 0
      ? Math.max(baseUsedAccel, Number(clusterPool.accelerators_total))
      : (baseUsedAccel + freeAccel);
    const hasAccelBudget = totalBudgetAccel > 0 && rows.some(grp => (grp.perGroupAccel || 0) > 0);

    const budgetBar = html('div', undefined, 'res-budget-bar');
    if (hasAccelBudget) container.append(budgetBar);

    const rowControls = [];
    const refreshBudgetAndButtons = () => {
      let targetAccel = 0;
      let hasChanges = false;
      let maxViolated = false;
      let minViolated = false;
      let formatInvalid = false;
      let validationMsg = '';
      for (const ctl of rowControls) {
        const parsed = parseValidatedNumber(ctl.input.value, {
          min: ctl.minAllowed,
          max: ctl.maxAllowed,
          integer: true,
          label: `资源组 ${ctl.grp.key} 目标数量`,
        });
        ctl.input.classList.toggle('invalid', !parsed.ok);
        if (!parsed.ok) {
          const rawText = String(ctl.input.value ?? '').trim();
          const rawInt = /^-?\d+$/.test(rawText) ? Number(rawText) : NaN;
          if (Number.isInteger(rawInt) && rawInt < ctl.minAllowed) {
            minViolated = true;
            if (!validationMsg) validationMsg = `资源组 ${ctl.grp.key} 不能低于最小启动数量（保底 ${ctl.declaredMin} 组）`;
          } else if (Number.isInteger(rawInt) && ctl.maxAllowed != null && rawInt > ctl.maxAllowed) {
            maxViolated = true;
            if (!validationMsg) validationMsg = `资源组 ${ctl.grp.key} 不能超过上限 ${ctl.maxAllowed} 组`;
          } else {
            formatInvalid = true;
            if (!validationMsg) validationMsg = parsed.error;
          }
          ctl.deltaEl.textContent = '无效';
          ctl.deltaEl.className = 'res-rg-delta dec';
          continue;
        }
        const targetVal = parsed.value;
        targetAccel += targetVal * (ctl.grp.perGroupAccel || 0);
        if (targetVal !== ctl.grp.replicas) hasChanges = true;
        const delta = targetVal - ctl.grp.replicas;
        ctl.deltaEl.textContent = delta > 0 ? `+${delta}` : (delta < 0 ? String(delta) : '不变');
        ctl.deltaEl.className = `res-rg-delta${delta > 0 ? ' inc' : (delta < 0 ? ' dec' : '')}`;
      }
      const remainingAccel = totalBudgetAccel - targetAccel;
      for (const ctl of rowControls) {
        const parsed = parseValidatedNumber(ctl.input.value, { integer: true, min: 0 });
        const targetVal = parsed.ok ? parsed.value : ctl.grp.replicas;
        const needAccel = ctl.grp.perGroupAccel || 0;
        const hitMax = ctl.maxAllowed != null && targetVal >= ctl.maxAllowed;
        const hitMin = targetVal <= ctl.minAllowed;
        const noBudget = hasAccelBudget && needAccel > 0 && remainingAccel < needAccel;
        ctl.dec.disabled = Boolean(activeOp) || hitMin;
        ctl.inc.disabled = Boolean(activeOp) || hitMax || (!formatInvalid && noBudget);
        ctl.input.disabled = Boolean(activeOp);
        ctl.dec.title = hitMin && ctl.declaredMin > 0
          ? `不能低于最小启动数量（保底 ${ctl.declaredMin} 组）`
          : '';
        ctl.inc.title = noBudget
          ? `剩余可用资源不足（需 ${needAccel} 卡，当前仅剩 ${Math.max(0, remainingAccel)} 卡，请先减少其他资源组）`
          : (hitMax ? `已达上限 ${ctl.maxAllowed} 组` : '');
      }
      if (hasAccelBudget) {
        if (formatInvalid || minViolated || maxViolated) {
          budgetBar.className = 'res-budget-bar over';
          budgetBar.textContent = validationMsg;
        } else if (remainingAccel < 0) {
          budgetBar.className = 'res-budget-bar over';
          budgetBar.textContent = `资源不足：目标需 ${targetAccel} 卡 > 集群可用 ${totalBudgetAccel} 卡（超出 ${Math.abs(remainingAccel)} 卡，请先缩减其他资源组）`;
        } else if (remainingAccel === 0) {
          budgetBar.className = 'res-budget-bar full';
          budgetBar.textContent = `资源预算：目标 ${targetAccel} / ${totalBudgetAccel} 卡已满（需先减少其他资源组释放卡，才能增加目标组）`;
        } else {
          budgetBar.className = 'res-budget-bar ok';
          budgetBar.textContent = `资源预算：目标 ${targetAccel} / ${totalBudgetAccel} 卡 · 剩余可分配 ${remainingAccel} 卡`;
        }
      }
      const submit = $('resources-submit');
      if (submit) {
        submit.disabled = !canConvert || Boolean(activeOp) || !hasChanges || formatInvalid || minViolated || maxViolated || (hasAccelBudget && remainingAccel < 0);
      }
    };

    for (const grp of rows) {
      const row = html('div', undefined, 'res-rg-row');
      const info = html('div', undefined, 'res-rg-info');
      const accelTag = grp.perGroupAccel > 0 ? ` · 每组 ${grp.perGroupAccel} 卡` : '';
      const quota = quotaByGroup.get(grp.key);
      const grpRoleSet = new Set(grp.perReplicaMap ? grp.perReplicaMap.keys() : (grp.roleMap ? grp.roleMap.keys() : []));
      let stateCls = grp.replicas > 0 ? 'running' : 'scaled_zero';
      let stateText = grp.replicas > 0 ? '运行中' : '已缩容至 0';
      if ((quota && quota.degraded > 0) || restartPending) {
        stateCls = 'degraded';
        stateText = quota && quota.degraded > 0 ? `异常降级 (${quota.degraded})` : '异常待恢复';
      } else if (activeProg) {
        const isRemoving = [...grpRoleSet].some(r => activeProg.removeRoles.has(r));
        const isAdding = [...grpRoleSet].some(r => activeProg.addRoles.has(r));
        if (activeProg.phaseKey === 'committing' && (isRemoving || isAdding)) {
          stateCls = 'committing';
          stateText = '就绪同步中';
        } else if (isRemoving && activeProg.phaseIndex === 0) {
          stateCls = 'draining_wait';
          stateText = '下线等待中';
        } else if (isRemoving && activeProg.phaseIndex === 1) {
          stateCls = 'scaling_down';
          stateText = '下线释放中';
        } else if (isAdding && activeProg.phaseIndex >= 2) {
          stateCls = 'scaling_up';
          stateText = '上线扩容中';
        } else if (isAdding) {
          stateCls = 'scaling_up';
          stateText = '等待扩容上线';
        }
      }
      const nameRow = html('div', undefined, 'res-rg-name-row');
      nameRow.append(
        html('span', `${grp.key}${accelTag}`, 'res-rg-name'),
        html('span', stateText, `res-rg-state ${stateCls}`),
      );
      info.append(nameRow);
      const desc = grp.rolesPerGroup
        ? `每组包含：${grp.rolesPerGroup.join(' · ')}`
        : `角色：${[...(grp.roleMap?.entries() || [])].map(([r, c]) => `${r}×${c}`).join(' · ')}`;
      info.append(html('span', desc, 'res-rg-roles'));
      if (quota) {
        const maxTxt = quota.max_group_count == null ? '∞' : String(quota.max_group_count);
        const degTxt = quota.degraded > 0 ? ` · 异常待回收 ${quota.degraded}` : '';
        info.append(
          html(
            'span',
            `保底 ${quota.min_group_count} · 配比 ${quota.target_ratio} · 上限 ${maxTxt} · 优先级 ${quota.priority}${degTxt}`,
            `res-rg-quota${quota.degraded > 0 ? ' warn' : ''}`,
          ),
        );
      }
      row.append(info);

      const countsWrap = html('div', undefined, 'res-rg-counts');
      const curCol = html('div', undefined, 'res-rg-col');
      curCol.append(html('span', '当前', 'res-rg-col-label'), html('span', `${grp.replicas} 组`, 'res-rg-current'));

      const tgtCol = html('div', undefined, 'res-rg-col');
      tgtCol.append(html('span', '目标', 'res-rg-col-label'));
      const stepper = html('div', undefined, 'res-stepper');
      const declaredMin = quota && quota.min_group_count != null ? Math.max(0, Number(quota.min_group_count)) : 0;
      const minAllowed = Math.min(declaredMin, grp.replicas);
      const currentVal = editedCounts.has(grp.key) ? editedCounts.get(grp.key) : grp.replicas;
      const dec = html('button', '-', 'btn sm'); dec.type = 'button';
      const input = html('input'); input.type = 'number'; input.min = String(minAllowed); input.step = '1';
      if (quota && quota.max_group_count != null) input.max = String(quota.max_group_count);
      input.value = String(currentVal);
      input.dataset.group = grp.key;
      input.dataset.mode = grp.mode;
      if (grp.scope) input.dataset.scope = grp.scope;
      const inc = html('button', '+', 'btn sm'); inc.type = 'button';
      const deltaEl = html('span', '不变', 'res-rg-delta');
      const maxAllowed = quota && quota.max_group_count != null ? Number(quota.max_group_count) : null;
      const sync = next => {
        let clamped = Math.max(minAllowed, Number.isFinite(next) ? Math.floor(next) : minAllowed);
        if (maxAllowed != null) clamped = Math.min(clamped, maxAllowed);
        input.value = String(clamped);
        editedCounts.set(grp.key, clamped);
        refreshBudgetAndButtons();
      };
      dec.addEventListener('click', () => {
        const parsed = parseValidatedNumber(input.value, { integer: true });
        sync((parsed.ok ? parsed.value : grp.replicas) - 1);
      });
      inc.addEventListener('click', () => {
        const parsed = parseValidatedNumber(input.value, { integer: true });
        sync((parsed.ok ? parsed.value : grp.replicas) + 1);
      });
      input.addEventListener('change', () => {
        const parsed = parseValidatedNumber(input.value, {
          min: minAllowed,
          max: maxAllowed,
          integer: true,
        });
        if (parsed.ok) editedCounts.set(grp.key, parsed.value);
        refreshBudgetAndButtons();
      });
      input.addEventListener('input', () => {
        const parsed = parseValidatedNumber(input.value, {
          min: minAllowed,
          max: maxAllowed,
          integer: true,
        });
        if (parsed.ok) editedCounts.set(grp.key, parsed.value);
        refreshBudgetAndButtons();
      });
      stepper.append(dec, input, inc, deltaEl);
      tgtCol.append(stepper);
      countsWrap.append(curCol, tgtCol);
      row.append(countsWrap);
      container.append(row);
      rowControls.push({ grp, dec, inc, input, deltaEl, declaredMin, minAllowed, maxAllowed });
    }

    refreshBudgetAndButtons();
    const note = $('resources-plan-status');
    if (note && !note.dataset.sticky) {
      note.textContent = canConvert
        ? '分别对比「当前」与「目标」资源组数量；资源不足时需先调减其他资源组释放卡后再调增，点击提交后实时展示调度进度。'
        : '当前未启用动态资源组清单（仅展示副本状态）。';
      note.className = 'res-note';
    }
  }

  function renderClusterPool(pool) {
    const box = $('resources-cluster-pool');
    if (!box) return;
    if (dirtyClusterPool) return;
    box.replaceChildren();
    if (!pool) {
      box.style.display = 'none';
      return;
    }
    box.style.display = '';
    const summary = html('div', undefined, 'res-pool-summary');
    const degCount = (pool.degraded_allocations || []).length;
    const mode = pool.allocation_policy?.mode || 'ratio_auto';
    const grace = pool.allocation_policy?.node_evict_grace_seconds ?? 30;
    summary.append(
      html('span', `在线节点 ${pool.nodes_alive}`, 'res-pill normal'),
      html('span', `空闲卡 ${pool.accelerators_free}/${pool.accelerators_total}`, 'res-pill'),
      html('span', `模式 ${mode === 'ratio_auto' ? '配比自动' : '手动'}`, 'res-pill'),
    );
    if (degCount > 0) {
      summary.append(html('span', `异常待回收 Gang ${degCount}`, 'res-pill backpressured'));
    }
    box.append(summary);

    if (pool.allocation_policy) {
      const controls = html('div', undefined, 'res-pool-controls');
      const modeSelect = html('select');
      for (const [val, label] of [['ratio_auto', 'ratio_auto（自动：保底+配比）'], ['manual', 'manual（手动）']]) {
        const opt = html('option', label);
        opt.value = val;
        if (val === mode) opt.selected = true;
        modeSelect.append(opt);
      }
      const graceInput = html('input');
      graceInput.type = 'number';
      graceInput.min = '0';
      graceInput.step = '5';
      graceInput.value = String(grace);
      const applyBtn = html('button', '保存分配策略', 'btn sm');
      applyBtn.type = 'button';
      const statusEl = html('span', '', 'res-note');
      const validatePoolInputs = () => {
        const res = parseValidatedNumber(graceInput.value, { min: 0, integer: true, label: '摘除宽限(s)' });
        graceInput.classList.toggle('invalid', !res.ok);
        applyBtn.disabled = !res.ok;
        if (!res.ok) {
          statusEl.textContent = `格式错误：${res.error}`;
          statusEl.className = 'res-note err';
        } else if (statusEl.classList.contains('err')) {
          statusEl.textContent = '';
          statusEl.className = 'res-note';
        }
        return res;
      };
      const markPoolDirty = () => {
        dirtyClusterPool = true;
        validatePoolInputs();
      };
      modeSelect.addEventListener('change', markPoolDirty);
      graceInput.addEventListener('change', markPoolDirty);
      graceInput.addEventListener('input', markPoolDirty);
      validatePoolInputs();
      applyBtn.addEventListener('click', async () => {
        const checkedGrace = validatePoolInputs();
        if (!checkedGrace.ok) return;
        applyBtn.disabled = true;
        statusEl.textContent = '保存中…';
        statusEl.className = 'res-note';
        try {
          const payload = {
            mode: modeSelect.value,
            node_evict_grace_seconds: checkedGrace.value,
          };
          const entry = targetEntryUrl();
          if (entry) payload.entry_url = entry;
          const resp = await fetcher('api/resources/cluster-policy', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const body = await resp.json();
          if (!resp.ok || !body.ok) throw new Error(body.error || '更新失败');
          dirtyClusterPool = false;
          statusEl.textContent = '已同步到集群 Redis';
          statusEl.className = 'res-note ok';
          void refresh();
        } catch (err) {
          statusEl.textContent = `失败：${err.message}`;
          statusEl.className = 'res-note err';
        } finally {
          applyBtn.disabled = false;
        }
      });
      const modeField = html('label', undefined, 'res-field');
      modeField.append(html('span', '空闲分配'), modeSelect);
      const graceField = html('label', undefined, 'res-field');
      graceField.append(html('span', '摘除宽限(s)'), graceInput);
      controls.append(modeField, graceField, applyBtn, statusEl);
      box.append(controls);
    }
  }

  function render() {
    renderGraph();
    renderRoleDetail();
    renderResourceGroups();
  }

  async function refresh() {
    clearTimeout(timer);
    controller?.abort();
    if (!entryIsConnected()) {
      renderDisconnectedState();
      return;
    }
    controller = new AbortController();
    const current = ++revision;
    try {
      const response = await fetcher(`api/resources${targetEntryQuery()}`, { signal: controller.signal, cache: 'no-store' });
      const body = await response.json();
      if (current !== revision || !active) return;
      if (!response.ok || !body.ok) throw new Error(body.error || '读取失败');
      snapshot = body.data;
      render();
      if ($('resources-status')) {
        const t = new Date(snapshot.sampled_at * 1000).toLocaleTimeString();
        $('resources-status').textContent = `${body.entry_url} · ${t}`;
      }
    } catch (error) {
      if (current !== revision || error.name === 'AbortError') return;
      if (!snapshot) {
        if ($('resources-dp-stats')) $('resources-dp-stats').textContent = '等待 Entry 连接…';
      }
      if ($('resources-status')) $('resources-status').textContent = `连接异常：${error.message}`;
    } finally {
      if (active && current === revision) {
        const hasActiveOp = (snapshot?.resource_groups || []).some(g => Boolean(g?.active));
        const nextMs = hasActiveOp ? Math.min(1000, refreshIntervalMs()) : refreshIntervalMs();
        timer = setTimeout(() => void refresh(), nextMs);
      }
    }
  }

  $('resources-refresh')?.addEventListener('click', () => void refresh());
  $('resources-interval')?.addEventListener('change', () => {
    if (active) {
      clearTimeout(timer);
      timer = setTimeout(() => void refresh(), refreshIntervalMs());
    }
  });
  $('resources-graph-select')?.addEventListener('change', evt => {
    evt.target.dataset.userPicked = '1';
    selectedGraph = evt.target.value || '';
    dirtyTarget = null;
    if (snapshot) render();
  });

  $('resources-submit')?.addEventListener('click', async () => {
    if (!snapshot || !entryIsConnected()) return;
    const { depRows } = deriveResourceGroups(snapshot);
    const depMap = new Map(depRows.map(d => [d.key, d]));
    const target_group_counts = {};
    const target_counts = {};
    let usesDepGroups = false;
    const scopes = new Set();

    for (const input of $('resources-counts').querySelectorAll('input[data-group]')) {
      const gname = input.dataset.group;
      const val = Math.max(0, Math.floor(Number(input.value) || 0));
      if (input.dataset.scope) scopes.add(input.dataset.scope);
      const dg = depMap.get(gname) || rememberedGroupSpecs.get(gname);
      if (input.dataset.mode === 'deployment_group' && dg && dg.perReplicaMap) {
        usesDepGroups = true;
        for (const [roleName, countPerGroup] of dg.perReplicaMap.entries()) {
          target_counts[roleName] = (target_counts[roleName] || 0) + val * countPerGroup;
        }
      } else {
        target_group_counts[gname] = val;
      }
    }

    const quiet_period_seconds = Math.max(0, Math.floor(Number($('resources-quiet')?.value ?? 10)));
    const payload = usesDepGroups
      ? { target_counts, quiet_period_seconds }
      : { target_group_counts, quiet_period_seconds };
    if (scopes.size === 1) {
      try { payload.scope = JSON.parse([...scopes][0]); } catch {}
    } else if ((snapshot?.resource_groups || []).length === 1 && snapshot.resource_groups[0]?.scope) {
      payload.scope = snapshot.resource_groups[0].scope;
    }
    const entry = targetEntryUrl();
    if (entry) payload.entry_url = entry;

    const submitBtn = $('resources-submit');
    const note = $('resources-plan-status');
    if (submitBtn) submitBtn.disabled = true;
    if (note) { note.dataset.sticky = '1'; note.textContent = '正在提交转换计划…'; note.className = 'res-note'; }
    try {
      const response = await fetcher('api/resources/convert', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const body = await response.json();
      if (!response.ok || !body.ok) throw new Error(body.error || '提交失败');
      activeOpState = { operationId: body.data?.operation_id || 'converting', startedAt: Date.now() };
      completedBanner = null;
      ensureProgressTicker();
      if (note) { note.textContent = `已提交转换操作 ${body.data?.operation_id || ''}`; note.className = 'res-note ok'; }
      editedCounts.clear();
      void refresh();
    } catch (error) {
      if (note) { note.textContent = `提交失败：${error.message}`; note.className = 'res-note err'; }
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  return {
    enter() { if (active) return; active = true; void refresh(); },
    leave() { active = false; revision++; controller?.abort(); clearTimeout(timer); timer = null; stopProgressTicker(); },
    refresh() { if (active) void refresh(); },
    reset() { revision++; controller?.abort(); clearTimeout(timer); timer = null; renderDisconnectedState(); },
  };
}
