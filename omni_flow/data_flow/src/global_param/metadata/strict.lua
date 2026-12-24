-- All validation precedes mutation. Redis Lua errors do not roll back writes.
-- Page IDs, epochs and generations remain strings to preserve all u64 bits.
local op = ARGV[1]
-- Standalone and registry calls always validate. The joint script replaces
-- this declaration with a private function argument for its mutation pass.
local joint_prevalidated = false
local joint_keys_prevalidated = false
-- Private per-EVAL cache; never supplied by a wire request.
local configuration_cache = nil
-- Only the enclosing read-only preflight phase may share this validation set.
local reader_preflight_ledgers = nil
-- Per-script records only. live() is used by read-only discovery/preflight;
-- these operations never modify the heartbeat hash. Joint calls share this
-- table inside the same atomic EVAL, never across requests.
local provider_records = {}
local function fail(message) error('strict metadata: ' .. message) end
-- Expiring authoritative keys can erase descriptor leases independently of
-- physical readers. Heartbeats use server-time fields, never key expiry.
-- `PTTL == -2` also atomically proves key absence during read-only preflight
-- before any mutation runs, eliminating redundant `HLEN`/`HGETALL` checks.
local key_absent = nil
local rcall = redis.call
local type, pairs, ipairs, next, unpack = type, pairs, ipairs, next, unpack
local sbyte, sfind, smatch, ssub = string.byte, string.find, string.match, string.sub
local EMPTY_TABLE = {}
if not joint_keys_prevalidated then
    key_absent = {}
    for idx = 1, #KEYS do
        local ttl = rcall('PTTL', KEYS[idx])
        if ttl >= 0 then fail('authoritative metadata key must not expire') end
        if ttl == -2 then key_absent[idx] = true end
    end
end
local function decode(raw)
    if not raw then fail('missing metadata') end
    local ok, value = pcall(cjson.decode, raw)
    if not ok or type(value) ~= 'table' then fail('malformed JSON') end
    return value
end
-- Derive the resource-scoped `{prefix}:replicas` and `{prefix}:rgroups` catalog
-- keys from `KEYS[1]` (`{prefix}:config`). Same Redis Cluster hash tag, zero
-- extra KEYS needed.
local resource_prefix = nil
local group_catalog_key = nil
if type(KEYS[1]) == 'string' and ssub(KEYS[1], -7) == ':config' then
    resource_prefix = ssub(KEYS[1], 1, -8)
    replica_catalog_key = resource_prefix .. ':replicas'
    group_catalog_key = resource_prefix .. ':rgroups'
end
local gpage_hash_cache = {}
local rgroup_spec_cache = {}
local page_identity_cache = {}
local function decode_page_key_identity(page_key)
    if not resource_prefix or type(page_key) ~= 'string' then return nil, nil end
    local cached = page_identity_cache[page_key]
    if cached ~= nil then
        if cached == false then return nil, nil end
        return cached[1], cached[2]
    end
    local pfx_len = #resource_prefix
    if #page_key <= pfx_len + 6 or ssub(page_key, 1, pfx_len) ~= resource_prefix
        or ssub(page_key, pfx_len + 1, pfx_len + 6) ~= ':page:' then
        page_identity_cache[page_key] = false
        return nil, nil
    end
    local raw = b64url_decode(ssub(page_key, pfx_len + 7))
    if not raw then page_identity_cache[page_key] = false; return nil, nil end
    local ok, arr = pcall(cjson.decode, raw)
    if not ok or type(arr) ~= 'table' or type(arr[1]) ~= 'string' or type(arr[2]) ~= 'string' then
        page_identity_cache[page_key] = false
        return nil, nil
    end
    page_identity_cache[page_key] = {arr[1], arr[2]}
    return arr[1], arr[2]
end
local function load_gpage_hash(page_id_str)
    local cache_key = resource_prefix .. ':gpage:' .. page_id_str
    local cached = gpage_hash_cache[cache_key]
    if cached ~= nil then return cached end
    local entries = rcall('HGETALL', cache_key)
    local bcount = nil
    if group_catalog_key then
        local bc_key = '\0bc:' .. group_catalog_key
        local bc = rgroup_spec_cache[bc_key]
        if bc == nil then
            local n = tonumber(rcall('HGET', group_catalog_key, '__buckets'))
            bc = (n and n >= 1 and n <= 16777216) and n or false
            rgroup_spec_cache[bc_key] = bc
        end
        if bc then bcount = bc end
    end
    if bcount then
        local be8 = _gb.decimal_u64_to_be8(page_id_str)
        local bidx = _gb.be8_mod_pow2(be8, bcount)
        local bkey = resource_prefix .. ':gb:' .. string.format('%x', bidx)
        local packed = rcall('HGET', bkey, be8)
        if type(packed) == 'string' and #packed > 0 then
            local pos = 1
            local len = #packed
            while pos <= len do
                local gidx, p1 = _gb.decode_uvarint(packed, pos)
                local gen, p2 = _gb.decode_uvarint(packed, p1)
                local slot, p3 = _gb.decode_uvarint(packed, p2)
                if not gidx or not gen or not slot then break end
                local gi_key = '\0gi:' .. group_catalog_key .. '\0' .. gidx
                local gid = rgroup_spec_cache[gi_key]
                if gid == nil then
                    local raw = rcall('HGET', group_catalog_key, 'ig:' .. gidx)
                    gid = (type(raw) == 'string' and #raw > 0) and raw or false
                    rgroup_spec_cache[gi_key] = gid
                end
                if gid then
                    entries[#entries + 1] = gid
                    entries[#entries + 1] = '["' .. gen .. '","' .. slot .. '"]'
                end
                pos = p3
            end
        end
    end
    gpage_hash_cache[cache_key] = entries
    return entries
end
local function load_rgroup_spec(gid)
    if not group_catalog_key then return nil end
    local cache_key = group_catalog_key .. '\0' .. gid
    local cached = rgroup_spec_cache[cache_key]
    if cached ~= nil then return cached ~= false and cached or nil end
    local raw = rcall('HGET', group_catalog_key, gid)
    if type(raw) ~= 'string' or #raw == 0 then rgroup_spec_cache[cache_key] = false; return nil end
    local ok, wire = pcall(cjson.decode, raw)
    local parsed = ok and _gb.expand_rgroup_spec(wire) or nil
    if not parsed then rgroup_spec_cache[cache_key] = false; return nil end
    rgroup_spec_cache[cache_key] = parsed
    return parsed
end
local function lookup_gpage_fields(page_key, target_id)
    if not resource_prefix or not group_catalog_key then return nil end
    local comp, page_id_str = decode_page_key_identity(page_key)
    if not comp or not page_id_str then return nil end
    local entries = load_gpage_hash(page_id_str)
    for idx = 1, #entries, 2 do
        local gid, gs = entries[idx], entries[idx + 1]
        local spec = load_rgroup_spec(gid)
        if spec then
            local member = spec.by_comp[comp]
            if member and member[1] == target_id then
                local gen, slot = smatch(gs, '^%["([0-9]+)","([0-9]+)"%]$')
                if gen and slot then
                    return spec.p, spec.e, spec.l, gen, member[2], 'ready', slot
                end
            end
        end
    end
    return nil
end
local function text(v) return type(v) == 'string' and #v > 0 and #v <= 8192 end
local function uint(v) return descriptor_uint(v,'18446744073709551615') end
local function u32_str(v) return descriptor_uint(v,'4294967295') end
local function is_hex32(v)
    return type(v) == 'string' and #v == 32 and not sfind(v, '[^0-9a-f]')
end
-- Per-EVAL template cache for descriptor JSON encoding: provider/epoch/layout/
-- generation/bytes/state are identical across 27+ aligned layers in a batch,
-- so building `["p","e","l","g","b","ready","slot"]` via string concat skips
-- cjson.encode + table alloc per row while producing byte-identical JSON.
local encoded_prefix_cache, encoded_prefix_count = {}, 0
local function encode_descriptor_fast(value)
    local p, e, l, g, b, s = value.provider, value.epoch, value.layout, value.generation, value.bytes, value.state
    local slot = value.slot
    if can_use_compact_stored(value.id, p, e, l) then
        if s == 'ready' then
            return '["' .. g .. '","' .. b .. '","' .. slot .. '"]'
        end
        return cjson.encode({g, b, s, slot})
    end
    if not p:find('["\\]') and not l:find('["\\]') and not s:find('["\\]')
        and not p:find('[%z\1-\31]') and not l:find('[%z\1-\31]') and not s:find('[%z\1-\31]') then
        local ck = p .. '\0' .. e .. '\0' .. l .. '\0' .. g .. '\0' .. b .. '\0' .. s
        local prefix = encoded_prefix_cache[ck]
        if not prefix then
            prefix = '["' .. p .. '","' .. e .. '","' .. l .. '","' .. g .. '","' .. b .. '","' .. s .. '","'
            if encoded_prefix_count < 64 then
                encoded_prefix_cache[ck] = prefix
                encoded_prefix_count = encoded_prefix_count + 1
            end
        end
        return prefix .. slot .. '"]'
    end
    return cjson.encode({p,e,l,g,b,s,slot})
end
local function json_str_safe(v)
    return not v:find('["\\]') and not v:find('[%z\1-\31]')
end
local function array(v, limit)
    if type(v) ~= 'table' then return false end
    local n = #v
    if n == 0 or n > limit then return false end
    if n == 1 and v[1] ~= nil and next(v, 1) == nil then return true end
    local count = 0
    for k, _ in pairs(v) do
        if type(k) ~= 'number' or k % 1 ~= 0 or k < 1 or k > n then return false end
        count = count + 1
    end
    return count == n
end
local function config(raw)
    local c = decode(raw)
    if not array(c.layouts, 256)
        or not array(c.groups, 64) then fail('invalid policy/layout groups') end
    for k, _ in pairs(c) do if k ~= 'layouts' and k ~= 'groups' and k ~= 'canonical_digest' and k ~= 'canonical_components' then fail('unexpected configuration field') end end
    if c.canonical_digest ~= nil and (type(c.canonical_digest) ~= 'string' or #c.canonical_digest ~= 64 or sfind(c.canonical_digest, '[^0-9a-f]')) then fail('invalid canonical schema digest') end
    if c.canonical_components ~= nil then
        if type(c.canonical_components) ~= 'table' or c.canonical_digest ~= nil then fail('invalid canonical components') end
        local count = 0
        for name, digest in pairs(c.canonical_components) do
            count = count + 1
            if not text(name) or #name > 512 or type(digest) ~= 'string' or #digest ~= 64 or sfind(digest, '[^0-9a-f]') then fail('invalid canonical component digest') end
        end
        if count == 0 or count > 256 then fail('invalid canonical component count') end
    end
    local registered, used = {}, {}
    for _, layout in ipairs(c.layouts) do
        if not text(layout) or registered[layout] then fail('invalid/duplicate registered layout') end
        registered[layout] = true
    end
    for _, group in ipairs(c.groups) do
        if not array(group, 256) then fail('empty/oversized candidate group') end
        local seen = {}
        for _, layout in ipairs(group) do
            if not registered[layout] or seen[layout] then fail('unknown/duplicate candidate layout') end
            seen[layout], used[layout] = true, true
        end
    end
    for layout, _ in pairs(registered) do if not used[layout] then fail('candidate groups omit registered layout') end end
    return c, registered
end
if op == 'configure' then
    config(ARGV[2])
    local old = redis.call('GET', KEYS[1])
    if old and old ~= ARGV[2] then fail('immutable resource configuration mismatch') end
    if not old then redis.call('SET', KEYS[1], ARGV[2]) end
    return 'ok'
end
-- A caller supplies one explicitly verified COMPLETE coverage group. Existing
-- groups are immutable alternatives; never infer coverage from live providers.
if op == 'extend_complete_group' then
    local incoming, incoming_layouts = config(ARGV[2])
    if #incoming.groups ~= 1 or #incoming.groups[1] ~= #incoming.layouts then
        fail('extension must declare one complete layout group')
    end
    local raw = redis.call('GET', KEYS[1])
    if not raw then redis.call('SET', KEYS[1], ARGV[2]); return 'ok' end
    local old, registered = config(raw)
    if old.canonical_components ~= nil or incoming.canonical_components ~= nil then
        if old.canonical_components == nil or incoming.canonical_components == nil then fail('canonical component policy mismatch') end
        for name, digest in pairs(incoming.canonical_components) do
            if old.canonical_components[name] ~= nil and old.canonical_components[name] ~= digest then fail('immutable canonical component digest mismatch') end
            old.canonical_components[name] = digest
        end
    elseif old.canonical_digest ~= incoming.canonical_digest then fail('immutable canonical schema digest mismatch') end
    for _, layout in ipairs(incoming.layouts) do
        if not registered[layout] then table.insert(old.layouts, layout); registered[layout] = true end
    end
    table.sort(old.layouts)
    local group = incoming.groups[1]; table.sort(group)
    local found = false
    for _, candidate in ipairs(old.groups) do
        if #candidate == #group then
            local equal = true
            for i = 1, #group do if candidate[i] ~= group[i] then equal = false; break end end
            if equal then found = true; break end
        end
    end
    if not found then table.insert(old.groups, group) end
    table.sort(old.groups, function(a,b) return cjson.encode(a) < cjson.encode(b) end)
    local encoded = cjson.encode(old)
    config(encoded) -- bounds/coverage preflight before the sole mutation
    redis.call('SET', KEYS[1], encoded)
    return 'ok'
end
-- Re-read the authoritative value on every call. Only pure validation of
-- identical bytes is reused; configuration changes cannot return stale data.
local raw_config = redis.call('GET', KEYS[1])
local cached_config = configuration_cache and raw_config and configuration_cache[raw_config]
local cfg, layouts
if cached_config then
    cfg, layouts = cached_config[1], cached_config[2]
else
    cfg, layouts = config(raw_config)
    if configuration_cache then configuration_cache[raw_config] = {cfg, layouts} end
end
local input = decode(ARGV[2])
-- Completed page publication is independent of session metadata. Reuse exact
-- descriptor/staging validation, without creating temporary reader ownership.
local publication_only = op == 'publish_ready'
if publication_only then op = 'acquire' end
local now_ms = nil
local function get_now_ms()
    if now_ms == nil then
        local now = redis.call('TIME')
        now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
    end
    return now_ms
end
local function live_record(raw)
    local value = decode(raw)
    if not uint(value.epoch) or type(value.expires) ~= 'number' or value.expires % 1 ~= 0
        or value.expires < 0 or value.expires > 9007199254740991
        or (value.retired ~= nil and type(value.retired) ~= 'boolean') then fail('invalid provider heartbeat') end
    return value
end
local function newer(a, b) return #a > #b or (#a == #b and a > b) end
if op == 'heartbeat' then
    if not text(input.provider) or not uint(input.epoch) or type(input.ttl_ms) ~= 'number'
        or input.ttl_ms % 1 ~= 0 or input.ttl_ms < 1 or input.ttl_ms > 600000 then fail('invalid heartbeat') end
    local raw = redis.call('HGET', KEYS[2], input.provider)
    if raw then
        local old = live_record(raw)
        if old.epoch == input.epoch and old.retired then fail('provider incarnation retired') end
        if old.epoch ~= input.epoch then
            if old.expires > get_now_ms() or not newer(input.epoch, old.epoch) then fail('provider epoch cannot roll back or replace live process') end
        end
    end
    if input.validate_only then return 'validated' end
    redis.call('HSET', KEYS[2], input.provider, cjson.encode({epoch=input.epoch, expires=get_now_ms() + input.ttl_ms}))
    return 'ok'
end
-- Replica identity is shared by many pages. Cache only successful spelling
-- checks within this atomic invocation, never descriptor values or liveness.
-- Keep memory bounded even for malformed/unusually diverse input batches.
local valid_replica_ids, valid_replica_id_count = {}, 0
local function valid_replica_id(id)
    if valid_replica_ids[id] then return true end
    if id=='__ledger' or sfind(id, '[^A-Za-z0-9_-]') then return false end
    if valid_replica_id_count < 256 then
        valid_replica_ids[id] = true
        valid_replica_id_count = valid_replica_id_count + 1
    end
    return true
end
local function row(value, id)
    if value.id ~= id or not text(id) or not valid_replica_id(id)
        or not layouts[value.layout] or value.state ~= 'ready'
        or not text(value.provider) or not uint(value.epoch)
        or value.generation == '0' or not uint(value.generation)
        or value.bytes == '0' or not uint(value.bytes)
        or not u32_str(value.slot) then fail('invalid replica descriptor') end
    local n = 0
    for _, _ in pairs(value) do n = n + 1 end
    if n ~= 8 then fail('unexpected descriptor fields') end
    return value
end
-- Pre-validate optional `input.headers` dictionary of shared
-- `[id, provider, epoch, layout, state]` tuples once per EVAL and precompute
-- safe JSON prefix `"[\"provider\",\"epoch\",\"layout\","` so compact rows
-- avoid per-row 8-field table allocation, `pairs()` scans and re-validation.
local function validate_headers(raw_headers)
    if raw_headers == nil then return nil end
    if not array(raw_headers, 256) then fail('invalid replica descriptor') end
    local validated = {}
    for idx, h in ipairs(raw_headers) do
        if type(h) ~= 'table' or #h ~= 5 then fail('invalid replica descriptor') end
        local n = 0
        for _, _ in pairs(h) do n = n + 1 end
        if n ~= 5 then fail('unexpected descriptor fields') end
        local id, provider, epoch, layout, state = h[1], h[2], h[3], h[4], h[5]
        if not text(id) or not valid_replica_id(id)
            or not text(provider) or not uint(epoch)
            or not layouts[layout] or state ~= 'ready' then
            fail('invalid replica descriptor')
        end
        local prefix = nil
        local use_compact = can_use_compact_stored(id, provider, epoch, layout)
        if not use_compact and json_str_safe(provider) and json_str_safe(layout) then
            prefix = '["' .. provider .. '","' .. epoch .. '","' .. layout .. '","'
        end
        validated[idx] = {id, provider, epoch, layout, state, prefix, use_compact}
    end
    return validated
end
-- Validate one compact `[hdr_idx, gen, slot, bytes]` or legacy 8-field object
-- row without allocating a temporary Lua table on the compact hot path.
-- Returns: id, provider, epoch, layout, generation, bytes, state, slot, encoded
local function validate_input_row(entry, headers, need_enc)
    if type(entry) ~= 'table' then fail('invalid replica descriptor') end
    if headers and entry.id == nil then
        local idx = entry[1]
        local h = type(idx) == 'number' and headers[idx] or nil
        -- cjson decodes JSON arrays as contiguous 1..N integer tables (no hash
        -- part) and JSON objects as string-keyed tables (`#entry == 0`). Checking
        -- `entry[1..4] ~= nil` and `next(entry, 4) == nil` validates exact
        -- 4-element array shape without an extra `pairs()` loop.
        if not h or #entry ~= 4 or entry[2] == nil or entry[3] == nil or entry[4] == nil
            or next(entry, 4) ~= nil then fail('invalid replica descriptor') end
        local generation, slot, bytes = entry[2], entry[3], entry[4]
        if generation == '0' or not uint(generation)
            or bytes == '0' or not uint(bytes)
            or not u32_str(slot) then fail('invalid replica descriptor') end
        local enc
        if need_enc == false then
            enc = nil
        elseif h[7] then
            enc = '["' .. generation .. '","' .. bytes .. '","' .. slot .. '"]'
        else
            local prefix = h[6]
            if prefix then
                enc = prefix .. generation .. '","' .. bytes .. '","ready","' .. slot .. '"]'
            else
                enc = cjson.encode({h[2], h[3], h[4], generation, bytes, h[5], slot})
            end
        end
        return h[1], h[2], h[3], h[4], generation, bytes, h[5], slot, enc
    end
    local value = row(entry, entry.id)
    return value.id, value.provider, value.epoch, value.layout, value.generation, value.bytes, value.state, value.slot, (need_enc == false and nil or encode_descriptor_fast(value))
end
local function input_row_id(entry, headers)
    if type(entry) ~= 'table' then return nil end
    if headers and entry.id == nil then
        local idx = entry[1]
        local h = type(idx) == 'number' and headers[idx] or nil
        return h and h[1] or nil
    end
    return entry.id
end
local function stored_value(raw,id)
    return descriptor_from_fields(decode(raw),id)
end
-- Per-EVAL memoization of pure stored-JSON validation (keyed by exact raw
-- JSON string). Identical stored JSON across aligned layers (e.g. 27 layers
-- sharing the same provider/epoch/layout/generation/bytes/slot) parses and
-- validates once per EVAL instead of repeating cjson.decode + 8-field checks.
local validated_stored_fields, validated_stored_count = {}, 0
local function parse_stored_fast(raw, id)
    if type(raw) ~= 'string' then return nil end
    local len = #raw
    if len < 11 or sbyte(raw, 1) ~= 91 or sbyte(raw, 2) ~= 34 or sbyte(raw, len - 1) ~= 34 or sbyte(raw, len) ~= 93 then
        return nil
    end
    if sfind(raw, '\\', 3, true) then return nil end
    -- Fast literal split for compact `["gen","bytes","slot"]` and legacy 7-field JSON.
    -- Rejects any quote/backslash/control character inside provider or layout and falls back to cjson.decode.
    local q1 = sfind(raw, '","', 3, true)
    if not q1 then return nil end
    local q2 = sfind(raw, '","', q1 + 3, true)
    if not q2 then return nil end
    local q3 = sfind(raw, '","', q2 + 3, true)
    if not q3 then
        local g = ssub(raw, 3, q1 - 1)
        local b = ssub(raw, q1 + 3, q2 - 1)
        local s = ssub(raw, q2 + 3, len - 2)
        if g == '0' or not uint(g) or b == '0' or not uint(b) or not u32_str(s) then return nil end
        local full_id = resolve_catalog_id(id)
        if not full_id then return nil end
        local p, e, l = replica_identity_from_id(full_id)
        if not p or #p == 0 or #p > 8192 or not layouts[l] or not uint(e) then return nil end
        return p, e, l, g, b, 'ready', s
    end
    local q4 = sfind(raw, '","', q3 + 3, true)
    if not q4 then return nil end
    local q5 = sfind(raw, '","ready","', q4 + 3, true)
    if not q5 then return nil end
    local s_start = q5 + 11
    if s_start > len - 2 then return nil end
    local s = ssub(raw, s_start, len - 2)
    if not u32_str(s) then return nil end
    local p = ssub(raw, 3, q1 - 1)
    local l = ssub(raw, q2 + 3, q3 - 1)
    if #p == 0 or #p > 8192 or not layouts[l] then return nil end
    if sfind(p, '"', 1, true) or sfind(l, '"', 1, true) then return nil end
    local e = ssub(raw, q1 + 3, q2 - 1)
    local g = ssub(raw, q3 + 3, q4 - 1)
    local b = ssub(raw, q4 + 3, q5 - 1)
    if not uint(e) or g == '0' or not uint(g) or b == '0' or not uint(b) then return nil end
    return p, e, l, g, b, 'ready', s
end
local function validate_stored_row(raw, id)
    if not valid_replica_ids[id] then
        if not text(id) or not valid_replica_id(id) then fail('invalid replica descriptor') end
    end
    local cache_key = id .. '\0' .. raw
    local fields = validated_stored_fields[cache_key]
    if fields then return fields end
    local p, e, l, g, b, st, s = parse_stored_fast(raw, id)
    if p then
        local parsed = {p, e, l, g, b, st, s}
        if validated_stored_count < 256 then
            validated_stored_fields[cache_key] = parsed
            validated_stored_count = validated_stored_count + 1
        end
        return parsed
    end
    local decoded = normalize_stored_fields(decode(raw), id)
    if type(decoded) ~= 'table' or #decoded ~= 7 or next(decoded, 7) ~= nil then fail('invalid stored descriptor shape') end
    local provider, epoch, layout, generation, bytes, state, slot =
        decoded[1], decoded[2], decoded[3], decoded[4], decoded[5], decoded[6], decoded[7]
    if not text(provider) or not layouts[layout]
        or not uint(epoch) or not uint(generation) or generation == '0'
        or not uint(bytes) or bytes == '0' or state ~= 'ready'
        or not u32_str(slot) then
        fail('invalid replica descriptor')
    end
    if validated_stored_count < 256 then
        validated_stored_fields[cache_key] = decoded
        validated_stored_count = validated_stored_count + 1
    end
    return decoded
end
local function validate_stored_row_fields(raw, id)
    if not valid_replica_ids[id] then
        if not text(id) or not valid_replica_id(id) then fail('invalid replica descriptor') end
    end
    local cache_key = id .. '\0' .. raw
    local fields = validated_stored_fields[cache_key]
    if fields then return fields[1], fields[2], fields[3], fields[4], fields[5], fields[6], fields[7] end
    local p, e, l, g, b, st, s = parse_stored_fast(raw, id)
    if p then return p, e, l, g, b, st, s end
    local parsed = validate_stored_row(raw, id)
    return parsed[1], parsed[2], parsed[3], parsed[4], parsed[5], parsed[6], parsed[7]
end
local function live_fields(provider_name, epoch)
    local providers = provider_records[KEYS[2]]
    if not providers then providers = {}; provider_records[KEYS[2]] = providers end
    local provider = providers[provider_name]
    if provider == nil then
        local raw = rcall('HGET', KEYS[2], provider_name)
        provider = raw and live_record(raw) or false
        providers[provider_name] = provider
    end
    if not provider then return false end
    return provider.epoch == epoch and not provider.retired and provider.expires > get_now_ms()
end
local function live(value)
    return live_fields(value.provider, value.epoch)
end
local function same(a, b)
    for k, v in pairs(a) do if b[k] ~= v then return false end end
    return true
end
-- Cache only field spelling inside this EVAL, never ledger values or state.
-- Standalone scripts own this table; joint read-only groups share one bound.
local lease_shapes = {entries={}, size=0}
local function lease_shape(field)
    local shape=lease_shapes.entries[field]
    if shape then return shape end
    local head = sbyte(field, 1)
    if head == 114 and ssub(field, 1, 8) == 'revoked:' then
        local revoked,slot=smatch(field, '^revoked:([A-Za-z0-9_-]+):([0-9]+)$')
        if not revoked or revoked=='__ledger' or not u32_str(slot) then fail('invalid revoked slot') end
        shape={'revoked',revoked,slot}
    elseif head == 99 and ssub(field, 1, 8) == 'content:' then
        local content=smatch(field, '^content:([0-9a-f]+)$')
        if not content or #content~=32 then fail('invalid content lease') end
        shape={'content'}
    elseif head == 115 and ssub(field, 1, 8) == 'staging:' then
        local staged=smatch(field, '^staging:([A-Za-z0-9_-]+)$')
        if not staged or staged=='__ledger' then fail('invalid staging descriptor') end
        shape={'staging'}
    else
        local at = sfind(field, '@', 1, true)
        if not at or #field - at ~= 32 then fail('invalid descriptor lease') end
        local rid = ssub(field, 1, at - 1)
        local token = ssub(field, at + 1)
        if #rid == 0 or (not valid_replica_ids[rid] and not valid_replica_id(rid)) or sfind(token, '[^0-9a-f]') then fail('invalid descriptor lease') end
        shape={'reader',rid}
    end
    if lease_shapes.size<256 then lease_shapes.entries[field]=shape;lease_shapes.size=lease_shapes.size+1 end
    return shape
end
local function locks(page_key, key, id, snapshot, materialized, lock_absent, page_absent)
    -- HGETALL includes the schema: validate the same atomic snapshot instead
    -- of issuing a second lookup for every page ledger.
    if materialized==nil then
        materialized = page_absent and false or rcall('HGET',page_key,'__ledger')
    end
    if materialized=='0' then
        if not lock_absent and rcall('HLEN', key) ~= 0 then fail('unexpected materialized descriptor lease ledger') end
        return 0,EMPTY_TABLE,snapshot and EMPTY_TABLE or nil,true
    end
    if not materialized and page_absent and lock_absent then
        return 0,EMPTY_TABLE,snapshot and EMPTY_TABLE or nil,true
    end
    local rows = lock_absent and EMPTY_TABLE or rcall('HGETALL', key)
    if materialized~='1' and materialized~=false then fail('corrupt lease ledger materialization') end
    if not materialized and not page_absent and rcall('HLEN',page_key)~=0 then fail('missing lease ledger materialization') end
    local rlen = #rows
    if not materialized and rlen==0 then
        -- Both page_key (proven HLEN==0 above) and lock_key are completely
        -- absent (never published or fully withdrawn & pruned). Treat as an
        -- unmaterialized empty ledger so `acquire` reports `required descriptor
        -- absent` cleanly and `reconcile_release` sees `already_released`.
        return 0,rows,snapshot and EMPTY_TABLE or nil,true
    end
    if rlen == 2 and rows[1] == '__schema' and rows[2] == '1' then
        return 0,rows,snapshot and EMPTY_TABLE or nil,false
    end
    if rlen == 4 then
        local k1, v1, k2, v2 = rows[1], rows[2], rows[3], rows[4]
        local lf, lv
        if k1 == '__schema' and v1 == '1' then lf, lv = k2, v2
        elseif k2 == '__schema' and v2 == '1' then lf, lv = k1, v1 end
        if lf then
            local shape = lease_shape(lf)
            local kind = shape[1]
            local count = 0
            if kind == 'revoked' then
                if not uint(lv) or lv == '0' then fail('invalid revoked generation') end
            elseif kind == 'staging' then
                if not is_hex32(lv) then fail('invalid staging capability') end
            else
                if lv ~= 'held' then
                    if kind == 'content' then fail('invalid content lease') else fail('invalid descriptor lease') end
                end
                if kind == 'reader' and shape[2] == id then count = 1 end
            end
            if snapshot == 'single' then
                return count, rows, nil, false, lf, lv
            end
            local fields = snapshot and {[lf] = lv} or nil
            return count, rows, fields, false
        end
    end
    if rlen > 8192 then fail('too many descriptor leases') end
    local count, schema = 0, false
    -- For large ledgers, retain indexed reads rather than duplicate thousands
    -- of unrelated fields into another Lua table.
    local fields = snapshot and rlen <= 512 and {} or nil
    for i=1,rlen,2 do
        if fields then fields[rows[i]] = rows[i+1] end
        if rows[i] == '__schema' then
            if rows[i+1] ~= '1' then fail('missing/corrupt descriptor lease ledger') end
            schema = true
        else
            local shape=lease_shape(rows[i])
            if shape[1]=='revoked' then
                if not uint(rows[i+1]) or rows[i+1]=='0' then fail('invalid revoked generation') end
            elseif shape[1]=='staging' then
                if not is_hex32(rows[i+1]) then fail('invalid staging capability') end
            else
                if rows[i+1]~='held' then
                    if shape[1]=='content' then fail('invalid content lease') else fail('invalid descriptor lease') end
                end
                if shape[1]=='reader' and shape[2]==id then count=count+1 end
            end
        end
    end
    if not schema then fail('missing/corrupt descriptor lease ledger') end
    return count, rows, fields
end
-- The private preflight proves whether a ledger has never existed. Within
-- this EVAL that fact may only advance 0 -> 1; repeating initialization cannot
-- erase any earlier token. No lease snapshot is trusted after a mutation.
local function acquire_fields(page_key,lock_key,fields,lazy,page_absent_for_acquire)
    local n = #fields
    if n == 1 then
        local res
        if lazy then
            res = redis.pcall('HSET',lock_key,'__schema','1',fields[1],'held')
        else
            res = redis.pcall('HSET',lock_key,fields[1],'held')
        end
        if type(res)=='table' and res.err then return res end
    elseif n > 1 then
        local values=lazy and {'__schema','1'} or {}
        for i=1,n do values[#values+1]=fields[i];values[#values+1]='held' end
        local res=redis.pcall('HSET',lock_key,unpack(values))
        if type(res)=='table' and res.err then return res end
    elseif lazy then
        local res=redis.pcall('HSET',lock_key,'__schema','1')
        if type(res)=='table' and res.err then return res end
    end
    if lazy and not (page_absent_for_acquire == true) then
        local res=redis.pcall('HSET',page_key,'__ledger','1')
        if type(res)=='table' and res.err then return res end
    end
    return nil
end
-- Content leases protect a complete layout across ANY physical tier. They
-- never pin a particular row; ordinary reader/staging leases retain IO fences.
local function complete_content(records,removed,lock_key)
    local available={}
    for id,value in pairs(records) do
        if not removed[id] and live(value) and not redis.call('HGET',lock_key,'staging:'..id) then available[value.layout]=true end
    end
    for _,group in ipairs(cfg.groups) do
        local complete=true
        for _,layout in ipairs(group) do if not available[layout] then complete=false;break end end
        if complete then return true end
    end
    return false
end
local function collect_gpage_records(page_key, records)
    if not resource_prefix or not group_catalog_key then return end
    local comp, page_id_str = decode_page_key_identity(page_key)
    if not comp or not page_id_str then return end
    local entries = load_gpage_hash(page_id_str)
    for idx = 1, #entries, 2 do
        local gid, gs = entries[idx], entries[idx + 1]
        local spec = load_rgroup_spec(gid)
        if spec then
            local member = spec.by_comp[comp]
            if member then
                local gen, slot = smatch(gs, '^%["([0-9]+)","([0-9]+)"%]$')
                if gen and slot then
                    local canonical_id = member[1]
                    if not records[canonical_id] then
                        records[canonical_id] = row({
                            id = canonical_id, provider = spec.p, epoch = spec.e,
                            layout = spec.l, generation = gen, bytes = member[2],
                            state = 'ready', slot = slot,
                        }, canonical_id)
                    end
                end
            end
        end
    end
end
if op == 'retain_content' or op == 'release_content' then
    if not array(input.pages,256) or #KEYS~=2+2*#input.pages then fail('content lease batch') end
    local lazy_ledgers={}
    for i,token in ipairs(input.pages) do
        if type(token)~='string' or #token~=32 or not token:match('^[0-9a-f]+$') then fail('content lease token') end
        local page_key,lock_key=KEYS[2*i+1],KEYS[2*i+2]
        local raw,materialized
        if op=='retain_content' then raw,materialized=descriptor_page_rows(redis.call('HGETALL',page_key)) end
        local _,_,_,lazy=locks(page_key,lock_key,'',false,materialized);lazy_ledgers[i]=lazy
        if op=='retain_content' then
            if #raw>512 then fail('content provider bound') end
            local records={}
            for j=1,#raw,2 do
                local stored_id=raw[j]
                local canonical_id=resolve_catalog_id(stored_id)
                if not canonical_id then fail('unknown interned replica id') end
                local parsed=stored_value(raw[j+1],stored_id)
                parsed.id=canonical_id
                records[canonical_id]=row(parsed,canonical_id)
            end
            collect_gpage_records(page_key, records)
            if not complete_content(records,{},lock_key) then fail('retained content has no complete replica') end
        end
    end
    if input.validate_only then return 'validated' end
    for i,token in ipairs(input.pages) do
        if op=='retain_content' then
            local err = acquire_fields(KEYS[2*i+1],KEYS[2*i+2],{'content:'..token},lazy_ledgers[i])
            if err then
                for j = i, 1, -1 do
                    redis.call('HDEL', KEYS[2*j+2], 'content:'..input.pages[j])
                    if lazy_ledgers[j] and redis.call('HLEN', KEYS[2*j+2]) == 1 and redis.call('HGET', KEYS[2*j+2], '__schema') == '1' then
                        redis.call('DEL', KEYS[2*j+2])
                        if redis.call('HLEN', KEYS[2*j+1]) > 0 then
                            redis.pcall('HSET', KEYS[2*j+1], '__ledger', '0')
                        end
                    else
                        prune_empty_locks(KEYS[2*j+1], KEYS[2*j+2])
                    end
                end
                if err.err:find('maxmemory', 1, true) or err.err:find('OOM', 1, true) then
                    return redis.error_reply('OOM_ROLLED_BACK: ' .. err.err)
                end
                return err
            end
        else
            redis.call('HDEL',KEYS[2*i+2],'content:'..token)
            prune_empty_locks(KEYS[2*i+1],KEYS[2*i+2])
        end
    end
    return 'ok'
end
if op == 'query' then
    if #KEYS < 4 or #KEYS > 514 or #KEYS % 2 ~= 0 then fail('invalid query batch') end
    local output, seen = {}, {}
    for i=3,#KEYS,2 do
        local page_key, lock_key = KEYS[i], KEYS[i+1]
        if seen[page_key] or seen[lock_key] or page_key == lock_key
            or page_key == KEYS[1] or page_key == KEYS[2]
            or lock_key == KEYS[1] or lock_key == KEYS[2] then fail('aliased query keys') end
        seen[page_key], seen[lock_key] = true, true
        local p_absent = key_absent and key_absent[i] == true
        local l_absent = key_absent and key_absent[i+1] == true
        local raw, materialized
        if p_absent then
                raw, materialized = EMPTY_TABLE, false
        else
                raw, materialized = descriptor_page_rows(rcall('HGETALL',page_key))
        end
        if #raw > 512 then fail('query provider bound') end
            local raw_len = #raw
            local found = {}
        local lock_fields, lock_lazy, lock_sk, lock_sv = nil, false, nil, nil
            if raw_len > 0 then
            local _, _, fields, lazy, sk, sv = locks(page_key,lock_key,'','single',materialized,l_absent,false)
            lock_fields, lock_lazy, lock_sk, lock_sv = fields, lazy == true, sk, sv
            elseif not l_absent and rcall('HLEN',lock_key) > 0 then
            local count, ledger = locks(page_key,lock_key,'',false,false,false,p_absent)
            for j=1,#ledger,2 do
                if ledger[j]~='__schema' then
                    local kind=lease_shape(ledger[j])[1]
                    if kind~='content' and kind~='revoked' then fail('orphaned query reader ledger') end
                end
            end
        end
        local check_staging = not lock_lazy and lock_fields ~= EMPTY_TABLE and (not lock_sk or sbyte(lock_sk, 1) == 115)
            for j=1,raw_len,2 do
            local stored_id = raw[j]
            local canonical_id = resolve_catalog_id(stored_id)
            if not canonical_id then fail('unknown interned replica id') end
            local provider, epoch = validate_stored_row_fields(raw[j+1], stored_id)
            if live_fields(provider, epoch) then
                local staged = false
                    if check_staging then
                    if lock_sk then staged = lock_sk == ('staging:'..canonical_id)
                    elseif lock_fields then staged = lock_fields['staging:'..canonical_id] ~= nil
                    else staged = rcall('HGET',lock_key,'staging:'..canonical_id) ~= false end
                end
                if not staged then found[#found+1] = canonical_id;found[#found+1] = raw[j+1] end
            end
        end
        output[#output+1] = found
    end
    return output
end
if op == 'cleanup_dead' then
    if type(input.grace_ms) ~= 'number' or input.grace_ms % 1 ~= 0
        or input.grace_ms < 1 or input.grace_ms > 600000
        or #KEYS < 4 or #KEYS > 130 or #KEYS % 2 ~= 0 then fail('invalid cleanup batch') end
    local removals, tokens, fences, seen, total = {}, {}, {}, {}, 0
    for i=3,#KEYS,2 do
        local page_key, lock_key = KEYS[i], KEYS[i+1]
        if seen[page_key] or seen[lock_key] or page_key == lock_key
            or page_key == KEYS[1] or page_key == KEYS[2]
            or lock_key == KEYS[1] or lock_key == KEYS[2] then fail('aliased cleanup keys') end
        seen[page_key], seen[lock_key] = true, true
        local rows,materialized = descriptor_page_rows(redis.call('HGETALL',page_key))
        total = total + #rows
        if #rows > 8192 or total > 16384 then fail('cleanup descriptor bound') end
        -- A removed page may leave only the valid ledger schema marker. Never
        -- erase a corrupt/missing ledger while live reader evidence may exist.
        local ledger = {}
        if #rows > 0 or redis.call('HLEN', lock_key) > 0 then
            local _, validated = locks(page_key,lock_key, '',false,materialized)
            ledger = validated
        end
        local remove, remove_canonical, reader_fields = {}, {}, {}
        for j=1,#rows,2 do
            local stored_id = rows[j]
            local canonical_id = resolve_catalog_id(stored_id)
            if not canonical_id then fail('unknown interned replica id') end
            local value = row(stored_value(rows[j+1],stored_id), stored_id)
            value.id = canonical_id
            local provider = live_record(redis.call('HGET', KEYS[2], value.provider))
            if newer(value.epoch, provider.epoch) then fail('descriptor newer than provider epoch') end
            local superseded = value.epoch ~= provider.epoch
            local expired = provider.retired or provider.expires + input.grace_ms <= get_now_ms()
            if superseded or expired then
                remove[stored_id] = true
                remove_canonical[canonical_id] = true
                if not superseded and not provider.retired then
                    fences[value.provider] = cjson.encode({epoch=provider.epoch, expires=0, retired=true})
                end
            end
        end
        for j=1,#ledger,2 do
            local field = ledger[j]
            local id = field:match('^([A-Za-z0-9_-]+)@') or field:match('^staging:([A-Za-z0-9_-]+)$')
            if id and (remove[id] or remove_canonical[id]) then reader_fields[#reader_fields+1] = field end
        end
        removals[i], tokens[i] = remove, reader_fields
    end
    -- Unlike eviction, dead-provider cleanup must remove even the last lost
    -- replica. This is metadata invalidation, NEVER a physical free receipt.
    -- Keep the epoch floor so a late heartbeat cannot resurrect that process.
    local removed, readers, fenced = 0, 0, 0
    for provider, raw in pairs(fences) do redis.call('HSET', KEYS[2], provider, raw); fenced = fenced + 1 end
    for i=3,#KEYS,2 do
        for id, _ in pairs(removals[i]) do removed = removed + remove_page_descriptor(KEYS[i],id) end
        for _, field in ipairs(tokens[i]) do readers = readers + redis.call('HDEL', KEYS[i+1], field) end
        prune_empty_locks(KEYS[i],KEYS[i+1])
    end
    return cjson.encode({removed=removed, readers=readers, fenced=fenced})
end
-- A receive transaction may contain multiple TP replicas of a logical page.
-- Keys are unique per page; descriptors are unique within that page. Validate
-- the whole group before exposing ANY replica through the shared ready ledger.
-- Failure revocation is a generation floor in the existing descriptor ledger,
-- not a new resource owner. Delayed publication must not resurrect freed bytes.
local function revocation_field(value) return 'revoked:'..value.id..':'..value.slot end
local function revoked_floor(key,value)
    local floor=redis.call('HGET',key,revocation_field(value))
    if floor and (not uint(floor) or floor=='0') then fail('invalid revoked generation') end
    return floor
end
local function check_revoked(key,value)
    local floor=revoked_floor(key,value)
    if floor and not newer(value.generation,floor) then fail('publication generation was revoked') end
end
-- A page can carry several physical rank descriptors in one transaction.
-- Repeating its exact ledger pair is valid; crossing pairs or repeating the
-- same descriptor is not. Preflight every row before any publication/revoke.
local function publication_keys(seen,page_key,lock_key,id)
    if page_key==lock_key or page_key==KEYS[1] or page_key==KEYS[2]
        or lock_key==KEYS[1] or lock_key==KEYS[2] then fail('aliased publication keys') end
    local prior=seen[page_key]
    if prior then
        if type(prior)=='string' then
            if prior~=lock_key then fail('aliased publication keys') end
            local first_id=seen[lock_key]
            if first_id==id then fail('duplicate publication descriptor') end
            local pair={page=page_key,lock=lock_key,ids={[first_id]=true,[id]=true}}
            seen[page_key],seen[lock_key]=pair,pair
            return
        end
        if prior.page~=page_key or prior.lock~=lock_key then fail('aliased publication keys') end
        if prior.ids[id] then fail('duplicate publication descriptor') end
        prior.ids[id]=true
    else
        if seen[lock_key] then fail('aliased publication keys') end
        seen[page_key],seen[lock_key]=lock_key,id
    end
end
if op == 'publish' or op == 'publish_staged' then
    if not array(input.rows, 256)
        or #KEYS ~= 2 + 2 * #input.rows then fail('invalid publication batch') end
    local encoded, ledgers, marker_vals, seen, existed, staged_existed, prev_markers = {}, {}, {}, {}, {}, {}, {}
    local stored_ids = {}
    local pub_headers = validate_headers(input.headers)
    local resolved_ids = {}
        local is_staged_pub = op == 'publish_staged'
        if is_staged_pub and not is_hex32(input.staging) then fail('invalid staging capability') end
        local rows = input.rows
        for i = 1, #rows do
            local input_row = rows[i]
        local page_key, lock_key = KEYS[2*i + 1], KEYS[2*i + 2]
        local p_absent = key_absent and key_absent[2*i + 1] == true
        local l_absent = key_absent and key_absent[2*i + 2] == true
        local id, provider, epoch, layout, generation, bytes, state, slot, enc = validate_input_row(input_row, pub_headers)
        resolved_ids[i] = id
        local stored_id = id
        if replica_catalog_key and not is_short_replica_id(id) then
            local sid = rcall('HGET', replica_catalog_key, 'f:' .. id)
            if sid then stored_id = sid end
        end
        stored_ids[i] = stored_id
        publication_keys(seen,page_key,lock_key,id)
        if not live_fields(provider, epoch) then fail('publication provider is not live in this epoch') end
        -- Both hashes are authoritative within this atomic EVAL. Empty hashes
        -- prove absence of every old descriptor, staging owner and revocation
        -- floor; do not issue three per-row lookups for already-proven absence.
        local new_ledger
        if p_absent and l_absent then
            new_ledger = true
        elseif p_absent then
                new_ledger = rcall('HLEN', lock_key) == 0
        else
            new_ledger = false
        end
        local old, staged, materialized_marker
        local lazy_ledger = new_ledger
        if not new_ledger then
            if p_absent then
                old, materialized_marker = false, false
            elseif stored_id ~= id then
                    local found=rcall('HMGET',page_key,stored_id,id,'__ledger')
                    old = found[1] or found[2]
                    materialized_marker = found[3]
                    if found[2] and not found[1] then stored_ids[i] = id end
            else
                    local found=rcall('HMGET',page_key,id,'__ledger');old,materialized_marker=found[1],found[2]
            end
            if materialized_marker == '0' then
                    if not l_absent and rcall('HLEN', lock_key) ~= 0 then fail('unexpected materialized descriptor lease ledger') end
                lazy_ledger = true
            else
                local readers,_,lock_fields,lazy = locks(page_key,lock_key, id,true,materialized_marker,l_absent,p_absent)
                lazy_ledger = lazy == true
                    if not lazy_ledger and lock_fields ~= EMPTY_TABLE then
                    local rev_field = 'revoked:'..id..':'..slot
                    local floor
                    if lock_fields then floor = lock_fields[rev_field]
                        else floor = rcall('HGET',lock_key,rev_field) end
                    if floor and not newer(generation,floor) then fail('publication generation was revoked') end
                    local stg_field = 'staging:'..id
                    if lock_fields then staged = lock_fields[stg_field]
                        else staged = rcall('HGET',lock_key,stg_field) end
                end
                if not old and readers ~= 0 then fail('orphaned descriptor readers prevent publication') end
            end
        end
            if staged and (not is_staged_pub or staged~=input.staging) then fail('staging owner mismatch') end
            if old and is_staged_pub and not staged then fail('committed descriptor cannot become staged') end
        if old and old ~= enc then
                local op_, oe, ol, og, ob, ost, osl = validate_stored_row_fields(old, id)
                if op_ ~= provider or oe ~= epoch or ol ~= layout
                    or og ~= generation or ob ~= bytes or ost ~= state
                    or osl ~= slot then fail('descriptor changed without withdrawal') end
        end
        -- For non-staged `publish`, keep lease ledgers lazy (`__ledger = '0'`)
        -- until a reader/content/staging lease actually materializes `:locks:`.
        -- This cuts steady-state Redis key count ~2x and memory ~45%.
            local materialize = is_staged_pub and lazy_ledger
        encoded[i], ledgers[i] = enc, materialize
            marker_vals[i] = (is_staged_pub or not lazy_ledger) and '1' or '0'
        prev_markers[i] = materialized_marker
        existed[i] = old ~= nil and old ~= false
        staged_existed[i] = staged ~= nil and staged ~= false
    end
    -- All bounds, key types, descriptors, leases and encodings validated first.
    local function rollback_publish(upto)
        for j = upto, 1, -1 do
            local pj, lj, id, sid = KEYS[2*j + 1], KEYS[2*j + 2], resolved_ids[j], stored_ids[j]
            if op == 'publish_staged' and not staged_existed[j] then
                redis.call('HDEL', lj, 'staging:'..id)
            end
            if not existed[j] then
                remove_page_descriptor(pj, sid)
            end
            if ledgers[j] and redis.call('HLEN', lj) == 1 and redis.call('HGET', lj, '__schema') == '1' then
                redis.call('DEL', lj)
                if prev_markers[j] == '0' and redis.call('HLEN', pj) > 0 then
                    redis.pcall('HSET', pj, '__ledger', '0')
                end
            else
                prune_empty_locks(pj, lj)
            end
        end
    end
    for i = 1, #input.rows do
        local page_key, lock_key, id, sid = KEYS[2*i + 1], KEYS[2*i + 2], resolved_ids[i], stored_ids[i]
        if ledgers[i] then
            local r = redis.pcall('HSET', lock_key, '__schema', '1')
            if type(r) == 'table' and r.err then
                rollback_publish(i)
                if r.err:find('maxmemory', 1, true) or r.err:find('OOM', 1, true) then
                    return redis.error_reply('OOM_ROLLED_BACK: ' .. r.err)
                end
                return r
            end
        end
        if not (existed[i] and prev_markers[i] == marker_vals[i] and op == 'publish') then
            local r = redis.pcall('HSET', page_key, '__ledger', marker_vals[i], sid, encoded[i])
            if type(r) == 'table' and r.err then
                rollback_publish(i)
                if r.err:find('maxmemory', 1, true) or r.err:find('OOM', 1, true) then
                    return redis.error_reply('OOM_ROLLED_BACK: ' .. r.err)
                end
                return r
            end
        end
        if op=='publish_staged' then
            local rs = redis.pcall('HSET',lock_key,'staging:'..id,input.staging)
            if type(rs) == 'table' and rs.err then
                rollback_publish(i)
                if rs.err:find('maxmemory', 1, true) or rs.err:find('OOM', 1, true) then
                    return redis.error_reply('OOM_ROLLED_BACK: ' .. rs.err)
                end
                return rs
            end
        end
    end
    return 'ok'
end
if op=='withdraw_staged' or op=='discard_failed' then
    local discard=op=='discard_failed'
    if (not discard and (type(input.staging)~='string' or #input.staging~=32 or not input.staging:match('^[0-9a-f]+$')))
        or not array(input.rows,256) or #KEYS~=2+2*#input.rows then fail('invalid publication withdrawal') end
    local decisions,seen,floors,remove_fields={},{},{},{}
    for i,expected in ipairs(input.rows) do
        row(expected,expected.id)
        local page_key,lock_key=KEYS[2*i+1],KEYS[2*i+2]
        publication_keys(seen,page_key,lock_key,expected.id)
        local stored_field=expected.id
        local encoded=redis.call('HGET',page_key,expected.id)
        if not encoded and replica_catalog_key and not is_short_replica_id(expected.id) then
            local sid=redis.call('HGET',replica_catalog_key,'f:'..expected.id)
            if sid then
                local short_enc=redis.call('HGET',page_key,sid)
                if short_enc then encoded=short_enc;stored_field=sid end
            end
        end
        remove_fields[i]=stored_field
        local readers=0
        if encoded or redis.call('HLEN',lock_key)~=0 then readers=locks(page_key,lock_key,expected.id) end
        local floor=revoked_floor(lock_key,expected)
        floors[i]=(floor and newer(floor,expected.generation)) and floor or expected.generation
        local staged=redis.call('HGET',lock_key,'staging:'..expected.id)
        if not encoded then
            -- Publication may never have committed, or a prior withdrawal
            -- committed but lost its reply. Absence is reusable only without
            -- any original reader/staging obligation. A newer descriptor below
            -- still rejects the old generation instead of withdrawing it.
            if readers~=0 or staged then fail('absent staged descriptor has ownership') end
            decisions[i]=true
        else
            local parsed=stored_value(encoded,stored_field)
            parsed.id=expected.id
            local actual=row(parsed,expected.id)
            if not same(actual,expected) then fail('stale staged descriptor') end
            if discard then
                if staged or readers~=0 then fail('failed publication still has ownership') end
                decisions[i]=true
            else
                if staged and staged~=input.staging then fail('staging owner mismatch') end
                if staged and readers~=0 then fail('staged descriptor has readers') end
                decisions[i]=staged~=false
            end
        end
    end
    for i,remove in ipairs(decisions) do if remove then
        remove_page_descriptor(KEYS[2*i+1],remove_fields[i])
        redis.call('HDEL',KEYS[2*i+2],'staging:'..input.rows[i].id)
    end end
    for i,remove in ipairs(decisions) do if remove then
        redis.call('HSET',KEYS[2*i+2],'__schema','1',revocation_field(input.rows[i]),floors[i])
        if redis.call('HLEN',KEYS[2*i+1])>0 then redis.call('HSET',KEYS[2*i+1],'__ledger','1') end
    end end
    return cjson.encode(decisions)
end
if op == 'acquire' or op == 'release' or op == 'reconcile_release' then
    if joint_prevalidated then
        -- Only the enclosing joint EVAL can set this function argument. Its
        -- first pass validated all groups before any mutation. Avoid a second
        -- full ledger scan, JSON decode and liveness check for every page.
        for i, items in ipairs(input.pages) do
            local lock_key = KEYS[2*i + 2]
            local fields={}
            for _, item in ipairs(items) do
                local field = item.row.id .. '@' .. item.token
                if op == 'acquire' then fields[#fields+1]=field
                else redis.call('HDEL', lock_key, field) end
            end
            if op=='acquire' then
                local info = reader_preflight_ledgers[lock_key]
                local err = acquire_fields(KEYS[2*i+1],lock_key,fields,info.lazy,info.p_absent)
                if err then
                    for j = i, 1, -1 do
                        local lj = KEYS[2*j+2]
                        for _, item in ipairs(input.pages[j]) do
                            redis.call('HDEL', lj, item.row.id .. '@' .. item.token)
                        end
                        if reader_preflight_ledgers[lj].lazy and redis.call('HLEN', lj) == 1 and redis.call('HGET', lj, '__schema') == '1' then
                            redis.call('DEL', lj)
                            if redis.call('HLEN', KEYS[2*j+1]) > 0 then
                                redis.pcall('HSET', KEYS[2*j+1], '__ledger', '0')
                            end
                        else
                            prune_empty_locks(KEYS[2*j+1], lj)
                        end
                    end
                    if err.err:find('maxmemory', 1, true) or err.err:find('OOM', 1, true) then
                        return redis.error_reply('OOM_ROLLED_BACK: ' .. err.err)
                    end
                    return err
                end
            else
                prune_empty_locks(KEYS[2*i+1], lock_key)
            end
        end
        return 'ok'
    end
    if not array(input.pages, 256) or #KEYS ~= 2 + 2 * #input.pages then fail('invalid reader batch') end
    local seen_keys, fields, total, present, lazy_ledgers = {}, {}, 0, 0, {}
    local lease_headers = validate_headers(input.headers)
    local batch_token = nil
    if input.token ~= nil then
        if not is_hex32(input.token) then fail('invalid lease item') end
        batch_token = input.token
    end
    local batch_field_by_id = batch_token and {} or nil
    local page_exists = {}
    local gpage_backed = {}
    local is_acquire_op = op == 'acquire'
    local is_release_op = op == 'release'
    local is_reconcile_op = op == 'reconcile_release'
    local shared_preflight = reader_preflight_ledgers
    local pages = input.pages
    local outer_absent = input.outer_key_absent
    for i = 1, #pages do
        local items = pages[i]
        local page_key, lock_key = KEYS[2*i + 1], KEYS[2*i + 2]
        local p_absent = (key_absent and key_absent[2*i + 1] == true) or (outer_absent and outer_absent[page_key] == true)
        local l_absent = (key_absent and key_absent[2*i + 2] == true) or (outer_absent and outer_absent[lock_key] == true)
        if seen_keys[page_key] or seen_keys[lock_key] or page_key == lock_key
            or page_key == KEYS[1] or page_key == KEYS[2]
            or lock_key == KEYS[1] or lock_key == KEYS[2] then fail('aliased reader keys') end
        seen_keys[page_key], seen_keys[lock_key] = true, true
        if not array(items, 256) then fail('invalid reader page') end
        local item_count = #items
        total = total + item_count
        if total > 256 then fail('reader batch descriptor limit') end
        -- Validate the complete ledger once per page, not once per TP shard.
        -- The validated HGETALL already contains capacity, staging and reader
        -- fields. Reuse that exact snapshot while this atomic preflight is
        -- read-only; no cross-EVAL cache or caller-provided trust is involved.
        local first=items[1]
        local first_row_entry = (batch_token and type(first)=='table' and first.row == nil) and first or (type(first)=='table' and first.row or nil)
        local first_id = input_row_id(first_row_entry, lease_headers)
        if type(first)~='table' or not text(first_id) then fail('invalid lease item') end
        local found_raw, found_ledger
        local found_gp, found_ge, found_gl, found_gg, found_gb, found_gst, found_gsl
        local first_short_id = nil
        if p_absent then
            found_raw, found_ledger = false, false
        else
            first_short_id = lookup_short_replica_id(first_id)
            if first_short_id then
                local hm = rcall('HMGET',page_key,first_id,first_short_id,'__ledger')
                found_raw = hm[1] or hm[2]
                found_ledger = hm[3]
            else
                local hm = rcall('HMGET',page_key,first_id,'__ledger')
                found_raw, found_ledger = hm[1], hm[2]
            end
        end
        if not found_raw then
            found_gp, found_ge, found_gl, found_gg, found_gb, found_gst, found_gsl = lookup_gpage_fields(page_key, first_id)
            if found_gp then
                gpage_backed[i] = true
            end
        end
        page_exists[i] = found_ledger ~= false
        local ledger_size, ledger_fields, ledger_lazy, ledger_sk, ledger_sv
        if shared_preflight then
            local ledger = shared_preflight[lock_key]
            if not ledger then
                local _, rows, lfields, lazy = locks(page_key,lock_key, '', true,found_ledger,l_absent,p_absent)
                ledger = {size=#rows/2+(lazy and 1 or 0), fields=lfields,lazy=lazy,p_absent=p_absent}
                shared_preflight[lock_key] = ledger
            end
            ledger_size, ledger_fields, ledger_lazy = ledger.size, ledger.fields, ledger.lazy
        else
            local _, rows, lfields, lazy, sk, sv = locks(page_key,lock_key, '', 'single',found_ledger,l_absent,p_absent)
            ledger_size, ledger_fields, ledger_lazy, ledger_sk, ledger_sv = #rows/2+(lazy and 1 or 0), lfields, lazy, sk, sv
        end
        lazy_ledgers[i]=ledger_lazy
        if is_acquire_op and not publication_only and ledger_size + item_count > 4096 then fail('lease capacity') end
        local ids = item_count > 1 and {} or nil
        local page_fields = {}
        fields[i] = page_fields
        for j = 1, item_count do
            local item = items[j]
            if type(item) ~= 'table' then fail('invalid lease item') end
            local item_row, item_token, item_staging
            if batch_token and item.row == nil and item.token == nil and item.staging == nil then
                item_row, item_token, item_staging = item, batch_token, nil
            else
                if type(item.row) ~= 'table' or not is_hex32(item.token) then fail('invalid lease item') end
                item_row, item_token, item_staging = item.row, item.token, item.staging
            end
            local id, provider, epoch, layout, generation, bytes, state, slot, enc = validate_input_row(item_row, lease_headers, is_acquire_op)
            if publication_only and not is_hex32(item_staging) then fail('invalid staging proof') end
            if is_acquire_op and not ledger_lazy then
                if ledger_fields ~= EMPTY_TABLE then
                local staged
                if ledger_sk then
                    if sbyte(ledger_sk, 1) == 115 and ledger_sk == ('staging:'..id) then staged = ledger_sv end
                elseif ledger_fields then staged=ledger_fields['staging:'..id]
                else staged=rcall('HGET',lock_key,'staging:'..id) end
                if staged and staged~=item_staging then fail('uncommitted descriptor requires staging ownership') end
                end
            end
            if ids then
                if ids[id] then fail('duplicate reader descriptor') end
                ids[id] = true
            end
            local field
            if batch_field_by_id and item_token == batch_token then
                field = batch_field_by_id[id]
                if not field then
                    field = id .. '@' .. batch_token
                    batch_field_by_id[id] = field
                end
            else
                field = id .. '@' .. item_token
            end
            local held
            if ledger_sk then held = (ledger_sk == field) and ledger_sv or nil
            elseif ledger_fields then held=ledger_fields[field]
            else held=rcall('HGET',lock_key,field) end
            if is_acquire_op and not publication_only and held then fail('duplicate lease token') end
            if is_release_op and held ~= 'held' then fail('unknown/already released descriptor lease') end
            local raw
            local gp, ge, gl, gg, gb, gst, gsl
            if j==1 then
                raw=found_raw
                gp, ge, gl, gg, gb, gst, gsl = found_gp, found_ge, found_gl, found_gg, found_gb, found_gst, found_gsl
            elseif p_absent then
                gp, ge, gl, gg, gb, gst, gsl = lookup_gpage_fields(page_key, id)
                if gp then gpage_backed[i] = true end
            else
                raw=rcall('HGET',page_key,id)
                if not raw then
                    local sid = lookup_short_replica_id(id)
                    if sid then raw = rcall('HGET', page_key, sid) end
                end
                if not raw then
                    gp, ge, gl, gg, gb, gst, gsl = lookup_gpage_fields(page_key, id)
                    if gp then gpage_backed[i] = true end
                end
            end
            local has_descriptor = (raw ~= nil and raw ~= false) or gp ~= nil
            if is_acquire_op and not has_descriptor then fail('required descriptor absent') end
            if is_reconcile_op and not held then
                -- The old generation may have been withdrawn/replaced after a
                -- successful release whose ACK was lost. Still reject malformed
                -- current metadata; never delete a new generation's reader.
                if raw then validate_stored_row_fields(raw, id)
                elseif gp then
                    if not text(gp) or not layouts[gl] or not uint(ge)
                        or gg == '0' or not uint(gg) or gb == '0' or not uint(gb)
                        or gst ~= 'ready' or not u32_str(gsl) then fail('invalid replica descriptor') end
                end
            elseif not is_acquire_op then
                -- Local-lease eviction may asynchronously withdraw or replace a
                -- directory descriptor while a session snapshot still holds its
                -- unique reader token `id@token` in `:locks:`. Validate any
                -- present row for well-formedness, then allow removing this
                -- snapshot's own token without falsely rejecting as stale or
                -- crashing on a nil/false `raw`.
                if raw then validate_stored_row_fields(raw, id)
                elseif gp then
                    if not text(gp) or not layouts[gl] or not uint(ge)
                        or gg == '0' or not uint(gg) or gb == '0' or not uint(gb)
                        or gst ~= 'ready' or not u32_str(gsl) then fail('invalid replica descriptor') end
                end
            else
                -- expected has already passed the complete row validator.
                -- Canonical stored bytes are deterministic 7-element JSON
                -- arrays; exact string equality avoids per-row cjson.decode
                -- and Lua table allocation on the hot path while falling back
                -- to structural comparison if formatting differs.
                if gp then
                    if gp ~= provider or ge ~= epoch or gl ~= layout
                        or gg ~= generation or gb ~= bytes or gst ~= state
                        or gsl ~= slot then
                        if not text(gp) or not layouts[gl] or not uint(ge)
                            or gg == '0' or not uint(gg) or gb == '0' or not uint(gb)
                            or gst ~= 'ready' or not u32_str(gsl) then fail('invalid replica descriptor') end
                        fail('stale reader descriptor')
                    end
                elseif raw ~= enc then
                    local sp, se, sl, sg, sb, sst, ssl = validate_stored_row_fields(raw, id)
                    if sp ~= provider or se ~= epoch or sl ~= layout
                        or sg ~= generation or sb ~= bytes or sst ~= state
                        or ssl ~= slot then fail('stale reader descriptor') end
                end
                if is_acquire_op and not live_fields(provider, epoch) then fail('provider is not live') end
            end
            if held then present = present + 1 end
            page_fields[j] = field
        end
    end
    if op == 'reconcile_release' then
        -- Original acquire/release is atomic. A partial set is corruption or
        -- an unsupported writer, not permission to erase the remaining locks.
        if present == 0 then return 'already_released' end
        if present ~= total then fail('partial reader set cannot be reconciled') end
    end
    -- Joint manifest composes the SAME validator across resource domains.
    -- The outer script validates every command before applying any mutation.
    if input.validate_only then return 'ok' end
    -- No writes until every page, descriptor, capacity and token is validated.
    local is_acquire = op == 'acquire'
    for i = 1, #fields do
        local page_fields = fields[i]
        if is_acquire then
            if not publication_only then
                local err = acquire_fields(KEYS[2*i+1],KEYS[2*i+2],page_fields,lazy_ledgers[i],not page_exists[i] and gpage_backed[i])
                if err then
                    for j = i, 1, -1 do
                        for _, field in ipairs(fields[j]) do rcall('HDEL', KEYS[2*j+2], field) end
                        if lazy_ledgers[j] and rcall('HLEN', KEYS[2*j+2]) == 1 and rcall('HGET', KEYS[2*j+2], '__schema') == '1' then
                            rcall('DEL', KEYS[2*j+2])
                            if rcall('HLEN', KEYS[2*j+1]) > 0 then
                                redis.pcall('HSET', KEYS[2*j+1], '__ledger', '0')
                            end
                        else
                            prune_empty_locks(KEYS[2*j+1], KEYS[2*j+2])
                        end
                    end
                    if err.err:find('maxmemory', 1, true) or err.err:find('OOM', 1, true) then
                        return redis.error_reply('OOM_ROLLED_BACK: ' .. err.err)
                    end
                    return err
                end
            end
        else
            if #page_fields == 1 then
                rcall('HDEL', KEYS[2*i+2], page_fields[1])
            elseif #page_fields > 1 then
                rcall('HDEL', KEYS[2*i+2], unpack(page_fields))
            end
        end
        if publication_only then
            for _,item in ipairs(input.pages[i]) do
                if item.staging then
                    local sid = input_row_id(item.row, lease_headers)
                    rcall('HDEL',KEYS[2*i+2],'staging:'..sid)
                end
            end
        end
        if not is_acquire and (not page_exists[i] or gpage_backed[i]) then prune_empty_locks(KEYS[2*i+1],KEYS[2*i+2]) end
    end
    if op == 'reconcile_release' then return 'released_now' end
    return 'ok'
end
if op ~= 'withdraw' or not array(input.pages, 256)
    or #KEYS ~= 2 + 2 * #input.pages then fail('invalid withdrawal batch') end
local removals = {}
local page_remaining = {}
local page_lazy_lock = {}
local page_lock_schema_only = {}
local wd_headers = validate_headers(input.headers)
local total_rows = 0
for i, targets in ipairs(input.pages) do
    local page_key, lock_key = KEYS[2*i + 1], KEYS[2*i + 2]
    local p_absent = key_absent and key_absent[2*i + 1] == true
    local l_absent = key_absent and key_absent[2*i + 2] == true
    if not array(targets, 256) then fail('empty/oversized targets') end
    local all, materialized
    if p_absent then
        all, materialized = {}, false
    else
        all, materialized = descriptor_page_rows(rcall('HGETALL',page_key))
    end
    total_rows = total_rows + #all
    if #all > 8192 or total_rows > 16384 then fail('page/batch provider limit exceeded') end
    -- Validate the lock ledger once per page instead of once per target plus
    -- once more for content retention, reusing the exact validated snapshot.
    local _, ledger, lock_fields, lazy = locks(page_key,lock_key,'',true,materialized,l_absent,p_absent)
    local reader_ids, retained = nil, false
    if not lazy and #ledger > 2 then
        for j=1,#ledger,2 do
            local field = ledger[j]
            if field ~= '__schema' then
                local shape = lease_shape(field)
                if shape[1] == 'reader' then
                    if not reader_ids then reader_ids = {} end
                    reader_ids[shape[2]] = true
                elseif shape[1] == 'content' then
                    retained = true
                end
            end
        end
    end
    if #all == 2 and #targets == 1 and not retained then
        local only_stored_id, only_raw = all[1], all[2]
        local only_id = resolve_catalog_id(only_stored_id)
        if not only_id then fail('unknown interned replica id') end
        local id, provider, epoch, layout, generation, bytes, state, slot, enc = validate_input_row(targets[1], wd_headers)
        if only_id ~= id then
            validate_stored_row_fields(only_raw, only_stored_id)
            fail('stale/duplicate withdrawal descriptor')
        end
        if only_raw ~= enc then
            local sp, se, sl, sg, sb, sst, ssl = validate_stored_row_fields(only_raw, only_stored_id)
            if sp ~= provider or se ~= epoch or sl ~= layout
                or sg ~= generation or sb ~= bytes or sst ~= state
                or ssl ~= slot then fail('stale/duplicate withdrawal descriptor') end
        end
        if reader_ids and reader_ids[id] then fail('replica is in use') end
        if not lazy and lock_fields ~= EMPTY_TABLE then
            local staged
            if lock_fields then staged = lock_fields['staging:'..id]
            else staged = rcall('HGET',lock_key,'staging:'..id) end
            if staged then fail('owned staging requires staged withdrawal') end
        end
        removals[i] = EMPTY_TABLE
        page_remaining[i] = 0
        page_lazy_lock[i] = lazy == true
        page_lock_schema_only[i] = (not lazy) and (#ledger == 2)
    elseif #all == 4 and #targets == 1 and not retained then
        local sid1, raw1, sid2, raw2 = all[1], all[2], all[3], all[4]
        local id1 = resolve_catalog_id(sid1)
        local id2 = resolve_catalog_id(sid2)
        if not id1 or not id2 then fail('unknown interned replica id') end
        local id, provider, epoch, layout, generation, bytes, state, slot, enc = validate_input_row(targets[1], wd_headers)
        local matched_sid, matched_raw, other_sid, other_raw
        if id1 == id then
            matched_sid, matched_raw, other_sid, other_raw = sid1, raw1, sid2, raw2
        elseif id2 == id then
            matched_sid, matched_raw, other_sid, other_raw = sid2, raw2, sid1, raw1
        else
            validate_stored_row_fields(raw1, sid1)
            validate_stored_row_fields(raw2, sid2)
            fail('stale/duplicate withdrawal descriptor')
        end
        local _, _, l_other, _, b_other = validate_stored_row_fields(other_raw, other_sid)
        if matched_raw ~= enc then
            local sp, se, sl, sg, sb, sst, ssl = validate_stored_row_fields(matched_raw, matched_sid)
            if l_other == sl and b_other ~= sb then fail('inconsistent layout byte count') end
            if sp ~= provider or se ~= epoch or sl ~= layout
                or sg ~= generation or sb ~= bytes or sst ~= state
                or ssl ~= slot then fail('stale/duplicate withdrawal descriptor') end
        else
            if l_other == layout and b_other ~= bytes then fail('inconsistent layout byte count') end
        end
        if reader_ids and reader_ids[id] then fail('replica is in use') end
        if not lazy and lock_fields ~= EMPTY_TABLE then
            local staged
            if lock_fields then staged = lock_fields['staging:'..id]
            else staged = rcall('HGET',lock_key,'staging:'..id) end
            if staged then fail('owned staging requires staged withdrawal') end
        end
        removals[i] = matched_sid
        page_remaining[i] = 1
        page_lazy_lock[i] = lazy == true
        page_lock_schema_only[i] = false
    else
        local records, raw_records, stored_ids_by_canonical, sizes, remove = {}, {}, {}, {}, {}
        local total_records = 0
        for j=1,#all,2 do
            local stored_id, raw_val = all[j], all[j+1]
            local id = resolve_catalog_id(stored_id)
            if not id then fail('unknown interned replica id') end
            local fields = validate_stored_row(raw_val, stored_id)
            local layout, bytes = fields[3], fields[5]
            if sizes[layout] and sizes[layout] ~= bytes then fail('inconsistent layout byte count') end
            sizes[layout], records[id], raw_records[id], stored_ids_by_canonical[id] = bytes, fields, raw_val, stored_id
            total_records = total_records + 1
        end
        local removed_count = 0
        for _, raw_expected in ipairs(targets) do
            local id, provider, epoch, layout, generation, bytes, state, slot, enc = validate_input_row(raw_expected, wd_headers)
            local rec = records[id]
            local stored_id = stored_ids_by_canonical[id]
            if (stored_id and remove[stored_id]) or not rec then fail('stale/duplicate withdrawal descriptor') end
            if raw_records[id] ~= enc then
                if rec[1] ~= provider or rec[2] ~= epoch or rec[3] ~= layout
                    or rec[4] ~= generation or rec[5] ~= bytes or rec[6] ~= state
                    or rec[7] ~= slot then fail('stale/duplicate withdrawal descriptor') end
            end
            if reader_ids and reader_ids[id] then fail('replica is in use') end
            if not lazy then
                local staged
                if lock_fields then staged = lock_fields['staging:'..id]
                else staged = rcall('HGET',lock_key,'staging:'..id) end
                if staged then fail('owned staging requires staged withdrawal') end
            end
            remove[stored_id] = true
            removed_count = removed_count + 1
        end
        -- Recomputability still controls read misses. A durable content owner,
        -- separately from readers, requires one complete live replica after removal.
        if retained then
            local available = {}
            for id, fields in pairs(records) do
                local stored_id = stored_ids_by_canonical[id]
                if not remove[stored_id] and live_fields(fields[1], fields[2]) then
                    local staged
                    if lock_fields then staged = lock_fields['staging:'..id]
                    else staged = rcall('HGET',lock_key,'staging:'..id) end
                    if not staged then available[fields[3]] = true end
                end
            end
            local ok_content = false
            for _, group in ipairs(cfg.groups) do
                local complete = true
                for _, layout in ipairs(group) do if not available[layout] then complete = false; break end end
                if complete then ok_content = true; break end
            end
            if not ok_content then fail('retained content requires a complete replica') end
        end
        removals[i] = remove
        page_remaining[i] = total_records - removed_count
        page_lazy_lock[i] = lazy == true
        -- `locks()` already validated `ledger` has `__schema == '1'` when non-lazy;
        -- `#ledger == 2` proves the lock hash holds only `__schema=1` with zero
        -- readers/staging/content/revoked fields, so we can DEL directly without
        -- redundant `HLEN`/`HGET` calls in `prune_empty_locks`.
        page_lock_schema_only[i] = (not lazy) and (#ledger == 2)
    end
end
-- No further parsing/validation occurs below this point.
local del_keys = {}
for i = 1, #removals do
    local remove = removals[i]
    local page_key, lock_key = KEYS[2*i+1], KEYS[2*i+2]
    if page_remaining[i] == 0 then
        del_keys[#del_keys+1] = page_key
        if page_lock_schema_only[i] then
            del_keys[#del_keys+1] = lock_key
        end
    elseif type(remove) == 'string' then
        rcall('HDEL', page_key, remove)
    else
        local ids = {}
        for id, _ in pairs(remove) do ids[#ids+1] = id end
        if #ids == 1 then
            rcall('HDEL', page_key, ids[1])
        elseif #ids > 1 then
            rcall('HDEL', page_key, unpack(ids))
        end
    end
end
if #del_keys == 1 then
    rcall('DEL', del_keys[1])
elseif #del_keys > 1 then
    rcall('DEL', unpack(del_keys))
end
return 'ok'
