-- Dead-provider cleanup for `{prefix}:gpage:<page_id>` and bucketed
-- `{prefix}:gb:<bucket_hex>` keys.
-- Validates provider epoch/expiry against `{prefix}:live` using Redis TIME,
-- retires expired providers, and removes dead group entries atomically.
if #KEYS < 3 or #KEYS > 66 or (#ARGV ~= 1 and #ARGV ~= 2) then
    return redis.error_reply('group cleanup bounds')
end
local grace_ms = tonumber(ARGV[1])
if not grace_ms or grace_ms < 1 or grace_ms > 600000 then
    return redis.error_reply('group cleanup grace bounds')
end
local is_bucket = (ARGV[2] == 'bucket')
if ARGV[2] ~= nil and not is_bucket then
    return redis.error_reply('group cleanup mode')
end
local live_key = KEYS[1]
local rgroups_key = KEYS[2]
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local function newer(a, b) return #a > #b or (#a == #b and a > b) end

local group_meta = {}
local gidx_to_gid = {}
local live_cache = {}
local removed = 0
local fenced_map = {}

local function get_group_provider_epoch(gid)
    local cached = group_meta[gid]
    if cached ~= nil then
        if cached == false then return nil, nil end
        return cached[1], cached[2]
    end
    local raw = redis.call('HGET', rgroups_key, gid)
    if type(raw) ~= 'string' or #raw == 0 then
        group_meta[gid] = false
        return nil, nil
    end
    local ok, spec = pcall(cjson.decode, raw)
    if not ok or type(spec) ~= 'table' or type(spec.p) ~= 'string' or type(spec.e) ~= 'string' then
        group_meta[gid] = false
        return nil, nil
    end
    group_meta[gid] = {spec.p, spec.e}
    return spec.p, spec.e
end

local function get_gidx_provider_epoch(gidx)
    local gid = gidx_to_gid[gidx]
    if gid == nil then
        local raw = redis.call('HGET', rgroups_key, 'ig:' .. gidx)
        gid = (type(raw) == 'string' and #raw > 0) and raw or false
        gidx_to_gid[gidx] = gid
    end
    if not gid then return nil, nil end
    return get_group_provider_epoch(gid)
end

local function get_live(provider)
    local cached = live_cache[provider]
    if cached ~= nil then
        if cached == false then return nil end
        return cached
    end
    local raw = redis.call('HGET', live_key, provider)
    if type(raw) ~= 'string' then
        live_cache[provider] = false
        return nil
    end
    local ok, rec = pcall(cjson.decode, raw)
    if not ok or type(rec) ~= 'table' or type(rec.epoch) ~= 'string' or type(rec.expires) ~= 'number' then
        live_cache[provider] = false
        return nil
    end
    live_cache[provider] = rec
    return rec
end

local function is_dead_provider(provider, epoch)
    if not provider or not epoch then return false end
    local rec = get_live(provider)
    if not rec then return false end
    if newer(epoch, rec.epoch) then return false end
    local superseded = (epoch ~= rec.epoch)
    local expired = (rec.retired == true) or (rec.expires + grace_ms <= now_ms)
    if superseded or expired then
        if not superseded and rec.retired ~= true then
            fenced_map[provider] = cjson.encode({epoch = rec.epoch, expires = 0, retired = true})
        end
        return true
    end
    return false
end

local function chunked_hset(key, pairs_list)
    local total = #pairs_list
    local step = 1000
    for s = 1, total, step do
        local e = s + step - 1
        if e > total then e = total end
        redis.call('HSET', key, unpack(pairs_list, s, e))
    end
end

local function chunked_hdel(key, fields)
    local total = #fields
    local step = 1000
    local deleted = 0
    for s = 1, total, step do
        local e = s + step - 1
        if e > total then e = total end
        deleted = deleted + redis.call('HDEL', key, unpack(fields, s, e))
    end
    return deleted
end

if is_bucket then
    for i = 3, #KEYS do
        local bkey = KEYS[i]
        local rows = redis.call('HGETALL', bkey)
        local to_del = {}
        local to_set = {}
        for j = 1, #rows, 2 do
            local pid_be8 = rows[j]
            local packed = rows[j + 1]
            local len = #packed
            local pos = 1
            local kept = {}
            local dropped = 0
            local corrupt = false
            while pos <= len do
                local start_pos = pos
                local gidx, p1 = _gb.decode_uvarint(packed, pos)
                local _, p2 = _gb.decode_uvarint(packed, p1)
                local _, p3 = _gb.decode_uvarint(packed, p2)
                if not gidx or not p2 or not p3 then
                    corrupt = true
                    break
                end
                local provider, epoch = get_gidx_provider_epoch(gidx)
                if is_dead_provider(provider, epoch) then
                    dropped = dropped + 1
                else
                    kept[#kept + 1] = string.sub(packed, start_pos, p3 - 1)
                end
                pos = p3
            end
            if not corrupt and dropped > 0 then
                removed = removed + dropped
                if #kept == 0 then
                    to_del[#to_del + 1] = pid_be8
                else
                    to_set[#to_set + 1] = pid_be8
                    to_set[#to_set + 1] = table.concat(kept)
                end
            end
        end
        if #to_set > 0 then
            chunked_hset(bkey, to_set)
        end
        if #to_del > 0 then
            chunked_hdel(bkey, to_del)
            if redis.call('HLEN', bkey) == 0 then
                redis.call('DEL', bkey)
            end
        end
    end
else
for i = 3, #KEYS do
    local gkey = KEYS[i]
    local rows = redis.call('HGETALL', gkey)
    local to_del = {}
    for j = 1, #rows, 2 do
        local gid = rows[j]
        local provider, epoch = get_group_provider_epoch(gid)
        if is_dead_provider(provider, epoch) then
            to_del[#to_del + 1] = gid
        end
    end
    if #to_del > 0 then
        removed = removed + chunked_hdel(gkey, to_del)
        if redis.call('HLEN', gkey) == 0 then
            redis.call('DEL', gkey)
        end
    end
end
end
local fenced = 0
for provider, payload in pairs(fenced_map) do
    redis.call('HSET', live_key, provider, payload)
    fenced = fenced + 1
end
return cjson.encode({removed = removed, readers = 0, fenced = fenced})
