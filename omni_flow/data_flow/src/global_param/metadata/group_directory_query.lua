-- Bulk query over logical-page aligned group keys `{prefix}:gpage:<page_id>`.
-- One HGETALL per unique logical page returns all aligned-group replicas across
-- every TP/PP/DP/cold-tier producer in a single round trip (27x-120x fewer keys).
-- Mode `gquery-v2`: `KEYS[1]` is `{prefix}:replicas`, `KEYS[2..]` are `:gpage:*`.
-- Returns `{legacy_catalog_exists (0|1), page1_hgetall, page2_hgetall, ...}` so
-- callers skip legacy per-component `:page:` fallback on unpublished boundary
-- pages when the resource has zero legacy `:page:` entries.
-- Mode `gbucket-q1`: `KEYS[1]` is `{prefix}:replicas`, `KEYS[2..]` are unique
-- `{prefix}:gb:<bucket_hex>` keys; `ARGV[2..]` are `(kidx, pid_be8)` pairs.
-- Returns `{legacy_catalog_exists (0|1), raw_packed_1_or_empty, ...}`.
local mode = ARGV[1]
if mode == 'gbucket-q1' then
    if #KEYS < 2 or #KEYS > 513 or (#ARGV - 1) % 2 ~= 0 or #ARGV < 3 or #ARGV > 1025 then
        return redis.error_reply('group query bounds')
    end
    local has_legacy = redis.call('EXISTS', KEYS[1])
    local out = { has_legacy }
    local key_limit = #KEYS - 1
    local out_idx = 2
    for i = 2, #ARGV, 2 do
        local kidx = tonumber(ARGV[i])
        local pid_be8 = ARGV[i + 1]
        if not kidx or kidx % 1 ~= 0 or kidx < 1 or kidx > key_limit
            or type(pid_be8) ~= 'string' or #pid_be8 ~= 8 then
            return redis.error_reply('group bucket query arg')
        end
        local raw = redis.call('HGET', KEYS[1 + kidx], pid_be8)
        out[out_idx] = raw or ''
        out_idx = out_idx + 1
    end
    return out
end
if #ARGV ~= 1 or (mode ~= 'gquery-v1' and mode ~= 'gquery-v2') then
    return redis.error_reply('group query bounds')
end
if mode == 'gquery-v2' then
    if #KEYS < 2 or #KEYS > 513 then
        return redis.error_reply('group query bounds')
    end
    local has_legacy = redis.call('EXISTS', KEYS[1])
    local out = { has_legacy }
    for i = 2, #KEYS do
        out[i] = redis.call('HGETALL', KEYS[i])
    end
    return out
end
if #KEYS < 1 or #KEYS > 512 then
    return redis.error_reply('group query bounds')
end
local out = {}
for i = 1, #KEYS do
    out[i] = redis.call('HGETALL', KEYS[i])
end
return out
