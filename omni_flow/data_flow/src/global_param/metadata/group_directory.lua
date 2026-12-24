-- Aligned-group logical-page directory writer: collapses N same-slot components
-- of a logical page into either:
--   - Legacy per-page mode (`group-v1` / `group-v2`): ONE `{prefix}:gpage:<page_id>`
--     Hash key with `g_<16-hex>` -> `["gen","slot"]` entries.
--   - Bucketed compact mode (`gbucket-v1` / `gbucket-v2`): `{prefix}:gb:<bucket_hex>`
--     listpack Hash keys storing `be8(page_id)` -> packed LEB128 `[gidx, gen, slot]*`,
--     cutting per-page Redis memory ~8x-10x by amortizing top-level key overhead.
-- Immutable group templates live once per physical pool-group in `{prefix}:rgroups`.
local mode = ARGV[1]
local bucketed = (mode == 'gbucket-v1' or mode == 'gbucket-v2')
local compact = (mode == 'group-v2' or mode == 'gbucket-v2')
if mode ~= 'group-v1' and mode ~= 'group-v2' and not bucketed then
    return redis.error_reply('group directory mode')
end
if #KEYS < 2 or #KEYS > 257 then
    return redis.error_reply('group directory key bounds')
end
local rgroups_key = KEYS[1]
local header_count = tonumber(ARGV[2])
local count
local row_arg_base
local stride
if bucketed then
    count = tonumber(ARGV[3])
    stride = compact and 4 or 6
    row_arg_base = 3 + header_count
    if not header_count or header_count % 1 ~= 0 or header_count < 1 or header_count > 256
        or not count or count % 1 ~= 0 or count < 1 or count > 256
        or #ARGV ~= row_arg_base + count * stride then
        return redis.error_reply('group directory arg bounds')
    end
else
    count = #KEYS - 1
    stride = compact and 2 or 4
    row_arg_base = 2 + header_count
    if not header_count or header_count % 1 ~= 0 or header_count < 1 or header_count > 256
        or #ARGV ~= row_arg_base + count * stride then
        return redis.error_reply('group directory arg bounds')
    end
end
local function is_group_id(id)
    return type(id) == 'string' and #id == 18 and string.sub(id, 1, 2) == 'g_' and not string.find(id, '[^0-9a-f]', 3)
end
local function slot_uint(value)
    return type(value) == 'string' and (value == '0' or value:match('^[1-9][0-9]*$'))
        and (#value < 10 or (#value == 10 and value <= '4294967295'))
end
local function newer(a, b) return #a > #b or (#a == #b and a > b) end
local function format_oom_error(err)
    if type(err) == 'table' and type(err.err) == 'string' then
        if err.err:find('maxmemory', 1, true) or err.err:find('OOM', 1, true) then
            return redis.error_reply('OOM_ROLLED_BACK: ' .. err.err)
        end
    end
    return err
end
local headers = {}
local added_rgroups = {}
local allocated_seq = false
local added_buckets_meta = false
local function rollback_rgroups()
    for idx = #added_rgroups, 1, -1 do
        redis.call('HDEL', rgroups_key, added_rgroups[idx])
    end
    if added_buckets_meta then
        redis.call('HDEL', rgroups_key, '__buckets')
    end
    if allocated_seq and redis.call('HLEN', rgroups_key) == 1 and redis.call('HEXISTS', rgroups_key, '__seq') == 1 then
        redis.call('DEL', rgroups_key)
    end
end
local header_arg_base = bucketed and 3 or 2
for idx = 1, header_count do
    local val = cjson.decode(ARGV[header_arg_base + idx])
    if type(val) ~= 'table' or not is_group_id(val.gid)
        or not descriptor_uint(val.epoch, '18446744073709551615') then
        rollback_rgroups()
        return redis.error_reply('group directory header')
    end
    if bucketed and val.buckets ~= nil then
        local b = tonumber(val.buckets)
        if not b or b % 1 ~= 0 or b < 1 or b > 16777216 then
            rollback_rgroups()
            return redis.error_reply('group directory bucket count')
        end
        local existing_b = redis.call('HGET', rgroups_key, '__buckets')
        if existing_b then
            if tonumber(existing_b) ~= b then
                rollback_rgroups()
                return redis.error_reply('group directory bucket count mismatch')
            end
        else
            local r = redis.pcall('HSET', rgroups_key, '__buckets', tostring(b))
            if type(r) == 'table' and r.err then
                rollback_rgroups()
                return format_oom_error(r)
            end
            added_buckets_meta = true
        end
    end
    local existing = redis.call('HGET', rgroups_key, val.gid)
    if existing then
        if val.spec ~= nil and existing ~= val.spec then
            rollback_rgroups()
            return redis.error_reply('group catalog gid collision')
        end
    else
        if type(val.spec) ~= 'string' or #val.spec == 0 then
            rollback_rgroups()
            return redis.error_reply('group directory missing spec')
        end
        local r = redis.pcall('HSET', rgroups_key, val.gid, val.spec)
        if type(r) == 'table' and r.err then
            rollback_rgroups()
            return format_oom_error(r)
        end
        added_rgroups[#added_rgroups + 1] = val.gid
    end
    if bucketed then
        local idx_field = 'gi:' .. val.gid
        local gidx = redis.call('HGET', rgroups_key, idx_field)
        if not gidx then
            local seq = redis.pcall('HINCRBY', rgroups_key, '__seq', 1)
            if type(seq) == 'table' and seq.err then
                rollback_rgroups()
                return format_oom_error(seq)
            end
            allocated_seq = true
            gidx = tostring(seq)
            local rev_field = 'ig:' .. gidx
            local r = redis.pcall('HSET', rgroups_key, idx_field, gidx, rev_field, val.gid)
            if type(r) == 'table' and r.err then
                rollback_rgroups()
                return format_oom_error(r)
            end
            added_rgroups[#added_rgroups + 1] = idx_field
            added_rgroups[#added_rgroups + 1] = rev_field
        end
        val.gidx = gidx
        val.gidx_bytes = _gb.encode_uvarint(gidx)
    end
    if compact then
        if not descriptor_uint(val.generation, '18446744073709551615') or val.generation == '0'
            or (val.operation ~= 'publish' and val.operation ~= 'withdraw') then
            rollback_rgroups()
            return redis.error_reply('group directory compact geometry')
        end
        if bucketed then
            val.gen_bytes = _gb.encode_uvarint(val.generation)
        end
    end
    headers[idx] = val
end

if bucketed then
    local function upsert_or_remove_packed(old_val, target_gidx, gidx_bytes, gen_str, gen_bytes, slot_str, op)
        local entry_bytes = gidx_bytes .. gen_bytes .. _gb.encode_uvarint(slot_str)
        if not old_val or #old_val == 0 then
            if op == 'withdraw' then
                return nil, 'ok', false
            end
            return entry_bytes, 'ok', true
        end
        local len = #old_val
        local pos = 1
        local out = {}
        local found = false
        while pos <= len do
            local start_pos = pos
            local cur_gidx, p1 = _gb.decode_uvarint(old_val, pos)
            local cur_gen, p2 = _gb.decode_uvarint(old_val, p1)
            local cur_slot, p3 = _gb.decode_uvarint(old_val, p2)
            if not cur_gidx or not cur_gen or not cur_slot then
                return nil, 'corrupt', false
            end
            if cur_gidx == target_gidx then
                found = true
                if op == 'withdraw' then
                    if cur_gen ~= gen_str or cur_slot ~= slot_str then
                        return old_val, 'ok', false
                    end
                else
                    if newer(cur_gen, gen_str) then
                        return old_val, 'superseded', false
                    end
                    out[#out + 1] = entry_bytes
                end
            else
                out[#out + 1] = string.sub(old_val, start_pos, p3 - 1)
            end
            pos = p3
        end
        if not found then
            if op == 'withdraw' then
                return old_val, 'ok', false
            end
            out[#out + 1] = entry_bytes
        end
        if #out == 0 then
            return nil, 'ok', true
        end
        return table.concat(out), 'ok', true
    end

    local replies = {}
    local bucket_key_limit = #KEYS - 1
    for i = 1, count do
        local a = row_arg_base + (i - 1) * stride
        local kidx = tonumber(ARGV[a + 1])
        local pid_be8 = ARGV[a + 2]
        local hidx = tonumber(ARGV[a + 3])
        local header = hidx and hidx % 1 == 0 and headers[hidx]
        if not kidx or kidx % 1 ~= 0 or kidx < 1 or kidx > bucket_key_limit
            or type(pid_be8) ~= 'string' or #pid_be8 ~= 8 then
            replies[i] = redis.error_reply('group directory bucket key')
        elseif not header then
            replies[i] = redis.error_reply('group directory header index')
        else
            local gen, gen_bytes, slot, op
            if compact then
                gen, gen_bytes, slot, op = header.generation, header.gen_bytes, ARGV[a + 4], header.operation
            else
                gen, slot, op = ARGV[a + 4], ARGV[a + 5], ARGV[a + 6]
            end
            if not descriptor_uint(gen, '18446744073709551615') or gen == '0'
                or not slot_uint(slot)
                or (op ~= 'publish' and op ~= 'withdraw') then
                replies[i] = redis.error_reply('group directory row geometry')
            else
                if not gen_bytes then gen_bytes = _gb.encode_uvarint(gen) end
                local bkey = KEYS[1 + kidx]
                local old_val = redis.call('HGET', bkey, pid_be8)
                local new_val, status, changed = upsert_or_remove_packed(
                    old_val, header.gidx, header.gidx_bytes, gen, gen_bytes, slot, op
                )
                if status == 'corrupt' then
                    replies[i] = redis.error_reply('corrupt bucketed group entry')
                elseif not changed then
                    replies[i] = status
                elseif new_val == nil then
                    redis.call('HDEL', bkey, pid_be8)
                    if redis.call('HLEN', bkey) == 0 then
                        redis.call('DEL', bkey)
                    end
                    replies[i] = 'ok'
                else
                    local r = redis.pcall('HSET', bkey, pid_be8, new_val)
                    replies[i] = type(r) == 'table' and r.err and format_oom_error(r) or 'ok'
                end
            end
        end
    end
    return replies
end

local function parse_gen_slot(raw)
    if type(raw) ~= 'string' then return nil, nil end
    local gen, slot = string.match(raw, '^%["([0-9]+)","([0-9]+)"%]$')
    return gen, slot
end

local replies = {}
local base = row_arg_base
for i = 1, count do
    local gkey = KEYS[1 + i]
    local a = base + (i - 1) * stride
    local hidx = tonumber(ARGV[a + 1])
    local header = hidx and hidx % 1 == 0 and headers[hidx]
    if not header then
        replies[i] = redis.error_reply('group directory header index')
    else
        local gen, slot, op
        if compact then
            gen, slot, op = header.generation, ARGV[a + 2], header.operation
        else
            gen, slot, op = ARGV[a + 2], ARGV[a + 3], ARGV[a + 4]
        end
        if not descriptor_uint(gen, '18446744073709551615') or gen == '0'
            or not slot_uint(slot)
            or (op ~= 'publish' and op ~= 'withdraw') then
            replies[i] = redis.error_reply('group directory row geometry')
        else
            local gid = header.gid
            local encoded = '["' .. gen .. '","' .. slot .. '"]'
            local old = redis.call('HGET', gkey, gid)
            if op == 'withdraw' then
                if old and old == encoded then
                    redis.call('HDEL', gkey, gid)
                    if redis.call('HLEN', gkey) == 0 then
                        redis.call('DEL', gkey)
                    end
                end
                replies[i] = 'ok'
            else
                if old then
                    local old_gen = parse_gen_slot(old)
                    if old_gen and newer(old_gen, gen) then
                        replies[i] = 'superseded'
                    else
                        local r = redis.pcall('HSET', gkey, gid, encoded)
                        replies[i] = type(r) == 'table' and r.err and format_oom_error(r) or 'ok'
                    end
                else
                    local r = redis.pcall('HSET', gkey, gid, encoded)
                    replies[i] = type(r) == 'table' and r.err and format_oom_error(r) or 'ok'
                end
            end
        end
    end
end
return replies
