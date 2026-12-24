-- Redis hash fields already own descriptor IDs. Persist only the seven
-- remaining fields; public wire descriptors are materialized at read boundaries.
-- Only immutable spelling proofs, bounded to this atomic invocation. No
-- descriptor, generation floor, lease value or liveness verdict is cached.
local _type,_sbyte,_sfind,_rcall=type,string.byte,string.find,redis.call
local descriptor_numbers={['18446744073709551615']={values={},count=0},['4294967295']={values={},count=0}}
local function descriptor_uint(value,maximum)
    if _type(value)~='string' then return false end
    local cache=descriptor_numbers[maximum]
    if cache.values[value] then return true end
    local len=#value
    local max_len=#maximum
    if len==0 or len>max_len then return false end
    local b1=_sbyte(value,1)
    local valid
    if len==1 then
        valid=b1>=48 and b1<=57
    else
        valid=b1>=49 and b1<=57 and not _sfind(value,'%D',2) and (len<max_len or value<=maximum)
    end
    if valid and cache.count<256 then cache.values[value]=true;cache.count=cache.count+1 end
    return valid
end
local function descriptor_array(fields)
    if _type(fields)~='table' or (#fields~=3 and #fields~=4 and #fields~=7) then error('invalid stored descriptor shape') end
    return fields
end
-- Decode a canonical base64url(JSON(ReplicaKey)) descriptor ID in pure Lua so
-- compact 3/4-element stored values (`[gen,bytes,slot]` / `[gen,bytes,state,slot]`)
-- never need to duplicate `provider`, `epoch`, `layout` that are already owned
-- by the Redis hash field `id`! Bounded per-EVAL cache avoids repeating base64
-- decode across 27+ aligned layer pages sharing the same replica ID.
local b64_dec_table = nil
local function b64url_decode(str)
    if not b64_dec_table then
        b64_dec_table = {}
        local alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
        for i = 1, 64 do b64_dec_table[_sbyte(alpha, i)] = i - 1 end
    end
    local len = #str
    if len == 0 or (len % 4) == 1 then return nil end
    local out = {}
    local i = 1
    local schar = string.char
    local floor = math.floor
    while i <= len do
        local c1 = b64_dec_table[_sbyte(str, i)]
        local c2 = b64_dec_table[_sbyte(str, i + 1)]
        if not c1 or not c2 then return nil end
        local rem = len - i + 1
        if rem >= 4 then
            local c3 = b64_dec_table[_sbyte(str, i + 2)]
            local c4 = b64_dec_table[_sbyte(str, i + 3)]
            if not c3 or not c4 then return nil end
            local n = c1 * 262144 + c2 * 4096 + c3 * 64 + c4
            local b1 = floor(n / 65536)
            local b2 = floor((n % 65536) / 256)
            local b3 = n % 256
            out[#out + 1] = schar(b1, b2, b3)
            i = i + 4
        elseif rem == 3 then
            local c3 = b64_dec_table[_sbyte(str, i + 2)]
            if not c3 then return nil end
            local n = c1 * 4096 + c2 * 64 + c3
            if (n % 4) ~= 0 then return nil end
            local b1 = floor(n / 1024)
            local b2 = floor((n % 1024) / 4)
            out[#out + 1] = schar(b1, b2)
            i = i + 3
        else
            local n = c1 * 64 + c2
            if (n % 16) ~= 0 then return nil end
            out[#out + 1] = schar(floor(n / 16))
            i = i + 2
        end
    end
    return table.concat(out)
end
local decoded_replica_ids, decoded_replica_id_count = {}, 0
local replica_catalog_key = nil
local replica_short_id_cache = {}
local function is_short_replica_id(id)
    return _type(id) == 'string' and #id == 18 and string.sub(id, 1, 2) == 'r_' and not _sfind(id, '[^0-9a-f]', 3)
end
local function lookup_short_replica_id(id)
    if not replica_catalog_key or is_short_replica_id(id) then return nil end
    local key = replica_catalog_key .. '\0' .. id
    local cached = replica_short_id_cache[key]
    if cached ~= nil then return cached ~= false and cached or nil end
    local sid = _rcall('HGET', replica_catalog_key, 'f:' .. id)
    replica_short_id_cache[key] = sid or false
    return sid or nil
end
local function replica_identity_from_id(id)
    local cached = decoded_replica_ids[id]
    if cached ~= nil then
        if cached == false then return nil end
        return cached[1], cached[2], cached[3]
    end
    if replica_catalog_key then
        local sid = lookup_short_replica_id(id)
        if sid then
            local ver = _rcall('HGET', replica_catalog_key, 'v:' .. sid)
            if _type(ver) == 'string' and #ver > 0 then
                local p, e, l = string.match(ver, '^([^%z]+)%z([^%z]+)%z(.+)$')
                if p and e and l then
                    local entry = {p, e, l}
                    if decoded_replica_id_count < 256 then
                        decoded_replica_ids[id] = entry
                        decoded_replica_id_count = decoded_replica_id_count + 1
                    end
                    return p, e, l
                end
            end
        end
    end
    local raw = b64url_decode(id)
    if not raw then
        if decoded_replica_id_count < 256 then decoded_replica_ids[id] = false; decoded_replica_id_count = decoded_replica_id_count + 1 end
        return nil
    end
    local ok, key = pcall(cjson.decode, raw)
    if not ok or _type(key) ~= 'table' or _type(key.location) ~= 'table' or _type(key.layout) ~= 'string' or #key.layout == 0 then
        if decoded_replica_id_count < 256 then decoded_replica_ids[id] = false; decoded_replica_id_count = decoded_replica_id_count + 1 end
        return nil
    end
    local provider = key.location.endpoint
    local epoch_raw = string.match(raw, '"epoch"%s*:%s*([0-9]+)')
    if _type(provider) ~= 'string' or #provider == 0 or not epoch_raw or not descriptor_uint(epoch_raw, '18446744073709551615') then
        if decoded_replica_id_count < 256 then decoded_replica_ids[id] = false; decoded_replica_id_count = decoded_replica_id_count + 1 end
        return nil
    end
    local entry = {provider, epoch_raw, key.layout}
    if decoded_replica_id_count < 256 then decoded_replica_ids[id] = entry; decoded_replica_id_count = decoded_replica_id_count + 1 end
    return provider, epoch_raw, key.layout
end
local function can_use_compact_stored(id, provider, epoch, layout)
    local p, e, l = replica_identity_from_id(id)
    return p == provider and e == epoch and l == layout
end
local catalog_short_to_full, catalog_short_to_full_count = {}, 0
local function resolve_catalog_id(stored_id)
    if not is_short_replica_id(stored_id) then return stored_id end
    local cached = catalog_short_to_full[stored_id]
    if cached ~= nil then
        if cached == false then return nil end
        return cached
    end
    if not replica_catalog_key then return nil end
    local full = _rcall('HGET', replica_catalog_key, stored_id)
    if _type(full) ~= 'string' or #full == 0 then
        if catalog_short_to_full_count < 256 then
            catalog_short_to_full[stored_id] = false
            catalog_short_to_full_count = catalog_short_to_full_count + 1
        end
        return nil
    end
    if catalog_short_to_full_count < 256 then
        catalog_short_to_full[stored_id] = full
        catalog_short_to_full_count = catalog_short_to_full_count + 1
    end
    return full
end
local function register_catalog_short_id(short_id, full_id)
    if not replica_catalog_key or not is_short_replica_id(short_id) then return end
    local cached = catalog_short_to_full[short_id]
    if cached == full_id then return end
    local existing = _rcall('HGET', replica_catalog_key, short_id)
    if existing then
        if existing ~= full_id then error('replica catalog short_id collision') end
    else
        _rcall('HSET', replica_catalog_key, short_id, full_id, 'f:' .. full_id, short_id)
    end
    if catalog_short_to_full_count < 256 then
        catalog_short_to_full[short_id] = full_id
        catalog_short_to_full_count = catalog_short_to_full_count + 1
    end
end
-- Fast steady-state path for interned catalog headers: verify `(short_id, full_id,
-- provider, epoch, layout)` via a single Redis HMGET against `{prefix}:replicas`
-- once registered, avoiding repeated pure-Lua base64url + cjson decoding on every
-- 256-row flush wave while keeping exact identity verification.
local catalog_verified, catalog_verified_count = {}, 0
local function verify_and_register_catalog_short_id(short_id, full_id, provider, epoch, layout)
    if not replica_catalog_key or not is_short_replica_id(short_id) then return false end
    local ver = provider .. '\0' .. epoch .. '\0' .. layout
    local cached = catalog_verified[short_id]
    if cached ~= nil then
        return cached[1] == full_id and cached[2] == ver
    end
    local vkey = 'v:' .. short_id
    local existing = _rcall('HMGET', replica_catalog_key, short_id, vkey)
    local existing_full, existing_ver = existing[1], existing[2]
    if existing_full then
        if existing_full ~= full_id then error('replica catalog short_id collision') end
        if existing_ver then
            if existing_ver ~= ver then return false end
        else
            if not can_use_compact_stored(full_id, provider, epoch, layout) then return false end
            _rcall('HSET', replica_catalog_key, vkey, ver)
        end
    else
        if not can_use_compact_stored(full_id, provider, epoch, layout) then return false end
        _rcall('HSET', replica_catalog_key, short_id, full_id, 'f:' .. full_id, short_id, vkey, ver)
    end
    if catalog_verified_count < 256 then
        catalog_verified[short_id] = {full_id, ver}
        catalog_verified_count = catalog_verified_count + 1
    end
    if catalog_short_to_full_count < 256 then
        catalog_short_to_full[short_id] = full_id
        catalog_short_to_full_count = catalog_short_to_full_count + 1
    end
    return true
end
local function normalize_stored_fields(fields, id)
    descriptor_array(fields)
    if #fields == 7 then return fields end
    local full_id = resolve_catalog_id(id)
    if not full_id then error('invalid compact stored descriptor identity') end
    local provider, epoch, layout = replica_identity_from_id(full_id)
    if not provider then error('invalid compact stored descriptor identity') end
    if #fields == 3 then
        return {provider, epoch, layout, fields[1], fields[2], 'ready', fields[3]}
    end
    return {provider, epoch, layout, fields[1], fields[2], fields[3], fields[4]}
end
local function stored_fields(fields,id)
    fields = normalize_stored_fields(fields, id)
    if _type(id)~='string' or #id==0 then error('invalid stored descriptor identity') end
    -- Inputs are cjson-decoded JSON arrays (null is a non-string sentinel),
    -- or the encoder's fixed seven-element list. JSON objects have string
    -- keys and fail the length check; mixed Lua tables are not a wire type.
    for index=1,7 do
        if _type(fields[index])~='string' or #fields[index]==0 then error('invalid stored descriptor field') end
    end
    if not descriptor_uint(fields[2],'18446744073709551615') or not descriptor_uint(fields[4],'18446744073709551615') or fields[4]=='0'
        or not descriptor_uint(fields[5],'18446744073709551615') or fields[5]=='0' or not descriptor_uint(fields[7],'4294967295') then
        error('invalid stored descriptor geometry')
    end
    return fields
end
-- Strict callers immediately run their original complete row/equality
-- validator; do not repeat numeric validation while materializing its view.
local function descriptor_from_fields(fields,id)
    fields = normalize_stored_fields(fields, id)
    return {id=id,provider=fields[1],epoch=fields[2],layout=fields[3],generation=fields[4],
        bytes=fields[5],state=fields[6],slot=fields[7]}
end
-- Callers validate their full public descriptor before encoding. State is
-- retained so advisory discovery can still filter non-ready evidence.
local function encode_descriptor(value,validate)
    local full={value.provider,value.epoch,value.layout,value.generation,value.bytes,value.state,value.slot}
    if validate then stored_fields(full,value.id) end
    if can_use_compact_stored(value.id, value.provider, value.epoch, value.layout) then
        if value.state == 'ready' then
            return cjson.encode({value.generation, value.bytes, value.slot})
        end
        return cjson.encode({value.generation, value.bytes, value.state, value.slot})
    end
    return cjson.encode(full)
end

-- The page hash owns the materialization proof: 0 means no lease ledger has
-- ever existed; 1 requires its original schema ledger. This is not readiness
-- or a lease. Creating the first real lease atomically changes 0 to 1.
local function descriptor_page_rows(raw)
    local length=#raw
    if length>8194 then error('descriptor page bound') end
    if length==4 then
        if raw[1]=='__ledger' then
            local marker=raw[2]
            if marker~='0' and marker~='1' then error('invalid lease ledger materialization') end
            raw[1],raw[2],raw[3],raw[4]=raw[3],raw[4],nil,nil
            return raw,marker
        elseif raw[3]=='__ledger' then
            local marker=raw[4]
            if marker~='0' and marker~='1' then error('invalid lease ledger materialization') end
            raw[3],raw[4]=nil,nil
            return raw,marker
        end
        error('missing lease ledger materialization')
    end
    local marker,write=false,1
    for i=1,length,2 do
        if raw[i]=='__ledger' then
            if raw[i+1]~='0' and raw[i+1]~='1' then error('invalid lease ledger materialization') end
            marker=raw[i+1]
        else
            if write~=i then raw[write]=raw[i];raw[write+1]=raw[i+1] end
            write=write+2
        end
    end
    if length>0 and not marker then error('missing lease ledger materialization') end
    for i=write,length do raw[i]=nil end
    return raw,marker
end
local function remove_page_descriptor(page,id)
    local removed=_rcall('HDEL',page,id)
    if removed~=0 and _rcall('HLEN',page)==1 then _rcall('HDEL',page,'__ledger') end
    return removed
end
local function prune_empty_locks(page,locks)
    local plen=_rcall('HLEN',page)
    if (plen==0 or (plen==1 and _rcall('HGET',page,'__ledger')=='1'))
        and _rcall('HLEN',locks)==1 and _rcall('HGET',locks,'__schema')=='1' then
        _rcall('DEL',locks)
        if plen==1 then _rcall('DEL',page) end
    end
end

-- Shared LEB128 unsigned varint codec + packed binary replica list helpers for
-- bucketed aligned-group directory (`{prefix}:gb:<bucket_hex>`). Preserves full
-- u64 precision for generations and u32 precision for group indices and slots.
-- Grouped into one table (`_gb`) to preserve Lua 5.1's 200-local budget inside
-- `joint_session_script`.
local _gb = {}
function _gb.encode_uvarint(decimal_str)
    if #decimal_str <= 15 then
        local value = tonumber(decimal_str)
        local out = {}
        while value >= 128 do
            out[#out + 1] = string.char((value % 128) + 128)
            value = math.floor(value / 128)
        end
        out[#out + 1] = string.char(value)
        return table.concat(out)
    end
    local digits = {}
    for i = 1, #decimal_str do
        digits[i] = _sbyte(decimal_str, i) - 48
    end
    local out = {}
    while #digits > 0 do
        local rem = 0
        local next_digits = {}
        for i = 1, #digits do
            local cur = rem * 10 + digits[i]
            local q = math.floor(cur / 128)
            rem = cur % 128
            if #next_digits > 0 or q > 0 then
                next_digits[#next_digits + 1] = q
            end
        end
        out[#out + 1] = string.char(#next_digits > 0 and (rem + 128) or rem)
        digits = next_digits
    end
    return table.concat(out)
end

function _gb.decode_uvarint(buf, pos)
    local byte = _sbyte(buf, pos)
    if not byte then return nil, pos end
    if byte < 128 then return tostring(byte), pos + 1 end
    local val = 0
    local mul = 1
    local start = pos
    for _ = 0, 6 do
        byte = _sbyte(buf, pos)
        if not byte then return nil, pos end
        pos = pos + 1
        val = val + (byte % 128) * mul
        if byte < 128 then
            return string.format('%.0f', val), pos
        end
        mul = mul * 128
    end
    local chunks = {}
    pos = start
    while true do
        byte = _sbyte(buf, pos)
        if not byte then return nil, pos end
        pos = pos + 1
        chunks[#chunks + 1] = byte % 128
        if byte < 128 then break end
        if #chunks >= 10 then return nil, pos end
    end
    local base = 10000000
    local limbs = {0}
    for i = #chunks, 1, -1 do
        local carry = chunks[i]
        for j = 1, #limbs do
            local v = limbs[j] * 128 + carry
            limbs[j] = v % base
            carry = math.floor(v / base)
        end
        if carry > 0 then
            limbs[#limbs + 1] = carry
        end
    end
    local parts = { tostring(limbs[#limbs]) }
    for j = #limbs - 1, 1, -1 do
        parts[#parts + 1] = string.format('%07d', limbs[j])
    end
    return table.concat(parts), pos
end

function _gb.b64url_encode(raw)
    local alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'
    local out = {}
    local len = #raw
    local i = 1
    local floor = math.floor
    local ssub = string.sub
    while i <= len do
        local b1 = _sbyte(raw, i)
        local b2 = i + 1 <= len and _sbyte(raw, i + 1) or 0
        local b3 = i + 2 <= len and _sbyte(raw, i + 2) or 0
        local n = b1 * 65536 + b2 * 256 + b3
        local c1 = floor(n / 262144) % 64 + 1
        local c2 = floor(n / 4096) % 64 + 1
        local c3 = floor(n / 64) % 64 + 1
        local c4 = n % 64 + 1
        if i + 2 <= len then
            out[#out + 1] = ssub(alpha, c1, c1) .. ssub(alpha, c2, c2) .. ssub(alpha, c3, c3) .. ssub(alpha, c4, c4)
        elseif i + 1 <= len then
            out[#out + 1] = ssub(alpha, c1, c1) .. ssub(alpha, c2, c2) .. ssub(alpha, c3, c3)
        else
            out[#out + 1] = ssub(alpha, c1, c1) .. ssub(alpha, c2, c2)
        end
        i = i + 3
    end
    return table.concat(out)
end

-- Encode decimal u64 string into an 8-byte big-endian binary string without
-- losing precision above 2^53 (for `strict.lua` / bucket field lookup).
function _gb.decimal_u64_to_be8(decimal_str)
    if #decimal_str <= 15 then
        local value = tonumber(decimal_str)
        local bytes = {}
        for i = 8, 1, -1 do
            bytes[i] = value % 256
            value = math.floor(value / 256)
        end
        return string.char(bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8])
    end
    local digits = {}
    for i = 1, #decimal_str do
        digits[i] = _sbyte(decimal_str, i) - 48
    end
    local bytes = {}
    for i = 8, 1, -1 do
        local rem = 0
        local next_digits = {}
        for j = 1, #digits do
            local cur = rem * 10 + digits[j]
            local q = math.floor(cur / 256)
            rem = cur % 256
            if #next_digits > 0 or q > 0 then
                next_digits[#next_digits + 1] = q
            end
        end
        bytes[i] = rem
        digits = next_digits
    end
    return string.char(bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8])
end

function _gb.be8_mod_pow2(be8, bucket_count)
    local low = _sbyte(be8, 6) * 65536 + _sbyte(be8, 7) * 256 + _sbyte(be8, 8)
    return low % bucket_count
end

-- Decode a `{prefix}:rgroups` entry supporting both legacy v1 (`m = [[comp, full_id, bytes]]`)
-- and compact v2 (`v = 2, s = storage_json, b = optional_shared_bytes, m = [[comp, pool, opt_bytes]]`).
function _gb.expand_rgroup_spec(wire)
    if _type(wire) ~= 'table' or _type(wire.p) ~= 'string' or _type(wire.e) ~= 'string'
        or _type(wire.l) ~= 'string' or _type(wire.m) ~= 'table' then
        return nil
    end
    local by_comp = {}
    if wire.v == 2 and _type(wire.s) == 'string' then
        local ep_json = cjson.encode(wire.p)
        local lay_json = cjson.encode(wire.l)
        local shared_bytes = _type(wire.b) == 'string' and wire.b or nil
        for _, member in ipairs(wire.m) do
            if _type(member) == 'table' and _type(member[1]) == 'string' and _type(member[2]) == 'string' then
                local b = _type(member[3]) == 'string' and member[3] or shared_bytes
                if b then
                    local raw_rk = '{"location":{"endpoint":' .. ep_json
                        .. ',"epoch":' .. wire.e
                        .. ',"pool":' .. cjson.encode(member[2])
                        .. ',"storage":' .. wire.s
                        .. '},"layout":' .. lay_json .. '}'
                    by_comp[member[1]] = { _gb.b64url_encode(raw_rk), b }
                end
            end
        end
    else
        for _, member in ipairs(wire.m) do
            if _type(member) == 'table' and _type(member[1]) == 'string'
                and _type(member[2]) == 'string' and _type(member[3]) == 'string' then
                by_comp[member[1]] = { member[2], member[3] }
            end
        end
    end
    return { p = wire.p, e = wire.e, l = wire.l, by_comp = by_comp }
end

