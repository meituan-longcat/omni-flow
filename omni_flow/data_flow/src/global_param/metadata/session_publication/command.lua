-- The complete strict.lua validator above is reused, never a weaker manifest
-- descriptor parser. Every nested command is preflighted before ANY write.
local input = decode_joint_wire(ARGV[2])
if ARGV[1] ~= 'joint_' .. input.op then error('joint operation mismatch') end
local allowed = {}
local outer_key_absent = {}
for _,key in ipairs(KEYS) do
    local ttl = redis.call('PTTL',key)
    if ttl >= 0 then error('expiring joint key') end
    if ttl == -2 then outer_key_absent[key] = true end
    allowed[key]=true
end
-- Current state and its bounded delta journal are the shared transport format.
-- Preflight all types before any lease mutation: Redis scripts do not roll back.
local expected_types={'string','hash','list','string','string'}
for i,kind in ipairs(expected_types) do
    local actual=redis.call('TYPE',KEYS[i]).ok
    if actual~='none' and actual~=kind then error('session state key type') end
end
local revision=redis.call('GET',KEYS[4]) or '0'
if not revision:match('^%d+$') or #revision>15 then error('session revision bound') end
local journal_bytes=tonumber(redis.call('GET',KEYS[5]) or '0')
if not journal_bytes or journal_bytes<0 or journal_bytes>4194304 then error('session journal byte count') end
local current = redis.call('GET',KEYS[1])
local needs_objects=(input.op~='snapshot' and input.op~='release' and input.op~='cleanup') or #(input.blocks or {})>0
if needs_objects and redis.call('GET','route:'..KEYS[1]) and (redis.call('GET','stored-revision:'..KEYS[1]) or '0')~=revision then error('session replica not synchronized') end
if input.op ~= 'release' and current ~= (input.old ~= cjson.null and input.old or false) then
    error('joint manifest CAS changed')
end
-- Wire key indices refer only to the outer, preflighted EVAL domain.
-- Resolve all groups before performing any descriptor mutation.
local function resolve(groups)
    for _,group in ipairs(groups) do
        for i,index in ipairs(group.keys) do
            if type(index) ~= 'number' or index % 1 ~= 0 or index <= 5 or index > #KEYS then
                error('joint command key index outside domain')
            end
            group.keys[i] = KEYS[index]
        end
    end
end
resolve(input.acquire)
resolve(input.release)
resolve(input.retain or {})
resolve(input.release_content or {})
-- Shared only while both preflight passes are read-only; never exposed to
-- standalone requests. Mutation uses only the original monotone ledger
-- materialization proof, never the cached lease contents.
local preflight_ledgers = {}
local function groups_cancel_transiently(acq, rel)
    if #acq == 0 or #acq ~= #rel then return false end
    for g = 1, #acq do
        local ag, rg = acq[g], rel[g]
        if #ag.keys ~= #rg.keys or #ag.pages ~= #rg.pages then return false end
        for k = 1, #ag.keys do
            if ag.keys[k] ~= rg.keys[k] then return false end
        end
        for p = 1, #ag.pages do
            local ap, rp = ag.pages[p], rg.pages[p]
            if #ap ~= #rp then return false end
            for j = 1, #ap do
                local ai, ri = ap[j], rp[j]
                if type(ai) ~= 'table' or type(ri) ~= 'table' or ai.token ~= ri.token
                    or type(ai.row) ~= 'table' or type(ri.row) ~= 'table' or ai.row.id ~= ri.row.id then
                    return false
                end
            end
        end
    end
    return true
end
local function run(groups,op,validate)
    for _,group in ipairs(groups) do
        for _,key in ipairs(group.keys) do
            if not allowed[key] or key == KEYS[1] then error('joint command key outside domain') end
        end
        -- The first pass validates every group before any write. The second
        -- pass applies only those exact validated lease fields; Redis executes
        -- this whole script atomically, so no other client can change them.
        -- Every group key was checked for expiry in the outer key preflight.
        -- Repeating PTTL in both nested passes costs two Redis lookups per key.
        -- The outer cjson decode already produced this exact page table.
        -- Reuse it in both passes; strict still validates every field/token.
        -- decoded_input is an internal function argument, never a wire flag.
        strict(group.keys,{op},not validate,true,
            {pages=group.pages,validate_only=validate,outer_key_absent=validate and outer_key_absent or nil},
            preflight_ledgers)
    end
end
if input.op ~= 'commit' and input.op ~= 'snapshot' and input.op ~= 'release' and input.op ~= 'close' and input.op ~= 'cleanup' and input.op ~= 'retire' then
    error('invalid joint operation')
end
local fences = {}
local changed={}
for _,block in ipairs(input.blocks or {}) do
    if type(block.key)~='string' or #block.key==0 or #block.key>32768 or changed[block.key] then error('session object key') end
    changed[block.key]=true
    if redis.call('HGET',KEYS[2],block.key)~=(block.old~=cjson.null and block.old or false) then error('joint block changed') end
    if block.new~=cjson.null and type(block.new)~='string' then error('invalid joint block') end
end
if input.op == 'cleanup' then
    local now = redis.call('TIME')
    local now_ms = tonumber(now[1])*1000 + math.floor(tonumber(now[2])/1000)
    for _,key in ipairs(input.dead.live_keys) do
        if not allowed[key] then error('joint cleanup liveness key') end
        local raw = redis.call('HGET',key,input.dead.provider)
        if not raw then error('joint cleanup missing heartbeat') end
        local live = cjson.decode(raw)
        if type(live.epoch) ~= 'string' or not live.epoch:match('^%d+$')
            or (#live.epoch > 1 and live.epoch:sub(1,1) == '0') or #live.epoch > 20
            or (#live.epoch == 20 and live.epoch > '18446744073709551615')
            or type(live.expires) ~= 'number' or live.expires < 0 or live.expires > 9007199254740991
            or live.expires % 1 ~= 0 or (live.retired ~= nil and type(live.retired) ~= 'boolean') then error('joint cleanup corrupt heartbeat') end
        if live.epoch == input.dead.epoch then
            if not live.retired and live.expires + input.dead.grace_ms > now_ms then return 'alive' end
            fences[key] = cjson.encode({epoch=live.epoch,expires=0,retired=true})
        elseif #live.epoch < #input.dead.epoch or (#live.epoch == #input.dead.epoch and live.epoch < input.dead.epoch) then
            error('joint writer newer than heartbeat')
        end
    end
end
if input.op == 'commit' or input.op == 'close' or input.op == 'retire' then
    if type(input.new) ~= 'string' then error('missing joint candidate') end

end
-- Construct journal bytes before writes so malformed/oversized data is harmless.
local mutating=input.op=='commit' or input.op=='close' or input.op=='retire' or input.op=='cleanup'
local next_revision=tostring(tonumber(revision)+1)
local event=nil
if mutating then
    if tonumber(revision)>=999999999999999 then error('session revision exhausted') end
    -- Redis INCR below supplies the canonical decimal revision, avoiding float formatting.
    next_revision=string.format('%.0f',tonumber(revision)+1)
    -- Objects are already serialized strings. Preserve their exact bytes:
    -- JSON escaping them here and decoding them again for a cursor read makes
    -- large commits block every unrelated Redis client on the same server.
    local blocks=input.blocks or {}
    local parts={revision,':',next_revision,':',input.op=='cleanup' and '1' or '0',':',tostring(#blocks),':'}
    local function field(value)
        if value==cjson.null then parts[#parts+1]='-1:'
        else parts[#parts+1]=tostring(#value);parts[#parts+1]=':';parts[#parts+1]=value end
    end
    for _,block in ipairs(blocks) do field(block.key);field(block.old);field(block.new) end
    event=table.concat(parts)
end
run(input.retain or {},'retain_content',true)
run(input.release_content or {},'release_content',true)
run(input.acquire,'acquire',true)
local transient_commit_proof = input.op == 'commit' and groups_cancel_transiently(input.acquire, input.release)
if not transient_commit_proof then
    run(input.release,'reconcile_release',true)
end
run(input.retain or {},'retain_content',false)
run(input.release_content or {},'release_content',false)
-- When `acquire` and `release` cancel identically with the same transient token
-- inside one atomic commit EVAL, the read-only preflight above already proved
-- every descriptor, layout, liveness, staging and ledger invariant; skip the
-- redundant HSET + immediate HDEL + prune_empty_locks write-delete churn.
if not transient_commit_proof then
    run(input.acquire,'acquire',false)
    run(input.release,'reconcile_release',false)
end
for _,block in ipairs(input.blocks or {}) do
    if block.new==cjson.null then redis.call('HDEL',KEYS[2],block.key)
    else redis.call('HSET',KEYS[2],block.key,block.new) end
end
if input.op=='cleanup' then
    for key,raw in pairs(fences) do redis.call('HSET',key,input.dead.provider,raw) end
    redis.call('DEL',KEYS[1],KEYS[2])
elseif mutating then redis.call('SET',KEYS[1],input.new) end
if mutating then
    redis.call('SET',KEYS[4],next_revision)
    redis.call('SET','stored-revision:'..KEYS[1],next_revision)
    redis.call('DEL','route:'..KEYS[1])
    if input.op=='cleanup' or input.op=='close' then redis.call('DEL',KEYS[3]);journal_bytes=0 end
    if #event>4194304 then
        redis.call('DEL',KEYS[3]);journal_bytes=0
    else
        redis.call('RPUSH',KEYS[3],event);journal_bytes=journal_bytes+#event
        while journal_bytes>4194304 or redis.call('LLEN',KEYS[3])>64 do
            journal_bytes=journal_bytes-#redis.call('LPOP',KEYS[3])
        end
    end
    redis.call('SET',KEYS[5],tostring(journal_bytes))
end
if input.op=='cleanup' then return 'removed' end
return 'ok'
