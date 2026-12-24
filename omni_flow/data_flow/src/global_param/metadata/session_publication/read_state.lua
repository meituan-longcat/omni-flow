-- Return one coherent current state, or the contiguous deltas since a replica.
for _,key in ipairs(KEYS) do
    if redis.call('PTTL',key)>=0 then error('expiring session metadata') end
end
local head=redis.call('GET',KEYS[1])
local revision=redis.call('GET',KEYS[4]) or '0'
local route=redis.call('GET',KEYS[6])
local stored=redis.call('GET',KEYS[7]) or '0'
-- A confirmed immutable local image needs neither object-table replication
-- nor another peer round trip. The reader also checks the returned head.
if ARGV[1]==revision then return {head,revision,'same',{}} end
if route and stored~=revision then return {head,revision,'owner',{route}} end
if ARGV[1]~='' then
    local cursor=ARGV[1]
    local deltas={}
    -- Each mutation advances one revision and appends one event. Fetch only
    -- the requested suffix, not the complete retained journal on every read.
    -- A trimmed/oversized-event gap fails coverage and reloads current state.
    local distance=tonumber(revision)-tonumber(cursor)
    if distance>0 and distance<=64 then
        for _,raw in ipairs(redis.call('LRANGE',KEYS[3],-distance,-1)) do
            -- Only the revision prefix is needed to select a contiguous suffix.
            -- Object bytes are decoded by the native replica, not by Redis.
            local before,after=raw:match('^(%d+):(%d+):')
            if before==cursor then table.insert(deltas,raw);cursor=after end
        end
    end
    if cursor==revision then return {head,revision,'delta',deltas} end
end
return {head,revision,'full',redis.call('HGETALL',KEYS[2])}
