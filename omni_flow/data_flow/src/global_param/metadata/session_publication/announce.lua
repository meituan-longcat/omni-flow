-- Publish only the coherent document head and its native replica location.
-- Immutable object bytes are already owned locally and replicate separately.
for _,key in ipairs(KEYS) do
    local kind=redis.call('TYPE',key).ok
    if kind~='none' and kind~='string' then error('session announcement key type') end
end
local current=redis.call('GET',KEYS[1])
local revision=redis.call('GET',KEYS[2]) or '0'
local expected=false
if ARGV[1]=='1' then expected=ARGV[2] end
if current~=expected or revision~=ARGV[3] then
    return 'changed'
end
if redis.call('PTTL',KEYS[1])>=0 or redis.call('PTTL',KEYS[2])>=0 or redis.call('PTTL',KEYS[3])>=0 then error('expiring session metadata') end
redis.call('SET',KEYS[1],ARGV[4])
redis.call('SET',KEYS[2],ARGV[5])
redis.call('SET',KEYS[3],ARGV[6])
return 'ok'
