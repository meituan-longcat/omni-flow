-- Ordered, replayable replica update. A late owner cannot overwrite a newer
-- replica. This never changes the authoritative document head or its routing.
if redis.call('GET',KEYS[5])~=ARGV[4] then
    -- A timed-out announcement may still arrive. Absence is not proof that
    -- its image can be released; only an equal/newer head fences that CAS.
    if tonumber(redis.call('GET',KEYS[6]) or '0')<tonumber(ARGV[3]) then return 'pending' end
    return 'superseded'
end
-- Private transport prefix followed by the unchanged persistent journal.
-- Decode and validate everything before performing any mutation.
local raw=ARGV[1]
if #raw>67108864 or string.sub(raw,1,2)~='R1' then error('replica wire version/bound') end
local offset=3
local function atom()
    local sep=string.find(raw,':',offset,true)
    if not sep then error('replica wire atom') end
    local value=string.sub(raw,offset,sep-1);offset=sep+1;return value
end
local function field()
    local size=atom()
    if size=='-1' then return cjson.null end
    if #size<1 or #size>8 or not size:match('^%d+$') or (#size>1 and size:sub(1,1)=='0') then error('replica wire length') end
    local last=offset+tonumber(size)-1
    if last>#raw then error('replica wire truncated') end
    local value=string.sub(raw,offset,last);offset=last+1;return value
end
if atom()~=ARGV[2] or atom()~=ARGV[3] or atom()~='0' then error('replica wire revision') end
local count=atom()
if #count<1 or #count>8 or not count:match('^%d+$') or (#count>1 and count:sub(1,1)=='0') or tonumber(count)>#raw-offset+1 then error('replica wire count') end
local input={blocks={}}
for i=1,tonumber(count) do
    local key=field()
    if key==cjson.null or key=='' then error('replica wire key') end
    input.blocks[i]={key=key,old=field(),new=field()}
end
if offset~=#raw+1 then error('replica wire trailing bytes') end
local event=string.sub(raw,3)
local revision=redis.call('GET',KEYS[4]) or '0'
local incoming=tonumber(ARGV[3])
if tonumber(revision)>=incoming then return 'ok' end
if revision~=ARGV[2] then return 'changed' end
local kinds={'hash','list','string','string'}
for i,kind in ipairs(kinds) do
    local actual=redis.call('TYPE',KEYS[i]).ok
    if actual~='none' and actual~=kind then error('session replica key type') end
    if redis.call('PTTL',KEYS[i])>=0 then error('expiring session replica') end
end
local journal_bytes=tonumber(redis.call('GET',KEYS[3]) or '0')
if not journal_bytes or journal_bytes<0 or journal_bytes>4194304 then error('session journal bytes') end
local changed={}
for _,block in ipairs(input.blocks) do
    if changed[block.key] then error('duplicate replica object') end
    changed[block.key]=true
    if redis.call('HGET',KEYS[1],block.key)~=(block.old~=cjson.null and block.old or false) then error('session replica object changed') end
end
for _,block in ipairs(input.blocks) do
    if block.new==cjson.null then redis.call('HDEL',KEYS[1],block.key)
    else redis.call('HSET',KEYS[1],block.key,block.new) end
end
redis.call('SET',KEYS[4],ARGV[3])
if #event>4194304 then redis.call('DEL',KEYS[2]);journal_bytes=0
else
    redis.call('RPUSH',KEYS[2],event);journal_bytes=journal_bytes+#event
    while journal_bytes>4194304 or redis.call('LLEN',KEYS[2])>64 do journal_bytes=journal_bytes-#redis.call('LPOP',KEYS[2]) end
end
redis.call('SET',KEYS[3],tostring(journal_bytes))
return 'ok'
