local op,input=ARGV[1],cjson.decode(ARGV[2])
local time=redis.call('TIME');local now=tonumber(time[1])*1000+math.floor(tonumber(time[2])/1000)
for _,key in ipairs(KEYS) do if redis.call('PTTL',key)>=0 then error('expiring registry authority') end end
local function row(raw)
    local r=cjson.decode(raw)
    if type(r.epoch)~='string' or not r.epoch:match('^%d+$') or (#r.epoch>1 and r.epoch:sub(1,1)=='0')
        or #r.epoch>20 or (#r.epoch==20 and r.epoch>'18446744073709551615')
        or type(r.expires)~='number' or r.expires<0 or r.expires%1~=0 or r.expires>9007199254740991
        or type(r.retired)~='boolean' then error('corrupt MM registry') end
    return r
end
local function newer(a,b) return #a>#b or (#a==#b and a>b) end
-- One-time MM backing startup barrier. Compute liveness and group restart
-- belong to the launcher; peer loss never shuts down local MM resources.
if op=='management_layout' then
    local raw=redis.call('HGET',KEYS[2],input.id)
    if not raw then error('management deployment is not registered') end
    local record=cjson.decode(raw)
    if record.phase~='active' then error('management startup is incomplete') end
    local descriptor=cjson.decode(record.layouts)[input.layout_id]
    if not descriptor then error('complete management layout is not registered') end
    return descriptor
end
if op=='management_ready' or op=='management_observe' then
    if type(input.id)~='string' or #input.id~=64 or input.id:find('[^0-9a-f]') then error('management identity') end
    local raw=redis.call('HGET',KEYS[2],input.id)
    local record=raw and cjson.decode(raw) or nil
    if not record then
        if op~='management_ready' then error('management deployment is not registered') end
        if redis.call('HLEN',KEYS[2])>=4096 then error('management deployment bound') end
        record={roster=input.roster,layouts=input.layouts,phase='collecting',registrations={}}
    end
    if input.roster~=record.roster then error('management roster is immutable') end
    if type(input.layouts)~='string' or input.layouts~=record.layouts then error('management layouts are immutable') end
    if record.phase~='collecting' and record.phase~='active' then error('invalid management startup phase') end
    local roster=cjson.decode(record.roster)
    if #roster<1 or #roster>256 then error('management roster bound') end
    if op=='management_ready' then
        local found=false
        for _,member in ipairs(roster) do
            if member.endpoint==input.endpoint and member.epoch==input.epoch then found=true end
        end
        if not found then error('management caller is not in immutable roster') end
        local live=redis.call('HGET',KEYS[1],input.endpoint)
        local value=live and row(live) or nil
        if not value or value.retired or value.expires<=now or value.epoch~=input.epoch then error('management caller is not live') end
        if type(input.proof)~='string' or #input.proof~=64 or input.proof:find('[^0-9a-f]') then error('management registration proof') end
        local previous=record.registrations[input.endpoint]
        if previous and previous~=input.proof then error('management registration lifetime changed') end
        -- Master membership is already in the immutable roster. Keep only one
        -- endpoint -> original registration proof map, without a second ACK map.
        record.registrations[input.endpoint]=input.proof
    end
    local registered=0
    for _,member in ipairs(roster) do if record.registrations[member.endpoint] then registered=registered+1 end end
    if registered==#roster then record.phase='active' end
    if op=='management_ready' then redis.call('HSET',KEYS[2],input.id,cjson.encode(record)) end
    return cjson.encode({phase=record.phase,expected_members=#roster,registered_members=registered})
end
if op=='management_retire' then
    if type(input.id)~='string' or #input.id~=64 or input.id:find('[^0-9a-f]') then error('management identity') end
    local raw=redis.call('HGET',KEYS[2],input.id)
    if not raw then return cjson.encode({retired=false}) end
    local record=cjson.decode(raw)
    local roster=cjson.decode(record.roster)
    local found=false
    for _,member in ipairs(roster) do
        if member.endpoint==input.endpoint and member.epoch==input.epoch then found=true end
    end
    if not found then error('management caller is not in immutable roster') end
    local live=redis.call('HGET',KEYS[1],input.endpoint)
    local value=live and row(live) or nil
    if not value or value.retired or value.expires<=now or value.epoch~=input.epoch then error('management caller is not live') end
    redis.call('HDEL',KEYS[2],input.id)
    return cjson.encode({retired=true})
end
if op=='epochs' then
    if type(input.endpoints)~='table' or #input.endpoints<1 or #input.endpoints>256 then error('MM epoch query bound') end
    local output={}
    for _,endpoint in ipairs(input.endpoints) do
        if type(endpoint)~='string' or #endpoint<1 or #endpoint>256 then error('MM endpoint identity') end
        local raw=redis.call('HGET',KEYS[1],endpoint)
        local value=cjson.null
        if raw then local r=row(raw);if not r.retired and r.expires>now then value=r.epoch end end
        output[#output+1]=value
    end
    return cjson.encode(output)
end
if op=='live_endpoints' then
    local entries=redis.call('HGETALL',KEYS[1])
    if #entries>131072 then error('MM registry capacity') end
    local output={}
    for i=1,#entries,2 do
        local endpoint,raw=entries[i],entries[i+1]
        local r=row(raw)
        if not r.retired and r.expires>now then
            output[#output+1]=endpoint
        end
    end
    if #output==0 then return '[]' end
    table.sort(output)
    return cjson.encode(output)
end
if op=='heartbeat' then
    local old=redis.call('HGET',KEYS[1],input.endpoint)
    if old then
        local r=row(old)
        if r.epoch==input.epoch and r.retired then error('retired MM epoch') end
        if r.epoch~=input.epoch and (r.expires>now or not newer(input.epoch,r.epoch)) then error('MM epoch rollback/live replacement') end
        if r.epoch~=input.epoch and not r.retired then error('retire previous MM index before replacement') end
    elseif redis.call('HLEN',KEYS[1])>=65536 then error('MM registry capacity') end
    if input.validate_only then return '{}' end
    redis.call('HSET',KEYS[1],input.endpoint,cjson.encode({epoch=input.epoch,expires=now+input.ttl,retired=false}))
    return '{}'
end
local function retire_service(key, subscribers)
    local service=redis.call('HGET',key,'current')
    if service then redis.call('HSET',key,'state','retired','retired:'..service,'1') end
    local members=redis.call('HGETALL',subscribers)
    for i=1,#members,2 do if members[i+1]=='primary' then redis.call('HSET',subscribers,members[i],'subscribed') end end
end
local function service_live(key, subscribers)
    if not key or redis.call('HGET',key,'state')~='active' then return false end
    local master=redis.call('HGET',key,'master')
    local member=master and cjson.decode(master)
    local raw=member and redis.call('HGET',KEYS[1],member.endpoint)
    if not raw then retire_service(key,subscribers);return false end
    local r=row(raw)
    if r.retired or r.expires<=now or r.epoch~=tostring(member.epoch) or redis.call('HGET',subscribers,master)~='primary' then
        retire_service(key,subscribers);return false
    end
    return true
end
if op=='subscribe' or op=='unsubscribe' or op=='claim_primary' or op=='retire_service' then
    local identity=cjson.encode({KEYS[2],input.member})
    if op=='subscribe' or op=='claim_primary' then
        local raw=redis.call('HGET',KEYS[1],input.endpoint)
        if not raw then error('subscriber MM missing') end
        local r=row(raw)
        if r.epoch~=input.epoch or r.retired or r.expires<=now then error('subscriber MM is not live') end
        if redis.call('SCARD',KEYS[3])>=4096 and redis.call('SISMEMBER',KEYS[3],identity)==0 then error('subscriber index capacity') end
        if redis.call('HLEN',KEYS[2])>=4096 and not redis.call('HGET',KEYS[2],input.member) then error('session subscriber capacity') end
        if op=='claim_primary' then
            local service=input.service_id
            if type(service)~='string' or #service<1 or #service>4096 then error('service identity') end
            if redis.call('HGET',KEYS[4],'retired:'..service) then error('retired service cannot rejoin') end
            local current=redis.call('HGET',KEYS[4],'current')
            if current~=service then
                if redis.call('HLEN',KEYS[4])>=4096 then error('session service history capacity') end
                retire_service(KEYS[4],KEYS[2])
                redis.call('HSET',KEYS[4],'current',service,'master',input.member,'state','active')
            elseif not service_live(KEYS[4],KEYS[2]) then error('service master is not live') end
            -- Members of this service instance may span PP and TP machines.
            redis.call('HSET',KEYS[2],input.member,'primary')
        else redis.call('HSETNX',KEYS[2],input.member,'subscribed') end
        redis.call('SADD',KEYS[3],identity)
    elseif op=='retire_service' then
        if redis.call('HGET',KEYS[4],'current')~=input.service_id or redis.call('HGET',KEYS[4],'master')~=input.member then
            error('only current service master may retire the group')
        end
        retire_service(KEYS[4],KEYS[2])
    else
        if redis.call('HGET',KEYS[4],'master')==input.member then retire_service(KEYS[4],KEYS[2]) end
        redis.call('HDEL',KEYS[2],input.member);redis.call('SREM',KEYS[3],identity)
    end
    return '{}'
end
if op=='service' then
    local current=redis.call('HGET',KEYS[3],'current')
    if not current then return 'null' end
    service_live(KEYS[3],KEYS[2])
    return cjson.encode({service_id=current,state=redis.call('HGET',KEYS[3],'state'),master=cjson.decode(redis.call('HGET',KEYS[3],'master'))})
end
if op=='query' or op=='primary' or op=='primaries' or op=='routing' then
    if (op=='primaries' or op=='routing') and redis.call('HGET',KEYS[3],'current') then service_live(KEYS[3],KEYS[2]) end
    local members=redis.call('HGETALL',KEYS[2]);if #members>8192 then error('subscriber bound') end
    local output={}
    for i=1,#members,2 do
        if members[i+1]~='subscribed' and members[i+1]~='primary' then error('corrupt subscriber') end
        local member=cjson.decode(members[i]);local raw=redis.call('HGET',KEYS[1],member.endpoint)
        if raw then local r=row(raw);if r.epoch==tostring(member.epoch) and not r.retired and r.expires>now then
            if op=='primary' and members[i+1]=='primary' then return cjson.encode(members[i]) end
            if (op~='primaries' and op~='routing') or members[i+1]=='primary' then output[#output+1]=members[i] end
        end end
    end
    if op=='primary' then return 'null' end
    if op=='routing' then
        local current=redis.call('HGET',KEYS[3],'current')
        local service=cjson.null
        if current then service={service_id=current,state=redis.call('HGET',KEYS[3],'state'),master=cjson.decode(redis.call('HGET',KEYS[3],'master'))} end
        local hosts={}
        for _,member in ipairs(output) do hosts[#hosts+1]=cjson.decode(member) end
        local encoded_hosts=(#hosts==0) and '[]' or cjson.encode(hosts)
        return '{"service":'..cjson.encode(service)..',"hosts":'..encoded_hosts..'}'
    end
    if #output==0 then return '[]' end
    return cjson.encode(output)
end
if op=='prune_retired_service' then
    if redis.call('EXISTS', KEYS[3])==0 then return '{"removed":0}' end
    local state = redis.call('HGET', KEYS[3], 'state')
    if state=='active' then
        local master = redis.call('HGET', KEYS[3], 'master')
        local member = master and cjson.decode(master) or nil
        local raw = member and redis.call('HGET', KEYS[1], member.endpoint) or nil
        local grace = tonumber(input.grace) or 0
        if raw then
            local r = row(raw)
            if not r.retired and r.epoch==tostring(member.epoch) and r.expires+grace>now then
                if redis.call('HGET', KEYS[2], master)=='primary' then
                    return '{"removed":0}'
                end
            end
        end
        retire_service(KEYS[3], KEYS[2])
    end
    if redis.call('HLEN', KEYS[2])>0 then return '{"removed":0}' end
    redis.call('DEL', KEYS[3])
    return '{"removed":1}'
end
if op~='cleanup' then error('unknown registry operation') end
local raw=redis.call('HGET',KEYS[1],input.endpoint)
if raw~=input.raw then return '{}' end
local r=row(raw)
if not r.retired and r.expires+input.grace>now then return '{}' end
local entries=redis.call('SMEMBERS',KEYS[2]);if #entries>4096 then error('MM index bound') end
local validated={}
for _,entry in ipairs(entries) do
    local pair=cjson.decode(entry);local member=cjson.decode(pair[2])
    local prefix=KEYS[1]:sub(1,-4)..':subscribers:'
    if type(pair[1])~='string' or pair[1]:sub(1,#prefix)~=prefix then error('subscriber outside MM namespace') end
    if member.endpoint~=input.endpoint or tostring(member.epoch)~=r.epoch then error('MM index ownership') end
    if redis.call('PTTL',pair[1])>=0 then error('expiring subscriber index') end
    local value=redis.call('HGET',pair[1],pair[2]);if value and value~='subscribed' and value~='primary' then error('corrupt indexed subscriber') end
    validated[#validated+1]=pair
end
for _,pair in ipairs(validated) do redis.call('HDEL',pair[1],pair[2]) end
redis.call('DEL',KEYS[2])
redis.call('HSET',KEYS[1],input.endpoint,cjson.encode({epoch=r.epoch,expires=0,retired=true}))
return cjson.encode({retired=r.retired and 0 or 1,subscriptions=#validated})
