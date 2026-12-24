-- Resource-scoped waves with exact per-row ACKs. Native frames share immutable
-- provider fields; ledger generation fences and per-row receipts stay exact.
-- Optional leading catalog key (`native-v1c`/`native-v2c`) interns canonical
-- base64url replica IDs in `{prefix}:replicas` and stores compact 18-byte
-- `r_<16-hex>` hash fields inside every `:page:` hash.
local mode=ARGV[1]
local with_catalog=(mode=='native-v1c' or mode=='native-v2c')
local key_offset=with_catalog and 1 or 0
if with_catalog then
    if #KEYS<3 or (#KEYS-1)%2~=0 or (#KEYS-1)>512 then return redis.error_reply('directory batch bounds') end
    replica_catalog_key=KEYS[1]
else
    if #KEYS==0 or #KEYS%2~=0 or #KEYS>512 then return redis.error_reply('directory batch bounds') end
end
local count=(#KEYS-key_offset)/2
local typed=(mode=='native-v1' or mode=='native-v2' or with_catalog) and #ARGV~=count*3
local compact=typed and (mode=='native-v2' or mode=='native-v2c')
local stride=compact and 2 or 5
local header_count=typed and tonumber(ARGV[2]) or 0
if typed then
    if not header_count or header_count%1~=0 or header_count<1 or header_count>256
        or #ARGV~=2+header_count+count*stride then return redis.error_reply('directory native batch bounds') end
elseif #ARGV~=count*3 then return redis.error_reply('directory batch bounds') end
local uint=descriptor_uint
-- Slot indices usually differ on every row. Keep their exact canonical u32
-- spelling check local instead of inserting one-use entries into a cache.
local function slot_uint(value)
    return type(value)=='string' and (value=='0' or value:match('^[1-9][0-9]*$'))
        and (#value<10 or (#value==10 and value<='4294967295'))
end
local function newer(a,b) return #a>#b or (#a==#b and a>b) end
local headers={}
local function native_header(index)
    local header=headers[index]
    if not header then
        local value=cjson.decode(ARGV[2+index])
        if type(value)~='table' or type(value.id)~='string' or value.id=='__ledger' or not value.id:match('^[A-Za-z0-9_-]+$')
            or type(value.provider)~='string' or value.provider=='' or type(value.layout)~='string' or value.layout==''
            or not uint(value.epoch,'18446744073709551615') or value.state~='ready' then error('directory native header') end
        local fields=0;for _,_ in pairs(value) do fields=fields+1 end
        local short_id=value.short_id
        local expected_fields=(compact and 8 or 5)+(short_id~=nil and 1 or 0)
        if fields~=expected_fields then error('directory native header fields') end
        local generation,bytes,operation=value.generation,value.bytes,value.operation
        if compact then
            if not uint(generation,'18446744073709551615') or generation=='0'
                or not uint(bytes,'18446744073709551615') or bytes=='0'
                or (operation~='publish' and operation~='withdraw' and operation~='discard') then error('directory native geometry') end
            value.operation=nil
        end
        local use_compact
        local stored_id = value.id
        if with_catalog and short_id ~= nil then
            if not verify_and_register_catalog_short_id(short_id, value.id, value.provider, value.epoch, value.layout) then
                error('directory native short_id')
            end
            use_compact = true
            stored_id = short_id
        elseif short_id ~= nil then
            error('directory native short_id requires catalog')
        else
            use_compact = can_use_compact_stored(value.id, value.provider, value.epoch, value.layout)
        end
        local prefix
        if use_compact then
            prefix = compact and ('["'..generation..'","'..bytes..'"') or '['
        else
            prefix = cjson.encode(compact and {value.provider,value.epoch,value.layout,generation,bytes,value.state} or {value.provider,value.epoch,value.layout}):sub(1,-2)
        end
        header={id=value.id,stored_id=stored_id,epoch=value.epoch,use_compact=use_compact,prefix=prefix,
            generation=generation,bytes=bytes,operation=operation};headers[index]=header
    end
    return header
end
local function native_row(i)
    local a=2+header_count+(i-1)*stride
    local index=tonumber(ARGV[a+1])
    if not index or index%1~=0 or index<1 or index>header_count then error('directory native header index') end
    local header=native_header(index)
    if compact then
        local slot=ARGV[a+2]
        if not slot_uint(slot) then error('directory native geometry') end
        return header.id,header.stored_id,header.prefix..',"'..slot..'"]',header.operation,header.epoch,header.generation,slot
    end
    local generation,slot,bytes=ARGV[a+2],ARGV[a+3],ARGV[a+4]
    if not uint(generation,'18446744073709551615') or generation=='0'
        or not slot_uint(slot) or not uint(bytes,'18446744073709551615') or bytes=='0' then error('directory native geometry') end
    local encoded
    if header.use_compact then
        encoded='["'..generation..'","'..bytes..'","'..slot..'"]'
    else
        encoded=header.prefix..',"'..generation..'","'..bytes..'","ready","'..slot..'"]'
    end
    return header.id,header.stored_id,encoded,ARGV[a+5],header.epoch,generation,slot
end
-- In one atomic EVAL, no existing page or lease ledger proves that a fresh
-- native publish has no descriptor/revocation to look up. Duplicate rows still
-- re-read mutations made earlier in this wave. Legacy input keeps its checks.
local pristine=typed
if pristine then
    if compact then
        for index=1,header_count do
            local ok,header=pcall(native_header,index)
            if not ok or header.operation~='publish' then pristine=false;break end
        end
    else
        for i=1,count do if ARGV[2+header_count+(i-1)*5+5]~='publish' then pristine=false;break end end
    end
end
local all_publish=pristine
if not typed then
    all_publish=true
    for i=1,count do if ARGV[i*3]~='publish' then all_publish=false;break end end
end
if pristine then
    if key_offset==0 then
        pristine=redis.call('EXISTS',unpack(KEYS))==0
    else
        pristine=redis.call('EXISTS',unpack(KEYS,2))==0
    end
end
-- A read-only absence proof is valid for this entire publish-only EVAL:
-- publication writes page hashes, never lease ledgers. Verify key roles are
-- disjoint so even malformed/aliased input cannot invalidate that proof.
local unleased=false
local seen={}
if all_publish then
    local leases,disjoint={},true
    -- The same table becomes the original duplicate-row set below. False
    -- reserves a page key without pretending that a descriptor was written.
    for i=1,count do seen[KEYS[key_offset+i*2-1]]=false;leases[i]=KEYS[key_offset+i*2] end
    for _,key in ipairs(leases) do if seen[key]~=nil or (with_catalog and key==replica_catalog_key) then disjoint=false;break end end
    if with_catalog and seen[replica_catalog_key]~=nil then disjoint=false end
    if not disjoint then pristine=false
    else unleased=pristine or redis.call('EXISTS',unpack(leases))==0 end
end
local function apply(page,locks,id,stored_id,encoded,operation,epoch,generation,slot)
    local fresh=false
    if pristine then
        local ids=seen[page]
        if not ids then fresh=true;seen[page]=stored_id
        elseif type(ids)=='string' then
            fresh=ids~=stored_id
            if fresh then seen[page]={[ids]=true,[stored_id]=true} end
        else fresh=not ids[stored_id];ids[stored_id]=true end
    end
    -- This invocation proved every target absent and this exact page/provider
    -- has not been written earlier in the wave. Keep the same ledger and row
    -- writes without constructing a revocation field that cannot be consumed.
    if fresh then
        redis.call('HSET',page,'__ledger','0',stored_id,encoded)
        return 'ok'
    end
    local old,materialized,old_field
    if stored_id~=id then
        local values=redis.call('HMGET',page,stored_id,id,'__ledger')
        if values[1] then old,old_field=values[1],stored_id
        elseif values[2] then old,old_field=values[2],id end
        materialized=values[3]
    else
        local values=redis.call('HMGET',page,id,'__ledger')
        old,old_field,materialized=values[1],id,values[2]
    end
    if materialized and materialized~='0' and materialized~='1' then error('invalid lease ledger materialization') end
    if not materialized and redis.call('HLEN',page)~=0 then error('missing lease ledger materialization') end
    if materialized=='1' and (unleased or redis.call('HGET',locks,'__schema')~='1') then error('missing/corrupt descriptor lease ledger') end
    if materialized=='0' and not unleased and redis.call('HLEN',locks)~=0 then error('unexpected materialized lease ledger') end
    if not typed then
        local incoming=cjson.decode(encoded)
        local n=0;for _,_ in pairs(incoming) do n=n+1 end
        if n~=8 or incoming.id~=id or id=='__ledger' then error('directory descriptor identity/fields') end
        encoded=encode_descriptor(incoming,true)
        epoch,generation,slot=incoming.epoch,incoming.generation,incoming.slot
    end
    local empty_ledger=unleased or materialized=='0'
    local field,floor
    if not empty_ledger or operation=='discard' then
        field='revoked:'..id..':'..slot
        if not empty_ledger then floor=redis.call('HGET',locks,field) end
    end
    if floor and (not floor:match('^[1-9][0-9]*$')) then error('invalid revoked generation') end
    if operation=='withdraw' or operation=='discard' then
        if old then
            local prior,expected=stored_fields(cjson.decode(old),old_field),stored_fields(cjson.decode(encoded),stored_id)
            local same=true
            for k=1,7 do if expected[k]~=prior[k] then same=false end end
            if same then remove_page_descriptor(page,old_field) end
        end
        if operation=='discard' then
            redis.call('HSETNX',locks,'__schema','1')
            redis.call('HSET',locks,field,(floor and newer(floor,generation)) and floor or generation)
            if redis.call('HLEN',page)>0 then redis.call('HSET',page,'__ledger','1') end
        else
            prune_empty_locks(page,locks)
        end
    else
        if floor and not newer(generation,floor) then return 'superseded' end
        if old then
            local prior=stored_fields(cjson.decode(old),old_field)
            if newer(prior[2],epoch) or (prior[2]==epoch and newer(prior[4],generation)) then return 'superseded' end
            if old_field~=stored_id then redis.call('HDEL',page,old_field) end
        end
        if not materialized then
            local schema=not unleased and redis.call('HGET',locks,'__schema')
            if schema and schema~='1' then error('corrupt descriptor lease ledger') end
            if not schema and not unleased and redis.call('HLEN',locks)~=0 then error('missing descriptor lease ledger schema') end
            redis.call('HSET',page,'__ledger',schema and '1' or '0',stored_id,encoded)
        else redis.call('HSET',page,stored_id,encoded) end
    end
    return 'ok'
end
local function apply_row(i)
    local pk,lk=KEYS[key_offset+i*2-1],KEYS[key_offset+i*2]
    if typed then return apply(pk,lk,native_row(i)) end
    local a=(i-1)*3
    return apply(pk,lk,ARGV[a+1],ARGV[a+1],ARGV[a+2],ARGV[a+3])
end
local replies={}
if pristine and compact then
    -- All headers and target absence were proved above in this same EVAL.
    -- A page's first row needs only its index/slot checks and the original
    -- write. Keep Redis command errors as row receipts, without a Lua pcall
    -- and generic row/apply dispatch for every fresh native entry.
    local base=2+header_count
    for i=1,count do
        local index=tonumber(ARGV[base+i*2-1])
        local header=index and index%1==0 and headers[index]
        local slot=ARGV[base+i*2]
        local page=KEYS[key_offset+i*2-1]
        if not header then replies[i]=redis.error_reply('directory native header index')
        elseif not slot_uint(slot) then replies[i]=redis.error_reply('directory native geometry')
        elseif not seen[page] then
            seen[page]=header.stored_id
            local result=redis.pcall('HSET',page,'__ledger','0',header.stored_id,header.prefix..',"'..slot..'"]')
            replies[i]=type(result)=='table' and result.err and result or 'ok'
        else
            -- Duplicate pages/providers observe mutations from earlier rows.
            local ok,result=pcall(apply_row,i)
            if ok then replies[i]=result else replies[i]=redis.error_reply(result) end
        end
    end
else
    for i=1,count do
        local ok,result=pcall(apply_row,i)
        if ok then replies[i]=result else replies[i]=redis.error_reply(result) end
    end
end
return replies
