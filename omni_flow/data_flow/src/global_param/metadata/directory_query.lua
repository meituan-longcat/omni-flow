-- Relaxed discovery is advisory; staging stays invisible until promotion.
-- Bulk mode shares dispatch, with at most one legacy page's descriptor work.
-- Dense provider sets return nil and reuse the original per-page pipeline.
local with_catalog = (#ARGV==1 and ARGV[1]=='batch-v2')
local key_offset = with_catalog and 1 or 0
if with_catalog then
    if #KEYS<3 or (#KEYS-1)%2~=0 or (#KEYS-1)>512 then return redis.error_reply('directory query bounds') end
    replica_catalog_key = KEYS[1]
else
    if #ARGV~=1 or ARGV[1]~='batch-v1' or #KEYS==0 or #KEYS%2~=0 or #KEYS>512 then return redis.error_reply('directory query bounds') end
end
local count=(#KEYS-key_offset)/2
local descriptors=0
local lens={}
for index=1,count do
    local n=redis.call('HLEN',KEYS[key_offset+index*2-1])
    if n>4097 then return redis.error_reply('directory replica bound') end
    lens[index]=n
    descriptors=descriptors+math.max(0,n-1)
    if descriptors>4096 then return false end
end
local output={}
for index=1,count do
    if lens[index]==0 then
        output[index]={}
    else
        local page,locks=KEYS[key_offset+index*2-1],KEYS[key_offset+index*2]
        -- __DIRECTORY_ROWS__
        output[index]=ready
    end
end
return output
