-- Relaxed discovery does not acquire readers or require a complete layout,
-- but coordinated staging must remain invisible until its atomic promotion.
local page,locks
if #KEYS==3 and #ARGV==1 and ARGV[1]=='catalog-v2' then
    replica_catalog_key=KEYS[1]
    page,locks=KEYS[2],KEYS[3]
elseif #KEYS==2 and #ARGV==0 then
    page,locks=KEYS[1],KEYS[2]
else
    return redis.error_reply('directory query bounds')
end
if redis.call('HLEN',page)>4097 then return redis.error_reply('directory replica bound') end
-- __DIRECTORY_ROWS__
return ready
