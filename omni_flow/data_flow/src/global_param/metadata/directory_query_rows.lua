-- Shared read-only row loop; both callers preflight HLEN <= 4097.
local rows=redis.call('HGETALL',page)
local ready
if #rows==0 then
    ready={}
else
    local stripped,marker=descriptor_page_rows(rows)
    if marker=='0' then
        -- Ledger marker '0' proves no :locks: hash (no staging entries) exists.
        -- Return stored pairs directly (including compact `r_<16-hex>` short IDs
        -- that Rust resolves via its per-resource `{prefix}:replicas` cache);
        -- Rust decodes, validates schema/types, and filters state=='ready'
        -- without repeating cjson.decode on Redis's thread.
        ready=stripped
    else
        ready={}
        for j=1,#stripped,2 do
            local id,encoded=stripped[j],stripped[j+1]
            local canonical=resolve_catalog_id(id) or id
            if redis.call('HEXISTS',locks,'staging:'..canonical)==0 then
                ready[#ready+1]=id;ready[#ready+1]=encoded
            end
        end
    end
end
