-- Framing is private to the joint transport, never persisted. Decode every
-- field and reject extra/truncated bytes before any authoritative mutation.
local function decode_joint_wire(wire)
    if #wire > 67108864 or string.sub(wire,1,2) ~= 'J2' then error('joint wire version/bound') end
    local offset = 3
    local function part()
        local sep = string.find(wire,':',offset,true)
        if not sep or sep-offset < 1 or sep-offset > 8 then error('joint wire length') end
        local raw = string.sub(wire,offset,sep-1)
        if not raw:match('^%d+$') or (#raw > 1 and raw:sub(1,1) == '0') then error('joint wire length') end
        local last = sep + tonumber(raw)
        if last > #wire then error('joint wire truncated') end
        offset = last + 1
        return string.sub(wire,sep+1,last)
    end
    local input = cjson.decode(part())
    local function restore(object,field)
        if object[field] == true then object[field] = part()
        elseif object[field] ~= cjson.null then error('joint wire string marker') end
    end
    restore(input,'old')
    restore(input,'new')
    for _,block in ipairs(input.blocks) do
        restore(block,'old')
        restore(block,'new')
    end
    if offset ~= #wire+1 then error('joint wire trailing bytes') end
    local symbols = input.symbols
    if type(symbols) ~= 'table' or #symbols > 65536 then error('joint wire symbols') end
    for index,value in pairs(symbols) do
        if type(index) ~= 'number' or index % 1 ~= 0 or index < 1 or index > #symbols
            or type(value) ~= 'string' then error('joint wire symbol') end
    end
    local function restore_symbol(object,field)
        local value = object[field]
        if type(value) == 'number' then
            if value % 1 ~= 0 or value < 1 or value > #symbols then error('joint wire symbol index') end
            object[field] = symbols[value]
        end
    end
    for _,name in ipairs({'acquire','release'}) do
        for _,group in ipairs(input[name] or {}) do
            for _,page in ipairs(group.pages) do
                for _,item in ipairs(page) do
                    restore_symbol(item.row,'id')
                    restore_symbol(item.row,'provider')
                    restore_symbol(item.row,'layout')
                    restore_symbol(item,'token')
                    restore_symbol(item,'staging')
                end
            end
        end
    end
    input.symbols = nil
    return input
end
