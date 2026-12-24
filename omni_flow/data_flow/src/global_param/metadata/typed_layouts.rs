//! Immutable schema descriptions under the existing resource metadata scope.
//! These are not replica capabilities: source generation/lease/read fences remain mandatory.
use super::*;
use crate::core::layout::LayoutSpec;
use std::collections::BTreeMap;

pub(super) const REGISTER: &str = r#"
if redis.call('EXISTS',KEYS[1]) ~= 1 then error('typed layouts require resource configuration') end
for _,key in ipairs(KEYS) do if redis.call('PTTL',key) >= 0 then error('typed layouts must not expire') end end
local added=0
for i=1,#ARGV,2 do
 local old=redis.call('HGET',KEYS[2],ARGV[i])
 if old and old ~= ARGV[i+1] then error('immutable typed layout mismatch') end
 if not old then added=added+1 end
end
if redis.call('HLEN',KEYS[2])+added > 4096 then error('typed layout catalog capacity') end
-- Every conflict/capacity check precedes all writes.
for i=1,#ARGV,2 do redis.call('HSET',KEYS[2],ARGV[i],ARGV[i+1]) end
return 1
"#;
fn field(layout:&str,component:&str)->Result<String> {
    if layout.is_empty() || layout.len()>512 || component.is_empty() || component.len()>512
        || layout.contains('\0') || component.contains('\0') {return Err(DataFlowError::Invalid("typed layout identity".into()));}
    Ok(serde_json::to_string(&(layout,component))?)
}
impl RedisMetadata {
    /// Caller has validated the resource's complete schema/coverage. Register all
    /// physical alternatives atomically, including independently hosted components.
    pub async fn register_typed_layouts(&self,page:&PageIdentity,specs:&BTreeMap<(String,String),LayoutSpec>)->Result<()> {
        if specs.is_empty() {return Ok(());}
        if specs.len()>4096 {return Err(DataFlowError::Exhausted("typed layout registration count".into()));}
        let config=self.resource_keys(page)?.remove(0);
        if let Some(local)=self.local_state() {
            let mut bytes=0usize;
            for ((layout,component),spec) in specs {
                let key=field(layout,component)?;spec.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
                bytes=bytes.checked_add(key.len()+serialized_bytes(spec)?).filter(|n|*n<=MAX_PIPELINE_BYTES).ok_or_else(||DataFlowError::Exhausted("typed layout registration bytes".into()))?;
            }
            let mut state=local.lock();
            if !state.has_resource(&config) {return Err(DataFlowError::Invalid("typed layouts require resource configuration".into()));}
            if let Some(catalog)=state.layouts.get(&config) {
                if specs.iter().any(|(key,value)|catalog.get(key).is_some_and(|old|old!=value)) {return Err(DataFlowError::Invalid("immutable typed layout mismatch".into()));}
                if catalog.len()+specs.keys().filter(|key|!catalog.contains_key(*key)).count()>4096 {return Err(DataFlowError::Exhausted("typed layout catalog capacity".into()));}
            }
            state.layouts.entry(config).or_default().extend(specs.clone());return Ok(());
        }
        let catalog=format!("{}:typed_layouts",self.prefix(page)?);
        let mut command=redis::cmd("EVALSHA");command.arg(pool::typed_layouts_register_script().get_hash()).arg(2).arg(config).arg(catalog);
        let mut bytes=0usize;
        for ((layout,component),spec) in specs {
            let key=field(layout,component)?;
            spec.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?;
            let value=serde_json::to_string(spec)?;
            bytes=bytes.checked_add(key.len()+value.len()).filter(|n|*n<=MAX_PIPELINE_BYTES)
                .ok_or_else(||DataFlowError::Exhausted("typed layout registration bytes".into()))?;
            command.arg(key).arg(value);
        }
        self.run_commands(vec![command]).await?.remove(0).extract_error()
            .map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        Ok(())
    }
    pub(crate) async fn typed_layouts(&self,queries:&[(PageIdentity,String)])->Result<Vec<Option<LayoutSpec>>> {
        if queries.len()>4096 {return Err(DataFlowError::Exhausted("typed layout query count".into()));}
        if let Some(local)=self.local_state() {
            let keys=queries.iter().map(|(page,layout)| {
                field(layout,&page.component)?;Ok((self.resource_keys(page)?.remove(0),(layout.clone(),page.component.to_string())))
            }).collect::<Result<Vec<_>>>()?;
            let state=local.lock();return Ok(keys.iter().map(|(resource,key)|state.layouts.get(resource).and_then(|catalog|catalog.get(key)).cloned()).collect());
        }
        let mut output=Vec::with_capacity(queries.len());
        for wave in queries.chunks(256) {
            let mut commands=Vec::with_capacity(wave.len());
            for (page,layout) in wave {
                let mut command=redis::cmd("HGET");command.arg(format!("{}:typed_layouts",self.prefix(page)?)).arg(field(layout,&page.component)?);commands.push(command);
            }
            for value in self.run_commands(commands).await? {
                let value=value.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let raw:Option<String>=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let spec=raw.map(|s|serde_json::from_str::<LayoutSpec>(&s)).transpose()?;
                if let Some(spec)=&spec {spec.compile(crate::global_param::replicas::layout_limits()).map_err(|e|DataFlowError::Invalid(e.to_string()))?;}
                output.push(spec);
            }
        }
        Ok(output)
    }
}
