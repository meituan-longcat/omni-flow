//! Lossless immutable blocks for global resource descriptors. Shared fields
//! belong to one block-local header; rows carry only header, page ID and slot.
//! This representation grants no lease/readiness and owns no physical resource.
use super::redis::{JointDescriptor,PublishedReplica};
use crate::{global_param::replicas::PageIdentity,types::{DataFlowError,Result}};
use serde::{Deserialize,Serialize};
use std::{collections::HashMap,sync::Arc};
use crate::global_param::limits::DEFAULT_PAGE_WAVE as MAX_ROWS;
const VERSION:u8=2;
// parameter, revision, schema, component; id, provider, epoch, layout,
// generation, bytes, state. Every field participates in header equality.
type Header<'a>=[&'a str;11];
#[derive(Serialize)]
#[serde(untagged)]
enum Symbol<'a> {Text(&'a str),Index(usize)}
#[derive(Serialize)]
struct Encoded<'a> {version:u8,symbols:Vec<&'a str>,headers:Vec<[Symbol<'a>;11]>,rows:Vec<(usize,u64,&'a str)>}
#[derive(Deserialize)]
#[serde(untagged)]
enum StoredSymbol {Text(String),Index(usize)}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packed {version:u8,symbols:Vec<String>,headers:Vec<[StoredSymbol;11]>,rows:Vec<(usize,u64,String)>}
fn header(d:&JointDescriptor)->Header<'_> {
    [&d.page.parameter,&d.page.revision,&d.page.schema,&d.page.component,
        &d.row.id,&d.row.provider,&d.row.epoch,&d.row.layout,&d.row.generation,&d.row.bytes,&d.row.state]
}
pub(crate) fn encode(rows:&[Arc<JointDescriptor>])->Result<String> {
    if rows.len()>MAX_ROWS {return Err(DataFlowError::Invalid("descriptor block row bound".into()));}
    let mut headers=Vec::new();let mut indices=HashMap::<_,_,ahash::RandomState>::default();let mut encoded=Vec::with_capacity(rows.len());
    for d in rows {
        let value=header(d);
        // Adjacent rows commonly share one complete resource/replica header.
        // Equality, never model identity or a guessed geometry, permits reuse.
        let index=if headers.last()==Some(&value) {headers.len()-1}
            else if let Some(index)=indices.get(&value) {*index}
            else {let index=headers.len();headers.push(value);indices.insert(value,index);index};
        encoded.push((index,d.page.page_id,d.row.slot.as_str()));
    }
    // Distinct replica headers can still share long resource identities.
    // Bound this dictionary to the headers, not every descriptor row. A sole
    // header needs no dictionary work; bytes/field spellings remain exact.
    let mut counts=HashMap::<&str,usize,ahash::RandomState>::default();
    if headers.len()>1 {for fields in &headers {for field in fields {
        if field.len()>=16 {*counts.entry(field).or_default()+=1;}
    }}}
    let mut symbols=Vec::new();let mut indices=HashMap::<_,_,ahash::RandomState>::default();
    let headers=headers.into_iter().map(|fields|fields.map(|field| {
        if counts.get(field).is_some_and(|count|*count>1) {
            let index=*indices.entry(field).or_insert_with(||{let index=symbols.len();symbols.push(field);index});
            Symbol::Index(index)
        } else {Symbol::Text(field)}
    })).collect();
    Ok(serde_json::to_string(&Encoded {version:VERSION,symbols,headers,rows:encoded})?)
}
pub(crate) fn decode(raw:&str)->Result<Vec<Arc<JointDescriptor>>> {
    let packed:Packed=serde_json::from_str(raw)?;
    if packed.version!=VERSION || packed.rows.len()>MAX_ROWS || packed.headers.len()>MAX_ROWS || packed.symbols.len()>MAX_ROWS*11 {
        return Err(DataFlowError::Metadata("descriptor block bound/version".into()));
    }
    let symbols=packed.symbols.into_iter().map(Arc::<str>::from).collect::<Vec<_>>();
    let mut headers=Vec::with_capacity(packed.headers.len());
    for fields in packed.headers {
        let mut resolved=Vec::with_capacity(11);
        for field in fields {resolved.push(match field {
            StoredSymbol::Text(value)=>Arc::<str>::from(value),
            StoredSymbol::Index(index)=>symbols.get(index).cloned()
                .ok_or_else(||DataFlowError::Metadata("descriptor block symbol index".into()))?,
        });}
        let [parameter,revision,schema,component,id,provider,epoch,layout,generation,bytes,state]:[Arc<str>;11]=resolved.try_into().ok().expect("fixed header coverage");
        headers.push(([parameter,revision,schema,component],PublishedReplica {
            id,provider:provider.to_string(),epoch:epoch.to_string(),layout:layout.to_string(),
            generation:generation.to_string(),bytes:bytes.to_string(),state:state.to_string(),slot:String::new()}));
    }
    let mut rows=Vec::with_capacity(packed.rows.len());
    for (index,page_id,slot) in packed.rows {
        let (page,template)=headers.get(index).ok_or_else(||DataFlowError::Metadata("descriptor block header index".into()))?;
        let mut row=template.clone();row.slot=slot;
        rows.push(Arc::new(JointDescriptor {page:PageIdentity {parameter:page[0].clone(),revision:page[1].clone(),
            schema:page[2].clone(),component:page[3].clone(),page_id},row}));
    }
    // Resource/lease validators consume these exact descriptors as before;
    // block decoding does not infer readiness or normalize opaque fields.
    Ok(rows)
}
#[cfg(test)]
#[path="descriptor_blocks_tests.rs"]
mod tests;
