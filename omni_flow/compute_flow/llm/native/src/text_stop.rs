//! Request-owned text stops. Loading/decoding runs on native CPU workers; the
//! generate lifecycle still owns scheduler cancellation and the physical fence.
use std::{io, sync::{Arc, OnceLock}};
use serde_json::{Map, Value};
use omni_native_runtime::text_codec::{Decoder, Stops, TokenPolicy};
use tokenizers::Tokenizer;

/// Canonical decoder exported from the same effective tokenizer used by Entry.
/// It includes startup-added tokens and decoder normalization; no raw-file
/// fallback can silently substitute different text semantics.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetConfig {
    pub tokenizer_json:String,
    #[serde(default)] pub eos_token_ids:Vec<u32>,
    #[serde(default="default_skip")] pub skip_special_tokens:bool,
}
#[derive(serde::Deserialize)]
#[serde(from="AssetConfig")]
pub struct Asset { config:AssetConfig, tokenizer:OnceLock<Result<Arc<Tokenizer>,String>> }
fn default_skip()->bool {true}
impl From<AssetConfig> for Asset {
    fn from(config:AssetConfig)->Self {Self {config,tokenizer:OnceLock::new()}}
}
impl Asset {
    pub fn from_json(tokenizer_json:String,eos_token_ids:Vec<u32>)->Self {Self::from(AssetConfig {tokenizer_json,eos_token_ids,skip_special_tokens:true})}
}
pub struct Stream { decoder: Decoder, stops: Stops, policy:TokenPolicy, pub text: String }
impl Stream {
    pub fn new(tokenizer:Arc<Tokenizer>,patterns:Vec<String>,skip:bool,no_trim:bool)->Self {
        Self::with_policy(tokenizer,patterns,TokenPolicy::new(&serde_json::json!({"skip_special_tokens":skip,"no_stop_trim":no_trim}).as_object().unwrap(),&[],false,false).expect("literal policy"))
    }
    fn with_policy(tokenizer:Arc<Tokenizer>,patterns:Vec<String>,policy:TokenPolicy)->Self {
        Self {decoder:Decoder::new(tokenizer,policy.skip_special_tokens),stops:Stops::new(patterns,policy.no_stop_trim),policy,text:String::new()}
    }
    pub fn matched(&self) -> bool { self.stops.matched() }
    pub fn append(&mut self, ids: &[i64], terminal: bool) -> io::Result<()> {
        for id in ids {
            if self.matched() {break;}
            let id=u32::try_from(*id).map_err(io::Error::other)?;
            if self.policy.excludes(id) {continue;}
            let delta=self.decoder.append(id)?;
            self.text.push_str(&self.stops.append(&delta, false));
        }
        if terminal && !self.matched() { self.text.push_str(&self.stops.append(&self.decoder.finish()?,true)); }
        Ok(())
    }
}
/// Parse once per serving asset, and only if a request actually uses text stops.
/// No MM operation or scheduler state is created by this CPU-only projection.
pub async fn prepare(asset: Option<Arc<Asset>>, sampling: &mut Map<String,Value>, seed: Vec<i64>) -> io::Result<Option<Stream>> {
    let patterns=omni_native_runtime::text_codec::stops(sampling)?;
    if patterns.is_empty(){return Ok(None);}
    let asset=asset.ok_or_else(||io::Error::other("string stops require an exported canonical native decoder asset"))?;
    // Production Entry bindings default to skipping special tokens. Explicit
    // request sampling options select the same mask in both native owners.
    let policy=TokenPolicy::new(sampling,&asset.config.eos_token_ids,asset.config.skip_special_tokens,false)?;
    let stream=omni_native_runtime::task::submit_business_cpu(move|| {
        let tokenizer=asset.tokenizer.get_or_init(||Tokenizer::from_bytes(asset.config.tokenizer_json.as_bytes()).map(Arc::new).map_err(|e|e.to_string()))
            .clone().map_err(io::Error::other)?;
        let mut stream=Stream::with_policy(tokenizer,patterns,policy);
        stream.append(&seed,false)?;
        // Seed text has already been emitted by the earlier prefill stage.
        stream.text.clear();
        Ok::<_,io::Error>(stream)
    }).map_err(io::Error::other)?.await.ok_or_else(||io::Error::other("native text stop worker stopped"))??;
    for key in ["stop","stop_strs"] {sampling.remove(key);}
    Ok(Some(stream))
}

/// The public prefill/decode protocol has one sampled, unforwarded token
/// between its complete input boundary and confirmed KV input boundary. Both
/// fields must be explicitly supplied; an ordinary cache miss is not a handoff.
pub fn sampled_handoff(input_len:usize,prefill_len:usize,kv_prefix_len:usize)->Option<usize> {
    (prefill_len==input_len && kv_prefix_len.checked_add(1)==Some(prefill_len)).then_some(kv_prefix_len)
}

/// A prefill stage samples one real output token. Keep its decoding origin in
/// the existing generation metadata so a decode stage can match a stop spanning
/// that handoff. The marker is consumed by decode and cannot cross new inputs.
pub async fn prepare_generation(asset:Option<Arc<Asset>>,sampling:&mut Map<String,Value>,generation:&mut Map<String,Value>,
    input_ids:&[i128],prefill:bool,handoff:Option<(usize,usize)>)->io::Result<Option<Stream>> {
    let patterns=omni_native_runtime::text_codec::stops(sampling)?;
    if patterns.is_empty() {generation.remove("text_stop_prefill");return Ok(None);}
    let policy=serde_json::json!({"stop":patterns,"skip_special_tokens":sampling.get("skip_special_tokens"),"no_stop_trim":sampling.get("no_stop_trim"),"ignore_eos":sampling.get("ignore_eos"),"stop_token_ids":sampling.get("stop_token_ids")});
    let previous=generation.remove("text_stop_prefill");
    let origin=if !prefill && !patterns.is_empty() {
        handoff.and_then(|(prefill_len,kv_prefix_len)|sampled_handoff(input_ids.len(),prefill_len,kv_prefix_len))
            .or_else(||previous.as_ref().filter(|v|v["policy"]==policy)
                .and_then(|v|v["start"].as_u64()).and_then(|v|usize::try_from(v).ok())
                .filter(|start|start.checked_add(1)==Some(input_ids.len())))
    }else{None};
    let seed=origin.map(|start|input_ids[start..].iter().map(|id|i64::try_from(*id).map_err(io::Error::other)).collect::<io::Result<Vec<_>>>()).transpose()?.unwrap_or_default();
    let stream=prepare(asset,sampling,seed).await?;
    if prefill && stream.is_some() {generation.insert("text_stop_prefill".into(),serde_json::json!({"start":input_ids.len(),"policy":policy}));}
    Ok(stream)
}

pub async fn prepare_with_boundary(
    asset: Option<Arc<Asset>>,
    sampling: &mut Map<String, Value>,
    generation: &mut Map<String, Value>,
    input_ids: &[i128],
    prefill: bool,
    handoff: Option<(usize, usize)>,
    boundary: Option<&crate::sampling_state::Boundary>,
) -> io::Result<Option<Stream>> {
    let range = boundary
        .map(|value| value.restored_range(input_ids.len()))
        .transpose()?
        .flatten();
    let Some(range) = range else {
        return prepare_generation(asset, sampling, generation, input_ids, prefill, handoff).await;
    };
    if prefill {
        // Prefill stages in PD chunked-reload graphs sample the first token of
        // the resumed chunk and therefore must restore text-stop state over the
        // previously generated prefix range as well.
    }
    let seed = input_ids[range.start..range.end]
        .iter()
        .map(|id| i64::try_from(*id).map_err(io::Error::other))
        .collect::<io::Result<Vec<_>>>()?;
    let stream = prepare(asset, sampling, seed).await?;
    if stream.as_ref().is_some_and(Stream::matched) {
        return Err(io::Error::other("restored generation already contains a terminal text stop"));
    }
    generation.remove("text_stop_prefill");
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn asset() -> Arc<Asset> {
        let vocab:tokenizers::models::bpe::Vocab=[("<0xE4>".into(),0),("<0xBD>".into(),1),("<0xA0>".into(),2),("E".into(),3),("NDtail".into(),4),("x".into(),5),("y".into(),6)].into_iter().collect();
        let mut tokenizer=Tokenizer::new(tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab,vec![]).byte_fallback(true).build().unwrap());
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
        Arc::new(Asset::from_json(tokenizer.to_string(false).unwrap(),vec![]))
    }
    #[test]
    fn restored_range_rebuilds_stop_suffix_and_utf8_without_reemitting_seed() {
        use crate::sampling_state::{Boundary, Range};
        omni_native_runtime::task::block_on(async {
            for (seed, next, expected, matched) in [
                (vec![5, 3], vec![4], "", true),
                (vec![5, 0, 1], vec![2], "你", false),
                (vec![5, 3], vec![6], "Ey", false),
            ] {
                let mut ids = vec![999_i128];
                ids.extend(seed.iter().map(|id| *id as i128));
                let boundary = Boundary::Restore {
                    scope: "g".into(),
                    range: Range { start: 1, end: ids.len() },
                };
                let mut sampling = json!({"stop":"END"}).as_object().unwrap().clone();
                let mut stream = prepare_with_boundary(
                    Some(asset()), &mut sampling, &mut Map::new(), &ids, false, None, Some(&boundary),
                ).await.unwrap().unwrap();
                assert_eq!(stream.text, "");
                stream.append(&next, false).unwrap();
                assert_eq!(stream.text, expected);
                assert_eq!(stream.matched(), matched);
            }
            let boundary = Boundary::RestorePrefix { scope: "g".into(), start: 1 };
            let mut sampling = json!({"stop":"END"}).as_object().unwrap().clone();
            assert!(prepare_with_boundary(Some(asset()), &mut sampling, &mut Map::new(), &[999, 3, 4], false, None, Some(&boundary)).await.is_err());
        });
    }
    #[test] fn stops_decode_bytes_per_token_and_preserve_real_ids() {
        let asset=asset();
        omni_native_runtime::task::block_on(async {
            for no_trim in [false,true] {
                let mut policy=json!({"stop":["你","END"],"no_stop_trim":no_trim}).as_object().unwrap().clone();
                let mut stream=prepare(Some(asset.clone()),&mut policy,vec![]).await.unwrap().unwrap();
                assert!(!policy.contains_key("stop"));
                stream.append(&[5,0],false).unwrap(); assert_eq!(stream.text,"x");
                stream.append(&[1],false).unwrap(); assert!(!stream.matched());
                stream.append(&[2,5],false).unwrap(); assert!(stream.matched());
                assert_eq!(stream.text,if no_trim {"x你"}else{"x"});
            }
            let mut policy=json!({"stop":"END"}).as_object().unwrap().clone();
            let mut stream=prepare(Some(asset.clone()),&mut policy,vec![]).await.unwrap().unwrap();
            stream.append(&[3],false).unwrap(); assert_eq!(stream.text,"");
            stream.append(&[4,5],false).unwrap(); assert!(stream.matched());assert_eq!(stream.text,"");
            // No decoder asset is opened by ordinary token generation.
            let absent=Arc::new(Asset::from_json("invalid decoder JSON".to_owned(),vec![]));
            assert!(prepare(Some(absent.clone()),&mut Map::new(),vec![]).await.unwrap().is_none());
            assert!(absent.tokenizer.get().is_none());
            assert!(prepare(None,&mut json!({"stop":"END"}).as_object().unwrap().clone(),vec![]).await.is_err());
            assert!(prepare(Some(absent),&mut json!({"stop":"END"}).as_object().unwrap().clone(),vec![]).await.is_err());
        });
    }
    #[test] fn handoff_seed_preserves_pending_decoder_state_without_reemitting_visible_text() {
        let asset=asset();
        omni_native_runtime::task::block_on(async {
            for no_trim in [false,true] {
                for (seed,next,expected_delta,expected_combined) in [
                    (5,vec![6],"y","xy"),
                    (3,vec![6],if no_trim {"y"}else{"Ey"},"Ey"),
                    (3,vec![4],if no_trim {"NDtail"}else{""},if no_trim {"ENDtail"}else{""}),
                    (0,vec![1,2],"你","你"),
                ] {
                    let policy=json!({"stop":"END","no_stop_trim":no_trim}).as_object().unwrap().clone();
                    let mut p_sampling=policy.clone();let mut p_generation=Map::new();
                    let mut p=prepare_generation(Some(asset.clone()),&mut p_sampling,&mut p_generation,&[5],true,None).await.unwrap().unwrap();
                    p.append(&[seed],false).unwrap();
                    let mut d_sampling=policy;let mut d_generation=Map::new();
                    let mut d=prepare_generation(Some(asset.clone()),&mut d_sampling,&mut d_generation,&[5,seed as i128],false,Some((2,1))).await.unwrap().unwrap();
                    assert_eq!(d.text,"","seed must not become decode's newly delivered text");
                    d.append(&next,false).unwrap();
                    let mut emission=crate::emission::Emission::new(crate::emission::Policy {
                        prefill:2,max_new_tokens:7,prefill_role:false,intermediate:false,suppress_sample:false});
                    let step=2+next.len();
                    let fields=emission.observe(next,step,Some(&d.text),d.matched(),false).unwrap().into_frame().unwrap();
                    assert_eq!(fields["output_text"],expected_delta);
                    assert_eq!(format!("{}{}",p.text,fields["output_text"].as_str().unwrap()),expected_combined);
                }
            }
        });
    }
    #[test] fn kv_only_prefill_emission_to_decode_stops_without_shared_history_metadata() {
        let asset=asset();
        omni_native_runtime::task::block_on(async {
            let declared=json!({"stop":["END"]}).as_object().unwrap().clone();
            let mut p_sampling=declared.clone();let mut p_generation=Map::new();
            let mut p=prepare_generation(Some(asset.clone()),&mut p_sampling,&mut p_generation,&[5],true,None).await.unwrap().unwrap();
            p.append(&[3],false).unwrap();assert!(!p.matched());
            // Use the shared production emitter's actual sampled-token fields.
            let mut emission=crate::emission::Emission::new(crate::emission::Policy {
                prefill:1,max_new_tokens:8,prefill_role:true,intermediate:false,suppress_sample:false});
            let handoff=emission.observe(vec![3],2,Some(&p.text),true,false).unwrap().into_frame().unwrap();
            assert_eq!(handoff["output_tokens"],json!([3]));
            assert_eq!(handoff["max_new_tokens"],7);
            let prefill_len=handoff["prefill_len"].as_u64().unwrap() as usize;
            // The completed-input boundary is exported after the existing fence.
            let kv_prefix_len=1;
            assert_eq!(sampled_handoff(2,prefill_len,kv_prefix_len),Some(1));
            let mut d_sampling=declared.clone();let mut d_generation=Map::new();
            // No generation metadata is transmitted in a KV-only graph.
            let mut d=prepare_generation(Some(asset.clone()),&mut d_sampling,&mut d_generation,&[5,3],false,
                Some((prefill_len,kv_prefix_len))).await.unwrap().unwrap();
            d.append(&[4],false).unwrap();assert!(d.matched());assert_eq!(d.text,"");
            for boundaries in [(2,2),(2,0),(1,0),(3,1)] {
                let mut sampling=declared.clone();let mut generation=Map::new();
                let mut ordinary=prepare_generation(Some(asset.clone()),&mut sampling,&mut generation,&[5,3],false,Some(boundaries)).await.unwrap().unwrap();
                ordinary.append(&[4],false).unwrap();assert!(!ordinary.matched());
            }
        });
    }
    #[test] fn history_marker_is_not_reused_after_token_exclusion_policy_changes() {
        let asset=asset();
        omni_native_runtime::task::block_on(async {
            let declared=json!({"stop":"END"}).as_object().unwrap().clone();
            let mut p_sampling=declared.clone();let mut marker=Map::new();
            prepare_generation(Some(asset.clone()),&mut p_sampling,&mut marker,&[5],true,None).await.unwrap();
            for changed in [json!({"ignore_eos":true}),json!({"stop_token_ids":[6]})] {
                let mut sampling=declared.clone();sampling.extend(changed.as_object().unwrap().clone());
                let mut generation=marker.clone();
                let mut d=prepare_generation(Some(asset.clone()),&mut sampling,&mut generation,&[5,3],false,None).await.unwrap().unwrap();
                d.append(&[4],true).unwrap();assert!(!d.matched());assert_eq!(d.text,"NDtail");
            }
        });
    }
    #[test] fn prefill_decode_handoff_matches_across_activation_and_does_not_leak_to_new_inputs() {
        let asset=asset();
        omni_native_runtime::task::block_on(async {
            let original=json!({"stop":"END"}).as_object().unwrap().clone();
            let mut sampling=original.clone();let mut generation=Map::new();
            let mut p=prepare_generation(Some(asset.clone()),&mut sampling,&mut generation,&[5],true,None).await.unwrap().unwrap();
            p.append(&[3],false).unwrap();assert!(!p.matched());assert_eq!(p.text,"");
            let marker=generation.clone();
            let mut sampling=original.clone();
            let mut d=prepare_generation(Some(asset.clone()),&mut sampling,&mut generation,&[5,3],false,None).await.unwrap().unwrap();
            assert!(!generation.contains_key("text_stop_prefill"));
            d.append(&[4],false).unwrap();assert!(d.matched());assert_eq!(d.text,"");
            let mut generation=marker;let mut sampling=original.clone();
            let mut next=prepare_generation(Some(asset.clone()),&mut sampling,&mut generation,&[5,3,5],false,None).await.unwrap().unwrap();
            next.append(&[4],false).unwrap();assert!(!next.matched());
            assert_eq!(next.text,"NDtail");
        });
    }
}
