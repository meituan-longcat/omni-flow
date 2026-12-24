//! Local native protocol tests; real MM/graph integration is a separate gate.
use super::*;
use omni_native_runtime::{
    promise::{promise, Promise},
    service_abi::{ExportedService, NativeService, Service, ServiceFuture},
};
use std::sync::{mpsc, Arc, Mutex};
fn plan(config: &Config, fields: &Fields, context: &RequestContext) -> Result<Plan> {
    super::plan(config, fields, context, TensorOutputStorage::RequestTmp)
}
type Submission = BTreeMap<String, (TensorSpec, Vec<u8>)>;
fn config(dtype: Dtype, width: usize) -> Config {
    Config {
        dtype,
        width,
        max_rows: 65536,
        max_bytes: 65536 * width * dtype.bytes(),
        content_seed: 17,
    }
}
fn context() -> RequestContext {
    RequestContext {
        request_id: "request".into(),
        session_id: "session".into(),
    }
}
fn fields(rows: usize, step: usize) -> Fields {
    json!({"full_text_ids":(0..rows).map(|n| n as i32+3).collect::<Vec<_>>(),"request_step":step,
        "sampling_params":{"temperature":0.},"input_extra_infos":{}})
    .as_object()
    .unwrap()
    .clone()
}
#[test]
fn startup_rejects_bad_schema_and_enforces_full_context_bounds() {
    for (dtype, width) in [
        (Dtype::Bf16, 2048),
        (Dtype::F32, 5),
        (Dtype::F16, 7),
        (Dtype::F64, 3),
    ] {
        let c = config(dtype, width);
        c.validate().unwrap();
        assert!(c.check_rows(65536).is_ok());
        assert!(c.check_rows(65537).is_err());
        assert!(plan(&c, &fields(4096, 61440), &context()).is_ok());
        assert!(plan(&c, &fields(4097, 61440), &context()).is_err());
    }
    for c in [
        config(Dtype::I32, 3),
        config(Dtype::Bf16, 0),
        Config {
            width: usize::MAX,
            ..config(Dtype::F32, 1)
        },
        Config {
            max_bytes: 1,
            ..config(Dtype::Bf16, 3)
        },
        Config {
            width: omni_native_runtime::DEFAULT_MAX_FRAME_BYTES,
            ..config(Dtype::Bf16, 1)
        },
    ] {
        assert!(c.validate().is_err());
    }
    let mut f = fields(2, 0);
    f.insert("request_step".into(), json!(-1));
    assert!(plan(&config(Dtype::Bf16, 3), &f, &context()).is_err());
}
#[test]
fn finite_random_bytes_keep_dtype_width_position_and_chunk_invariance() {
    let cancel = CancellationToken::new();
    for dtype in [Dtype::F16, Dtype::Bf16, Dtype::F32, Dtype::F64] {
        let c = config(dtype, 5);
        let whole = generate(&c, 0, 11, &cancel).unwrap();
        let mut split = generate(&c, 0, 4, &cancel).unwrap().bytes;
        split.extend(generate(&c, 4, 7, &cancel).unwrap().bytes);
        assert_eq!(whole.bytes, split);
        assert_eq!(whole.spec.shape, [11, 5]);
        assert_eq!(whole.spec.dtype, dtype);
        assert_eq!(whole.bytes.len(), 11 * 5 * dtype.bytes());
        assert_ne!(whole.bytes, generate(&c, 61440, 11, &cancel).unwrap().bytes);
        for bytes in whole.bytes.chunks_exact(dtype.bytes()) {
            let finite = match dtype {
                Dtype::F16 => u16::from_le_bytes(bytes.try_into().unwrap()) & 0x7c00 != 0x7c00,
                Dtype::Bf16 => {
                    f32::from_bits(u32::from(u16::from_le_bytes(bytes.try_into().unwrap())) << 16)
                        .is_finite()
                }
                Dtype::F32 => f32::from_le_bytes(bytes.try_into().unwrap()).is_finite(),
                Dtype::F64 => f64::from_le_bytes(bytes.try_into().unwrap()).is_finite(),
                _ => unreachable!(),
            };
            assert!(finite);
        }
    }
    cancel.cancel();
    assert!(generate(&config(Dtype::Bf16, 2), 0, 2, &cancel).is_err());
}
#[test]
fn explicit_hash_identity_is_preserved_and_model_tokens_cannot_shift() {
    let c = config(Dtype::Bf16, 3);
    let mut f = fields(3, 61440);
    f.insert("pad_token_id".into(), json!([3, 4, 5]));
    f.insert("hash_id".into(), json!([-103, 104, u64::MAX]));
    let p = plan(&c, &f, &context()).unwrap();
    assert_eq!(p.ids, [3, 4, 5]);
    assert!(!p.controls.contains_key("hash_id"));
    assert!(!p.controls.contains_key("pad_token_id"));
    assert_eq!(f["hash_id"], json!([-103, 104, u64::MAX]));
    f.insert("pad_token_id".into(), json!([0, 0, 0]));
    assert!(plan(&c, &f, &context()).is_err());
    f.insert("pad_token_id".into(), json!([3, 4, 5]));
    f.insert("hash_id".into(), json!([103, 104]));
    assert!(plan(&c, &f, &context()).is_err());
    f.remove("hash_id");
    f.insert("ext_emb".into(), Value::Null);
    assert!(plan(&c, &f, &context()).is_err());
}
struct Output {
    gate: Mutex<Option<(mpsc::Sender<()>, Promise<()>)>>,
    seen: Arc<Mutex<Vec<Submission>>>,
    failure: bool,
}
impl Service for Output {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
        use omni_flow_data_flow_v2::sdk::output::dense::{decode_dense, DENSE_OUTPUT};
        assert!(bytes.len() <= omni_native_runtime::DEFAULT_MAX_FRAME_BYTES);
        if !bytes.starts_with(DENSE_OUTPUT) {
            let concat: ConcatenateRows = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(concat.request, "request");
            assert_eq!(concat.session.as_deref(), Some("session"));
            assert_eq!(concat.operation, "concatenate_rows");
            assert_eq!(concat.fields.len(), 1);
            let items = &concat.fields["ext_emb"];
            let mut shape = items[0].allocation.shape.clone();
            shape[0] = items.iter().map(|item| item.allocation.shape[0]).sum();
            let dtype = self.seen.lock().unwrap().last().unwrap()["ext_emb"].0.dtype;
            let tensor =
                graph_output::tensor(shape, dtype, json!({"unit_protocol_concatenation":true}));
            let result: std::result::Result<Fields, String> =
                Ok(Fields::from_iter([("ext_emb".into(), json!([tensor]))]));
            return Box::pin(async move { serde_json::to_vec(&result).unwrap() });
        }
        let decoded = decode_dense(&bytes).unwrap();
        assert_eq!(decoded.request, "request");
        assert_eq!(decoded.session.as_deref(), Some("session"));
        self.seen.lock().unwrap().push(decoded.tensors.clone());
        let gate = self.gate.lock().unwrap().take();
        let failure = self.failure;
        Box::pin(async move {
            if let Some((started, gate)) = gate {
                started.send(()).unwrap();
                gate.await.unwrap();
            }
            let result: std::result::Result<Fields, String> = if failure {
                Err("actual publish failed".into())
            } else {
                Ok(decoded
                    .tensors
                    .into_iter()
                    .map(|(name, (spec, _))| {
                        let mut tensor = graph_output::tensor(
                            spec.shape.clone(),
                            spec.dtype,
                            json!({"view":spec,"unit_protocol_source":true}),
                        );
                        tensor["compatible_transport_extension"] = json!({"keep":1});
                        (name, json!([tensor]))
                    })
                    .collect())
            };
            serde_json::to_vec(&result).unwrap()
        })
    }
}
fn output(service: Output) -> OutputBridge {
    let export = Arc::new(ExportedService::new(Arc::new(service)));
    let native = unsafe { NativeService::import(export.table(), export.clone()) }.unwrap();
    OutputBridge::new(native, "cpu".into())
}
#[test]
fn single_chunk_keeps_exact_descriptor_and_original_token_controls() {
    let c = config(Dtype::Bf16, 5);
    let raw = fields(3, 61440);
    let p = plan(&c, &raw, &context()).unwrap();
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    let frame = graph_output::fields(raw).unwrap();
    let original = frame["full_text_ids"].clone();
    let result = omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        frame,
        p,
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(result["full_text_ids"], original);
    assert_eq!(
        result["ext_emb"][0]["compatible_transport_extension"],
        json!({"keep":1})
    );
    assert_eq!(
        seen.lock().unwrap()[0]["ext_emb"].1,
        generate(&c, 61440, 3, &CancellationToken::new())
            .unwrap()
            .bytes
    );
}
#[test]
fn cancellation_waits_for_accepted_native_publish_and_original_failure_is_retained() {
    for storage in [TensorOutputStorage::RequestTmp, TensorOutputStorage::Inline] {
        for failure in [false, true] {
            let c = config(Dtype::F32, 3);
            let raw = fields(2, 0);
            let p = super::plan(&c, &raw, &context(), storage).unwrap();
            let (release, gate) = promise();
            let (started, rx) = mpsc::channel();
            let out = output(Output {
                gate: Mutex::new(Some((started, gate))),
                seen: Default::default(),
                failure,
            });
            let cancel = CancellationToken::new();
            let work_cancel = cancel.clone();
            let pending = omni_native_runtime::task::submit_owned(async move {
                prepare(
                    &c,
                    &out,
                    &context(),
                    graph_output::fields(raw).unwrap(),
                    p,
                    &work_cancel,
                )
                .await
            })
            .unwrap();
            rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
            cancel.cancel();
            assert!(
                !pending.is_ready(),
                "cancellation cannot abandon an accepted native publish"
            );
            assert!(release.resolve(()));
            let result = omni_native_runtime::task::block_on(pending)
                .unwrap()
                .unwrap_err();
            if failure {
                assert!(result.to_string().contains("actual publish failed"));
            } else {
                assert!(matches!(result, Error::Settled));
            }
        }
    }
}

#[test]
fn real_text_parser_neutral_frame_gains_dense_facet_without_identity_changes() {
    use omni_flow_compute_entry::text_request::{Config as TextConfig, Parser};
    let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
        "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"x":1},"unk_token":"[UNK]"}});
    let parser = Parser::new(TextConfig {
        tokenizer_json: tokenizer.to_string(),
        chat_template: None,
        chat_templates: Default::default(),
        special_tokens: Default::default(),
        content_formats: Default::default(),
        text_part_separator: " ".into(),
        protected_placeholder_tokens: vec![],
    })
    .unwrap();
    let raw = parser
        .parse(
            json!({"input_request":{"input_ids":[9,7,4],"step":61440,
        "sampling_params":{"max_new_tokens":256}}})
            .as_object()
            .unwrap()
            .clone(),
        )
        .unwrap();
    for name in [
        "modality_count",
        "image_count",
        "video_count",
        "audio_count",
    ] {
        assert_eq!(raw[name], json!(0));
    }
    assert!(!raw.contains_key("pad_token_id") && !raw.contains_key("hash_id"));
    let planned = plan(&config(Dtype::Bf16, 3), &raw, &context()).unwrap();
    assert_eq!(planned.ids, [9, 7, 4]);
    assert_eq!(planned.position, 61440);
    for (name, expected) in [
        ("modality_count", 1),
        ("modality_offset", 0),
        ("modality_source_length", 3),
    ] {
        let items = planned.controls[name].as_array().unwrap();
        assert_eq!(items.len(), 1);
        let field = &items[0]["value"];
        assert_eq!(field["value"], json!(expected));
        assert_eq!(field["shape"], json!([]));
        assert_eq!(field["is_tensor"], false);
    }
    for name in ["pad_token_id", "hash_id"] {
        assert!(!planned.controls.contains_key(name));
        let tensor = &planned.control_tensors[name];
        assert_eq!(tensor.spec.dtype, Dtype::I32);
        assert_eq!(tensor.spec.shape, [3]);
        assert_eq!(
            tensor.bytes,
            [9i32, 7, 4]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }
    let inline = super::plan(
        &config(Dtype::Bf16, 3),
        &raw,
        &context(),
        TensorOutputStorage::Inline,
    )
    .unwrap();
    assert!(inline.control_tensors.is_empty());
    for name in ["pad_token_id", "hash_id"] {
        let items = inline.controls[name].as_array().unwrap();
        assert_eq!(items.len(), 1);
        let field = &items[0]["value"];
        assert_eq!(field["dtype"], "torch.int32");
        assert_eq!(field["shape"], json!([3]));
        assert_eq!(field["is_tensor"], true);
        assert_eq!(field["value"], json!([9, 7, 4]));
        assert!(field["source"].is_null());
    }
    assert_eq!(raw["full_text_ids"], json!([9, 7, 4]));
    for name in [
        "modality_count",
        "image_count",
        "video_count",
        "audio_count",
        "modality_offset",
        "modality_source_length",
    ] {
        let mut conflict = raw.clone();
        conflict.insert(name.into(), json!(1));
        assert!(
            plan(&config(Dtype::Bf16, 3), &conflict, &context()).is_err(),
            "{name}"
        );
    }
    let mut noninteger = raw.clone();
    noninteger.insert("modality_count".into(), json!(false));
    assert!(plan(&config(Dtype::Bf16, 3), &noninteger, &context()).is_err());
}

#[test]
fn identity_columns_publish_separately_and_keep_inline_contract() {
    for storage in [TensorOutputStorage::RequestTmp, TensorOutputStorage::Inline] {
        let c = config(Dtype::Bf16, 3);
        let raw = fields(65536, 0);
        let p = super::plan(&c, &raw, &context(), storage).unwrap();
        let seen = Arc::new(Mutex::new(vec![]));
        let out = output(Output {
            gate: Mutex::new(None),
            seen: seen.clone(),
            failure: false,
        });
        let frame = omni_native_runtime::task::block_on(async {
            let frame = match storage {
                TensorOutputStorage::RequestTmp => graph_output::dense_fields(raw, &[])
                    .unwrap()
                    .publish(Some(&out), "request".into(), Some("session".into()))
                    .await
                    .unwrap(),
                TensorOutputStorage::Inline => graph_output::fields(raw).unwrap(),
            };
            prepare(&c, &out, &context(), frame, p, &CancellationToken::new())
                .await
                .unwrap()
        });
        let seen = seen.lock().unwrap();
        let facets = seen.last().unwrap();
        assert!(seen.iter().any(|batch|batch.contains_key("ext_emb")));
        let is_tmp = matches!(storage, TensorOutputStorage::RequestTmp);
        assert_eq!(seen.len(), if is_tmp { 3 } else { 1 });
        assert_eq!(facets.len(), if is_tmp { 2 } else { 1 });
        for name in ["pad_token_id", "hash_id"] {
            let meta = &frame[name][0]["value"];
            assert_eq!(meta["dtype"], "torch.int32");
            assert_eq!(meta["shape"], json!([65536]));
            assert_eq!(meta["is_tensor"], true);
            if is_tmp {
                assert!(!meta["source"].is_null());
                assert!(meta["value"].is_null());
                assert_eq!(facets[name].0.dtype, Dtype::I32);
                assert_eq!(facets[name].0.shape, [65536]);
                assert_eq!(
                    facets[name].1,
                    (3i32..65539).flat_map(i32::to_le_bytes).collect::<Vec<_>>()
                );
                assert_eq!(
                    frame[name][0]["compatible_transport_extension"],
                    json!({"keep":1})
                );
            } else {
                assert!(meta["source"].is_null());
                assert_eq!(meta["value"].as_array().unwrap().len(), 65536);
            }
        }
        for (name, expected) in [
            ("modality_count", 1),
            ("modality_offset", 0),
            ("modality_source_length", 65536),
        ] {
            assert_eq!(frame[name][0]["value"]["is_tensor"], false);
            assert_eq!(frame[name][0]["value"]["value"], expected);
        }
    }
}

#[test]
fn existing_identity_fields_are_not_republished_or_overwritten() {
    let c = config(Dtype::Bf16, 3);
    let mut raw = fields(3, 0);
    raw.insert("pad_token_id".into(), json!([3, 4, 5]));
    raw.insert("hash_id".into(), json!([u64::MAX, 99, 101]));
    let p = plan(&c, &raw, &context()).unwrap();
    assert!(p.control_tensors.is_empty());
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    let frame =
        omni_native_runtime::task::block_on(graph_output::dense_fields(raw, &[]).unwrap().publish(
            Some(&out),
            "request".into(),
            Some("session".into()),
        ))
        .unwrap();
    let identities = [frame["pad_token_id"].clone(), frame["hash_id"].clone()];
    let frame = omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        frame,
        p,
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(frame["pad_token_id"], identities[0]);
    assert_eq!(frame["hash_id"], identities[1]);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0]["hash_id"].0.dtype, Dtype::U64);
    assert_eq!(
        seen[0]["hash_id"].1,
        [u64::MAX, 99, 101]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(seen[1].len(), 1);
}

#[test]
fn multiple_embedding_chunks_publish_identity_columns_once() {
    let c = config(Dtype::Bf16, 2048);
    let rows = c.chunk_rows().unwrap() + 1;
    let raw = fields(rows, 0);
    let p = plan(&c, &raw, &context()).unwrap();
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    let frame = omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        graph_output::fields(raw).unwrap(),
        p,
        &CancellationToken::new(),
    ))
    .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].len(), 1);
    assert_eq!(seen[1].len(), 1);
    assert_eq!(seen[2].len(), 2);
    assert_eq!(seen[0]["ext_emb"].0.shape, [rows - 1, 2048]);
    assert_eq!(seen[1]["ext_emb"].0.shape, [1, 2048]);
    assert_eq!(frame["ext_emb"][0]["value"]["shape"], json!([rows, 2048]));
    for name in ["pad_token_id", "hash_id"] {
        assert_eq!(frame[name][0]["value"]["shape"], json!([rows]));
        assert!(!frame[name][0]["value"]["source"].is_null());
    }
}

#[test]
fn actual_identity_frame_bounds_do_not_reject_large_capacity_small_requests() {
    let limit = omni_native_runtime::DEFAULT_MAX_FRAME_BYTES;
    let c = Config {
        max_rows: limit,
        max_bytes: limit * 8,
        ..config(Dtype::F64, 1)
    };
    c.validate().unwrap();
    let raw = fields(3, 0);
    let p = plan(&c, &raw, &context()).unwrap();
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        graph_output::fields(raw).unwrap(),
        p,
        &CancellationToken::new(),
    ))
    .unwrap();
    assert_eq!(seen.lock().unwrap()[0].len(), 1);
    assert_eq!(seen.lock().unwrap()[1].len(), 2);

    // Use the production controls encoder and prepare/output adapter with a
    // verified token vector, without constructing a multi-million-leaf JSON
    // fixture. The combined payload would exceed the real frame bound,
    // while each independent publication remains valid.
    let rows = limit / 16 + 1;
    let c = Config {
        max_rows: rows,
        max_bytes: rows * 8,
        ..c
    };
    let ids = vec![0i32; rows];
    let (controls, control_tensors) =
        super::controls(&ids, &Fields::new(), TensorOutputStorage::RequestTmp).unwrap();
    let p = Plan {
        ids,
        position: 0,
        controls,
        control_tensors,
        trace: None,
    };
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    let frame = omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        Fields::new(),
        p,
        &CancellationToken::new(),
    ))
    .unwrap();
    let seen=seen.lock().unwrap();
    assert_eq!(seen.len(),3); // two embedding chunks and one identity frame
    assert_eq!(seen[0].len(),1);assert_eq!(seen[1].len(),1);assert_eq!(seen[2].len(),2);
    for name in ["pad_token_id","hash_id"] {
        assert_eq!(frame[name][0]["value"]["shape"],json!([rows]));
        assert!(!frame[name][0]["value"]["source"].is_null());
    }

}

#[test]
fn direct_identity_bytes_match_original_inline_projection() {
    let ids = [0i32, 1, 17, i32::MAX];
    let (inline, _) = super::controls(&ids, &Fields::new(), TensorOutputStorage::Inline).unwrap();
    let (_, tensors) =
        super::controls(&ids, &Fields::new(), TensorOutputStorage::RequestTmp).unwrap();
    let mut original = serde_json::Map::from_iter([
        ("modality_count".into(), json!(1)),
        ("modality_offset".into(), json!(0)),
        ("modality_source_length".into(), json!(ids.len())),
    ]);
    for name in ["pad_token_id", "hash_id"] {
        original.insert(name.into(), json!(ids));
    }
    let original = graph_output::typed_fields(
        original,
        &[("pad_token_id", Dtype::I32), ("hash_id", Dtype::I32)],
    )
    .unwrap();
    assert_eq!(
        serde_json::to_vec(&inline).unwrap(),
        serde_json::to_vec(&original).unwrap()
    );
    // Original representation/encoder is the exact dtype and byte oracle.
    for name in ["pad_token_id", "hash_id"] {
        let allocation = serde_json::from_value(inline[name][0]["value"].clone()).unwrap();
        let (spec, bytes) = omni_flow_data_flow_v2::sdk::input::encode_inline(&allocation).unwrap();
        assert_eq!(tensors[name].spec, spec);
        assert_eq!(tensors[name].bytes, bytes);
    }
}

#[test]
fn cancellation_before_prepare_does_not_submit_any_output() {
    let c = config(Dtype::F32, 3);
    let raw = fields(2, 0);
    let p = plan(&c, &raw, &context()).unwrap();
    let seen = Arc::new(Mutex::new(vec![]));
    let out = output(Output {
        gate: Mutex::new(None),
        seen: seen.clone(),
        failure: false,
    });
    let cancel = CancellationToken::new();
    cancel.cancel();
    let error = omni_native_runtime::task::block_on(prepare(
        &c,
        &out,
        &context(),
        graph_output::fields(raw).unwrap(),
        p,
        &cancel,
    ))
    .unwrap_err();
    assert!(matches!(error, Error::Settled));
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn typed_tokens_keep_dense_history_plan_controls_and_bounds() {
    let cfg=config(Dtype::F32,4);let ctx=context();
    for count in [0,1,4096] {
        for storage in [TensorOutputStorage::RequestTmp,TensorOutputStorage::Inline] {
            let mut fields=fields(count,7);let ids=(0..count).map(|n|n as u32+3).collect::<Vec<_>>();
            let expected=super::plan(&cfg,&fields,&ctx,storage);fields.remove("full_text_ids");
            let actual=super::plan_typed(&cfg,&fields,&ctx,storage,&ids);
            match (expected,actual) {
                (Ok(a),Ok(b))=>{
                    assert_eq!(a.ids,b.ids);assert_eq!(a.position,b.position);assert_eq!(a.controls,b.controls);
                    assert_eq!(a.control_tensors.len(),b.control_tensors.len());
                    for (name,tensor) in a.control_tensors {assert_eq!(tensor.spec,b.control_tensors[&name].spec);assert_eq!(tensor.bytes,b.control_tensors[&name].bytes);}
                },
                (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
                _=>panic!("typed history plan mismatch"),
            }
        }
    }
}
