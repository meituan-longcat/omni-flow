//! Owned numerical adapter over the production request projection. It borrows
//! the original resources; no request map, slot allocator or publication owner.
use super::*;
use omni_flow_data_flow_v2::{service::models::ResourceGroupKind, weight_share::Dtype};
use std::collections::BTreeMap;

/// Explicit source semantics for deterministic numerical implementations.
#[derive(Clone)]
pub(crate) struct NativeSampleSchema {
    pub(crate) identity_fields: Option<(String, String)>,
    pub(crate) embedding_field: Option<String>,
    pub(crate) input_fields: Vec<String>,
}

fn numerical_bytes(
    dtype: Dtype,
    shape: &[usize],
    identity: Option<u64>,
) -> NativeResult<Arc<[u8]>> {
    let spec = omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(dtype, shape.to_vec());
    let bytes = spec.byte_len()?;
    let mut output = vec![0u8; bytes];
    if let Some(value) = identity {
        if shape.iter().product::<usize>() != 1 {
            return Err(native_invalid(
                "mock identity requires one scalar per output row",
            ));
        }
        let encoded = match dtype {
            Dtype::I32 => i32::try_from(value)
                .map_err(|_| native_invalid("mock identity exceeds i32"))?
                .to_ne_bytes()
                .to_vec(),
            Dtype::I64 => i64::try_from(value)
                .map_err(|_| native_invalid("mock identity exceeds i64"))?
                .to_ne_bytes()
                .to_vec(),
            Dtype::U32 => u32::try_from(value)
                .map_err(|_| native_invalid("mock identity exceeds u32"))?
                .to_ne_bytes()
                .to_vec(),
            Dtype::U64 => value.to_ne_bytes().to_vec(),
            _ => {
                return Err(native_invalid(
                    "mock identity requires declared 32/64-bit integer field",
                ))
            }
        };
        output.copy_from_slice(&encoded);
    }
    Ok(output.into())
}

/// Preserve the original binding, accepted cursor, publication-plan and output
/// notification algorithms. The deterministic computation is async sleep and
/// dense numerical bytes. It does not claim that model KV contents were written.
pub(crate) async fn step_owned(
    state: Arc<PreparedRequestState>,
    begin: usize,
    count: usize,
    token: Option<u64>,
    delay: std::time::Duration,
    kv_enabled: bool,
    schema: &NativeSampleSchema,
) -> Result<SchedulerOutput, Failure> {
    state.ensure_completion_confirmed_failure()?;
    if state.plan.restore.is_some()
        || state
            .plan
            .outputs
            .iter()
            .any(|group| group.name == "state_checkpoint")
        || state.plan.writers.iter().any(|writer| {
            writer
                .resource_group
                .as_ref()
                .is_some_and(|group| group.kind != ResourceGroupKind::TokenPages)
        })
    {
        return Err(native_invalid("native numerical adapter supports token-page resources without recurrent/checkpoint layouts").into());
    }
    if state.plan.outputs.iter().any(|group| {
        group.name != "primary"
            && schema
                .identity_fields
                .as_ref()
                .is_some_and(|(ids, hashes)| {
                    group.names.iter().any(|name| name == ids || name == hashes)
                })
    }) {
        return Err(
            native_invalid("identity output must use the admitted primary sample group").into(),
        );
    }
    let context = state
        .resources
        .lock()
        .context
        .ok_or_else(authority_changed_owned)?;
    let stop = checked_end_owned(begin, count)?;
    let first = begin / context.page_size;
    let page_stop = if count == 0 {
        first
    } else {
        stop / context.page_size + usize::from(stop % context.page_size != 0)
    };
    let all_slots = state.token_slots();
    let slots = if kv_enabled {
        all_slots
            .get(first..page_stop)
            .ok_or_else(authority_changed_owned)?
            .to_vec()
    } else {
        Vec::new()
    };
    let mut batch = prepare_native(
        vec![state.clone()],
        vec![(begin, count)],
        vec![slots],
        context.rank,
        context.device_label(),
        context.page_size,
        false,
        kv_enabled,
        state.progress_owned()?,
    )?;
    let stream = (!context.host).then_some(context.stream);
    let owners = batch
        .rows
        .iter()
        .map(|row| row.activations.iter().map(|_| None).collect())
        .collect();
    batch.bind_native(stream, owners)?;
    // Original selected history readers still import/claim on this same borrow.
    // No Python numerical view needs to be materialized for a deterministic body.
    // Match the production numerical driver: prepare declared compute inputs,
    // never output-only or content-identity columns exported in the snapshot.
    let names = &schema.input_fields;
    let history_end = stop.min(state.plan.prefill_len);
    if begin < history_end && !names.is_empty() {
        let outcome = batch.rows[0]
            ._borrowed
            .as_mut()
            .ok_or_else(authority_changed_owned)?
            .prepare_history_owned(names, begin..history_end)
            .await;
        if !outcome.physical_confirmed {
            mark_unknown(&state, "native numerical history input fence unconfirmed");
        }
        outcome.result?;
    }
    // A cancel signal never drops this accepted numerical body or its copies.
    omni_native_runtime::io::sleep(delay)
        .await
        .map_err(|error| native_operation(format!("native numerical timer failed: {error}")))?;
    batch.accept_native(vec![true])?;
    for group_index in 0..state.plan.outputs.len() {
        let group = &state.plan.outputs[group_index];
        let (start, rows) = if group.name == "primary" {
            match token {
                Some(_) => (
                    stop.checked_sub(state.plan.prefill_len)
                        .ok_or_else(authority_changed_owned)?,
                    1,
                ),
                None => continue,
            }
        } else {
            (
                begin
                    .checked_sub(state.plan.prefix_len)
                    .ok_or_else(authority_changed_owned)?,
                count,
            )
        };
        if rows == 0 {
            continue;
        }
        let mut sources = BTreeMap::new();
        for (name, view) in &group.fields {
            if group.field_writers.get(name) != Some(&context.rank) {
                continue;
            }
            let mut shape = vec![rows];
            shape.extend_from_slice(&view.spec.shape[1..]);
            let identity = schema
                .identity_fields
                .as_ref()
                .is_some_and(|(ids, hashes)| name == ids || name == hashes);
            let scalar =
                if identity {
                    Some(token.ok_or_else(|| {
                        native_invalid("identity output requires a sampled token")
                    })?)
                } else {
                    None
                };
            sources.insert(
                name.clone(),
                numerical_bytes(view.spec.dtype, &shape, scalar)?,
            );
        }
        let projection = batch.rows[0]
            ._borrowed
            .as_mut()
            .ok_or_else(authority_changed_owned)?
            .projection();
        let result = projection
            .write_native_group_owned(context.rank, group_index, start, rows, sources, stream)
            .await;
        if projection.native_output_unconfirmed_owned() {
            mark_unknown(&state, "native numerical output copy fence unconfirmed");
        }
        result?;
        if group.name != "primary" {
            let destination = if schema
                .embedding_field
                .as_deref()
                .is_some_and(|field| group.names.iter().any(|name| name == field))
            {
                NumericalOutputDestination::HiddenStates
            } else {
                NumericalOutputDestination::CustomizedInfo
            };
            for name in &group.names {
                state
                    .resources
                    .lock()
                    .forward
                    .output_destinations
                    .insert(name.clone(), destination.clone());
            }
        }
    }
    let errors = batch.submit_local_native(stream)?;
    // This adapter is bound to one actual native worker. TP layouts are rejected
    // at startup; no synthetic all-rank agreement substitutes for a collective.
    batch.finish_publication_owned_native(vec![errors])?;
    take_scheduler_output_owned(&state).map_err(Failure::from)
}

pub(crate) fn mark_unknown(state: &PreparedRequestState, message: &str) {
    let mut resources = state.resources.lock();
    if resources.forward.copy_unknown.is_none() {
        resources.forward.copy_unknown = Some(CopyUnknown::Domain(Arc::new(CopyOutcome {
            result: Err(DataFlowError::Quarantined(message.into()).into()),
            physical: CopyPhysical::Unconfirmed,
        })));
    }
    drop(resources);
    state.close_compute_admission();
    state.notify_resources_changed_owned();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_numerical_identity_uses_declared_dtype_and_scalar_extent() {
        assert_eq!(
            &*numerical_bytes(Dtype::I32, &[1, 1], Some(256)).unwrap(),
            &256i32.to_ne_bytes()
        );
        assert_eq!(
            &*numerical_bytes(Dtype::U64, &[1], Some(u64::MAX)).unwrap(),
            &u64::MAX.to_ne_bytes()
        );
        assert!(numerical_bytes(Dtype::I32, &[2, 1], Some(1)).is_err());
        assert!(numerical_bytes(Dtype::I32, &[1], Some(u64::MAX)).is_err());
        assert!(numerical_bytes(Dtype::Bf16, &[1], Some(1)).is_err());
    }
    #[test]
    fn fake_hidden_is_dense_zero_data_with_exact_declared_extent() {
        let bytes = numerical_bytes(Dtype::Bf16, &[1, 4096], None).unwrap();
        assert_eq!(bytes.len(), 8192);
        assert!(bytes.iter().all(|byte| *byte == 0));
    }
}
