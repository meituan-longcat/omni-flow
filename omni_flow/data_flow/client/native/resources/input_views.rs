//! One native owner for checked local input handles across request/device groups.
//! Tensor construction remains in the caller's compute business lane.
use super::*;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Source {
    owner: omni_flow_data_flow_v2::lifecycle::OwnerToken,
    request: u64,
    name: String,
}

fn group_sources(sources: Vec<(Source, String)>, owner: omni_flow_data_flow_v2::lifecycle::OwnerToken)
    -> Result<BTreeMap<(u64, String), Vec<(usize, String)>>>
{
    let mut groups = BTreeMap::new();
    for (index, (source, device)) in sources.into_iter().enumerate() {
        if source.owner != owner {
            return Err(invalid("cross-owner tensors require copy_output_to_input before access"));
        }
        groups.entry((source.request, device)).or_insert_with(Vec::new).push((index, source.name));
    }
    Ok(groups)
}

pub(super) async fn resolve(resources: NativeResources, sources_json: String) -> Result<Vec<ResourceTensor>> {
            let sources: Vec<(Source, String)> = serde_json::from_str(&sources_json)?;
            resolve_typed(resources,sources).await
}

pub(super) async fn resolve_captured(resources:NativeResources,sources:Vec<(Value,String)>)->Result<Vec<ResourceTensor>> {
    let sources=sources.into_iter().map(|(source,device)|Ok((serde_json::from_value(source)?,device))).collect::<Result<Vec<_>>>()?;
    resolve_typed(resources,sources).await
}

async fn resolve_typed(resources:NativeResources,sources:Vec<(Source,String)>)->Result<Vec<ResourceTensor>> {
            resources.check()?;
            let count = sources.len();
            // Validate the complete batch before acquiring any native views.
            let groups = group_sources(sources, resources.client.owner()?)?;
            let mut result = (0..count).map(|_| None).collect::<Vec<_>>();
            for ((request, device), entries) in groups {
                let names = entries.iter().map(|(_, name)| name.clone()).collect();
                let handles = resources.get_outputs_owned(request, names, &device).await?;
                if handles.len() != entries.len() {
                    return Err(invalid("input handle count changed"));
                }
                for ((index, _), handle) in entries.into_iter().zip(handles) {
                    result[index] = Some(handle);
                }
            }
            result.into_iter().map(|item| item.ok_or_else(|| invalid("missing input handle")))
                .collect::<Result<Vec<ResourceTensor>>>()
}

pub(super) fn into_python(values: Vec<ResourceTensor>, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let values = values.into_iter().map(|value| Py::new(py, value)).collect::<PyResult<Vec<_>>>()?;
    Ok(pyo3::types::PyList::new(py, values)?.unbind().into_any())
}

pub(super) fn start(resources: NativeResources, py: Python<'_>, event_loop: Py<PyAny>,
    port: &omni_native_runtime::bindings::future::NativeCompletionPort, sources_json: String)
    -> PyResult<Py<PyAny>>
{
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py, event_loop, port,
        resolve(resources, sources_json), into_python, error, || Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn owner(id: u64) -> omni_flow_data_flow_v2::lifecycle::OwnerToken {
        serde_json::from_value(json!({"epoch": 1, "id": id})).unwrap()
    }
    fn source(request: u64, name: &str) -> Source {
        Source { owner: owner(2), request, name: name.into() }
    }
    #[test]
    fn groups_preserve_input_indices_and_duplicate_names() {
        let groups = group_sources(vec![(source(7,"a"),"cpu".into()),
            (source(8,"b"),"cpu".into()),(source(7,"a"),"cpu".into()),
            (source(7,"c"),"cuda:0".into())], owner(2)).unwrap();
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[&(7,"cpu".into())], vec![(0,"a".into()),(2,"a".into())]);
    }
    #[test]
    fn rejects_foreign_owner_before_io() {
        assert!(group_sources(vec![(source(7,"a"),"cpu".into())],owner(3)).is_err());
    }
}
