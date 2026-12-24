//! Immutable numerical verifier scratch. Selection follows the accepted path
//! on the original batch; this binding owns no request or checkpoint policy.
use super::*;
use omni_flow_data_flow_v2::tmp_param::TensorSpec;
use std::collections::BTreeMap;

struct VerifyPlane {
    name: String,
    tensor: Py<PyAny>,
    spec: TensorSpec,
}

#[pyclass(name = "NativeVerifierLayout", frozen)]
pub(crate) struct NativeVerifierLayout {
    pid: u32,
    planes: Vec<VerifyPlane>,
    rows: usize,
    steps: usize,
}

#[pymethods]
impl NativeVerifierLayout {
    /// Actual tensors have [physical scratch row, proposed step, state...]
    /// axes. Padding rows are declared explicitly by the numerical allocator.
    #[new]
    #[pyo3(signature = (planes, reserved_tail_rows=0, stream=None))]
    fn new(py: Python<'_>, planes: Vec<(String, Py<PyAny>)>, reserved_tail_rows: usize,
        stream: Option<u64>) -> PyResult<Self> {
        if planes.is_empty() || planes.len() > 4096 {
            return Err(PyValueError::new_err("verifier scratch requires a bounded nonempty field set"));
        }
        let mut names = HashSet::new();
        let mut geometry = None;
        let mut result = Vec::with_capacity(planes.len());
        for (name, tensor) in planes {
            if name.is_empty() || !names.insert(name.clone()) {
                return Err(PyValueError::new_err("verifier scratch fields must be nonempty and unique"));
            }
            let parsed = crate::grant::TensorCopy::capture(py, tensor.clone_ref(py), stream, false)?;
            let spec = parsed.pending_spec()?.clone();
            if spec.shape.len() < 2 || spec.shape[0] <= reserved_tail_rows || spec.shape[1] == 0 {
                return Err(PyValueError::new_err("verifier scratch requires usable row and step axes"));
            }
            let actual = (spec.shape[0] - reserved_tail_rows, spec.shape[1]);
            if geometry.is_some_and(|expected| expected != actual) {
                return Err(PyValueError::new_err("verifier scratch fields have inconsistent row/step geometry"));
            }
            geometry = Some(actual);
            result.push(VerifyPlane { name, tensor, spec });
        }
        let (rows, steps) = geometry.expect("nonempty planes checked");
        Ok(Self { pid: std::process::id(), planes: result, rows, steps })
    }
}

fn accepted_step(rows: usize, steps: usize, row: usize, path: &[usize], base: usize, end: usize) -> PyResult<usize> {
    if row >= rows || path.is_empty() || path.len() > steps
        || path.iter().any(|step| *step >= steps)
        || path.iter().copied().collect::<HashSet<_>>().len() != path.len() {
        return Err(PyValueError::new_err("verifier scratch requires a valid row and distinct accepted steps"));
    }
    let index = end.checked_sub(base).and_then(|count| count.checked_sub(1))
        .filter(|index| *index < path.len())
        .ok_or_else(|| PyValueError::new_err("checkpoint endpoint is outside the accepted path"))?;
    Ok(path[index])
}

impl NativeVerifierLayout {
    pub(crate) fn schema(&self) -> BTreeMap<String, TensorSpec> {
        self.planes.iter().map(|plane| (plane.name.clone(),
            TensorSpec::contiguous(plane.spec.dtype, plane.spec.shape[2..].to_vec()))).collect()
    }

    /// Borrow views only. The caller merges window/auxiliary fields, validates
    /// the full native schema, then installs sources on its original IO receipt
    /// before any copy can use these tensors. No cursor is advanced here.
    pub(crate) fn sources(&self, py: Python<'_>, row: usize, path: &[usize], base: usize,
        end: usize) -> PyResult<Vec<(String, Py<PyAny>)>> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err("verifier layout inherited across fork"));
        }
        let step = accepted_step(self.rows, self.steps, row, path, base, end)?;
        self.planes.iter().map(|plane| {
            let tensor = plane.tensor.bind(py);
            // Numerical pool replacement must be rebound explicitly. Never
            // continue using a resized plane with stale startup geometry.
            let shape: Vec<usize> = tensor.getattr("shape")?.extract()?;
            if shape != plane.spec.shape {
                return Err(PyValueError::new_err("verifier scratch shape changed after binding"));
            }
            Ok((plane.name.clone(), tensor.get_item((row, step))?.unbind()))
        }).collect()
    }

    /// Project only native-selected endpoints. The returned partial numerical
    /// fields must be merged with window/auxiliary state before capture; they
    /// cannot authorize a partial checkpoint publication.
    pub(crate) fn accepted_sources(&self, py: Python<'_>, batch: &NativeForwardBatch,
        scratch_rows: &[usize]) -> PyResult<Vec<(usize, usize, Vec<(String, Py<PyAny>)>)>> {
        if scratch_rows.len() != batch.rows.len() {
            return Err(PyValueError::new_err("verifier scratch rows must cover the original cohort"));
        }
        let plan = batch.checkpoint_plan()?;
        // Validate the whole plan before projecting even one numerical field.
        for &(index, end, _) in &plan {
            let row = batch.rows.get(index).ok_or_else(authority_changed)?;
            accepted_step(self.rows, self.steps, scratch_rows[index], &row.accepted_path, row.begin, end)?;
        }
        plan.into_iter().map(|(index, end, _)| {
            let row = &batch.rows[index];
            Ok((index, end, self.sources(py, scratch_rows[index], &row.accepted_path, row.begin, end)?))
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::accepted_step;

    #[test]
    fn accepted_tree_path_selects_actual_step() {
        assert_eq!(accepted_step(4, 8, 2, &[6, 1, 4], 64, 65).unwrap(), 6);
        assert_eq!(accepted_step(4, 8, 2, &[6, 1, 4], 64, 67).unwrap(), 4);
    }

    #[test]
    fn rejects_padding_duplicate_rejected_suffix_and_bad_endpoint() {
        assert!(accepted_step(4, 8, 4, &[1], 64, 65).is_err());
        assert!(accepted_step(4, 8, 0, &[1, 1], 64, 65).is_err());
        assert!(accepted_step(4, 8, 0, &[8], 64, 65).is_err());
        assert!(accepted_step(4, 8, 0, &[1], 64, 66).is_err());
        assert!(accepted_step(4, 8, 0, &[1], 64, 64).is_err());
        assert!(accepted_step(4, 8, 0, &[1], usize::MAX, 0).is_err());
    }
}
