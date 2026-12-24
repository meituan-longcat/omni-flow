use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass]
#[derive(Default)]
pub struct NativeOpenAIStreamValidator(crate::openai::OpenAIStreamValidator);

#[pymethods]
impl NativeOpenAIStreamValidator {
    #[new]
    fn new() -> Self {
        Self::default()
    }
    fn observe(&mut self, line: &str) -> PyResult<Option<String>> {
        self.0.observe(line).map_err(PyValueError::new_err)
    }
    fn finish(&mut self) -> PyResult<()> {
        self.0.finish().map_err(PyValueError::new_err)
    }
}
