//! Python value validation at the Rust planner boundary. Booleans are not IDs.
use pyo3::{prelude::*,types::{PyBool,PyInt},exceptions::{PyTypeError,PyValueError}};

pub fn integer(value:&Bound<'_,PyAny>,field:&str)->PyResult<u64> {
    if !value.is_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{field} must contain integer IDs or counts, not booleans")));
    }
    value.extract().map_err(|_|PyValueError::new_err(format!("{field} must be non-negative and fit u64")))
}
pub fn count(value:&Bound<'_,PyAny>,field:&str)->PyResult<usize> {
    usize::try_from(integer(value,field)?).map_err(|_|PyValueError::new_err(format!("{field} count overflow")))
}
pub fn ids(values:&Bound<'_,PyAny>,field:&str)->PyResult<Vec<u64>> {
    values.try_iter()?.map(|value|integer(&value?,field)).collect()
}
pub fn optional(value:Option<&Bound<'_,PyAny>>,field:&str)->PyResult<Option<u64>> {
    value.map(|value|integer(value,field)).transpose()
}
pub fn slots(values:&Bound<'_,PyAny>,field:&str)->PyResult<Vec<u32>> {
    ids(values,field)?.into_iter().map(|value|u32::try_from(value)
        .map_err(|_|PyValueError::new_err(format!("{field} slot overflow")))).collect()
}

#[pyfunction]
#[pyo3(signature=(read_page_ids, cow_source_page_id, private_pages))]
pub fn validate_allocation_intent(read_page_ids:&Bound<'_,PyAny>,cow_source_page_id:Option<&Bound<'_,PyAny>>,
    private_pages:&Bound<'_,PyAny>)->PyResult<(Vec<u64>,Option<u64>,usize)> {
    Ok((ids(read_page_ids,"read_page_ids")?,optional(cow_source_page_id,"cow_source_page_id integer ID or None")?,
        count(private_pages,"private_pages")?))
}
