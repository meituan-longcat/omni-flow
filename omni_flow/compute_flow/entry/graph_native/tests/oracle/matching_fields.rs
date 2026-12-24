use super::*;
fn matching_fields(
    event: &DataEvent,
    required: impl IntoIterator<Item = impl AsRef<str>>,
) -> Fields {
    required
        .into_iter()
        .filter_map(|field| {
            event
                .payload
                .get(field.as_ref())
                .map(|v| (field.as_ref().to_owned(), v.clone()))
        })
        .collect()
}

pub(super) fn project(event:&DataEvent,required:&[String])->Fields {
    matching_fields(event,required)
}
