//! Native image metadata IO. No Python callback or per-model resource owner.
use super::RequestContext;
use omni_flow_compute_entry::{Error, Result};
use omni_flow_data_flow_v2::sdk::blob::read_service::BlobReader;
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
fn size(bytes: Vec<u8>, apply_exif_orientation: bool) -> Option<(u32, u32)> {
    omni_flow_compute_entry::media_layout::image_dimensions_from_bytes(&bytes, apply_exif_orientation)
}
pub async fn image_size(
    source: String,
    reader: Option<&BlobReader>,
    context: &RequestContext,
) -> Result<Option<(u32, u32)>> {
    image_size_with_exif(source, reader, context, false).await
}
pub async fn image_size_with_exif(
    source: String,
    reader: Option<&BlobReader>,
    context: &RequestContext,
    apply_exif_orientation: bool,
) -> Result<Option<(u32, u32)>> {
    if source.starts_with("omniflow-media://") {
        let reader =
            reader.ok_or_else(|| invalid("media dimensions require a native BlobStore service"))?;
        // MM failures are never disguised as an unknown image size.
        let bytes = reader
            .read(&context.request_id, &context.session_id, &source)
            .await
            .map_err(invalid)?;
        return omni_native_runtime::task::submit_business_cpu(move || {
            size(bytes, apply_exif_orientation)
        })
            .map_err(invalid)?
            .await
            .ok_or_else(|| invalid("image header computation stopped"));
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        return Ok(None);
    }
    if source.starts_with("data:") {
        return omni_native_runtime::task::submit_business_cpu(move || {
            omni_flow_data_flow_v2::tmp_param::blob::decode_data_uri(&source)
                .ok()
                .flatten()
                .and_then(|(_, bytes)| size(bytes, apply_exif_orientation))
        })
        .map_err(invalid)?
        .await
        .ok_or_else(|| invalid("image header computation stopped"));
    }
    omni_native_runtime::io::submit_blocking(move || {
        let path = source.strip_prefix("file://").unwrap_or(&source);
        if apply_exif_orientation {
            if let Ok(bytes) = std::fs::read(path) {
                return size(bytes, true);
            }
        }
        let size = imagesize::size(path).ok()?;
        Some((
            u32::try_from(size.height).ok()?,
            u32::try_from(size.width).ok()?,
        ))
    })
    .map_err(invalid)?
    .await
    .ok_or_else(|| invalid("image metadata IO owner stopped"))
}
