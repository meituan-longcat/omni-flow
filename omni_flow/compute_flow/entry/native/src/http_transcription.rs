//! Multipart transcription decoding is bounded by the HTTP body's existing
//! byte limit. MIME parsing and base64 encoding never enter Python.
use crate::{Error,Result};
use serde_json::{Value,json};
use hyper::body::Bytes;
fn invalid(error:impl std::fmt::Display)->Error {Error::Protocol(error.to_string())}
pub async fn payload(content_type:&str,body:Bytes)->Result<Value> {
    let boundary=multer::parse_boundary(content_type).map_err(invalid)?;
    let stream=futures_util::stream::once(async move {Ok::<_,std::convert::Infallible>(body)});
    let mut multipart=multer::Multipart::new(stream,boundary);
    let mut fields=std::collections::HashMap::new();
    let mut audio=Bytes::new();let mut mime="audio/wav".to_owned();
    while let Some(field)=multipart.next_field().await.map_err(invalid)? {
        let name=field.name().unwrap_or("None").to_owned();
        if name=="file" {
            if let Some(content_type)=field.content_type(){mime=content_type.essence_str().into();}
            audio=field.bytes().await.map_err(invalid)?;
        } else {fields.insert(name,field.text().await.map_err(invalid)?);}
    }
    if audio.is_empty(){return Err(invalid("file is required"));}
    let model=fields.get("model").map(String::as_str).unwrap_or("").trim();
    if model.is_empty(){return Err(invalid("model is required"));}
    let temperature=fields.get("temperature").filter(|value|!value.is_empty()).map(|value|value.parse::<f64>()).transpose().map_err(invalid)?.unwrap_or(0.);
    if !temperature.is_finite(){return Err(invalid("temperature must be finite"));}
    let max_tokens=fields.get("max_new_tokens").filter(|value|!value.is_empty()).map(|value|value.parse::<i64>()).transpose().map_err(invalid)?.unwrap_or(512);
    let mut request=json!({"model":model,"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":format!("data:{mime};base64,{}",base64::encode(&audio))}}]}],
        "language":fields.get("language").map(String::as_str).unwrap_or(""),"task":"transcribe",
        "sampling_params":{"temperature":temperature,"max_new_tokens":max_tokens,"top_p":1.,"top_k":1}});
    if let Some(value)=fields.get("return_timestamps") {
        request["return_timestamps"]=Value::Bool(serde_json::from_str::<bool>(value)
            .map_err(|_|invalid("return_timestamps must be true or false"))?);
    }
    Ok(request)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(future)
    }
    #[test]
    fn quoted_boundary_and_binary_file_preserve_bytes() {
        let body=b"--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nasr\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xff\r\n--b--\r\n";
        let value=block_on(payload("multipart/form-data; boundary=\"b\"",Bytes::from_static(body))).unwrap();
        assert_eq!(value["model"],"asr");
        assert_eq!(value["messages"][0]["content"][0]["audio_url"]["url"],"data:audio/wav;base64,AP8=");
        assert_eq!(value["sampling_params"]["max_new_tokens"],512);
    }
    #[test]
    fn optional_timestamp_flag_is_preserved_and_strictly_typed() {
        for (flag,expected) in [("true",Some(true)),("false",Some(false)),("1",None),("yes",None)] {
            let body=format!("--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nasr\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nx\r\n--b\r\nContent-Disposition: form-data; name=\"return_timestamps\"\r\n\r\n{flag}\r\n--b--\r\n");
            let result=block_on(payload("multipart/form-data; boundary=b",Bytes::from(body)));
            match expected {Some(value)=>assert_eq!(result.unwrap()["return_timestamps"],value),None=>assert!(result.is_err())}
        }
    }
    #[test]
    fn missing_boundary_and_missing_file_fail() {
        assert!(block_on(payload("multipart/form-data",Bytes::new())).is_err());
        assert!(block_on(payload("multipart/form-data; boundary=b",Bytes::from_static(b"--b--\r\n"))).is_err());
    }
}
