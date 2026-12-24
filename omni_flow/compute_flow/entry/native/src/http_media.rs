//! Native file-to-media conversion. Filesystem syscalls use the shared native IO
//! lane; the owned future is awaited through physical completion before ACK.
use crate::{Error, Result};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
pub fn validate(types: &HashMap<String, String>) -> Result<()> {
    if types.iter().any(|(extension, mime)| {
        extension.is_empty()
            || extension.starts_with('.')
            || !["image/", "audio/", "video/"]
                .iter()
                .any(|prefix| mime.starts_with(prefix))
    }) {
        return Err(Error::Protocol(
            "media file types require extensions and image/audio/video MIME types".into(),
        ));
    }
    Ok(())
}
pub async fn load(candidates: Vec<String>, types: HashMap<String, String>) -> Result<Vec<Value>> {
    load_with_default(candidates, types, None).await
}
/// Optional MIME fallback is an input contract for generated files without a
/// known extension; it does not inspect checkpoint or request identity.
pub async fn load_with_default(
    candidates: Vec<String>,
    types: HashMap<String, String>,
    default_mime: Option<String>,
) -> Result<Vec<Value>> {
    validate(&types)?;
    if let Some(mime) = &default_mime {
        if !["image/", "audio/", "video/"]
            .iter()
            .any(|prefix| mime.starts_with(prefix))
        {
            return Err(Error::Protocol(
                "default media MIME type must be image/audio/video".into(),
            ));
        }
    }
    if candidates.is_empty() {
        return Ok(vec![]);
    }
    let files = omni_native_runtime::io::submit_blocking(
        move || -> std::io::Result<Vec<(String, Vec<u8>)>> {
            let mut files = vec![];
            for candidate in candidates {
                let path = Path::new(candidate.strip_prefix("file://").unwrap_or(&candidate));
                let mime = path
                    .extension()
                    .and_then(|v| v.to_str())
                    .and_then(|ext| types.get(&ext.to_lowercase()))
                    .or(default_mime.as_ref());
                let Some(mime) = mime else { continue };
                // Preserve missing/non-file omission; a failed read of a published
                // file is an error, not a successful empty media response.
                if !path.is_file() {
                    continue;
                }
                files.push((mime.clone(), std::fs::read(path)?));
            }
            Ok(files)
        },
    )
    .map_err(|e| Error::Runtime(e.to_string()))?
    .await
    .ok_or_else(|| Error::Runtime("media file IO owner stopped".into()))?
    .map_err(|e| Error::Runtime(e.to_string()))?;
    omni_native_runtime::task::submit_cpu(move || {
        files
            .into_iter()
            .map(|(mime, bytes)| {
                let kind = if mime.starts_with("image/") {
                    "image_url"
                } else if mime.starts_with("audio/") {
                    "audio_url"
                } else {
                    "video_url"
                };
                let url = format!("data:{mime};base64,{}", base64::encode(bytes));
                json!({"type":kind,kind:{"url":url}})
            })
            .collect()
    })
    .map_err(|e| Error::Runtime(e.into()))?
    .await
    .ok_or_else(|| Error::Runtime("media encoding owner stopped".into()))
}

/// Startup-frozen equivalent of the default Entry media loader. The policy is
/// shared by the HTTP route; neither MIME tables nor home mappings are rebuilt
/// for individual frames. Custom media transforms are a separate typed binding.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DefaultMediaPolicy {
    pub types: HashMap<String,String>,
    pub suffixes: HashMap<String,String>,
    pub encodings: Vec<String>,
    pub homes: HashMap<String,String>,
}
impl DefaultMediaPolicy {
    pub fn validate(&self)->Result<()> {
        if self.types.iter().any(|(ext,mime)|!ext.starts_with('.') ||
            !(mime.starts_with("image/") || mime.starts_with("video/")))
            || self.suffixes.keys().any(|ext|!ext.starts_with('.'))
            || self.encodings.iter().any(|ext|!ext.starts_with('.')) {
            return Err(Error::Protocol("invalid default media MIME policy".into()));
        }
        // Reject invalid declarations before accepting inference requests.
        for ext in self.suffixes.keys() {
            let mut value=format!("file{ext}");let mut visited=std::collections::HashSet::new();
            loop {let (base,ext)=split_extension(&value);
                let Some(suffix)=self.suffixes.get(ext) else {break;};
                if !visited.insert(ext.to_owned()) {return Err(Error::Protocol("cyclic media MIME suffix policy".into()));}
                value=format!("{base}{suffix}");
            }
        }
        Ok(())
    }
    fn expand_home(&self,path:&str)->std::io::Result<std::path::PathBuf> {
        if let Some(rest)=path.strip_prefix('~') {
            let (user,tail)=rest.split_once('/').map_or((rest,""),|(user,tail)|(user,tail));
            let system_home;
            let home=if let Some(home)=self.homes.get(user) {Some(home.as_str())} else {
                system_home=user_home(user);system_home.as_deref()
            };
            if let Some(home)=home {
                return Ok(if rest.contains('/') {Path::new(&format!("{}/{tail}",home.trim_end_matches('/'))).to_owned()}
                    else {Path::new(home).to_owned()});
            }
            return Err(std::io::Error::other("Could not determine home directory."));
        }
        Ok(Path::new(path).to_owned())
    }
    fn guess<'a>(&'a self,name:&str)->Option<&'a str> {
        // mimetypes.guess_type first removes a URL scheme even when called
        // with a filename. A data: filename without a media slash is plain
        // text, so must not be accepted merely for its image extension.
        let name=if let Some((scheme,rest))=name.split_once(':') {
            if !scheme.is_empty() && !scheme.contains('/') {
                if scheme.eq_ignore_ascii_case("data") {return None;}
                rest
            }else{name}
        }else{name};
        let mut name=name.to_owned();
        loop {let (base,ext)=split_extension(&name);
            let Some(suffix)=self.suffixes.get(ext) else {break;};
            name=format!("{base}{suffix}");
        }
        let (base,ext)=split_extension(&name);
        let ext=if self.encodings.iter().any(|encoding|encoding==ext) {split_extension(base).1}else{ext};
        self.types.get(ext).or_else(||self.types.get(&ext.to_lowercase())).map(String::as_str)
    }
}
// Match pathlib expanduser for named/NSS users; no Python or startup-only
// passwd enumeration is needed. Unknown homes remain an explicit error.
#[cfg(unix)]
fn user_home(user:&str)->Option<String> {
    let name=std::ffi::CString::new(user).ok()?;
    let mut size=unsafe {libc::sysconf(libc::_SC_GETPW_R_SIZE_MAX)};
    if size<0 {size=16384;}
    let mut storage=vec![0u8;size as usize];
    loop {
        let mut pwd=std::mem::MaybeUninit::<libc::passwd>::uninit();let mut result=std::ptr::null_mut();
        let status=unsafe {libc::getpwnam_r(name.as_ptr(),pwd.as_mut_ptr(),storage.as_mut_ptr().cast(),storage.len(),&mut result)};
        if status==libc::ERANGE {storage.resize(storage.len().checked_mul(2)?,0);continue;}
        if status!=0 || result.is_null(){return None;}
        let pwd=unsafe {pwd.assume_init()};if pwd.pw_dir.is_null(){return None;}
        return Some(unsafe {std::ffi::CStr::from_ptr(pwd.pw_dir)}.to_string_lossy().into_owned());
    }
}
#[cfg(not(unix))]
fn user_home(_user:&str)->Option<String> {None}
fn split_extension(name:&str)->(&str,&str) {
    let Some(dot)=name.rfind('.') else {return (name,"");};
    if name[..dot].chars().all(|c|c=='.') {(name,"")}else{(&name[..dot],&name[dot..])}
}
fn media_candidates(value:&Value,output:&mut Vec<String>) {
    match value {
        Value::String(value)=>output.push(value.clone()),
        Value::Array(values)=>for value in values {media_candidates(value,output);},
        Value::Object(values)=>for value in values.values() {media_candidates(value,output);},
        _=>(),
    }
}
/// One result per original candidate, choosing its first usable nested value.
/// IO and encoding stay owned by the original native workers through completion.
pub async fn load_default(candidates:Vec<String>,policy:std::sync::Arc<DefaultMediaPolicy>)->Result<Vec<Value>> {
    if candidates.is_empty(){return Ok(vec![]);}
    let files=omni_native_runtime::io::submit_blocking(move || -> std::io::Result<Vec<(String,String,Option<Vec<u8>>)>> {
        let mut selected=vec![];
        for original in candidates {
            let value=serde_json::from_str(&original).unwrap_or(Value::String(original));
            let mut candidates=vec![];media_candidates(&value,&mut candidates);
            for candidate in candidates {
                if candidate.starts_with("data:image/") || candidate.starts_with("data:video/") {
                    let kind=if candidate.starts_with("data:video/"){"video_url"}else{"image_url"};
                    selected.push((kind.into(),candidate,None));break;
                }
                let path=policy.expand_home(candidate.strip_prefix("file://").unwrap_or(&candidate))?;
                if !path.is_file(){continue;}
                let Some(mime)=path.file_name().and_then(|name|name.to_str()).and_then(|name|policy.guess(name)) else {continue;};
                let kind=if mime.starts_with("video/"){"video_url"}else{"image_url"};
                selected.push((kind.into(),mime.to_owned(),Some(std::fs::read(path)?)));break;
            }
        }
        Ok(selected)
    }).map_err(|e|Error::Runtime(e.to_string()))?.await
        .ok_or_else(||Error::Runtime("default media IO owner stopped".into()))?.map_err(|e|Error::Runtime(e.to_string()))?;
    omni_native_runtime::task::submit_cpu(move ||files.into_iter().map(|(kind,value,bytes)| {
        let url=match bytes {Some(bytes)=>format!("data:{value};base64,{}",base64::encode(bytes)),None=>value};
        json!({"type":kind,kind:{"url":url}})
    }).collect()).map_err(|e|Error::Runtime(e.into()))?.await
        .ok_or_else(||Error::Runtime("default media encoding owner stopped".into()))
}
