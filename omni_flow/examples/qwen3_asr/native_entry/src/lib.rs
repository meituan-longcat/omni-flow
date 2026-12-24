//! ASR prompt and alignment policy; native graph IO and media framing are shared.
use omni_flow_compute_entry::{text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    multimodal::{self, Tokens},
    ParsedColumns, RequestContext, RequestParser,
};
use omni_flow_control::extensions::Registry;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: impl Into<String>) -> Error {
    Error::Protocol(s.into())
}
const LANGUAGES: &[(&str, &str)] = &[
    ("zh", "Chinese"),
    ("cn", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
    ("ro", "Romanian"),
];
fn language(value: Option<&Value>) -> Result<&'static str> {
    let value = match value {
        None | Some(Value::Null) => return Ok("English"),
        Some(Value::String(s)) if s.is_empty() => return Ok("English"),
        Some(Value::String(s)) => s.trim(),
        _ => return Err(invalid("language must be a string")),
    };
    LANGUAGES
        .iter()
        .find(|(code, name)| code.eq_ignore_ascii_case(value) || name.eq_ignore_ascii_case(value))
        .map(|(_, name)| *name)
        .ok_or_else(|| invalid(format!("unsupported ASR language: {value}")))
}
fn timestamps(request: &Map<String, Value>, language: &str) -> Result<bool> {
    let mut requested = None;
    for source in
        std::iter::once(request).chain(request.get("input_extra_infos").and_then(Value::as_object))
    {
        for key in ["return_timestamps", "return_time_stamps"] {
            if let Some(value) = source.get(key).filter(|v| !v.is_null()) {
                let flag = value
                    .as_bool()
                    .ok_or_else(|| invalid("return_timestamps must be a JSON boolean"))?;
                if requested.is_some_and(|v| v != flag) {
                    return Err(invalid("conflicting timestamp request flags"));
                }
                requested = Some(flag);
            }
        }
    }
    let requested = requested.unwrap_or(false);
    if requested
        && ![
            "Chinese",
            "English",
            "Cantonese",
            "French",
            "German",
            "Italian",
            "Japanese",
            "Korean",
            "Portuguese",
            "Russian",
            "Spanish",
        ]
        .contains(&language)
    {
        return Err(invalid(format!(
            "forced aligner does not support {language}"
        )));
    }
    Ok(requested)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    tokenizer: text_request::Config,
    modality_tokens: Tokens,
}
struct Parser {
    text: text_request::Parser,
    tokens: Tokens,
}
fn prepare_asr_request(
    fields: &mut Map<String, Value>,
) -> Result<(Map<String, Value>, bool, &'static str)> {
    let raw = fields
        .remove("input_request")
        .ok_or_else(|| invalid("missing input_request"))?;
    let raw = match raw {
        Value::String(s) => serde_json::from_str(&s).map_err(|e| invalid(e.to_string()))?,
        v => v,
    };
    let mut request = omni_flow_compute_entry::chat_request::normalize(
        raw.as_object()
            .ok_or_else(|| invalid("request must be an object"))?,
    )?;
    let lang = language(request.get("language"))?;
    let requested = timestamps(&request, lang)?;
    let sampling = request
        .get_mut("sampling_params")
        .unwrap()
        .as_object_mut()
        .unwrap();
    let temperature = sampling
        .get("temperature")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                .ok_or_else(|| invalid("temperature must be numeric"))
        })
        .transpose()?
        .unwrap_or(0.);
    if temperature == 0. {
        sampling.insert("temperature".into(), json!(0.01));
    }
    sampling.entry("top_p").or_insert(json!(1.0));
    request.insert("raw_text".into(), json!(false));
    request
        .entry("chat_template_kwargs")
        .or_insert(json!({}))
        .as_object_mut()
        .ok_or_else(|| invalid("chat_template_kwargs must be an object"))?
        .insert("language".into(), json!(lang));
    Ok((request, requested, lang))
}

impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(
        &self,
        mut fields: Map<String, Value>,
        _context: &RequestContext,
    ) -> Result<Vec<ParsedColumns>> {
        let (request, requested, language) = prepare_asr_request(&mut fields)?;
        fields.insert("input_request".into(), json!(request));
        let (prepared, ids) = self.text.prepare_tokens_with_media(fields, true)?;
        let mut frames = multimodal::frames_typed(prepared, ids, &self.tokens)?;
        let control = &mut frames.last_mut().unwrap().fields;
        if requested && (control["audio_count"] != 1 || control["modality_count"] != 1) {
            return Err(invalid("ASR timestamps require exactly one audio clip"));
        }
        control.insert("return_timestamps".into(), json!(requested));
        control.insert("alignment_language".into(), json!(language));
        Ok(frames)
    }

    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let (request, requested, language) = prepare_asr_request(&mut fields)?;
        fields.insert("input_request".into(), json!(request));
        let mut frames = multimodal::frames(self.text.prepare(fields, true)?, &self.tokens)?;
        let control = frames.last_mut().unwrap();
        if requested && (control["audio_count"] != 1 || control["modality_count"] != 1) {
            return Err(invalid("ASR timestamps require exactly one audio clip"));
        }
        control.insert("return_timestamps".into(), json!(requested));
        control.insert("alignment_language".into(), json!(language));
        Ok(frames)
    }
}
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register_with_context("qwen3_asr.parse_request",Arc::new(|config,context| {
        let mut config:Config=serde_json::from_value(config).map_err(|e|omni_flow_control::Error::Protocol(e.to_string()))?;
        config.modality_tokens.validate().map_err(|e|omni_flow_control::Error::Protocol(e.to_string()))?;
        config.tokenizer.chat_template=Some("<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage {{language}}<asr_text>".into());
        config.tokenizer.chat_templates.clear();
        config.tokenizer.content_formats=std::collections::HashMap::from([("chat".into(),"openai".into())]);
        let text=text_request::Parser::new(config.tokenizer).map_err(|e|omni_flow_control::Error::Protocol(e.to_string()))?;
        omni_flow_compute_entry_graph::implementation_with_context(Arc::new(Parser {text,tokens:config.modality_tokens}),context)
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn languages_and_alignment_flags() {
        for (code, name) in LANGUAGES {
            assert_eq!(language(Some(&json!(code))).unwrap(), *name);
            assert_eq!(language(Some(&json!(name))).unwrap(), *name);
        }
        assert_eq!(language(Some(&json!(" ZH "))).unwrap(), "Chinese");
        for value in [json!("unknown"), json!(1), json!(" ")] {
            assert!(language(Some(&value)).is_err());
        }
        assert!(timestamps(
            json!({"return_timestamps":true}).as_object().unwrap(),
            "Chinese"
        )
        .unwrap());
        for request in [
            json!({"return_timestamps":1}),
            json!({"return_timestamps":true,"input_extra_infos":{"return_time_stamps":false}}),
        ] {
            assert!(timestamps(request.as_object().unwrap(), "English").is_err());
        }
        assert!(timestamps(
            json!({"return_timestamps":true}).as_object().unwrap(),
            "Arabic"
        )
        .is_err());
    }
}
