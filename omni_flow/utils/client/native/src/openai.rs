//! OpenAI wire validation, independent of normalized graph result projection.
use serde_json::Value;

#[derive(Default)]
pub struct OpenAIStreamValidator {
    done: bool,
    failed: Option<String>,
}
impl OpenAIStreamValidator {
    pub fn observe(&mut self, line: &str) -> Result<Option<String>, String> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        let result = self.observe_inner(line);
        if let Err(error) = &result {
            self.failed = Some(error.clone());
        }
        result
    }
    fn observe_inner(&mut self, line: &str) -> Result<Option<String>, String> {
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') {
            return Ok(None);
        }
        let data = line
            .strip_prefix("data:")
            .ok_or("invalid OpenAI SSE field")?
            .trim();
        if self.done {
            return Err("non-empty data after SSE [DONE]".into());
        }
        if data == "[DONE]" {
            self.done = true;
            return Ok(None);
        }
        let event: Value =
            serde_json::from_str(data).map_err(|e| format!("invalid OpenAI event: {e}"))?;
        let event = event
            .as_object()
            .ok_or("OpenAI stream event must be an object")?;
        if let Some(error) = event.get("error") {
            return Err(format!("OpenAI server error: {error}"));
        }
        if !event.contains_key("choices") && !event.contains_key("usage") {
            return Err("unrecognized OpenAI stream event".into());
        }
        if let Some(usage) = event.get("usage") {
            if !usage.is_null() && !usage.is_object() {
                return Err("OpenAI usage must be an object".into());
            }
        }
        if let Some(choices) = event.get("choices") {
            let choices = choices
                .as_array()
                .ok_or("OpenAI choices must be an array")?;
            if choices.len() > 1 {
                return Err("client requires a single OpenAI choice".into());
            }
            for choice in choices {
                let choice = choice.as_object().ok_or("OpenAI choices must be objects")?;
                if let Some(reason) = choice.get("finish_reason") {
                    if !reason.is_null() && !reason.is_string() {
                        return Err("OpenAI finish_reason must be a string".into());
                    }
                }
                if let Some(delta) = choice.get("delta") {
                    let delta = delta.as_object().ok_or("OpenAI delta must be an object")?;
                    if let Some(content) = delta.get("content") {
                        if !(content.is_null()
                            || content.is_string()
                            || content
                                .as_array()
                                .is_some_and(|parts| parts.iter().all(Value::is_object)))
                        {
                            return Err("OpenAI content must be text or an array of objects".into());
                        }
                    }
                    if let Some(reasoning) = delta.get("reasoning_content") {
                        if !reasoning.is_null() && !reasoning.is_string() {
                            return Err("OpenAI reasoning_content must be a string".into());
                        }
                    }
                    if let Some(audio) = delta.get("audio") {
                        if !audio.is_null() && !audio.is_object() {
                            return Err("OpenAI audio must be an object".into());
                        }
                    }
                }
            }
        }
        Ok(Some(data.to_owned()))
    }
    pub fn finish(&mut self) -> Result<(), String> {
        if let Some(error) = &self.failed {
            return Err(error.clone());
        }
        if !self.done {
            let error = "OpenAI stream ended without [DONE]".to_owned();
            self.failed = Some(error.clone());
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn valid_media_and_terminal() {
        let mut stream = OpenAIStreamValidator::default();
        assert!(stream.observe(r#"data: {"choices":[{"delta":{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]}}]}"#).unwrap().is_some());
        stream.observe("data: [DONE]").unwrap();
        stream.observe(": heartbeat").unwrap();
        stream.finish().unwrap();
    }
    #[test]
    fn failures_stay_failed() {
        for line in [
            r#"data: {"error":{"message":"failed"}}"#,
            "data: []",
            "data: {",
            r#"data: {"choices":[{"delta":[]}]}"#,
        ] {
            let mut stream = OpenAIStreamValidator::default();
            assert!(stream.observe(line).is_err());
            assert!(stream.observe("data: [DONE]").is_err());
            assert!(stream.finish().is_err());
        }
        let mut stream = OpenAIStreamValidator::default();
        assert!(stream.finish().is_err());
        assert!(stream.observe("data: [DONE]").is_err());
        let mut stream = OpenAIStreamValidator::default();
        stream.observe("data: [DONE]").unwrap();
        assert!(stream.observe(r#"data: {"choices":[]}"#).is_err());
        assert!(stream.finish().is_err());
    }
}
