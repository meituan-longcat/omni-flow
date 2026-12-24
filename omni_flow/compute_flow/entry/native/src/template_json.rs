//! Hugging Face's tojson filter uses json.dumps, not HTML-safe Jinja JSON.
use minijinja::value::{Kwargs, Rest};
use minijinja::{Error, ErrorKind, Value};
use serde_json::Value as Json;

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.to_owned())
}

pub(crate) fn tojson(value: Value, rest: Rest<Value>) -> Result<String, Error> {
    let (args, kwargs): (&[Value], Kwargs) = minijinja::value::from_args(&rest)?;
    if args.len() > 4 {
        return Err(ErrorKind::TooManyArguments.into());
    }
    let option = |index: usize, name: &str| -> Result<Value, Error> {
        let named = kwargs.get::<Option<Value>>(name)?;
        if let Some(positional) = args.get(index) {
            if named.is_some() {
                return Err(invalid("duplicate tojson argument"));
            }
            Ok(positional.clone())
        } else {
            Ok(named.unwrap_or(Value::UNDEFINED))
        }
    };
    let ascii = option(0, "ensure_ascii")?.is_true();
    let indent = option(1, "indent")?;
    let indent = if indent.is_undefined() || indent.is_none() {
        None
    } else if let Some(s) = indent.as_str() {
        Some(s.to_string())
    } else {
        Some(" ".repeat(i64::try_from(indent)?.max(0) as usize))
    };
    let separators = option(2, "separators")?;
    let sort_keys = option(3, "sort_keys")?.is_true();
    kwargs.assert_all_used()?;
    let (item, key) = if separators.is_undefined() || separators.is_none() {
        (
            if indent.is_some() { "," } else { ", " }.to_string(),
            ": ".to_string(),
        )
    } else {
        let items = separators.try_iter()?.collect::<Vec<_>>();
        if items.len() != 2 {
            return Err(invalid("tojson separators require two strings"));
        }
        (
            items[0]
                .as_str()
                .ok_or_else(|| invalid("tojson separator must be a string"))?
                .to_string(),
            items[1]
                .as_str()
                .ok_or_else(|| invalid("tojson separator must be a string"))?
                .to_string(),
        )
    };
    let value = serde_json::to_value(value).map_err(|e| invalid(&e.to_string()))?;
    let format = Format {
        ascii,
        indent,
        item,
        key,
        sort_keys,
    };
    let mut output = String::new();
    format.write(&value, 0, &mut output);
    Ok(output)
}

struct Format {
    ascii: bool,
    indent: Option<String>,
    item: String,
    key: String,
    sort_keys: bool,
}
impl Format {
    fn string(&self, value: &str, out: &mut String) {
        let encoded = serde_json::to_string(value).expect("JSON string");
        if !self.ascii {
            out.push_str(&encoded);
            return;
        }
        use std::fmt::Write;
        for ch in encoded.chars() {
            if ch >= '\u{7f}' {
                for unit in ch.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}").unwrap();
                }
            } else {
                out.push(ch);
            }
        }
    }
    fn newline(&self, depth: usize, out: &mut String) {
        if let Some(indent) = &self.indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str(indent);
            }
        }
    }
    fn write(&self, value: &Json, depth: usize, out: &mut String) {
        match value {
            Json::String(s) => self.string(s, out),
            Json::Array(items) => {
                out.push('[');
                for (index, value) in items.iter().enumerate() {
                    if index != 0 {
                        out.push_str(&self.item);
                    }
                    self.newline(depth + 1, out);
                    self.write(value, depth + 1, out);
                }
                if !items.is_empty() {
                    self.newline(depth, out);
                }
                out.push(']');
            }
            Json::Object(items) => {
                let mut items = items.iter().collect::<Vec<_>>();
                if self.sort_keys {
                    items.sort_by(|(a, _), (b, _)| a.cmp(b));
                }
                out.push('{');
                for (index, (key, value)) in items.iter().enumerate() {
                    if index != 0 {
                        out.push_str(&self.item);
                    }
                    self.newline(depth + 1, out);
                    self.string(key, out);
                    out.push_str(&self.key);
                    self.write(value, depth + 1, out);
                }
                if !items.is_empty() {
                    self.newline(depth, out);
                }
                out.push('}');
            }
            Json::Number(n) if n.is_f64() => {
                // Rust/Python both use shortest round-trippable decimal, but
                // Python requires a signed, at-least-two-digit exponent.
                let raw = format!("{:?}", n.as_f64().unwrap());
                if let Some((mantissa, exponent)) = raw.split_once('e') {
                    let exponent: i32 = exponent.parse().unwrap();
                    out.push_str(&format!("{mantissa}e{exponent:+03}"));
                } else {
                    out.push_str(&raw);
                }
            }
            _ => out.push_str(&value.to_string()),
        }
    }
}

/// Stable request identity encoding, matching json.dumps(ensure_ascii=False).
pub(crate) fn request_json(value: &Json) -> String {
    let format = Format {
        ascii: false,
        indent: None,
        item: ", ".into(),
        key: ": ".into(),
        sort_keys: false,
    };
    let mut result = String::new();
    format.write(value, 0, &mut result);
    result
}

pub(crate) fn cache_json(value: &Json) -> String {
    let format = Format {
        ascii: true,
        indent: None,
        item: ",".into(),
        key: ":".into(),
        sort_keys: true,
    };
    let mut result = String::new();
    format.write(value, 0, &mut result);
    result
}

/// Compact sorted UTF-8 identity, matching encoder affinity JSON.
pub(crate) fn affinity_json(value: &Json) -> String {
    let format = Format {
        ascii: false,
        indent: None,
        item: ",".into(),
        key: ":".into(),
        sort_keys: true,
    };
    let mut result = String::new();
    format.write(value, 0, &mut result);
    result
}

pub(crate) fn sorted_json(value: &Json) -> String {
    let format = Format {
        ascii: true,
        indent: None,
        item: ", ".into(),
        key: ": ".into(),
        sort_keys: true,
    };
    let mut result = String::new();
    format.write(value, 0, &mut result);
    result
}

/// Python json.dumps defaults, retaining insertion order for prompt tokens.
pub(crate) fn prompt_json(value: &Json) -> String {
    let format = Format {
        ascii: true,
        indent: None,
        item: ", ".into(),
        key: ": ".into(),
        sort_keys: false,
    };
    let mut result = String::new();
    format.write(value, 0, &mut result);
    result
}
