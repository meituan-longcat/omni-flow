//! Declarative JSON WebSocket exchanges on the shared native session owner.
//! Explicit JSON bindings/cursor contracts preserve protocol causality without
//! Python callbacks. Socket lifetime, retries, deadlines and drain stay native.
use super::websocket::{
    force_transport_close, last_integer, physical_close, receive, row, send, Socket,
};
use crate::{now, Error, Record};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::sync::watch;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Match {
    #[serde(default)]
    pub equals: BTreeMap<String, Value>,
    #[serde(default)]
    pub bindings: BTreeMap<String, String>,
    #[serde(default)]
    pub one_of: BTreeMap<String, Vec<Value>>,
    #[serde(default)]
    pub nonempty: Vec<String>,
    #[serde(default)]
    pub capture: BTreeMap<String, String>,
    #[serde(default)]
    pub capture_integer: BTreeMap<String, String>,
    #[serde(default)]
    pub append_text: BTreeMap<String, String>,
    #[serde(default)]
    pub append_array: BTreeMap<String, String>,
    #[serde(default)]
    pub tag: Option<String>,
}
impl Match {
    fn matches(&self, value: &Value, vars: &BTreeMap<String, Value>) -> Result<bool, Error> {
        for (path, expected) in &self.equals {
            if value.pointer(path) != Some(expected) {
                return Ok(false);
            }
        }
        for (path, allowed) in &self.one_of {
            if !value.pointer(path).is_some_and(|v| allowed.contains(v)) {
                return Ok(false);
            }
        }
        for (path, name) in &self.bindings {
            if value.pointer(path)
                != Some(
                    vars.get(name)
                        .ok_or_else(|| format!("unbound script variable {name}"))?,
                )
            {
                return Ok(false);
            }
        }
        for path in &self.nonempty {
            if !value.pointer(path).is_some_and(|v| match v {
                Value::String(s) => !s.is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Null => false,
                _ => true,
            }) {
                return Ok(false);
            }
        }
        Ok(true)
    }
    fn apply(
        &self,
        value: &Value,
        at: u64,
        vars: &mut BTreeMap<String, Value>,
        record: &mut Record,
    ) -> Result<bool, Error> {
        if !self.matches(value, vars)? {
            return Ok(false);
        }
        for (name, path) in &self.capture {
            vars.insert(
                name.clone(),
                value
                    .pointer(path)
                    .ok_or("missing captured event field")?
                    .clone(),
            );
        }
        for (name, path) in &self.capture_integer {
            vars.insert(
                name.clone(),
                last_integer(value.pointer(path).ok_or("missing integer event field")?)?.into(),
            );
        }
        for (name, path) in &self.append_text {
            if let Some(data) = value.pointer(path) {
                let data = data.as_str().ok_or("invalid text field")?;
                let mut text = vars
                    .get(name)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                text.push_str(data);
                vars.insert(name.clone(), text.into());
            }
        }
        for (name, path) in &self.append_array {
            if let Some(data) = value.pointer(path) {
                let mut values = vars
                    .get(name)
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                match data {
                    Value::Array(items) => values.extend(items.iter().cloned()),
                    Value::Null => {}
                    other => values.push(other.clone()),
                }
                vars.insert(name.clone(), Value::Array(values));
            }
        }
        if let Some(tag) = &self.tag {
            stamp(record, tag, at);
        }
        Ok(true)
    }
    fn captures(&self) -> impl Iterator<Item = &String> {
        self.capture
            .keys()
            .chain(self.capture_integer.keys())
            .chain(self.append_text.keys())
            .chain(self.append_array.keys())
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegerDelta {
    pub base: String,
    pub add: i64,
}
#[derive(Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    Mark {
        name: String,
        #[serde(default)]
        timeout_s: Option<f64>,
    },
    Set {
        #[serde(default)]
        values: BTreeMap<String, Value>,
        #[serde(default)]
        copy: BTreeMap<String, String>,
    },
    Assert {
        #[serde(default)]
        equals: BTreeMap<String, Value>,
        #[serde(default)]
        integer_delta: BTreeMap<String, IntegerDelta>,
        #[serde(default)]
        prefix: BTreeMap<String, String>,
        #[serde(default)]
        suffix: BTreeMap<String, String>,
        #[serde(default)]
        min_items: BTreeMap<String, usize>,
        #[serde(default)]
        max_items: BTreeMap<String, usize>,
        #[serde(default)]
        array_range: BTreeMap<String, [f64; 2]>,
    },
    Send {
        body: Value,
        #[serde(default)]
        bindings: BTreeMap<String, String>,
        #[serde(default)]
        tag: Option<String>,
    },
    Wait {
        all: Vec<Match>,
        #[serde(default)]
        reject: Vec<Match>,
        #[serde(default)]
        require: Vec<Match>,
        #[serde(default)]
        observe: Vec<Match>,
    },
    Delay {
        seconds: f64,
    },
    Pace {
        origin: String,
        offset_s: f64,
    },
    Disconnect {
        #[serde(default)]
        abrupt: bool,
    },
    Reconnect {
        url: String,
        hello: BTreeMap<String, Value>,
        #[serde(default)]
        hello_bindings: BTreeMap<String, String>,
        #[serde(default)]
        distinct_from: BTreeMap<String, String>,
        #[serde(default)]
        reset: BTreeMap<String, Value>,
        #[serde(default)]
        retry_status: Vec<u16>,
        retry_s: f64,
    },
}
pub fn validate(
    steps: &[Step],
    variables: &BTreeMap<String, Value>,
    hello_bindings: &BTreeMap<String, String>,
) -> Result<(), Error> {
    if steps.is_empty() {
        return Err("empty websocket exchange script".into());
    }
    let mut bound: HashSet<String> = variables
        .keys()
        .chain(hello_bindings.keys())
        .cloned()
        .collect();
    let mut connected = true;
    for path in hello_bindings.values() {
        if !path.starts_with('/') {
            return Err("handshake bindings require JSON pointers".into());
        }
    }
    for step in steps {
        match step {
            Step::Mark {
                timeout_s: Some(v), ..
            }
            | Step::Delay { seconds: v }
                if !v.is_finite() || *v < 0. =>
            {
                return Err("invalid script timer".into())
            }
            Step::Set { values, copy } => {
                for source in copy.values() {
                    if !bound.contains(source) {
                        return Err("unbound script copy source".into());
                    }
                }
                bound.extend(values.keys().chain(copy.keys()).cloned());
            }
            Step::Assert {
                equals,
                integer_delta,
                prefix,
                suffix,
                min_items,
                max_items,
                array_range,
            } => {
                for name in equals
                    .keys()
                    .chain(integer_delta.keys())
                    .chain(prefix.keys())
                    .chain(suffix.keys())
                    .chain(min_items.keys())
                    .chain(max_items.keys())
                    .chain(array_range.keys())
                {
                    if !bound.contains(name) {
                        return Err(format!("unbound script assertion {name}").into());
                    }
                }
                for rule in integer_delta.values() {
                    if !bound.contains(&rule.base) {
                        return Err("unbound delta base".into());
                    }
                }
            }
            Step::Send { body, bindings, .. } => {
                if !connected || !body.is_object() {
                    return Err("script send requires a connected JSON socket".into());
                }
                for (path, name) in bindings {
                    if !path.starts_with('/')
                        || body.pointer(path).is_none()
                        || !bound.contains(name)
                    {
                        return Err(format!("invalid send binding {path}={name}").into());
                    }
                }
            }
            Step::Wait {
                all,
                reject,
                require,
                observe,
            } => {
                if !connected || all.is_empty() {
                    return Err("script wait requires connected target events".into());
                }
                for rule in all.iter().chain(reject).chain(require).chain(observe) {
                    if rule.equals.is_empty()
                        && rule.one_of.is_empty()
                        && rule.bindings.is_empty()
                        && rule.nonempty.is_empty()
                    {
                        return Err("unconstrained script event".into());
                    }
                    for path in rule
                        .equals
                        .keys()
                        .chain(rule.bindings.keys())
                        .chain(rule.one_of.keys())
                        .chain(&rule.nonempty)
                        .chain(rule.capture.values())
                        .chain(rule.capture_integer.values())
                        .chain(rule.append_text.values())
                        .chain(rule.append_array.values())
                    {
                        if !path.starts_with('/') {
                            return Err("script fields require absolute JSON pointers".into());
                        }
                    }
                    for name in rule.bindings.values() {
                        if !bound.contains(name) {
                            return Err(format!("unbound wait variable {name}").into());
                        }
                    }
                }
                for rule in all.iter().chain(observe) {
                    bound.extend(rule.captures().cloned());
                }
            }
            Step::Pace { offset_s, .. } if !offset_s.is_finite() || *offset_s < 0. => {
                return Err("invalid native pace offset".into())
            }
            Step::Disconnect { .. } => {
                if !connected {
                    return Err("duplicate script disconnect".into());
                }
                connected = false;
            }
            Step::Reconnect {
                url,
                hello_bindings,
                distinct_from,
                reset,
                retry_s,
                ..
            } => {
                if connected || !url.starts_with("ws://") || !retry_s.is_finite() || *retry_s < 0. {
                    return Err("invalid script reconnect".into());
                }
                for name in distinct_from.values() {
                    if !bound.contains(name) {
                        return Err("unbound previous connection identity".into());
                    }
                }
                bound.extend(reset.keys().chain(hello_bindings.keys()).cloned());
                connected = true;
            }
            _ => {}
        }
    }
    Ok(())
}
fn stamp(record: &mut Record, name: &str, at: u64) {
    record
        .protocol_metadata
        .insert(format!("script:{name}:ns"), at.to_string());
}
fn bind_hello(
    hello: &Value,
    bindings: &BTreeMap<String, String>,
    vars: &mut BTreeMap<String, Value>,
) -> Result<(), Error> {
    for (name, path) in bindings {
        vars.insert(
            name.clone(),
            hello
                .pointer(path)
                .filter(|v| !v.is_null())
                .ok_or("missing handshake binding")?
                .clone(),
        );
    }
    Ok(())
}
pub async fn execute(
    ws: &mut Socket,
    hello: &Value,
    steps: &[Step],
    initial: &BTreeMap<String, Value>,
    hello_bindings: &BTreeMap<String, String>,
    lane: usize,
    warmup: bool,
    ids: &Arc<AtomicUsize>,
    timeout: Duration,
    stop: &mut watch::Receiver<bool>,
) -> (Vec<Record>, Option<String>) {
    let mut record = row(ids.fetch_add(1, Ordering::Relaxed), lane, warmup);
    record
        .protocol_metadata
        .insert("script:hello".into(), hello.to_string());
    let mut variables = initial.clone();
    let mut first_send = true;
    let mut pending = VecDeque::<(Value, u64)>::new();
    let mut received_bytes = 0usize;
    let mut connected = true;
    let work = async {
        bind_hello(hello, hello_bindings, &mut variables)?;
        let mut deadline = tokio::time::Instant::now() + timeout;
        for step in steps {
            let limit = if matches!(step, Step::Mark { .. }) {
                tokio::time::Instant::now() + timeout
            } else {
                deadline
            };
            let action = async {
                match step {
                    Step::Mark { name, timeout_s } => {
                        stamp(&mut record, name, now());
                        if let Some(seconds) = timeout_s {
                            deadline =
                                tokio::time::Instant::now() + Duration::from_secs_f64(*seconds);
                        }
                    }
                    Step::Set { values, copy } => {
                        for (name, source) in copy {
                            variables.insert(
                                name.clone(),
                                variables.get(source).ok_or("unbound script copy")?.clone(),
                            );
                        }
                        variables.extend(values.clone());
                    }
                    Step::Assert {
                        equals,
                        integer_delta,
                        prefix,
                        suffix,
                        min_items,
                        max_items,
                        array_range,
                    } => {
                        for (name, value) in equals {
                            if variables.get(name) != Some(value) {
                                return Err(format!("script assertion differs: {name}").into());
                            }
                        }
                        for (name, rule) in integer_delta {
                            let value = variables
                                .get(name)
                                .and_then(Value::as_i64)
                                .ok_or("integer assertion value absent")?;
                            let base = variables
                                .get(&rule.base)
                                .and_then(Value::as_i64)
                                .ok_or("integer assertion base absent")?;
                            if base.checked_add(rule.add) != Some(value) {
                                return Err(format!("script cursor delta differs: {name}").into());
                            }
                        }
                        for (name, expected) in prefix {
                            if !variables
                                .get(name)
                                .and_then(Value::as_str)
                                .is_some_and(|s| s.starts_with(expected))
                            {
                                return Err(format!("script text prefix differs: {name}").into());
                            }
                        }
                        for (name, expected) in suffix {
                            if !variables
                                .get(name)
                                .and_then(Value::as_str)
                                .is_some_and(|s| s.ends_with(expected))
                            {
                                return Err(format!("script text suffix differs: {name}").into());
                            }
                        }
                        for (name, minimum) in min_items {
                            if variables
                                .get(name)
                                .and_then(Value::as_array)
                                .is_none_or(|a| a.len() < *minimum)
                            {
                                return Err(format!("script array count differs: {name}").into());
                            }
                        }
                        for (name, maximum) in max_items {
                            if variables
                                .get(name)
                                .and_then(Value::as_array)
                                .is_none_or(|a| a.len() > *maximum)
                            {
                                return Err(format!("script array count exceeds: {name}").into());
                            }
                        }
                        for (name, [minimum, maximum]) in array_range {
                            let values = variables
                                .get(name)
                                .and_then(Value::as_array)
                                .ok_or("script numeric array absent")?;
                            if values.iter().any(|v| {
                                v.as_f64()
                                    .is_none_or(|v| !v.is_finite() || v < *minimum || v > *maximum)
                            }) {
                                return Err(
                                    format!("script probability/range differs: {name}").into()
                                );
                            }
                        }
                    }
                    Step::Send {
                        body,
                        bindings,
                        tag,
                    } => {
                        let mut value = body.clone();
                        for (path, name) in bindings {
                            *value
                                .pointer_mut(path)
                                .ok_or("missing send binding target")? =
                                variables.get(name).ok_or("unbound send variable")?.clone();
                        }
                        if first_send {
                            record.start_ns = now();
                            first_send = false;
                        }
                        send(ws, &value).await?;
                        if let Some(name) = tag {
                            stamp(&mut record, name, now());
                        }
                    }
                    Step::Wait {
                        all,
                        reject,
                        require,
                        observe,
                    } => {
                        let mut matched = vec![false; all.len()];
                        while matched.iter().any(|m| !*m) {
                            let mut progress = false;
                            let mut index = 0;
                            while index < pending.len() {
                                let (value, observed) = &pending[index];
                                for rule in reject {
                                    if rule.matches(value, &variables)? {
                                        return Err(
                                            format!("rejected script event: {value}").into()
                                        );
                                    }
                                }
                                for rule in require {
                                    if !rule.matches(value, &variables)? {
                                        return Err(format!("script event violates owner/sequence contract: {value}").into());
                                    }
                                }
                                let mut consumed = false;
                                for rule in observe {
                                    consumed |=
                                        rule.apply(value, *observed, &mut variables, &mut record)?;
                                }
                                for (target, rule) in all.iter().enumerate() {
                                    if !matched[target]
                                        && rule.apply(
                                            value,
                                            *observed,
                                            &mut variables,
                                            &mut record,
                                        )?
                                    {
                                        matched[target] = true;
                                        consumed = true;
                                    }
                                }
                                if consumed {
                                    pending.remove(index);
                                    progress = true;
                                } else {
                                    index += 1;
                                }
                            }
                            if matched.iter().all(|m| *m) {
                                break;
                            }
                            if !progress {
                                let (value, event) = receive(ws).await?;
                                received_bytes = received_bytes
                                    .checked_add(event.data.len())
                                    .ok_or("script byte overflow")?;
                                if received_bytes > crate::response_limit() {
                                    return Err("script response exceeds byte bound".into());
                                }
                                pending.push_back((value, event.observed_ns));
                                record.events.push(event);
                            }
                        }
                    }
                    Step::Delay { seconds } => {
                        tokio::time::sleep(Duration::from_secs_f64(*seconds)).await
                    }
                    Step::Pace { origin, offset_s } => {
                        let base = record
                            .protocol_metadata
                            .get(&format!("script:{origin}:ns"))
                            .ok_or("native pace origin absent")?
                            .parse::<u64>()?;
                        let target = base
                            .checked_add((*offset_s * 1e9) as u64)
                            .ok_or("native pace deadline overflow")?;
                        tokio::time::sleep(Duration::from_nanos(target.saturating_sub(now())))
                            .await;
                    }
                    Step::Disconnect { abrupt } => {
                        if *abrupt {
                            force_transport_close(ws);
                        } else {
                            physical_close(ws).await?;
                        }
                        connected = false;
                        pending.clear();
                    }
                    Step::Reconnect {
                        url,
                        hello,
                        hello_bindings,
                        distinct_from,
                        reset,
                        retry_status,
                        retry_s,
                    } => loop {
                        match tokio_tungstenite::connect_async(url).await {
                            Ok((mut next, _)) => {
                                let result = receive(&mut next).await;
                                let (value, event) = match result {
                                    Ok(value) => value,
                                    Err(error) => {
                                        force_transport_close(&mut next);
                                        return Err(error);
                                    }
                                };
                                for (key, expected) in hello {
                                    if &value[key] != expected {
                                        force_transport_close(&mut next);
                                        return Err("reconnected handshake differs".into());
                                    }
                                }
                                for (path, name) in distinct_from {
                                    if value.pointer(path) == variables.get(name) {
                                        force_transport_close(&mut next);
                                        return Err(
                                            "reconnect retained the previous physical owner".into(),
                                        );
                                    }
                                }
                                variables.extend(reset.clone());
                                bind_hello(&value, hello_bindings, &mut variables)?;
                                record.events.push(event);
                                *ws = next;
                                connected = true;
                                break;
                            }
                            Err(tokio_tungstenite::tungstenite::Error::Http(response))
                                if retry_status.contains(&response.status().as_u16()) =>
                            {
                                tokio::time::sleep(Duration::from_secs_f64(*retry_s)).await
                            }
                            Err(error) => return Err(error.into()),
                        }
                    },
                }
                Ok::<(), Error>(())
            };
            tokio::time::timeout_at(limit, action)
                .await
                .map_err(|_| "websocket script phase deadline")??;
        }
        record.protocol_metadata.insert(
            "script:variables".into(),
            serde_json::to_string(&variables)?,
        );
        record.terminal_ns = Some(now());
        if connected {
            physical_close(ws).await?;
        }
        Ok::<(), Error>(())
    };
    let result = tokio::select! {result=tokio::time::timeout(timeout,work)=>result.map_err(|_|->Error{"websocket script deadline".into()}).and_then(|r|r),_=stop.wait_for(|v|*v)=>Err("client interrupted".into())};
    if let Err(error) = result {
        force_transport_close(ws);
        record.error = Some(error.to_string());
    }
    record.drained_ns = now();
    let error = record.error.clone();
    (vec![record], error)
}
