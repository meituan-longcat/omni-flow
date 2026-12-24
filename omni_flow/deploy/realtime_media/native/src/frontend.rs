//! Raw PCM/video ingress composed before the prepared Entry business contract.
//! The shared realtime HTTP owner still owns sockets, graph lanes, cancellation,
//! ACK and physical drain. This adapter owns only media preprocessing state.
use omni_flow_compute_entry::{vad::{Event, Options as VadOptions, Segmenter}, video::Sampler};
use omni_flow_compute_entry_realtime::{compute::Compute, Action, Business, BusinessFactory, BusinessFuture, GraphTurn, PreparedInputV1};
use omni_flow_control::{extensions::ExecutionContract, protocol::ResultEnvelope,
    roles::graph_call::OriginFuture, transport::http::HttpRequest, Error, Result};
use omni_native_runtime::service_abi::NativeService;
use serde_json::{json, Value};
use std::{collections::HashMap, sync::{Arc, Mutex}, time::{Duration, Instant}};
fn invalid(e: impl ToString) -> Error { Error::Protocol(e.to_string()) }
fn n(v: &Value, key: &str, default: f64) -> f64 { v.get(key).and_then(Value::as_f64).unwrap_or(default) }
fn s<'a>(v: &'a Value, key: &str, default: &'a str) -> &'a str { v.get(key).and_then(Value::as_str).unwrap_or(default) }

pub struct RawMediaFactory {
    entry: Arc<dyn BusinessFactory>,
    config: Value,
    service: Arc<NativeService>,
}
impl RawMediaFactory {
    pub fn new(entry: Arc<dyn BusinessFactory>, config: Value, service: Arc<NativeService>) -> Result<Self> {
        service.execution_contract().require_native_framework("raw media numerical service",false).map_err(invalid)?;
        Ok(Self {entry,config,service})
    }
}
impl BusinessFactory for RawMediaFactory {
    fn execution_contract(&self) -> ExecutionContract { self.entry.execution_contract().union(self.service.execution_contract()) }
    fn lanes(&self) -> Vec<String> { self.entry.lanes() }
    fn detach_timeout(&self) -> Option<Duration> { self.entry.detach_timeout() }
    fn duplicate(&self, session: &str) -> Option<Value> { self.entry.duplicate(session) }
    fn create(&self, session: &str, request: &HttpRequest) -> Result<Arc<dyn Business>> {
        let query: HashMap<_,_> = url::form_urlencoded::parse(request.uri.split_once('?').map(|(_,v)|v).unwrap_or("").as_bytes()).into_owned().collect();
        let client = query.get("client_profile").map(String::as_str).unwrap_or("desktop").to_lowercase();
        if !["desktop","mobile"].contains(&client.as_str()) { return Err(invalid("unsupported realtime client profile")); }
        let requested = query.get("vad_profile").map(String::as_str).unwrap_or("auto").to_lowercase().replace('-',"_");
        let profile = if requested=="auto" { if client=="mobile" {"noise_resistant"} else {"standard"} } else {requested.as_str()};
        let options = self.config["vad_profiles"].get(profile).cloned().ok_or_else(||invalid("unsupported server VAD profile"))?;
        let video = &self.config["video"];
        let sampler = Sampler::new(n(video,"sample_fps",1.), n(video,"max_buffered_frames",48.) as usize,
            n(video,"max_frames_per_turn",8.) as usize,n(video,"pre_roll_ms",500.) as i64,n(video,"similarity_threshold",3.)).map_err(invalid)?;
        Ok(Arc::new(RawMedia {
            entry:self.entry.create(session,request)?, compute:Compute::new(self.service.clone())?,
            config:self.config.clone(), options,client,profile:profile.into(),clock:Instant::now(),
            state:Mutex::new(MediaState {vad:None,rate:16000,video:sampler,speech_start:0}),
        }))
    }
}
struct MediaState { vad:Option<Segmenter>, rate:usize, video:Sampler, speech_start:i64 }
struct RawMedia {
    entry:Arc<dyn Business>, compute:Compute, config:Value, options:Value,
    client:String, profile:String, clock:Instant, state:Mutex<MediaState>,
}
impl RawMedia {
    fn now(&self) -> i64 { self.clock.elapsed().as_millis().min(i64::MAX as u128) as i64 }
    async fn events(&self, events:Vec<Event>) -> Result<Vec<Action>> {
        let mut actions=vec![];
        for event in events {
            let message = if event.started {
                self.state.lock().unwrap().speech_start=self.now();
                PreparedInputV1::SpeechStarted {probability:event.probability}
            } else if let Some(audio)=event.audio.filter(|audio|!audio.is_empty()) {
                let state=self.state.lock().unwrap();
                let images=state.video.take(state.speech_start,self.now());
                PreparedInputV1::Segment {audio,images,probability:event.probability}
            } else {continue};
            actions.extend(self.entry.prepared(message).await?);
        }
        Ok(actions)
    }
    async fn audio(&self, raw:Option<Vec<u8>>) -> Result<Vec<Action>> {
        if let Some(raw)=&raw { self.state.lock().unwrap().vad.as_mut().ok_or_else(||invalid("media session not opened"))?.append(raw).map_err(invalid)?; }
        let mut events=vec![];
        loop {
            let frame=self.state.lock().unwrap().vad.as_mut().ok_or_else(||invalid("media session not opened"))?.next_frame();
            let Some(frame)=frame else {break};
            let probability=self.compute.call("probability",Value::Null,&frame).await?.as_f64().ok_or_else(||invalid("VAD probability must be numeric"))?;
            events.extend(self.state.lock().unwrap().vad.as_mut().unwrap().feed(&frame,probability).map_err(invalid)?);
        }
        if raw.is_none() {
            let frame=self.state.lock().unwrap().vad.as_mut().unwrap().flush_frame();
            if let Some(frame)=frame {
                let probability=self.compute.call("probability",Value::Null,&frame).await?.as_f64().ok_or_else(||invalid("VAD probability must be numeric"))?;
                events.extend(self.state.lock().unwrap().vad.as_mut().unwrap().feed(&frame,probability).map_err(invalid)?);
            }
            events.extend(self.state.lock().unwrap().vad.as_mut().unwrap().flush());
        }
        self.events(events).await
    }
    async fn prefill(&self) -> Result<Vec<Action>> {
        if self.config["prefill"]["enabled"] != true { return Ok(vec![]); }
        let now=self.now();
        let (audio_ms,frames)={
            let state=self.state.lock().unwrap();
            let bytes=state.vad.as_ref().ok_or_else(||invalid("media session not opened"))?.current_audio_len();
            if bytes==0 {return Ok(vec![])}
            ((bytes/2*1000/state.rate) as i64,state.video.selected_count(state.speech_start,now) as i64)
        };
        if !self.entry.prefill_ready(audio_ms,frames)? {return Ok(vec![])}
        let message={
            let state=self.state.lock().unwrap();
            let audio=state.vad.as_ref().unwrap().current_audio();
            PreparedInputV1::Prefill {audio,images:state.video.take(state.speech_start,now)}
        };
        self.entry.prepared(message).await
    }
}
/// A client-provided optional feature descriptor, never an unversioned vector.
/// Canvas luma is intentionally a different numerical contract from OpenCV's
/// decode-JPEG/AREA feature. Old clients without a descriptor retain the original
/// optional-signature path (fps, capacity and per-turn bounds remain active).
fn signature(value:&Value) -> Result<Option<Vec<f32>>> {
    if value.is_null() {return Ok(None)}
    if value["version"]!="canvas_rgba_luma_v1" || value["width"].as_u64()!=Some(32)
        || value["height"].as_u64()!=Some(18) {return Err(invalid("unsupported video signature contract"))}
    let values=value["values"].as_array().filter(|v|v.len()==576).ok_or_else(||invalid("video signature requires 576 luma values"))?;
    values.iter().map(|v|v.as_f64().filter(|v|v.is_finite() && (0.0..=255.0).contains(v))
        .map(|v|v as f32).ok_or_else(||invalid("video signature values must be finite in [0,255]"))).collect::<Result<Vec<_>>>().map(Some)
}
impl Business for RawMedia {
    fn opened(&self) -> BusinessFuture<'_,Vec<Action>> { Box::pin(async move {
        let descriptor=self.compute.call("open",self.options.clone(),&[]).await?;
        let rate=descriptor["sample_rate"].as_u64().filter(|rate|*rate==16000).ok_or_else(||invalid("raw media requires 16kHz VAD"))? as usize;
        let frame=descriptor["frame_samples"].as_u64().filter(|size|*size>0 && *size<=16000).ok_or_else(||invalid("VAD descriptor requires bounded frame samples"))? as usize;
        let threshold=n(&self.options,"threshold",0.5);
        let vad=Segmenter::new(VadOptions {sample_rate:rate,frame_samples:frame,threshold,
            negative:n(&self.options,"negative_threshold",(threshold-0.15).max(0.)),min_speech:n(&self.options,"min_speech_ms",96.),
            min_silence:n(&self.options,"min_silence_ms",640.),pre_roll:n(&self.options,"pre_roll_ms",320.),max_segment:n(&self.options,"max_segment_ms",20000.)}).map_err(invalid)?;
        { let mut state=self.state.lock().unwrap();state.vad=Some(vad);state.rate=rate; }
        let mut actions=self.entry.opened().await?;
        for action in &mut actions {
            if let Action::Emit(value)=action { if value["type"]=="session.created" {
                value["input_contract"]=json!("raw_media_v1");
                value["vad"]=json!({"location":"server","component":"deployment_media_preprocessor","client_profile":self.client,"profile":self.profile,"provider":descriptor["provider"]});
                value["frame_samples"]=json!(frame);
                value["video_signature"]=json!({"version":"canvas_rgba_luma_v1","width":32,"height":18,"optional":true});
            }}
        }
        Ok(actions)
    }) }
    fn message(&self,value:Value) -> BusinessFuture<'_,Vec<Action>> { Box::pin(async move {
        match s(&value,"type","") {
            "input_audio_buffer.append" => {
                let rate=self.state.lock().unwrap().rate;
                if s(&value,"format","pcm_s16le")!="pcm_s16le" || value.get("sample_rate").is_some_and(|v|v.as_u64()!=Some(rate as u64)) {
                    return Err(invalid("server VAD input format or sample rate mismatch"));
                }
                let raw=omni_flow_compute_entry::pcm::Format::S16le.decode(s(&value,"audio","")).map_err(invalid)?;
                let mut actions=self.audio(Some(raw)).await?;actions.extend(self.prefill().await?);Ok(actions)
            }
            "input_audio_buffer.commit" => {let mut actions=self.audio(None).await?;actions.extend(self.entry.message(value).await?);Ok(actions)}
            "input_video_frame.append" => {
                if self.config["video"]["enabled"]!=true {return Ok(vec![])}
                let image=omni_flow_compute_entry::video::decode_jpeg(s(&value,"image",""),4*1024*1024).map_err(invalid)?;
                let features=signature(&value["signature"])?;
                let now=self.now();
                self.state.lock().unwrap().video.push(&image,now,features).map_err(invalid)?;
                self.prefill().await
            }
            "input_video_buffer.clear" => {self.state.lock().unwrap().video.reset();self.entry.message(value).await}
            "session.reset" => {self.compute.call("reset",Value::Null,&[]).await?;self.entry.message(value).await}
            // Untrusted raw clients cannot inject prepared decisions around VAD.
            "media.speech_started"|"media.segment"|"media.prefill" => Err(invalid("prepared events are internal to the media preprocessor")),
            _ => self.entry.message(value).await,
        }
    }) }
    fn prefill_ready(&self,audio_ms:i64,video_frames:i64)->Result<bool>{self.entry.prefill_ready(audio_ms,video_frames)}
    fn input_error(&self,error:&Error)->Value {self.entry.input_error(error)}
    fn prepare(&self,turn:GraphTurn)->BusinessFuture<'_,GraphTurn>{self.entry.prepare(turn)}
    fn started(&self,turn:&GraphTurn)->Result<Vec<Value>>{self.entry.started(turn)}
    fn output(&self,value:ResultEnvelope)->OriginFuture<Vec<Value>>{self.entry.output(value)}
    fn finished(&self,id:String,result:Result<()>,cancelled:bool)->OriginFuture<Vec<Value>>{self.entry.finished(id,result,cancelled)}
    fn stopped(&self)->BusinessFuture<'_,()>{self.entry.stopped()}
    fn graph_drained(&self){self.entry.graph_drained()}
    fn reset(&self)->Result<Vec<Value>>{
        {let mut state=self.state.lock().unwrap();if let Some(vad)=state.vad.as_mut(){vad.reset()}state.video.reset();state.speech_start=0;}
        self.entry.reset()
    }
    fn cancelling(&self,reset:bool)->Result<()>{self.entry.cancelling(reset)}
    fn cancelled(&self)->Result<Vec<Value>>{self.entry.cancelled()}
    fn close_reason(&self)->Option<&str>{self.entry.close_reason()}
    fn closed(&self)->OriginFuture<()> {
        let entry=self.entry.clone();let compute=self.compute.clone();
        Box::pin(async move {
            // Both physical cleanups are observed even if either fails. The
            // existing websocket owner quarantines failure, never emits ACK.
            let (media,entry)=futures_util::join!(
                omni_native_runtime::task::catch_unwind(async {compute.close().await}),
                omni_native_runtime::task::catch_unwind(async {entry.closed().await}));
            let media=media.unwrap_or_else(|_|Err(Error::Runtime("media close panicked".into())));
            let entry=entry.unwrap_or_else(|_|Err(Error::Runtime("Entry close panicked".into())));
            match (media,entry) {(Err(a),Err(b))=>Err(Error::Runtime(format!("media close: {a}; Entry close: {b}"))),(Err(error),_)|(_,Err(error))=>Err(error),_=>Ok(())}
        })
    }
    fn closed_frames(&self)->Result<Vec<Value>>{self.entry.closed_frames()}
    fn failed(&self,error:&Error)->Vec<Value>{self.entry.failed(error)}
    fn rejected(&self)->Value{self.entry.rejected()}
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::service_abi::{ExportedService,Service,ServiceFuture};
    use std::{collections::VecDeque,sync::atomic::{AtomicBool,AtomicUsize,Ordering}};
    // Protocol-only test double. It exercises preprocessing and ownership, and
    // is never numerical parity evidence or a production detector fallback.
    struct Script {
        operations:Mutex<Vec<String>>, probabilities:Mutex<VecDeque<f64>>,
        fail_open:bool,fail_close:bool,contract:ExecutionContract,close_gate:Mutex<Option<Arc<tokio::sync::Notify>>>,
    }
    impl Service for Script {
        fn execution_contract(&self)->ExecutionContract {self.contract}
        fn call(&self,bytes:Vec<u8>)->ServiceFuture {
            let size=u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
            let value:Value=serde_json::from_slice(&bytes[4..4+size]).unwrap();
            let operation=value["operation"].as_str().unwrap().to_owned();
            self.operations.lock().unwrap().push(operation.clone());
            let value=match operation.as_str() {
                "open" if self.fail_open => json!({"error":"open failed"}),
                "open" => json!({"value":{"provider":"protocol_test_double","sample_rate":16000,"frame_samples":512}}),
                "close" if self.fail_close => json!({"error":"media close failed"}),
                "probability" => json!({"value":self.probabilities.lock().unwrap().pop_front().expect("declared protocol probability")}),
                "reset"|"close"=>json!({"value":null}),
                _=>panic!("unexpected numerical operation {operation}"),
            };
            let gate=if operation=="close" {self.close_gate.lock().unwrap().clone()} else {None};
            Box::pin(async move {if let Some(gate)=gate {gate.notified().await}serde_json::to_vec(&value).unwrap()})
        }
    }
    fn native(script:Arc<dyn Service>)->Arc<NativeService> {
        let export=Arc::new(ExportedService::new(script));
        unsafe {NativeService::import(export.table(),export.clone())}.unwrap()
    }
    struct Sink {
        messages:Mutex<Vec<Value>>,ready:AtomicBool,resets:AtomicUsize,
        cancelling:AtomicUsize,closed:Arc<AtomicUsize>,closed_signal:Arc<tokio::sync::Notify>,fail_close:bool,
    }
    impl Business for Sink {
        fn opened(&self)->BusinessFuture<'_,Vec<Action>> {Box::pin(async {Ok(vec![Action::Emit(json!({"type":"session.created"}))])})}
        fn message(&self,value:Value)->BusinessFuture<'_,Vec<Action>> {
            self.messages.lock().unwrap().push(value.clone());
            Box::pin(async move {Ok(if value["type"]=="session.reset" {vec![Action::Reset(None)]} else {vec![]})})
        }
        fn prepared(&self,input:PreparedInputV1)->BusinessFuture<'_,Vec<Action>> {
            let value=match input {
                PreparedInputV1::SpeechStarted{probability}=>json!({"type":"media.speech_started","probability":probability}),
                PreparedInputV1::Segment{audio,images,probability}=>json!({"type":"media.segment","audio":base64::encode(audio),"images":images,"probability":probability}),
                PreparedInputV1::Prefill{audio,images}=>json!({"type":"media.prefill","audio":base64::encode(audio),"images":images}),
            };
            self.message(value)
        }
        fn prefill_ready(&self,_:i64,_:i64)->Result<bool>{Ok(self.ready.load(Ordering::SeqCst))}
        fn output(&self,_:ResultEnvelope)->OriginFuture<Vec<Value>> {Box::pin(async {Ok(vec![])})}
        fn reset(&self)->Result<Vec<Value>>{self.resets.fetch_add(1,Ordering::SeqCst);Ok(vec![])}
        fn cancelling(&self,reset:bool)->Result<()>{self.cancelling.fetch_add(if reset{2}else{1},Ordering::SeqCst);Ok(())}
        fn closed(&self)->OriginFuture<()> {
            let closed=self.closed.clone();let signal=self.closed_signal.clone();let fail=self.fail_close;
            Box::pin(async move {closed.fetch_add(1,Ordering::SeqCst);signal.notify_one();if fail {Err(invalid("Entry close failed"))}else{Ok(())}})
        }
    }
    fn fixture(fail_open:bool,media_close:bool,entry_close:bool)->(RawMedia,Arc<Script>,Arc<Sink>) {
        let script=Arc::new(Script {operations:Mutex::default(),probabilities:Mutex::new(VecDeque::from([0.8,0.1])),fail_open,fail_close:media_close,contract:ExecutionContract::NATIVE,close_gate:Mutex::default()});
        let sink=Arc::new(Sink {messages:Mutex::default(),ready:AtomicBool::new(false),resets:AtomicUsize::new(0),cancelling:AtomicUsize::new(0),closed:Arc::new(AtomicUsize::new(0)),closed_signal:Arc::new(tokio::sync::Notify::new()),fail_close:entry_close});
        let raw=RawMedia {entry:sink.clone(),compute:Compute::new(native(script.clone())).unwrap(),
            config:json!({"prefill":{"enabled":true},"video":{"enabled":true}}),
            options:json!({"min_speech_ms":0.25,"min_silence_ms":0.25,"pre_roll_ms":0.25}),
            client:"desktop".into(),profile:"standard".into(),clock:Instant::now(),
            state:Mutex::new(MediaState {vad:None,rate:16000,video:Sampler::new(1.,48,8,500,3.).unwrap(),speech_start:0})};
        (raw,script,sink)
    }
    fn audio(bytes:&[u8])->Value{json!({"type":"input_audio_buffer.append","audio":base64::encode(bytes)})}
    #[tokio::test]
    async fn raw_partial_pcm_flush_and_prefill_use_one_prepared_entry() {
        let (raw,script,sink)=fixture(false,false,false);
        let opened=raw.opened().await.unwrap();
        assert!(matches!(&opened[0],Action::Emit(value) if value["input_contract"]=="raw_media_v1"));
        raw.message(audio(&[1;512])).await.unwrap();
        assert!(sink.messages.lock().unwrap().is_empty());
        raw.message(audio(&[2;512])).await.unwrap();
        assert_eq!(sink.messages.lock().unwrap()[0]["type"],"media.speech_started");
        // Rejected Entry admission prevents materializing a prefill payload.
        assert_eq!(sink.messages.lock().unwrap().len(),1);
        sink.ready.store(true,Ordering::SeqCst);
        raw.prefill().await.unwrap();
        assert_eq!(sink.messages.lock().unwrap()[1]["type"],"media.prefill");
        raw.message(audio(&[3;512])).await.unwrap();
        raw.message(json!({"type":"input_audio_buffer.commit"})).await.unwrap();
        let messages=sink.messages.lock().unwrap();
        let segment=messages.iter().find(|v|v["type"]=="media.segment").unwrap();
        let pcm=base64::decode(segment["audio"].as_str().unwrap()).unwrap();
        assert_eq!(pcm,[vec![1;512],vec![2;512],vec![3;512],vec![0;512]].concat());
        assert_eq!(messages.last().unwrap()["type"],"input_audio_buffer.commit");
        drop(messages);
        raw.closed().await.unwrap();
        assert_eq!(script.operations.lock().unwrap().as_slice(),["open","probability","probability","close"]);
        assert_eq!(sink.closed.load(Ordering::SeqCst),1);
    }
    #[tokio::test]
    async fn raw_client_cannot_inject_prepared_decisions_or_invalid_media() {
        let (raw,_,sink)=fixture(false,false,false);raw.opened().await.unwrap();
        for value in [json!({"type":"media.segment"}),json!({"type":"media.prefill"}),json!({"type":"media.speech_started"}),
            json!({"type":"input_audio_buffer.append","sample_rate":8000,"audio":"AA=="}),audio(&[1])] {
            assert!(raw.message(value).await.is_err());
        }
        assert!(sink.messages.lock().unwrap().is_empty());raw.closed().await.unwrap();
    }
    #[tokio::test]
    async fn reset_preserves_original_callback_pair_and_retained_speech_cancel() {
        let (raw,script,sink)=fixture(false,false,false);raw.opened().await.unwrap();
        raw.message(audio(&[1;1024])).await.unwrap();
        raw.cancelling(false).unwrap();
        assert_ne!(raw.state.lock().unwrap().vad.as_ref().unwrap().current_audio_len(),0);
        let actions=raw.message(json!({"type":"session.reset"})).await.unwrap();
        assert!(matches!(&actions[0],Action::Reset(_)));
        // The existing WS owner calls reset only after original graph drain.
        raw.cancelling(true).unwrap();raw.reset().unwrap();
        assert_eq!(sink.cancelling.load(Ordering::SeqCst),3);
        assert_eq!(sink.resets.load(Ordering::SeqCst),1);
        assert_eq!(raw.state.lock().unwrap().vad.as_ref().unwrap().current_audio_len(),0);
        raw.closed().await.unwrap();
        assert_eq!(script.operations.lock().unwrap().as_slice(),["open","probability","reset","close"]);
    }
    #[tokio::test]
    async fn open_failure_and_both_close_failures_still_observe_entry_cleanup() {
        for (open,media,entry) in [(true,false,false),(false,true,true),(true,true,true)] {
            let (raw,script,sink)=fixture(open,media,entry);
            assert_eq!(raw.opened().await.is_err(),open);
            let result=raw.closed().await;
            assert_eq!(sink.closed.load(Ordering::SeqCst),1);
            assert_eq!(script.operations.lock().unwrap().last().unwrap(),"close");
            if media && entry {let error=result.unwrap_err().to_string();assert!(error.contains("media close failed") && error.contains("Entry close failed"));}
            else {assert!(result.is_ok())}
        }
    }
    #[tokio::test]
    async fn entry_cleanup_starts_while_media_close_is_pending_and_fence_waits_both() {
        let (raw,script,sink)=fixture(false,false,false);raw.opened().await.unwrap();
        let gate=Arc::new(tokio::sync::Notify::new());
        *script.close_gate.lock().unwrap()=Some(gate.clone());
        let close=tokio::spawn(async move {raw.closed().await});
        tokio::time::timeout(Duration::from_secs(5),sink.closed_signal.notified()).await.unwrap();
        assert_eq!(sink.closed.load(Ordering::SeqCst),1);
        assert!(!close.is_finished());
        gate.notify_one();
        tokio::time::timeout(Duration::from_secs(5),close).await.unwrap().unwrap().unwrap();
    }
    #[test]
    fn signature_contract_is_optional_bounded_and_versioned() {
        assert!(signature(&Value::Null).unwrap().is_none());
        let good=json!({"version":"canvas_rgba_luma_v1","width":32,"height":18,"values":vec![128.;576]});
        assert_eq!(signature(&good).unwrap().unwrap(),vec![128.;576]);
        for value in [json!([]),json!({"version":1}),{
            let mut bad=good.clone();bad["width"]=json!(576);bad}, {
            let mut bad=good.clone();bad["values"][0]=json!(256);bad}, {
            let mut bad=good.clone();bad["values"]=json!(vec![0.;575]);bad}] {assert!(signature(&value).is_err())}
        let mut sampler=Sampler::new(1.,3,2,500,3.).unwrap();
        sampler.push(b"old",0,None).unwrap();sampler.push(b"new",1000,None).unwrap();
        assert_eq!(sampler.take(0,2000),[b"old".to_vec(),b"new".to_vec()]);
        assert_eq!(sampler.selected_count(0,2000),sampler.take(0,2000).len());
    }
}
