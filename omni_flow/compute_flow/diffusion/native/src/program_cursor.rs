//! Request-local structured program cursor. Business tensor values stay with
//! compute adapters; stack, pending invocation and completion CAS live here.
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct Frame {pub target:String,pub phase:String,pub index:u64,pub iteration:u64,pub limit:u64,pub selected:Option<String>}
impl Frame {
    pub fn new(target:String)->Self {Self {target,phase:"enter".into(),index:0,iteration:0,limit:0,selected:None}}
    pub fn validate(&self)->Result<(),String> {
        if self.target.is_empty() || self.phase.is_empty() {return Err("cursor target_id and phase must be non-empty".into());}Ok(())
    }
}
#[derive(Clone)]
pub struct Pending<T> {pub id:String,pub node:String,pub operation:String,pub payload:T}
pub struct Cursor<T> {pub frames:Vec<Frame>,pub status:String,pub count:u64,pub pending:Option<Pending<T>>,pub error:Option<String>}
impl<T:Clone> Cursor<T> {
    pub fn new(frames:Vec<Frame>,status:String,count:u64,pending:Option<Pending<T>>,error:Option<String>)->Result<Self,String> {
        if !["ready","running","suspended","completed","aborted","failed"].contains(&status.as_str()) {return Err("invalid cursor status".into());}
        for frame in &frames {frame.validate()?;}
        let result=Self {frames,status,count,pending,error};
        if result.terminal() && result.pending.is_some() {return Err("terminal cursor cannot have a pending invocation".into());}
        if result.status=="failed" && result.error.as_ref().is_none_or(String::is_empty) {return Err("failed cursor requires an error".into());}
        if result.status!="failed" && result.error.is_some() {return Err("only failed cursor may carry an error".into());}
        if let Some(pending)=&result.pending {Self::validate_pending(pending)?;}
        Ok(result)
    }
    pub fn terminal(&self)->bool {matches!(self.status.as_str(),"completed"|"aborted"|"failed")}
    pub fn replace_top(&mut self,frame:Frame)->Result<(),String> {
        frame.validate()?;*self.frames.last_mut().ok_or("cursor stack is empty")?=frame;Ok(())
    }
    pub fn push(&mut self,target:String)->Result<(),String> {let frame=Frame::new(target);frame.validate()?;self.frames.push(frame);Ok(())}
    pub fn pop(&mut self)->Result<Frame,String> {self.frames.pop().ok_or_else(||"cursor stack is empty".into())}
    pub fn suspend(&mut self)->Result<(),String> {
        if self.terminal() {return Err("terminal cursor cannot suspend".into());}self.status="suspended".into();Ok(())
    }
    pub fn resume(&mut self)->Result<(),String> {
        if !matches!(self.status.as_str(),"ready"|"suspended") {return Err(format!("cursor cannot resume from {}",self.status));}
        self.status="running".into();Ok(())
    }
    fn validate_pending(pending:&Pending<T>)->Result<(),String> {
        if pending.id.is_empty() || pending.node.is_empty() || pending.operation.is_empty() {return Err("pending invocation identity must be non-empty".into());}Ok(())
    }
    pub fn prepare(&mut self,pending:&Pending<T>)->Result<(),String> {
        Self::validate_pending(pending)?;
        if self.terminal() {return Err("terminal cursor cannot prepare an invocation".into());}
        if self.pending.is_some() {return Err("cursor already has a pending invocation".into());}
        self.pending=Some(pending.clone());Ok(())
    }
    pub fn complete(&mut self,id:&str,terminal:Option<&str>)->Result<Option<Pending<T>>,String> {
        if self.pending.as_ref().is_none_or(|pending|pending.id!=id) {return Err("invocation does not match cursor pending state".into());}
        if terminal.is_some_and(|status|!matches!(status,"completed"|"aborted")) {return Err("invalid invocation terminal disposition".into());}
        let count=self.count.checked_add(1).ok_or("cursor invocation count overflow")?;
        self.count=count;
        if let Some(status)=terminal {self.status=status.into();self.frames.clear();}
        Ok(self.pending.take())
    }
    pub fn fail(&mut self,error:String)->Result<Option<Pending<T>>,String> {
        if error.is_empty() {return Err("cursor failure requires an error".into());}
        self.frames.clear();self.error=Some(error);self.status="failed".into();Ok(self.pending.take())
    }
}
