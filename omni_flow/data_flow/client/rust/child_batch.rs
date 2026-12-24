//! Immutable admission projection; the original request owns child lifetimes.
use super::RpcClient;
use crate::global_param::transfers::ChildBatchLifecycle;
use crate::{lifecycle::OwnerToken,types::{DataFlowError,Result}};
use serde_json::json;
use std::sync::Arc;

/// Retain before the first await. Replays use exactly the same owner, parent,
/// batch and ordered roster; this handle never creates replacement identities.
///
/// The caller must reserve/retain the supplied child IDs in its original
/// request cleanup before submission. Dropping an admission future is not
/// rollback: uncertain admission requires fencing the parent and joining its
/// physical drain, then retiring any reserved IDs that were never admitted.
/// This is not an independent resource owner and Drop performs no MM IO.
pub struct NativeChildBatch {
    client:Arc<RpcClient>,owner:OwnerToken,parent:u64,batch:u64,children:Vec<(u64,String)>,lifecycle:ChildBatchLifecycle,
}
impl NativeChildBatch {
    pub fn prepare(client:Arc<RpcClient>,parent:u64,batch:u64,children:Vec<(u64,String)>)->Result<Self> {
        Self::prepare_with_lifecycle(client,parent,batch,children,ChildBatchLifecycle::Persistent)
    }
    pub fn prepare_with_lifecycle(client:Arc<RpcClient>,parent:u64,batch:u64,children:Vec<(u64,String)>,lifecycle:ChildBatchLifecycle)->Result<Self> {
        if parent==0 || batch==0 || children.is_empty() || children.len()>256 {
            return Err(DataFlowError::Invalid("child batch identity or size".into()));
        }
        let mut seen=std::collections::BTreeSet::new();
        if children.iter().any(|(id,session)|*id==0 || *id==parent || !seen.insert(*id)
            || session.is_empty() || session.len()>1024 || session.contains('\0')) {
            return Err(DataFlowError::Invalid("child batch roster".into()));
        }
        let owner=client.owner()?;
        Ok(Self {client,owner,parent,batch,children,lifecycle})
    }
    pub fn children(&self)->&[(u64,String)] {&self.children}
    pub async fn admit_async(&self)->Result<()> {
        if self.client.owner()?!=self.owner {return Err(DataFlowError::Stale("child batch owner changed".into()));}
        let receipt=self.client.call_async(json!({"method":"transfer","request":{
            "operation":"begin_request_child_batch","owner":self.owner,"parent":self.parent,
            "batch":self.batch,"children":self.children,"lifecycle":self.lifecycle}})).await?;
        let expected=json!(self.children.iter().map(|(id,_)|*id).collect::<Vec<_>>());
        if receipt.get("batch").and_then(|value|value.as_u64())!=Some(self.batch)
            || receipt.get("requests")!=Some(&expected)
            || (self.lifecycle==ChildBatchLifecycle::Ephemeral && receipt.get("lifecycle")!=Some(&json!(self.lifecycle))) {
            return Err(DataFlowError::Invalid("child batch admission acknowledgement".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
    #[test]
    fn malformed_ack_never_changes_original_batch_on_retry() {
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owners=UnixListener::bind(crate::service::protocol::owner_socket(&socket)).unwrap();
        let data=UnixListener::bind(&socket).unwrap();
        let owner_thread=thread::spawn(move|| {
            let (mut stream,_)=owners.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let data_thread=thread::spawn(move|| {
            let (mut stream,_)=data.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader=BufReader::new(stream.try_clone().unwrap());
            let mut original=None;
            for reply in [json!({"batch":8,"requests":[2,3]}),json!({"batch":7,"requests":[2]}),
                json!({"batch":7,"requests":[2,3]})] {
                let mut line=String::new();assert!(reader.read_line(&mut line).unwrap()>0);
                let request:serde_json::Value=serde_json::from_str(&line).unwrap();
                assert_eq!(request["request"]["operation"],"begin_request_child_batch");
                if let Some(original)=&original {assert_eq!(&request,original);} else {original=Some(request);}
                writeln!(stream,"{}",json!({"status":"ok","data":reply})).unwrap();
            }
        });
        let client=Arc::new(RpcClient::connect(&socket,super::super::RpcLimits::default()).unwrap());
        assert!(NativeChildBatch::prepare(client.clone(),1,7,vec![(2,"a".into()),(2,"b".into())]).is_err());
        let batch=NativeChildBatch::prepare(client.clone(),1,7,vec![(2,"a".into()),(3,"b".into())]).unwrap();
        omni_native_runtime::task::block_on(async {
            assert!(batch.admit_async().await.is_err());
            assert!(batch.admit_async().await.is_err());
            batch.admit_async().await.unwrap();
        });
        client.close();data_thread.join().unwrap();owner_thread.join().unwrap();
    }
}
