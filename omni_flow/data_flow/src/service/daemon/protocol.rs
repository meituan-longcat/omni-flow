use serde::Deserialize;

/// Service callers select configured resources/pools. They cannot submit raw
/// addresses, change policy, claim Ready, or override provider epochs/layouts.
#[derive(Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum ServiceRequest {
    /// Unified MM request lifecycle transactions covering both tmp and global_param
    /// under a single (owner, request) scope.
    AcquireRequestResources {
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        #[serde(default)] name: Option<String>,
        #[serde(default)] session: Option<String>,
        #[serde(default)] allocation_wait_ms: Option<[u64; 2]>,
        #[serde(default)] trace: Option<super::observability::TraceContext>,
        #[serde(default)] tmp_bytes: Option<usize>,
        #[serde(default)] tmp_tensors: Vec<super::tmp::TmpRequest>,
        #[serde(default)] global_prepare: Option<super::resource_prepare::ResourcePrepareRequest>,
    },
    PublishRequestResources {
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        #[serde(default)] tmp_publications: Vec<super::tmp::TmpRequest>,
        #[serde(default)] global_publications: Vec<super::transfers::TransferRequest>,
    },
    ReleaseRequestResources {
        owner: crate::lifecycle::OwnerToken,
        request: u64,
        #[serde(default)] snapshot_operations: Vec<u64>,
        #[serde(default)] allocation_operations: Vec<u64>,
        #[serde(default)] retire_operations: Vec<u64>,
        #[serde(default)] release_tmp_names: Vec<String>,
        #[serde(default)] retire_receipt: bool,
        #[serde(default)] verify_global_integrity: bool,
        #[serde(default)] release_request: bool,
        #[serde(default)] child: Option<crate::global_param::transfers::RequestChildRelease>,
        #[serde(default)] wait_ms: Option<u64>,
    },
    /// Explicit bounded CPU observation, on the data lane, never the control reserve.
    InspectPools {pools:Vec<String>,max_records:usize},
    PoolLoad {pools:Vec<String>,#[serde(default)] models:Vec<(String,String)>,#[serde(default)] devices:Option<Vec<u32>>},
    AdmissionPressure {
        pools:Vec<String>,
        recovery_ns:u64,
        #[serde(default)] tmp_bytes:Option<usize>,
    },
    /// Observation wait_ms=0 subscribes until authoritative completion; 1..=1000 requests a bounded snapshot.
    ObserveTensorProducer { owner:crate::lifecycle::OwnerToken, request:u64, operation:u64, wait_ms:u64 },
    ObserveRequestRelease { owner:crate::lifecycle::OwnerToken, request:u64, wait_ms:u64 },
    // null: immediate snapshot; 0: terminal wait; 1..=1000: bounded observation.
    ObserveOperations { owner:crate::lifecycle::OwnerToken, request:u64, operations:Vec<u64>, wait_ms:Option<u64>, #[serde(default)] native_completion:bool },
    Observe {query:super::observability::Query},
    ActivateSession {owner:crate::lifecycle::OwnerToken,request:u64,session:String,service_id:String,#[serde(default)]ensure:bool,#[serde(default)]receipt_only:bool},
    SessionService {session:String},
    ReleaseSessionCacheProtection {owner:crate::lifecycle::OwnerToken,request:u64,session:String},
    RetireSessionService {owner:crate::lifecycle::OwnerToken,request:u64,session:String,service_id:String},
    HoldSession {owner:crate::lifecycle::OwnerToken,request:u64,session:String,role:String,ipc:String},
    RegisterManagementPools {owner:crate::lifecycle::OwnerToken,request:u64,deployment:super::models::ModelDeploymentDeclaration},
    RegisterManagementMember {owner:crate::lifecycle::OwnerToken,request:u64,member:super::models::ModelRegistrationDeclaration,deployment:super::models::ModelDeploymentDeclaration},
    BindRequestDeployment {owner:crate::lifecycle::OwnerToken,request:u64,deployment_id:String},
    FreezeManagementDeployment {deployment_id:String},
    DescribeManagementDeployment {deployment_id:String},
    DescribeManagementGroup {group_id:String},
    DescribeManagementLayout {layout_id:String},
    DescribeManagementTransfer {source_layout_id:String,target_layout_id:String},
    RegisterModel {owner:crate::lifecycle::OwnerToken,request:u64,manifest:super::models::ModelManifest,domain:Vec<super::models::ModelRegistrationDeclaration>},
    ActivateModel {owner:crate::lifecycle::OwnerToken,request:u64,pools:Vec<String>},
    DescribeModelRegistrations {parameter:String,revision:String},
    DescribeModels {parameter:String,revision:String},
    ReleaseModelWorkspace {owner:crate::lifecycle::OwnerToken,request:u64,pools:Vec<String>,wait_ms:u64,#[serde(default)] workspace_id:Option<String>},
    ModelWorkspace {owner:crate::lifecycle::OwnerToken,request:u64,counts:std::collections::BTreeMap<String,usize>,wait_ms:u64,#[serde(default)] cohort:Option<Vec<super::models::WorkspaceRegistration>>},
    RegisterTierRoutes {owner:crate::lifecycle::OwnerToken,request:u64,routes:Vec<super::tiering::TierRoute>},
    Register {request:super::registry::RegisterRequest},
    RetireRegistration {owner:crate::lifecycle::OwnerToken,request:u64},
    ReconcileModelRegistrations {spec:super::models::ModelReconcileSpec},
    RegisterAlignedGroup {request:super::registry::AlignedGroupRequest},
    NegotiateCapacity {request:super::capacity::CapacityRequest},
    AuthorizeManagementCopy {owner:crate::lifecycle::OwnerToken,request:u64,allocation_operation:u64,writer_operation:u64},
    AuthorizeRequestCopy {owner:crate::lifecycle::OwnerToken,request:u64,allocation_operation:u64,writer_operation:u64,master_endpoint:String,master_epoch:u64},
    DispatchRequestCopy {provider:String,request:super::remote::AuthorizedRequestCopy},
    CopyIntoRequest {owner:crate::lifecycle::OwnerToken,request:u64,operation_id:u64,copy:super::transfers::RequestCopy},
    PeerSession {request:super::runtime::PeerSessionRequest},
    Transfer {request:super::transfers::TransferRequest},
    Global {request:super::global::GlobalRequest},
    Tmp { request: super::tmp::TmpRequest },
    CpuWeight { request: super::weights::WeightRequest },
    Initialize { resource: String, component: String, page_id: u64, pool: String, bytes: Vec<u8> },
    Copy { resource: String, component: String, page_id: u64, source: String, target: String },
    Read { resource: String, component: String, page_id: u64, pool: String },
    Evict {
        resource: String,
        component: String,
        page_id: u64,
        pool: String,
        #[serde(default)]
        layout: Option<String>,
    },
    Snapshot { resource: String, component: String, page_id: u64 },
    Health,
    Liveness,
    TmpHealth {
        #[serde(default)]
        probe_bytes: Option<usize>,
    },
    GlobalHealth {
        #[serde(default)]
        pool: Option<String>,
    },
    /// Non-blocking compute-side prefill timing feedback used to self-calibrate
    /// automatic compute-vs-fetch cutoff decisions without engine/model hardcoding.
    RecordComputeObservation {
        #[serde(default)]
        parameter: Option<String>,
        #[serde(default)]
        resource: Option<String>,
        prefix_tokens: usize,
        extend_tokens: usize,
        compute_us: u64,
        #[serde(default)]
        active_inflight: usize,
    },
    /// Read-only observability snapshot of calibrated 6-tier/peer transfer rates
    /// and observed compute cost curves.
    TierCostSnapshot {
        #[serde(default)]
        parameter: Option<String>,
    },
    TransportLimits,
    Shutdown,
}

impl ServiceRequest {
    /// Operations accepted by the reserved control listener, including legacy
    /// cleanup callers. Copy/Redis/disk work cannot opt into that listener.
    /// New clients may use ordinary capacity for bulk completion, with control
    /// fallback retained when ordinary capacity is blocked on those same ACKs.
    pub fn is_control(&self) -> bool {
        use super::transfers::TransferRequest::*;
        matches!(self, Self::PoolLoad {..} | Self::AdmissionPressure {..} | Self::Health | Self::Liveness | Self::TransportLimits | Self::Shutdown | Self::Observe {..}
            | Self::TmpHealth {..} | Self::GlobalHealth {..}
            | Self::RecordComputeObservation {..} | Self::TierCostSnapshot {..}
            | Self::ReleaseRequestResources { release_request: true, .. }
            | Self::PeerSession { request: super::runtime::PeerSessionRequest::Release { .. } | super::runtime::PeerSessionRequest::Stats }
            | Self::Transfer { request: Status { .. } | StatusBatch { .. }
                | AuthorizeCheckpointStaging { .. } | CompleteCheckpointStaging { .. } | ReleaseCheckpointStaging { .. } | CloseCheckpointStaging { .. }
                | CloseOwner { .. } | PollRequest { .. } | InterruptRequestCapacityWaits { .. } | CancelRequest { .. } | ReleaseRequest { .. }
                | PrivateNativeProducerRetired { .. } | RetireNativeOperations { .. } | CancelPreload { .. }
                | Cancel { .. } | CancelBatch { .. } | Forget { .. } | ForgetBatch { .. } }
            | Self::CpuWeight { request: super::weights::WeightRequest::Status { .. } })
    }
    /// Fresh-work pressure probes can use ordinary capacity without holding
    /// the cancellation reserve. Keep control fallback: ordinary work may be
    /// stalled on the resource pressure this observation needs to report.
    /// This changes only transport selection, never caches admission results.
    pub fn prefers_data_capacity(&self)->bool {
        self.is_bulk_control() || matches!(self,Self::AdmissionPressure {..})
    }
    /// Receipt compaction may destroy a large original result inventory.
    /// It can use ordinary capacity, but must retain control fallback to make
    /// progress when data calls depend on its resource ACK. Legacy control
    /// eligibility, actual ACK and physical drain are unchanged.
    pub fn is_bulk_control(&self)->bool {
        use super::transfers::TransferRequest::*;
        matches!(self,Self::Transfer {request:
            RetireNativeOperations {..}
                | Forget {..} | ForgetBatch {..}})
    }
}

/// A separate listener reserves connection capacity as well as executor slots.
pub fn control_socket(socket: &std::path::Path) -> std::path::PathBuf {
    let mut path = socket.as_os_str().to_os_string(); path.push(".control"); path.into()
}

/// Dedicated process-lifetime connection, separate from transient RPC sockets.
pub fn owner_socket(socket: &std::path::Path) -> std::path::PathBuf {
    let mut path = socket.as_os_str().to_os_string(); path.push(".owner"); path.into()
}

/// The accepted connection becomes the native event lifetime channel after
/// its descriptor response; it is never reused for ordinary RPC frames.
pub fn producer_socket(socket: &std::path::Path) -> std::path::PathBuf {
    let mut path = socket.as_os_str().to_os_string(); path.push(".producer"); path.into()
}

#[derive(Clone, Debug, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerAttach {
    pub owner: crate::global_param::transfers::OwnerToken,
    pub request: u64, pub operation: u64,
    pub participant: crate::global_param::request_refs::RankComponent,
}

#[derive(serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolAttach {
    pub owner: crate::global_param::transfers::OwnerToken,
    pub request: u64, pub operation: u64,
    pub pool: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum NativeAttach {
    Host(HostAttach),
    Producer(ProducerAttachWire),
    Pool(PoolAttachWire),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProducerAttachWire {
    #[serde(flatten)]
    pub inner: ProducerAttach,
    #[serde(default)]
    pub peer_tgid: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PoolAttachWire {
    #[serde(flatten)]
    pub inner: PoolAttach,
    #[serde(default)]
    pub peer_tgid: Option<i32>,
}
#[derive(serde::Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostAttach {
    pub owner:crate::global_param::transfers::OwnerToken,pub request:u64,pub operation:u64,
    pub participant:crate::global_param::request_refs::RankComponent,pub host:bool,
}
pub(crate) struct NativeReply {pub data:serde_json::Value, pub fds:Vec<std::fs::File>}

/// Waiting observers cannot consume data or cancellation connection capacity.
pub fn observation_socket(socket: &std::path::Path) -> std::path::PathBuf {
    let mut path = socket.as_os_str().to_os_string(); path.push(".observe"); path.into()
}

#[cfg(test)]
mod request_copy_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn master_copy_dispatch_keeps_network_actions_off_reserved_control_lane() {
        for action in [json!({"kind":"observe","wait_ms":1}),json!({"kind":"cancel"}),
            json!({"kind":"submit","copy":{"source":"frozen","plan":{"allocation_operation":1,"writer_operation":2,"sources":[],"targets":[]}}})] {
            let wire=json!({"method":"dispatch_request_copy","provider":"127.0.0.1:1234",
                "request":{"grant":{"owner":{"epoch":1,"id":2},"request":3,"allocation_operation":1,
                    "writer_operation":2,"master_endpoint":"master","master_epoch":4,"secret":vec![0;32]},
                    "operation_id":5,"action":action}});
            let request:ServiceRequest=serde_json::from_value(wire).unwrap();
            assert!(!request.is_control());
        }
    }
    #[test]
    fn copy_requires_explicit_source_and_uses_data_lane() {
        for (source, items) in [("published", "copies"), ("frozen", "targets")] {
            let mut plan=json!({"allocation_operation":1,"writer_operation":2});
            plan[items]=json!([]);
            if source=="frozen" {plan["sources"]=json!([]);}
            let mut wire=json!({"method":"copy_into_request","owner":{"epoch":1,"id":2},
                "request":3,"operation_id":4,"copy":{"source":source,"plan":plan}});
            let request:ServiceRequest=serde_json::from_value(wire.clone()).unwrap();
            assert!(!request.is_control());
            if source=="frozen" {
                let mut obsolete=wire.clone();obsolete["copy"]["plan"]=json!({"allocation_operation":1,"writer_operation":2,"batches":[]});
                assert!(serde_json::from_value::<ServiceRequest>(obsolete).is_err(),"paired source/slot protocol is removed");
            }
            wire["copy"].as_object_mut().unwrap().remove("source");
            assert!(serde_json::from_value::<ServiceRequest>(wire).is_err());
        }
    }

    #[test]
    fn removed_landing_wire_is_rejected() {
        for operation in ["submit_request_landing_v1", "submit_frozen_request_landing_v1"] {
            let wire=json!({"method":"transfer","request":{"operation":operation,
                "owner":{"epoch":1,"id":2},"request":3,"operation_id":4,
                "plan":{"allocation_operation":1,"writer_operation":2,"copies":[]}}});
            assert!(serde_json::from_value::<ServiceRequest>(wire).is_err());
        }
    }
}

/// Owned observation data stays typed until the transport's single encoding
/// step. Field replies serve producer/release observations, not a fallback IO path.
#[derive(serde::Serialize)]
#[serde(untagged)]
pub(crate) enum ObservationReply {
    Operations {operations:Vec<crate::global_param::transfers::OperationReport>},
    Fields(serde_json::Value),
}

#[cfg(test)]
mod inspection_tests {
    #[test]
    fn explicit_pool_inspection_never_uses_reserved_control_capacity() {
        let request:super::ServiceRequest=serde_json::from_str(r#"{"method":"inspect_pools","pools":["registered"],"max_records":64}"#).unwrap();
        assert!(!request.is_control());
        assert!(serde_json::from_str::<super::ServiceRequest>(r#"{"method":"inspect_pools","pools":["registered"],"max_records":64,"control":true}"#).is_err());
    }
}

#[cfg(test)]
mod lane_preference_tests {
    use super::ServiceRequest;
    use crate::{lifecycle::OwnerToken,global_param::transfers::TransferToken,service::transfers::TransferRequest as T};
    #[test]
    fn admission_observation_shares_capacity_without_moving_cancellation() {
        let probe=ServiceRequest::AdmissionPressure {pools:vec!["pool".into()],recovery_ns:1,tmp_bytes:None};
        assert!(probe.is_control());assert!(probe.prefers_data_capacity());
        assert!(!ServiceRequest::Health.prefers_data_capacity());
        let cancel=ServiceRequest::Transfer {request:T::CancelRequest {owner:OwnerToken {epoch:1,id:2},request:1}};
        assert!(cancel.is_control());assert!(!cancel.prefers_data_capacity());
    }
    #[test]
    fn bulk_completion_uses_ordinary_capacity_and_keeps_legacy_control_eligibility() {
        let owner=OwnerToken {epoch:1,id:2};let token=TransferToken {epoch:1,id:3};
        for request in [T::RetireNativeOperations {owner,request:1,operations:vec![4]},
            T::Forget {token},T::ForgetBatch {tokens:vec![token]}] {
            let request=ServiceRequest::Transfer {request};
            assert!(request.is_control(),"old clients must still be accepted");
            assert!(request.is_bulk_control());
        }
        for request in [ServiceRequest::Health,ServiceRequest::Liveness,ServiceRequest::TransportLimits,ServiceRequest::Shutdown,
            ServiceRequest::Transfer {request:T::CancelRequest {owner,request:1}},
            ServiceRequest::Transfer {request:T::ReleaseRequest {owner,request:1,child:None,verify_global_integrity:false}},
            ServiceRequest::Transfer {request:T::CloseOwner {owner}},
            ServiceRequest::Transfer {request:T::Cancel {token}},
            ServiceRequest::Transfer {request:T::CancelBatch {tokens:vec![token]}}] {
            assert!(request.is_control());assert!(!request.is_bulk_control());
        }
    }
    #[test]
    fn symmetric_admission_and_release_extensions_preserve_wire_compatibility() {
        let probe: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "admission_pressure",
            "pools": ["kv_gpu"],
            "recovery_ns": 1000,
            "tmp_bytes": 4096
        })).unwrap();
        assert!(probe.is_control());
        assert!(probe.prefers_data_capacity());
        let release: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "transfer",
            "request": {
                "operation": "release_request",
                "owner": {"epoch": 1, "id": 2},
                "request": 9,
                "verify_global_integrity": true
            }
        })).unwrap();
        assert!(release.is_control());
        let batch: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "transfer",
            "request": {
                "operation": "release_prepared_resources",
                "owner": {"epoch": 1, "id": 2},
                "request": 9,
                "snapshot_operations": [11],
                "allocation_operations": [12],
                "retire_receipt": true
            }
        })).unwrap();
        assert!(!batch.is_control());
        let acquire: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "acquire_request_resources",
            "owner": {"epoch": 1, "id": 2},
            "request": 15,
            "tmp_bytes": 4096
        })).unwrap();
        assert!(!acquire.is_control());
        let publish: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "publish_request_resources",
            "owner": {"epoch": 1, "id": 2},
            "request": 15
        })).unwrap();
        assert!(!publish.is_control());
        let unified_release: ServiceRequest = serde_json::from_value(serde_json::json!({
            "method": "release_request_resources",
            "owner": {"epoch": 1, "id": 2},
            "request": 15,
            "verify_global_integrity": true,
            "release_request": true
        })).unwrap();
        assert!(unified_release.is_control());
    }
}
