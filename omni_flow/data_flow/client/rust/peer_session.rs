use super::RpcClient;
use crate::global_param::peer_session::{
    PeerParticipant, PeerSessionMeta, PeerSessionSlotView, PeerSyncMode,
};
use crate::service::models::NativeKvConfig;
use crate::service::runtime::PeerSessionRequest;
use crate::types::{DataFlowError, Result};
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct PeerSyncReceipt {
    pub epoch: u64,
    pub start_page: usize,
    pub end_page: usize,
    pub synced_peers: usize,
}

#[derive(Clone, Debug)]
pub struct PeerSessionPresence {
    pub has_peers: bool,
    pub active_session: bool,
    pub parameter: String,
    pub revision: String,
    pub domain_key: String,
    pub peers: Vec<PeerParticipant>,
}

impl RpcClient {
    pub async fn has_peer_session_peers_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        kv_config: NativeKvConfig,
    ) -> Result<PeerSessionPresence> {
        let owner = self.owner()?;
        let payload = PeerSessionRequest::HasPeers {
            owner,
            request,
            session_id,
            parameter,
            revision,
            kv_config,
        };
        let response = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        let peers: Vec<PeerParticipant> =
            serde_json::from_value(response["peers"].clone()).map_err(DataFlowError::from)?;
        Ok(PeerSessionPresence {
            has_peers: response["has_peers"].as_bool().unwrap_or(false),
            active_session: response["active_session"].as_bool().unwrap_or(false),
            parameter: response["parameter"].as_str().unwrap_or_default().to_owned(),
            revision: response["revision"].as_str().unwrap_or_default().to_owned(),
            domain_key: response["domain_key"].as_str().unwrap_or_default().to_owned(),
            peers,
        })
    }

    pub async fn register_peer_subscribers_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        peers: Vec<PeerParticipant>,
    ) -> Result<()> {
        self.register_peer_subscribers_with_handoff_async(
            request,
            session_id,
            parameter,
            revision,
            peers,
            Vec::new(),
        )
        .await
    }

    pub async fn register_peer_subscribers_with_handoff_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        peers: Vec<PeerParticipant>,
        foreground_handoff_roles: Vec<String>,
    ) -> Result<()> {
        let owner = self.owner()?;
        let payload = PeerSessionRequest::RegisterSubscribers {
            owner,
            request,
            session_id,
            parameter,
            revision,
            peers,
            foreground_handoff_roles,
        };
        let _ = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_peer_session_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
    ) -> Result<PeerSessionSlotView> {
        self.ensure_peer_session_with_allocation_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            target_tokens,
            ttl_ms,
            kv_config,
            peers,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_peer_session_with_allocation_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
    ) -> Result<PeerSessionSlotView> {
        self.ensure_peer_session_with_allocation_and_wait_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            target_tokens,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_peer_session_with_allocation_and_wait_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
    ) -> Result<PeerSessionSlotView> {
        self.ensure_peer_session_with_options_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            target_tokens,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ensure_peer_session_compact_with_allocation_and_wait_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
    ) -> Result<PeerSessionSlotView> {
        self.ensure_peer_session_with_options_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            target_tokens,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn ensure_peer_session_with_options_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        target_tokens: usize,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
        omit_slot_projections: bool,
    ) -> Result<PeerSessionSlotView> {
        let owner = self.owner()?;
        let _admission = self.bind_scoped_admission_pools(
            super::kv_sequence::components(&kv_config)?
                .into_iter()
                .map(|c| (true, c.pool)),
        );
        let payload = PeerSessionRequest::Ensure {
            owner,
            request,
            session_id,
            parameter,
            revision,
            page_size,
            target_tokens,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            omit_slot_projections,
        };
        let response = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        serde_json::from_value(response).map_err(DataFlowError::from)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sync_peer_range_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        domain_key: String,
        token_offset: usize,
        token_len: usize,
        epoch: u64,
        sync_mode: PeerSyncMode,
        meta: PeerSessionMeta,
    ) -> Result<PeerSyncReceipt> {
        let owner = self.owner()?;
        let payload = PeerSessionRequest::SyncRange {
            owner,
            request,
            session_id,
            parameter,
            revision,
            domain_key,
            token_offset,
            token_len,
            epoch,
            sync_mode,
            meta,
        };
        let response = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        Ok(PeerSyncReceipt {
            epoch: response["epoch"]
                .as_u64()
                .ok_or_else(|| DataFlowError::Invalid("peer sync reply missing epoch".into()))?,
            start_page: response["start_page"].as_u64().unwrap_or(0) as usize,
            end_page: response["end_page"].as_u64().unwrap_or(0) as usize,
            synced_peers: response["synced_peers"].as_u64().unwrap_or(0) as usize,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_allocation_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            None,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_with_allocation_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_known_epoch_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            None,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_with_known_epoch_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_known_state_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            known_epoch,
            None,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_with_known_state_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_known_state_and_wait_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            known_epoch,
            known_incarnation,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_with_known_state_and_wait_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_options_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            known_epoch,
            known_incarnation,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn acquire_peer_session_compact_with_known_state_and_wait_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
    ) -> Result<PeerSessionSlotView> {
        self.acquire_peer_session_with_options_async(
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            known_epoch,
            known_incarnation,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            true,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn acquire_peer_session_with_options_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        page_size: usize,
        min_epoch: u64,
        known_epoch: Option<u64>,
        known_incarnation: Option<u64>,
        required_tokens: usize,
        wait_timeout_ms: Option<u64>,
        ttl_ms: Option<u64>,
        kv_config: NativeKvConfig,
        peers: Vec<PeerParticipant>,
        allocation_operation: Option<u64>,
        allocation_start_page: Option<usize>,
        allocation_wait_ms: Option<u64>,
        omit_slot_projections: bool,
    ) -> Result<PeerSessionSlotView> {
        let owner = self.owner()?;
        let _admission = self.bind_scoped_admission_pools(
            super::kv_sequence::components(&kv_config)?
                .into_iter()
                .map(|c| (true, c.pool)),
        );
        let payload = PeerSessionRequest::Acquire {
            owner,
            request,
            session_id,
            parameter,
            revision,
            page_size,
            min_epoch,
            known_epoch,
            known_incarnation,
            required_tokens,
            wait_timeout_ms,
            ttl_ms,
            kv_config,
            peers,
            allocation_operation,
            allocation_start_page,
            allocation_wait_ms,
            omit_slot_projections,
        };
        let response = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        serde_json::from_value(response).map_err(DataFlowError::from)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn release_peer_session_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        domain_key: String,
        cancel: bool,
        reason: String,
    ) -> Result<usize> {
        self.release_peer_session_incarnation_async(
            request,
            session_id,
            parameter,
            revision,
            domain_key,
            cancel,
            reason,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn release_peer_session_incarnation_async(
        &self,
        request: u64,
        session_id: String,
        parameter: String,
        revision: String,
        domain_key: String,
        cancel: bool,
        reason: String,
        expected_incarnation: Option<u64>,
    ) -> Result<usize> {
        let owner = self.owner()?;
        let payload = PeerSessionRequest::Release {
            owner,
            request,
            session_id,
            parameter,
            revision,
            domain_key,
            cancel,
            reason,
            expected_incarnation,
        };
        let response = self
            .call_async(json!({
                "method": "peer_session",
                "request": payload,
            }))
            .await?;
        Ok(response["released"].as_u64().unwrap_or(0) as usize)
    }

    pub async fn peer_session_stats_async(&self) -> Result<Value> {
        let payload = PeerSessionRequest::Stats;
        self.call_async(json!({
            "method": "peer_session",
            "request": payload,
        }))
        .await
    }
}
