//! Graph context activation; state remains owned by engine::GraphCallContext.
use super::*;

// Completion retains causal coordinates, never a second copy of admitted input.
// The original activation and its resource capabilities move into execution.
struct ActivationCompletion {
    activation_id: String,
    node_key: String,
}


fn activation_routed_dp(action: &ActivationRequest) -> Result<Option<i64>> {
    let mut selected = None;
    let mut bound = 0usize;
    for event in &action.contributing_events {
        if let Some(value) = event
            .framework_meta
            .get(crate::protocol::events::ROUTED_DP_INDEX)
        {
            let index = value
                .as_i64()
                .filter(|index| *index >= 0)
                .ok_or_else(|| Error::Protocol("activation has an invalid routed DP index".into()))?;
            if selected.is_some_and(|previous| previous != index) {
                return Err(Error::Protocol(
                    "activation inputs target different DP replicas".into(),
                ));
            }
            selected = Some(index);
            bound += 1;
        }
    }
    if bound != 0 && bound != action.contributing_events.len() {
        return Err(Error::Protocol(
            "activation inputs have incomplete DP route binding".into(),
        ));
    }
    Ok(selected)
}

impl GraphCallContext {
    pub(super) fn schedule_source(self: &Arc<Self>) -> Result<()> {
        self.wait_initialized()?;
        let (waiters, skip) = {
            let mut state = self.state.lock().unwrap();
            if state.source_scheduled || state.finished {
                return Ok(());
            }
            state.source_scheduled = true;
            if !self.allows_business() {
                state.lifecycle.close_source();
                Self::record_work_close(&mut state, "source".into())?;
                (std::mem::take(&mut state.started_waiters), true)
            } else {
                state.started = true;
                state.lifecycle.activity.acquire("activation", 1)?;
                (std::mem::take(&mut state.started_waiters), false)
            }
        };
        for waiter in waiters {
            waiter.resolve(!skip);
        }
        if skip {
            self.notify_source_drained();
            self.maybe_finish();
            return Ok(());
        }
        let engine = self.engine()?;
        let context = self.clone();
        let source_future = async move {
            let result = crate::support::task::catch_result(async {
                context.run_source()?.await
            }, "graph source panicked").await;
            context.complete_source(result).await;
            drop(engine);
        };
        if self.is_native_execution()
            || (omni_native_runtime::task::in_native_execution()
                && std::thread::current()
                    .name()
                    .is_some_and(|name| name.starts_with("bridge-future-")))
        {
            crate::support::task::Task::spawn(source_future);
        } else {
            crate::support::task::Task::spawn_background(source_future);
        }
        Ok(())
    }
    pub(super) async fn complete_source(self: &Arc<Self>, result: Result<()>) {
        if let Err(error) = result {
            self.fail_error_async(error).await;
        }
        {
            let mut state = self.state.lock().unwrap();
            let _ = state.lifecycle.activity.release("activation", 1);
            state.lifecycle.close_source();
            if let Err(error) = Self::record_work_close(&mut state, "source".into()) {
                state.lifecycle.fail(error.to_string(), None);
            }
        }
        self.notify_source_drained();
        self.maybe_finish();
    }
    pub(super) fn run_source(self: &Arc<Self>) -> Result<ForwardFuture> {
        let _span = probes::enter(None);
        self.mark_resource_activity();
        let engine = self.engine()?;
        let (inputs, rename_inputs) = {
            let mut state = self.state.lock().unwrap();
            (
                state.inputs.take().unwrap_or_default(),
                state.rename_source_inputs,
            )
        };
        let activation = deterministic_id(
            "activation/graph-call",
            vec![self.request.canonical(), self.graph_call.as_str().into()],
        )?;
        if inputs.is_empty() {
            let context = self.clone();
            return Ok(Box::pin(async move {
                context.emit_terminal(&activation, &context.graph_call, &[],
                    TerminalOutcome::Empty, None, &[]).await
            }));
        }
        let context = self.clone();
        Ok(Box::pin(async move {
            for (ordinal, inputs) in inputs.into_iter().enumerate() {
                if !context.allows_business() {
                    return Err(Error::Settled);
                }
                let inputs = if rename_inputs {
                    rename_fields(inputs, &engine.plan.input_name_map(&context.graph_call))
                } else {
                    inputs
                };
                let inputs =
                    rename_fields(inputs, &engine.plan.output_name_map(&context.graph_call));
                let draft = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    context.draft_yield(&activation, &context.graph_call, &[], ordinal as u64, inputs, &[], &[])
                })).unwrap_or_else(|_| Err(Error::Runtime("graph source preparation panicked".into())))?;
                let frame = context.prepare_frame_async(draft).await?;
                context.deliver_frame_async(frame).await?;
            }
            Ok(())
        }))
    }
    pub fn receive(self: &Arc<Self>, event: Event, target: &str) -> Result<()> {
        self.receive_with_work(event, target, None)
    }
    pub(super) fn receive_with_work(
        self: &Arc<Self>, event: Event, target: &str, work_id: Option<&str>,
    ) -> Result<()> {
        crate::support::task::block_on(self.receive_with_work_async(event,target,work_id,true))
    }
    pub async fn receive_async(self:&Arc<Self>,event:Event,target:&str)->Result<()> {
        self.receive_with_work_async(event,target,None,false).await
    }
    pub(super) async fn receive_with_work_async(self:&Arc<Self>,event:Event,target:&str,work_id:Option<&str>,callbacks_inline:bool)->Result<()> {
        let is_data = matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_));
        let diagnostic=if is_data {
            crate::observability::first_output::FirstOutput::once_for_target("engine_receive_data",&self.request,target)
        } else {Default::default()};
        // An owned envelope must become active atomically with publishing its
        // Work input. Otherwise a concurrent remote flush can acknowledge it
        // before this receiver has even begun dispatching its business event.
        let started_target = (!matches!(&event, Event::WorkBatch(_))).then_some(target);
        let owned = work_id
            .map(|work_id| self.begin_delivery_lease(is_data, Some(work_id), started_target))
            .transpose()?;
        #[cfg(test)]
        if work_id.is_some() { tests::observe_owned_delivery(self); }
        if !self.allows_business() {
            if !self.remote {
                if let Event::DataEvent(mut data) = event {
                    let inline_work = data.inline_work_batch.take().or_else(|| {
                        data.framework_meta
                            .remove("inline_work_batch")
                            .and_then(|v| serde_json::from_value::<WorkBatch>(v).ok())
                    });
                    if let Some(batch) = inline_work {
                        if batch.request == self.request && batch.validate().is_ok() {
                            let mut state = self.state.lock().unwrap();
                            let _ = state
                                .work
                                .apply(&batch.message_id, batch.opened, batch.closed);
                            drop(state);
                            self.maybe_finish();
                        }
                    }
                }
            }
            return Ok(());
        }
        if event.request() != &self.request {
            return Err(Error::Runtime(
                "request binding received another request".into(),
            ));
        }
        if let Event::WorkBatch(batch) = event {
            let mut state = self.state.lock().unwrap();
            state
                .work
                .apply(&batch.message_id, batch.opened, batch.closed)?;
            drop(state);
            self.maybe_finish();
            return Ok(());
        }
        let coordinator = self.coordinators.get(target).ok_or_else(|| {
            Error::Runtime(format!("request has no local coordinator {target:?}"))
        })?;
        let lease = match owned {
            Some(owned) => owned,
            None => self.begin_delivery_lease(is_data, None, started_target)?,
        };
        let adopt_user_meta = |meta: &Fields| {
            if !meta.is_empty() {
                let mut state = self.state.lock().unwrap();
                for (name, value) in meta {
                    if !state.user_meta.contains_key(name) {
                        state.user_meta.insert(name.clone(), value.clone());
                    }
                }
            }
        };
        match &event {
            Event::DataEvent(data) => {
                adopt_user_meta(&data.user_meta);
                if let Some(hash) = crate::discovery::prefix_affinity::extract_hash_from_framework_meta(&data.framework_meta) {
                    let mut state = self.state.lock().unwrap();
                    if state.sys_prompt_hash.is_none() {
                        state.sys_prompt_hash = Some(hash);
                    }
                }
                if let Some(hints) = data.framework_meta.get(crate::protocol::events::ROUTE_DECISION_HINTS) {
                    if hints.is_object() {
                        let mut state = self.state.lock().unwrap();
                        state.route_hints = Some(hints.clone());
                    }
                }
            }
            Event::DataEventBatch(batch) => {
                if let Some(first) = batch.events.first() {
                    adopt_user_meta(&first.user_meta);
                    if let Some(hash) = crate::discovery::prefix_affinity::extract_hash_from_framework_meta(&first.framework_meta) {
                        let mut state = self.state.lock().unwrap();
                        if state.sys_prompt_hash.is_none() {
                            state.sys_prompt_hash = Some(hash);
                        }
                    }
                    if let Some(hints) = first.framework_meta.get(crate::protocol::events::ROUTE_DECISION_HINTS) {
                        if hints.is_object() {
                            let mut state = self.state.lock().unwrap();
                            state.route_hints = Some(hints.clone());
                        }
                    }
                }
            }
            _ => {}
        }
        diagnostic.mark("activity_prepared");
        let inbound = lease.admit().await?;
        diagnostic.mark("activity_admitted");
        let result = async {
            let engine = self.engine()?;
            let materializer = if self.is_native_execution() {
                crate::protocol::native_wire::event(&event)?;
                self.native_execution.as_ref().and_then(|view|view.inbound.clone()).map(InboundBoundary::Async)
            } else if engine.has_inbound_materializer.load(Ordering::Acquire) {
                engine.inbound_materializer.lock().unwrap().clone()
            } else {
                None
            };
            diagnostic.mark("materializer_selected");
            #[inline]
            fn routing_hash(data: &crate::protocol::DataEvent) -> u64 {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                data.event_id.hash(&mut h);
                data.activation_id.hash(&mut h);
                data.source_node.hash(&mut h);
                data.route_id.hash(&mut h);
                data.group_id.hash(&mut h);
                data.slot_id.hash(&mut h);
                data.order_lane_id.hash(&mut h);
                data.predecessor_delivery_id.hash(&mut h);
                data.order_event_id.hash(&mut h);
                data.lease_id.hash(&mut h);
                data.broadcast_ordinal.hash(&mut h);
                data.path.len().hash(&mut h);
                if let Some(tail) = data.path.last() {
                    tail.hash(&mut h);
                }
                data.inline_settlements.len().hash(&mut h);
                for settlement in &data.inline_settlements {
                    settlement.delivery_id.hash(&mut h);
                    settlement.event_id.hash(&mut h);
                }
                data.inline_lease_seals.len().hash(&mut h);
                for seal in &data.inline_lease_seals {
                    seal.lease_id.hash(&mut h);
                }
                data.inline_lease_memberships.len().hash(&mut h);
                for member in &data.inline_lease_memberships {
                    member.lease_id.hash(&mut h);
                }
                data.inline_order_memberships.len().hash(&mut h);
                for member in &data.inline_order_memberships {
                    member.order_event_id.hash(&mut h);
                }
                if let Some(work) = &data.inline_work_batch {
                    work.message_id.hash(&mut h);
                }
                h.finish()
            }
            let event = match (event, materializer) {
                (Event::DataEvent(data), Some(materializer)) => {
                    if !self.allows_business() {
                        return Ok(());
                    }
                    // Preserve the checked routing identity, not a second copy
                    // of every input tensor descriptor or JSON payload value.
                    let identity = (data.request.clone(), data.delivery_id.clone(), data.target_node.clone());
                    let before_routing = routing_hash(&data);
                    let value = match materializer {
                        InboundBoundary::Async(callback)=>crate::support::task::catch_result(
                            callback(data,engine.plan.clone(),self.clone()), "inbound materializer panicked").await?,
                        InboundBoundary::Sync(callback) if callbacks_inline=>
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(&data,&engine.plan)))
                                .unwrap_or_else(|_|Err(Error::Runtime("inbound materializer panicked".into())))?,
                        InboundBoundary::Sync(callback)=> {
                            let (ready,done)=promise();let input=data;let plan=engine.plan.clone();
                            engine.control_pool.submit(Box::new(move || {
                                ready.resolve(std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(&input,&plan)))
                                    .unwrap_or_else(|_|Err(Error::Runtime("inbound materializer panicked".into()))));
                            }))?;
                            done.await.ok_or_else(||Error::Runtime("inbound callback worker stopped".into()))??
                        }
                    };
                    if value.request != identity.0
                        || value.delivery_id != identity.1
                        || value.target_node != identity.2
                    {
                        return Err(Error::Protocol(
                            "inbound materializer changed delivery identity".into(),
                        ));
                    }
                    if routing_hash(&value) != before_routing {
                        value.validate()?;
                    }
                    Event::DataEvent(value)
                }
                (Event::DataEventBatch(mut batch), Some(materializer)) => {
                    let mut materialized = Vec::with_capacity(batch.events.len());
                    for data in std::mem::take(&mut batch.events) {
                        let identity = (
                            data.request.clone(),
                            data.delivery_id.clone(),
                            data.target_node.clone(),
                        );
                        let before_routing = routing_hash(&data);
                        let value = match &materializer {
                            InboundBoundary::Async(callback) => crate::support::task::catch_result(
                                callback(data, engine.plan.clone(), self.clone()),
                                "inbound materializer panicked",
                            )
                            .await?,
                            InboundBoundary::Sync(callback) if callbacks_inline => {
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    callback(&data, &engine.plan)
                                }))
                                .unwrap_or_else(|_| {
                                    Err(Error::Runtime("inbound materializer panicked".into()))
                                })?
                            }
                            InboundBoundary::Sync(callback) => {
                                let (ready, done) = promise();
                                let input = data;
                                let plan = engine.plan.clone();
                                let callback = callback.clone();
                                engine.control_pool.submit(Box::new(move || {
                                    ready.resolve(
                                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                            || callback(&input, &plan),
                                        ))
                                        .unwrap_or_else(|_| {
                                            Err(Error::Runtime(
                                                "inbound materializer panicked".into(),
                                            ))
                                        }),
                                    );
                                }))?;
                                done.await.ok_or_else(|| {
                                    Error::Runtime("inbound callback worker stopped".into())
                                })??
                            }
                        };
                        if value.request != identity.0
                            || value.delivery_id != identity.1
                            || value.target_node != identity.2
                        {
                            return Err(Error::Protocol(
                                "inbound materializer changed delivery identity".into(),
                            ));
                        }
                        if routing_hash(&value) != before_routing {
                            value.validate()?;
                        }
                        materialized.push(value);
                    }
                    batch.events = materialized;
                    Event::DataEventBatch(batch)
                }
                (event, _) => event,
            };
            diagnostic.mark("materializer_finished");
            if !self.allows_business() {
                return Ok(());
            }
            if self.timeline.is_some() {
                let state = self.state.lock().unwrap();
                if let Some(timeline) = &self.timeline {
                    let user_meta = state.user_meta.clone();
                    drop(state);
                    match &event {
                        Event::DataEvent(data) => timeline.ingress(data, &user_meta),
                        Event::DataEventBatch(batch) => {
                            for data in &batch.events {
                                timeline.ingress(data, &user_meta);
                            }
                        }
                        _ => {}
                    }
                }
            }
            diagnostic.mark("coordinator_entered");
            let mut event = event;
            let extract_inlines = |data: &mut crate::protocol::DataEvent| -> Result<(
                Vec<crate::protocol::DeliverySettlement>,
                Vec<crate::protocol::LeaseSeal>,
                Option<WorkBatch>,
            )> {
                let mut seals = std::mem::take(&mut data.inline_lease_seals);
                let mut settlements = std::mem::take(&mut data.inline_settlements);
                let mut work_batch = data.inline_work_batch.take();
                if !data.framework_meta.is_empty() {
                    if let Some(value) = data.framework_meta.remove("inline_lease_seals") {
                        let parsed: Vec<crate::protocol::LeaseSeal> = serde_json::from_value(value)
                            .map_err(|e| Error::Protocol(e.to_string()))?;
                        seals.extend(parsed);
                    }
                    if let Some(value) = data.framework_meta.remove("inline_settlements") {
                        let parsed: Vec<crate::protocol::DeliverySettlement> =
                            serde_json::from_value(value)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                        settlements.extend(parsed);
                    }
                    if work_batch.is_none() {
                        if let Some(value) = data.framework_meta.remove("inline_work_batch") {
                            let parsed: WorkBatch = serde_json::from_value(value)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                            parsed.validate()?;
                            work_batch = Some(parsed);
                        }
                    }
                }
                Ok((settlements, seals, work_batch))
            };
            let mut inline_work_batches: smallvec::SmallVec<[WorkBatch; 1]> =
                smallvec::SmallVec::new();
            let actions = if let Event::DataEventBatch(batch) = event {
                let mut items = Vec::with_capacity(batch.events.len());
                for mut data in batch.events {
                    let (settlements, seals, work_batch) = extract_inlines(&mut data)?;
                    if let Some(wb) = work_batch {
                        inline_work_batches.push(wb);
                    }
                    items.push((Event::DataEvent(data), settlements, seals));
                }
                coordinator.receive_batch(items)?
            } else {
                let (inline_settlements, inline_seals) = if let Event::DataEvent(data) = &mut event
                {
                    let (s, l, wb) = extract_inlines(data)?;
                    if let Some(wb) = wb {
                        inline_work_batches.push(wb);
                    }
                    (s, l)
                } else {
                    (Vec::new(), Vec::new())
                };
                coordinator.receive_with_inlines(event, inline_settlements, inline_seals)?
            };
            diagnostic.mark("coordinator_finished");
            let result=self.run_actions_async(actions).await;
            diagnostic.mark("actions_scheduled");
            if result.is_ok() && !self.remote && !inline_work_batches.is_empty() {
                let transport = self.execution_transport(&engine);
                for batch in &inline_work_batches {
                    if batch.request != self.request {
                        return Err(Error::Runtime(
                            "inline work batch request does not match context".into(),
                        ));
                    }
                    if let Some(transport) = &transport {
                        if !batch.opened.is_empty() {
                            transport.register_work_destinations(&batch.request, &batch.opened)?;
                        }
                    }
                }
                let mut state = self.state.lock().unwrap();
                for batch in inline_work_batches {
                    state
                        .work
                        .apply(&batch.message_id, batch.opened, batch.closed)?;
                }
            }
            result
        }.await;
        if let Err(error) = &result {
            self.fail_error_async(error.clone()).await;
        }
        inbound.finish()?;
        diagnostic.mark("delivery_finished");
        result
    }
    pub fn run_actions(self: &Arc<Self>, actions: Vec<RuntimeAction>) -> Result<()> {
        crate::support::task::block_on(self.run_actions_async(actions))
    }
    pub(super) async fn run_actions_async(self: &Arc<Self>, actions: Vec<RuntimeAction>) -> Result<()> {
        if actions.len() <= 1 {
            for action in actions {
                match action {
                    RuntimeAction::Activation(activation) => self.schedule_activation(activation)?,
                    RuntimeAction::Skipped(skipped) => self.close_skipped(skipped).await?,
                }
            }
            return Ok(());
        }
        let engine = self.engine()?;
        let mut pending_batch: Vec<ActivationRequest> = Vec::new();
        let mut pending_forward: Option<Arc<dyn Forward>> = None;
        let mut pending_dp: Option<Option<i64>> = None;
        for action in actions {
            match action {
                RuntimeAction::Activation(activation) => {
                    let batchable_forward = if engine
                        .plan
                        .gc_sink_kind(&activation.node_key, &activation.group_id)
                        .is_none()
                        && self.native_activation_start(&activation)
                    {
                        self.forwards(&engine)
                            .forward(&activation.node_key)
                            .ok()
                            .filter(|fwd| fwd.supports_activation_batch())
                    } else {
                        None
                    };
                    if let Some(forward) = batchable_forward {
                        let item_dp = activation_routed_dp(&activation).ok();
                        let compatible = pending_batch.first().is_some_and(|first| {
                            first.node_key == activation.node_key
                                && first.group_id == activation.group_id
                                && item_dp.is_some()
                                && pending_dp == item_dp
                        });
                        if !pending_batch.is_empty() && !compatible {
                            let batch = std::mem::take(&mut pending_batch);
                            let fwd = pending_forward.take().unwrap();
                            pending_dp = None;
                            if batch.len() == 1 {
                                self.schedule_activation(batch.into_iter().next().unwrap())?;
                            } else {
                                self.schedule_activations_batch(batch, fwd)?;
                            }
                        }
                        if item_dp.is_none() {
                            self.schedule_activation(activation)?;
                        } else {
                            if pending_forward.is_none() {
                                pending_forward = Some(forward);
                                pending_dp = item_dp;
                            }
                            pending_batch.push(activation);
                        }
                    } else {
                        if !pending_batch.is_empty() {
                            let batch = std::mem::take(&mut pending_batch);
                            let fwd = pending_forward.take().unwrap();
                            pending_dp = None;
                            if batch.len() == 1 {
                                self.schedule_activation(batch.into_iter().next().unwrap())?;
                            } else {
                                self.schedule_activations_batch(batch, fwd)?;
                            }
                        }
                        self.schedule_activation(activation)?;
                    }
                }
                RuntimeAction::Skipped(skipped) => {
                    if !pending_batch.is_empty() {
                        let batch = std::mem::take(&mut pending_batch);
                        let fwd = pending_forward.take().unwrap();
                        pending_dp = None;
                        if batch.len() == 1 {
                            self.schedule_activation(batch.into_iter().next().unwrap())?;
                        } else {
                            self.schedule_activations_batch(batch, fwd)?;
                        }
                    }
                    self.close_skipped(skipped).await?;
                }
            }
        }
        if !pending_batch.is_empty() {
            let fwd = pending_forward.take().unwrap();
            if pending_batch.len() == 1 {
                self.schedule_activation(pending_batch.into_iter().next().unwrap())?;
            } else {
                self.schedule_activations_batch(pending_batch, fwd)?;
            }
        }
        Ok(())
    }
    fn schedule_activations_batch(
        self: &Arc<Self>,
        actions: Vec<ActivationRequest>,
        forward: Arc<dyn Forward>,
    ) -> Result<()> {
        if actions.is_empty() || !self.allows_business() {
            return Ok(());
        }
        let engine = self.engine()?;
        let count = actions.len();
        let activation_ids: Vec<String> = actions.iter().map(|a| a.activation_id.clone()).collect();
        {
            let mut state = self.state.lock().unwrap();
            if !self.allows_business() {
                return Ok(());
            }
            if state.pending_activations + count > engine.options.max_pending_activations {
                return Err(Error::Capacity(
                    "request activation admission capacity exceeded".into(),
                ));
            }
            Self::record_work(&mut state, activation_ids, vec![])?;
            state.lifecycle.activity.acquire("activation", count as u64)?;
            state.pending_activations += count;
        }
        let context = self.clone();
        let owner = engine.clone();
        crate::support::task::Task::spawn(async move {
            context.run_activations_batch_async(actions, forward).await;
            drop(owner);
        });
        Ok(())
    }
    async fn run_activations_batch_async(
        self: &Arc<Self>,
        actions: Vec<ActivationRequest>,
        forward: Arc<dyn Forward>,
    ) {
        let node_key = actions[0].node_key.clone();
        let activation_ids: Vec<String> = actions.iter().map(|a| a.activation_id.clone()).collect();
        let count = actions.len();
        let result: Result<()> = async {
            if !self.admit_activation_async().await? {
                return Ok(());
            }
            if !self.allows_business() {
                return Ok(());
            }
            let engine = self.engine()?;
            self.mark_resource_activity();
            let base_user_meta = self.state.lock().unwrap().user_meta.clone();
            let user_meta = invocation::routed_user_meta(
                &base_user_meta,
                &actions[0].contributing_events,
            )?;
            let invocation = ForwardInvocation {
                request: self.request.clone(),
                node_key: node_key.clone(),
                activation_id: actions[0].activation_id.clone(),
                group_id: actions[0].group_id.clone(),
                activation_count_fields: engine.plan.activation_count_fields(&node_key),
                passthrough_fields: engine
                    .plan
                    .passthrough_keys_ref(&node_key)
                    .map(|m| m.keys().cloned().collect())
                    .unwrap_or_default(),
                user_meta,
                config: engine
                    .plan
                    .config_for_ref(&node_key)
                    .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default(),
                base_path: actions[0].base_path.clone(),
                cancellation: self.cancellation.clone(),
            };
            struct BatchItemMeta {
                activation_id: String,
                base_path: Vec<PathToken>,
                incoming: Vec<LeaseMembership>,
                order_incoming: Vec<OrderMembership>,
                output_renames: IndexMap<String, String>,
                passthrough: Fields,
                yielded: crate::protocol::index::IndexCounter,
            }
            let mut inputs = Vec::with_capacity(count);
            let mut metas = Vec::with_capacity(count);
            for action in actions {
                let incoming = memberships_for_action(&action)?;
                let order_incoming = order_memberships_for_action(&action)?;
                let (input, output_renames, passthrough) =
                    prepare_forward_input(&engine.plan, &action.node_key, action.payload);
                inputs.push(input);
                metas.push(BatchItemMeta {
                    activation_id: action.activation_id,
                    base_path: action.base_path,
                    incoming,
                    order_incoming,
                    output_renames,
                    passthrough,
                    yielded: crate::protocol::index::IndexCounter::new(Index::ZERO),
                });
            }
            let metas = Arc::new(metas);
            let emit_context = self.clone();
            let emit_node_key = node_key.clone();
            let emit_passthrough_keys = engine.plan.passthrough_keys(&node_key);
            let emit_output_names = engine.plan.output_name_map(&node_key);
            let emit_metas = metas.clone();
            let emit_indexed: crate::execution::registry::AsyncEmitIndexedBatch =
                Arc::new(move |items| {
                    let context = emit_context.clone();
                    let node_key = emit_node_key.clone();
                    let passthrough_keys = emit_passthrough_keys.clone();
                    let output_names = emit_output_names.clone();
                    let metas = emit_metas.clone();
                    Box::pin(async move {
                        if !context.allows_business() {
                            return Err(Error::Settled);
                        }
                        let mut drafts = Vec::with_capacity(items.len());
                        {
                            let engine = context.engine()?;
                            let mut state = context.state.lock().unwrap();
                            let user_meta_template =
                                crate::protocol::EventFields::from(state.user_meta.clone());
                            for (idx, payload) in items {
                                let meta = metas.get(idx).ok_or_else(|| {
                                    Error::Runtime("batch emission index out of range".into())
                                })?;
                                let payload = inject_passthrough(
                                    payload,
                                    &meta.passthrough,
                                    &passthrough_keys,
                                )?;
                                let payload = rename_fields(
                                    rename_fields(payload, &meta.output_renames),
                                    &output_names,
                                );
                                let ordinal = meta.yielded.fetch_increment();
                                drafts.push(context.draft_yield_with_state(
                                    &engine,
                                    &mut state,
                                    &user_meta_template,
                                    None,
                                    &meta.activation_id,
                                    &node_key,
                                    &meta.base_path,
                                    ordinal,
                                    payload,
                                    &meta.incoming,
                                    &meta.order_incoming,
                                )?);
                            }
                        }
                        context.prepare_and_deliver_batch_async(drafts).await
                    })
                });
            let future = forward.start_activation_batch(inputs, &invocation, emit_indexed)?;
            let outcome =
                crate::support::task::catch_result(future, "business callback panicked").await;
            let mut final_result = outcome;
            let cancelled = self.cancellation.is_cancelled();
            for meta in metas.iter() {
                let yielded = meta.yielded.load();
                if final_result.is_ok()
                    && !cancelled
                    && yielded != 0
                    && meta.incoming.is_empty()
                {
                    continue;
                }
                let item_inv = ForwardInvocation {
                    activation_id: meta.activation_id.clone(),
                    base_path: meta.base_path.clone(),
                    ..invocation.clone()
                };
                let item_res = self
                    .finish_forward(
                        &item_inv,
                        meta.incoming.clone(),
                        &meta.order_incoming,
                        yielded,
                        final_result.clone(),
                    )
                    .await;
                if final_result.is_ok() {
                    final_result = item_res;
                }
            }
            final_result
        }
        .await;
        let mut outcome = ActivationOutcome::Done;
        let mut reason = None;
        if let Err(error) = result {
            outcome = ActivationOutcome::Failed;
            reason = Some(error.to_string());
            self.fail_error_async(error).await;
        }
        if self.cancellation.is_cancelled() {
            let state = self.state.lock().unwrap();
            outcome = if state.lifecycle.activity.terminal() == Some(TerminalStatus::Failed) {
                ActivationOutcome::Failed
            } else {
                ActivationOutcome::Cancelled
            };
            reason = state.lifecycle.terminal_error().map(str::to_owned);
        }
        if let Some(coordinator) = self.coordinators.get(&node_key) {
            match coordinator.complete_batch(&activation_ids, outcome, reason.as_deref()) {
                Ok(actions) => {
                    if let Err(error) = self.run_actions_async(actions).await {
                        self.fail_error_async(error).await;
                    }
                }
                Err(error) => self.fail_error_async(error).await,
            }
        }
        {
            let mut state = self.state.lock().unwrap();
            for id in &activation_ids {
                state.resource_free_waits.remove(id);
            }
            state.pending_activations = state.pending_activations.saturating_sub(count);
            let _ = state.lifecycle.activity.release("activation", count as u64);
            if let Err(error) = Self::record_work(&mut state, vec![], activation_ids) {
                state.lifecycle.fail(error.to_string(), None);
            }
        }
        self.notify_activations();
        self.maybe_finish();
    }
    pub(super) fn schedule_activation(self: &Arc<Self>, action: ActivationRequest) -> Result<()> {
        if !self.allows_business() {
            return Ok(());
        }
        let engine = self.engine()?;
        let activation_id = action.activation_id.clone();
        let is_sink = engine
            .plan
            .gc_sink_kind(&action.node_key, &action.group_id)
            .is_some();
        let mut action = Some(action);
        let mut schedule_sink = false;
        {
            let mut state = self.state.lock().unwrap();
            if !self.allows_business() {
                return Ok(());
            }
            if state.pending_activations >= engine.options.max_pending_activations {
                return Err(Error::Capacity(
                    "request activation admission capacity exceeded".into(),
                ));
            }
            Self::record_work_open(&mut state, activation_id.clone())?;
            state.lifecycle.activity.acquire("activation", 1)?;
            state.pending_activations += 1;
            if is_sink {
                state.sink_activations.push_back(action.take().unwrap());
                if !state.sink_running {
                    state.sink_running = true;
                    schedule_sink = true;
                }
            }
        }
        let context = self.clone();
        let owner = engine.clone();
        if is_sink {
            if schedule_sink {
                let diagnostic = crate::observability::first_output::FirstOutput::once("sink_schedule", &self.request);
                if let Err(error) = crate::support::task::Task::try_spawn(async move {
                    diagnostic.mark("owner_running");
                    context.run_sink_queue_async(diagnostic).await;
                    drop(owner);
                }) {
                    {
                        let mut state = self.state.lock().unwrap();
                        state.sink_running = false;
                        // Another thread may have observed sink_running=true and
                        // pushed additional sink activations before spawn failed.
                        // Roll back every queued sink activation cleanly so none
                        // stay stranded without a runner.
                        let ids: Vec<String> = state
                            .sink_activations
                            .drain(..)
                            .map(|queued| queued.activation_id)
                            .collect();
                        let count = ids.len();
                        state.pending_activations = state.pending_activations.saturating_sub(count);
                        if count > 0 {
                            let _ = state.lifecycle.activity.release("activation", count as u64);
                            let _ = Self::record_work(&mut state, vec![], ids);
                        }
                    }
                    self.notify_activations();
                    self.maybe_finish();
                    return Err(Error::Runtime(error.to_string()));
                }
            }
            return Ok(());
        }
        let action = action.unwrap();
        if self.native_activation_start(&action) {
            crate::support::task::Task::spawn(async move {
                context.run_activation_async(action, true).await;
                drop(owner);
            });
            Ok(())
        } else {
            if let Err(error) = engine.pool.submit(Box::new(move || {
                context.run_activation(action, false);
                drop(owner);
            })) {
                let mut state = self.state.lock().unwrap();
                state.pending_activations = state.pending_activations.saturating_sub(1);
                let _ = state.lifecycle.activity.release("activation", 1);
                let _ = Self::record_work_close(&mut state, activation_id);
                drop(state);
                self.notify_activations();
                self.maybe_finish();
                return Err(error);
            }
            Ok(())
        }
    }
    async fn run_sink_queue_async(
        self: &Arc<Self>,
        diagnostic: crate::observability::first_output::FirstOutput,
    ) {
        let mut first = Some(diagnostic);
        loop {
            let action = {
                let mut state = self.state.lock().unwrap();
                match state.sink_activations.pop_front() {
                    Some(action) => action,
                    None => {
                        state.sink_running = false;
                        return;
                    }
                }
            };
            let (completion, result, probe) = self.start_activation(action, true);
            if let Some(diagnostic) = first.take() {
                diagnostic.mark("queue_polled");
            }
            let outcome = Self::await_activation(result).await;
            // Physical result ACK owns this sink lane until completion. Once
            // this activation finishes, continue draining queued sink items
            // directly on the same task without an extra executor hop.
            self.complete_activation(completion, outcome, probe).await;
        }
    }
    fn start_activation(
        self: &Arc<Self>,
        action: ActivationRequest,
        native_dispatch: bool,
    ) -> (
        ActivationCompletion,
        Result<ActivationExecution>,
        Option<probes::ActivationProbe>,
    ) {
        let completion = ActivationCompletion {
            activation_id: action.activation_id.clone(),
            node_key: action.node_key.clone(),
        };
        let probe = self
            .timeline
            .as_ref()
            .and_then(|timeline| timeline.activation(&action));
        let probe_guard = probe
            .as_ref()
            .map_or_else(|| probes::enter(None), |probe| probe.enter());
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.execute(action, native_dispatch)))
                .unwrap_or_else(|_| Err(Error::Runtime("business callback panicked".into())));
        drop(probe_guard);
        (completion, result, probe)
    }
    async fn await_activation(result: Result<ActivationExecution>) -> Result<()> {
        match result {
            Ok(ActivationExecution::Pending { future }) =>
                crate::support::task::catch_result(future, "business callback panicked").await,
            Ok(ActivationExecution::Complete) => Ok(()),
            Err(error) => Err(error),
        }
    }
    async fn run_activation_async(self: &Arc<Self>, action: ActivationRequest, native_dispatch: bool) {
        let (completion, result, probe) = self.start_activation(action, native_dispatch);
        let outcome = Self::await_activation(result).await;
        self.complete_activation(completion, outcome, probe).await;
    }
    pub(super) fn run_activation(self: &Arc<Self>, action: ActivationRequest, native_dispatch: bool) {
        let (completion, result, probe) = self.start_activation(action, native_dispatch);
        let context = self.clone();
        let owner = self.engine().ok();
        crate::support::task::Task::spawn_background(async move {
            let outcome = Self::await_activation(result).await;
            context.complete_activation(completion, outcome, probe).await;
            drop(owner);
        });
    }

    async fn complete_activation(
        self: &Arc<Self>,
        action: ActivationCompletion,
        result: Result<()>,
        probe: Option<probes::ActivationProbe>,
    ) {
        if probe.is_none() {
            self.complete_activation_body(action, result).await;
            return;
        }
        let context = self.clone();
        let mut future = Box::pin(context.complete_activation_body(action, result));
        std::future::poll_fn(|cx| {
            let _guard = probe.as_ref().map_or_else(|| probes::enter(None), |probe| probe.enter());
            future.as_mut().poll(cx)
        }).await;
    }
    async fn complete_activation_body(self: &Arc<Self>, action: ActivationCompletion, result: Result<()>) {
        let context = self;
        let mut outcome = ActivationOutcome::Done;
        let mut reason = None;
        if let Err(error) = result {
            outcome = ActivationOutcome::Failed;
            reason = Some(error.to_string());
            context.fail_error_async(error).await;
        }
        if context.cancellation.is_cancelled() {
            let state = context.state.lock().unwrap();
            outcome = if state.lifecycle.activity.terminal() == Some(TerminalStatus::Failed) {
                ActivationOutcome::Failed
            } else {
                ActivationOutcome::Cancelled
            };
            reason = state.lifecycle.terminal_error().map(str::to_owned);
        }
        if let Some(coordinator) = context.coordinators.get(&action.node_key) {
            match coordinator.complete(&action.activation_id, outcome, reason.as_deref()) {
                Ok(actions) => {
                    if let Err(error) = context.run_actions_async(actions).await {
                        context.fail_error_async(error).await;
                    }
                }
                Err(error) => context.fail_error_async(error).await,
            }
        }
        {
            let mut state = context.state.lock().unwrap();
            state.resource_free_waits.remove(&action.activation_id);
            state.pending_activations = state.pending_activations.saturating_sub(1);
            let _ = state.lifecycle.activity.release("activation", 1);
            if let Err(error) =
                Self::record_work_close(&mut state, action.activation_id.clone())
            {
                state.lifecycle.fail(error.to_string(), None);
            }
        }
        context.notify_activations();
        context.maybe_finish();
    }
    pub fn admit_activation(self: &Arc<Self>) -> Result<bool> {
        crate::support::task::block_on(self.admit_activation_async())
    }
    pub async fn admit_activation_async(self: &Arc<Self>) -> Result<bool> {
        if !self.allows_business() {
            return Ok(false);
        }
        let engine = self.engine()?;
        let cancel_probe = if self.is_native_execution() {None}else{engine.cancel_probe.lock().unwrap().clone()};
        if let Some(probe) = cancel_probe {
            let outcome = match probe {
                CancelProbe::Sync(probe) => {
                    let (ready, done) = promise();
                    let request = self.request.clone();
                    engine.control_pool.submit(Box::new(move || {
                        ready.resolve(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe(&request)))
                            .unwrap_or_else(|_| Err(Error::Runtime("cancel probe panicked".into()))));
                    }))?;
                    done.await.ok_or_else(|| Error::Runtime("cancel probe owner stopped".into()))?
                },
                CancelProbe::Async(probe) => probe(self.request.clone(), self.cancellation.clone()).await,
            };
            if !self.allows_business() { return Ok(false); }
            match outcome {
                Ok(true) => {
                    self.cancel("cancelled before node activation");
                    return Ok(false);
                }
                Ok(false) => {}
                Err(failure) => {
                    self.fail_error_async(Error::Runtime(format!(
                        "cancel tombstone lookup failed for {:?}: {failure}", self.request
                    ))).await;
                    return Ok(false);
                }
            }
        }
        Ok(self.allows_business())
    }
    pub(super) fn native_activation_start(&self, action: &ActivationRequest) -> bool {
        let Ok(engine) = self.engine() else { return false; };
        if !self.is_native_execution() && matches!(*engine.cancel_probe.lock().unwrap(), Some(CancelProbe::Sync(_))) { return false; }
        engine.plan.gc_sink_kind(&action.node_key, &action.group_id).is_none()
            && self.forwards(&engine).forward(&action.node_key).is_ok_and(|forward|forward.nonblocking_start())
    }
    pub(super) fn execute(self: &Arc<Self>, action: ActivationRequest, native_dispatch: bool) -> Result<ActivationExecution> {
        let engine = self.engine()?;
        // Retain the same implementation for capability inspection and use.
        // A concurrent registry replacement must not move synchronous business
        // onto the native executor after the earlier dispatch decision.
        let forward = if engine.plan.gc_sink_kind(&action.node_key, &action.group_id).is_none() {
            Some(self.forwards(&engine).forward(&action.node_key)?)
        } else { None };
        let native_start = forward.as_ref().is_none_or(|forward|forward.nonblocking_start());
        let asynchronous = !self.is_native_execution() && matches!(*engine.cancel_probe.lock().unwrap(), Some(CancelProbe::Async(_)));
        if asynchronous || native_start || native_dispatch {
            // Policy IO/user awaits suspend the activation, never a business
            // worker. Resume actual synchronous business on its original pool.
            let context = self.clone();

            let probe = probes::current_context();
            return Ok(ActivationExecution::Pending {
                future: Box::pin(async move {
                    if !context.admit_activation_async().await? { return Ok(()); }
                    let prepare = move || {
                        let _probe = probes::enter(probe);
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                            context.execute_admitted(action, forward)))
                            .unwrap_or_else(|_| Err(Error::Runtime("business callback panicked".into())))
                    };
                    let prepared = if native_start { prepare()? } else {
                        let (resolve, done) = promise();
                        engine.pool.submit(Box::new(move || { resolve.resolve(prepare()); }))?;
                        done.await.ok_or_else(|| Error::Runtime("admitted activation worker stopped".into()))??
                    };
                    match prepared {
                        ActivationExecution::Complete => Ok(()),
                        ActivationExecution::Pending {future} => future.await
                    }
                }),

            });
        }
        if !self.admit_activation()? { return Ok(ActivationExecution::Complete); }
        self.execute_admitted(action, forward)
    }
    pub(super) fn execute_admitted(self: &Arc<Self>, action: ActivationRequest, selected_forward: Option<Arc<dyn Forward>>) -> Result<ActivationExecution> {
        if !self.allows_business() { return Ok(ActivationExecution::Complete); }
        let engine = self.engine()?;
        if let Some(kind) = engine.plan.gc_sink_kind(&action.node_key, &action.group_id) {
            // Shared downstream nodes may satisfy several compiled call sinks.
            // Only this context's selected call owns its public result stream;
            // settle other sink activations normally without emitting results.
            if action.node_key != self.graph_call {
                return Ok(ActivationExecution::Complete);
            }
            let diagnostic = crate::observability::first_output::FirstOutput::once("sink_result", &self.request);
            let node = &engine.plan.graph_call_nodes[&action.node_key];
            let mapping = if kind == "wait" {
                &node.wait_output_name_map
            } else {
                &node.finish_flag_name_map
            };
            let payload = if mapping.is_empty() {
                action.payload.into_shared_fields()
            } else {
                rename_fields(action.payload.into_flat(), mapping).into()
            };
            diagnostic.mark("payload_ready");
            let kind = if kind == "wait" {
                ResultKind::Wait
            } else {
                ResultKind::BusinessFinish
            };
            let lease_prefix = self
                .lease_id_prefix
                .get_or_init(|| crate::protocol::ids::RequestLeasePrefix::new(&self.request));
            let sequence = lease_prefix.sink_result_sequence(
                kind == ResultKind::Wait,
                &action.activation_id,
                &action.node_key,
                &action.group_id,
            );
            let prefix = self
                .result_id_prefix
                .get_or_init(|| crate::protocol::ids::ResultIdPrefix::new(&self.request));
            let result = make_result_with_prefix(
                self.request.clone(),
                Index::from(sequence),
                kind,
                payload,
                None,
                Some(prefix),
            )?;
            diagnostic.mark("result_created");
            let context = self.clone();
            return Ok(ActivationExecution::Pending {
                future: Box::pin(async move {
                    diagnostic.mark("send_polled");
                    let result = context.send_result_async(result).await;
                    diagnostic.mark("send_completed");
                    result
                }),
            });
        }
        let incoming = memberships_for_action(&action)?;
        let order_incoming = order_memberships_for_action(&action)?;
        let (input, output_renames, passthrough) =
            prepare_forward_input(&engine.plan, &action.node_key, action.payload);
        self.mark_resource_activity();
        let invocation = ForwardInvocation {
            request: self.request.clone(),
            node_key: action.node_key.clone(),
            activation_id: action.activation_id.clone(),
            group_id: action.group_id.clone(),
            activation_count_fields: engine.plan.activation_count_fields(&action.node_key),
            passthrough_fields: engine
                .plan
                .passthrough_keys_ref(&action.node_key)
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default(),
            user_meta: invocation::routed_user_meta(
                &self.state.lock().unwrap().user_meta, &action.contributing_events)?,
            config: engine
                .plan
                .config_for_ref(&action.node_key)
                .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                .unwrap_or_default(),
            base_path: action.base_path.clone(),
            cancellation: self.cancellation.clone(),
        };
        let invocation = Arc::new(invocation);
        let _guard = invocation::enter_shared(invocation.clone());
        let forward = selected_forward.ok_or_else(||Error::Runtime("activation has no forward implementation".into()))?;
        let emits_single_frame = forward.emits_single_frame();
        struct EmitState {
            context: Arc<GraphCallContext>,
            invocation: Arc<ForwardInvocation>,
            probe: Option<probes::ProbeContext>,
            passthrough: Fields,
            passthrough_keys: IndexMap<String, IndexMap<String, Value>>,
            output_renames: IndexMap<String, String>,
            output_names: IndexMap<String, String>,
            incoming: Vec<LeaseMembership>,
            orders: Vec<OrderMembership>,
            emits_single_frame: bool,
            yielded: crate::protocol::index::IndexCounter,
            event_prefix: std::sync::OnceLock<crate::protocol::ids::EventIdPrefix>,
        }
        let emit_state = Arc::new(EmitState {
            context: self.clone(),
            invocation: invocation.clone(),
            probe: probes::current_context(),
            passthrough,
            passthrough_keys: engine.plan.passthrough_keys(&action.node_key),
            output_renames,
            output_names: engine.plan.output_name_map(&action.node_key),
            incoming,
            orders: order_incoming,
            emits_single_frame,
            yielded: crate::protocol::index::IndexCounter::new(Index::ZERO),
            event_prefix: std::sync::OnceLock::new(),
        });
        let prepare_draft = |state: &EmitState, payload: Fields| -> Result<DraftFrame> {
            let _invocation = invocation::enter_shared(state.invocation.clone());
            let _probe = probes::enter(state.probe.clone());
            if !state.context.allows_business() {
                return Err(Error::Settled);
            }
            let payload = inject_passthrough(payload, &state.passthrough, &state.passthrough_keys)?;
            let payload = rename_fields(
                rename_fields(payload, &state.output_renames),
                &state.output_names,
            );
            let ordinal = state.yielded.fetch_increment();
            if state.emits_single_frame && ordinal != Index::ZERO {
                return Err(Error::Protocol(
                    "single-frame forward emitted more than one frame".into(),
                ));
            }
            probes::yielded(&ordinal);
            let prefix = if ordinal == Index::ZERO {
                None
            } else {
                Some(state.event_prefix.get_or_init(|| {
                    crate::protocol::ids::EventIdPrefix::new(
                        &state.invocation.activation_id,
                        &state.invocation.node_key,
                    )
                }))
            };
            let mut draft = state.context.draft_yield_prefixed(
                prefix,
                &state.invocation.activation_id,
                &state.invocation.node_key,
                &state.invocation.base_path,
                ordinal,
                payload,
                &state.incoming,
                &state.orders,
            )?;
            if state.emits_single_frame && !state.incoming.is_empty() {
                draft.inline_incoming_seals = state.incoming.clone();
            }
            if state.emits_single_frame && state.context.remote && draft.deliveries.len() == 1 {
                draft.inline_work_eligible = true;
            }
            Ok(draft)
        };
        let mut emit_sync = {
            let state = emit_state.clone();
            move |fields| {
                let draft = prepare_draft(&state, fields)?;
                crate::support::task::block_on(async {
                    let frame = state.context.prepare_frame(draft, true).await?;
                    state.context.deliver_frame_async(frame).await
                })
            }
        };
        let emit_async: AsyncEmit = {
            let state = emit_state.clone();
            Arc::new(move |fields| {
                let state = state.clone();
                Box::pin(async move {
                    let diagnostic = crate::observability::first_output::FirstOutput::once(
                        "frame_prepare",
                        &state.context.request,
                    );
                    let draft = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        prepare_draft(&state, fields)
                    }))
                    .unwrap_or_else(|_| Err(Error::Runtime("business emission panicked".into())))?;
                    diagnostic.mark("drafted");
                    let frame = state.context.prepare_frame_async(draft).await?;
                    diagnostic.mark("prepared");
                    let result = state.context.deliver_frame_async(frame).await;
                    diagnostic.mark("delivered");
                    result
                })
            })
        };
        let emit_batch: crate::execution::registry::AsyncEmitBatch = {
            let state = emit_state.clone();
            Arc::new(move |batch| {
                let state = state.clone();
                Box::pin(async move {
                    let diagnostic = crate::observability::first_output::FirstOutput::once(
                        "frame_prepare",
                        &state.context.request,
                    );
                    let _invocation = invocation::enter_shared(state.invocation.clone());
                    let _probe = probes::enter(state.probe.clone());
                    if !state.context.allows_business() {
                        return Err(Error::Settled);
                    }
                    let mut drafts = Vec::with_capacity(batch.len());
                    {
                        let engine = state.context.engine()?;
                        let mut ctx_state = state.context.state.lock().unwrap();
                        let user_meta_template =
                            crate::protocol::EventFields::from(ctx_state.user_meta.clone());
                        let event_prefix = (batch.len() > 1).then(|| {
                            state.event_prefix.get_or_init(|| {
                                crate::protocol::ids::EventIdPrefix::new(
                                    &state.invocation.activation_id,
                                    &state.invocation.node_key,
                                )
                            })
                        });
                        for fields in batch {
                            let payload = inject_passthrough(
                                fields,
                                &state.passthrough,
                                &state.passthrough_keys,
                            )?;
                            let payload = rename_fields(
                                rename_fields(payload, &state.output_renames),
                                &state.output_names,
                            );
                            let ordinal = state.yielded.fetch_increment();
                            probes::yielded(&ordinal);
                            drafts.push(state.context.draft_yield_with_state(
                                &engine,
                                &mut ctx_state,
                                &user_meta_template,
                                event_prefix,
                                &state.invocation.activation_id,
                                &state.invocation.node_key,
                                &state.invocation.base_path,
                                ordinal,
                                payload,
                                &state.incoming,
                                &state.orders,
                            )?);
                        }
                    }
                    diagnostic.mark("drafted");
                    let result = state.context.prepare_and_deliver_batch_async(drafts).await;
                    diagnostic.mark("delivered");
                    result
                })
            })
        };
        let interface = probes::interface_scope();
        let started = forward.start_with_batch(input, &invocation, &mut emit_sync, emit_async, emit_batch);
        let future = match started {
            Ok(future) => future,
            // Failure still owns terminal publication/ACK. Keep it in
            // the same asynchronous completion path as successful starts.
            Err(error) => Box::pin(async move { Err(error) }),
        };
        let context = self.clone();
        Ok(ActivationExecution::Pending {
            future: Box::pin(ScopedForwardFuture {
                invocation,
                probe: probes::current_context(),
                future: Box::pin(async move {
                    let result = crate::support::task::catch_result(future, "business callback panicked").await;
                    let yielded = emit_state.yielded.load();
                    let result = if result.is_ok()
                        && !context.cancellation.is_cancelled()
                        && yielded != Index::ZERO
                        && (emit_state.incoming.is_empty()
                            || context.all_leases_sealed(&emit_state.incoming))
                    {
                        result
                    } else {
                        context
                            .finish_forward(
                                &emit_state.invocation,
                                emit_state.incoming.clone(),
                                &emit_state.orders,
                                yielded,
                                result,
                            )
                            .await
                    };
                    drop(interface);
                    result
                }),
            }),
        })
    }
    pub(super) async fn finish_forward(
        self: &Arc<Self>,
        action: &ForwardInvocation,
        incoming: Vec<LeaseMembership>,
        order_incoming: &[OrderMembership],
        yielded: Index,
        result: Result<()>,
    ) -> Result<()> {
        let outcome = if self.cancellation.is_cancelled() {
            let state = self.state.lock().unwrap();
            if state.lifecycle.activity.terminal() == Some(TerminalStatus::Failed) {
                LeaseOutcome::Failed
            } else {
                LeaseOutcome::Cancelled
            }
        } else if result.is_err() {
            LeaseOutcome::Failed
        } else if yielded == 0 {
            LeaseOutcome::Empty
        } else {
            LeaseOutcome::Success
        };
        let reason = result.as_ref().err().map(ToString::to_string);
        if yielded == 0 {
            let terminal = match outcome {
                LeaseOutcome::Failed => TerminalOutcome::Failed,
                LeaseOutcome::Cancelled => TerminalOutcome::Cancelled,
                _ => TerminalOutcome::Empty,
            };
            self.emit_terminal(
                &action.activation_id,
                &action.node_key,
                &action.base_path,
                terminal,
                reason.clone(),
                order_incoming,
            ).await?;
        }
        self.seal_many_async(incoming, outcome, reason).await?;
        result
    }

}
