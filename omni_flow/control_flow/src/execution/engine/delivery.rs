//! Graph context delivery; state remains owned by engine::GraphCallContext.
use super::*;

#[inline]
fn format_work_id(target: &str, address: &str, work_instance: &str, message_id: &str) -> String {
    let safe = |s: &str| s.bytes().all(|b| b >= 0x20 && b != b'"' && b != b'\\');
    if safe(target) && safe(address) && safe(work_instance) && safe(message_id) {
        let cap = 13 + target.len() + address.len() + work_instance.len() + message_id.len();
        let mut out = String::with_capacity(cap);
        out.push_str("[\"");
        out.push_str(target);
        out.push_str("\",\"");
        out.push_str(address);
        out.push_str("\",\"");
        out.push_str(work_instance);
        out.push_str("\",\"");
        out.push_str(message_id);
        out.push_str("\"]");
        out
    } else {
        json!([target, address, work_instance, message_id]).to_string()
    }
}

fn is_skippable_settlement(event: &Event) -> bool {
    matches!(
        event,
        Event::DeliverySettlement(settlement) if settlement.outcome == DeliveryOutcome::Skipped
    ) || matches!(event, Event::ActivationTerminalSettlement(_))
}

fn extract_compact_route_hints(payload: &Fields) -> Option<Value> {
    let hints = payload.get("cache_affinity_hints")?.as_object()?;
    let mut compact = serde_json::Map::new();
    if let Some(pinned) = hints.get("pinned_targets").filter(|v| v.is_object()) {
        compact.insert("pinned_targets".into(), pinned.clone());
    }
    if let Some(excluded) = hints.get("excluded_target_roles").filter(|v| v.is_array()) {
        compact.insert("excluded_target_roles".into(), excluded.clone());
    }
    if let Some(active) = hints.get("active_parameter_roles").filter(|v| v.is_object()) {
        compact.insert("active_parameter_roles".into(), active.clone());
    }
    if let Some(subs) = hints.get("parameter_subscriptions").filter(|v| v.is_object()) {
        compact.insert("parameter_subscriptions".into(), subs.clone());
    }
    (!compact.is_empty()).then_some(Value::Object(compact))
}

fn is_route_excluded(route_hints: Option<&Value>, target_node: &str) -> bool {
    let Some(excluded) = route_hints
        .and_then(Value::as_object)
        .and_then(|obj| obj.get("excluded_target_roles"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    let target_role = target_node.split('.').next().unwrap_or(target_node);
    excluded
        .iter()
        .filter_map(Value::as_str)
        .any(|role| role == target_role || role == target_node)
}

fn is_absent_role_route_error(err: &Error) -> bool {
    let Error::Runtime(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("no route candidate")
        || lower.contains("no destination")
        || lower.contains("no healthy")
        || lower.contains("no available")
        || lower.contains("no replica")
        || lower.contains("missing role")
}

impl GraphCallContext {
    async fn resolve_remote_destinations_or_skip(
        &self,
        transport: &Arc<dyn ExecutionTransport>,
        event: &Event,
        target: &str,
        is_skipped_settlement: bool,
    ) -> Result<Vec<(String, Option<crate::transport::Endpoint>)>> {
        match transport
            .clone()
            .start_resolved_destinations(event.clone(), target.to_owned())
            .await
        {
            Ok(list) if !list.is_empty() => Ok(list),
            Ok(_)
                if is_skipped_settlement
                    && !self.state.lock().unwrap().sent_remote_targets.contains(target) =>
            {
                Ok(Vec::new())
            }
            Err(err)
                if is_skipped_settlement
                    && is_absent_role_route_error(&err)
                    && !self.state.lock().unwrap().sent_remote_targets.contains(target) =>
            {
                Ok(Vec::new())
            }
            Ok(_) => Err(Error::Runtime("routing returned no destination".into())),
            Err(err) => Err(err),
        }
    }

    pub(super) async fn prepare_send_async(self: &Arc<Self>, event: Event, target: &str, callbacks_inline: bool,
        trace: Option<(&Index, usize, &Option<probes::ProbeContext>)>) -> Result<PreparedSend> {
        let mark = |stage| { if let Some((ordinal, route, probe)) = trace {
            let _scope=probes::enter(probe.clone());probes::frame_prepare_stage(ordinal,Some(route),stage);
        }};
        mark("route_begin");
        let engine = self.engine()?;
        let execution_transport = self.execution_transport(&engine);
        let event=match &execution_transport {
            Some(transport) if transport.has_route_metadata(target) => {
                transport.clone().start_route_metadata(event, target.to_owned()).await?
            }
            _ => event,
        };
        if self.coordinators.contains_key(target) && !execution_transport.as_ref().is_some_and(|t|t.requires_destination_selection(target)) {
            mark("route_done");
            return Ok(PreparedSend {
                event,
                target: target.to_owned(),
                destination: DeliveryTarget::Local(execution_transport.clone()),
            });
        }
        let transport = execution_transport
            .as_ref()
            .ok_or_else(|| Error::Runtime(format!("no transport for remote node {target:?}")))?;
        let is_skipped_settlement = is_skippable_settlement(&event);
        let addresses = if let Some((address, endpoint)) =
            transport.try_resolve_destination_sync(&event, target)?
        {
            vec![(address, Some(endpoint))]
        } else {
            let resolved = self
                .resolve_remote_destinations_or_skip(transport, &event, target, is_skipped_settlement)
                .await?;
            if resolved.is_empty() {
                mark("route_done");
                return Ok(PreparedSend {
                    event,
                    target: target.to_owned(),
                    destination: DeliveryTarget::SkippedNoTarget,
                });
            }
            resolved
        };
        mark("route_resolved");
        let mut deliveries=Vec::with_capacity(addresses.len());
        let address_count = addresses.len();
        let mut event_slot = Some(event);
        for (idx, (address, endpoint)) in addresses.into_iter().enumerate() {
            let delivery_event = if idx + 1 == address_count {
                event_slot.take().unwrap()
            } else {
                event_slot.as_ref().unwrap().clone()
            };
            match self.prepare_remote_send(delivery_event,target,transport,&address,endpoint,callbacks_inline,&mark).await {
                Ok(delivery)=>deliveries.push(delivery),
                Err(error)=>{for delivery in &deliveries {self.retire_prepared(delivery)?;}return Err(error);}
            }
        }
        mark("route_done");
        if deliveries.len()==1 {return Ok(deliveries.pop().unwrap());}
        let fanout_event = deliveries[0].event.clone();
        Ok(PreparedSend {event: fanout_event,target:target.into(),destination:DeliveryTarget::Fanout(deliveries)})
    }
    async fn prepare_remote_send(self:&Arc<Self>,event:Event,target:&str,transport:&Arc<dyn ExecutionTransport>,
        address:&str,endpoint:Option<crate::transport::Endpoint>,callbacks_inline:bool,mark:&(dyn Fn(&'static str)+Sync))->Result<PreparedSend> {
        let work_id = format_work_id(target, address, &self.work_instance, event.message_id());
        mark("work_wait");
        {
            let mut state = self.state.lock().unwrap();
            state.sent_remote_targets.insert(target.to_owned());
            mark("work_locked");
            if self.remote {
                state.work_outputs.insert(work_id.clone());
            } else {
                Self::record_work_open(&mut state, work_id.clone())?;
            }
        }
        mark("work_recorded");
        if self.remote && target != self.graph_call {
            if let Err(error) = self.announce_work_async(transport, target, &address, &work_id, callbacks_inline).await {
                if transport.is_delivery_rejected(&error) {
                    // The origin definitively rejected the work announcement before any
                    // DATA was transmitted, so no downstream reader or open work exists.
                    self.state.lock().unwrap().work_outputs.remove(&work_id);
                    return Err(error);
                }
                // No DATA has been sent, so a control ACK failure cannot
                // manufacture a physical reader at its destination.
                self.state.lock().unwrap().work_inputs.insert(work_id);
                self.mark_work_incomplete(error.to_string());
                return Err(error);
            }
        }
        mark("route_done");
        Ok(PreparedSend {
            event,
            target: target.to_owned(),
            destination: DeliveryTarget::Remote {
                transport: transport.clone(),
                work_id,
                endpoint,
            },
        })
    }
    pub(super) fn retire_prepared(&self, prepared: &PreparedSend) -> Result<()> {
        self.retire_destination(&prepared.destination)
    }
    fn retire_destination(&self, destination: &DeliveryTarget) -> Result<()> {
        if let DeliveryTarget::Fanout(deliveries) = destination {
            for delivery in deliveries { self.retire_prepared(delivery)?; }
            return Ok(());
        }
        if let DeliveryTarget::Remote { work_id, .. } = destination {
            let mut state = self.state.lock().unwrap();
            if self.remote {
                state.work_inputs.insert(work_id.clone());
            } else {
                Self::record_work_close(&mut state, work_id.clone())?;
            }
        }
        Ok(())
    }

    pub(super) async fn announce_work_async(
        self: &Arc<Self>,
        transport: &Arc<dyn ExecutionTransport>,
        target: &str,
        address: &str,
        work_id: &str,
        callbacks_inline: bool,
    ) -> Result<()> {
        let key = (target.to_string(), address.to_string());
        let (flight, owner) = {
            let mut state = self.state.lock().unwrap();
            if let Some(flight) = state.work_announcements.get(&key) {
                (flight.clone(), false)
            } else {
                let flight = Arc::new(WorkAnnouncement::new());
                state.work_announcements.insert(key.clone(), flight.clone());
                (flight, true)
            }
        };
        if owner {
            let message_id = work_destination_id(&self.request, &self.work_instance, work_id);
            let batch = WorkBatch {
                request: self.request.clone(),
                message_id,
                opened: vec![work_id.into()],
                closed: vec![],
                terminal_status: None,
                reason: String::new(),
            };
            let context = self.clone();
            let transport = transport.clone();
            let owned_flight = flight.clone();
            let operation = async move {
                let result = crate::support::task::catch_result(async {
                    transport.clone().start_publish_work(batch).await
                }, "work announcement panicked").await;
                if result.is_err() {
                    let mut state = context.state.lock().unwrap();
                    if state.work_announcements.get(&key).is_some_and(|old| Arc::ptr_eq(old, &owned_flight)) {
                        state.work_announcements.remove(&key);
                    }
                }
                owned_flight.complete(result);
            };
            // A dropped observer cannot abandon the published work identity or
            // leave another sender waiting on an ownerless announcement.
            if callbacks_inline { operation.await; }
            else { crate::support::task::Task::spawn(operation); }
        }
        flight.wait_async().await.unwrap_or_else(|| Err(Error::Runtime("work announcement stopped".into())))
    }
    pub(crate) fn prepare_yield<I: TryInto<Index>>(
        self: &Arc<Self>,
        activation: &str,
        node: &str,
        base_path: &[PathToken],
        ordinal: I,
        payload: Fields,
        incoming: &[LeaseMembership],
        order_incoming: &[OrderMembership],
    ) -> Result<PreparedFrame>
    where
        I::Error: std::fmt::Display,
    {
        let draft = self.draft_yield(activation, node, base_path, ordinal, payload, incoming, order_incoming)?;
        crate::support::task::block_on(self.prepare_frame(draft, true))
    }
    pub(super) fn draft_yield_with_state<I: TryInto<Index>>(
        self: &Arc<Self>,
        engine: &Arc<EngineInner>,
        state: &mut ContextState,
        user_meta_template: &crate::protocol::EventFields,
        event_prefix: Option<&crate::protocol::ids::EventIdPrefix>,
        activation: &str,
        node: &str,
        base_path: &[PathToken],
        ordinal: I,
        mut payload: Fields,
        incoming: &[LeaseMembership],
        order_incoming: &[OrderMembership],
    ) -> Result<DraftFrame>
    where
        I::Error: std::fmt::Display,
    {
        let ordinal = ordinal
            .try_into()
            .map_err(|error| Error::Protocol(error.to_string()))?;
        if !self.allows_business() {
            return Err(Error::Settled);
        }
        let event = match event_prefix {
            Some(prefix) => prefix.finish_index(&ordinal),
            None => event_id_index(activation, node, &ordinal),
        };
        let mut path = Vec::with_capacity(base_path.len() + 1);
        path.extend_from_slice(base_path);
        let tail_token = PathToken::from_strs(node, activation, &ordinal, &event)?;
        path.push(tail_token);
        let routes = engine.routes.get(node).map(Vec::as_slice).unwrap_or(&[]);
        let route_delivery_ids: smallvec::SmallVec<[String; 4]> = routes
            .iter()
            .map(|route| route.delivery_suffix_zero.finish_delivery(&event))
            .collect();
        let mut roots = vec![];
        let mut order_roots = vec![];
        let mut route_children: Option<smallvec::SmallVec<[Vec<LeaseMembership>; 4]>> = None;
        let mut route_priors: smallvec::SmallVec<[Option<String>; 4]> =
            smallvec::SmallVec::with_capacity(routes.len());
        {
            if let Some(anchored) = engine.anchored_prefix_groups.get(node) {
                    let lease_prefix = self
                        .lease_id_prefix
                        .get_or_init(|| crate::protocol::ids::RequestLeasePrefix::new(&self.request));
                    let order_prior: smallvec::SmallVec<[(&str, Option<String>); 2]> = anchored
                        .iter()
                        .filter_map(|(group, _, _)| {
                            group.order_lane_id.as_deref().map(|lane| {
                                (lane, state.logical_order_tails.get(lane).cloned())
                            })
                        })
                        .collect();
                    let tail_ref = path.last().unwrap();
                    for (group, scope_key, port_key) in anchored {
                        let occurrence = if let Some(occ_prefix) = state
                            .occurrence_base_prefixes
                            .get(activation)
                            .and_then(|m| m.get(scope_key.as_str()))
                        {
                            occ_prefix.finish_with_tail(tail_ref)
                        } else if ordinal == Index::ZERO {
                            occurrence_id(scope_key, &path)
                        } else {
                            let prefix = crate::protocol::ids::OccurrenceBasePrefix::new(
                                scope_key,
                                base_path,
                            );
                            let occ = prefix.finish_with_tail(tail_ref);
                            state
                                .occurrence_base_prefixes
                                .entry(activation.to_owned())
                                .or_default()
                                .insert(scope_key.clone(), prefix);
                            occ
                        };
                        for slot in &group.slots {
                            let membership = LeaseMembership {
                                lease_id: lease_prefix.root_lease_id(
                                    &scope_key,
                                    &occurrence,
                                    &slot.slot_id,
                                ),
                                scope_id: scope_key.clone(),
                                occurrence_key: occurrence.clone(),
                                slot_id: slot.slot_id.clone(),
                                sink_node: group.port.node_key.clone(),
                                target_slice: slot.target_slice.iter().cloned().collect(),
                            };
                            state
                                .open_leases
                                .entry(membership.lease_id.clone())
                                .or_insert_with(|| membership.clone());
                            roots.push(membership);
                            if let Some(lane) = &group.order_lane_id {
                                let pred = order_prior
                                    .iter()
                                    .find(|(l, _)| *l == lane.as_str())
                                    .and_then(|(_, p)| p.clone());
                                order_roots.push(OrderMembership {
                                    scope_id: port_key.clone(),
                                    slot_id: slot.slot_id.clone(),
                                    sink_node: group.port.node_key.clone(),
                                    target_slice: slot.target_slice.iter().cloned().collect(),
                                    lane_id: lane.clone(),
                                    order_event_id: event.clone(),
                                    predecessor_order_event_id: pred,
                                    expected_groups: group.order_expected_groups.clone(),
                                });
                                state
                                    .logical_order_tails
                                    .insert(lane.clone(), event.clone());
                            }
                        }
                    }
            }
            if routes.len() == 1 {
                let route = &routes[0];
                let prev = if let Some(slot) = state.lane_tails.get_mut(&route.lane) {
                    Some(std::mem::replace(slot, route_delivery_ids[0].clone()))
                } else {
                    state
                        .lane_tails
                        .insert(route.lane.clone(), route_delivery_ids[0].clone());
                    None
                };
                route_priors.push(prev);
            } else if !routes.is_empty() {
                for route in routes {
                    route_priors.push(state.lane_tails.get(&route.lane).cloned());
                }
                let mut current: Vec<(&str, &str)> = Vec::with_capacity(routes.len());
                for (route, delivery) in routes.iter().zip(&route_delivery_ids) {
                    if let Some((_, min_id)) = current.iter_mut().find(|(l, _)| *l == route.lane.as_str()) {
                        if delivery.as_str() < *min_id {
                            *min_id = delivery.as_str();
                        }
                    } else {
                        current.push((route.lane.as_str(), delivery.as_str()));
                    }
                }
                for (lane, min_id) in current {
                    if let Some(slot) = state.lane_tails.get_mut(lane) {
                        slot.clear();
                        slot.push_str(min_id);
                    } else {
                        state.lane_tails.insert(lane.to_owned(), min_id.to_owned());
                    }
                }
            };
            if !roots.is_empty() || !incoming.is_empty() {
              let lease_prefix = self
                  .lease_id_prefix
                  .get_or_init(|| crate::protocol::ids::RequestLeasePrefix::new(&self.request));
              let children_slots = route_children.get_or_insert_with(|| {
                  let mut v = smallvec::SmallVec::with_capacity(routes.len());
                  v.resize_with(routes.len(), Vec::new);
                  v
              });
              for (route_index, route) in routes.iter().enumerate() {
                let mut pending_children = Vec::new();
                for parent in roots.iter().chain(incoming) {
                    if !continues(
                        route,
                        &parent.sink_node,
                        &parent.slot_id,
                        &parent.target_slice,
                    ) {
                        continue;
                    }
                    let lease_id = lease_prefix.child_lease_id(
                        &parent.lease_id,
                        activation,
                        &event,
                        &route.route_id,
                        0,
                    );
                    pending_children.push((
                        parent.lease_id.clone(),
                        LeaseMembership {
                            lease_id,
                            ..parent.clone()
                        },
                    ));
                }
                if !pending_children.is_empty() {
                    for (parent_id, _) in &pending_children {
                        if state.sealed_leases.contains(parent_id)
                            || state.sealing_leases.contains_key(parent_id)
                        {
                            return Err(Error::Runtime(
                                "cannot register child after business lease started sealing".into(),
                            ));
                        }
                    }
                    let children = &mut children_slots[route_index];
                    children.reserve(pending_children.len());
                    for (parent_id, child) in pending_children {
                        state
                            .children
                            .entry(parent_id)
                            .or_default()
                            .insert(child.lease_id.clone());
                        state
                            .open_leases
                            .entry(child.lease_id.clone())
                            .or_insert_with(|| child.clone());
                        children.push(child);
                    }
                }
              }
            }
        };
        probes::frame_prepare_stage(&ordinal, None, "roots_ready");
        if let Some(compact_hints) = extract_compact_route_hints(&payload) {
            state.route_hints = Some(compact_hints);
        }
        let active_route_hints = state.route_hints.clone();
        let mut deliveries = Vec::with_capacity(routes.len());
        let route_count = routes.len();
        let mut path_slot = Some(path);
        let mut children_iter = route_children.map(|c| c.into_iter());
        for (route_index, ((route, delivery), predecessor_delivery_id)) in routes
            .iter()
            .zip(route_delivery_ids)
            .zip(route_priors)
            .enumerate()
        {
            let children = children_iter
                .as_mut()
                .and_then(Iterator::next)
                .unwrap_or_default();
            let orders: Vec<OrderMembership> = if order_roots.is_empty() && order_incoming.is_empty() {
                Vec::new()
            } else {
                order_roots
                    .iter()
                    .chain(order_incoming)
                    .filter(|membership| {
                        continues(
                            route,
                            &membership.sink_node,
                            &membership.slot_id,
                            &membership.target_slice,
                        )
                    })
                    .cloned()
                    .collect()
            };
            let mapped = if is_route_excluded(active_route_hints.as_ref(), &route.target_node) {
                Fields::new()
            } else {
                route.project_owned_fields(&mut payload)
            };
            let lease = children
                .first()
                .map(|membership| membership.lease_id.clone());
            let has_payload = !mapped.is_empty();
            let route_path = if route_index + 1 == route_count {
                path_slot.take().unwrap()
            } else {
                path_slot.as_ref().unwrap().clone()
            };
            let message = if has_payload {
                let has_sys_hash = state.sys_prompt_hash.is_some();
                let has_route_hints = active_route_hints.is_some();
                let fw_cap = usize::from(route.has_parallel_group_ids)
                    + usize::from(has_sys_hash)
                    + usize::from(has_route_hints);
                let mut framework_meta = if fw_cap == 0 {
                    serde_json::Map::new()
                } else {
                    serde_json::Map::with_capacity(fw_cap)
                };
                if route.has_parallel_group_ids {
                    framework_meta.insert("parallel_group_ids".into(), route.parallel_group_ids.clone());
                }
                if let Some(hash) = &state.sys_prompt_hash {
                    framework_meta.insert(
                        crate::protocol::events::SYSTEM_PROMPT_HASH.into(),
                        Value::String(hash.clone()),
                    );
                }
                if let Some(hints) = &active_route_hints {
                    framework_meta.insert(
                        crate::protocol::events::ROUTE_DECISION_HINTS.into(),
                        hints.clone(),
                    );
                }
                probes::stamp_send_wall(&mut framework_meta);
                Event::DataEvent(DataEvent {
                    request: self.request.clone(),
                    event_id: event.clone(),
                    delivery_id: delivery,
                    activation_id: activation.into(),
                    source_node: node.into(),
                    target_node: route.target_node.clone(),
                    route_id: route.route_id.clone(),
                    group_id: route.group_id.clone(),
                    slot_id: route.slot_id.clone(),
                    path: route_path,
                    payload: mapped.into(),
                    order_lane_id: route.lane.clone(),
                    predecessor_delivery_id,
                    order_event_id: Some(event.clone()),
                    broadcast_ordinal: 0u64.into(),
                    lease_id: lease,
                    user_meta: user_meta_template.clone(),
                    framework_meta,
                    inline_settlements: Vec::new(),
                    inline_lease_seals: Vec::new(),
                    inline_lease_memberships: children.clone(),
                    inline_order_memberships: orders,
                    inline_work_batch: None,
                })
            } else {
                Event::DeliverySettlement(DeliverySettlement {
                    request: self.request.clone(),
                    event_id: event.clone(),
                    delivery_id: delivery,
                    activation_id: activation.into(),
                    source_node: node.into(),
                    target_node: route.target_node.clone(),
                    route_id: route.route_id.clone(),
                    group_id: route.group_id.clone(),
                    slot_id: route.slot_id.clone(),
                    path: route_path,
                    outcome: DeliveryOutcome::Skipped,
                    order_lane_id: route.lane.clone(),
                    predecessor_delivery_id,
                    order_event_id: Some(event.clone()),
                    broadcast_ordinal: 0u64.into(),
                    lease_id: lease,
                    reason: Some("yield did not contain fields visible to this route".into()),
                    detail: {
                            let mut detail = serde_json::Map::new();
                            if !orders.is_empty() {
                                detail.insert(
                                    "order_memberships".into(),
                                    serde_json::to_value(&orders)
                                        .map_err(|e| Error::Protocol(e.to_string()))?,
                                );
                            }
                        detail
                    },
                })
            };
            let completed = children
                .into_iter()
                .filter(|child| {
                    !has_payload
                        || route.target_node == child.sink_node && route.slot_id == child.slot_id
                })
                .collect::<Vec<_>>();
            deliveries.push((
                message,
                route.target_node.clone(),
                completed,
                if !has_payload {
                    LeaseOutcome::Skipped
                } else {
                    LeaseOutcome::Success
                },
            ));
        }
        Ok(DraftFrame {
            deliveries,
            roots,
            inline_incoming_seals: Vec::new(),
            inline_work_eligible: false,
            ordinal,
            probe: probes::current_context(),
        })
    }
    pub(super) fn draft_yield<I: TryInto<Index>>(
        self: &Arc<Self>,
        activation: &str,
        node: &str,
        base_path: &[PathToken],
        ordinal: I,
        payload: Fields,
        incoming: &[LeaseMembership],
        order_incoming: &[OrderMembership],
    ) -> Result<DraftFrame>
    where
        I::Error: std::fmt::Display,
    {
        self.draft_yield_prefixed(
            None,
            activation,
            node,
            base_path,
            ordinal,
            payload,
            incoming,
            order_incoming,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_yield_prefixed<I: TryInto<Index>>(
        self: &Arc<Self>,
        event_prefix: Option<&crate::protocol::ids::EventIdPrefix>,
        activation: &str,
        node: &str,
        base_path: &[PathToken],
        ordinal: I,
        payload: Fields,
        incoming: &[LeaseMembership],
        order_incoming: &[OrderMembership],
    ) -> Result<DraftFrame>
    where
        I::Error: std::fmt::Display,
    {
        let engine = self.engine()?;
        let mut state = self.state.lock().unwrap();
        let user_meta_template = crate::protocol::EventFields::from(state.user_meta.clone());
        self.draft_yield_with_state(
            &engine,
            &mut state,
            &user_meta_template,
            event_prefix,
            activation,
            node,
            base_path,
            ordinal,
            payload,
            incoming,
            order_incoming,
        )
    }
    pub(super) async fn prepare_frame_async(self: &Arc<Self>, draft: DraftFrame) -> Result<PreparedFrame> {
        self.prepare_frame(draft, false).await
    }
    pub(super) async fn prepare_frame(self: &Arc<Self>, draft: DraftFrame, callbacks_inline: bool) -> Result<PreparedFrame> {
        // Publish all ownership before the first DATA reader begins. Route IO
        // and remote work ACKs suspend futures instead of occupying workers.
        let DraftFrame { mut deliveries, roots, inline_incoming_seals, inline_work_eligible, ordinal, probe } = draft;
        if deliveries.len() > 1 {
            let engine = self.engine()?;
            let mut has_settlement = false;
            let mut has_non_input_data = false;
            for (event, target, completed, _) in &deliveries {
                match event {
                    Event::DataEvent(_) if !engine.plan.is_input_routed(target) => {
                        has_non_input_data = true;
                    }
                    Event::DeliverySettlement(_) if completed.is_empty() => {
                        has_settlement = true;
                    }
                    _ => {}
                }
            }
            if has_settlement && has_non_input_data {
                let mut kept = Vec::with_capacity(deliveries.len());
                let mut pending_settlements: Vec<(String, DeliverySettlement)> = Vec::new();
                for (event, target, completed, outcome) in deliveries {
                    if completed.is_empty() {
                        if let Event::DeliverySettlement(settlement) = event {
                            if !engine.plan.is_input_routed(&target) {
                                pending_settlements.push((target, settlement));
                                continue;
                            }
                            kept.push((
                                Event::DeliverySettlement(settlement),
                                target,
                                completed,
                                outcome,
                            ));
                            continue;
                        }
                    }
                    kept.push((event, target, completed, outcome));
                }
                for (target, settlement) in pending_settlements {
                    if let Some((Event::DataEvent(data), _, _, _)) = kept
                        .iter_mut()
                        .find(|(ev, t, _, _)| matches!(ev, Event::DataEvent(_)) && t == &target)
                    {
                        data.inline_settlements.push(settlement);
                    } else {
                        kept.push((
                            Event::DeliverySettlement(settlement),
                            target,
                            Vec::new(),
                            LeaseOutcome::Skipped,
                        ));
                    }
                }
                deliveries = kept;
            }
        }
        {let _scope=probes::enter(probe.clone());probes::frame_prepare_stage(&ordinal,None,"routes_ready");}
        let mut deferred_announcements: Vec<DeferredWorkAnnouncement> = Vec::new();
        let prepared = if deliveries.len() <= 1 {
            let mut prepared = Vec::with_capacity(deliveries.len());
            for (route, (event, target, completed, outcome)) in deliveries.into_iter().enumerate() {
                match self
                    .prepare_send_async(event, &target, callbacks_inline, Some((&ordinal, route, &probe)))
                    .await
                {
                    Ok(delivery) => prepared.push((delivery, completed, outcome)),
                    Err(error) => {
                        for (delivery, _, _) in &prepared {
                            self.retire_prepared(delivery)?;
                        }
                        return Err(error);
                    }
                }
            }
            prepared
        } else {
            // General fanout sibling-origin piggyback: when a remote frame
            // fans out to at least one DataEvent destined for the origin
            // endpoint and one or more remote peers whose work has not yet
            // been announced, defer those peer announcements to be piggybacked
            // onto the origin DataEvent's `inline_work_batch`. That eliminates
            // an extra serial WorkBatch RPC roundtrip before DATA send while
            // strictly preserving the invariant that the origin ACKs the peer
            // work destination BEFORE any DATA is transmitted to that peer.
            let can_try_piggyback = self.remote
                && !callbacks_inline
                && deliveries.iter().any(|(ev, target, _, _)| {
                    matches!(ev, Event::DataEvent(_)) && target == &self.graph_call
                });
            if can_try_piggyback {
                let engine = self.engine()?;
                let execution_transport = self.execution_transport(&engine);
                let mut resolved_items: Vec<(
                    Event,
                    String,
                    Vec<LeaseMembership>,
                    LeaseOutcome,
                    Option<Vec<(String, Option<crate::transport::Endpoint>)>>,
                    usize,
                )> = Vec::with_capacity(deliveries.len());
                let mut resolve_err = None;
                for (route, (event, target, completed, outcome)) in deliveries.into_iter().enumerate() {
                    let event = match &execution_transport {
                        Some(transport) if transport.has_route_metadata(&target) => {
                            match transport.clone().start_route_metadata(event, target.clone()).await {
                                Ok(ev) => ev,
                                Err(err) => {
                                    resolve_err = Some(err);
                                    break;
                                }
                            }
                        }
                        _ => event,
                    };
                    let is_local = self.coordinators.contains_key(&target)
                        && !execution_transport
                            .as_ref()
                            .is_some_and(|t| t.requires_destination_selection(&target));
                    if is_local {
                        resolved_items.push((event, target, completed, outcome, None, route));
                        continue;
                    }
                    let Some(transport) = execution_transport.as_ref() else {
                        resolve_err = Some(Error::Runtime(format!(
                            "no transport for remote node {target:?}"
                        )));
                        break;
                    };
                    let is_skipped_settlement = is_skippable_settlement(&event);
                    let addresses = match transport.try_resolve_destination_sync(&event, &target) {
                        Ok(Some((address, endpoint))) => vec![(address, Some(endpoint))],
                        Ok(None) => match self
                            .resolve_remote_destinations_or_skip(
                                transport,
                                &event,
                                &target,
                                is_skipped_settlement,
                            )
                            .await
                        {
                            Ok(list) => list,
                            Err(err) => {
                                resolve_err = Some(err);
                                break;
                            }
                        },
                        Err(err) => {
                            resolve_err = Some(err);
                            break;
                        }
                    };
                    resolved_items.push((event, target, completed, outcome, Some(addresses), route));
                }
                if let Some(error) = resolve_err {
                    return Err(error);
                }
                let has_origin_data = execution_transport.as_ref().is_some_and(|transport| {
                    resolved_items.iter().any(|(ev, target, _, _, addrs, _)| {
                        matches!(ev, Event::DataEvent(_))
                            && target == &self.graph_call
                            && addrs.as_ref().is_some_and(|list| {
                                list.len() == 1
                                    && list[0]
                                        .1
                                        .as_ref()
                                        .is_some_and(|ep| transport.is_origin_endpoint(&self.request, ep))
                            })
                    })
                });
                let mut prepared = Vec::with_capacity(resolved_items.len());
                let mut pending_waits: Vec<(
                    Arc<dyn ExecutionTransport>,
                    String,
                    String,
                    String,
                    usize,
                )> = Vec::new();
                for (event, target, completed, outcome, addrs, _route) in resolved_items {
                    let Some(addresses) = addrs else {
                        prepared.push((
                            PreparedSend {
                                event,
                                target,
                                destination: DeliveryTarget::Local(execution_transport.clone()),
                            },
                            completed,
                            outcome,
                        ));
                        continue;
                    };
                    if addresses.is_empty() {
                        prepared.push((
                            PreparedSend {
                                event,
                                target,
                                destination: DeliveryTarget::SkippedNoTarget,
                            },
                            completed,
                            outcome,
                        ));
                        continue;
                    }
                    let transport = execution_transport.as_ref().unwrap();
                    let address_count = addresses.len();
                    let mut event_slot = Some(event);
                    let mut sub_deliveries = Vec::with_capacity(address_count);
                    for (idx, (address, endpoint)) in addresses.into_iter().enumerate() {
                        let delivery_event = if idx + 1 == address_count {
                            event_slot.take().unwrap()
                        } else {
                            event_slot.as_ref().unwrap().clone()
                        };
                        let work_id = format_work_id(
                            &target,
                            &address,
                            &self.work_instance,
                            delivery_event.message_id(),
                        );
                        let mut deferred_owner: Option<Arc<WorkAnnouncement>> = None;
                        let mut needs_wait = false;
                        {
                            let mut state = self.state.lock().unwrap();
                            state.sent_remote_targets.insert(target.clone());
                            state.work_outputs.insert(work_id.clone());
                            if target != self.graph_call {
                                let key = (target.clone(), address.clone());
                                if let Some(existing) = state.work_announcements.get(&key) {
                                    if existing.result.lock().unwrap().is_none() {
                                        needs_wait = true;
                                    }
                                } else if has_origin_data {
                                    let flight = Arc::new(WorkAnnouncement::new());
                                    state.work_announcements.insert(key, flight.clone());
                                    deferred_owner = Some(flight);
                                } else {
                                    needs_wait = true;
                                }
                            }
                        }
                        if let Some(flight) = deferred_owner {
                            deferred_announcements.push(DeferredWorkAnnouncement {
                                context: Arc::downgrade(self),
                                key: (target.clone(), address),
                                work_id: work_id.clone(),
                                flight,
                                settled: false,
                            });
                        } else if needs_wait {
                            pending_waits.push((
                                transport.clone(),
                                target.clone(),
                                address,
                                work_id.clone(),
                                prepared.len(),
                            ));
                        }
                        sub_deliveries.push(PreparedSend {
                            event: delivery_event,
                            target: target.clone(),
                            destination: DeliveryTarget::Remote {
                                transport: transport.clone(),
                                work_id,
                                endpoint,
                            },
                        });
                    }
                    let send = if sub_deliveries.len() == 1 {
                        sub_deliveries.pop().unwrap()
                    } else {
                        let fanout_event = sub_deliveries[0].event.clone();
                        PreparedSend {
                            event: fanout_event,
                            target,
                            destination: DeliveryTarget::Fanout(sub_deliveries),
                        }
                    };
                    prepared.push((send, completed, outcome));
                }
                for (transport, target, address, work_id, _) in pending_waits {
                    if let Err(error) = self
                        .announce_work_async(&transport, &target, &address, &work_id, callbacks_inline)
                        .await
                    {
                        for deferred in deferred_announcements.drain(..) {
                            deferred.complete(Err(error.clone()));
                        }
                        if transport.is_delivery_rejected(&error) {
                            {
                                let mut state = self.state.lock().unwrap();
                                state.work_outputs.remove(&work_id);
                            }
                            for (delivery, _, _) in &prepared {
                                self.retire_prepared(delivery)?;
                            }
                            return Err(error);
                        }
                        for (delivery, _, _) in &prepared {
                            self.retire_prepared(delivery)?;
                        }
                        self.mark_work_incomplete(error.to_string());
                        return Err(error);
                    }
                }
                prepared
            } else {
            let tasks = deliveries
                .into_iter()
                .enumerate()
                .map(|(route, (event, target, completed, outcome))| {
                    let this = self.clone();
                    let ordinal_ref = &ordinal;
                    let probe_ref = &probe;
                    async move {
                        this.prepare_send_async(
                            event,
                            &target,
                            callbacks_inline,
                            Some((ordinal_ref, route, probe_ref)),
                        )
                        .await
                        .map(|delivery| (delivery, completed, outcome))
                    }
                });
            let results = futures_util::future::join_all(tasks).await;
            let mut prepared = Vec::with_capacity(results.len());
            let mut first_error = None;
            for result in results {
                match result {
                    Ok(item) => prepared.push(item),
                    Err(error) => {
                        if first_error.is_none() {
                            first_error = Some(error);
                        }
                    }
                }
            }
            if let Some(error) = first_error {
                for (delivery, _, _) in &prepared {
                    self.retire_prepared(delivery)?;
                }
                return Err(error);
            }
            prepared
            }
        };
        {let _scope=probes::enter(probe.clone());probes::frame_prepared(&ordinal);}
        Ok(PreparedFrame {
            deliveries: prepared,
            roots,
            inline_incoming_seals,
            inline_work_eligible,
            deferred_announcements,
            ordinal,
            probe,
        })
    }
    /// Coalesce multiple drafted frames into per-(target, endpoint) `DataEventBatch`
    /// deliveries while preserving route resolution, work ownership, inline settlements,
    /// and lease-sealing semantics.
    pub(super) async fn prepare_and_deliver_batch_async(
        self: &Arc<Self>,
        drafts: Vec<DraftFrame>,
    ) -> Result<()> {
        if drafts.is_empty() {
            return Ok(());
        }
        if drafts.len() == 1 {
            let frame = self.prepare_frame_async(drafts.into_iter().next().unwrap()).await?;
            return self.deliver_frame_async(frame).await;
        }
        let engine = self.engine()?;
        let execution_transport = self.execution_transport(&engine);
        // Per-draft inline settlement coalescing + inline lease seal attachment.
        let mut remaining_roots: Vec<LeaseMembership> = Vec::new();
        let mut flat_items: Vec<(Event, String, Vec<LeaseMembership>, LeaseOutcome, Vec<String>)> =
            Vec::with_capacity(drafts.len() * 2);
        for draft in drafts {
            let DraftFrame { mut deliveries, mut roots, mut inline_incoming_seals, .. } = draft;
            if deliveries.len() > 1 {
                let mut has_settlement = false;
                let mut has_non_input_data = false;
                for (event, target, completed, _) in &deliveries {
                    match event {
                        Event::DataEvent(_) if !engine.plan.is_input_routed(target) => {
                            has_non_input_data = true;
                        }
                        Event::DeliverySettlement(_) if completed.is_empty() => {
                            has_settlement = true;
                        }
                        _ => {}
                    }
                }
                if has_settlement && has_non_input_data {
                    // Small-N linear coalescing (typically 2-4 routes per frame),
                    // avoiding two HashMap allocations per drafted frame.
                    let mut kept: Vec<(Event, String, Vec<LeaseMembership>, LeaseOutcome)> =
                        Vec::with_capacity(deliveries.len());
                    let mut pending_settlements: Vec<(String, DeliverySettlement)> = Vec::new();
                    for (event, target, completed, outcome) in deliveries {
                        if completed.is_empty() {
                            if let Event::DeliverySettlement(settlement) = event {
                                if !engine.plan.is_input_routed(&target) {
                                    pending_settlements.push((target, settlement));
                                    continue;
                                }
                                kept.push((
                                    Event::DeliverySettlement(settlement),
                                    target,
                                    completed,
                                    outcome,
                                ));
                                continue;
                            }
                        }
                        kept.push((event, target, completed, outcome));
                    }
                    for (target, settlement) in pending_settlements {
                        if let Some((Event::DataEvent(data), _, _, _)) = kept
                            .iter_mut()
                            .find(|(ev, t, _, _)| matches!(ev, Event::DataEvent(_)) && t == &target)
                        {
                            data.inline_settlements.push(settlement);
                        } else {
                            kept.push((
                                Event::DeliverySettlement(settlement),
                                target,
                                Vec::new(),
                                LeaseOutcome::Skipped,
                            ));
                        }
                    }
                    deliveries = kept;
                }
            }
            for (mut event, target, completed, outcome) in deliveries {
                let mut inline_ids = Vec::new();
                let remaining_completed = if let Event::DataEvent(data) = &mut event {
                    let (mut inline_seals, rem_completed) =
                        self.prepare_inline_seals(completed, outcome, &target)?;
                    if !roots.is_empty() {
                        let (root_seals, rem_roots) = self.prepare_inline_seals(
                            std::mem::take(&mut roots),
                            LeaseOutcome::Success,
                            &target,
                        )?;
                        roots = rem_roots;
                        inline_seals.extend(root_seals);
                    }
                    if !inline_incoming_seals.is_empty() {
                        let (inc_seals, rem_inc) = self.prepare_inline_seals(
                            std::mem::take(&mut inline_incoming_seals),
                            LeaseOutcome::Success,
                            &target,
                        )?;
                        inline_incoming_seals = rem_inc;
                        inline_seals.extend(inc_seals);
                    }
                    if !inline_seals.is_empty() {
                        inline_ids = inline_seals
                            .iter()
                            .map(|seal| seal.lease_id.clone())
                            .collect();
                        data.inline_lease_seals = inline_seals;
                    }
                    rem_completed
                } else {
                    completed
                };
                flat_items.push((event, target, remaining_completed, outcome, inline_ids));
            }
            remaining_roots.extend(roots);
            let _ = inline_incoming_seals;
        }
        // Resolve destinations and group single-destination DataEvents by (target, address).
        // Non-DataEvents, Fanout deliveries, and local deliveries without transport stay standalone.
        let mut remote_groups: smallvec::SmallVec<
            [(
                String,
                String,
                Option<crate::transport::Endpoint>,
                Vec<DataEvent>,
                Vec<(Vec<LeaseMembership>, LeaseOutcome)>,
                Vec<String>,
            ); 4],
        > = smallvec::SmallVec::new();
        let mut local_groups: smallvec::SmallVec<
            [(
                String,
                Vec<DataEvent>,
                Vec<(Vec<LeaseMembership>, LeaseOutcome)>,
                Vec<String>,
            ); 4],
        > = smallvec::SmallVec::new();
        let mut standalone: Vec<(PreparedSend, Vec<LeaseMembership>, LeaseOutcome, Vec<String>)> =
            Vec::new();
        let mut cached_non_input_dests: AHashMap<String, Vec<(String, Option<crate::transport::Endpoint>)>> =
            AHashMap::new();
        let mut recorded_batch_routes: HashSet<(String, String)> = HashSet::new();
        let mut single_replica_cache: HashMap<
            String,
            Option<(String, crate::transport::Endpoint, Option<String>)>,
        > = HashMap::new();

        for (event, target, rem_completed, outcome, inline_ids) in flat_items {
            let event = match &execution_transport {
                Some(transport) if transport.has_route_metadata(&target) => {
                    transport
                        .clone()
                        .start_route_metadata(event, target.clone())
                        .await?
                }
                _ => event,
            };
            let is_local = self.coordinators.contains_key(&target)
                && !execution_transport
                    .as_ref()
                    .is_some_and(|t| t.requires_destination_selection(&target));
            if is_local {
                if let Event::DataEvent(data) = event {
                    let entry = if let Some(entry) =
                        local_groups.iter_mut().find(|(t, _, _, _)| *t == target)
                    {
                        entry
                    } else {
                        local_groups.push((target, Vec::new(), Vec::new(), Vec::new()));
                        local_groups.last_mut().unwrap()
                    };
                    entry.1.push(data);
                    if !rem_completed.is_empty() {
                        entry.2.push((rem_completed, outcome));
                    }
                    entry.3.extend(inline_ids);
                } else {
                    standalone.push((
                        PreparedSend {
                            event,
                            target,
                            destination: DeliveryTarget::Local(execution_transport.clone()),
                        },
                        rem_completed,
                        outcome,
                        inline_ids,
                    ));
                }
                continue;
            }
            let transport = execution_transport
                .as_ref()
                .ok_or_else(|| Error::Runtime(format!("no transport for remote node {target:?}")))?;
            let input_routed = engine.plan.is_input_routed(&target);
            let is_skipped_settlement = is_skippable_settlement(&event);
            let addresses = if !input_routed {
                if let Some(cached) = cached_non_input_dests.get(&target) {
                    cached.clone()
                } else if let Some((address, endpoint)) =
                    transport.try_resolve_destination_sync_cached(
                        &event,
                        &target,
                        &mut recorded_batch_routes,
                        &mut single_replica_cache,
                    )?
                {
                    let resolved = vec![(address, Some(endpoint))];
                    cached_non_input_dests.insert(target.clone(), resolved.clone());
                    resolved
                } else {
                    let resolved = self
                        .resolve_remote_destinations_or_skip(
                            transport,
                            &event,
                            &target,
                            is_skipped_settlement,
                        )
                        .await?;
                    if !resolved.is_empty() {
                        cached_non_input_dests.insert(target.clone(), resolved.clone());
                    }
                    resolved
                }
            } else if let Some((address, endpoint)) =
                transport.try_resolve_destination_sync_cached(
                    &event,
                    &target,
                    &mut recorded_batch_routes,
                    &mut single_replica_cache,
                )?
            {
                vec![(address, Some(endpoint))]
            } else {
                self.resolve_remote_destinations_or_skip(
                    transport,
                    &event,
                    &target,
                    is_skipped_settlement,
                )
                .await?
            };
            if addresses.is_empty() {
                standalone.push((
                    PreparedSend {
                        event,
                        target,
                        destination: DeliveryTarget::SkippedNoTarget,
                    },
                    rem_completed,
                    outcome,
                    inline_ids,
                ));
                continue;
            }
            if addresses.len() == 1 {
                if let Event::DataEvent(data) = event {
                    let (address, endpoint) = addresses.into_iter().next().unwrap();
                    let entry = if let Some(entry) = remote_groups
                        .iter_mut()
                        .find(|(t, a, _, _, _, _)| *t == target && *a == address)
                    {
                        entry
                    } else {
                        remote_groups.push((
                            target,
                            address,
                            endpoint,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                        ));
                        remote_groups.last_mut().unwrap()
                    };
                    entry.3.push(data);
                    if !rem_completed.is_empty() {
                        entry.4.push((rem_completed, outcome));
                    }
                    entry.5.extend(inline_ids);
                    continue;
                }
            }
            let noop = |_: &'static str| {};
            let mut deliveries = Vec::with_capacity(addresses.len());
            let address_count = addresses.len();
            let mut event_slot = Some(event);
            for (idx, (address, endpoint)) in addresses.into_iter().enumerate() {
                let delivery_event = if idx + 1 == address_count {
                    event_slot.take().unwrap()
                } else {
                    event_slot.as_ref().unwrap().clone()
                };
                match self
                    .prepare_remote_send(
                        delivery_event,
                        &target,
                        transport,
                        &address,
                        endpoint,
                        false,
                        &noop,
                    )
                    .await
                {
                    Ok(delivery) => deliveries.push(delivery),
                    Err(error) => {
                        for delivery in &deliveries {
                            self.retire_prepared(delivery)?;
                        }
                        for (delivery, _, _, _) in &standalone {
                            self.retire_prepared(delivery)?;
                        }
                        return Err(error);
                    }
                }
            }
            let prepared = if deliveries.len() == 1 {
                deliveries.pop().unwrap()
            } else {
                let fanout_event = deliveries[0].event.clone();
                PreparedSend {
                    event: fanout_event,
                    target,
                    destination: DeliveryTarget::Fanout(deliveries),
                }
            };
            standalone.push((prepared, rem_completed, outcome, inline_ids));
        }

        // Materialize grouped local and remote batches into PreparedSends.
        let mut batch_sends: Vec<(
            PreparedSend,
            Vec<(Vec<LeaseMembership>, LeaseOutcome)>,
            Vec<String>,
        )> = Vec::with_capacity(local_groups.len() + remote_groups.len() + standalone.len());
        for (prepared, rem_completed, outcome, inline_ids) in standalone {
            let rem = if rem_completed.is_empty() {
                Vec::new()
            } else {
                vec![(rem_completed, outcome)]
            };
            batch_sends.push((prepared, rem, inline_ids));
        }
        for (target, mut events, rem_seals, inline_ids) in local_groups {
            let event = if events.len() == 1 {
                Event::DataEvent(events.pop().unwrap())
            } else {
                let batch_id = format!("batch:{}", events[0].delivery_id);
                Event::DataEventBatch(DataEventBatch {
                    request: self.request.clone(),
                    batch_id,
                    events,
                })
            };
            batch_sends.push((
                PreparedSend {
                    event,
                    target,
                    destination: DeliveryTarget::Local(execution_transport.clone()),
                },
                rem_seals,
                inline_ids,
            ));
        }
        if !remote_groups.is_empty() {
            let transport = execution_transport.as_ref().unwrap();
            let noop = |_: &'static str| {};
            for (target, address, endpoint, mut events, rem_seals, inline_ids) in remote_groups
            {
                let event = if events.len() == 1 {
                    Event::DataEvent(events.pop().unwrap())
                } else {
                    let batch_id = format!("batch:{}", events[0].delivery_id);
                    Event::DataEventBatch(DataEventBatch {
                        request: self.request.clone(),
                        batch_id,
                        events,
                    })
                };
                match self
                    .prepare_remote_send(event, &target, transport, &address, endpoint, false, &noop)
                    .await
                {
                    Ok(prepared) => batch_sends.push((prepared, rem_seals, inline_ids)),
                    Err(error) => {
                        for (delivery, _, _) in &batch_sends {
                            self.retire_prepared(delivery)?;
                        }
                        return Err(error);
                    }
                }
            }
        }
        // Dispatch all prepared batch deliveries concurrently and join physical completion.
        if batch_sends.len() == 1 {
            let (delivery, rem_seals, inline_ids) = batch_sends.pop().unwrap();
            let operation = self.prepared_future(delivery, None)?;
            let result = crate::support::task::catch_result(
                operation,
                "route delivery worker panicked",
            )
            .await;
            if let Err(error) = result {
                self.fail_error_async(error.clone()).await;
                return Err(error);
            }
            if !inline_ids.is_empty() {
                self.commit_inline_seals(&inline_ids);
            }
            for (leases, outcome) in rem_seals {
                self.seal_many_async(leases, outcome, None).await?;
            }
        } else if !batch_sends.is_empty() {
            let mut futures: Vec<Option<ForwardFuture>> = Vec::with_capacity(batch_sends.len());
            for (delivery, rem_seals, inline_ids) in batch_sends {
                let operation = self.prepared_future(delivery, None)?;
                let owner = self.clone();
                futures.push(Some(Box::pin(async move {
                    let result = crate::support::task::catch_result(
                        operation,
                        "route delivery worker panicked",
                    )
                    .await;
                    if let Err(error) = result {
                        owner.fail_error_async(error.clone()).await;
                        return Err(error);
                    }
                    if !inline_ids.is_empty() {
                        owner.commit_inline_seals(&inline_ids);
                    }
                    for (leases, outcome) in rem_seals {
                        owner.seal_many_async(leases, outcome, None).await?;
                    }
                    Ok(())
                })));
            }
            let mut failure = None;
            std::future::poll_fn(|cx| {
                for operation in &mut futures {
                    if let Some(future) = operation.as_mut() {
                        if let Poll::Ready(result) = future.as_mut().poll(cx) {
                            *operation = None;
                            if let Err(error) = result {
                                if failure.is_none() {
                                    failure = Some(error);
                                }
                            }
                        }
                    }
                }
                if futures.iter().all(Option::is_none) {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
            if let Some(error) = failure {
                return Err(error);
            }
        }
        if !remaining_roots.is_empty() {
            self.seal_many_async(remaining_roots, LeaseOutcome::Success, None)
                .await?;
        }
        Ok(())
    }
    #[allow(dead_code)]
    pub(super) fn emit_yield(
        self: &Arc<Self>,
        activation: &str,
        node: &str,
        base_path: &[PathToken],
        ordinal: u64,
        payload: Fields,
        incoming: &[LeaseMembership],
        order_incoming: &[OrderMembership],
    ) -> Result<()> {
        let frame = self.prepare_yield(
            activation,
            node,
            base_path,
            ordinal,
            payload,
            incoming,
            order_incoming,
        )?;
        crate::support::task::block_on(self.deliver_frame_async(frame))
    }
    pub(super) fn start_prepared(self: &Arc<Self>, prepared: PreparedSend) -> ForwardFuture {
        let PreparedSend { event, target, destination } = prepared;
        let (transport, work, endpoint) = match &destination {
            DeliveryTarget::SkippedNoTarget => {
                return Box::pin(async { Ok(()) });
            }
            DeliveryTarget::Fanout(_) => {
                let DeliveryTarget::Fanout(deliveries) = destination else { unreachable!() };
                let futures: Vec<_> = deliveries.into_iter()
                    .map(|delivery| self.start_prepared(delivery)).collect();
                return Box::pin(async move {
                    // Drain every physical send even if another peer rejects.
                    let results = futures_util::future::join_all(futures).await;
                    for result in results { result?; }
                    Ok(())
                });
            }
            DeliveryTarget::Local(Some(transport)) => (transport.clone(), None, None),
            DeliveryTarget::Remote { transport, work_id, endpoint } => {
                (transport.clone(), Some(work_id.clone()), endpoint.clone())
            }
            DeliveryTarget::Local(None) => {
                let context = self.clone();
                return Box::pin(async move {
                    if matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_)) && !context.allows_business() {
                        return Err(Error::Settled);
                    }
                    context.receive_async(event, &target).await
                });
            }
        };
        let is_data = matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_));
        let operation = transport.clone().start_delivery_resolved(event, target, work, endpoint, self.clone());
        let context = self.clone();
        Box::pin(async move {
            if is_data && !context.allows_business() {
                context.retire_destination(&destination)?;
                return Err(Error::Settled);
            }
            let result = operation.await;
            if let Err(error) = &result {
                if matches!(&destination, DeliveryTarget::Remote { .. })
                    && transport.is_delivery_rejected(error)
                {
                    context.retire_destination(&destination)?;
                } else if !transport.is_delivery_rejected(error) {
                    context.mark_work_incomplete(error.to_string());
                }
            }
            result
        })
    }
    /// Native IO remains owned by the caller's Future through physical completion.
    pub(super) fn prepared_future(self: &Arc<Self>, delivery: PreparedSend, _probe: Option<probes::ProbeContext>) -> Result<ForwardFuture> {
        Ok(self.start_prepared(delivery))
    }
    pub(super) fn send_async(self: &Arc<Self>, event: Event, target: String) -> ForwardFuture {
        let context = self.clone();
        Box::pin(async move {
            let prepared = context.prepare_send_async(event, &target, false, None).await?;
            context.prepared_future(prepared, probes::current_context())?.await
        })
    }
    pub(crate) fn downstream_wait_counter(&self) -> Option<Arc<std::sync::atomic::AtomicUsize>> {
        self.engine()
            .ok()
            .and_then(|engine| engine.downstream_wait_counter.lock().unwrap().clone())
    }
    pub(crate) fn deliver_frame_async(self: &Arc<Self>, frame: PreparedFrame) -> ForwardFuture {
        let context = self.clone();
        Box::pin(async move {
            let _span = probes::enter(frame.probe.clone());
            let sending = probes::send_scope(&frame.ordinal);
            drop(_span);
            let mut remaining_roots = frame.roots;
            let mut remaining_inline_incoming = frame.inline_incoming_seals;
            if frame.deliveries.len() == 1 {
                let (mut delivery, completed, outcome) =
                    frame.deliveries.into_iter().next().unwrap();
                let mut inline_ids: Vec<String> = Vec::new();
                let mut inline_work_ids: Option<(Vec<String>, Vec<String>)> = None;
                let remaining_completed = if !matches!(delivery.destination, DeliveryTarget::Fanout(_))
                    && matches!(delivery.event, Event::DataEvent(_))
                {
                    let (mut inline_seals, rem_completed) = context.prepare_inline_seals(
                        completed,
                        outcome,
                        &delivery.target,
                    )?;
                    if !remaining_roots.is_empty() {
                        let (root_seals, rem_roots) = context.prepare_inline_seals(
                            std::mem::take(&mut remaining_roots),
                            LeaseOutcome::Success,
                            &delivery.target,
                        )?;
                        remaining_roots = rem_roots;
                        inline_seals.extend(root_seals);
                    }
                    if !remaining_inline_incoming.is_empty() {
                        let (inc_seals, rem_inc) = context.prepare_inline_seals(
                            std::mem::take(&mut remaining_inline_incoming),
                            LeaseOutcome::Success,
                            &delivery.target,
                        )?;
                        remaining_inline_incoming = rem_inc;
                        inline_seals.extend(inc_seals);
                    }
                    if !inline_seals.is_empty() {
                        inline_ids = inline_seals
                            .iter()
                            .map(|seal| seal.lease_id.clone())
                            .collect();
                        if let Event::DataEvent(data) = &mut delivery.event {
                            data.inline_lease_seals = inline_seals;
                        }
                    }
                    if context.remote
                        && frame.inline_work_eligible
                        && !context.cancellation.is_cancelled()
                    {
                        if let DeliveryTarget::Remote {
                            transport,
                            endpoint: Some(ep),
                            ..
                        } = &delivery.destination
                        {
                            if transport.is_origin_endpoint(&context.request, ep) {
                                if let Ok(engine) = context.engine() {
                                    let mut state = context.state.lock().unwrap();
                                    if state.lifecycle.activity.terminal().is_none()
                                        && !state.work_incomplete
                                        && !state.remote_flushing
                                        && !state.idle_releasing
                                        && state.failed_work_batches.is_empty()
                                        && state.pending_activations == 1
                                        && state.lifecycle.activity.is_sole("activation", 1)
                                        && (!state.work_outputs.is_empty()
                                            || !state.work_inputs.is_empty())
                                    {
                                        let opened: Vec<String> =
                                            state.work_outputs.iter().cloned().collect();
                                        let closed: Vec<String> =
                                            state.work_inputs.iter().cloned().collect();
                                        let serial = state.serial;
                                        state.serial += 1;
                                        drop(state);
                                        let work_prefix =
                                            context.execution_work_prefix.get_or_init(|| {
                                                crate::protocol::ids::ExecutionWorkPrefix::new(
                                                    &context.request,
                                                    engine
                                                        .options
                                                        .local_role
                                                        .as_deref()
                                                        .unwrap_or(""),
                                                    &context.work_instance,
                                                )
                                            });
                                        let message_id = work_prefix.finish_serial(serial);
                                        let batch = WorkBatch {
                                            request: context.request.clone(),
                                            message_id,
                                            opened: opened.clone(),
                                            closed: closed.clone(),
                                            terminal_status: None,
                                            reason: String::new(),
                                        };
                                        if let Event::DataEvent(data) = &mut delivery.event {
                                            data.inline_work_batch = Some(batch);
                                            inline_work_ids = Some((opened, closed));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    rem_completed
                } else {
                    completed
                };
                let operation = context.prepared_future(delivery, frame.probe.clone())?;
                let result = crate::support::task::catch_result(
                    operation,
                    "route delivery worker panicked",
                )
                .await;
                drop(sending);
                if let Err(error) = result {
                    context.fail_error_async(error.clone()).await;
                    return Err(error);
                }
                if !inline_ids.is_empty() {
                    context.commit_inline_seals(&inline_ids);
                }
                if let Some((opened, closed)) = inline_work_ids {
                    let mut state = context.state.lock().unwrap();
                    for id in &opened {
                        state.work_outputs.remove(id);
                    }
                    for id in &closed {
                        state.work_inputs.remove(id);
                    }
                }
                if !remaining_completed.is_empty() {
                    context.seal_many_async(remaining_completed, outcome, None).await?;
                }
                if !remaining_roots.is_empty() {
                    context.seal_many_async(remaining_roots, LeaseOutcome::Success, None).await?;
                }
                let _ = remaining_inline_incoming;
                return Ok(());
            }
            let mut deferred_announcements = frame.deferred_announcements;
            // When a frame fans out to both the graph-call sink and downstream
            // interface nodes, deliver and ACK all sink branches before sending
            // any downstream peer branch. That guarantees sink outputs from this
            // frame are enqueued ahead of any downstream outputs triggered by it,
            // and also piggybacks deferred peer work announcements onto origin.
            let (mut sink_deliveries, peer_deliveries): (Vec<_>, Vec<_>) = frame
                .deliveries
                .into_iter()
                .partition(|(delivery, _, _)| delivery.target == context.graph_call);
            let has_both_phases = !sink_deliveries.is_empty() && !peer_deliveries.is_empty();
            let mut attached_deferred = false;
            if !deferred_announcements.is_empty() {
                if let Some((origin_delivery, _, _)) = sink_deliveries.iter_mut().find(|(delivery, _, _)| {
                    matches!(delivery.event, Event::DataEvent(_))
                        && matches!(
                            &delivery.destination,
                            DeliveryTarget::Remote {
                                transport,
                                endpoint: Some(ep),
                                ..
                            } if transport.is_origin_endpoint(&context.request, ep)
                        )
                }) {
                    if let Event::DataEvent(data) = &mut origin_delivery.event {
                        let opened: Vec<String> = deferred_announcements
                            .iter()
                            .map(|d| d.work_id.clone())
                            .collect();
                        let message_id = work_destination_id(
                            &context.request,
                            &context.work_instance,
                            &opened[0],
                        );
                        data.inline_work_batch = Some(WorkBatch {
                            request: context.request.clone(),
                            message_id,
                            opened,
                            closed: Vec::new(),
                            terminal_status: None,
                            reason: String::new(),
                        });
                        attached_deferred = true;
                    }
                }
            }
            async fn run_wave(
                context: &Arc<GraphCallContext>,
                probe: &Option<probes::ProbeContext>,
                deliveries: Vec<(PreparedSend, Vec<LeaseMembership>, LeaseOutcome)>,
                remaining_roots: &mut Vec<LeaseMembership>,
                remaining_inline_incoming: &mut Vec<LeaseMembership>,
            ) -> Result<()> {
                let mut futures: Vec<Option<ForwardFuture>> = Vec::with_capacity(deliveries.len());
                for (mut delivery, completed, outcome) in deliveries {
                    let mut inline_ids: Vec<String> = Vec::new();
                    let remaining_completed = if !matches!(delivery.destination, DeliveryTarget::Fanout(_))
                        && matches!(delivery.event, Event::DataEvent(_))
                    {
                        let (mut inline_seals, rem_completed) = context.prepare_inline_seals(
                            completed,
                            outcome,
                            &delivery.target,
                        )?;
                        if !remaining_roots.is_empty() {
                            let (root_seals, rem_roots) = context.prepare_inline_seals(
                                std::mem::take(remaining_roots),
                                LeaseOutcome::Success,
                                &delivery.target,
                            )?;
                            *remaining_roots = rem_roots;
                            inline_seals.extend(root_seals);
                        }
                        if !remaining_inline_incoming.is_empty() {
                            let (inc_seals, rem_inc) = context.prepare_inline_seals(
                                std::mem::take(remaining_inline_incoming),
                                LeaseOutcome::Success,
                                &delivery.target,
                            )?;
                            *remaining_inline_incoming = rem_inc;
                            inline_seals.extend(inc_seals);
                        }
                        if !inline_seals.is_empty() {
                            inline_ids = inline_seals
                                .iter()
                                .map(|seal| seal.lease_id.clone())
                                .collect();
                            if let Event::DataEvent(data) = &mut delivery.event {
                                data.inline_lease_seals = inline_seals;
                            }
                        }
                        rem_completed
                    } else {
                        completed
                    };
                    let operation = context.prepared_future(delivery, probe.clone())?;
                    let owner = context.clone();
                    futures.push(Some(Box::pin(async move {
                        let result = crate::support::task::catch_result(
                            operation,
                            "route delivery worker panicked",
                        )
                        .await;
                        if let Err(error) = result {
                            owner.fail_error_async(error.clone()).await;
                            return Err(error);
                        }
                        if !inline_ids.is_empty() {
                            owner.commit_inline_seals(&inline_ids);
                        }
                        if remaining_completed.is_empty() {
                            return Ok(());
                        }
                        owner.seal_many_async(remaining_completed, outcome, None).await
                    })));
                }
                let mut failure = None;
                // One aggregate Future polls first attempts in compiled order. A
                // Pending attempt does not delay starting the remaining branches.
                // Completed failures fence siblings, while every physical owner
                // is still joined before this frame's ACK is released.
                std::future::poll_fn(|cx| {
                    for operation in &mut futures {
                        if let Some(future) = operation.as_mut() {
                            if let Poll::Ready(result) = future.as_mut().poll(cx) {
                                *operation = None;
                                if let Err(error) = result {
                                    if failure.is_none() {
                                        failure = Some(error);
                                    }
                                }
                            }
                        }
                    }
                    if futures.iter().all(Option::is_none) {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                match failure {
                    Some(error) => Err(error),
                    None => Ok(()),
                }
            }
            let failure = if has_both_phases {
                match run_wave(
                    &context,
                    &frame.probe,
                    sink_deliveries,
                    &mut remaining_roots,
                    &mut remaining_inline_incoming,
                )
                .await
                {
                    Err(error) => {
                        if attached_deferred {
                            for deferred in deferred_announcements.drain(..) {
                                deferred.complete(Err(error.clone()));
                            }
                            context.mark_work_incomplete(error.to_string());
                        }
                        for (delivery, _, _) in &peer_deliveries {
                            let _ = context.retire_prepared(delivery);
                        }
                        Some(error)
                    }
                    Ok(()) if !context.allows_business() => {
                        let settled = Error::Settled;
                        if attached_deferred {
                            for deferred in deferred_announcements.drain(..) {
                                deferred.complete(Err(settled.clone()));
                            }
                        }
                        for (delivery, _, _) in &peer_deliveries {
                            let _ = context.retire_prepared(delivery);
                        }
                        Some(settled)
                    }
                    Ok(()) => {
                        if attached_deferred {
                            for deferred in deferred_announcements.drain(..) {
                                deferred.complete(Ok(()));
                            }
                        }
                        run_wave(
                            &context,
                            &frame.probe,
                            peer_deliveries,
                            &mut remaining_roots,
                            &mut remaining_inline_incoming,
                        )
                        .await
                        .err()
                    }
                }
            } else {
                let wave = if !sink_deliveries.is_empty() {
                    sink_deliveries
                } else {
                    peer_deliveries
                };
                let result = run_wave(
                    &context,
                    &frame.probe,
                    wave,
                    &mut remaining_roots,
                    &mut remaining_inline_incoming,
                )
                .await;
                if attached_deferred {
                    match &result {
                        Ok(()) => {
                            for deferred in deferred_announcements.drain(..) {
                                deferred.complete(Ok(()));
                            }
                        }
                        Err(error) => {
                            for deferred in deferred_announcements.drain(..) {
                                deferred.complete(Err(error.clone()));
                            }
                            context.mark_work_incomplete(error.to_string());
                        }
                    }
                }
                result.err()
            };
            drop(sending);
            if let Some(error) = failure {
                return Err(error);
            }
            if remaining_roots.is_empty() {
                return Ok(());
            }
            let _ = remaining_inline_incoming;
            context.seal_many_async(remaining_roots, LeaseOutcome::Success, None).await
        })
    }
    fn prepare_inline_seals(
        &self,
        memberships: Vec<LeaseMembership>,
        outcome: LeaseOutcome,
        target: &str,
    ) -> Result<(Vec<LeaseSeal>, Vec<LeaseMembership>)> {
        if memberships.is_empty() || outcome != LeaseOutcome::Success {
            return Ok((Vec::new(), memberships));
        }
        let mut inline_candidates: smallvec::SmallVec<[LeaseMembership; 4]> =
            smallvec::SmallVec::new();
        let mut remaining = Vec::new();
        for membership in memberships {
            if membership.sink_node == target {
                if let Some(slot) = inline_candidates
                    .iter_mut()
                    .find(|existing| existing.lease_id == membership.lease_id)
                {
                    *slot = membership;
                } else {
                    inline_candidates.push(membership);
                }
            } else {
                remaining.push(membership);
            }
        }
        if inline_candidates.is_empty() {
            return Ok((Vec::new(), remaining));
        }
        let mut seals = Vec::with_capacity(inline_candidates.len());
        let lease_prefix = self
            .lease_id_prefix
            .get_or_init(|| crate::protocol::ids::RequestLeasePrefix::new(&self.request));
        let mut state = self.state.lock().unwrap();
        for membership in inline_candidates {
            if state.sealed_leases.contains(&membership.lease_id) {
                continue;
            }
            let seal = if let Some(seal) = state.sealing_leases.get(&membership.lease_id) {
                seal.clone()
            } else {
                let children = state
                    .children
                    .get(&membership.lease_id)
                    .map(|children| children.iter().cloned().collect())
                    .unwrap_or_default();
                let seal = make_lease_seal_with_prefix(
                    self.request.clone(),
                    membership.scope_id.clone(),
                    membership.occurrence_key.clone(),
                    membership.slot_id.clone(),
                    membership.lease_id.clone(),
                    children,
                    outcome,
                    None,
                    Some(lease_prefix),
                )?;
                state
                    .sealing_leases
                    .insert(membership.lease_id.clone(), seal.clone());
                seal
            };
            seals.push(seal);
        }
        Ok((seals, remaining))
    }
    fn commit_inline_seals(&self, lease_ids: &[String]) {
        let mut state = self.state.lock().unwrap();
        for lease_id in lease_ids {
            state.sealed_leases.insert(lease_id.clone());
            state.sealing_leases.remove(lease_id);
            state.children.remove(lease_id);
            state.open_leases.remove(lease_id);
        }
    }
    pub(super) fn all_leases_sealed(&self, memberships: &[LeaseMembership]) -> bool {
        let state = self.state.lock().unwrap();
        memberships
            .iter()
            .all(|member| state.sealed_leases.contains(&member.lease_id))
    }
    pub(super) async fn seal_many_async(
        self: &Arc<Self>, memberships: Vec<LeaseMembership>, outcome: LeaseOutcome, reason: Option<String>,
    ) -> Result<()> {
        if memberships.is_empty() {
            return Ok(());
        }
        let unique: smallvec::SmallVec<[LeaseMembership; 4]> = if memberships.len() == 1 {
            memberships.into_iter().collect()
        } else {
            let mut dedup: smallvec::SmallVec<[LeaseMembership; 4]> = smallvec::SmallVec::new();
            for membership in memberships {
                if let Some(slot) = dedup
                    .iter_mut()
                    .find(|existing| existing.lease_id == membership.lease_id)
                {
                    *slot = membership;
                } else {
                    dedup.push(membership);
                }
            }
            dedup
        };
        let lease_prefix = self
            .lease_id_prefix
            .get_or_init(|| crate::protocol::ids::RequestLeasePrefix::new(&self.request));
        for membership in unique {
            let seal = {
                let mut state = self.state.lock().unwrap();
                if state.sealed_leases.contains(&membership.lease_id) {
                    continue;
                }
                if let Some(seal) = state.sealing_leases.get(&membership.lease_id) {
                    seal.clone()
                } else {
                    let children = state
                        .children
                        .get(&membership.lease_id)
                        .map(|children| children.iter().cloned().collect())
                        .unwrap_or_default();
                    let seal = make_lease_seal_with_prefix(
                        self.request.clone(),
                        membership.scope_id.clone(),
                        membership.occurrence_key.clone(),
                        membership.slot_id.clone(),
                        membership.lease_id.clone(),
                        children,
                        outcome,
                        reason.clone(),
                        Some(lease_prefix),
                    )?;
                    state
                        .sealing_leases
                        .insert(membership.lease_id.clone(), seal.clone());
                    seal
                }
            };
            self.send_async(Event::LeaseSeal(seal), membership.sink_node.clone()).await?;
            let mut state = self.state.lock().unwrap();
            state.sealed_leases.insert(membership.lease_id.clone());
            state.sealing_leases.remove(&membership.lease_id);
            state.children.remove(&membership.lease_id);
            state.open_leases.remove(&membership.lease_id);
        }
        Ok(())
    }
    pub(super) async fn close_skipped(self: &Arc<Self>, action: GroupSkipped) -> Result<()> {
        let mut memberships = IndexMap::new();
        for event in &action.source_events {
            for member in event_memberships(event)? {
                // The sender seals a membership at its declared sink after
                // delivery. A skipped sink must not change that terminal
                // outcome; only transiting memberships remain ours to close.
                if member.sink_node != action.node_key {
                    memberships.insert(member.lease_id.clone(), member);
                }
            }
        }
        {
            let state = self.state.lock().unwrap();
            for lease in &action.lease_ids {
                if let Some(member) = state.open_leases.get(lease) {
                    if member.sink_node != action.node_key {
                        memberships.insert(lease.clone(), member.clone());
                    }
                }
            }
        }
        self.seal_many_async(
            memberships.into_values().collect(),
            LeaseOutcome::Skipped,
            None,
        ).await
    }
    pub(super) async fn emit_terminal(
        self: &Arc<Self>,
        activation: &str,
        node: &str,
        path: &[PathToken],
        outcome: TerminalOutcome,
        reason: Option<String>,
        orders: &[OrderMembership],
    ) -> Result<()> {
        let engine = self.engine()?;
        let event = terminal_event_id(activation, node);
        for route in engine.routes.get(node).into_iter().flatten() {
            let predecessors = self
                .state
                .lock()
                .unwrap()
                .lane_tails
                .get(&route.lane)
                .cloned();
            let orders: Vec<_> = orders
                .iter()
                .filter(|member| {
                    continues(
                        route,
                        &member.sink_node,
                        &member.slot_id,
                        &member.target_slice,
                    )
                })
                .cloned()
                .collect();
            let terminal = ActivationTerminalSettlement {
                request: self.request.clone(),
                event_id: event.clone(),
                delivery_id: terminal_delivery_id(
                    &event,
                    &route.route_id,
                    &route.target_node,
                    &route.group_id,
                    &route.slot_id,
                    0,
                ),
                activation_id: activation.into(),
                source_node: node.into(),
                target_node: route.target_node.clone(),
                route_id: route.route_id.clone(),
                group_id: route.group_id.clone(),
                slot_id: route.slot_id.clone(),
                path: path.to_vec(),
                outcome,
                order_lane_id: route.lane.clone(),
                predecessor_delivery_id: predecessors,
                order_event_id: None,
                broadcast_ordinal: 0u64.into(),
                lease_id: None,
                reason: reason.clone().or_else(|| {
                    if matches!(
                        outcome,
                        TerminalOutcome::Failed | TerminalOutcome::Cancelled
                    ) {
                        Some(format!("{outcome:?}"))
                    } else {
                        None
                    }
                }),
                detail: json!({"order_memberships":orders})
                    .as_object()
                    .unwrap()
                    .clone(),
            };
            self.send_async(
                Event::ActivationTerminalSettlement(terminal),
                route.target_node.clone(),
            ).await?;
        }
        Ok(())
    }

}

#[cfg(test)]
mod delivery_error_classification_tests {
    use super::*;

    #[test]
    fn absent_role_route_error_classifier_preserves_transport_and_redis_failures() {
        assert!(is_absent_role_route_error(&Error::Runtime("no route candidate for role".into())));
        assert!(is_absent_role_route_error(&Error::Runtime("routing returned no destination".into())));
        assert!(is_absent_role_route_error(&Error::Runtime("no healthy replica".into())));
        assert!(is_absent_role_route_error(&Error::Runtime("missing role llm_prefill_long".into())));
        assert!(!is_absent_role_route_error(&Error::Runtime("redis connection refused".into())));
        assert!(!is_absent_role_route_error(&Error::Runtime("zmq send timeout".into())));
        assert!(!is_absent_role_route_error(&Error::Protocol("invalid frame".into())));
    }

    #[test]
    fn compact_route_hints_extracts_exclusions_and_filters_unchosen_branch() {
        let mut payload = Fields::new();
        payload.insert(
            "cache_affinity_hints".into(),
            json!({
                "pinned_targets": {"worker_a": {"instance_id": "a0", "boot_id": "b0", "dp_idx": 0, "strict": true}},
                "excluded_target_roles": ["worker_b"],
                "by_role": {"worker_a": [{"matched_tokens": 128}]}
            }),
        );
        let compact = extract_compact_route_hints(&payload).expect("compact route hints");
        assert!(compact.get("by_role").is_none());
        assert!(is_route_excluded(Some(&compact), "worker_b.interface.run"));
        assert!(!is_route_excluded(Some(&compact), "worker_a.interface.run"));
        assert!(!is_route_excluded(Some(&compact), "encoder.interface.encode"));
    }
}
