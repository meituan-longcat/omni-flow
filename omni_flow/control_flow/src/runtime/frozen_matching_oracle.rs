use super::*;
fn matching_fields(
    event: &DataEvent,
    required: impl IntoIterator<Item = impl AsRef<str>>,
) -> Fields {
    required
        .into_iter()
        .filter_map(|field| {
            event
                .payload
                .get(field.as_ref())
                .map(|v| (field.as_ref().to_owned(), v.clone()))
        })
        .collect()
}

pub struct DirectGroup<'a> {
    pub plan: &'a GroupPlan,
}
impl<'a> DirectGroup<'a> {
    pub fn new(plan: &'a GroupPlan) -> Result<Self> {
        if plan.kind != GroupKind::Direct {
            return Err(Error::Runtime("DirectGroup requires a DIRECT plan".into()));
        }
        Ok(Self { plan })
    }
    pub fn accept(&self, event: &DataEvent) -> RuntimeAction {
        let fields = matching_fields(event, &self.plan.required_fields);
        if self
            .plan
            .required_fields
            .iter()
            .any(|f| !fields.contains_key(f))
        {
            return RuntimeAction::Skipped(GroupSkipped {
                request: event.request.clone(),
                node_key: self.plan.port.node_key.clone(),
                group_id: self.plan.port.group_id.clone(),
                delivery_id: event.delivery_id.clone(),
                reason: "one direct frame did not cover the complete input group".into(),
                source_event: None,
                source_events: vec![],
                bucket_id: None,
                lease_ids: vec![],
            });
        }
        RuntimeAction::Activation(ActivationRequest {
            request: event.request.clone(),
            activation_id: direct_activation_id(
                &event.request,
                &self.plan.port.node_key,
                &self.plan.port.group_id,
                &event.delivery_id,
            ),
            node_key: self.plan.port.node_key.clone(),
            group_id: self.plan.port.group_id.clone(),
            kind: GroupKind::Direct,
            payload: ActivationPayload::shared_mapping(fields),
            base_path: event.path.clone(),
            contributing_events: SharedEvents::new(vec![event.clone()]),
            order_lane_id: Some(event.order_lane_id.clone()),
            order_event_id: Some(
                event
                    .order_event_id
                    .clone()
                    .unwrap_or_else(|| event.delivery_id.clone()),
            ),
            predecessor_delivery_id: event.predecessor_delivery_id.clone(),
            bucket_key: None,
            metadata: Fields::new(),
        })
    }
}

pub(super) fn matched(event:&DataEvent,required:impl IntoIterator<Item=impl AsRef<str>>)->Fields {
    matching_fields(event,required)
}
