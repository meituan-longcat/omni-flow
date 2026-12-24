"""Business payload and callback boundaries for native reducer values."""
from __future__ import annotations

from omni_flow.control_flow import native


class GroupedInputs(list):
    def __init__(self, groups=(), *, extras=None):
        super().__init__(dict(group) for group in groups)
        self._extras = dict(extras or {})

    def _flat(self):
        return native().grouped_python_flat(self, self._extras)

    def with_extras(self, values):
        return GroupedInputs(self, extras=native().grouped_python_extras(self._extras, values))

    def keys(self):
        return self._flat().keys()

    def items(self):
        return self._flat().items()

    def values(self):
        return self._flat().values()

    def get(self, key, default=None):
        return self._flat().get(key, default)

    def __contains__(self, item):
        return item in self._flat() if isinstance(item, str) else super().__contains__(item)

    def __getitem__(self, item):
        return self._flat()[item] if isinstance(item, str) else super().__getitem__(item)


from omni_flow.control_flow._native import BucketKey, ActivationRequest, GroupSkipped


RuntimeAction = ActivationRequest | GroupSkipped


from omni_flow.control_flow._native import RuntimeInvariantError, GraphAlreadySettledError, DynamicCountConflictError


from omni_flow.control_flow.sdk.protocol import PROTOCOL_VERSION
from omni_flow.control_flow.sdk.protocol import event_from_wire

_ResultEnvelopeCarrier = native().ResultEnvelopeCarrier
_NativePayloadBoundary = native().PayloadBoundary
_ReducerEvent = native().NativeReducerEvent
_ReducerAction = native().NativeReducerAction
_EncodedFields = native().NativeEncodedFields
_DEFAULT_GROUPED_ENCODER = _NativePayloadBoundary.encode_grouped


def encode_event(boundary, event):
    # Real encoder callbacks run in their original field order and caller Task.
    fields = {name: encode_fields(boundary, event.request, getattr(event, name))
              for name in ('payload', 'data', 'user_meta') if hasattr(event, name)}
    carrier = boundary._arena.encode_event(event, fields)
    if hasattr(event, 'framework_meta'):
        carrier.remember_metadata(boundary._arena, event)
    return carrier


def decode_event(boundary, raw, message_type=None):
    if type(raw) is _ReducerEvent:
        return raw.decode(boundary)
    if type(raw) is _ResultEnvelopeCarrier:
        from omni_flow.control_flow.sdk.execution import _uses_native_decoder
        if _uses_native_decoder(boundary):
            return boundary._arena.decode_result(raw, boundary)
        return _decode_result_custom(boundary, raw.encoded(), raw)
    return _decode_wire_event(boundary, raw, message_type)


def _decode_result_custom(boundary, raw, carrier=None):
    # Actual custom SDK callbacks retain constructor -> decoder -> replacement
    # order, even when the final interner returns a previously seen object.
    return _decode_wire_event(boundary, raw, 'result_envelope', carrier)


def _decode_wire_event(boundary, raw, message_type=None, carrier=None):
    raw = {'version': PROTOCOL_VERSION, **raw}
    if message_type is not None and 'message_type' not in raw:
        raw = {'message_type': message_type, **raw}
    event = event_from_wire(raw)
    fields = {name: boundary.decode(event.request, raw[name])
              for name in ('payload', 'data', 'user_meta', 'framework_meta') if name in raw}
    if raw.get('framework_meta'):
        fields['framework_meta'] = boundary._arena.restore_event_metadata(
            event.request, raw.get('delivery_id', ''), raw['framework_meta'])
    event = event.replace(**fields) if fields else event
    if raw.get('message_type') == 'result_envelope':
        if carrier is not None and type(boundary._arena) is _NativePayloadBoundary:
            return boundary._arena.intern_result_carrier(event.request, carrier, event)
        return boundary._arena.intern_result_event(event.request, raw, event)
    return event


def decode_action(boundary, action):
    return action.decode(boundary)


def encode_action(boundary, action):
    request = action.request
    grouped = isinstance(action.payload, GroupedInputs)
    if grouped:
        groups, extras = list(action.payload), action.payload._extras
        arena = boundary._arena
        if type(arena) is _NativePayloadBoundary and _NativePayloadBoundary.encode_grouped is _DEFAULT_GROUPED_ENCODER:
            payload = arena.encode_grouped_fields(request, groups, extras)
        else:
            payload = arena.encode_grouped(request, groups, extras)
    else:
        payload = encode_fields(boundary, request, action.payload)
    return boundary._arena.encode_action(action, boundary, request, payload, grouped)


def encode_fields(boundary, request, value):
    from omni_flow.control_flow.sdk.execution import _encode_fields
    return _encode_fields(boundary, request, value)


def decode_fields(boundary, request, value):
    if type(value) is _EncodedFields:
        from omni_flow.control_flow.sdk.execution import _uses_native_decoder
        if not _uses_native_decoder(boundary):
            value = value.encoded()
    return boundary.decode(request, value)


async def copy_inbound_async(memory, recorder, request, session, node, event, payload, targets):
    """Framework schema/timeline adaptation around the shared async MM hook."""
    from omni_flow.utils.native_runtime.calls import invoke_paired_async
    token = None
    if recorder is not None and recorder.enabled():
        from .timeline import SpanKey, set_current_span
        token = set_current_span(SpanKey(request, recorder.role, node, event, '', session))
    try:
        return await invoke_paired_async(native(), memory, 'copy_output_to_input',
            (request, session, payload),
            kwargs=dict(target_residencies=targets, managed_cleanup=True))
    finally:
        if token is not None:
            from .timeline import reset_current_span
            reset_current_span(token)
