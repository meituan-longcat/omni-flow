"""Diagnostic projections of the native resource owner for lifecycle assertions."""
from collections.abc import MutableMapping
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import RoleImpl as NativeRoleImpl

class ResourceIndex(MutableMapping):
    def __init__(self, owner, kind, session=None):
        self._owner, self._kind, self._session = owner, kind, session

    def _snapshot(self):
        value = self._owner.snapshot(self._kind, self._session)
        return value.get(self._session, {}) if self._session is not None else value

    def __getitem__(self, key):
        self._snapshot()[key]
        if self._kind == 'sessions' and self._session is None:
            return ResourceIndex(self._owner, 'sessions', key)
        return self._snapshot()[key]

    def __iter__(self):
        return iter(self._snapshot())

    def __len__(self):
        return len(self._snapshot())

    def __setitem__(self, key, value):
        if self._session is not None:
            self._owner.edit_session(self._session, key, value)
        else:
            self._owner.edit(self._kind, key, value)

    def __delitem__(self, key):
        self[key]
        if self._session is not None:
            self._owner.edit_session(self._session, key, None)
        else:
            self._owner.edit(self._kind, key, None)


def initialize_resource_views(role):
    if '_resource_state' in vars(role):
        return role._resource_state
    if '_resources' not in vars(role):
        raise RuntimeError('resource diagnostics require an initialized RoleImpl')
    role._resource_state = native().ResourceCompatibility(role._resources)
    if '_active_lock' not in vars(role) and '_handle_lock' in vars(role):
        role._active_lock = role._handle_lock
    return role._resource_state


def resource_property(kind):
    def get(role):
        return ResourceIndex(initialize_resource_views(role), kind)

    def set_value(role, value):
        # User-provided mappings are SDK values. Their projection is written
        # into the same native indices used by physical admission barriers.
        view = get(role)
        incoming = dict(value)
        for key in tuple(view):
            if key not in incoming:
                del view[key]
        for key, item in incoming.items():
            view[key] = dict(item) if kind == 'sessions' else item
    return property(get, set_value)


class RoleImpl(NativeRoleImpl):
    _request_resource_release_flights = resource_property('sessions')
    _resource_cleanup_flights = resource_property('terminal')
    _physical_resource_release_flights = resource_property('physical')
    _request_resource_holds = resource_property('holds')
    _quarantined_resources = resource_property('quarantine')
    _request_resource_release_executor = property(
        lambda self: initialize_resource_views(self).executor,
        lambda self, value: setattr(initialize_resource_views(self), 'executor', value))
