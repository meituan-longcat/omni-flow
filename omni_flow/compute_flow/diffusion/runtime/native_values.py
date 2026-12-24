"""Mapping projection over the shared Rust opaque-value owner."""
from collections.abc import MutableMapping


class NativeValueMap(MutableMapping):
    def __init__(self):
        from omni_flow_data_flow_v2_native import NativeOwnedValues
        self._native = NativeOwnedValues()

    def __len__(self):
        return len(self._native)

    def __iter__(self):
        return iter(self._native.keys())

    def __contains__(self, key):
        return key in self._native

    def __getitem__(self, key):
        return self._native[key]

    def __setitem__(self, key, value):
        self._native.replace(key, value)

    def __delitem__(self, key):
        del self._native[key]

    def clear(self):
        self._native.clear_values()

    def discard_many(self, keys):
        return self._native.discard_many(keys)

    def update_atomic(self, values, *, remove=(), replace=True):
        return self._native.update_atomic(values, remove, replace)
