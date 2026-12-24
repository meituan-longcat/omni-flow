"""Engine startup declarations projected from the original native controller.

This module stores immutable identity only. Admission, drain, revision changes
and controller retirement belong to the native request/resource owner.
"""
from dataclasses import dataclass, replace
import json


@dataclass(frozen=True)
class ServingBinding:
    request: int
    epoch: int
    revision: str
    participants: tuple[int, ...]
    bundle: tuple[str, ...]

    @classmethod
    def from_receipt(cls, receipt):
        return cls(request=receipt['request'], epoch=receipt['epoch'],
                   revision=receipt['revision'], participants=tuple(receipt['participants']),
                   bundle=tuple(receipt['bundle']))

    def prepare_request(self, request):
        return replace(request, serving_request=self.request, serving_epoch=self.epoch)


def initialize_serving_binding(manager, adapter):
    """One-time registration using the engine's actual complete worker set."""
    workers = adapter.serving_participants()
    bundle = adapter.serving_bundle_keys()
    declaration = dict(revision=manager.revision,
                       participants=[worker['participant'] for worker in workers], bundle=bundle)
    request = manager.create_serving_request(declaration)
    # Startup may use synchronous native IO. The original resource owner keeps
    # the scope even if binding fails; normal startup rollback retires it.
    client = manager._native_client
    epoch, owner_id = client.owner
    receipt = json.loads(client.call_json(json.dumps(dict(method='transfer', request=dict(
        operation='bind_serving_participants', owner=dict(epoch=epoch, id=owner_id),
        request=request, workers=workers)))))
    return ServingBinding.from_receipt(receipt)


async def observe_serving_binding(manager, request):
    from omni_flow.utils.native_runtime.asyncio import call_native
    import omni_flow_data_flow_v2_native as native
    receipt = json.loads(await call_native(manager._native_client.serving_status_async,
        native.NativeCompletionPort, request=request))
    return ServingBinding.from_receipt(receipt)


def validate_worker_descriptors(rows):
    """Validate the native identity ABI without interpreting engine topology.

    Returned descriptors are detached startup metadata, never resource owners.
    Each adapter separately checks its launch coordinates and replica coverage.
    """
    from copy import deepcopy
    if not rows:
        raise ValueError('workers did not export native serving identities')
    seen = set()
    for row in rows:
        participant = row['participant']
        if type(participant) is not int or not 0 <= participant < 2**32 or participant in seen:
            raise ValueError('serving participant IDs must be unique u32 values')
        seen.add(participant)
        owner = row['owner']
        if (set(owner) != {'epoch', 'id'} or
                any(type(value) is not int or not 0 <= value < 2**64 for value in owner.values())):
            raise ValueError('worker did not export a native owner token')
        if row['bundle_keys'] not in (['engine'], ['target', 'draft']):
            raise ValueError('worker exported an unsupported compute bundle')
    return deepcopy(rows)


def serving_bundle_keys(rows):
    keys = rows[0]['bundle_keys']
    if any(row['bundle_keys'] != keys for row in rows):
        raise ValueError('workers disagree on the prepared compute bundle')
    return keys
