"""Typed test buffers over real native allocation, shared by model fixtures."""
import json
import torch


class NativeGpuTestTensors:
    def __init__(self, client, call, request, declarations, participants, *, field_producers=None):
        self.field_producers = field_producers or {}
        self.call, self.request = call, request
        self.declarations, self.participants = declarations, participants
        self.resources = client.resources(json.dumps(dict(model='native-fixture', revision='r1',
            devices={'cpu': dict(weight='cpu', tmp='native-fixture-workspace')})))
        self.views, self.handles = {}, []

    async def prepare(self):
        info = dict(self.declarations.get('metadata', {}))
        for kind, field in [('inputs', 'native_input_views'), ('outputs', 'native_output_stream'),
                            ('auxiliary', 'native_auxiliary_output_stream')]:
            tensors = self.declarations.get(kind, {})
            if not tensors:
                continue
            names = list(tensors)
            from omni_flow.data_flow.client.resources import _spec
            specs = [_spec(value.shape, value.dtype) for value in tensors.values()]
            by_rank = [{} for _ in range(self.participants)]
            grouped = {}
            for name, spec in zip(names, specs, strict=True):
                ranks = tuple(self.field_producers.get(kind, {}).get(name, range(self.participants)))
                if not ranks or len(set(ranks)) != len(ranks) or any(not 0 <= rank < self.participants for rank in ranks):
                    raise ValueError('fixture producers must be actual native participants')
                grouped.setdefault(ranks, []).append((name, spec))
            for ranks, fields in grouped.items():
                handles = await self.call(self.resources, 'create_outputs', request=self.request,
                    names=[f'{kind}:{name}' for name, _ in fields], specs_json=json.dumps([spec for _, spec in fields]),
                    device_name='cpu', participants=len(ranks) + 1)
                self.handles.extend(handles)
                for (name, spec), handle in zip(fields, handles, strict=True):
                    view = torch.utils.dlpack.from_dlpack(handle.dlpack())
                    view.copy_(tensors[name])
                    self.views[(kind, name)] = view
                    for rank, capability in zip(ranks, json.loads(handle.peer_capabilities), strict=True):
                        by_rank[rank][name] = dict(capability=capability, index=handle.allocation_index, spec=spec)
            if kind == 'inputs':
                info[field] = {name: {'__native_consumers__': [dict(native_tmp=dict(rank[name], read_only=False),
                    shape=spec['shape'], device='cpu') for rank in by_rank]}
                    for name, spec in zip(names, specs, strict=True)}
            else:
                info[field] = json.dumps(dict(format='prepared_stream_v1', names=names, specs=specs,
                    max_rows=specs[0]['shape'][0], allocations_by_rank=by_rank))
        return info

    async def close(self):
        self.views.clear()
        self.handles.clear()
        await self.call(self.resources, 'release_tmp', request=self.request, streams_json='{}')
