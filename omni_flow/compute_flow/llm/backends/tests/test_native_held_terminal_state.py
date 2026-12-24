"""Real original held owners restore recurrent, auxiliary and window tensors."""
from array import array
import copy
from types import SimpleNamespace

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from .native_held_checkpoint_fixture import NativeHybridCheckpointFixture


class _StateWindowFixture(NativeHybridCheckpointFixture):
    field_names = (*NativeHybridCheckpointFixture.field_names, "aux.conv", "aux.temporal")
    state_group_by_field = {"aux.conv": "auxiliary_state", "aux.temporal": "auxiliary_state"}
    state_page_count = 12
    token_page_count = 12

    def checkpoint_output(self, *, rows=2, schema=None):
        fields = {name: torch.zeros((rows, *plane.shape[1:]), dtype=plane.dtype)
                  for name, plane in self.planes.items()}
        # Model-pool planes retain their actual slice and post-shape axes.
        # Match the production window schema without flattening singleton axes.
        fields["window"] = torch.zeros((rows, self.window_size, *self.window_plane.shape[1:]),
                                       dtype=self.window_plane.dtype)
        fields["__endpoint__"] = torch.zeros((rows, 2), dtype=torch.int64)
        wire = self.outputs(fields)
        return wire, dict(native_state_output_stream=wire,
            native_state_output_names=[{name: name for name in fields}],
            native_state_checkpoint_rows=rows, native_state_checkpoint_terminal_slots=rows)

    def declarations(self):
        return [(name, self.state_group_by_field.get(name, "linear_state"), None, plane)
                for name, plane in self.planes.items()] + [
                    ("window", f"window:{self.window_size}", (self.window_size, self.page_size), self.window_plane)]


def test_stop_restores_all_original_state_groups_and_wrapped_window_before_held_reuse():
    with _StateWindowFixture() as fixture:
        info, resident = fixture.writer(prefill=30)
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint, native_publication_stride=1024)
        request = fixture.admit(info)
        fixture.require_ready([request])
        auxiliary = request.native_prepared_request.state_slots("auxiliary_state")[0][0]
        slots, roles = request.native_prepared_request.window_slots(f"window:{fixture.window_size}")
        ring = list(slots)
        assert len(ring) == 7 and roles.count("resident") == 3 and roles.count("workspace") == 4
        request.kv = SimpleNamespace(mamba_pool_idx=torch.tensor(resident), req_pool_idx=0)
        declarations = fixture.declarations()
        combined = fixture.native.NativeNumericalLayout(declarations)
        target = fixture.native.NativeNumericalLayout([d for d in declarations if d[1] != "auxiliary_state"])
        aux_layout = fixture.native.NativeNumericalLayout([d for d in declarations if d[1] == "auxiliary_state"])
        phase = [0]
        expected = {}
        def kernel(batch):
            for ordinal, (name, plane) in enumerate(fixture.planes.items()):
                slot = auxiliary if name in fixture.state_group_by_field else resident
                plane[slot].fill_(ordinal + (3 if phase[0] == 0 else 99))
                if phase[0] == 0:
                    expected[name] = plane[slot].clone()
            for slot in ring:
                fixture.window_plane[slot * fixture.page_size:(slot + 1) * fixture.page_size].fill_(5 if phase[0] == 0 else 97)
        primary = fixture.native.NativeNumericalDriver(fixture.scheduler, kernel, lambda batch: None,
            combined, 0, "cpu", fixture.page_size, True, state_group="linear_state")
        aux_driver = fixture.native.NativeNumericalDriver(fixture.scheduler, lambda batch: None, lambda batch: None,
            aux_layout, 0, "cpu", fixture.page_size, True, state_group="auxiliary_state",
            translate_state=lambda index: torch.tensor(auxiliary), auxiliary=True)
        # The normal bundle startup binds each independent actual group slot;
        # its scheduling kernel is not used by this numerical-copy regression.
        class Stage:
            speculative_num_draft_tokens = 2
            def forward(self, *args, **kwargs):
                raise AssertionError("the resource-copy regression uses primary.forward")
        stage = Stage()
        sampler = fixture.native.NativeNumericalSampler(lambda *args: None, None)
        bundle = fixture.native.NativeNumericalBundleDriver(primary, stage.forward, None,
            [(aux_driver, None, aux_layout)], target, None, sampler, lambda *args: None, lambda *args: None, 2)
        fixture.drivers.extend([primary, aux_driver, bundle])
        def run(row, begin, count):
            batch = SimpleNamespace(reqs=[row], forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens_cpu=[begin], extend_seq_lens_cpu=[count],
                encoder_lens_cpu=None, encoder_cached=None, request_cache_input=None,
                seq_lens_cpu=torch.tensor([begin + count]))
            primary.forward(batch, (), {})
            batch._omni_numerical_invocation.finish_without_sample(None)
            return batch
        batch = run(request, 0, 24)
        prefill = run(request, 24, 6)
        phase[0] = 1
        overlap = run(request, 30, 1)
        request.output_ids, request.finished_len = array("q", [101, 102]), 1
        fixture.finish(request)
        for name, plane in fixture.planes.items():
            slot = auxiliary if name in fixture.state_group_by_field else resident
            torch.testing.assert_close(plane[slot], expected[name], rtol=0, atol=0)
        # Visible end=30 restores [22,30), crossing the physical ring wrap
        # and both partial boundary pages. Rejected position 30 stays private.
        for position in range(22, 30):
            slot = ring[position // fixture.page_size % len(ring)]
            assert fixture.window_plane[slot * fixture.page_size + position % fixture.page_size].item() == 5
        rejected = ring[30 // fixture.page_size % len(ring)] * fixture.page_size + 30 % fixture.page_size
        assert fixture.window_plane[rejected].item() == 97
        guards = [fixture.client.held_forward_worker(ticket, 0) for ticket in fixture.held_tickets]
        assert all(guard.cursor == 30 and not guard.recorded for guard in guards)
        assert request.output_extra_info["native_state_checkpoint"] == dict(end=30, rank=0, row=0)
        # No external restore/new owner is needed for a subsequent activation.
        again = copy.deepcopy(info)
        _, next_checkpoint = fixture.checkpoint_output()
        again.update(next_checkpoint, prefix_len=30, prefill_len=31)
        following = fixture.admit(again)
        fixture.require_ready([following])
        following.kv = SimpleNamespace(mamba_pool_idx=torch.tensor(resident), req_pool_idx=0)
        continuation = run(following, 30, 1)
        following.output_ids, following.finished_len = array("q"), None
        fixture.finish(following)
        assert all(guard.cursor == 31 and not guard.recorded for guard in guards)
        # The loop's final plane is also an original model DLPack view.
        del plane
        del batch, prefill, overlap, continuation, primary, aux_driver, bundle, combined, target, aux_layout, declarations
