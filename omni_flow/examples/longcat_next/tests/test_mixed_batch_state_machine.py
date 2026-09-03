from types import SimpleNamespace

from omni_flow.examples.longcat_next.longcat_next_modules.context import (
    LongcatOOverEmbContext,
)


def _request(rid: str, **extra):
    return SimpleNamespace(rid=rid, input_extra_infos=extra)


def test_non_text_request_does_not_skip_later_state_machine_registration() -> None:
    context = LongcatOOverEmbContext.__new__(LongcatOOverEmbContext)
    context.sm_dict = {}
    batch = SimpleNamespace(
        reqs=[
            _request("image", gen_image=True),
            _request("text"),
            _request("audio", gen_audio=True),
        ]
    )

    assert context.check_text_generation_only_in_batch(batch) is False
    assert set(context.sm_dict) == {"image", "text", "audio"}


def test_text_only_batch_registers_every_request() -> None:
    context = LongcatOOverEmbContext.__new__(LongcatOOverEmbContext)
    context.sm_dict = {}
    batch = SimpleNamespace(reqs=[_request("first"), _request("second")])

    assert context.check_text_generation_only_in_batch(batch) is True
    assert set(context.sm_dict) == {"first", "second"}
