"""Native span semantics and async SDK, without Python tokenizer callbacks."""
import asyncio

import pytest
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform


def codec():
    return Tokenizer(models.WordLevel(vocab={'unk':0,'answer':1,'words':2},unk_token='unk')).to_str()


def policy():
    return native().RustImplementation('hunyuan.answer',{'tokenizer_json':codec()})


@pytest.mark.parametrize('tokens,expected',[
    ([128024,2,128025,1,128026,2],([1],'answer')),
    ([128024,1,2],([1,2],'answer words')),
    ([128025,128026,1],([128025,128026,1],'original')),
    ([128025,999999,128026],([128025,999999,128026],'original')),
    ([1,2],([1,2],'original')),
])
def test_answer_span_boundaries_and_fallback(tokens,expected):
    result=asyncio.run(transform(policy(),{'tokens':tokens,'text':'original'}))
    assert (result['tokens'],result['text'])==expected


def test_no_codec_retains_original_tagged_output():
    result=asyncio.run(transform(native().RustImplementation('hunyuan.answer'),
        {'tokens':[128024,1,128026],'text':'original'}))
    assert result=={'tokens':[128024,1,128026],'text':'original'}


@pytest.mark.parametrize('tokens',[None,[-1],[2**32],[True],['1']])
def test_invalid_token_ids_rejected(tokens):
    with pytest.raises(ValueError,match='tokens'):
        asyncio.run(transform(policy(),{'tokens':tokens,'text':'original'}))


def test_concurrent_calls_share_immutable_codec_not_request_state():
    output=policy()
    async def run():
        jobs=[{'tokens':[128025,1 if index%2 else 2,128026],'text':str(index)} for index in range(24)]
        results=await asyncio.gather(*(transform(output,job) for job in jobs))
        for index,result in enumerate(results):
            assert result=={'tokens':[1 if index%2 else 2],'text':'answer' if index%2 else 'words'}
    asyncio.run(run())


def test_entry_exports_output_asset_to_native_http_config():
    from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import Entry, _native_http_config
    entry=object.__new__(Entry)
    entry._output_codec_configs={'understand':[{'tokenizer_json':codec()}]}
    config=_native_http_config(entry)
    assert config['tokenizer_json']==codec()
    output=native().RustImplementation('hunyuan.answer',config)
    result=asyncio.run(transform(output,{'tokens':[128024,1,128026],'text':'original'}))
    assert result=={'tokens':[1],'text':'answer'}


def test_ambiguous_answer_codec_rejected_before_http():
    from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import Entry, _native_http_config
    entry=object.__new__(Entry)
    entry._output_codec_configs={'understand':[{'tokenizer_json':codec()}]*2}
    with pytest.raises(ValueError,match='one output_tokens codec'):
        _native_http_config(entry)
