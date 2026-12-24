"""End-to-end native graph parsing against the previous structured compiler path."""
import json
import asyncio
import base64
import io
import os
from types import SimpleNamespace
import pytest
from PIL import Image
from omni_flow.control_flow.tests.native_request_harness import native_request
from omni_flow.examples.hunyuan_image3_pipeline.tests.test_native_prompt_compiler import tokenizer
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3RequestParser


@pytest.fixture(scope="module")
def parser(tmp_path_factory):
    path=tmp_path_factory.mktemp("hunyuan-native-assets")
    tokenizer().save_pretrained(path)
    (path/'config.json').write_text(json.dumps({'image_base_size':1024,'vae_downsample_factor':[16,16],'cond_token_attn_type':'joint_full'}))
    return HunyuanImage3RequestParser(SimpleNamespace(),{'backend_params':{'model_path':str(path)}})


@pytest.mark.parametrize('task',['generate','auto_llm','auto_dit','understand'])
@pytest.mark.parametrize('kind',['vae_vit','vae','vit'])
@pytest.mark.parametrize('image',[False,True])
def test_full_native_graph_matches_structured_prompt(parser,tmp_path,task,kind,image):
    tk,ip=parser._ensure_hunyuan_chat_helpers()
    content=[{'type':'text','text':'海洋 scene'}]
    if image:
        path=tmp_path/'image.png';Image.new('RGB',(37,29)).save(path)
        content.insert(0,{'type':'image_url','image_url':{'url':str(path)}})
    request={'messages':[{'role':'user','content':content}],
             'sampling_params':{'max_new_tokens':32,'regex':'[a-z]+'},
             '_hunyuan_flow':{'task':task,'bot_task':'think_recaption' if task.startswith('auto') else 'image','cond_image_type':kind}}
    if task=='auto_dit':request['_hunyuan_flow']['cot_tokens']=[tk.end_of_recaption_token_id,tk.get_all_ratio_token_ids()[0]]
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3LlmBackendRequestHooks
    from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
    class Reference(HunyuanImage3LlmBackendRequestHooks, RequestParsingMixin):
        pass
    reference = Reference()
    reference.__dict__.update(vars(parser))
    prepared=reference._prepare_hunyuan_request(request)
    reference._canonicalize_sampling_params(prepared)
    structured=reference._structured_prompt_steps(prepared['messages'],tk,prepared.get('raw_text',False),prepared)
    if task=='understand' and not image:
        # The generic raw text path uses the checkpoint tokenizer directly.
        expected=tk.encode(prepared['messages'][0]['content'][0]['text'])
        structured.close()
    else:
        with pytest.raises(StopIteration) as stop:next(structured)
        expected=stop.value.value
        if '_omni_flow_full_ids_rows' in prepared:expected=prepared['_omni_flow_full_ids_rows'][0]
    name,config=parser.native_graph_config()
    fields=['full_text_ids','modality_count','vit_count','vae_count','sampling_params','input_extra_infos']
    if task in ('generate','auto_dit'):fields+=['dynamic_input_ids','diffusion_params']
    # Full image-token prompts exceed the generic fixture's 64 KiB tensor cap.
    # Declare correctness-fixture capacity; production limits stay unchanged.
    result=native_request(name,config,request,fields,max_output_bytes=1024**2)
    assert result['full_text_ids']==expected
    assert json.loads(result['sampling_params'])==prepared['sampling_params']
    assert json.loads(result['input_extra_infos'])==prepared.get('input_extra_infos',{})
    if task in ('generate','auto_dit'):
        assert json.loads(result['dynamic_input_ids'])==prepared['_omni_flow_dynamic_ids_rows']
        assert json.loads(result['diffusion_params'])==prepared['diffusion_params']
    actual_kind='vae_vit' if task=='understand' else kind
    assert result['vit_count']==int(image and actual_kind in ('vae_vit','vit'))
    assert result['vae_count']==int(image and actual_kind in ('vae_vit','vae'))


@pytest.mark.skipif(not os.environ.get('OMNI_FLOW_V2_DAEMON'), reason='requires native MM daemon')
def test_native_parser_reads_original_media_scope_and_rejects_retired_request(parser, monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'data_flow/tests/native_python'))
    import test_native_client as harness
    from test_native_grants import configure
    from test_native_resources import adapter
    from omni_flow.data_flow.client.media import MediaBlobStore
    from omni_flow.data_flow.client.manager import NativeDataFlowManager

    image = io.BytesIO()
    Image.new('RGB', (71, 39)).save(image, format='PNG')
    data = 'data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()
    name, options = parser.native_graph_config()
    def parse(source, media=False, memory=None):
        request = {'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': source}},
            {'type': 'text', 'text': 'image scene'}]}],
            'sampling_params': {'max_new_tokens': 32},
            '_hunyuan_flow': {'task': 'generate', 'infer_align_image_size': True}}
        return native_request(name, options, request,
            ['full_text_ids', 'diffusion_params', 'dynamic_input_ids'], media=media,
            max_output_bytes=1024**2, memory=memory)
    # Encoded request media requires its original scope capability. The
    # independent reference uses the same bytes as a local file, not an
    # unscoped data URI that bypasses the production media contract.
    reference = tmp_path / 'reference.png'
    reference.write_bytes(image.getvalue())
    expected = parse(str(reference))
    def media_config(config):
        configure(config)
        config['pools'][0].update(slots=1024, page_bytes=4096)
        config['tmp']['max_output_bytes'] = 1024**2
    with harness.fixture(configure=media_config, metadata_mode='local') as (client, config):
        resource = adapter(client)
        store = MediaBlobStore(memory_manager=resource, capacity_bytes=4096)
        request = client.begin_request('source', 'session')
        async def stage():
            scope = await store.new_scope_id_async(request)
            uri = await store.put_data_uri_async(scope, data, media_id='header-test')
            return scope, str(uri)
        scope, uri = asyncio.run(stage())
        def reader():
            # Distinct client/role owner on the same local MM. A local-only
            # BlobRef cannot be imported through an unrelated private daemon.
            return NativeDataFlowManager(config=dict(socket=config['socket'],
                model='parser-test', revision='v1',
                devices={'cpu':dict(weight='weights', tmp='cpu')}))
        try:
            # Reading the same BlobRef never transfers or retires its source scope.
            for _ in range(2):
                assert parse(uri, True, reader()) == expected
                assert store.used_bytes == len(image.getvalue())
            client.end_request_named('source', 'session')
            with pytest.raises(ValueError):
                parse(uri, True, reader())
        finally:
            asyncio.run(store.release_scope_async(scope))
            assert store.used_bytes == 0
            store.close()
            resource.close_resources()
