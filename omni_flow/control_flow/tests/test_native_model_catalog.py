"""Model listings use a native handler with the existing declared public schema."""
from test_python_roles import BLOCK_OLD, run_python


def test_native_model_catalog_matches_all_migrated_examples():
    run_python(BLOCK_OLD + r'''
import asyncio,importlib.util,json,time,aiohttp
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.compute_flow.entry.openai_shim import build_models_response
from omni_flow.examples.deepseek_v2_llm_only.entry import _OPENAI_MODELS as deepseek
from omni_flow.examples.longcat_next.entry import _OPENAI_MODELS as next_models
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import _OPENAI_MODELS as hunyuan
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    catalogs=[deepseek,next_models,hunyuan,{'minimal':{}}]
    if importlib.util.find_spec('omni_flow.examples.longcat_lion') is not None:
        from omni_flow.examples.longcat_lion.chunk.entry import OPENAI_MODELS as lion
        catalogs.insert(2, lion)
    for index,models in enumerate(catalogs):
        server.register_route('GET',f'/models/{index}',native().RustImplementation('entry.models',dict(models=models,instance_id='fixture-instance')))
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            for index,models in enumerate(catalogs):
                expected=json.loads(build_models_response(models,'fixture-instance').body)
                async with client.get(f'http://127.0.0.1:{server.get_actual_port()}/models/{index}') as response:
                    assert response.status==200 and response.content_type=='application/json'
                    actual=await response.json()
                for row in actual['data']:
                    assert abs(row.pop('created')-time.time())<3
                for row in expected['data']:row.pop('created')
                assert actual==expected,(actual,expected)
    finally:await server.aclose()
asyncio.run(main())
''')
