"""Native URI import shares RoleMediaScopes' real BlobStore request ledger."""
from test_python_roles import BLOCK_OLD, run_python

SETUP = r'''
import asyncio,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['OMNI_FLOW_SOURCE_DIR'])/'omni_flow/data_flow/tests/native_python'))
import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter
from test_native_media import data_uri
from omni_flow.control_flow import native
from omni_flow.data_flow.client.media import MediaBlobStore,MediaBlobRef
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher,call_native

class Store(MediaBlobStore):
    def native_scope_service(self): return self._native.scope_service()

def forbidden(*args,**kwargs):raise AssertionError('native URI import called Python media projection/IO')

def configuration(config):
    configure(config)
    config['pools'][0]['slots']=256
    config['tmp']['max_cache_entries']=512
'''


def test_native_role_import_preserves_real_bytes_after_source_retirement_and_shares_staging_scope():
    run_python(BLOCK_OLD + SETUP + r'''
async def scenario(client,store,scopes,producer):
    key=native().RequestKey('target-session','target')
    binding=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    try:
        local=await call_native(scopes.stage_async,native().NativeCompletionPort,dispatcher=binding.port,
            request=key,inputs={'url':data_uri('image/png',b'local'),'id':'local'})
        source=store.put_data_uri(producer[0],data_uri('audio/wav',b'original-media'),media_id='source')
        store.localize_media_tree=forbidden;store.localize_media_tree_async=forbidden
        imported=await call_native(scopes.import_uris_async,native().NativeCompletionPort,
            request=key,uris=[str(source),str(source)])
        assert len(imported)==2,imported
        assert all(isinstance(uri,str) and uri.startswith('omniflow-media://v2/') for uri in imported)
        # Repeated content imports retain separate target MM bindings; their
        # wire URIs describe those bindings, rather than content equality.
        original=MediaBlobRef.from_uri(str(source))
        references=[MediaBlobRef.from_uri(uri) for uri in imported]
        assert all(ref.content_identity==original.content_identity and ref.byte_length==len(b'original-media')
            and ref.source['request']==client.resolve_request('target','target-session') for ref in references),references
        assert scopes.count==1
        store.release_scope(producer.pop())
        client.end_request_named('source','source-session')
        for uri in imported:
            value=await store.materialize_encoder_payload_async({'url':uri,'id':'source'},
                request='target',session_id='target-session')
            assert value==b'original-media',value
        assert await store.materialize_encoder_payload_async(local,request='target',session_id='target-session')==b'local'
        assert store.used_bytes>0
        await call_native(scopes.release_async,native().NativeCompletionPort,dispatcher=binding.port,request=key)
        await call_native(scopes.release_async,native().NativeCompletionPort,dispatcher=binding.port,request=key)
        assert scopes.count==0 and store.used_bytes==0
    finally:
        await call_native(scopes.close_async,native().NativeCompletionPort,dispatcher=binding.port)
        await binding.close()
with harness.fixture(configure=configuration) as (client,_):
    resource=adapter(client);store=Store(memory_manager=resource,capacity_bytes=8192)
    source_request=client.begin_request('source','source-session')
    client.begin_request('target','target-session');producer=[store.new_scope_id(source_request)]
    scopes=native().RoleMediaScopes(store)
    try:asyncio.run(asyncio.wait_for(scenario(client,store,scopes,producer),15))
    finally:
        if producer:
            store.release_scope(producer.pop());client.end_request_named('source','source-session')
        store.close();resource.close_resources();client.end_request_named('target','target-session')
''')


def test_partial_native_role_import_failure_retains_and_releases_actual_imported_grants():
    run_python(BLOCK_OLD + SETUP + r'''
async def scenario(client,store,scopes,producer):
    key=native().RequestKey('target-session','target')
    binding=CallbackDispatcher(asyncio.get_running_loop(),native().NativeDispatchPort,native().NativeCompletionPort)
    try:
        source=store.put_data_uri(producer[0],data_uri('image/png',b'partial-grant'),media_id='source')
        store.localize_media_tree=forbidden;store.localize_media_tree_async=forbidden
        try:
            await call_native(scopes.import_uris_async,native().NativeCompletionPort,request=key,
                uris=[str(source)]*64+['omniflow-media://v2/invalid-next-batch'])
        except (RuntimeError,ValueError):pass
        else:raise AssertionError('malformed second batch was accepted')
        assert scopes.count==1
        store.release_scope(producer.pop())
        client.end_request_named('source','source-session')
        # The successful first batch belongs to the original Role ledger even
        # though no completed URI list was returned to the failed observer.
        assert store.used_bytes>0
        await call_native(scopes.release_async,native().NativeCompletionPort,dispatcher=binding.port,request=key)
        assert scopes.count==0 and store.used_bytes==0
    finally:
        await call_native(scopes.close_async,native().NativeCompletionPort,dispatcher=binding.port)
        await binding.close()
with harness.fixture(configure=configuration) as (client,_):
    resource=adapter(client);store=Store(memory_manager=resource,capacity_bytes=8192)
    source_request=client.begin_request('source','source-session')
    client.begin_request('target','target-session');producer=[store.new_scope_id(source_request)]
    scopes=native().RoleMediaScopes(store)
    try:asyncio.run(asyncio.wait_for(scenario(client,store,scopes,producer),15))
    finally:
        if producer:
            store.release_scope(producer.pop());client.end_request_named('source','source-session')
        store.close();resource.close_resources();client.end_request_named('target','target-session')
''')
