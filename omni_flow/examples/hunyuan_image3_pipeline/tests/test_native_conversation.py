"""Native conversation content is distinct from graph/MM resource history."""
import asyncio
import json

import pytest
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform


def history():
    return native().RustImplementation('hunyuan.history')


def user(text):
    return {'role':'user','content':text}


async def read(owner,session='s'):
    return (await transform(owner,{'op':'read','session_id':session}))['messages']


async def commit(owner,text,session='s',**kwargs):
    return await transform(owner,{'op':'commit','session_id':session,'messages':[user(text)],'text':text,**kwargs})


def test_snapshot_and_prepare_are_isolated_and_do_not_commit():
    async def run():
        owner=history()
        prepared=await transform(owner,{'op':'prepare','session_id':'s','messages':[user('first')]})
        assert prepared['messages']==[user('first')] and await read(owner)==[]
        await commit(owner,'first')
        snapshot=await read(owner)
        snapshot[0]['content']='mutated'
        assert (await read(owner))[0]['content']=='first'
        prepared=await transform(owner,{'op':'prepare','session_id':'s','messages':[user('next')]})
        assert len(prepared['messages'])==3 and len(await read(owner))==2
        assert await read(owner,'other')==[] and await read(history())==[]
    asyncio.run(run())


def test_concurrent_commits_and_snapshots_never_split_turns():
    async def run():
        owner=history()
        async def reader():
            for _ in range(30):
                rows=await read(owner)
                assert len(rows)%2==0
                for start in range(0,len(rows),2):
                    assert rows[start]['content']==rows[start+1]['content'][0]['text']
        await asyncio.gather(reader(),*(commit(owner,str(index)) for index in range(40)))
        rows=await read(owner)
        assert len(rows)==80
        assert {row['content'] for row in rows[::2]}=={str(index) for index in range(40)}
    asyncio.run(run())


@pytest.mark.parametrize('invalid',[
    {'messages':[user('valid'),7]}, {'media':{'type':'wrong'},'image_path':'a.png'},
    {'image_path':1}, {'text':{}}, {'messages':'wrong'},
])
def test_rejected_commit_does_not_publish_partial_turn(invalid):
    async def run():
        owner=history();await commit(owner,'first')
        before=await read(owner)
        with pytest.raises(ValueError):
            await transform(owner,{'op':'commit','session_id':'s','messages':[user('next')],'text':'next',**invalid})
        assert await read(owner)==before
    asyncio.run(run())


def test_image_history_preserves_next_turn_media_schema():
    async def run():
        owner=history()
        media={'type':'image_url','image_url':{'url':'data:image/png;base64,aW1hZ2U='}}
        await commit(owner,'draw',image_path='image.png',media=media)
        assert (await read(owner))[1]=={'role':'assistant','content':[
            media,{'type':'text','text':'[generated image @ image.png]'}]}
    asyncio.run(run())


# Real HTTP failure/history behavior is covered by test_hunyuan_native_http.py.
