"""Actual SDK object/float boundary parity, independent from the old backend."""
import textwrap
from test_python_roles import BLOCK_OLD, run_python


def test_nonfinite_timeline_values_and_live_stat_digest_aliases():
    run_python(BLOCK_OLD + textwrap.dedent(r"""
        import math, os
        os.environ['OMNI_FLOW_TIMELINE'] = '1'
        from omni_flow.control_flow.sdk.timeline import TDigest, RunningStat
        from omni_flow.control_flow.sdk.timeline import TimelineRecorder
        from omni_flow.control_flow.sdk.timeline import SpanKey
        from omni_flow.control_flow.sdk import timeline as config
        assert config.apply()
        stat=RunningStat(); stat.add(1e308); stat.add(1e308)
        restored=RunningStat.from_dict(stat.to_dict())
        assert math.isinf(restored.total) and restored.count == 2
        digest=TDigest(); a=RunningStat(digest=digest); b=RunningStat(digest=digest)
        assert a.digest is digest and b.digest is digest
        a.add(7)
        assert b.pct(.5) == 7 and a.digest.quantile(.5) == 7
        a.digest=TDigest(); a.digest.add(13)
        assert a.pct(.5) == 13 and digest.quantile(.5) == 7
        clone=RunningStat.from_dict(a.to_dict()); clone.digest.add(19)
        assert clone.digest is clone.digest and a.pct(.5) == 13
        assert RunningStat(vmin=7).vmin == 7
        recorder=TimelineRecorder('worker')
        key=SpanKey('gc','worker','node','activation','', 'session')
        marker={'__omni_flow_timeline_float__':'inf'}
        escaped={'__omni_flow_timeline_plain_object__':[['a', 'b']]}
        recorder.record(key,'_start',attrs={'plain':marker,'escape':escaped},ts=float('inf'))
        event=recorder.active_spans()[key].events[0]
        assert math.isinf(event.ts)
        assert event.attrs['plain'] == marker and event.attrs['escape'] == escaped
        recorder.record_value(key,'value',float('nan'))
        assert math.isnan(recorder.active_spans()[key].values[0][1])
        recorder.close_span(key)
    """))


def test_timeline_values_keep_native_handles_and_mutable_business_views():
    run_python(BLOCK_OLD + textwrap.dedent(r"""
        import math
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey, TDigest, RunningStat, StatSnapshot
        from omni_flow.control_flow.sdk.timeline import Aggregator, WindowedStat, RequestTraceRecorder, TimelineRecorder
        from omni_flow.control_flow.sdk.timeline import GlobalReport, render_local
        from omni_flow.control_flow.sdk import timeline as config
        assert RunningStat is native().NativeRunningStat
        assert Span is native().NativeSpan
        assert Aggregator is native().NativeAggregator
        key = SpanKey.for_request(RequestKey('s', 'g'), 'worker', 'worker.forward', 'a')
        assert key == SpanKey(**key._asdict())
        assert {key: 1}[SpanKey(**key._asdict())] == 1
        assert key.request_key == RequestKey('s', 'g')
        attrs = {'literal': {'__omni_flow_timeline_float__': 'inf'}}
        event = Event('_start', 1.0, 0, attrs)
        attrs['mutable'] = 1
        span = Span(key, events=[event])
        span.events.append(Event('_end', 3.0, 1))
        span.values.append(('tokens', 7.0))
        span.closed = True
        assert span.total_dt() == 2.0
        assert span.intervals() == [('_start', '_end', 2.0)]
        restored = Span.from_dict(span.to_dict())
        assert restored.events[0].attrs == attrs
        assert restored.values == [('tokens', 7.0)] and restored.closed
        agg = Aggregator(windows=())
        agg.submit(span)
        agg.flush()
        snapshot = agg.snapshot()
        assert type(snapshot) is native().NativeStatSnapshot
        stat = snapshot.data['forward/start→end']['cum']
        assert type(stat) is native().NativeRunningStat
        stat.add(4.0)
        assert snapshot.data['forward/start→end']['cum'] is stat
        assert stat.count == 2 and snapshot.to_dict()['forward/start→end']['cum']['count'] == 2
        report = GlobalReport()
        report.merge_role('worker', snapshot)
        stat.add(9.0)
        assert report.snapshot_for('worker').data['forward/start→end']['cum'].count == 2
        assert report.roles == ['worker'] and 'worker' in report.to_dict()
        assert 'worker' in render_local(snapshot, role='worker')
        window = WindowedStat()
        window.add(2.0, 10.0)
        assert type(window.window(60, 10.0)) is native().NativeRunningStat
        trace = RequestTraceRecorder('worker')
        trace.enable('trace', 'g', session_id='s')
        trace.capture(span)
        assert trace.request_for('trace') == ('s', 'g')
        assert trace.dump('trace')['spans'][0]['values'] == [('tokens', 7.0)]
        assert RunningStat().percentiles().keys() == {0.1, 0.5, 0.9, 0.99}
        config.set_enabled(True)
        recorder = TimelineRecorder('worker')
        try:
            recorder.record(key, '_start', ts=1.0)
            assert type(recorder.active_spans()[key]) is native().NativeSpan
            recorder.record(key, '_end', ts=3.0)
            recorder.close_span(key)
            assert type(recorder.snapshot()) is native().NativeStatSnapshot
        finally:
            recorder.stop()
            config.set_enabled(False)
            agg.stop()
    """))


def test_native_timeline_business_container_cycles_are_collected():
    run_python(BLOCK_OLD + '''
import gc, weakref
from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey
attrs = {}
event = Event('business',1.0,1,attrs)
attrs['event'] = event
assert gc.is_tracked(event)
ref = weakref.ref(event)
del event, attrs
gc.collect()
assert ref() is None
key = SpanKey('gc','role','node','activation','','session')
span = Span(key)
span.values.append(span)
span.events.append(Event('business',1.0,1,{'span':span}))
assert gc.is_tracked(span)
ref = weakref.ref(span)
del span
gc.collect()
assert ref() is None
# Collection of an unreachable cycle must not clear an externally owned list.
values = []
span = Span(key,values=values)
values.append(span)
ref = weakref.ref(span)
del span
gc.collect()
assert ref() is values[0]
values.clear()
gc.collect()
assert ref() is None
''')


def test_timeline_sdk_fanout_uses_shared_async_bridge_and_preserves_targets():
    run_python(BLOCK_OLD + '''
import asyncio, threading
from types import SimpleNamespace
from unittest.mock import patch
from omni_flow.control_flow.sdk.timeline_collector import _native_broadcast
class Registry:
    def get_all_roles(self):
        assert threading.current_thread() is not threading.main_thread()
        return {'worker':{str(i):SimpleNamespace(ip='127.0.0.1',port=i,ipc_path='') for i in range(64)}}
class Server:
    active=0
    maximum=0
    async def send_request(self, **kwargs):
        assert threading.current_thread() is threading.main_thread()
        self.active+=1
        self.maximum=max(self.maximum,self.active)
        try:
            await asyncio.sleep(.002)
            if kwargs['port']==7: raise ValueError('injected target error')
            return {'success':True,'number':kwargs['port']}
        finally: self.active-=1
async def main():
    server=Server()
    with patch('asyncio.to_thread',side_effect=AssertionError('unexpected Python IO executor')):
        values=await _native_broadcast(server,Registry(),'/test',{},1,True,False)
    assert server.maximum==32 and server.active==0
    assert len(values)==64
    for index,(role,value) in enumerate(values):
        assert role=='worker' and value['instance_id']==f'127.0.0.1:{index}'
        if index==7: assert not value['success'] and 'injected target error' in value['error']
        else: assert value['success'] and value['number']==index
asyncio.run(main())
''')


def test_profiler_async_control_keeps_native_owner_without_python_executor():
    run_python(BLOCK_OLD + '''
import asyncio
from unittest.mock import patch
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import call_native
async def main():
    profiler=native().NativeProcessProfiler()
    with patch('asyncio.to_thread',side_effect=AssertionError('unexpected Python executor')):
        result=await call_native(profiler.control_async,native().NativeCompletionPort,body={'action':'status'},role='test')
        assert result['success'] and not result['running'] and not profiler.worker_started
        results=await asyncio.gather(*(call_native(profiler.control_async,native().NativeCompletionPort,
            body={'action':'status'},role='test') for _ in range(32)))
        assert all(value['success'] and not value['running'] for value in results)
    profiler.close()
asyncio.run(main())
''')


def test_frame_preparation_metrics_pair_stream_ordinals():
    run_python(BLOCK_OLD + r'''
from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey
key=SpanKey('g','worker','worker.forward','a')
def event(tag,ts,index):return Event(tag,ts,0,{'yield_idx':index})
span=Span(key,events=[event('_yield',1,0),event('_yield',2,1),
    event('_frame_prepared',3,1),event('_send_begin',4,1),event('_send_done',5,1),
    event('_frame_prepared',6,0),event('_send_begin',7,0),event('_send_done',8,0)])
metrics=span.metric_intervals()
assert [v for k,v in metrics if k=='frame_prepare']==[5.,1.],metrics
assert [v for k,v in metrics if k=='frame_ready_to_send']==[1.,1.],metrics
assert [v for k,v in metrics if k=='downstream_dispatch_wait']==[1.,1.],metrics
assert not any('frame_prepared→' in k or '→frame_prepared' in k for k,v in metrics),metrics
''')


def test_frame_prepare_substages_do_not_change_lifecycle_metrics():
    run_python(BLOCK_OLD + r'''
from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey
key=SpanKey('g','worker','worker.forward','a')
span=Span(key,events=[Event('_iface_begin',1.,0,None),
    Event('_prepare_state_wait',2.,1,{'yield_idx':0}),
    Event('_prepare_route_begin',3.,2,{'yield_idx':0,'route_idx':0}),
    Event('_prepare_route_done',4.,3,{'yield_idx':0,'route_idx':0}),
    Event('_iface_end',5.,4,None)])
metrics=span.metric_intervals()
assert ('iface_begin→iface_end',4.) in metrics,metrics
assert not any('prepare_' in name for name,_ in metrics),metrics
''')


def test_route_checkpoints_do_not_change_lifecycle_metrics():
    run_python(BLOCK_OLD + r'''
from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey
span=Span(SpanKey('g','r','node','a'),events=[Event('_iface_begin',1.,0,None),
    Event('_route_begin',2.,1,{'call_id':1}),
    Event('_route_candidates_ready',3.,2,{'call_id':1}),
    Event('_route_end',4.,3,{'call_id':1}),
    Event('_iface_end',5.,4,None)])
assert span.metric_intervals()==[('iface_begin→iface_end',4.)],span.metric_intervals()
''')
