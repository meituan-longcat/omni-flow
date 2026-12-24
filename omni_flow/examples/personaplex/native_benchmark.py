"""PersonaPlex business input/output adapter; all duplex IO runs in Rust."""
import base64
import json
import os
import uuid
from pathlib import Path
import numpy as np
from . import request as client
from omni_flow.ci.benchmark.native_client_contract import Prepared
from omni_flow.ci.benchmark.native_command import input_cases
from omni_flow.utils.client.batch import TIMING_IDENTITY
from omni_flow.ci.benchmark.audio_timing import AudioChunkTiming


def prepare(options, requests, warmup, *, directory):
    directory.mkdir(parents=True, exist_ok=True)
    specs, cases = {'requests':[], 'warmup':[]}, []
    for request_id, path, argv in input_cases(options, requests, warmup, directory):
        phase, index = request_id.rsplit('-',1)
        env = {k:v.replace('{request_dir}',str(path)).replace('{request_id}',index).replace('{phase}',phase)
               for k,v in options.get('configured_environment', {}).items()}
        def value(key, default):
            return env.get(key, os.environ.get(key, default))
        args = client.parse_args(['--url',value('URL',f"ws://127.0.0.1:{os.environ.get('OMNI_FLOW_ENTRY_PORT','8181')}/v1/realtime"),
            '--input',value('INPUT_WAV',''), '--output',value('OUTPUT_WAV','personaplex_reply.wav'),
            '--persona',value('PERSONA','You are a helpful, natural spoken-dialogue assistant.'),
            '--voice',value('VOICE','NATF2.pt'), '--tail-seconds',value('TAIL_SECONDS','5'), *argv], request_id=index)
        pcm=client.load_input(args.input.expanduser().resolve(),input_format=args.input_format,strict_sample_rate=args.strict_sample_rate)
        if args.tail_seconds:
            pcm=np.concatenate([pcm,np.zeros(round(args.tail_seconds*client.SAMPLE_RATE),dtype=np.float32)])
        sid=args.session_id or f'benchmark-{uuid.uuid4().hex}'
        name=f'{request_id}.frames.jsonl'
        with (directory/name).open('w') as stream:
            for offset in range(0,pcm.size,client.FRAME_SAMPLES):
                frame=np.ascontiguousarray(pcm[offset:offset+client.FRAME_SAMPLES],dtype='<f4')
                stream.write(json.dumps(dict(type='input_audio_buffer.append',format='pcm_f32le',sample_rate=client.SAMPLE_RATE,
                    audio=base64.b64encode(frame.tobytes()).decode()))+'\n')
        specs[phase].append(dict(id=request_id,url=client.websocket_url(args.url,session_id=sid,generation_id=args.generation_id or sid),
            hello=dict(type='session.created',sample_rate=client.SAMPLE_RATE,frame_samples=client.FRAME_SAMPLES),
            flow=dict(kind='credit_stream',update=dict(type='session.update',persona=args.persona,voice=args.voice),
                      frames_file=name,commit=dict(type='input_audio_buffer.commit'),
                      period_s=client.FRAME_SAMPLES/client.SAMPLE_RATE if args.pace else 0.,
                      post_terminal_grace_s=args.post_flush_grace,require_text=args.require_text)))
        cases.append((args,int(pcm.size)))
    # Native lanes are session-plan indices: warmup then measured.
    def evaluate(row,path):
        from omni_flow.ci.benchmark.native_benchmark import rebase_artifact_path
        args,input_samples=cases[row['lane']]
        output_path = rebase_artifact_path(args.output, directory, row, path)
        result_json_path = rebase_artifact_path(args.result_json, directory, row, path) if args.result_json else None
        timing=dict(request_started=row['start_ns']/1e9,request_finished=row['drained_ns']/1e9,
                    frames_done=0,generated_frames_done=0,output_audio_frames=0,output_audio_samples=0,text_length_chars=0,
                    frames_sent=int(row.get('protocol_metadata',{}).get('native-input-frames',0)))
        tracker=AudioChunkTiming()
        timing['_audio_timing']=tracker
        audio_parts,text_parts=[],[]
        for event in row['events']:
            value=json.loads(base64.b64decode(event['data_base64']))
            observed=event['observed_ns']/1e9
            kind=value['type']
            if kind=='response.audio.delta':
                audio=client.decode_audio_event(value)
                if audio.size:
                    audio_parts.append(audio)
                    timing.setdefault('first_audio',observed)
                    timing['output_audio_frames']+=1
                    timing['output_audio_samples']+=int(audio.size)
                    tracker.record((event['observed_ns']-row['start_ns'])/1e6,int(audio.size),client.SAMPLE_RATE)
            elif kind=='response.text.delta':
                delta=value['text']
                text_parts.append(delta)
                timing['text_length_chars']+=len(delta)
                if delta: timing.setdefault('first_text',observed)
            elif kind=='response.frame.done':
                timing['frames_done']+=1
                if value['operation']=='frame':
                    timing['generated_frames_done']+=1
                    timing.setdefault('first_generated_frame_done',observed)
                    timing['last_generated_frame_done']=observed
                elif value['operation']=='flush': timing.setdefault('flush_done',observed)
        commit=row.get('protocol_metadata',{}).get('native-commit-ns')
        if commit is not None: timing['committed']=int(commit)/1e9
        text=''.join(text_parts)
        error=row['error']
        if not audio_parts: error=error or 'server produced no output audio'
        if args.require_text and not text.strip(): error=error or 'server produced no output text'
        if not error:
            output_path.parent.mkdir(parents=True,exist_ok=True)
            client.write_wav(output_path,np.concatenate(audio_parts))
            if args.persona_catalog: client.write_prompt_record(output_path,args.persona)
            if args.reference_from_output_text: client.write_reference_record(output_path,text.strip())
            elif args.reference: client.write_reference_record(output_path,args.reference)
        result=client.result_payload(timing,input_samples=input_samples,output_path=output_path,passed=not error,error=error)
        result['metrics']['e2e_ms']=(row['drained_ns']-row['start_ns'])/1e6
        result.update(ok=not error,text=text,timing_identity=TIMING_IDENTITY)
        result['measurement_policy'].update(clock='CLOCK_MONOTONIC/client-host/ns',ttfa_origin='native_first_business_send',e2e_end='native_transport_drained')
        result['audio_timing'].update(clock='CLOCK_MONOTONIC/client-host/ns',origin='native_first_business_send')
        if result_json_path: client.atomic_write_json(result_json_path,result)
        return result
    return Prepared(specs['requests'],specs['warmup'],evaluate,protocol='websocket')
