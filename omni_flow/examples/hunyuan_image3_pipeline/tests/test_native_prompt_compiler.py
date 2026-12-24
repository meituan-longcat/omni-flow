from tokenizers import Tokenizer,models,pre_tokenizers,AddedToken
from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import HunyuanImage3TokenizerFast,ImageInfo
def tokenizer():
    chars=sorted(pre_tokenizers.ByteLevel.alphabet());t=Tokenizer(models.BPE({c:i for i,c in enumerate(chars)},[]));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    special=['<|startoftext|>','<|endoftext|>','<pad>','<boi>','<eoi>','<img>','<cfg>','<timestep>','<guidance>','<timestep_r>','<joint_img_sep>','<answer>','</answer>','<think>','</think>','<recaption>','</recaption>']+[f'<img_size_{n}>' for n in (512,768,1024)]+[f'<img_ratio_{i}>' for i in range(37)]
    t.add_special_tokens([AddedToken(s,special=True) for s in special]);tk=HunyuanImage3TokenizerFast(tokenizer_object=t,bos_token='<|startoftext|>',eos_token='<|endoftext|>',pad_token='<pad>')
    return tk

import pytest
from types import SimpleNamespace
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import hunyuan_image3_chat as chat


@pytest.mark.parametrize('mode',['gen_image','think_recaption','understand'])
@pytest.mark.parametrize('kind',['vae_vit','vae','vit'])
@pytest.mark.parametrize('cfg',[1,2,3])
@pytest.mark.parametrize('with_image',[False,True])
def test_native_rows_and_image_spans_match_original_hf(mode,kind,cfg,with_image,monkeypatch):
    tk=tokenizer()
    metadata=[{'vae_token_h':2,'vae_token_w':3,'vit_token_count':4,
               'image_h':32,'image_w':48,'base_size':1024,'ratio_index':0}] if with_image else []
    monkeypatch.setattr(chat,'build_cond_images_meta_from_messages',lambda *a,**k:(['image'] if with_image else [],metadata))
    gen=ImageInfo(image_type='gen_image',token_height=2,token_width=3,image_height=32,image_width=48,
                  base_size=1024,ratio_index=0,add_guidance_token=False,add_timestep_r_token=False)
    ip=SimpleNamespace(cond_image_type=kind,cond_token_attn_type='joint_full',
        gen_vae_reso_group=SimpleNamespace(base_size=1024),build_gen_image_info=lambda *a,**k:gen)
    messages=[{'role':'user','content':'海洋 scene'}]
    stubs=[chat.build_cond_image_stub(**{k:v for k,v in m.items() if k not in ('vit_token_count',)},
        vit_token_count=m['vit_token_count'],cond_image_type=kind,
        add_cond_timestep_token=True) for m in metadata]
    # build_cond_image_stub expects vae_token_h/w and image_h/w, exactly as metadata.
    options=dict(batch_prompt=['海洋 scene'],batch_system_prompt=['system'],max_length=None,
        sequence_template='instruct',image_base_size=1024,cfg_factor=cfg)
    if stubs:options['batch_cond_images']=[stubs]
    if mode=='gen_image':
        cot='<think>reason</think><recaption>海洋</recaption>'
        reference=tk.apply_chat_template(**options,mode='gen_image',bot_task='image',batch_gen_image_info=[gen],batch_cot_text=[cot])['output']
        rows,_,_,segments=chat.tokenize_for_gen_image(tokenizer=tk,image_processor=ip,messages=messages,
            height=32,width=48,cfg_factor=cfg,system_prompt='system',cot_text=cot)
    else:
        bot='auto' if mode=='understand' else 'think'
        reference=tk.apply_chat_template(**options,mode='gen_text',bot_task=bot,
            batch_gen_image_info=[None],add_assistant_prefix=True)['output']
        rows,_,segments=chat.tokenize_for_cot_ar(tokenizer=tk,image_processor=ip,messages=messages,
            bot_task=bot,cfg_factor=cfg,system_prompt='system',emit_joint_segment=True,
            add_cond_timestep_token=True)
    assert rows==reference.tokens.tolist()
    if with_image:
        def spans(attr):return [(s.start,s.stop) for s in getattr(reference,attr)[0]]
        vae=spans('vae_image_slices');vit=spans('vit_image_slices')
        if kind=='vae_vit':
            assert segments[0]['kind']=='cond_joint_image'
            assert (segments[0]['vae_start'],segments[0]['vae_end'])==vae[0]
            assert (segments[0]['vit_start'],segments[0]['vit_end'])==vit[0]
        else:
            assert (segments[0]['start'],segments[0]['end'])==(vae if kind=='vae' else vit)[0]
    if mode=='gen_image':
        generated=reference.gen_image_slices[0][0]
        assert (segments[-1]['start'],segments[-1]['end'])==(generated.start,generated.stop)


@pytest.mark.parametrize('kind',['vae_vit','vit'])
def test_multiple_assistant_images_keep_source_identity(kind,monkeypatch):
    tk=tokenizer()
    metadata=[{'vae_token_h':2,'vae_token_w':3,'vit_token_count':4,
               'image_h':32,'image_w':48,'base_size':1024,'ratio_index':0} for _ in range(2)]
    monkeypatch.setattr(chat,'build_cond_images_meta_from_messages',lambda *a,**k:(['first','second'],metadata))
    ip=SimpleNamespace(cond_image_type=kind)
    stubs=[chat.build_cond_image_stub(**m,cond_image_type=kind) for m in metadata]
    messages=[{'role':'assistant','type':stub.section_type,'content':stub.i} for stub in stubs]
    messages.append({'role':'user','type':'text','content':'describe'})
    reference=tk.apply_chat_template(batch_message_list=[messages],mode='gen_text',bot_task='auto',
        add_assistant_prefix=True,image_base_size=1024,sequence_template='instruct',cfg_factor=2)['output']
    rows,_,segments=chat.tokenize_for_cot_ar(tokenizer=tk,image_processor=ip,
        messages=[{'role':'user','content':'describe'}],bot_task='auto',cfg_factor=2,
        cond_as_assistant_turn=True,emit_joint_segment=True)
    assert rows==reference.tokens.tolist()
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3LlmBackendRequestHooks
    attached=HunyuanImage3LlmBackendRequestHooks._segments_with_url_payloads(segments,['first','second'])
    assert [s['payload'] for s in attached]==['first','second']


def test_entry_exports_compiler_assets_at_startup_and_never_calls_hf_template(tmp_path,monkeypatch):
    import json
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3RequestParser
    source=tokenizer()
    source.save_pretrained(tmp_path)
    (tmp_path/'config.json').write_text(json.dumps({'image_base_size':1024,
        'vae_downsample_factor':[16,16],'cond_token_attn_type':'joint_full'}))
    monkeypatch.delenv('OMNI_FLOW_HUNYUAN_IMAGE3_GENERATION_BASE_SIZE',raising=False)
    parser=HunyuanImage3RequestParser(SimpleNamespace(),{'backend_params':{'model_path':str(tmp_path)}})
    tk,ip=parser._ensure_hunyuan_chat_helpers()
    assert tk._omni_native_prompt_compiler is not None
    def forbidden(*a,**k):raise AssertionError('Python HF structured template executed')
    monkeypatch.setattr(tk,'apply_chat_template',forbidden)
    rows,_,_,segments=chat.tokenize_for_gen_image(tokenizer=tk,image_processor=ip,
        messages=[{'role':'user','content':'scene'}],height=1024,width=1024)
    assert rows[0] and segments[-1]['kind']=='gen_trailing'


def test_hunyuan_tokenizer_from_pretrained_preserves_bpe_merges_and_pretokenizer(tmp_path):
    import json
    from tokenizers import decoders
    chars = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(chars)}
    merges = [('A', 's'), ('As', 's'), ('Ass', 'i'), ('Assi', 's'), ('Assis', 't'), ('Assist', 'a'), ('Assista', 'n'), ('Assistan', 't')]
    for left, right in merges:
        vocab[left + right] = len(vocab)
    tok = Tokenizer(models.BPE(vocab, merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, use_regex=False)
    special = ['<|startoftext|>', '<|endoftext|>', '<pad>', '<boi>', '<eoi>', '<img>', '<cfg>', '<timestep>', '<joint_img_sep>'] + [f'<img_size_{n}>' for n in (512, 768, 1024)] + [f'<img_ratio_{i}>' for i in range(37)]
    tok.add_special_tokens([AddedToken(s, special=True) for s in special])
    source = HunyuanImage3TokenizerFast(
        tokenizer_object=tok,
        bos_token='<|startoftext|>',
        eos_token='<|endoftext|>',
        pad_token='<pad>',
    )
    source.save_pretrained(tmp_path)
    reloaded = HunyuanImage3TokenizerFast.from_pretrained(str(tmp_path), sequence_template='instruct')
    expected_ids = tok.encode('Assistant: Assistant', add_special_tokens=False).ids
    assert reloaded.encode('Assistant: Assistant', add_special_tokens=False) == expected_ids
    assets = chat.native_prompt_compiler_assets(reloaded)
    exported = json.loads(assets['tokenizer_json'])
    assert len(exported['model']['merges']) == len(merges)
    assert exported['pre_tokenizer'] is not None
    assert exported['decoder'] is not None
    assert Tokenizer.from_str(assets['tokenizer_json']).encode('Assistant: Assistant', add_special_tokens=False).ids == expected_ids
