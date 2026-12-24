"""Exercise the production size selection and auto-DiT ratio bridge."""
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
    MiniImageProcessor, resolve_image_size_from_ratio_token,
)


def processor():
    instance=MiniImageProcessor.__new__(MiniImageProcessor)
    instance._native_gen_resolution=native().RustImplementation('hunyuan.resolution',
        {'table':[[512,1024],[1024,1024],[1024,512]],'factors':[16,16]})
    instance.gen_vae_reso_group=SimpleNamespace(base_size=1024)
    instance.vae_info=SimpleNamespace(h_factor=16,w_factor=16)
    instance._ImageInfo=lambda **values:SimpleNamespace(**values)
    return instance


def test_generation_uses_native_first_argmin_and_token_grid():
    info=processor().build_gen_image_info((768,1024))
    assert (info.image_height,info.image_width)==(512,1024)
    assert (info.token_height,info.token_width)==(32,64)
    assert info.ratio_index==0 and info.base_size==1024


def test_auto_dit_uses_native_noncontiguous_ratio_table():
    tokenizer=SimpleNamespace(get_all_ratio_token_ids=lambda:[7,500,9,1000])
    instance=processor()
    assert resolve_image_size_from_ratio_token(tokenizer,instance,9)==(1024,512)
    assert resolve_image_size_from_ratio_token(tokenizer,instance,500)==(1024,1024)
    assert resolve_image_size_from_ratio_token(tokenizer,instance,1000) is None
    assert resolve_image_size_from_ratio_token(tokenizer,instance,8) is None


def test_conditioning_uses_its_own_resolution_table(monkeypatch):
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import hunyuan_image3_chat as chat
    instance=processor()
    instance.vae_reso_group=SimpleNamespace(base_size=1024)
    instance._native_cond_resolution=native().RustImplementation('hunyuan.resolution',
        {'table':[[1024,1024]],'factors':[16,16]})
    monkeypatch.setattr(chat,'peek_image_size',lambda source:(643,654))
    _,metadata=chat.build_cond_images_meta_from_messages(
        [{'role':'user','content':[{'type':'image_url','image_url':{'url':'fixture'}}]}],
        512,512,image_processor=instance)
    assert metadata[0]['vae_token_h']==64 and metadata[0]['vae_token_w']==64
    assert metadata[0]['base_size']==1024
