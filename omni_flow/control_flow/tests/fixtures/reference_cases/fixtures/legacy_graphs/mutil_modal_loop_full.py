'''
默认graph只顺序激活其中一种generate接口，不会并发出发多个下游，激活是随机的，每个generate会被激活多次
entry.process->llm_prefill.generate->llm_decode.generate->diffusion.generate->llm_decode.generate->finish 这种情况
同时每次generate 都会输出几个step 的token才会转接为下游，大致流程如上，激活顺序不一定，激活链路长度不一定，但每次max_new_token回变短，最终一定会finiash，
按照上述规则继续测试
'''
from omni_flow.control_flow.graph.graph_define import (
    Role, Graph,
    Placeholder,
    GlobalParameters,
    BatchingStrategy,
    SessionLoadBalance,
)

history_info = GlobalParameters(name="history_info")
kv_cache = GlobalParameters(name="kv_cache")

llm_decode = Role(launch_order=0)    # 第一阶段：先启动，无需等待其他角色
llm_prefill = Role(launch_order=0)
diffusion = Role(launch_order=0)
encoder1 = Role(launch_order=0)
encoder2 = Role(launch_order=0)
decoder1 = Role(launch_order=0)
decoder2 = Role(launch_order=0)
entry = Role(launch_order=1)  # 第二阶段：等 llm 就绪后再对外服务

input_text = Placeholder()

to_encoder1, to_encoder2, prefix_len, max_new_tokens = entry.preprocess(
    inputs=[input_text],
    global_parameters=[history_info],
)
to_prefill, to_decode, extend_len1 = encoder1.encode(
    inputs=[to_encoder1],
)
to_diffusion, extend_len2 = encoder2.encode(
    inputs=[to_encoder2],
)

llm_prefill_to_decode, llm_prefill_extend_len, llm_prefill_prefix_len, llm_prefill_max_new_tokens = Placeholder(), Placeholder(), Placeholder(), Placeholder()
diffusion_to_decode, diffusion_extend_len, diffusion_prefix_len, diffusion_max_new_tokens = Placeholder(), Placeholder(), Placeholder(), Placeholder()

llm_decode_to_prefill, llm_decode_to_diffusion, llm_decode_extend_len, llm_decode_prefix_len, llm_decode_max_new_tokens, llm_decode_finish, llm_decode_output_tokens, llm_decode_step = llm_decode.generate(
    inputs_or=[
        [to_decode, extend_len1, prefix_len, max_new_tokens],
        [llm_prefill_to_decode, llm_prefill_extend_len, llm_prefill_prefix_len, llm_prefill_max_new_tokens],
        [diffusion_to_decode, diffusion_extend_len, diffusion_prefix_len, diffusion_max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache], 
    load_balance=SessionLoadBalance(),
)
diffusion_to_prefill = Placeholder()
llm_prefill_to_decode, llm_prefill_to_diffusion, llm_prefill_extend_len, llm_prefill_prefix_len, llm_prefill_max_new_tokens, llm_prefill_finish, llm_prefill_output_tokens, llm_prefill_step = llm_prefill.generate(
    config={"as_llm_prefill": True},
    inputs_or=[
        [to_prefill, extend_len1, prefix_len, max_new_tokens],
        [llm_decode_to_prefill, llm_decode_extend_len, llm_decode_prefix_len, llm_decode_max_new_tokens],
        [diffusion_to_prefill, diffusion_extend_len, diffusion_prefix_len, diffusion_max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache], 
    load_balance=SessionLoadBalance(),
)

diffusion_to_prefill, diffusion_to_decode, diffusion_extend_len, diffusion_prefix_len, diffusion_max_new_tokens, diffusion_finish, diffusion_output_tokens, diffusion_step = diffusion.generate(
    inputs_or=[
        [to_diffusion, extend_len2, prefix_len, max_new_tokens],
        [llm_prefill_to_diffusion, llm_prefill_extend_len, llm_prefill_prefix_len, llm_prefill_max_new_tokens],
        [llm_decode_to_diffusion, llm_decode_extend_len, llm_decode_prefix_len, llm_decode_max_new_tokens],
    ],
    global_parameters=[history_info, kv_cache], 
    load_balance=SessionLoadBalance(),
)

llm_output = decoder1.decode(
    inputs_or=[[llm_decode_output_tokens], [llm_prefill_output_tokens]],
)

diffusion_output = decoder2.decode(
    inputs_or=[[diffusion_output_tokens]],
)

entry._graph_call(
    name="send_request",
    inputs=[input_text],
    wait_outputs_or=[
        [llm_output, llm_decode_step],
        [llm_output, llm_prefill_step],
        [diffusion_output, diffusion_step],
    ],
    finish_flags_or=[
        [llm_decode_finish, llm_decode_step],
        [llm_prefill_finish, llm_prefill_step],
        [diffusion_finish, diffusion_step],
    ],
)


graph = Graph(
    roles=[
        entry,
        encoder1,
        encoder2,
        decoder1,
        decoder2,
        llm_decode,
        llm_prefill,
        diffusion,
    ],
    global_parameters=[
        history_info,
        kv_cache,
    ],
)
