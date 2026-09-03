"""
sglang_backend_e2e.py —— SglangBackend 端到端冒烟脚本（需真 GPU + 真模型）
=========================================================================

**这不是 pytest 单测**（无 test 函数，是顶层脚本），需要：
  - 真 GPU + 真 sglang Engine
  - MemoryManager 子进程 + Redis
  - 真模型权重（环境变量 ``OMNIFLOW_MODEL_ROOT``）+ ``single.yaml``

无 GPU 的确定性单测见同目录 ``sglang_backend_test.py``（pytest / Fake MM+Engine）。

运行::

    source omni_flow/deploy/create_env.sh
    python3 omni_flow/compute_flow/llm/sglang_backend_e2e.py

测试目的
--------
绕过 omni-flow 的多进程角色框架，直接验证：
  1. SglangBackend（sglang engine）能否正常启动；
  2. 单轮完整 prefill+decode 的 KV cache 管理是否正常；
  3. 多轮（第二轮复用第一轮 KV cache prefix）是否正常。

正式链路对应
-----------
本测试对应 ``deepseek_v2_llm_only/graph.py`` 展示的最简链路：
  - 唯一 role ``llm``，单次 generate 调用完成 prefill + decode。
  - 第一轮：prefix_len=0，extend_len=T，max_new_tokens=M。
  - 第二轮：prefix_len=T+M（第一轮 prefill+decode 产出的总 token 数），
             extend_len=T2，max_new_tokens=M（继续生成）。

架构
----
  主进程:  启动轻量 MemoryManager → 创建 SglangBackend → 发送 generate 请求
"""

import os
import time
import json
import math
import torch
import asyncio
import multiprocessing as mp

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from transformers import AutoTokenizer
from safetensors import safe_open

from omni_flow.utils.config_utils import replace_yaml_with_envs
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.utils.utils import hash_to_int
# RoundInfo persistence has been removed; the test fakes merge_input by
# writing directly into history_info, which matches the production path.


# ---------------------------------------------------------------------------
# 启动轻量 MemoryManager（子进程）
# ---------------------------------------------------------------------------

def _mm_worker(ipc_path_queue: mp.Queue, cpu_gb: float, redis_port: int):
    """MemoryManager 子进程入口。"""
    import os
    # 隐藏所有 GPU，使 MemoryManager 以纯 CPU 模式运行。
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from omni_flow.data_flow.memory_manager import MemoryManager
    os.environ["__OMNI_FLOW_ROLE__"] = "memory_manager"

    mm = MemoryManager(
        cpu_capacity_gb=cpu_gb,
        global_params_cpu_radio=0.0,
        redis_port=redis_port,
    )
    ipc_path_queue.put(mm.http_server.ipc_path)
    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        pass


def flush_redis(redis_port: int = 6379):
    """清空 Redis 中上次运行残留的 session / slot 数据。"""
    try:
        import redis as redis_lib
        r = redis_lib.Redis(host="127.0.0.1", port=redis_port, decode_responses=False)
        r.flushdb()
        print(f"[sglang_e2e] Redis db flushed (port={redis_port})")
    except Exception as e:
        print(f"[sglang_e2e] WARNING: failed to flush Redis: {e}")


def start_memory_manager(cpu_gb: float = 20.0, redis_port: int = 6379) -> tuple:
    """启动 MemoryManager 子进程，返回 (process, ipc_path)。"""
    flush_redis(redis_port)
    ctx = mp.get_context("spawn")
    ipc_path_queue = ctx.Queue()
    p = ctx.Process(
        target=_mm_worker,
        args=(ipc_path_queue, cpu_gb, redis_port),
        daemon=True,
    )
    p.start()
    ipc_path = ipc_path_queue.get(timeout=60)
    print(f"[sglang_e2e] MemoryManager started, IPC path: {ipc_path}")
    time.sleep(2)
    return p, ipc_path


# ---------------------------------------------------------------------------
# 加载 embedding 权重
# ---------------------------------------------------------------------------

def load_embedding_weights(model_path):
    safetensor_files = [f for f in os.listdir(model_path) if f.endswith(".safetensors")]
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensor files found in {model_path}")
    safetensor_file = os.path.join(model_path, safetensor_files[0])
    with safe_open(safetensor_file, framework="pt") as f:
        possible_names = [
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "model.embeddings.word_embeddings.weight",
            "transformer.wte.weight",
        ]
        for name in possible_names:
            if name in f.keys():
                return f.get_tensor(name)
        print(f"Available keys: {list(f.keys())}")
        raise KeyError("Could not find embedding weights")


def generate_input_ids_and_embeds(prompts, tokenizer, embedding_layer):
    all_input_ids = []
    all_input_embeds = []
    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            input_embeds = embedding_layer(input_ids)
        all_input_ids.append(input_ids.squeeze().tolist())
        all_input_embeds.append(input_embeds.squeeze())
    return all_input_ids, all_input_embeds


# ---------------------------------------------------------------------------
# 创建 SglangBackend
# ---------------------------------------------------------------------------

def create_backend():
    yaml_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "single.yaml"
    )
    configs = replace_yaml_with_envs(input_path=yaml_path)
    graph_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../examples/deepseek_v2_llm_only/graph.py"
    )
    backend = SglangBackend(
        name="llm",
        replica_idx=0,
        graph_path=graph_path,
        config=configs,
        discovery_manager_url="",
        device="gpu",
    )
    return backend


# ---------------------------------------------------------------------------
# 执行 generate（async generator 迭代）
# ---------------------------------------------------------------------------

async def run(backend: SglangBackend, mm_client, req_meta: RequestMeta, input_params,
              tokenizer=None, prompt_text: str = ""):
    """迭代 generate 的所有输出，收集并返回解包后的 dict 列表。"""
    results = []
    output_token_ids = []
    async_gen = backend.generate(
        meta=req_meta,
        input_params=input_params,
    )
    async for res in async_gen:
        # res 是 Dict[str, List[AllocationInfo]]，需要 get_real_tensor 解包
        real = mm_client.get_real_tensor(res)
        tok = real.get('output_tokens')
        if tok is not None:
            output_token_ids.extend(tok if isinstance(tok, list) else [tok])
        print(f"  [generate output] step={real.get('step')} "
              f"finish={real.get('finish')} "
              f"output_tokens={tok}")
        results.append(real)
    # 解码并打印生成文本
    if tokenizer is not None and output_token_ids:
        output_text = tokenizer.decode(output_token_ids, skip_special_tokens=True)
        print(f"  [generate text] prompt={prompt_text!r}")
        print(f"  [generate text] output={output_text!r}")
    return results


# ---------------------------------------------------------------------------
# 模拟 merge_input
# ---------------------------------------------------------------------------

def simulate_merge_input(
    backend: SglangBackend,
    mm_client,
    session_id: str,
    req_id: str,
    hash_id: str,
    prefix_len: int,
    input_ids: list,
    input_embs,
    max_new_tokens: int,
    round_id: int = 0,
    page_size: int = 64,
):
    """
    模拟 SglangBackend.merge_input 的行为：
      1. 将 input_ids / embs / hash_ids 追加到 history_info（start_idx=prefix_len）
      2. 生成 paged_hash_ids 并通过 create_output 写入 MM（history_paged_hash_ids）
      3. 返回 new_paged_hash_ids（仅本次新增的 pages）

    注意：hash_ids 直接使用 input_ids 的值（文本模态约定）。
    正式链路的 merge_input 对文本模态也是如此。
    """
    extend_len = len(input_ids)

    # 1. 写入 history_info
    # 文本模态：hash_ids == input_ids（与正式链路 merge_input 逻辑一致）
    ids_tensor = torch.tensor(input_ids, dtype=torch.int32).unsqueeze(-1)      # [T, 1]
    hash_ids_tensor = ids_tensor.clone()                                        # [T, 1]
    embs_tensor = input_embs.to(torch.bfloat16)                                # [T, D]

    print(f"[merge_input] WRITE session={session_id} req={req_id} "
          f"prefix_len={prefix_len} extend_len={extend_len} "
          f"ids[:5]={ids_tensor[:5].flatten().tolist()}")

    mm_client.append_to_global_parameters(
        "history_info",
        session_id=session_id,
        req_id=req_id,
        update_tensor_dict={
            "history_input_ids":      ids_tensor,
            "history_input_hash_ids": hash_ids_tensor,
            "history_input_embs":     embs_tensor,
        },
        start_idx=prefix_len,
    )

    # 验证写入（last_page_need_copy=False：只读，不需要 COW，避免 __internal__ 引用积累）
    verify = mm_client.get_global_params(
        "history_info",
        req_id=req_id + "_verify",
        sub_names_list=[["history_input_hash_ids"]],
        session_id=session_id,
        end_len=prefix_len + extend_len,
        last_page_need_copy=False,
        tolist=True,
    )
    print(f"[merge_input] VERIFY hash_ids[0:{min(11, len(verify))}]={verify[:11]}")
    # 只验证本次新写入的 extend 部分（位于 [prefix_len, prefix_len+extend_len]）
    new_hashes = verify[prefix_len : prefix_len + extend_len]
    assert len(new_hashes) == extend_len, (
        f"[merge_input] VERIFY FAILED: expected {extend_len} new hashes, got {len(new_hashes)}. "
        f"prefix_len={prefix_len} extend_len={extend_len} verify_len={len(verify)}"
    )
    assert all(v != 0 for v in new_hashes), (
        f"[merge_input] VERIFY FAILED: new hash_ids contain zeros. "
        f"prefix_len={prefix_len} extend_len={extend_len} new_hashes={new_hashes}"
    )

    # 2. 计算新增 page 数量（与正式链路 merge_input 逻辑一致）
    last_page_idx = math.ceil(prefix_len / page_size)
    new_page_count = (
        math.ceil((prefix_len + extend_len + max_new_tokens) / page_size) - last_page_idx
    )
    if prefix_len % page_size != 0:
        new_page_count += 1

    # 3. 写入 history_paged_hash_ids（模拟 create_output）
    paged_hash_ids_tensor = mm_client.create_output(
        "history_paged_hash_ids",
        req_id=req_id,
        session_id=session_id,
        shape=(new_page_count,),
        dtype=torch.int64,
        device="cpu",
    )
    for i in range(new_page_count):
        paged_hash_ids_tensor[i] = hash_to_int(f"{hash_id}_{last_page_idx + i}", "int64")

    print(f"[merge_input] new_page_count={new_page_count} "
          f"paged_hash_ids={paged_hash_ids_tensor.tolist()}")

    return paged_hash_ids_tensor


# ---------------------------------------------------------------------------
# 准备输入
# ---------------------------------------------------------------------------

def prepare_input():
    HF_MODEL_LOCATION = os.getenv("OMNIFLOW_MODEL_ROOT")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_LOCATION, trust_remote_code=True)
    prompts = [
        "今晚夜色真美，银河横亘天际，繁星点点，令人心旷神怡，不禁驻足仰望，思绪万千。我的意思是，",
    ]
    embedding_weights = load_embedding_weights(HF_MODEL_LOCATION)
    embedding_layer = torch.nn.Embedding.from_pretrained(embedding_weights, freeze=True)
    input_ids_list, input_embeds_list = generate_input_ids_and_embeds(
        prompts, tokenizer, embedding_layer
    )
    return input_ids_list, input_embeds_list, tokenizer


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

PAGE_SIZE = 64

if __name__ == "__main__":
    # ----------------------------------------------------------------
    # Step 1: 准备输入数据（在 engine 启动之前，避免争 GPU 内存）
    # ----------------------------------------------------------------
    input_ids_list, input_embeds_list, tokenizer = prepare_input()

    input_ids = input_ids_list[0]
    input_embs = input_embeds_list[0]
    total_tokens = len(input_ids)
    prompt_text = tokenizer.decode(input_ids, skip_special_tokens=True)

    print(f"[test] input token count: {total_tokens}")
    print(f"[test] input_embs shape:  {input_embs.shape}")

    # ----------------------------------------------------------------
    # Step 2: 启动 MemoryManager
    # ----------------------------------------------------------------
    mm_process, mm_ipc_path = start_memory_manager(cpu_gb=2.0)
    os.environ["__OMNI_FLOW_MM_IPC_PATH__"] = mm_ipc_path

    # ----------------------------------------------------------------
    # Step 3: 创建 SglangBackend（role name = "llm"，与正式链路一致）
    # ----------------------------------------------------------------
    backend: SglangBackend = create_backend()
    mm_client = backend.memory_manager
    loop = asyncio.get_event_loop()

    SESSION_ID = "sglang-test"
    HASH_ID    = "sglang-test-hash"

    # ================================================================
    # Round 0：完整 prefill + decode
    # ================================================================
    # 正式链路（deepseek_v2_llm_only）：
    #   merge_input(prefix_len=0, extend_len=T, max_new_tokens=M)
    #   generate(prefix_len=0, extend_len=T, max_new_tokens=M)
    # ================================================================

    R0_PREFIX_LEN     = 0
    R0_EXTEND_LEN     = total_tokens          # 全部 token 作为 extend
    R0_MAX_NEW_TOKENS = 16# 生成 16 个 token
    R0_ROUND_ID       = 0
    R0_REQ_ID         = "test-round0"

    print("\n" + "="*60)
    print(f"[test] Round 0: prefix={R0_PREFIX_LEN} extend={R0_EXTEND_LEN} max_new={R0_MAX_NEW_TOKENS}")
    print("="*60)

    r0_new_paged_hash_ids = simulate_merge_input(
        backend=backend,
        mm_client=mm_client,
        session_id=SESSION_ID,
        req_id=R0_REQ_ID,
        hash_id=HASH_ID,
        prefix_len=R0_PREFIX_LEN,
        input_ids=input_ids[:R0_EXTEND_LEN],
        input_embs=input_embs[:R0_EXTEND_LEN],
        max_new_tokens=R0_MAX_NEW_TOKENS,
        round_id=R0_ROUND_ID,
        page_size=PAGE_SIZE,
    )

    r0_sampling_params = {
        "temperature": 0,
        "max_new_tokens": R0_MAX_NEW_TOKENS,
        "top_p": 1,
        "top_k": 1,
        "repetition_penalty": 1,
        "ignore_eos": True,
    }
    r0_input_params = {
        "prefix_len":         R0_PREFIX_LEN,
        "extend_len":         R0_EXTEND_LEN,
        "max_new_tokens":     R0_MAX_NEW_TOKENS,
        "sampling_params":    json.dumps(r0_sampling_params),
        "new_paged_hash_ids": r0_new_paged_hash_ids,
        "round_id":           R0_ROUND_ID,
    }
    r0_req_meta = RequestMeta(
        session_id=SESSION_ID,
        dp_room=0,
        gc_id=R0_REQ_ID,
        meta={},
        user_meta={},
    )

    wrapped_r0 = mm_client.wrap_output_for_return(r0_input_params)
    r0_results = loop.run_until_complete(run(backend, mm_client, r0_req_meta, wrapped_r0,
                                             tokenizer=tokenizer, prompt_text=prompt_text))
    print(f"[test] Round 0 done, got {len(r0_results)} outputs")

    # ── 收集 Round 0 产出的 output tokens 数量 ──────────────────────
    # generate 最后一个 output 含 finish=True 和最终 step 值
    r0_final_step = R0_PREFIX_LEN + R0_EXTEND_LEN  # 默认值（generate 失败时的兜底）
    for res in r0_results:
        # res 已经是 get_real_tensor 解包后的 dict
        if res.get("finish"):
            r0_final_step = res.get("step", r0_final_step)
    r0_output_tokens_count = r0_final_step - (R0_PREFIX_LEN + R0_EXTEND_LEN)
    print(f"[test] Round 0 final_step={r0_final_step} output_tokens={r0_output_tokens_count}")

    # ── 验证：generate 结束后 history_hash_ids 应能读到非零值 ────────
    r0_prefill_len = R0_PREFIX_LEN + R0_EXTEND_LEN
    verify_r0 = mm_client.get_global_params(
        "history_info",
        req_id="verify-r0",
        sub_names_list=[["history_input_hash_ids"]],
        session_id=SESSION_ID,
        end_len=r0_prefill_len,
        tolist=True,
    )
    print(f"[test] [verify_r0] hash_ids[0:{min(11, len(verify_r0))}]={verify_r0[:11]}")
    assert len(verify_r0) == r0_prefill_len, (
        f"verify_r0 len={len(verify_r0)} != prefill_len={r0_prefill_len}"
    )
    assert all(v != 0 for v in verify_r0), (
        f"verify_r0 contains zeros: {verify_r0}"
    )
    print("[test] Round 0 history_info verify PASSED")

    # ================================================================
    # Round 1：在 Round 0 prefix 基础上继续生成
    # ================================================================
    # 正式链路：第二轮 generate 以第一轮的全部 prefill+decode 作为 prefix。
    # prefix_len = Round0 prefill_len + Round0 实际 output_tokens
    # extend_len = 新输入 token 数（这里复用同样的 input_ids 作为"新 extend"）
    #
    # 注意：Round 1 的 extend 内容理论上应是对话的下一轮输入 token。
    # 单测中为简化，仍使用相同的 input_ids 作为 extend（目的是验证 KV 复用逻辑，
    # 而非对话连贯性）。
    # ================================================================

    R1_PREFIX_LEN     = r0_final_step           # Round 0 全部结果作为 prefix
    R1_EXTEND_LEN     = total_tokens            # 新一轮 extend（同样长度）
    R1_MAX_NEW_TOKENS = 16
    R1_ROUND_ID       = 1
    R1_REQ_ID         = "test-round1"

    print("\n" + "="*60)
    print(f"[test] Round 1: prefix={R1_PREFIX_LEN} extend={R1_EXTEND_LEN} max_new={R1_MAX_NEW_TOKENS}")
    print("="*60)

    r1_new_paged_hash_ids = simulate_merge_input(
        backend=backend,
        mm_client=mm_client,
        session_id=SESSION_ID,
        req_id=R1_REQ_ID,
        hash_id=HASH_ID,
        prefix_len=R1_PREFIX_LEN,
        input_ids=input_ids[:R1_EXTEND_LEN],
        input_embs=input_embs[:R1_EXTEND_LEN],
        max_new_tokens=R1_MAX_NEW_TOKENS,
        round_id=R1_ROUND_ID,
        page_size=PAGE_SIZE,
    )

    r1_sampling_params = {
        "temperature": 0,
        "max_new_tokens": R1_MAX_NEW_TOKENS,
        "top_p": 1,
        "top_k": 1,
        "repetition_penalty": 1,
        "ignore_eos": True,
    }
    r1_input_params = {
        "prefix_len":         R1_PREFIX_LEN,
        "extend_len":         R1_EXTEND_LEN,
        "max_new_tokens":     R1_MAX_NEW_TOKENS,
        "sampling_params":    json.dumps(r1_sampling_params),
        "new_paged_hash_ids": r1_new_paged_hash_ids,
        "round_id":           R1_ROUND_ID,
    }
    r1_req_meta = RequestMeta(
        session_id=SESSION_ID,
        dp_room=0,
        gc_id=R1_REQ_ID,
        meta={},
        user_meta={},
    )

    wrapped_r1 = mm_client.wrap_output_for_return(r1_input_params)
    r1_results = loop.run_until_complete(run(backend, mm_client, r1_req_meta, wrapped_r1,
                                             tokenizer=tokenizer, prompt_text=prompt_text))
    print(f"[test] Round 1 done, got {len(r1_results)} outputs")

    # ── 验证 Round 1 ────────────────────────────────────────────────
    r1_prefill_len = R1_PREFIX_LEN + R1_EXTEND_LEN
    verify_r1 = mm_client.get_global_params(
        "history_info",
        req_id="verify-r1",
        sub_names_list=[["history_input_hash_ids"]],
        session_id=SESSION_ID,
        end_len=r1_prefill_len,
        tolist=True,
    )
    print(f"[test] [verify_r1] hash_ids[0:{min(11, len(verify_r1))}]={verify_r1[:11]}")
    # Round 1 的 extend 部分（[R1_PREFIX_LEN : r1_prefill_len]）应能读到非零值
    r1_extend_hashes = verify_r1[R1_PREFIX_LEN:r1_prefill_len] if len(verify_r1) >= r1_prefill_len else []
    assert len(r1_extend_hashes) == R1_EXTEND_LEN, (
        f"verify_r1 extend len={len(r1_extend_hashes)} != {R1_EXTEND_LEN}"
    )
    assert all(v != 0 for v in r1_extend_hashes), (
        f"verify_r1 extend contains zeros: {r1_extend_hashes}"
    )
    print("[test] Round 1 history_info verify PASSED")

    # ================================================================
    # 清理
    # ================================================================
    mm_process.terminate()
    mm_process.join(timeout=5)
    print("\n>>>>>> all tests PASSED <<<<<<")
