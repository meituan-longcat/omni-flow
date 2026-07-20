"""EntryImpl —— entry 角色专用基类（派生自 RoleImpl）。

从 RoleImpl 抽出 entry 才用到的能力，收敛 entry 样板：

1. **构造封装**：统一 ``super().__init__(name="entry", ...)`` + ``start()`` +
   创建对外 ``outer_http_server``（HttpServer）+ 注册 ``/request`` 路由到子类的
   ``_handle_http_request`` + ``mount_timeline_http`` + 启动。业务 entry 只需
   继承并实现 ``_handle_http_request``。

2. **timeline 采集侧 / 对外公开**（从 RoleImpl 搬入）：``collect_timeline`` /
   ``profile_cluster`` / ``mount_timeline_http``——entry 向全集群 broadcast 拉快照、
   对外挂 timeline HTTP。
   注意边界：timeline **提供侧**（``_handle_timeline_dump`` / ``_handle_timeline_ctrl``
   zmq handler）与**采集**（``record`` / ``on_inbound_arrive``）仍在 RoleImpl——
   每个 worker 都必须能提供自己的 timeline，collect 才拉得到。

3. **token 拆包**：sglang decode 现在按 forward **批合并**发送（一帧含 output_len 个
   token：``output_tokens`` / ``step`` 为 list，``output_text`` 为整批增分单 str）。
   ``_split_merged_tokens`` 把合并帧拆回逐 token dict 列表，``wrap_on_result_split``
   包装业务回调使其仍**逐 token** 收到（语义与合并前一致）。
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from omni_flow.control_flow.roles.role import RoleImpl, GraphCallResult
from omni_flow.control_flow.timeline import collector as _tl_collector
from omni_flow.utils.http_server import HttpServer
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


class EntryImpl(RoleImpl):
    """entry 角色基类。业务 entry ``class Entry(EntryImpl)`` 派生，实现
    ``_handle_http_request``（或不用内置 http，自行组织）。"""

    def __init__(
        self,
        graph_path: str,
        config: Optional[Dict[str, Any]] = None,
        *,
        outer_http_host: str = "127.0.0.1",
        outer_http_port: int = 8181,
        auto_start_outer_http: bool = True,
        mount_timeline: bool = True,
        **kwargs,
    ):
        """构造 entry。

        - ``name`` 固定为 "entry"（子类不必再传）。
        - ``auto_start_outer_http``：True 时自动建 outer_http_server、注册 /request
          → self._handle_http_request、可选 mount timeline、启动。子类只需实现
          ``_handle_http_request``。若子类想自己完全掌控 http，可传 False 后自建。
        - ``mount_timeline``：是否把 timeline HTTP 挂到 outer_http_server。
        """
        kwargs.pop("name", None)
        super().__init__(name="entry", graph_path=graph_path, config=config, **kwargs)
        # 与旧业务 entry 一致：构造即 start（拉起框架 http / 服务发现 / runtime）。
        self.start()

        self.outer_http_server: Optional[HttpServer] = None
        if auto_start_outer_http:
            bind_host, bind_port = self.resolve_entry_bind(
                default_host=outer_http_host,
                default_port=outer_http_port,
            )
            self.outer_http_server = HttpServer(
                host=bind_host, port=bind_port,
            )
            self.outer_http_server.register_route(
                "POST", "/request", self._handle_http_request,
            )
            if mount_timeline:
                self.mount_timeline_http(self.outer_http_server)
            self.outer_http_server.start()
            logger.info(
                "[EntryImpl] outer http listening on %s:%s "
                "(override with OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
                bind_host, bind_port,
            )

    # ────────── 子类需实现 ────────────────────────────────────────────

    async def _handle_http_request(self, web_req):
        """业务 entry 覆写：处理对外 /request。默认未实现。"""
        raise NotImplementedError(
            "EntryImpl subclass must implement _handle_http_request "
            "(or pass auto_start_outer_http=False and organize http itself)"
        )

    @staticmethod
    def resolve_entry_bind(default_host: str = "127.0.0.1", default_port: int = 8181) -> Tuple[str, int]:
        """Resolve entry http bind host/port with env overrides.

        - ``OMNI_FLOW_ENTRY_HOST`` overrides ``default_host`` when non-empty.
        - ``OMNI_FLOW_ENTRY_PORT`` overrides ``default_port`` when it is a valid int in (1, 65535).
        """
        host = (os.environ.get("OMNI_FLOW_ENTRY_HOST") or "").strip() or default_host
        port = default_port
        raw_port = (os.environ.get("OMNI_FLOW_ENTRY_PORT") or "").strip()
        if raw_port:
            try:
                parsed = int(raw_port)
                if 1 <= parsed <= 65535:
                    port = parsed
                else:
                    logger.warning(
                        "[EntryImpl] ignore invalid OMNI_FLOW_ENTRY_PORT=%s (out of range)",
                        raw_port,
                    )
            except ValueError:
                logger.warning(
                    "[EntryImpl] ignore invalid OMNI_FLOW_ENTRY_PORT=%s (not integer)",
                    raw_port,
                )
        return host, port

    # ────────── timeline 采集侧 / 对外公开（从 RoleImpl 搬入）──────────

    async def collect_timeline(
        self, *, session: Optional[str] = None, output_path: Optional[str] = None,
    ) -> "Any":
        """broadcast 拉全角色快照 → GlobalReport（§7.2）。output_path 非空则导出。

        entry 专属：向服务发现里的全部角色 zmq handler 广播 dump 请求并汇总。
        （worker 侧的 ``_handle_timeline_dump`` 提供各自快照，仍在 RoleImpl。）
        """
        return await _tl_collector.collect(
            self.http_server, self.server_register,
            session=session, output_path=output_path)

    async def profile_cluster(
        self, run_workload: "Any" = None, *,
        session: Optional[str] = None, output_path: Optional[str] = None,
    ) -> "Any":
        """zmq 广播 start → 跑 run_workload → 广播 stop 收结果（§7.5）。entry 专属。"""
        return await _tl_collector.profile_cluster(
            self.http_server, self.server_register, run_workload,
            session=session, output_path=output_path)

    def mount_timeline_http(self, http_server: Any, *, prefix: str = "/timeline") -> None:
        """一行接入对外 timeline HTTP（§7.5.4）：在给定 aiohttp HttpServer 上挂
        GET {prefix}（拿快照）+ POST {prefix}/profile（跑一段 profile 收结果）。"""
        _tl_collector.mount_http(self, http_server, prefix=prefix)

    # ────────── token 拆包（批合并帧 → 逐 token）──────────────────────

    @staticmethod
    def _split_text_by_chars(text: str, n: int) -> List[str]:
        """把整批增分文本按**字符**平均切分成 n 段（分给 n 个 token）。

        中文安全：Python ``str`` 的索引/切片以 Unicode 码点为单位，一个汉字是
        一个码点，``text[a:b]`` 不会切断多字节字符（不同于按 bytes 切）。故直接
        按字符数平均分即可。

        平均策略：长度 L 分 n 段，前 ``L % n`` 段各 ``L//n + 1`` 字符，其余段
        ``L//n`` 字符（余数摊到前面，段数恒等于 n）。L < n 时前 L 段各 1 字符、
        其余段为空。n<=0 或空串时返回 n 个空串。
        """
        if n <= 0:
            return []
        L = len(text)
        if L == 0:
            return [""] * n
        base, rem = divmod(L, n)
        segs: List[str] = []
        pos = 0
        for i in range(n):
            take = base + (1 if i < rem else 0)
            segs.append(text[pos:pos + take])
            pos += take
        return segs

    @staticmethod
    def _split_merged_tokens(wait_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把 sglang 批合并帧拆回逐 token 的 dict 列表。

        合并帧约定（sglang_backend decode 批合并）：
          - ``output_tokens``: List[int]，本 forward 的全部 token id（顺序即生成序）。
          - ``step``: List[int]，与 output_tokens 等长的逐 token step。
          - ``output_text``: 单 str，整批增分文本。拆包时按**字符平均切分**到各
            token（中文安全，见 ``_split_text_by_chars``）。
          - 其余字段（max_new_tokens/prefix_len/extend_len/finish/full_output_tokens/
            full_output_text 等）是**整批一次性**语义，只挂到**最后一个** token
            （批末帧），其余 token 不带——对齐合并前"末帧才带 finish/full_*"。

        返回逐 token dict 列表；每个 dict 形如
        ``{"output_text": str, "output_tokens": [单int], "step": 单int, ...}``，
        与合并前业务 on_result 收到的单 token 帧结构一致。

        兼容：若 output_tokens 不是 list（未合并 / 老格式），原样包成单元素返回。
        """
        toks = wait_data.get("output_tokens")
        steps = wait_data.get("step")
        # 非合并帧（output_tokens 非 list 或缺失）：原样返回单帧，保证向后兼容。
        if not isinstance(toks, list):
            return [dict(wait_data)]

        n = len(toks)
        if n == 0:
            return []

        # 整批一致 / 末帧字段：除 output_text/output_tokens/step 外的所有 key。
        _per_token_keys = {"output_text", "output_tokens", "step"}
        batch_tail_fields = {
            k: v for k, v in wait_data.items() if k not in _per_token_keys
        }
        _text = wait_data.get("output_text", "")
        _text_segs = EntryImpl._split_text_by_chars(
            _text if isinstance(_text, str) else str(_text), n)
        # step 缺失或长度不匹配时用索引兜底（保证逐 token 有 step）。
        if not isinstance(steps, list) or len(steps) != n:
            steps = list(range(n))

        out: List[Dict[str, Any]] = []
        for i in range(n):
            frame: Dict[str, Any] = {
                "output_text": _text_segs[i],
                "output_tokens": [toks[i]],
                "step": steps[i],
            }
            if i == n - 1:
                # 末 token 承接整批一致 / finish / full_* 字段。
                frame.update(batch_tail_fields)
            out.append(frame)
        return out

    def wrap_on_result_split(
        self,
        per_token_cb: Callable[[GraphCallResult], "Any"],
    ) -> Callable[[GraphCallResult], "Any"]:
        """把业务 per-token 回调包装成"接收合并帧 → 拆包 → 逐 token 回调"。

        用法：``await self.graph_call_with_cancel(..., on_result=self.wrap_on_result_split(biz_on_result))``。
        biz_on_result 仍逐 token 收到（与合并前一致）；返回 False 立即停止拆包并
        向上传递（触发 cancel）。finish 帧（finish_flags_or 非空）不拆，直接透传。
        """
        mm = self.memory_manager

        async def _wrapped(ret: GraphCallResult) -> bool:
            # finish/error 帧：不含逐 token wait 数据。解码 finish_flags_or 后透传
            # 业务回调（使业务无需再 get_real_tensor，与 wait 帧一致拿到普通值）。
            wait_or = getattr(ret, "wait_outputs_or", None)
            if not wait_or:
                if ret.finish_flags_or:
                    ret.finish_flags_or = mm.get_real_tensor(ret.finish_flags_or)
                r = await per_token_cb(ret)
                return r is not False
            # wait 帧：解码 → 拆包 → 逐 token 回调
            wait_real = mm.get_real_tensor(wait_or)
            frames = self._split_merged_tokens(wait_real)
            for f in frames:
                sub = GraphCallResult(
                    success=ret.success, session_id=ret.session_id, rid=ret.rid,
                    wait_outputs_or=f, finish_flags_or={},
                    resource_free_fn=None,
                )
                r = await per_token_cb(sub)
                if r is False:
                    return False
            return True

        return _wrapped
