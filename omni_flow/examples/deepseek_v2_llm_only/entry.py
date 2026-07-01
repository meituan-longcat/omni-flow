import json
import time
from aiohttp import web
from typing import Dict, List, Optional

from omni_flow.control_flow.roles.role import RoleImpl, GraphCallResult
from omni_flow.utils.http_server import HttpServer
from omni_flow.utils import logging
from omni_flow.utils.utils import hash_to_int

logger = logging.getLogger(__name__)


class Entry(RoleImpl):
    def __init__(self, graph_path, config: Dict, **kwargs):
        kwargs.pop("name", None)

        super().__init__(
            name="entry",
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            **kwargs,
        )
        self.start()
        self.outer_http_server = HttpServer(
            host="127.0.0.1",
            port=8181,
        )
        self.outer_http_server.register_route('POST', '/request', self._handle_http_request)
        self.outer_http_server.start()

    async def _handle_http_request(self, web_req):
        try:
            request_data = await web_req.json()
            name = request_data.get('name')
            meta = request_data.get('meta', {})
            session_id = meta.get('session_id')
            user_meta = request_data.get('user_meta', {})
            client_timeout: Optional[float] = request_data.get('timeout', None)

            input_params = request_data.get('input_params', {})
            for key, value in input_params.items():
                if isinstance(value, dict):
                    input_params[key] = json.dumps(value, ensure_ascii=False)
            
            stream_resp = web.StreamResponse(
                status=200,
                headers={'Content-Type': 'application/x-ndjson'},
            )
            await stream_resp.prepare(web_req)

            req_start_ts = time.time()

            # 用于拼接流式返回的 output_text 片段，在 finish 时一并返回
            accumulated_output_text: List[str] = []
            first_token_ts: Optional[float] = None
            token_timestamps: List[float] = []  # 每个 token 到达时间，用于 TPOT 统计

            async def on_result(ret: GraphCallResult) -> bool:
                nonlocal first_token_ts
                wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
                finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
                logger.info(f"wait_outputs_or:{wait_outputs_or}")
                logger.info(f"finish_flags_or:{finish_flags_or}")

                now = time.time()

                if wait_outputs_or:
                    # 记录首 token 时延
                    if first_token_ts is None:
                        first_token_ts = now
                        ttft_ms = (first_token_ts - req_start_ts) * 1000
                        logger.info(f"[perf] TTFT={ttft_ms:.1f}ms session={session_id}")
                    token_timestamps.append(now)
                    # 累积 output_text 片段，统一转为 str
                    output_text = wait_outputs_or.get('output_text')
                    if output_text is not None:
                        if isinstance(output_text, list):
                            # token id list → 逐项转 str 后拼接（不解码，仅做字符串化）
                            accumulated_output_text.append(
                                "".join(str(t) for t in output_text)
                            )
                        else:
                            accumulated_output_text.append(str(output_text))
                    chunk = {'kind': 'wait', 'data': self.all_to_list(wait_outputs_or)}
                    await stream_resp.write(
                        json.dumps(chunk, ensure_ascii=False).encode('utf-8') + b'\n'
                    )

                if finish_flags_or:
                    elapsed_ms = (now - req_start_ts) * 1000
                    ttft_ms = (first_token_ts - req_start_ts) * 1000 if first_token_ts else elapsed_ms
                    # TPOT（Time Per Output Token）：首 token 之后相邻 token 的平均间隔
                    n_tokens = len(token_timestamps)
                    if n_tokens >= 2:
                        tpot_ms = (token_timestamps[-1] - token_timestamps[0]) / (n_tokens - 1) * 1000
                    else:
                        tpot_ms = 0.0
                    logger.info(
                        f"[perf] finish session={session_id} "
                        f"total={elapsed_ms:.1f}ms TTFT={ttft_ms:.1f}ms "
                        f"TPOT={tpot_ms:.1f}ms/tok tokens={n_tokens}"
                    )
                    finish_data = self.all_to_list(finish_flags_or)
                    # 将拼接好的完整 output_text（string）附加到 finish 数据包中
                    if isinstance(finish_data, dict):
                        finish_data['full_output_text'] = "".join(accumulated_output_text)
                    chunk = {'kind': 'finish', 'data': finish_data}
                    await stream_resp.write(
                        json.dumps(chunk, ensure_ascii=False).encode('utf-8') + b'\n'
                    )
                return True

            async def on_cancel():
                # 向客户端发送取消通知（写入失败则静默忽略）
                try:
                    await stream_resp.write(
                        json.dumps({'kind': 'error', 'data': 'cancelled'},
                                    ensure_ascii=False).encode('utf-8') + b'\n'
                    )
                except Exception:
                    pass

            await self.graph_call_with_cancel(
                name, session_id, input_params,
                on_result=on_result,
                meta=meta,
                user_meta=user_meta,
                timeout=client_timeout,
                transport=web_req.transport,
                on_cancel=on_cancel,
            )

            total_ms = (time.time() - req_start_ts) * 1000
            logger.info(f"[perf] request done session={session_id} total={total_ms:.1f}ms")

            try:
                await stream_resp.write_eof()
            except Exception:
                pass
            return stream_resp

        except Exception as e:
            logger.error(f"_handle_http_request error: {e}", exc_info=True)
            return web.json_response({'error': str(e)}, status=400)
