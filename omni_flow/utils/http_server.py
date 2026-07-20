import asyncio
from datetime import datetime
from aiohttp import web, ClientSession
from omni_flow.utils import logging
import threading
import socket
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

class HttpServer:
    # aiohttp 默认 client_max_size=1MB，base64 图片（单图 ~1.4MB，多图融合可达数 MB）
    # 会触发 413 Request Entity Too Large。放宽到 128MB。
    DEFAULT_CLIENT_MAX_SIZE = 128 * 1024 * 1024

    def __init__(self, host: str, port: int, role_name: str = "unknown",
                 client_max_size: int = DEFAULT_CLIENT_MAX_SIZE):
        """
        初始化 HTTP 服务器

        Args:
            host: 监听地址
            port: 监听端口（设为 0 时让系统自动分配可用端口）
            role_name: 角色名称（用于日志）
            client_max_size: 请求体最大字节数（默认 128MB，容纳 base64 图片）
        """
        self.host = host
        self.port = port  # 初始端口（可能为 0 表示自动分配）
        self.actual_port = None  # 实际分配的端口号（在 start 后设置）
        self.role_name = role_name

        self.app = web.Application(client_max_size=client_max_size)
        self.setup_routes()
        
        self.runner = None
        self.site = None
        self.loop = None
        self._sessions = {}  # 缓存 HTTP session
        self._started = threading.Event()  # 标记服务器已启动
        self._start_error: Optional[Exception] = None  # 启动时的异常

    def setup_routes(self):
        """设置默认路由"""
        self.app.router.add_get('/health', self.handle_health)

    def register_route(self, method: str, path: str, handler):
        """
        注册 HTTP 路由
        
        Args:
            method: HTTP 方法 (GET, POST, PUT, DELETE)
            path: 路由路径
            handler: 处理函数
        """
        method = method.upper()
        try:
            if method == 'GET':
                self.app.router.add_get(path, handler)
            elif method == 'POST':
                self.app.router.add_post(path, handler)
            elif method == 'PUT':
                self.app.router.add_put(path, handler)
            elif method == 'DELETE':
                self.app.router.add_delete(path, handler)
            else:
                raise ValueError(f"Unsupported method: {method}")
            logger.debug(f"[{self.role_name}] Registered route: {method} {path}")
        except Exception as e:
            logger.error(f"[{self.role_name}] Error registering route {method} {path}: {e}")

    def start(self):
        """
        启动 HTTP 服务器（非阻塞式，内部创建后台线程运行）
        
        当 port=0 时，系统会自动分配一个可用的端口。
        此方法返回时保证 actual_port 已设置，可通过 get_actual_port() 获取。
        """
        # 在后台线程中运行服务器
        server_thread = threading.Thread(
            target=self._run_server,
            daemon=True,
            name=f"HttpServer-{self.role_name}-EventLoop"
        )
        server_thread.start()
        
        # 阻塞等待服务器启动完成（包括端口绑定）
        if not self._started.wait(timeout=5.0):
            raise RuntimeError(f"[{self.role_name}] HTTP server startup timeout")
        if self._start_error is not None:
            raise RuntimeError(f"[{self.role_name}] HTTP server failed to start: {self._start_error}") from self._start_error
        
    def _run_server(self):
        """
        内部方法：在后台线程中运行服务器的事件循环
        
        此方法阻塞运行直到 stop() 被调用
        """
        try:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.runner = web.AppRunner(self.app, access_log=None)
            self.loop.run_until_complete(self.runner.setup())
            self.site = web.TCPSite(self.runner, self.host, self.port)
            self.loop.run_until_complete(self.site.start())
            
            # 获取实际分配的端口号（特别是当 port=0 时）
            if self.site._server is not None:
                # 从实际绑定的套接字获取端口号
                for sock in self.site._server.sockets:
                    self.actual_port = sock.getsockname()[1]
                    break
            
            if self.actual_port is None:
                self.actual_port = self.port
            
            logger.info(
                f"[{self.role_name}] HTTP Server started on {self.host}:{self.actual_port}"
                f" (configured port: {self.port})"
            )
            self._started.set()
            
            # 保持运行直到 stop() 被调用
            self.loop.run_forever()
        except Exception as e:
            logger.error(f"[{self.role_name}] Error starting HTTP server: {e}", exc_info=True)
            self._start_error = e  # 保存异常供主线程感知
            self._started.set()  # 标记已完成启动尝试（虽然失败了）
    
    @classmethod
    def get_local_ip(cls) -> str:
        """
        获取本地 IP 地址
        
        Returns:
            str: 本地 IP 地址
        """
        try:
            # 创建一个 socket 连接到外网服务器（不实际连接），获取本地 IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            # 连接到 Google DNS（不会实际建立连接）
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            # 如果获取失败，尝试使用主机名
            try:
                return socket.gethostbyname(socket.gethostname())
            except Exception:
                return "127.0.0.1"
    
    def get_actual_port(self) -> int:
        """
        获取实际分配的端口号
        
        当使用 port=0 时，操作系统会分配一个可用的端口号。
        此方法返回实际分配的端口号。
        
        Returns:
            int: 实际分配的端口号
        """
        # 等待服务器启动完成
        if not self._started.is_set():
            self._started.wait(timeout=5.0)
        
        return self.actual_port if self.actual_port is not None else self.port

    def stop(self):
        """停止 HTTP 服务器"""
        if self.site is not None:
            try:
                if self.loop is not None and not self.loop.is_closed():
                    self.loop.call_soon_threadsafe(self.loop.stop)
                logger.info(f"[{self.role_name}] HTTP Server stopped")
            except Exception as e:
                logger.error(f"[{self.role_name}] Error stopping HTTP server: {e}")

    def _get_or_create_session(self, base_url: str, timeout: float = 5.0) -> ClientSession:
        """
        获取或创建 HTTP 会话
        
        Args:
            base_url: 基础 URL
            timeout: 超时时间（秒）
        
        Returns:
            ClientSession 对象
        """
        if base_url not in self._sessions:
            self._sessions[base_url] = ClientSession(
                base_url=base_url,
                read_timeout=timeout,
                conn_timeout=timeout
            )
        return self._sessions[base_url]

    async def send_request(
        self,
        base_url: str = None,
        path: str = None,
        json_data: dict = None,
        host: str = None,
        port: int = None,
        log_prefix: str = "",
        http_timeout: float = 5.0,
        return_error: bool = False,
    ) -> dict:
        """
        发送 HTTP POST 请求
        
        Args:
            base_url: (可选) 基础 URL，如果为空则使用 host:port 构建
            path: 请求路径
            json_data: 请求 JSON 数据，默认为空字典
            host: (可选) 目标主机
            port: (可选) 目标端口
            log_prefix: 日志前缀
            http_timeout: 超时时间（秒）
            return_error: 是否返回错误字典而不是抛出异常，默认 False
            
        Returns:
            Dict: 返回的 JSON 结果
            当 return_error=True 时，返回 {'result': data, 'error': None} 或 {'result': None, 'error': msg}
            当 return_error=False 时，成功返回响应，失败时抛出异常
        """
        json_data = json_data or {}
        
        if base_url is None or base_url == "":
            base_url = f"http://{host}:{port}"
        http_session = self._get_or_create_session(base_url, http_timeout)
        
        try:
            # logger.debug(f"{log_prefix} Sending POST request to {host}:{port}{path}")
            async with http_session.post(path, json=json_data, timeout=http_timeout) as response:
                result = await response.json()
                # logger.debug(f"{log_prefix} Response status: {response.status}")
                if return_error:
                    return {'result': result, 'error': None}
                return result
        except asyncio.TimeoutError:
            error_msg = f"{log_prefix} Request timeout after {http_timeout}s"
            logger.error(error_msg)
            if return_error:
                return {'result': None, 'error': error_msg}
            raise
        except Exception as e:
            error_msg = f"{log_prefix} Request failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            if return_error:
                return {'result': None, 'error': error_msg}
            raise
            
    async def handle_health(self, request: web.Request) -> web.Response:
        """健康检查处理函数"""
        try:
            return web.json_response({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'role': self.role_name,
            })
        except Exception as e:
            logger.error(f"[{self.role_name}] Health check error: {e}", exc_info=True)
            return web.json_response({
                'status': 'unhealthy',
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
            }, status=500)
