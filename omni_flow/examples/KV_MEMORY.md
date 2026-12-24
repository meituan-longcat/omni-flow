# 自动 KV 显存配置

SGLang 示例只使用原有的 `mem_fraction_static` 控制权重与 KV 的静态显存上限，
`max_total_tokens` 可以进一步限制 token 数。加载权重前，启动器按物理设备安排
KV barrier；所有共卡角色到齐后才读取剩余显存。

同一张卡上有多个独立 KV 池时，角色提交加载后的空闲显存、按 SGLang
`mem_fraction_static` 计算的 activation/CUDA graph 预留字节数，以及实际的
KV 每 token 字节数。协调器取最小空闲显存，累加每个角色的预留量，再按各池的
每 token 字节数计算共同 token 容量；同一个物理池只计一次。可选的
`kv_pool_token_share` 为独立物理池指定相对 token 份额；未配置的池取 1，
因此默认所有池的 token 容量相同。空闲显存或
`mem_fraction_static` 的成员读数相差超过 10% 时会告警。每张卡独立计算，
TP 的共享池再取各 rank 的最小 page count。

例如两个同卡角色：

```python
llm_a = Role(launch_order=1, needs_kv_pool_barrier=True)
llm_b = Role(launch_order=1, needs_kv_pool_barrier=True)
```

```yaml
backend_params:
  mem_fraction_static: 0.93
```

先加载的 encoder、decoder、MemoryManager 常驻池等应在更早的
`launch_order` 完成就绪。容量仍须在目标设备上以实际 token 数、峰值并发、
activation 和 CUDA graph 占用验证；CPU KV 镜像与 history 的预算也要一起检查。

Minimax H3 等 diffusion 配置中的 `max_total_tokens` 是计算行数限制，
仍保留。
