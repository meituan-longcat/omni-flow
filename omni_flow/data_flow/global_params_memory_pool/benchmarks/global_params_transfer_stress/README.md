# Global-parameter 三路本地压测

该压测同时运行同一个 `TransferScheduler` 下的 OFFLOAD、UPLOAD 和
REMOTE_COPY_TO 三条独立资源 lane，验证：

- 三路执行区间确实重叠，而不是被一个全局 FIFO 串行化；
- 三种任务分别按照可配置的 fixed-wave 周期 admission；
- OFFLOAD 排队超时不会启动 copy，已经进入 copy 的超时任务会 drain/fence；
- scheduler、worker 在结束时全部清理；TP 子压测另外校验真实 fixed-staging
  lease/quarantine 全部释放；
- TP1→1、1→2、2→1、TP2 reorder、2→4、4→2 的语义重排与固定 staging
  通过独立的 `remote_tp_stress` 子压测验证。

这是一项本地调度和 tensor correctness 压测。三路主压测的 transport 标记为
`local_synthetic_copy_no_rdma`，默认 TP 子压测标记为
`full_two_phase_loopback`；两者都不代表真实跨机器 RDMA 吞吐。TP 子压测会实际
执行生产 requester/provider 两阶段协议，并分别覆盖 direct、sender 和 receiver
placement。

## 运行

CPU 快速验证：

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/global_params_transfer_stress/run.sh \
  --iterations-per-lane 100 \
  --workers-per-lane 2 \
  --device cpu \
  --tp-modes 1:1,1:2,2:1,2:2-reorder,2:4,4:2 \
  --output /tmp/global_params_three_lane_cpu.json
```

本机有空闲 CUDA GPU 时：

```bash
CUDA_VISIBLE_DEVICES=0 \
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/global_params_transfer_stress/run.sh \
  --iterations-per-lane 1000 \
  --workers-per-lane 4 \
  --remote-tp-iterations 100 \
  --remote-tp-concurrency 8 \
  --device cuda:0 \
  --remote-tp-transport loopback_staging_copy \
  --staging-bytes $((256 * 1024 * 1024)) \
  --staging-chunk-bytes $((4 * 1024 * 1024)) \
  --output /tmp/global_params_three_lane_cuda.json
```

只测三路调度，不运行 TP 子压测：

```bash
bash omni_flow/data_flow/global_params_memory_pool/benchmarks/global_params_transfer_stress/run.sh \
  --iterations-per-lane 10000 --skip-remote-tp
```

JSON 包含各 lane 的提交、admission、完成、吞吐、queue/copy/total 延迟、
fixed-wave 分布、deadline probes、TP correctness、staging/worker 泄漏和 cleanup
结果。三路 primary 是 synthetic task，不创建 SlotRef/staging lease，对应字段明确标为
`not_applicable_synthetic_primary`；真实 staging cleanup 由 TP 子结果负责。任一
correctness、deadline、cleanup 或 TP 子压测失败时，脚本退出码为 1。
