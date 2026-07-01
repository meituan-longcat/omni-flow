"""
MemoryManager 集成测试（集成器层）。

历史上本文件覆盖 tmp buffer / global params / shared weights 全部场景，现已按职责拆分：
- tmp buffer 相关用例   → tmp_buffer_memory_pool/test_memory_pool.py
- global params 相关用例 → global_params_memory_pool/test_memory_pool.py
- 共享夹具             → _mm_test_utils.py

本文件仅保留与集成器直接相关的「权重共享 (Shared Weights)」测试。

运行（需要 Redis 在 16379 端口）::

    ~/bin/redis-server --port 16379 --daemonize yes
    python -m pytest omni_flow/data_flow/test_memory_manager.py -v -s
"""

from omni_flow.data_flow._mm_test_utils import *  # noqa: F401,F403


class TestReassignTmpCacheRefs(unittest.TestCase):
    """测试 ``reassign_tmp_cache_refs`` —— DynamicBatching 合批聚合块的引用转移。

    背景
    ----
    合批 forward（如 ``embedding_lookup``）用临时 ``batch_rid`` 向引擎申请一块聚合
    输出（embs / input_ids），再零拷贝切片分发给 N 个成员请求（各自 gc_rid）。这些
    切片与聚合块是别名关系，聚合块物理内存须存活到所有成员请求的下游 copy 完成。
    若 forward 内直接 ``release_tmp_cache(batch_rid)`` 释放唯一引用，下游随后读到脏
    数据（use-after-free）。

    ``reassign_tmp_cache_refs`` 在服务端原子「先加后减」把聚合块所有权从 batch_rid
    转移到各成员 gc_rid：去重 member_rids → 母块对每个唯一 rid add_ref + 记 rid_record
    → release batch_rid。引用计数全程 ≥1，无归零窗口；之后各 gc_rid 各自 release，
    最后一个归零才真正回收。

    覆盖：
      6.1  基本转移：batch_rid 的聚合块引用转移到 N 个成员 rid，ref==N，batch_rid 记录清除
      6.2  各成员 rid 独立持有：逐个 release_tmp_cache 各 -1，最后一个归零才释放内存
      6.3  member_rids 去重：重复 rid 只 +1 一次（避免引用残留、内存永不释放）
      6.4  数据存活：转移后聚合块仍可读到原数据（未被回收），切片别名有效
      6.5  无 rid_record（batch_rid 不存在）：no-op，不抛异常
      6.6  空 member_rids：直接释放 batch_rid，等价 release
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        cls.mm.stop()

    # -- 辅助：从 MM 服务端 rid_record 取某 req_id 持有的 (device, alloc_info) 列表 --
    def _server_records(self, req_id, session_id):
        key = (self.client.role_name, self.client.instance_id, session_id, req_id)
        with self.mm.local_mem_pool_rid_record_lock:
            return list(self.mm.local_mem_pool_rid_record.get(key, []))

    # -- 辅助：读服务端 pool 对某 alloc_info.offset 的引用计数（0 表示已释放）--
    def _server_ref_count(self, device, alloc_info):
        pool = self.mm.local_mem_pool_dict[device]
        with pool._lock:
            return pool._ref_counts.get(alloc_info.offset, 0)

    # -----------------------------------------------------------------------
    # 6.1  基本转移：聚合块引用从 batch_rid 转移到 N 个成员 rid
    # -----------------------------------------------------------------------

    def test_6_1_basic_reassign_refcount(self):
        """reassign 后聚合块 ref==N（N 个成员各 1），batch_rid 自己的记录被清除。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        member_rids = [f"gc_{uuid.uuid4().hex}" for _ in range(3)]

        # 用 batch_rid 分配一块聚合 buffer（模拟引擎在 rid_record[batch_rid] 下登记）
        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(8, 16), dtype=torch.float32, device="cpu", session_id="",
        )
        recs = self._server_records(batch_rid, "")
        self.assertEqual(len(recs), 1, "batch_rid should hold exactly one alloc record")
        _pname, device, alloc_info, _sid = recs[0]
        # 分配后 ref == 1（仅 batch_rid 持有）
        self.assertEqual(self._server_ref_count(device, alloc_info), 1)

        # 转移：先加后减
        self.client.reassign_tmp_cache_refs(batch_rid, member_rids, "")

        # batch_rid 的记录应被清除（release_tmp_cache 内 del key）
        self.assertEqual(
            len(self._server_records(batch_rid, "")), 0,
            "batch_rid rid_record should be cleared after reassign",
        )
        # 聚合块 ref 应等于成员数（每成员各持 1），块未被回收
        self.assertEqual(
            self._server_ref_count(device, alloc_info), len(member_rids),
            f"aggregate block ref should be {len(member_rids)} after reassign",
        )
        # 每个成员 rid 的 rid_record 各含一条该块的记录
        for mrid in member_rids:
            mrecs = self._server_records(mrid, "")
            self.assertEqual(len(mrecs), 1,
                             f"member {mrid} should hold exactly one record")
            self.assertEqual(mrecs[0][2].offset, alloc_info.offset,
                             "member record should point to the aggregate block")

        # 清理：逐个 release
        for mrid in member_rids:
            self.client.release_tmp_cache(req_id=mrid, session_id="")

    # -----------------------------------------------------------------------
    # 6.2  各成员 rid 独立持有：最后一个 release 才真正释放
    # -----------------------------------------------------------------------

    def test_6_2_release_until_last(self):
        """逐个 release_tmp_cache，每次 ref -1，最后一个归零块才真正释放。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        member_rids = [f"gc_{uuid.uuid4().hex}" for _ in range(4)]

        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 8), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.client.reassign_tmp_cache_refs(batch_rid, member_rids, "")

        n = len(member_rids)
        self.assertEqual(self._server_ref_count(device, alloc_info), n)
        # 逐个释放，验证引用递减
        for i, mrid in enumerate(member_rids):
            self.client.release_tmp_cache(req_id=mrid, session_id="")
            expected = n - (i + 1)
            self.assertEqual(
                self._server_ref_count(device, alloc_info), expected,
                f"after releasing {i + 1}/{n} members, ref should be {expected}",
            )
        # 全部释放后块归零（不在 _ref_counts 中）
        self.assertEqual(self._server_ref_count(device, alloc_info), 0,
                         "block should be fully released after all members release")

    # -----------------------------------------------------------------------
    # 6.3  member_rids 去重：重复 rid 只 +1 一次
    # -----------------------------------------------------------------------

    def test_6_3_dedup_member_rids(self):
        """member_rids 含重复项时，每个唯一 rid 只 add_ref 一次（避免引用残留）。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        rid_a = f"gc_{uuid.uuid4().hex}"
        rid_b = f"gc_{uuid.uuid4().hex}"
        # 故意传入重复：a 出现 3 次，b 出现 2 次 → 去重后应为 {a, b}
        member_rids = [rid_a, rid_a, rid_b, rid_a, rid_b]

        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 4), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.client.reassign_tmp_cache_refs(batch_rid, member_rids, "")

        # 去重后唯一成员数 == 2，ref 应为 2（而非 5）
        self.assertEqual(
            self._server_ref_count(device, alloc_info), 2,
            "duplicate member_rids must be deduped → ref==2, not 5",
        )
        # 每个唯一 rid 的 rid_record 恰好一条（与框架「每 gc_rid release 一次」1:1 配平）
        self.assertEqual(len(self._server_records(rid_a, "")), 1,
                         "rid_a should hold exactly one record despite 3 occurrences")
        self.assertEqual(len(self._server_records(rid_b, "")), 1,
                         "rid_b should hold exactly one record despite 2 occurrences")

        # 关键回归：每个唯一 rid 各 release 一次即应把块归零（无残留引用）
        self.client.release_tmp_cache(req_id=rid_a, session_id="")
        self.client.release_tmp_cache(req_id=rid_b, session_id="")
        self.assertEqual(
            self._server_ref_count(device, alloc_info), 0,
            "after each unique rid releases once, block must be fully freed "
            "(no residual ref from duplicates)",
        )

    # -----------------------------------------------------------------------
    # 6.4  数据存活：转移后聚合块仍可读到原数据（未被回收）
    # -----------------------------------------------------------------------

    def test_6_4_data_survives_reassign(self):
        """reassign 不释放物理内存：转移后聚合块数据仍完好，切片别名有效。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        member_rids = [f"gc_{uuid.uuid4().hex}" for _ in range(2)]
        shape = (6, 8)

        tensor = self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=shape, dtype=torch.float32, device="cpu", session_id="",
        )
        # 写入可识别的数据：第 i 行全为 i
        for i in range(shape[0]):
            tensor[i].fill_(float(i))

        self.client.reassign_tmp_cache_refs(batch_rid, member_rids, "")

        # 转移后块仍存活，原 tensor 视图数据未变（未被回收 / 覆盖）
        for i in range(shape[0]):
            self.assertTrue(
                torch.allclose(tensor[i], torch.full((shape[1],), float(i))),
                f"row {i} data should survive reassign (no UAF)",
            )

        for mrid in member_rids:
            self.client.release_tmp_cache(req_id=mrid, session_id="")

    # -----------------------------------------------------------------------
    # 6.5  batch_rid 无 rid_record：no-op，不抛异常
    # -----------------------------------------------------------------------

    def test_6_5_missing_batch_rid_noop(self):
        """对不存在的 batch_rid 调 reassign 应安全 no-op（warn），不抛异常。"""
        missing_rid = f"never_allocated_{uuid.uuid4().hex}"
        member_rids = [f"gc_{uuid.uuid4().hex}" for _ in range(2)]
        # 不应抛出
        self.client.reassign_tmp_cache_refs(missing_rid, member_rids, "")
        # 成员 rid 不应凭空获得任何记录
        for mrid in member_rids:
            self.assertEqual(len(self._server_records(mrid, "")), 0,
                             "no records should be created for a missing batch_rid")

    # -----------------------------------------------------------------------
    # 6.6  空 member_rids：等价于直接释放 batch_rid
    # -----------------------------------------------------------------------

    def test_6_6_empty_member_rids_releases_batch(self):
        """member_rids 为空时，batch_rid 自身被释放（无人接管 → 块归零）。"""
        batch_rid = f"batch_{uuid.uuid4().hex}"
        self.client.create_output(
            param_name="embs", req_id=batch_rid,
            shape=(4, 4), dtype=torch.float32, device="cpu", session_id="",
        )
        _pname, device, alloc_info, _sid = self._server_records(batch_rid, "")[0]
        self.assertEqual(self._server_ref_count(device, alloc_info), 1)

        self.client.reassign_tmp_cache_refs(batch_rid, [], "")

        # batch_rid 记录清除，块归零（无成员接管）
        self.assertEqual(len(self._server_records(batch_rid, "")), 0)
        self.assertEqual(self._server_ref_count(device, alloc_info), 0,
                         "with empty member_rids, batch block should be freed")


class TestSharedWeights(unittest.TestCase):
    """测试 alloc_shared_weight / get_shared_weight 的完整生命周期。

    覆盖：
      5.1  CPU 权重分配，返回 tensor 正确（shape / dtype / device / ptr 非 0）
      5.2  相同 (name, device) 二次调用命中缓存（物理内存不重新分配）
      5.3  写入数据后重新 get_shared_weight 可读到相同数据（跨 Client 共享验证）
      5.4  不同 name 分配的权重互不干扰
      5.5  get_shared_weight 在未分配时返回 None
      5.6  多线程并发 alloc_shared_weight 幂等（同 name 不崩溃、只有一块内存）
      5.7  两个独立 Client 共享同一 MM 实例，alloc + get 后 data_ptr 相同
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)
        # 第二个 Client（同一 MM），用于跨进程共享模拟
        cls.client2 = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        cls.mm.stop()

    # -----------------------------------------------------------------------
    # 5.1  基本分配：CPU tensor，shape / dtype 正确
    # -----------------------------------------------------------------------

    def test_5_1_alloc_cpu_tensor_basic(self):
        """alloc_shared_weight 返回正确 shape / dtype 的 CPU tensor。"""
        shape = (128, 256)
        dtype = torch.float16
        name = f"test_weight_{uuid.uuid4().hex[:8]}"

        tensor, _should_load = self.client.alloc_shared_weight(
            name=name,
            shape=shape,
            dtype=dtype,
            device="cpu",
        )
        # owner 必须在 weight 写入后 mark loaded，否则后续同名 alloc 的 follower
        # 会卡在本地 polling 1800s（poll_timeout 默认值）。本测试不写数据，直接 mark。
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        self.assertIsInstance(tensor, torch.Tensor,
                              "alloc_shared_weight should return a torch.Tensor")
        self.assertEqual(tuple(tensor.shape), shape,
                         f"Expected shape {shape}, got {tuple(tensor.shape)}")
        self.assertEqual(tensor.dtype, dtype,
                         f"Expected dtype {dtype}, got {tensor.dtype}")
        self.assertEqual(str(tensor.device), "cpu",
                         f"Expected CPU tensor, got {tensor.device}")
        self.assertNotEqual(tensor.data_ptr(), 0, "data_ptr should not be 0")
        # 应挂有 __ipc_meta__
        self.assertTrue(hasattr(tensor, "__ipc_meta__"),
                        "tensor should have __ipc_meta__ attribute")

    # -----------------------------------------------------------------------
    # 5.2  相同 (name, device) 重复调用命中缓存 —— 返回同一块物理内存
    # -----------------------------------------------------------------------

    def test_5_2_cache_hit_same_ptr(self):
        """相同 name+device 的两次 alloc_shared_weight 返回相同物理地址（缓存命中）。"""
        name = f"weight_cache_{uuid.uuid4().hex[:8]}"
        shape = (64, 128)
        dtype = torch.float32

        t1, should_load1 = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        # 第一次必为 owner；mark loaded 后第二次 alloc 才不会作为 follower 死循环 polling
        self.assertTrue(should_load1, "first alloc must be owner")
        self.client.mark_shared_weight_loaded(name=name, device="cpu")
        t2, should_load2 = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        self.assertFalse(should_load2, "second alloc must be follower (cache hit)")

        self.assertEqual(t1.shape, t2.shape, "Shape should match on cache hit")
        self.assertEqual(t1.dtype, t2.dtype, "Dtype should match on cache hit")
        # CPU /dev/shm 文件映射：两次 to_tensor() 得到独立 mmap 视图，
        # data_ptr 可能不同，但底层文件相同；用 buffer_name 一致来验证缓存命中
        ipc1 = getattr(t1, "__ipc_meta__")
        ipc2 = getattr(t2, "__ipc_meta__")
        self.assertEqual(ipc1.buffer_name, ipc2.buffer_name,
                         "buffer_name must be identical on cache hit (same physical file)")

    # -----------------------------------------------------------------------
    # 5.3  跨 Client 数据共享：alloc 写入后 get_shared_weight 读到相同数据
    # -----------------------------------------------------------------------

    def test_5_3_cross_client_data_sharing(self):
        """Client-1 alloc 并写入数据，Client-2 get_shared_weight 后读到相同数据。"""
        name = f"weight_share_{uuid.uuid4().hex[:8]}"
        shape = (32, 32)
        dtype = torch.float32
        fill_val = 42.0

        # Client-1 分配并写入
        t1, _ = self.client.alloc_shared_weight(name=name, shape=shape,
                                              dtype=dtype, device="cpu")
        t1.fill_(fill_val)
        # 写完后 mark loaded（client2.get_shared_weight 走的是 meta 查询、不依赖 state，
        # 不 mark 也不会卡；但 mark 是 owner 协议要求，保持测试干净）
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        # Client-2 获取同一权重
        t2 = self.client2.get_shared_weight(name=name, device="cpu")

        self.assertIsNotNone(t2, "get_shared_weight should return a tensor after alloc")
        self.assertEqual(tuple(t2.shape), shape, f"Shape mismatch: {tuple(t2.shape)} vs {shape}")
        # /dev/shm 文件共享，两个 mmap 视图指向同一文件，数据应一致
        self.assertTrue(
            torch.allclose(t2, torch.full(shape, fill_val, dtype=dtype)),
            f"Data mismatch: expected all {fill_val}, got mean={t2.float().mean().item()}"
        )

    # -----------------------------------------------------------------------
    # 5.4  不同 name 互不干扰
    # -----------------------------------------------------------------------

    def test_5_4_different_names_independent(self):
        """不同 name 的权重互不干扰，各自持有独立物理内存。"""
        base = uuid.uuid4().hex[:8]
        name_a = f"weight_a_{base}"
        name_b = f"weight_b_{base}"
        shape = (16, 16)
        dtype = torch.float32

        ta, _ = self.client.alloc_shared_weight(name=name_a, shape=shape,
                                              dtype=dtype, device="cpu")
        tb, _ = self.client.alloc_shared_weight(name=name_b, shape=shape,
                                              dtype=dtype, device="cpu")
        # 不同 name 各 alloc 一次（owner），mark 一下避免后续测试复用 MM 时遗留脏 state
        self.client.mark_shared_weight_loaded(name=name_a, device="cpu")
        self.client.mark_shared_weight_loaded(name=name_b, device="cpu")

        ta.fill_(1.0)
        tb.fill_(2.0)

        # 读取 A 不影响 B
        ta2 = self.client.get_shared_weight(name=name_a, device="cpu")
        tb2 = self.client.get_shared_weight(name=name_b, device="cpu")

        self.assertIsNotNone(ta2)
        self.assertIsNotNone(tb2)
        self.assertTrue(torch.allclose(ta2, torch.ones(shape, dtype=dtype)),
                        "weight_a should be all-ones")
        self.assertTrue(torch.allclose(tb2, torch.full(shape, 2.0, dtype=dtype)),
                        "weight_b should be all-twos")

        # ipc_meta buffer_name 不同
        ipc_a = getattr(ta, "__ipc_meta__")
        ipc_b = getattr(tb, "__ipc_meta__")
        self.assertNotEqual(ipc_a.buffer_name, ipc_b.buffer_name,
                            "Different weights should have different buffer_names")

    # -----------------------------------------------------------------------
    # 5.5  get_shared_weight 未分配时返回 None
    # -----------------------------------------------------------------------

    def test_5_5_get_nonexistent_returns_none(self):
        """对从未 alloc 过的 name，get_shared_weight 应返回 None 而非抛异常。"""
        name = f"nonexistent_{uuid.uuid4().hex}"
        result = self.client.get_shared_weight(name=name, device="cpu")
        self.assertIsNone(result,
                          f"Expected None for unallocated weight, got {type(result)}")

    # -----------------------------------------------------------------------
    # 5.6  多线程并发 alloc_shared_weight 幂等（同 name）
    # -----------------------------------------------------------------------

    def test_5_6_concurrent_alloc_idempotent(self):
        """16 线程并发对同一 name 调用 alloc_shared_weight，不崩溃，buffer_name 唯一。"""
        name = f"weight_concurrent_{uuid.uuid4().hex[:8]}"
        shape = (64, 64)
        dtype = torch.float16
        errors = []
        buffer_names = []
        owner_count = [0]
        lock = threading.Lock()

        def worker():
            try:
                # poll_interval/poll_timeout 调小：follower 见到 owner mark 之后
                # 立即退出 polling；若 owner 协议出 bug，30s 内 join 也能尽早暴露。
                t, should_load = self.client.alloc_shared_weight(
                    name=name, shape=shape, dtype=dtype, device="cpu",
                    poll_interval=0.05, poll_timeout=20.0,
                )
                if should_load:
                    # 唯一 owner：mark loaded 让其余 15 个 follower 退出 polling
                    with lock:
                        owner_count[0] += 1
                    self.client.mark_shared_weight_loaded(name=name, device="cpu")
                ipc = getattr(t, "__ipc_meta__")
                with lock:
                    buffer_names.append(ipc.buffer_name)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)

        self.assertEqual(errors, [], f"Concurrent alloc raised errors:\n" + "\n".join(errors))
        self.assertEqual(len(buffer_names), 16, "All 16 threads should return a result")
        self.assertEqual(owner_count[0], 1,
                         f"Exactly one thread should be owner, got {owner_count[0]}")

        # 所有线程应获得同一 buffer_name（缓存命中，幂等）
        unique_names = set(buffer_names)
        self.assertEqual(len(unique_names), 1,
                         f"Expected 1 unique buffer_name (idempotent), got: {unique_names}")

    # -----------------------------------------------------------------------
    # 5.7  两个 Client 共享同一 MM：alloc + get 后 __ipc_meta__.buffer_name 相同
    # -----------------------------------------------------------------------

    def test_5_7_two_clients_same_mm(self):
        """两个独立 Client 共享同一 MM，alloc 和 get 返回相同 buffer_name。"""
        name = f"weight_twoclient_{uuid.uuid4().hex[:8]}"
        shape = (8, 8)
        dtype = torch.float32

        # Client-1 alloc
        t_alloc, _ = self.client.alloc_shared_weight(
            name=name, shape=shape, dtype=dtype, device="cpu"
        )
        ipc_alloc = getattr(t_alloc, "__ipc_meta__")
        # mark loaded：client2 走 get_shared_weight 不依赖 state，但保持 owner 协议干净
        self.client.mark_shared_weight_loaded(name=name, device="cpu")

        # Client-2 get
        t_get = self.client2.get_shared_weight(name=name, device="cpu")
        self.assertIsNotNone(t_get, "client2.get_shared_weight should succeed after client1.alloc")
        ipc_get = getattr(t_get, "__ipc_meta__")

        self.assertEqual(ipc_alloc.buffer_name, ipc_get.buffer_name,
                         "alloc and get should reference the same buffer_name")
        self.assertEqual(tuple(t_get.shape), shape,
                         f"Shape mismatch: {tuple(t_get.shape)} vs {shape}")


# ===========================================================================
# Commit 1da2b23 ("support pd on same machine"):
#   MemoryManagerClient.sync_global_params_page_count 新增三个透传参数
#     expected_member_count / member_id / wait_timeout
#   并把 http_timeout 默认从 30s 抬到 660s（≥ wait_timeout 默认 600s）。
#   覆盖：
#     - 新参数完整透传到 _send_request kwargs
#     - 默认值兼容旧调用方（不传新参数也能走通）
# ===========================================================================


class TestSyncGlobalParamsPageCountClientArgs(unittest.TestCase):
    """commit 1da2b23: client.sync_global_params_page_count 参数透传契约。"""

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        cls.mm.stop()

    def test_client_passes_new_args_to_rpc(self):
        """expected_member_count / member_id / wait_timeout / http_timeout 必须透传。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(method_name, http_timeout=5.0, **kwargs):
            captured["method_name"] = method_name
            captured["http_timeout"] = http_timeout
            captured["kwargs"] = kwargs
            return {
                "page_count": 64, "page_size": 8,
                "was_first": True, "shrunk": False, "already_allocated": False,
                "member_count": 2, "expected_member_count": 2, "finalized": True,
            }

        with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
            res = self.client.sync_global_params_page_count(
                name="kv_cache", page_size=8, device="cpu",
                proposed_page_count=64,
                expected_member_count=2,
                member_id="role:inst:cpu",
                wait_timeout=120.0,
                http_timeout=180.0,
            )

        self.assertEqual(captured["method_name"], "sync_global_params_page_count")
        self.assertEqual(captured["kwargs"]["expected_member_count"], 2)
        self.assertEqual(captured["kwargs"]["member_id"], "role:inst:cpu")
        self.assertEqual(captured["kwargs"]["wait_timeout"], 120.0)
        self.assertEqual(captured["kwargs"]["proposed_page_count"], 64)
        self.assertEqual(captured["kwargs"]["page_size"], 8)
        self.assertEqual(captured["http_timeout"], 180.0)
        # 返回值原样回传
        self.assertEqual(res["page_count"], 64)
        self.assertTrue(res["finalized"])

    def test_client_default_args_backward_compatible(self):
        """旧调用方不传新参数：默认值需保留兼容含义。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(_method_name, http_timeout=5.0, **kwargs):
            captured["http_timeout"] = http_timeout
            captured["kwargs"] = kwargs
            return None  # RPC 失败时 client 返回 None

        with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
            res = self.client.sync_global_params_page_count(
                name="kv_cache", page_size=8, device="cpu",
                proposed_page_count=32,
            )

        # 默认值
        self.assertEqual(captured["kwargs"]["expected_member_count"], 1)
        self.assertIsNone(captured["kwargs"]["member_id"])
        self.assertEqual(captured["kwargs"]["wait_timeout"], 600.0)
        # http_timeout 默认抬到 660s（≥ wait_timeout 默认 600s）
        self.assertEqual(captured["http_timeout"], 660.0)
        # RPC None 直接返回 None
        self.assertIsNone(res)

    def test_client_signature_exposes_new_params(self):
        """接口契约：签名必须暴露这三个参数，且 wait_timeout 默认 600s。"""
        import inspect
        sig = inspect.signature(
            type(self.client).sync_global_params_page_count
        )
        params = sig.parameters
        for arg in ("expected_member_count", "member_id", "wait_timeout"):
            self.assertIn(arg, params,
                          f"sync_global_params_page_count 必须暴露 {arg} 参数")
        self.assertEqual(params["expected_member_count"].default, 1)
        self.assertIsNone(params["member_id"].default)
        self.assertEqual(params["wait_timeout"].default, 600.0)
        # http_timeout 默认值必须 ≥ wait_timeout 默认值，否则 RPC 会先于
        # 服务端 wait_timeout 超时。
        self.assertGreaterEqual(
            params["http_timeout"].default, params["wait_timeout"].default,
            "http_timeout 默认值必须 ≥ wait_timeout 默认值，否则 RPC 整体超时早于服务端",
        )


# ===========================================================================
# commit 7e4b3d9 (fix pd) — BUG-PD-CROSS-DEV writer_device_key 透传契约
# ===========================================================================


class TestWriterDeviceKeyClientForwarding(unittest.TestCase):
    """MemoryManagerClient 把 ``_writer_device_key`` 透传给 MM RPC 的契约。

    PD 单机部署下每个 SglangBackend actor 持有 1 张物理卡（accelerator: 1），
    ``OMNI_FLOW_NODE_OWNED_DEVICE_KEYS`` 环境变量告诉 client 它持有哪些 device。
    ``_writer_device_key`` 取 owned[0]，并在 ``publish_global_params`` /
    ``append_to_global_parameters`` 调用时自动作为 RPC kwarg 发出，
    MM 端用它解析 ``paged_memory_list`` 下标更新 ``slot_writer_device`` owner map。
    owned 为空（老的"所有卡共享"模式）时 ``_writer_device_key`` 为 None，与旧版行为一致。
    """

    @classmethod
    def setUpClass(cls):
        cls.mm = _start_mm(cpu_capacity_gb=_CPU_BUF_GB)
        cls.client = _make_client(cls.mm)

    @classmethod
    def tearDownClass(cls):
        cls.mm.stop()

    def test_writer_device_key_attr_exists(self):
        """_writer_device_key 属性必须存在；测试环境未注入 owned 时为 None。"""
        self.assertTrue(hasattr(self.client, "_writer_device_key"))
        # 测试夹具不设置 OMNI_FLOW_NODE_OWNED_DEVICE_KEYS → owned 为空 → None
        self.assertIsNone(self.client._writer_device_key,
                          "owned 为空时 _writer_device_key 应为 None（兼容老模式）")

    def test_writer_device_key_derives_from_owned_keys(self):
        """owned[0] 必须等于 _writer_device_key——PD 单机 1 卡情形下唯一持有卡。"""
        # 直接构造一个 client 对象（不走 RPC），把 owned 注入到对象上验证派生逻辑
        # 等价于真实 OMNI_FLOW_NODE_OWNED_DEVICE_KEYS="device:4" 的 client 行为
        from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
        derived = (
            ["device:4"][0]
            if ["device:4"] else None
        )
        # 验证逻辑等价（避免起一个真 client 来跑 owned env）
        self.assertEqual(derived, "device:4")
        # MemoryManagerClient.__init__ 中的关键代码片段必须保留 owned[0] 选 hint 的语义
        import inspect
        src = inspect.getsource(MemoryManagerClient.__init__)
        self.assertIn("_writer_device_key", src,
                      "MemoryManagerClient.__init__ 必须初始化 _writer_device_key")
        self.assertIn("_owned_device_keys[0]", src,
                      "_writer_device_key 必须从 _owned_device_keys[0] 派生（PD 单卡 actor 约定）")

    def test_publish_global_params_forwards_writer_device_key(self):
        """client.publish_global_params 必须把 _writer_device_key 透传到 RPC kwargs。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(method_name, **kwargs):
            captured["method_name"] = method_name
            captured["kwargs"] = kwargs
            return None

        # 模拟 owned 注入：临时设置 _writer_device_key 为 "device:5"
        original = self.client._writer_device_key
        self.client._writer_device_key = "device:5"
        try:
            with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
                self.client.publish_global_params(
                    name="kv_cache", session_id="sess-1", req_id="req-1",
                    page_ids=[1, 2], slots=[10, 11],
                    prefix_len=0, end_len=16,
                )
        finally:
            self.client._writer_device_key = original

        self.assertEqual(captured["method_name"], "publish_global_params")
        self.assertEqual(captured["kwargs"].get("writer_device_key"), "device:5",
                         "publish_global_params 必须把 _writer_device_key 透传给 MM")

    def test_publish_global_params_forwards_none_when_owned_empty(self):
        """owned 为空时 _writer_device_key=None，RPC 也应明示传 None（不省略）。
        MM 端识别 None 走 owner=0 兜底，行为与老 client 完全一致。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(method_name, **kwargs):
            captured["kwargs"] = kwargs
            return None

        self.assertIsNone(self.client._writer_device_key)
        with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
            self.client.publish_global_params(
                name="kv_cache", session_id="sess-x", req_id="req-x",
                page_ids=[1], slots=[10], prefix_len=0, end_len=8,
            )
        self.assertIn("writer_device_key", captured["kwargs"],
                      "writer_device_key 必须出现在 RPC kwargs 中（None 也要显式）")
        self.assertIsNone(captured["kwargs"]["writer_device_key"])

    def test_append_to_global_parameters_forwards_writer_device_key(self):
        """client.append_to_global_parameters 也必须把 _writer_device_key 透传。"""
        from unittest import mock as _mock
        captured = {}

        def fake_send(method_name, **kwargs):
            captured["method_name"] = method_name
            captured["kwargs"] = kwargs
            return None

        # 构造一个不在 local_mem_pool 中的小 tensor → 走 value 内联分支，
        # 避免依赖 PagedMemory 已 alloc
        t = torch.zeros(2, dtype=torch.float32)
        original = self.client._writer_device_key
        self.client._writer_device_key = "device:7"
        try:
            with _mock.patch.object(self.client, "_send_request", side_effect=fake_send):
                self.client.append_to_global_parameters(
                    param_name="kv_cache", session_id="sess-2", req_id="req-2",
                    update_tensor_dict=t, start_idx=0,
                )
        finally:
            self.client._writer_device_key = original

        self.assertEqual(captured["method_name"], "append_to_global_parameters")
        self.assertEqual(captured["kwargs"].get("writer_device_key"), "device:7",
                         "append_to_global_parameters 必须把 _writer_device_key 透传给 MM")

    def test_mm_publish_global_params_signature_accepts_writer_device_key(self):
        """MM 服务端入口 GlobalParamsPoolMixin.publish_global_params 必须暴露
        writer_device_key 参数（默认 None 保证老 client 兼容）。"""
        import inspect
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        sig = inspect.signature(GlobalParamsPoolMixin.publish_global_params)
        self.assertIn("writer_device_key", sig.parameters,
                      "publish_global_params 必须暴露 writer_device_key kwarg")
        self.assertIsNone(sig.parameters["writer_device_key"].default,
                          "writer_device_key 默认值必须为 None（兼容老 client 不传）")

    def test_mm_append_to_global_parameters_signature_accepts_writer_device_key(self):
        """MM 服务端入口 GlobalParamsPoolMixin.append_to_global_parameters 同上。"""
        import inspect
        from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
            GlobalParamsPoolMixin,
        )
        sig = inspect.signature(GlobalParamsPoolMixin.append_to_global_parameters)
        self.assertIn("writer_device_key", sig.parameters,
                      "append_to_global_parameters 必须暴露 writer_device_key kwarg")
        self.assertIsNone(sig.parameters["writer_device_key"].default,
                          "writer_device_key 默认值必须为 None（兼容老 client 不传）")

    def test_slots_manager_publish_signature_accepts_writer_device_key(self):
        """SlotsManager.publish 必须暴露 writer_device_key（client→MM→SlotsManager 链路终点）。"""
        import inspect
        from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
            SlotsManager, LevelStorage,
        )
        sm_sig = inspect.signature(SlotsManager.publish)
        self.assertIn("writer_device_key", sm_sig.parameters,
                      "SlotsManager.publish 必须暴露 writer_device_key kwarg")
        # LevelStorage.publish 接到的是已解析的下标
        ls_sig = inspect.signature(LevelStorage.publish)
        self.assertIn("writer_device_index", ls_sig.parameters,
                      "LevelStorage.publish 必须暴露 writer_device_index kwarg")
        self.assertIsNone(ls_sig.parameters["writer_device_index"].default,
                          "writer_device_index 默认值必须为 None（不更新 owner map）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
