// Thin C-ABI bridge over DeepSeek 3FS `vnext` `libhf3fs_kvcache.so`
// (`src/client/kvcache/lib/KvCacheLib.h`) for dynamic Rust `dlopen` integration.
//
// Build against a DeepSeek 3FS KVCache SDK release directory ($HF3FS_KVCACHE_SDK):
//   g++ -O3 -std=c++20 -shared -fPIC \
//       -I"$HF3FS_KVCACHE_SDK/include" \
//       omni_flow/data_flow/csrc/hf3fs_kvcache_c_bridge.cpp \
//       -L"$HF3FS_KVCACHE_SDK/lib" -Wl,-rpath,'$ORIGIN' -lhf3fs_kvcache \
//       -o libomni_hf3fs_kvcache_c.so

#include "KvCacheLib.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace hf3fs::kvcache::lib;

namespace {

struct ClientBox {
  std::shared_ptr<KvCacheLibClient> client;
};

struct TableBox {
  std::shared_ptr<KvCacheLibClient> client;
  std::shared_ptr<KvCacheLibTable> table;
};

struct BufBox {
  std::shared_ptr<KvCacheLibClient> client;
  std::shared_ptr<IoBufHandle> handle;
};

}  // namespace

extern "C" {

struct CBlobKey {
  const uint8_t *key_ptr;
  size_t key_len;
  const uint8_t *root_ptr;
  size_t root_len;
  uint32_t depth;
};

struct CReadReq {
  CBlobKey key;
  void *buf_handle;
  uint64_t buf_offset;
  uint64_t buf_len;
  uint64_t data_length;
};

struct CWriteReq {
  CBlobKey key;
  void *buf_handle;
  uint64_t buf_offset;
  uint64_t buf_len;
  uint64_t data_length;
};

struct COpResult {
  int32_t status;
  uint64_t data_length;
};

int hf3fs_kvcache_c_init() {
  init();
  return 0;
}

int hf3fs_kvcache_c_create_from_mgmtd(const char *launcher_path, int config_type, void **out_client) {
  if (!launcher_path || !out_client) return -1;
  auto rtype = (config_type == 1) ? RuntimeConfigType::VECACHE : RuntimeConfigType::KVCACHE;
  auto res = KvCacheLibClient::createFromMgmtd(launcher_path, rtype, std::nullopt);
  if (!res) return res.error().code_ ? res.error().code_ : -1;
  auto *box = new ClientBox{std::shared_ptr<KvCacheLibClient>(std::move(*res))};
  *out_client = box;
  return 0;
}

int hf3fs_kvcache_c_create_in_memory(int numa_nodes, void **out_client) {
  if (!out_client) return -1;
  auto client = KvCacheLibClient::createInMemory(numa_nodes > 0 ? numa_nodes : 1);
  auto *box = new ClientBox{std::shared_ptr<KvCacheLibClient>(std::move(client))};
  *out_client = box;
  return 0;
}

void hf3fs_kvcache_c_destroy_client(void *raw_client) {
  auto *box = static_cast<ClientBox *>(raw_client);
  if (!box) return;
  if (box->client) box->client->shutdown();
  delete box;
}

int hf3fs_kvcache_c_open_table(void *raw_client, const char *table_name, void **out_table) {
  auto *box = static_cast<ClientBox *>(raw_client);
  if (!box || !box->client || !table_name || !out_table) return -1;
  auto res = box->client->open_table(table_name);
  if (!res) return res.error().code_ ? res.error().code_ : -1;
  auto *tbox = new TableBox{box->client, std::shared_ptr<KvCacheLibTable>(std::move(*res))};
  *out_table = tbox;
  return 0;
}

void hf3fs_kvcache_c_close_table(void *raw_table) {
  delete static_cast<TableBox *>(raw_table);
}

int hf3fs_kvcache_c_register_io_buf(void *raw_client, uint8_t *data, size_t size, int numa_node, void **out_buf) {
  auto *box = static_cast<ClientBox *>(raw_client);
  if (!box || !box->client || !data || size == 0 || !out_buf) return -1;
  auto handle = box->client->register_io_buf(data, size, numa_node);
  if (!handle) return -1;
  *out_buf = new BufBox{box->client, std::move(handle)};
  return 0;
}

void hf3fs_kvcache_c_unregister_io_buf(void *raw_buf) {
  delete static_cast<BufBox *>(raw_buf);
}

static BlobKey to_blob_key(const CBlobKey &k) {
  return BlobKey{
      .key = SmallBytesKey(k.key_ptr, k.key_len),
      .root = SmallBytesKey(k.root_ptr, k.root_len),
      .depth = k.depth,
  };
}

int hf3fs_kvcache_c_check(void *raw_table, const CBlobKey *keys, size_t count, uint64_t timeout_us, COpResult *out) {
  auto *tbox = static_cast<TableBox *>(raw_table);
  if (!tbox || !tbox->table || (!keys && count > 0) || (!out && count > 0)) return -1;
  std::vector<BlobKey> req;
  req.reserve(count);
  for (size_t i = 0; i < count; ++i) req.push_back(to_blob_key(keys[i]));
  auto results = tbox->table->check(std::span<const BlobKey>(req.data(), req.size()), timeout_us);
  if (results.size() != count) return -1;
  for (size_t i = 0; i < count; ++i) {
    if (!results[i]) {
      out[i] = COpResult{results[i].error().code_ ? results[i].error().code_ : -1, 0};
    } else if (!results[i]->has_value()) {
      out[i] = COpResult{1, 0};
    } else {
      out[i] = COpResult{0, 0};
    }
  }
  return 0;
}

int hf3fs_kvcache_c_read(void *raw_table, const CReadReq *reqs, size_t count, uint64_t timeout_us, uint8_t read_mode, COpResult *out) {
  auto *tbox = static_cast<TableBox *>(raw_table);
  if (!tbox || !tbox->table || (!reqs && count > 0) || (!out && count > 0)) return -1;
  std::vector<ReadRequest> batch;
  batch.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto *bbox = static_cast<BufBox *>(reqs[i].buf_handle);
    if (!bbox || !bbox->handle) return -1;
    auto slice = tbox->client->sub_slice(*bbox->handle, reqs[i].buf_offset, reqs[i].buf_len);
    batch.push_back(ReadRequest{
        .key = to_blob_key(reqs[i].key),
        .buf = std::move(slice),
        .dataLength = reqs[i].data_length,
    });
  }
  ReadOptions opts = (read_mode == 1) ? ReadOptions::withoutTouch(timeout_us) : ReadOptions::withTimeout(timeout_us);
  auto results = tbox->table->read(std::span<const ReadRequest>(batch.data(), batch.size()), opts);
  if (results.size() != count) return -1;
  for (size_t i = 0; i < count; ++i) {
    if (!results[i]) {
      out[i] = COpResult{results[i].error().code_ ? results[i].error().code_ : -1, 0};
    } else if (!results[i]->has_value()) {
      out[i] = COpResult{1, 0};
    } else {
      out[i] = COpResult{0, (*results[i])->dataLength};
    }
  }
  return 0;
}

int hf3fs_kvcache_c_write(void *raw_table, const CWriteReq *reqs, size_t count, uint64_t timeout_us, COpResult *out) {
  auto *tbox = static_cast<TableBox *>(raw_table);
  if (!tbox || !tbox->table || (!reqs && count > 0) || (!out && count > 0)) return -1;
  std::vector<WriteRequest> batch;
  batch.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto *bbox = static_cast<BufBox *>(reqs[i].buf_handle);
    if (!bbox || !bbox->handle) return -1;
    auto slice = tbox->client->sub_slice(*bbox->handle, reqs[i].buf_offset, reqs[i].buf_len);
    batch.push_back(WriteRequest{
        .key = to_blob_key(reqs[i].key),
        .buf = std::move(slice),
        .dataLength = reqs[i].data_length,
    });
  }
  auto results = tbox->table->write(std::span<const WriteRequest>(batch.data(), batch.size()), timeout_us);
  if (results.size() != count) return -1;
  for (size_t i = 0; i < count; ++i) {
    out[i] = results[i] ? COpResult{0, reqs[i].data_length}
                        : COpResult{results[i].error().code_ ? results[i].error().code_ : -1, 0};
  }
  return 0;
}

int hf3fs_kvcache_c_remove(void *raw_table, const CBlobKey *keys, size_t count, uint64_t timeout_us, COpResult *out) {
  auto *tbox = static_cast<TableBox *>(raw_table);
  if (!tbox || !tbox->table || (!keys && count > 0) || (!out && count > 0)) return -1;
  std::vector<BlobKey> req;
  req.reserve(count);
  for (size_t i = 0; i < count; ++i) req.push_back(to_blob_key(keys[i]));
  auto results = tbox->table->remove(std::span<const BlobKey>(req.data(), req.size()), timeout_us);
  if (results.size() != count) return -1;
  for (size_t i = 0; i < count; ++i) {
    out[i] = results[i] ? COpResult{0, 0}
                        : COpResult{results[i].error().code_ ? results[i].error().code_ : -1, 0};
  }
  return 0;
}

}  // extern "C"
