// Actual Mooncake TLS cache: cross-thread ownership, wrap/overflow/reuse and
// thread teardown. ASan/LSan catches bad frees and objects lost during handoff.
#include "transport/transport.h"
#include "transfer_engine_c.h"
#include <cassert>
#include <cstddef>
#include <future>
#include <thread>
#include <vector>

// Check the real SDK header against the repr(C) boundary consumed by Rust.
static_assert(sizeof(transfer_request_t) == 40);
static_assert(offsetof(transfer_request_t, source) == 8);
static_assert(offsetof(transfer_request_t, target_id) == 16);
static_assert(offsetof(transfer_request_t, target_offset) == 24);
static_assert(offsetof(transfer_request_t, length) == 32);
static_assert(sizeof(transfer_status_t) == 16);
static_assert(offsetof(transfer_status_t, transferred_bytes) == 8);

// The decoder leaves fields for other protocols at their defaults. Metadata
// equality must be safe and stable when it compares those fields.
static_assert([] {
    mooncake::TransferMetadata::BufferDesc buffer;
    return buffer.addr == 0 && buffer.length == 0 && buffer.offset == 0;
}(), "default-constructed transport descriptors must have initialized scalars");

extern "C" int omniFlowSliceCounts(uint64_t *, uint64_t *);
// Expose the real protected accessor only in this test; no SDK API widening.
struct Transport : mooncake::Transport { using mooncake::Transport::getSliceCache; };
using Slice = Transport::Slice;

static std::pair<uint64_t, uint64_t> counts() {
    uint64_t allocated, freed;
    assert(omniFlowSliceCounts(&allocated, &freed) == 0);
    return {allocated, freed};
}

int main(int argc, char **) {
    if (argc > 1) {
        // Deliberately lose one object, without a pointer retained on the main
        // stack. This path must fail LSan; it is never a passing CI workload.
        std::thread([] { (void)Transport::getSliceCache().allocate(); }).join();
        const auto [allocated, freed] = counts();
        assert(allocated == freed + 1);
        return 0;
    }
    for (bool producer_exits_first : {false, true}) {
        std::promise<std::vector<Slice *>> produced;
        std::promise<void> returned;
        auto result = produced.get_future();
        auto drained = returned.get_future();
        std::thread producer([&] {
            std::vector<Slice *> slices;
            for (size_t i = 0; i < 8193; ++i)
                slices.push_back(Transport::getSliceCache().allocate());
            produced.set_value(std::move(slices));
            if (!producer_exits_first) drained.wait();
        });
        auto slices = result.get();
        if (producer_exits_first) producer.join();
        const auto before = counts();
        assert(before.first == before.second + slices.size());
        std::thread consumer([slices = std::move(slices)] {
            auto &cache = Transport::getSliceCache();
            for (auto slice : slices) cache.deallocate(slice);
            // Includes cache overflow deletion, then several ring wraparounds.
            for (size_t i = 0; i < 16385; ++i) {
                auto slice = cache.allocate();
                assert(slice->from_cache);
                cache.deallocate(slice);
            }
        });
        consumer.join();returned.set_value();
        if (!producer_exits_first) producer.join();
        const auto after = counts();
        assert(after.first == after.second);
    }
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) threads.emplace_back([] {
        auto &cache = Transport::getSliceCache();
        for (int n = 0; n < 10000; ++n) cache.deallocate(cache.allocate());
    });
    for (auto &thread : threads) thread.join();
    const auto [allocated, freed] = counts();
    assert(allocated == freed);
}
