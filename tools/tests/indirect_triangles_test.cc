// Verify the exact indirect command payload and the fallback boundaries.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

#include "xenia/gpu/d3d12/bound_triangle.h"
#include "xenia/gpu/d3d12/indirect_triangles.h"

namespace {
using xe::gpu::d3d12::BoundTriangle;
using Batch = xe::gpu::d3d12::IndirectTriangles;

struct Draw {
  Batch::Views views;
  uint32_t count, instances, start;
  int32_t base;
  uint32_t id, pad;
  bool operator==(const Draw&) const = default;
};

struct Recorded {
  Batch::Views current{};
  std::vector<Draw> calls;
  uint32_t updates = 0, executions = 0;
  void SetGraphicsRootConstantBufferView(uint32_t root, uint64_t address) {
    ++updates;
    assert(root < 7 && root != 3 && root != 4 && address && !(address & 255));
    current[root < 3 ? root : root - 2] = address;
  }
  void DrawIndexedInstanced(uint32_t n, uint32_t instances, uint32_t start,
                            int32_t base, uint32_t id) {
    calls.push_back({current, n, instances, start, base, id, 0});
  }
  void ExecuteIndirect(uint32_t* sig, uint32_t count, Batch::Arguments* buffer,
                       uint64_t offset, void* limit, uint64_t limit_offset) {
    assert(*sig < 32 && count == Batch::kDraws && offset == 512);
    assert(!limit && !limit_offset);
    ++executions;
    // Decode from the documented D3D argument layout, independently of Pack.
    const uint8_t* data = reinterpret_cast<const uint8_t*>(buffer->data());
    for (uint32_t i = 0; i < count; ++i) {
      const uint8_t* step = data;
      for (uint32_t j = 0; j < 5; ++j) {
        if (!(*sig & (1u << j))) continue;
        std::memcpy(&current[j], data, 8);
        data += 8;
      }
      uint32_t draw[6];
      std::memcpy(draw, data, sizeof(draw));
      assert(draw[1] == 1 && !draw[3] && !draw[4] && !draw[5]);
      DrawIndexedInstanced(draw[0], draw[1], draw[2], 0, 0);
      data += sizeof(draw);
      assert(size_t(data - step) == Batch::Stride(*sig));
    }
    for (uint32_t j = 0; j < 5; ++j) {
      if (*sig & (1u << j)) current[j] = 0;
    }
  }
};

void Check() {
  std::mt19937 random(77222);
  uint32_t groups = 0;
  for (int trial = 0; trial < 32768; ++trial) {
    bool ready = (trial & 1) != 0;
    Recorded old, next;
    uint32_t sig = (trial >> 1) & 31;
    old.current = next.current = {256, 512, 768, 1024, 1280};
    Batch::Pending pending;
    std::vector<uint64_t> bytes = {912, 823, 17};
    const size_t published = bytes.size() * 8;
    for (uint32_t i = 0; i < Batch::kDraws; ++i) {
      const uint32_t mask = i == uint32_t(trial / 64) % 8
                                ? sig : (random() & sig);
      const size_t first = bytes.size();
      bytes.push_back(0xBEEFu);
      const uint32_t count = 1 + random() % 65535;
      const uint32_t start = random() % (268435457 - count);
      bytes.push_back(BoundTriangle::Draw(count, start));
      for (uint32_t j = 0; j < 5; ++j) {
        if (mask & (1u << j)) {
          const uint64_t address = (uint64_t(random()) + 2) << 8;
          bytes.push_back(address | Batch::kSlots[j]);
        }
      }
      BoundTriangle::Execute(&old, bytes.data() + first + 1,
                             uint32_t(bytes.size() - first - 1), ready);
      auto shadow = old.current;
      if (!(sig & Batch::kPixel) && (trial & 64)) shadow[2] = 0;
      assert(pending.Add(first * 8, bytes.size() * 8, published, shadow, mask) ==
             (i + 1 == Batch::kDraws));
    }
    auto saved = bytes;
    auto* data = reinterpret_cast<const uint8_t*>(bytes.data());
    Batch::Arguments commands;
    commands.fill(UINT64_MAX);
    assert(pending.mask == sig);
    assert(Batch::Size(sig) == 192u + 64u * uint32_t(std::popcount(sig)));
    uint32_t updates = 0;
    assert(pending.Pack(data, bytes.size() * 8, published, 8, old.current,
                        commands, updates));
    assert(bytes == saved && updates == old.updates);
    for (size_t j = Batch::Size(sig) / 8; j < commands.size(); ++j) {
      assert(commands[j] == UINT64_MAX);
    }
    Batch::Replay(&next, &sig, &commands, 512, old.current, sig, ready);
    assert(next.current == old.current && next.updates == uint32_t(std::popcount(sig)));
    assert(next.executions == uint32_t(ready));
    assert(next.calls == old.calls);
    // The following draw must still use the prior set, including when the
    // previous pipeline wasn't ready. No binding commands follow this group.
    next.DrawIndexedInstanced(9, 1, 212, 0, 0);
    assert(next.calls.back().views == old.current);
    ++groups;
    auto fail = [&](Batch::Pending test, size_t limit, Batch::Views expected) {
      assert(!test.Pack(data, bytes.size() * 8, limit, 8, expected, commands,
                        updates));
    };
    fail(pending, published + 8, old.current);
    auto bad = pending;
    bad.mask ^= 1;
    fail(bad, published, old.current);
    bad.mask = 32;
    fail(bad, published, old.current);
    if (sig) {
      uint32_t bit = uint32_t(std::countr_zero(sig));
      auto wrong = old.current;
      wrong[bit] += 256;
      fail(pending, published, wrong);
      bad = pending;
      bad.initial[bit] |= 8;
      fail(bad, published, old.current);
      bad.initial[bit] = 0;
      fail(bad, published, old.current);
    }
    bad = pending;
    bad.offsets[3] = bytes.size() * 8 + 56;
    fail(bad, published, old.current);
    bad = pending;
    bad.offsets[1] = published + 8;
    fail(bad, published, old.current);
    bad = pending;
    bad.count = 7;
    fail(bad, published, old.current);
    if (pending.offsets[1] > published + 16) {
      for (uint32_t root : {3u, 4u, 7u, 248u}) {
        bytes[published / 8 + 2] = 256 | root;
        fail(pending, published, old.current);
      }
    }
    bytes[published / 8 + 1] = BoundTriangle::Draw(4, UINT32_MAX);
    fail(pending, published, old.current);
  }
  for (uint32_t cut = 1; cut < Batch::kDraws; ++cut) {
    for (int reason = 0; reason < 3; ++reason) {
      Batch::Pending seq;
      size_t end = 0, limit = 0;
      for (uint32_t i = 0; i < Batch::kDraws; ++i) {
        if (i == cut) {
          if (!reason) end += 16;
          if (reason == 1) limit = end;
          if (reason == 2) {
            seq.count = 0;
            end = 0;
          }
        }
        assert(!seq.Add(end, end + 16, limit, {}, 0));
        end += 16;
      }
      assert(seq.count == Batch::kDraws - cut);
    }
  }
  Batch::Pending invalid;
  assert(!invalid.Add(0, 16, 0, {}, 32) && !invalid.count);
  std::printf("PASS indirect %u groups, 32 masks, exact draws, restores and prefix guards\n", groups);
}
}  // namespace
int main() { Check(); }
