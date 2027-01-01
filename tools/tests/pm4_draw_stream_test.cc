// Standalone C++20 test, assertions enabled. No GPU or title files needed.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "xenia/gpu/pm4_draw_stream.h"

namespace {
using namespace xe::gpu;
using namespace xe::gpu::xenos;
using Words = std::vector<uint32_t>;
constexpr uint32_t Type3(uint32_t op, uint32_t count, bool predicate) {
  return 0xC0000000u | ((count - 1) << 16) | (op << 8) | uint32_t(predicate);
}
uint32_t Dma(uint32_t v) {
  reg::VGT_DRAW_INITIATOR r;
  r.value = v;
  r.source_select = SourceSelect::kDMA;
  return r.value;
}
struct Observation {
  uint32_t position = 0;
  uint32_t writes = 0;
  uint32_t draws = 0;
  uint32_t skipped = 0;
  Words calls;
  bool operator==(const Observation&) const = default;
};
Observation Stream(Words& be, uint32_t bytes, bool visible, uint32_t limit,
                   bool mutate) {
  Observation actual;
  const auto out = DrawStream::Consume(
      reinterpret_cast<uint8_t*>(be.data()), bytes, visible,
      [&](uint32_t index, uint32_t* ptr, uint32_t count) {
        ++actual.writes;
        actual.calls.insert(actual.calls.end(), {0, index, count});
        for (uint32_t i = 0; i < count; ++i) {
          actual.calls.push_back(xe::byte_swap(ptr[i]));
        }
      },
      [&](reg::VGT_DRAW_INITIATOR init, uint32_t base, reg::VGT_DMA_SIZE dma,
          bool token) {
        ++actual.draws;
        assert(actual.position <= bytes);
        actual.calls.insert(actual.calls.end(),
                            {token ? 1u : 2u, init.value, base, dma.value,
                             actual.position});
        if (mutate && actual.position + 4 <= bytes) {
          // A draw is allowed to change the next packet.
          be[actual.position / 4] = xe::byte_swap(uint32_t(0x2001));
        }
        return actual.draws < limit;
      },
      [&](uint32_t size) {
        assert(size && size <= bytes - actual.position);
        actual.position += size;
      });
  assert(out.bytes == actual.position && out.writes == actual.writes &&
         out.draws == actual.draws);
  actual.skipped = out.skipped;
  return actual;
}

void CheckOrdering() {
  std::mt19937 rng(45249);
  uint64_t calls = 0;
  for (uint32_t i = 0; i < 9000; ++i) {
    Words be;
    auto push = [&](uint32_t word) { be.push_back(xe::byte_swap(word)); };
    bool visible = (rng() & 1) != 0;
    uint32_t limit = (i % 3) ? 500 : 1 + (rng() % 10);
    uint32_t cut = rng() % 2600;
    if (!(i % 4)) cut = 65536;
    Observation expected;
    for (unsigned j = 0; j < 276; ++j) {
      uint32_t kind = rng() % 8;
      bool pred = kind != 0 && (rng() & 1);
      uint32_t first = 0;
      Words data;
      if (kind < 5) {
        const uint32_t banks[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
        uint32_t bank = rng() % 5;
        uint32_t offset = rng() % (bank >= 2 && bank < 4 ? 4 : 96);
        first = banks[bank] + offset;
        const uint32_t n = 1 + rng() % (bank >= 2 && bank < 4 ? 16 : 64);
        if (kind == 0) {
          push(first | ((n - 1) << 16));
        } else if (kind <= 2) {
          push(Type3(PM4_SET_CONSTANT, n + 1, pred));
          push((bank << 16) | offset);
        } else {
          push(Type3(kind == 3 ? PM4_SET_SHADER_CONSTANTS : PM4_SET_CONSTANT2,
                     n + 1, pred));
          push(first);
        }
        data = {0, first, n};
        for (unsigned k = 0; k < n; ++k) {
          const uint32_t w = uint32_t(rng());
          push(w);
          data.push_back(w);
        }
      } else {
        const bool token = kind & 1;
        push(Type3(token ? PM4_DRAW_INDX : PM4_DRAW_INDX_2,
                   token ? 4 : 3, pred));
        if (token) push(uint32_t(rng()));
        const uint32_t a = Dma(uint32_t(rng()));
        const uint32_t b = uint32_t(rng()), c = uint32_t(rng());
        push(a);
        push(b);
        push(c);
        data = {token ? 1u : 2u, a, b, c, uint32_t(be.size() * 4)};
      }
      if (be.size() * 4 > cut || expected.draws == limit || j >= 256) break;
      ++calls;
      expected.position = uint32_t(be.size() * 4);
      if (pred && !visible) {
        ++expected.skipped;
      } else {
        expected.calls.insert(expected.calls.end(), data.begin(), data.end());
        if (kind >= 5) {
          ++expected.draws;
        } else {
          ++expected.writes;
        }
      }
    }
    if (cut > be.size() * 4) cut = uint32_t(be.size() * 4);
    assert(Stream(be, cut, visible, limit, false) == expected);
  }
  std::printf("Checked %llu ordered packets\n",
              static_cast<unsigned long long>(calls));
}
void CheckBoundaries() {
  auto reject = [](uint32_t header, uint32_t payload = 0) {
    Words words(24, 0);
    words[0] = xe::byte_swap(header);
    words[1] = xe::byte_swap(payload);
    assert(Stream(words, 96, true, 10, false) == Observation{});
  };
  for (unsigned op = 0; op < 128; ++op) {
    if (op != PM4_DRAW_INDX && op != PM4_DRAW_INDX_2 &&
        op != PM4_SET_CONSTANT && op != PM4_SET_CONSTANT2 &&
        op != PM4_SET_SHADER_CONSTANTS && op != PM4_NOP) {
      reject(Type3(op, 4, false));
    }
  }
  for (uint32_t h : {0u, 0xCDCDCDCDu, 0x0BADF00Du, 0xFFFF0000u, 0x1FFFu,
                     0x000127FFu, 0x000147FFu, 0x000148BFu, 0x00014927u,
                     0x0000A000u, 0x80000000u, 0x40000000u}) {
    reject(h);
  }
  reject(Type3(PM4_DRAW_INDX, 3, false));
  reject(Type3(PM4_DRAW_INDX_2, 4, false));
  reject(Type3(PM4_SET_CONSTANT, 3, true), 5 << 16);
  reject(Type3(PM4_SET_CONSTANT, 1, false));
  reg::VGT_DRAW_INITIATOR other{};
  other.source_select = SourceSelect::kAutoIndex;
  reject(Type3(PM4_DRAW_INDX_2, 3, false), other.value);
  // Both draw encodings, a token, predication and a long padding packet.
  Words padding(21, 0);
  padding[0] = xe::byte_swap(Type3(PM4_NOP, 15, false));
  padding[16] = xe::byte_swap(Type3(PM4_DRAW_INDX, 2, false));
  padding[18] = xe::byte_swap(other.value);
  padding[19] = xe::byte_swap(Type3(PM4_DRAW_INDX_2, 1, true));
  padding[20] = xe::byte_swap(other.value);
  const auto visible = Stream(padding, 84, true, 3, false);
  assert(visible.position == 84 && visible.draws == 2 && visible.skipped == 1);
  assert(visible.calls == Words({1, other.value, 0, 0, 76,
                                 2, other.value, 0, 0, 84}));
  const auto hidden = Stream(padding, 84, false, 3, false);
  assert(hidden.position == 84 && hidden.draws == 1 && hidden.skipped == 2);
  assert(Stream(padding, 63, true, 3, false).position == 0);
  assert(Stream(padding, 75, true, 3, false).position == 64);
  assert(Stream(padding, 83, true, 3, false).position == 76);
  reject(Type3(PM4_DRAW_INDX, 1, false));
  other.source_select = SourceSelect::kImmediate;
  reject(Type3(PM4_DRAW_INDX_2, 1, false), other.value);
  Words be{xe::byte_swap(Type3(PM4_DRAW_INDX_2, 3, false)),
           xe::byte_swap(Dma(0x12340000)), 0, 0, 0, 0};
  for (uint32_t n = 0; n < 16; ++n) {
    assert(Stream(be, n, true, 10, false) == Observation{});
  }
  auto result = Stream(be, 24, true, 10, true);
  assert(result.writes == 1 && result.draws == 1 && result.position == 24);
}
void CheckConstantUpdates() {
  std::mt19937 random(982231);
  for (uint32_t length = 0; length <= 36; ++length) {
    for (uint32_t left = 0; left < 8; ++left) {
      for (uint32_t right = 0; right < 8; ++right) {
        for (uint32_t change = 0; change <= length; ++change) {
          Words guest(length + left), host(length + right, 0xFFFFEEA1u);
          for (uint32_t i = 0; i < length; ++i) {
            guest[left + i] = random();
            host[right + i] = xe::byte_swap(guest[left + i]);
          }
          const Words expected = host;
          if (change < length) host[right + change] ^= 0x01234567u;
          const auto before = host;
          const auto result = DrawStream::Replace(
              right ? host.data() + right : host.data(),
              left ? guest.data() + left : guest.data(), length);
          bool supported = length == 2;
#if XE_ARCH_AMD64
          supported |= length == 4 || length == 6 || length == 8;
#endif
          if (!supported) {
            assert(result == DrawStream::Update::kUnsupported && host == before);
          } else {
            assert(host == expected);
            assert(result == (change == length ? DrawStream::Update::kSame
                                              : DrawStream::Update::kChanged));
          }
        }
      }
    }
  }
  std::puts("PASS register updates, isolated changes and exact boundaries");
}
// Independent event and position expectations for the extended release path.
void CheckForwarding() {
  std::mt19937 rng(9283);
  uint64_t handoffs = 0, forwarded = 0, padded = 0;
  for (uint32_t trial = 0; trial < 8192; ++trial) {
    const bool visible = (trial & 1) != 0;
    Words data, expected, actual;
    auto push = [&](uint32_t value) { data.push_back(xe::byte_swap(value)); };
    uint32_t pad = 0, indirect = 0, skipped = 0, draws = 0, writes = 0;
    uint32_t events = 0;
    for (uint32_t i = 0; i < 64; ++i) {
      const uint32_t kind = rng() % 7;
      const bool pred = (rng() & 1) != 0;
      if (kind == 0) {
        push(rng() & 1 ? 0u : (0x80000000u | (rng() & 0x3FFFFFFFu)));
        ++pad;
      } else if (kind <= 3) {
        uint32_t op = kind == 1 ? PM4_INVALIDATE_STATE
                                 : kind == 2 ? PM4_IM_LOAD : PM4_LOAD_ALU_CONSTANT;
        if (kind == 1 && (i & 1)) op = PM4_EVENT_WRITE;
        uint32_t h = Type3(op, kind, pred);
        push(h);
        const bool reject = pred && !visible;
        if (!reject) {
          events += op == PM4_EVENT_WRITE;
          ++indirect;
          expected.insert(expected.end(), {h, uint32_t(data.size())});
        } else {
          ++skipped;
        }
        for (uint32_t j = 0; j < kind; ++j) {
          uint32_t value = rng();
          push(value);
          if (!reject) expected.push_back(value);
        }
      } else if (kind == 4) {
        uint32_t index = 0x4000u + (rng() % 512);
        uint32_t value = rng();
        push(index);
        push(value);
        expected.insert(expected.end(), {index, value});
        ++writes;
      } else if (kind == 5) {
        push(Type3(PM4_NOP, 1, pred));
        push(rng());
        ++skipped;
      } else {
        reg::VGT_DRAW_INITIATOR init{};
        init.source_select = SourceSelect::kAutoIndex;
        push(Type3(PM4_DRAW_INDX_2, 1, pred));
        push(init.value);
        if (pred && !visible) {
          ++skipped;
        } else {
          expected.insert(expected.end(), {init.value, uint32_t(data.size())});
          ++draws;
        }
      }
    }
    const uint32_t end = uint32_t(data.size());
    // Disallowed packet, malformed count, unhandled state and wrap cases.
    const uint32_t barriers[] = {
        Type3(PM4_XE_SWAP, 3, true), Type3(PM4_INDIRECT_BUFFER, 2, false),
        Type3(PM4_WAIT_REG_MEM, 6, false), Type3(PM4_SET_BIN_MASK, 2, false),
        Type3(PM4_IM_LOAD, 1, false), Type3(PM4_LOAD_ALU_CONSTANT, 2, false),
        Type3(PM4_INVALIDATE_STATE, 2, false), 0x000147FFu, 0xCDCDCDCDu,
        Type3(PM4_EVENT_WRITE, 2, false), Type3(PM4_EVENT_WRITE, 3, true),
        Type3(PM4_EVENT_WRITE_SHD, 3, false), Type3(PM4_EVENT_WRITE_EXT, 3, false),
        Type3(PM4_EVENT_WRITE_ZPD, 1, true),
        0x0BADF00Du, 0x40000000u, 0x7FFFFFFFu, Type3(PM4_DRAW_INDX, 1, false)};
    const uint32_t stop = barriers[trial % (sizeof(barriers) / 4)];
    push(stop);
    for (unsigned i = 0; i < 8; ++i) push(rng());
    uint32_t pos = 0;
    auto batch = DrawStream::Consume(
        reinterpret_cast<uint8_t*>(data.data()), uint32_t(data.size()) * 4,
        visible,
        [&](uint32_t index, uint32_t* values, uint32_t length) {
          assert(length == 1);
          actual.insert(actual.end(), {index, xe::byte_swap(*values)});
        },
        [&](reg::VGT_DRAW_INITIATOR init, uint32_t, reg::VGT_DMA_SIZE, bool token) {
          assert(!token);
          actual.insert(actual.end(), {init.value, pos});
          return true;
        },
        [&](uint32_t n) {
          assert(n && !(n & 3));
          pos += n / 4;
          assert(pos <= end);
        },
        [&](uint32_t op, uint32_t h, uint32_t count) {
          assert(pos && xe::byte_swap(data[pos - 1]) == h);
          assert(op == ((h >> 8) & 127) && pos + count <= end);
          actual.insert(actual.end(), {h, pos});
          for (uint32_t j = 0; j < count; ++j) {
            actual.push_back(xe::byte_swap(data[pos++]));
          }
          return true;
        });
    assert(pos == end && batch.bytes == 4 * end && batch.header == stop);
    assert(batch.events == events);
    assert(!batch.failed && actual == expected && batch.padding == pad &&
           batch.forwarded == indirect && batch.skipped == skipped &&
           batch.draws == draws && batch.writes == writes);
    ++handoffs;
    forwarded += indirect;
    padded += pad;
  }
  // Callback failure and a callback changing the next header are both legal.
  for (int fail = 0; fail < 2; ++fail) {
    Words commands(12, 0);
    commands[0] = xe::byte_swap(Type3(PM4_IM_LOAD, 2, false));
    uint32_t stop = Type3(PM4_INDIRECT_BUFFER, 2, false);
    uint32_t pos = 0;
    auto batch = DrawStream::Consume(
        reinterpret_cast<uint8_t*>(commands.data()), 48, true,
        [](uint32_t, uint32_t*, uint32_t) { assert(false); },
        [](auto, auto, auto, bool) { assert(false); return false; },
        [&](uint32_t bytes) { pos += bytes / 4; },
        [&](uint32_t, uint32_t, uint32_t n) {
          assert(pos == 1 && n == 2);
          pos += n;
          commands[pos] = xe::byte_swap(stop);
          return !fail;
        });
    assert(batch.failed == bool(fail) && batch.forwarded == 1 &&
           batch.header == (fail ? 0 : stop) && pos == 3 && batch.bytes == 12);
  }
  std::printf("PASS stream 524288 packets, %llu handoffs, %llu forwards, %llu padding words\n",
              static_cast<unsigned long long>(handoffs),
              static_cast<unsigned long long>(forwarded),
              static_cast<unsigned long long>(padded));
}
}  // namespace
int main() {
  CheckForwarding();
  CheckConstantUpdates();
  CheckOrdering();
  CheckBoundaries();
}
