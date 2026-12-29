// Portable validation for deferred R16 triangle-list joins and render state.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "xenia/gpu/d3d12/bound_triangle.h"
#include "xenia/gpu/d3d12/guest_swap_window.h"
#include "xenia/gpu/d3d12/repeat_draw.h"

namespace {
using xe::gpu::d3d12::BoundTriangle;
using xe::gpu::d3d12::NeedsQueryScale;
using xe::gpu::d3d12::TargetsStillBound;

struct Target {
  int state;
};

void CheckModes() {
  // Reference the old actions exactly, including a new submission opened
  // during an attempted draw, early returns and configuration changes.
  using xe::gpu::d3d12::GuestSwapWindow;
  std::mt19937 random(72654);
  GuestSwapWindow window;
  uint32_t flags = 0;
  uint32_t tested = 0;
  uint64_t sum = 0;
  auto charge = [&] {
    window.modes.Charge(window.draws, flags & 1, flags & 2, flags & 4,
                        flags & 8, flags & 16, flags & 32);
  };
  for (uint32_t report = 0; report < 256; ++report) {
    window.StartNext();
    std::array<uint64_t, 6> expected{};
    uint64_t marked = 0, base[5]{}, old[5]{};
    for (uint32_t frame = 0; frame < 120; ++frame) {
      const uint32_t draws = random() % 256;
      for (uint32_t i = 0; i < draws; ++i) {
        ++tested;
        ++window.draws;
        for (uint32_t bit = 0; bit != 6; ++bit) {
          expected[bit] += (flags >> bit) & 1;
        }
        const uint32_t action = random();
        if (!(action & 31)) {
          charge();
          flags = random() & 63;
        }
        if ((action & 96) == 0) continue;
        if (action & 256) {
          ++marked;
          for (auto& n : old) ++n;
        } else {
          for (uint32_t k = 0; k < 5; ++k) {
            if (action & (512u << k)) {
              ++old[k];
              ++base[k];
            }
            const uint64_t mask = (256u << (k % 3)) - 1;
            assert(((old[k] & mask) == 1) ==
                   (((base[k] + marked) & mask) == 1));
          }
        }
      }
      charge();
      charge();
      const auto& m = window.modes;
      const std::array<uint64_t, 6> got = {
          m.compact, m.fast, m.stream, m.triangles, m.resident, m.priority};
      assert(got == expected && m.previous == window.draws);
      for (uint32_t k = 0; k < 5; ++k) assert(old[k] == base[k] + marked);
      flags = random() & 63;
    }
    sum += window.modes.batches;
  }
  assert(sum < tested / 8);
  std::printf("PASS %u draw attempts, matching mode totals and audit positions\n",
              tested);
}

void CheckTargets() {
  Target slots[5]{};
  Target changed{2};
  const Target* bound[5]{};
  Target* next[5]{};
  uint32_t checked = 0;
  for (uint32_t mask = 0; mask < 32; ++mask) {
    for (uint32_t dirty = 0; dirty < 32; ++dirty) {
      for (int stale = -1; stale < 5; ++stale) {
        for (int i = 0; i < 5; ++i) {
          slots[i].state = dirty & (1u << i) ? 0 : i ? 2 : 1;
          next[i] = mask & (1u << i) ? &slots[i] : nullptr;
          bound[i] = (i == stale) ? &changed : next[i];
        }
        for (int valid = 0; valid < 2; ++valid) {
          bool ready = TargetsStillBound(
              valid != 0, bound, next, [](const Target& target, bool depth) {
                return target.state == (depth ? 1 : 2);
              });
          assert(ready == (valid && stale < 0 && !(mask & dirty)));
          ++checked;
        }
      }
    }
  }
  // Check all outcomes of the original query normalization and segment split.
  for (uint32_t flags = 0; flags < 8; ++flags) {
    for (uint32_t a = 0; a <= 16; ++a) {
      for (uint32_t b = 0; b <= 16; ++b) {
        const bool active = flags & 1, segment = flags & 2, fake = flags & 4;
        const uint32_t expected = fake || !active ? a : b;
        const bool split = !fake && active && segment && a && a != b;
        bool call = NeedsQueryScale(active, a, b);
        assert((call && !fake ? b : a) == expected);
        assert(bool(call && !fake && segment && a && a != b) == split);
      }
    }
  }
  std::printf("PASS %u target states, 2312 query changes\n", checked);
}

void CheckEdges() {
  using Tail = BoundTriangle::Tail;
  for (uint32_t n : {0u, 1u, 2u, 3u, 4u, 6u, 65532u, 65535u, UINT32_MAX}) {
    for (uint32_t m : {0u, 1u, 2u, 3u, 4u, 6u, 65532u, 65535u, UINT32_MAX}) {
      for (uint32_t first : {0u, 11u, 268435450u, 268435453u, UINT32_MAX - 2}) {
        for (uint32_t bindings = 0; bindings <= 5; ++bindings) {
          for (size_t published = 0; published <= 40; published += 8) {
            for (int distance = -1; distance <= 1; ++distance) {
              const uint32_t start = first + n + distance;
              const uint64_t total = uint64_t(n) + m;
              const bool join = !bindings && n && m && !(n % 3) && !(m % 3) &&
                                !distance && total <= UINT16_MAX &&
                                first + total <= 268435456 && published <= 8;
              std::array<uint64_t, 6> words = {
                  7, 63, BoundTriangle::Draw(n, first), 256, 2049, 99};
              const auto old = words;
              Tail tail{8, 40};
              assert(!tail.Extend(words.data(), 48, published, 8, m, start, bindings));
              assert(words == old);
              assert(tail.Extend(words.data(), 40, published, 8, m, start, bindings) == join);
              if (join) {
                assert(words[2] == BoundTriangle::Draw(uint32_t(total), first));
                words[2] = old[2];
              }
              assert(words == old);
              tail = {};
              assert(!tail.Extend(nullptr, 0, 0, 8, m, start, 0));
            }
          }
        }
      }
    }
  }
  std::puts("PASS adjacency, published prefixes, command boundaries, counts and overflows");
}

struct Triangle {
  uint32_t first, pass;
  std::array<uint64_t, 5> roots;
  bool operator==(const Triangle&) const = default;
};

struct Replay {
  uint32_t pass = 0;
  std::array<uint64_t, 5> roots{};
  std::vector<Triangle> tris;
  void SetGraphicsRootConstantBufferView(uint32_t slot, uint64_t address) {
    assert(slot < roots.size());
    roots[slot] = address;
  }
  void DrawIndexedInstanced(uint32_t n, uint32_t instances, uint32_t start,
                            int32_t base, uint32_t id) {
    assert(instances == 1 && !base && !id);
    for (uint32_t i = 0; i + 2 < n; i += 3) {
      tris.push_back({start + i, pass, roots});
    }
  }
};

void CheckStreams() {
  std::mt19937 rng(3478);
  uint32_t joined = 0, checked = 0;
  for (uint32_t batch = 0; batch < 2048; ++batch) {
    Replay ref, actual;
    BoundTriangle::Tail tail{};
    std::vector<uint64_t> stream, published;
    uint32_t cursor = 0;
    const bool ready = (batch % 9) != 0;
    for (int draw = 0; draw < 192; ++draw) {
      if (!(rng() % 11)) {
        ++ref.pass;
        stream.push_back(0);
      }
      if (!(rng() % 7)) published = stream;
      if (!(rng() % 3)) cursor = uint32_t(rng() & 65535);
      uint32_t count = (rng() % 7) ? 3 * (1 + rng() % 47) : 8;
      uint32_t updates = rng() % 2 ? rng() % 6 : 0;
      const size_t begin = stream.size() * 8;
      if (tail.Extend(stream.data(), begin, published.size() * 8, 8, count,
                      cursor, updates)) {
        ++joined;
      } else {
        stream.push_back(1 + updates);
        stream.push_back(BoundTriangle::Draw(count, cursor));
        for (uint32_t j = 0; j < updates; ++j) {
          uint64_t address = uint64_t(rng()) << 8;
          ref.SetGraphicsRootConstantBufferView(j, address);
          stream.push_back(address | j);
        }
        tail = {begin, stream.size() * 8};
      }
      if (ready) ref.DrawIndexedInstanced(count, 1, cursor, 0, 0);
      assert(std::equal(published.begin(), published.end(), stream.begin()));
      cursor += count;
      ++checked;
    }
    for (size_t i = 0; i < stream.size();) {
      const uint32_t words = uint32_t(stream[i++]);
      if (!words) {
        ++actual.pass;
        continue;
      }
      assert(words <= 6 && words <= stream.size() - i);
      BoundTriangle::Execute(&actual, stream.data() + i, words, ready);
      i += words;
    }
    assert(actual.tris == ref.tris && actual.roots == ref.roots);
  }
  assert(joined > 20000 && checked == 393216);
  std::printf("PASS %u input draws, %u joins, identical triangle order and root state\n",
              checked, joined);
}
}  // namespace

int main() {
  CheckModes();
  CheckTargets();
  CheckEdges();
  CheckStreams();
}
