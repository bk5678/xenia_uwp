/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_BASE_MIXER_AUDIT_H_
#define XENIA_BASE_MIXER_AUDIT_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xe::mixer_audit {

// Diagnostic only. A render callback is synchronous, but XMA completion can
// occur on another thread. Share bounds, never samples. Nothing here reads
// guest memory. The JIT observes results of instructions already executed.
constexpr uint32_t kContexts = 320, kSites = 2048;
inline std::atomic<bool> enabled{false};
inline std::atomic<uint64_t> rings[kContexts]{};
inline std::atomic<uint32_t> next_site{0};
inline thread_local bool callback = false;
// This bit controls translation only. Actual counters belong to a guest
// ThreadState, stay valid for its lifetime and are normally null.
inline thread_local bool compiling_voice = false;
inline std::atomic<bool> direct_lanes{false};
inline bool VoiceLanes() {
  return compiling_voice && direct_lanes.load(std::memory_order_relaxed);
}
inline bool ObserveOrRoute() {
  return enabled.load(std::memory_order_relaxed) ||
         direct_lanes.load(std::memory_order_relaxed);
}

enum Operation : uint32_t { kLoad = 1, kLeft, kRight, kStore };
struct Site {
  uint32_t count, present, last, operation;
  uint32_t lane = 0, changes = 0;
};

inline void Configure(bool on) {
  enabled.store(false, std::memory_order_release);
  for (auto& entry : rings) entry.store(0, std::memory_order_relaxed);
  // Code may still be cached across guest launches. Never reuse a site id.
  enabled.store(on, std::memory_order_release);
}

inline void Publish(uint32_t id, uint32_t base, uint32_t blocks,
                    uint32_t read, uint32_t write, bool stereo) {
  if (id >= kContexts) return;
  uint64_t info = 0;
  if (blocks && blocks <= 31 && read < blocks && write < blocks) {
    info = (base & 0x1FFFFFFFu) | (uint64_t(blocks) << 32) |
           (uint64_t(read) << 40) | (uint64_t(write) << 48) |
           (uint64_t(stereo) << 56);
  }
  rings[id].store(info, std::memory_order_relaxed);
}

struct Matches {
  uint32_t physical = 0, source = 0, stereo = 0, head_blocks = 0;
  uint32_t read_edge = 0, write_edge = 0;
};

// The recorded byte displacement is after the x64 emitter's E0 fixup.
// Physical A/C/E aliases share the low 29 address bits.
inline Matches Locate(uint32_t address) {
  Matches m;
  if (address < 0xA0000000u) return m;
  m.physical = 1;
  for (const auto& entry : rings) {
    const uint64_t v = entry.load(std::memory_order_relaxed);
    if (!v) continue;
    const uint32_t n = (v >> 32) & 31;
    const uint32_t delta = ((address & 0x1FFFFFFFu) - uint32_t(v)) >> 8;
    if (delta >= n) continue;
    m.source = 1;
    m.stereo = uint32_t(v >> 56);
    m.head_blocks = delta < 4;
    const uint32_t read = (v >> 40) & 31, write = (v >> 48) & 31;
    m.read_edge = read + (m.stereo ? 4 : 2) >= n;
    m.write_edge = write + (m.stereo ? 8 : 4) >= n;
    break;
  }
  return m;
}

struct Bucket {
  uint32_t samples = 0, touched = 0, visits = 0, active = 0;
  uint32_t physical = 0, source = 0, source_active = 0, stereo = 0;
  uint32_t near_zero = 0, read_edge = 0, write_edge = 0;
  uint32_t stores = 0, stores_active = 0;

  void Add(const Site& site, const Matches& m) {
    ++touched;
    if (site.operation == kStore) {
      stores += site.count;
      stores_active += site.present;
      return;
    }
    visits += site.count;
    active += site.present;
    physical += m.physical;
    source += m.source;
    source_active += m.source && site.present;
    stereo += m.stereo;
    near_zero += m.head_blocks;
    read_edge += m.read_edge;
    write_edge += m.write_edge;
  }
};

struct Totals {
  uint32_t hits[2]{}, nonempty[2]{}, frames[2]{}, direct[2]{};
  uint32_t lane[2]{}, changes[2]{};
  uint32_t type = 0;
  void Add(const Site& s, bool quiet, bool ring) {
    hits[quiet] += s.count;
    nonempty[quiet] += s.present;
    ++frames[quiet];
    direct[quiet] += ring;
    lane[quiet] += s.lane;
    changes[quiet] += s.changes;
    type = s.operation;
  }
};

struct Record {
  std::array<Site, kSites> sites{};
  std::array<Totals, kSites> totals{};
  Bucket counts[2]{};
  uint32_t callbacks = 0, submissions = 0;
  bool sampled = false;

  Site* Begin() {
    // One in sixteen, relatively prime with the 15 packet wrap cycle.
    sampled = (++callbacks & 15) == 1;
    return sampled ? sites.data() : nullptr;
  }

  bool Observe(bool quiet) {
    if (!sampled) return false;
    sampled = false;
    auto& count = counts[quiet];
    ++count.samples;
    const uint32_t n = next_site.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < kSites && i < n; ++i) {
      auto& s = sites[i];
      if (!s.count) continue;
      auto m = Locate(s.last);
      count.Add(s, m);
      totals[i].Add(s, quiet, m.source != 0);
    }
    return ++submissions >= 128;
  }

  void End() {
    if ((callbacks & 15) == 1) sites.fill({});
    sampled = false;
  }

  void ResetWindow() {
    submissions = 0;
    counts[0] = counts[1] = {};
    totals.fill(Totals{});
  }
};

struct Voice {
  Record record;
  uint32_t queries = 0, kicks = 0;
  uint32_t observed = 0, windows = 0, one_piece = 0, split = 0;
  // Compare continuous windows with those that include a very short
  // read from a physical decoder ring. Never capture a guest value.
  std::array<Totals, kSites> segments{};

  // High-frequency queries bracket guest mixing, not necessarily on the
  // thread that submits the final six output planes. Use each sampled
  // interval once. The phase walks through the 15-packet stereo period.
  bool Finish(bool kick) {
    if (kick) ++kicks;
    else ++queries;
    if (!record.sampled) return false;
    bool direct = false, partial = false;
    const auto n = next_site.load(std::memory_order_relaxed);
    for (unsigned i = 0; i < n && i < kSites; ++i) {
      const auto& s = record.sites[i];
      if (s.count && s.operation != kStore && Locate(s.last).source) {
        direct = true;
        partial |= s.count <= 2;
      }
    }
    if (direct) {
      ++(partial ? split : one_piece);
      for (unsigned i = 0; i < n && i < kSites; ++i) {
        const auto& s = record.sites[i];
        if (!s.count) continue;
        segments[i].Add(s, partial, s.operation != kStore && Locate(s.last).source);
      }
    }
    record.Observe(!direct);
    record.End();
    return ++observed == 64;
  }

  Site* Start() { return record.Begin(); }
  void ResetWindow() {
    record.ResetWindow();
    queries = kicks = observed = one_piece = split = 0;
    segments.fill(Totals{});
    ++windows;
  }
};

}  // namespace xe::mixer_audit
#endif  // XENIA_BASE_MIXER_AUDIT_H_
