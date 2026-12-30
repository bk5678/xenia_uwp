/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_DRAW_STREAM_H_
#define XENIA_GPU_DRAW_STREAM_H_

#include <atomic>
#include <cstdint>
#include <cstring>

namespace xe::gpu {

// The existing global critical region serializes all writers. Live page
// words are release-stored and acquire-loaded by SharedPageValidity.
// A reader seeing any part of a concurrent write also sees at least the
// opening (odd) generation. A conflict always takes the original locked
// path; never retry or spin on the GPU thread.
class PageReadEpoch {
 public:
  class Change {
   public:
    explicit Change(PageReadEpoch& owner) : owner_(owner) {
      if (!owner_.writer_depth_++) owner_.Advance();
    }
    Change(const Change&) = delete;
    Change& operator=(const Change&) = delete;
    ~Change() {
      if (!--owner_.writer_depth_) owner_.Advance();
    }

   private:
    PageReadEpoch& owner_;
  };
  uint64_t Start() const { return serial_.load(std::memory_order_acquire); }
  bool Unchanged(uint64_t begin) const {
    return !(begin & 1) && Start() == begin;
  }

 private:
  void Advance() {
    serial_.store(serial_.load(std::memory_order_relaxed) + 1,
                  std::memory_order_release);
  }
  std::atomic<uint64_t> serial_{0};
  uint32_t writer_depth_ = 0;
};

// Draw thread only. The epoch covers every change to page validity,
// including nested callbacks. A hit also requires an exact page interval
// already observed this frame. Sparse buffers use the ordinary loop.
class VertexSpanCache {
 public:
  static constexpr uint32_t kMax = 8;
  void Reset() { count_ = misses_ = 0; }
  // Discard any partially recorded ranges after a failed probe. A
  // streaming workload gets the direct loop until the next frame.
  void Discard() { count_ = 0; }
  bool TryReuse() const { return misses_ < 16; }
  uint32_t Available(uint64_t stamp) const {
    return stamp == epoch_ ? count_ : 0;
  }
  bool Same(uint32_t i, uint32_t first, uint32_t last) const {
    return keys_[i] == Key(first, last);
  }
  void Record(uint32_t i, uint32_t first, uint32_t last) {
    keys_[i] = Key(first, last);
  }
  void Publish(uint64_t stamp, uint32_t count, bool hit) {
    if (hit) {
      misses_ = 0;
    } else {
      ++misses_;
    }
    epoch_ = stamp;
    count_ = count;
  }

 private:
  static uint64_t Key(uint32_t first, uint32_t last) {
    return (uint64_t(first) << 32) | last;
  }
  uint64_t keys_[kMax] = {};
  uint64_t epoch_ = 0;
  uint32_t count_ = 0, misses_ = 0;
};

// Sparse allocation is monotonic for a shared buffer. Test its actual mask,
// including both extremes, before searching for runs of missing allocations.
inline bool ResidentInOneWord(const uint64_t* words, uint32_t first,
                              uint32_t last) {
  if (first > last || (first >> 6) != (last >> 6)) return false;
  uint64_t mask = (UINT64_MAX << (first & 63)) &
                  (UINT64_MAX >> (63 - (last & 63)));
  return (words[first >> 6] & mask) == mask;
}

// Only for plain shader data, never side-effect registers. Bounded to keep
// streaming uploads on the normal vectorized conversion path.
inline bool RepeatedShaderWords(const uint32_t* host, const void* guest,
                                uint32_t count) {
  if (!count || count > 32) return false;
  auto bytes = static_cast<const uint8_t*>(guest);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t x;
    std::memcpy(&x, bytes + 4 * i, sizeof(x));
    uint32_t converted = (x >> 24) | ((x >> 8) & 0x0000FF00u) |
                         ((x << 8) & 0x00FF0000u) | (x << 24);
    if (converted != host[i]) return false;
  }
  return true;
}
}  // namespace xe::gpu

#endif  // XENIA_GPU_DRAW_STREAM_H_
