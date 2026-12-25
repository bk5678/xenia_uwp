#ifndef XENIA_BASE_ANCHORED_TICKS_H_
#define XENIA_BASE_ANCHORED_TICKS_H_

#include <atomic>
#include <cstdint>

namespace xe {

// A single writer under the clock mutex publishes an epoch whenever the
// guest speed changes. Readers use a live platform clock, never a cached
// tick count. Sequentially consistent atomics keep the snapshot portable
// and compile to ordinary loads on x64. No per-query writes or lock traffic.
class AnchoredTicks {
 public:
  bool active() const { return sequence_.load() != 0; }

  // The caller serializes writers. The first anchor starts at initial_guest.
  // Later anchors carry the previous epoch forward at the old rate.
  template <typename Sample>
  void Publish(Sample sample, uint64_t initial_guest, uint64_t num,
               uint64_t den) {
    const auto previous = sequence_.fetch_add(1);
    auto host = sample();
    uint64_t guest = initial_guest;
    if (previous) {
      const auto base = host_.load();
      if (host < base) host = base;
      guest = At(host, base, guest_.load(), num_.load(), den_.load());
    }
    host_.store(host);
    guest_.store(guest);
    num_.store(num);
    den_.store(den);
    sequence_.fetch_add(1);
  }

  template <typename Sample>
  uint64_t Read(Sample sample) const {
    for (;;) {
      const auto seq = sequence_.load();
      if (seq & 1) continue;
      const auto host = host_.load();
      const auto guest = guest_.load();
      const auto num = num_.load();
      const auto den = den_.load();
      const auto now = sample();
      if (sequence_.load() == seq) return At(now, host, guest, num, den);
    }
  }

 private:
  static uint64_t At(uint64_t now, uint64_t base, uint64_t guest,
                     uint64_t num, uint64_t den) {
    const uint64_t delta = now > base ? now - base : 0;
    if (den == 1) return guest + delta * num;
    // Split only for very long uptimes with non-integral clock ratios.
    // Both parts of the reduced ratio are small platform clock values.
    if (num && delta > UINT64_MAX / num) {
      return guest + (delta / den) * num + (delta % den) * num / den;
    }
    return guest + delta * num / den;
  }

  std::atomic<uint64_t> sequence_{0}, host_{0}, guest_{0}, num_{1}, den_{1};
};

}  // namespace xe
#endif  // XENIA_BASE_ANCHORED_TICKS_H_
