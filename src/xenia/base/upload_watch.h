/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_BASE_UPLOAD_WATCH_H_
#define XENIA_BASE_UPLOAD_WATCH_H_

#include <bit>
#include <cstdint>

namespace xe::memory {

// The caller holds the physical heap lock and has clipped the range to the
// mapping. This only arms CPU write notifications for upload sources.
// Never remove a watch or weaken the protection of a read-watched page.
template <typename Writable, typename Protect>
inline bool TryArmUploadWatch(uint32_t first, uint32_t last,
                              uint32_t system_shift, uint32_t guest_shift,
                              uint32_t offset, uint64_t& writes, uint64_t reads,
                              Writable writable, Protect protect) {
  if (first > last || (first >> 6) != (last >> 6)) return false;
  const uint64_t requested =
      (UINT64_MAX << (first & 63)) & (UINT64_MAX >> (63 - (last & 63)));
  const uint64_t missing = requested & ~writes;
  if (!missing) return true;

  // Only share an access lookup if all of the system pages are wholly
  // inside the same guest page. In particular, don't reuse the answer for
  // a host page straddling guest pages with different permissions.
  if (first != last) {
    if (guest_shift < system_shift || system_shift >= 32 || guest_shift >= 32 ||
        (offset & ((uint32_t(1) << system_shift) - 1))) {
      return false;
    }
    const uint32_t skip = offset >> system_shift;
    const uint32_t scale = guest_shift - system_shift;
    if (first < skip ||
        ((first - skip) >> scale) != ((last - skip) >> scale)) {
      return false;
    }
  }
  if (!writable(first)) return true;
  writes |= missing;
  uint64_t fresh = missing & ~reads;
  if (fresh == requested) {
    protect(first, last - first + 1);
    return true;
  }
  while (fresh) {
    const uint32_t lo = uint32_t(std::countr_zero(fresh));
    const uint32_t count = uint32_t(std::countr_one(fresh >> lo));
    protect((first & ~63u) + lo, count);
    // Discard the emitted run. The all-ones case above has already returned.
    fresh &= ~(UINT64_MAX >> (64 - count) << lo);
  }
  return true;
}

// Keep short uploads on the existing page walk. The extra bitmap and
// boundary work only pays off with enough pages to amortize it.
inline bool UseUploadSpan(uint32_t first, uint32_t last) {
  return last >= first && last - first >= 15;
}

// Called only after the single-guest-page check declined an upload.
// Every host page must fit wholly inside one guest page. Look up a guest
// permission once, only if one of its write watches is missing. Keep the
// exact protection runs, including a single run across a bitmap boundary.
// The caller holds the heap lock for this entire operation. On refusal,
// the page bitmap and all protections are still untouched.
template <typename Block, typename Writable, typename Protect>
inline bool TryArmUploadSpan(uint32_t first, uint32_t last,
                             uint32_t system_shift, uint32_t guest_shift,
                             uint32_t offset, Block* blocks,
                             uint32_t guest_count, Writable writable,
                             Protect protect) {
  if (system_shift != 12 || guest_shift < system_shift || guest_shift >= 32 ||
      (offset & 4095) || first > last || last > (UINT32_MAX >> 12)) {
    return false;
  }
  const uint32_t skip = offset >> 12;
  const uint32_t scale = guest_shift - 12;
  if (first < skip || ((last - skip) >> scale) >= guest_count) return false;
  const uint32_t per_guest = 1u << scale;
  uint32_t open = UINT32_MAX;
  auto finish = [&](uint32_t at) {
    if (open != UINT32_MAX) {
      protect(open, at - open);
      open = UINT32_MAX;
    }
  };
  uint32_t previous = UINT32_MAX;
  bool access = false;
  for (uint32_t n = first >> 6; n <= (last >> 6); ++n) {
    Block& block = blocks[n];
    const uint32_t base = n << 6;
    const uint32_t lo = first > base ? first - base : 0;
    const uint32_t hi = last - base < 63 ? last - base : 63;
    const uint64_t mask = (UINT64_MAX << lo) & (UINT64_MAX >> (63 - hi));
    uint64_t missing = mask & ~block.notify_on_invalidation;
    if (!missing) {
      finish(base);
      continue;
    }
    uint64_t accepted = 0;
    if (!scale) {
      // One-to-one 4 KiB mapping. No repeated host-to-guest range math.
      while (missing) {
        const uint32_t bit = uint32_t(std::countr_zero(missing));
        if (writable(base + bit - skip)) accepted |= uint64_t(1) << bit;
        missing &= missing - 1;
      }
    } else {
      while (missing) {
        const uint32_t page = base + uint32_t(std::countr_zero(missing));
        const uint32_t guest = (page - skip) >> scale;
        if (guest != previous) {
          access = writable(guest);
          previous = guest;
        }
        const uint32_t end = ((guest + 1) * per_guest) + skip - base;
        const uint64_t part = end >= 64 ? missing :
                              missing & ((uint64_t(1) << end) - 1);
        if (access) accepted |= part;
        missing &= ~part;
      }
    }
    block.notify_on_invalidation |= accepted;
    uint64_t fresh = accepted & ~block.notify_on_read;
    if (!(fresh & 1)) finish(base);
    while (fresh) {
      const uint32_t begin = uint32_t(std::countr_zero(fresh));
      const uint32_t count = uint32_t(std::countr_one(fresh >> begin));
      if (open == UINT32_MAX) open = base + begin;
      if (begin + count == 64) break;
      finish(base + begin + count);
      fresh &= UINT64_MAX << (begin + count);
    }
  }
  finish(last + 1);
  return true;
}

}  // namespace xe::memory
#endif  // XENIA_BASE_UPLOAD_WATCH_H_
