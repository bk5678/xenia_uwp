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

}  // namespace xe::memory
#endif  // XENIA_BASE_UPLOAD_WATCH_H_
