/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_
#define XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xe::gpu::d3d12 {

// Only consecutive, already validated bound triangle records can participate.
// Keep the direct records untouched until an entire indirect group is ready.
struct IndirectTriangles {
  static constexpr uint32_t kDraws = 8;
  static constexpr uint32_t kTail = 3;
  static constexpr uint32_t kNoChanges = 5;
  static constexpr uint32_t kShortMinimumCallsSaved = 8;
  static constexpr uint32_t kTailMinimumCallsSaved = 6;
  static constexpr bool ShortSignature(uint32_t mask, bool tail) {
    return mask <= 3 || (mask == 4 && !tail) || mask == 8 || mask == 16;
  }
  static constexpr uint32_t kSlots[] = {0, 1, 2, 5, 6};
  using Views = std::array<uint64_t, 5>;

  static constexpr uint32_t kMasks = 1u << 5;
  static constexpr uint32_t kAll = kMasks - 1;
  static constexpr uint32_t kPixel = 1u << 2;

  // Each command contains just the root addresses modified in this group,
  // then DRAW_INDEXED and four padding bytes. A whole group is 64-byte
  // aligned even when no root changes. Unused bytes never reach the GPU.
  static constexpr uint32_t Stride(uint32_t mask) {
    return 24 + 8 * uint32_t(std::popcount(mask));
  }
  static constexpr uint32_t Size(uint32_t mask) { return kDraws * Stride(mask); }
  using Arguments = std::array<uint64_t, kDraws * 8>;

  // The new tail lives entirely in the current command list's upload page.
  // Reserve one span for multiple signatures. A signature starts at a fresh
  // cache line, but its arguments must be tightly packed, at its exact stride.
  static constexpr uint32_t kMaxDraws = 128;
  struct Span {
    static constexpr uint32_t kBytes = 8192;
    uint8_t* data = nullptr;
    uint32_t used = 0;
    size_t begin = 0, end = 0;

    uint32_t Aligned() const { return (used + 63u) & ~63u; }
    bool Fits(uint32_t size) const {
      return data && used <= kBytes && size <= kBytes - Aligned();
    }
    void Install(uint8_t* p) {
      data = p;
      used = 0;
      begin = end = 0;
    }
    void Commit(size_t from, size_t to, uint32_t bytes) {
      begin = from;
      end = to;
      used = Aligned() + bytes;
    }
    bool Adjacent(size_t cursor, size_t published) const {
      // Check ownership before looking up the old command in the stream.
      return data && end == cursor && begin < end && published <= begin;
    }

    // Only extend the last complete indirect group in the unpublished suffix.
    // Any state, fence, query, upload barrier, or other command ends the run.
    // Keep the same signature. Previously bound addresses absent from it
    // must stay bound, and untouched slots in it must retain their values.
    bool Append(uint32_t mask, uint32_t& count, Views& last,
                const Views& current, uint32_t changed, uint32_t n,
                uint32_t first) {
      if (!data || mask >= kMasks || (changed & ~mask) ||
          count < kDraws || count >= kMaxDraws || !n || n > UINT16_MAX ||
          uint64_t(first) + n > (uint64_t(1) << 28)) {
        return false;
      }
      const uint32_t stride = Stride(mask);
      if (used > kBytes - stride) return false;
      uint64_t words[8];
      uint64_t* p = words;
      for (uint32_t bits = mask; bits; bits &= bits - 1) {
        const uint32_t slot = uint32_t(std::countr_zero(bits));
        const uint64_t address = current[slot];
        if (!address || (address & 255) ||
            (!(changed & (1u << slot)) && address != last[slot])) {
          return false;
        }
        *p++ = address;
      }
      *p++ = uint64_t(n) | (uint64_t(1) << 32);
      *p++ = first;
      *p = 0;
      // All rejection points precede the first write. Never read back
      // a mapped GPU upload or touch another command's storage.
      std::memcpy(data + used, words, stride);
      used += stride;
      ++count;
      last = current;
      return true;
    }
  };

  // Preserve the original groups of eight. Taking the first few draws
  // of a group and then encountering a different signature could otherwise
  // leave up to seven direct calls in place of one indirect call.
  struct Partial {
    struct Draw {
      Views current;
      uint32_t changed, count, first;
    };
    Views previous{};
    Draw records[kDraws - 1]{};

    // Only for an adjacent, unpublished command. Keep a CPU copy of at
    // most seven draws. The GPU upload is write-only, even on rollback.
    template <typename Stats, typename Restore>
    bool Append(Span& span, uint32_t mask, uint32_t& draws, Views& last,
                const Views& current, uint32_t changed, uint32_t n,
                uint32_t first, Stats& stats, Restore restore) {
      if (!span.data || mask >= kMasks || draws < kDraws || draws >= kMaxDraws) {
        return false;
      }
      const uint32_t tail = draws % kDraws;
      if (!tail) {
        // Never start a partial group that cannot fit in this span.
        if ((changed & ~mask) || span.used > Span::kBytes - Size(mask)) {
          return false;
        }
        previous = last;
      }
      if (!span.Append(mask, draws, last, current, changed, n, first)) {
        if (tail) {
          // No intervening publication, barrier or other draw. Rebuild
          // direct records in their original order so the caller can
          // offer the new draw and still batch a complete group.
          const uint32_t bytes = tail * Stride(mask);
          draws -= tail;
          last = previous;
          span.used -= bytes;
          stats.bytes -= bytes;
          stats.appended -= tail;
          for (uint32_t i = 0; i < tail; ++i) {
            const auto& draw = records[i];
            const uint32_t updates = uint32_t(std::popcount(draw.changed));
            stats.updates -= updates;
            restore(draw, updates);
          }
        }
        return false;
      }
      if (tail + 1 < kDraws) records[tail] = {current, changed, n, first};
      ++stats.appended;
      stats.updates += uint32_t(std::popcount(changed));
      stats.bytes += Stride(mask);
      return true;
    }
  };

  struct Pending {
    uint32_t count = 0;
    uint32_t mask = 0;
    size_t offsets[kDraws + 1]{};
    Views initial{};

    // A gap means there was a state change, query, barrier or other command.
    // Published bytes are owned by the replay worker even if it hasn't read
    // them yet. Never read or compact across that boundary.
    bool Add(size_t begin, size_t end, size_t published, const Views& current,
             uint32_t changed) {
      if (count && (count == kDraws || offsets[count] != begin ||
                    published > offsets[0])) {
        count = 0;
      }
      if (published > begin || begin >= end || changed >= kMasks) {
        count = 0;
        return false;
      }
      if (!count) {
        initial = current;
        mask = 0;
        offsets[0] = begin;
      }
      mask |= changed;
      offsets[++count] = end;
      return count == kDraws;
    }

    // Only at a proven break in adjacency. Never shorten an existing run
    // of eight to speculate on where the next state change might be.
    bool TailWorthPacking(size_t bytes, size_t published, size_t header,
                          size_t replacement) const {
      if (count < kTail || count >= kDraws || mask >= kMasks ||
          offsets[0] < published || offsets[count] > bytes ||
          offsets[0] >= offsets[count]) return false;
      const size_t extent = offsets[count] - offsets[0];
      const size_t base = count * (header + sizeof(uint64_t));
      if (extent < base || extent < header + replacement) return false;
      // A zero-view run has no restore calls or CBV payload. Measurements
      // that include packing and upload writes favor even five of these.
      if (!mask) return count >= kNoChanges && extent == base;
      if ((extent - base) % sizeof(uint64_t)) return false;
      const size_t updates = (extent - base) / sizeof(uint64_t);
      // A short group must repay both the command and every root restore.
      // Reject sparse groups even if the replacement happens to fit.
      const uint32_t roots = uint32_t(std::popcount(mask));
      if (updates < roots || updates > 5 * count) return false;
      const uint32_t minimum = count < kNoChanges ? kShortMinimumCallsSaved
                                                  : kTailMinimumCallsSaved;
      return count + updates >= 1u + roots + minimum;
    }

    // These are the common small signatures. Keep the public memory format
    // identical. Validate the entire pending extent and the final bindings,
    // even though all source records were generated by this same producer.
    template <uint32_t Bits>
    bool PackSmall(const uint8_t* stream, size_t bytes, size_t published,
                   size_t header, const Views& current, Arguments& out,
                   uint32_t& updates, bool tail) const {
      static_assert(Bits < kMasks && (std::popcount(Bits) <= 1 || Bits == 3));
      constexpr auto width = std::popcount(Bits);
      constexpr uint32_t a = Bits ? uint32_t(std::countr_zero(Bits)) : 0u;
      constexpr uint32_t b = Bits == 3 ? 1u : 0u;
      if ((tail ? count < kTail || count >= kDraws : count != kDraws) ||
          mask != Bits || offsets[0] < published || offsets[count] != bytes) {
        return false;
      }
      uint64_t v0 = initial[a], v1 = initial[b];
      if constexpr (width) {
        if (!v0 || (v0 & 255)) return false;
      }
      if constexpr (width == 2) {
        if (!v1 || (v1 & 255)) return false;
      }
      uint32_t used = 0;
      updates = 0;
      uint64_t* dest = out.data();
      size_t begin = offsets[0];
      for (uint32_t i = 0; i < count; ++i) {
        const size_t end = offsets[i + 1];
        if (end > bytes || begin >= end || end - begin <= header) return false;
        const size_t length = end - begin - header;
        if ((length & 7) || length > 48) return false;
        const uint8_t* p = stream + begin + header;
        uint64_t draw;
        std::memcpy(&draw, p, 8);
        const uint32_t n = uint32_t(draw);
        const uint32_t first = uint32_t(draw >> 32);
        if (!n || n > UINT16_MAX || uint64_t(first) + n > (uint64_t(1) << 28))
          return false;

        if constexpr (!width) {
          if (length != 8) return false;
        } else {
          for (size_t j = 8; j < length; j += 8) {
            uint64_t word;
            std::memcpy(&word, p + j, 8);
            const uint64_t address = word & ~uint64_t(255);
            if (!address) return false;
            if (uint8_t(word) == kSlots[a]) {
              v0 = address;
              used |= 1u << a;
            } else if (width == 2 && uint8_t(word) == kSlots[b]) {
              v1 = address;
              used |= 1u << b;
            } else {
              return false;
            }
            ++updates;
          }
          *dest++ = v0;
          if constexpr (width == 2) *dest++ = v1;
        }
        *dest++ = uint64_t(n) | (uint64_t(1) << 32);
        *dest++ = first;
        *dest++ = 0;
        begin = end;
      }
      return used == Bits && (!width || v0 == current[a]) &&
             (width != 2 || v1 == current[b]);
    }

    bool PackForUpload(const uint8_t* stream, size_t bytes, size_t published,
                       size_t header, const Views& current, Arguments& out,
                       uint32_t& updates, bool tail = false) const {
      switch (mask) {
        case 0:
          return PackSmall<0>(stream, bytes, published, header, current, out,
                              updates, tail);
        case 1:
          return PackSmall<1>(stream, bytes, published, header, current, out,
                              updates, tail);
        case 2:
          return PackSmall<2>(stream, bytes, published, header, current, out,
                              updates, tail);
        case 3:
          return PackSmall<3>(stream, bytes, published, header, current, out,
                              updates, tail);
        case 4:
          // With five to seven pixel-only draws, the generic packer was
          // faster in all three packing + recording comparisons.
          if (tail) return Pack(stream, bytes, published, header, current, out,
                                updates, true);
          return PackSmall<4>(stream, bytes, published, header, current, out,
                              updates, false);
        case 8:
          return PackSmall<8>(stream, bytes, published, header, current, out,
                              updates, tail);
        case 16:
          return PackSmall<16>(stream, bytes, published, header, current, out,
                               updates, tail);
        default:
          return Pack(stream, bytes, published, header, current, out, updates,
                      tail);
      }
    }

    // Read the original command data, never the GPU upload mapping. A
    // neighboring draw may have extended an index count in place. Every
    // binding touched in a record is applied before that draw.
    bool Pack(const uint8_t* stream, size_t bytes, size_t published,
              size_t header, const Views& current, Arguments& out,
              uint32_t& updates, bool tail = false) const {
      if ((tail ? count < kTail || count >= kDraws : count != kDraws) ||
          mask >= kMasks || offsets[0] < published ||
          offsets[count] != bytes) return false;
      Views views = initial;
      // A depth-only draw can leave the pixel constants dirty. If the
      // group never binds them, no address is required or sent to D3D.
      for (uint32_t bits = mask; bits; bits &= bits - 1) {
        uint64_t v = views[std::countr_zero(bits)];
        if (!v || (v & 255)) return false;
      }
      uint64_t* dest = out.data();
      uint32_t used = 0;
      updates = 0;
      for (uint32_t i = 0; i < count; ++i) {
        size_t begin = offsets[i], end = offsets[i + 1];
        if (end > bytes || begin >= end || end - begin <= header) return false;
        const size_t length = end - begin - header;
        if ((length & 7) || length > 6 * sizeof(uint64_t)) return false;
        const uint8_t* p = stream + begin + header;
        uint64_t draw;
        std::memcpy(&draw, p, sizeof(draw));
        for (size_t j = 8; j < length; j += 8) {
          uint64_t word;
          std::memcpy(&word, p + j, sizeof(word));
          uint32_t root = uint32_t(word & 255);
          uint32_t slot = root <= 2 ? root : root - 2;
          uint64_t address = word & ~uint64_t(255);
          if (!address || slot >= views.size() || kSlots[slot] != root) {
            return false;
          }
          used |= 1u << slot;
          views[slot] = address;
          ++updates;
        }
        const uint32_t n = uint32_t(draw);
        const uint32_t first = uint32_t(draw >> 32);
        if (!n || n > UINT16_MAX || uint64_t(first) + n > (uint64_t(1) << 28)) {
          return false;
        }
        for (uint32_t bits = mask; bits; bits &= bits - 1) {
          *dest++ = views[std::countr_zero(bits)];
        }
        // Little-endian command layout on D3D12 hosts.
        *dest++ = uint64_t(n) | (uint64_t(1) << 32);
        *dest++ = first;
        *dest++ = 0;
      }
      if (used != mask) return false;
      for (uint32_t bits = mask; bits; bits &= bits - 1) {
        uint32_t slot = uint32_t(std::countr_zero(bits));
        if (views[slot] != current[slot]) return false;
      }
      return true;
    }
  };

  // The replacement keeps the original record length. Every word after
  // all headers and draw arguments was a direct SetGraphicsRootCBV call.
  // With no PSO the reference still restores bindings, but neither path
  // issues a draw. Account for that at actual command-list replay.
  static uint32_t TailCallsSaved(size_t words, size_t header_words,
                                 uint32_t count, uint32_t mask, bool ready) {
    if (count < kTail || count >= kDraws || mask >= kMasks) return 0;
    const size_t fixed = (1 + header_words) * count;
    if (words < fixed || words - fixed > count * 5) return 0;
    const uint32_t writes = uint32_t(words - fixed);
    const uint32_t restores = uint32_t(std::popcount(mask));
    if (writes < restores) return 0;
    return writes - restores + (ready ? count - 1 : 0);
  }

  // A following bound triangle updates these roots before any draw, even
  // with an unresolved PSO. Only inspect the already published range.
  static uint32_t BoundWrites(const uint64_t* record, uint32_t words) {
    if (!words || words > 6) return 0;
    uint32_t written = 0;
    for (uint32_t i = 1; i < words; ++i) {
      const uint32_t root = uint32_t(record[i] & 255);
      const uint32_t slot = root <= 2 ? root : root - 2;
      if (slot >= 5 || kSlots[slot] != root ||
          !(record[i] & ~uint64_t(255))) return 0;
      written |= 1u << slot;
    }
    return written;
  }

  template <typename List, typename Signature, typename Buffer>
  static void Replay(List* list, Signature* signature, Buffer* buffer,
                     uint64_t offset, const Views& last, uint32_t mask,
                     bool drawable, uint32_t count = kDraws) {
    if (drawable) {
      list->ExecuteIndirect(signature, count, buffer, offset, nullptr, 0);
    }
    // ExecuteIndirect resets root views in the signature. The direct
    // stream leaves the last set bound, also when the PSO isn't ready.
    for (uint32_t bits = mask; bits; bits &= bits - 1) {
      uint32_t i = uint32_t(std::countr_zero(bits));
      list->SetGraphicsRootConstantBufferView(kSlots[i], last[i]);
    }
  }
};

static_assert(IndirectTriangles::Size(IndirectTriangles::kAll) ==
              sizeof(IndirectTriangles::Arguments));
static_assert(IndirectTriangles::Size(0) == 192);

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_INDIRECT_TRIANGLES_H_
