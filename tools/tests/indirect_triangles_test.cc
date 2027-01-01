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
  template <typename Buffer>
  void ExecuteIndirect(uint32_t* sig, uint32_t count, Buffer* buffer,
                       uint64_t offset, void* limit, uint64_t limit_offset) {
    assert(*sig < 32 && count >= Batch::kTail && count <= Batch::kMaxDraws);
    assert(!limit && !limit_offset);
    ++executions;
    // Decode from the documented D3D argument layout, independently of Pack.
    const uint8_t* data = reinterpret_cast<const uint8_t*>(buffer->data());
    if (sizeof(Buffer) == sizeof(Batch::Arguments)) {
      assert(count == Batch::kDraws && offset == 512);
    } else {
      assert(offset + count * Batch::Stride(*sig) <= buffer->size());
      data += offset;
    }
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
    assert(pending.PackForUpload(data, bytes.size() * 8, published, 8, old.current,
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
      assert(!test.PackForUpload(data, bytes.size() * 8, limit, 8, expected, commands,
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

void CheckExtended() {
  using Span = Batch::Span;
  std::mt19937 rng(634779);
  uint32_t total = 0;
  std::array<uint8_t, Span::kBytes + 64> buffer;
  for (uint32_t trial = 0; trial < 4096; ++trial) {
    const bool ready = (trial & 32u) != 0;
    uint32_t mask = trial % 32;
    Span page;
    assert(!page.Fits(1) && !page.Adjacent(0, 0));
    buffer.fill(0x5A);
    page.Install(buffer.data());
    const uint32_t gap = (trial < 64) ? 0 : (rng() % 7000);
    page.used = gap;
    const uint32_t offset = page.Aligned();
    assert(offset % 64 == 0 && offset >= gap);
    Recorded ref, replay;
    for (uint32_t i = 0; i < 5; ++i) ref.current[i] = (i + 1u) << 12;
    replay.current = ref.current;
    Batch::Pending pending;
    std::array<uint8_t, 512> stream{};
    size_t position = 0;
    uint32_t draws = 0;
    auto last = ref.current;
    const uint32_t stride = Batch::Stride(mask);
    for (uint32_t j = 0; j < Batch::kMaxDraws; ++j) {
      uint32_t changed = j ? mask & rng() : mask;
      uint32_t n = (rng() % 65535) + 1;
      uint32_t first = (rng() % 0x0FFF0000u);
      auto current = ref.current;
      for (uint32_t i = 0; i < 5; ++i) {
        if (changed & (1u << i)) current[i] = uint64_t(rng() | 1u) << 8;
      }
      if (j < Batch::kDraws) {
        const size_t begin = position;
        const uint64_t draw = BoundTriangle::Draw(n, first);
        position += 8;
        std::memcpy(stream.data() + position, &draw, 8);
        position += 8;
        for (uint32_t i = 0; i < 5; ++i) {
          if (!(changed & (1u << i))) continue;
          uint64_t word = current[i] | Batch::kSlots[i];
          std::memcpy(stream.data() + position, &word, 8);
          position += 8;
        }
        if (pending.Add(begin, position, 0, current, changed)) {
          assert(j + 1 == Batch::kDraws && mask == pending.mask);
          Batch::Arguments words;
          uint32_t updates = 0;
          assert(pending.PackForUpload(stream.data(), position, 0, 8, current, words, updates));
          assert(page.Fits(Batch::Size(mask)));
          std::memcpy(buffer.data() + offset, words.data(), Batch::Size(mask));
          page.Commit(40, 120, Batch::Size(mask));
          assert(page.Adjacent(120, 40));
          assert(!page.Adjacent(120, 41) && !page.Adjacent(128, 0));
          last = current;
          draws = Batch::kDraws;
        }
      } else {
        bool added = page.Append(mask, draws, last, current, changed, n, first);
        if (offset + (j + 1) * stride > Span::kBytes) {
          assert(!added);
          break;
        }
        assert(added && draws == j + 1 && last == current);
      }
      if (ready) ref.calls.push_back({current, n, 1, first, 0, 0, 0});
      ref.current = current;
    }
    assert(page.used == offset + stride * draws);
    const auto snapshot = buffer;
    const auto saved = last;
    const uint32_t count = draws;
    assert(!page.Append(mask, draws, last, last, 0, 15, 0));
    assert(snapshot == buffer && saved == last && count == draws);
    for (uint32_t i = 0; i < offset; ++i) assert(buffer[i] == 0x5A);
    for (size_t i = page.used; i < buffer.size(); ++i) assert(buffer[i] == 0x5A);
    Batch::Replay(&replay, &mask, &buffer, offset, last, mask, ready, draws);
    assert(replay.calls == ref.calls && replay.current == ref.current);
    assert(replay.executions == unsigned(ready));
    assert(replay.updates == uint32_t(std::popcount(mask)));
    total += draws;
    page.Install(nullptr);
    assert(!page.Adjacent(120, 0) && !page.Fits(1));
  }
  // Leave the prior command and all mapped bytes unchanged on any miss.
  Span page;
  page.Install(buffer.data());
  page.Commit(0, 80, Batch::Size(3));
  uint32_t n = 8;
  const auto snapshot = buffer;
  Batch::Views last{256, 512, 768, 1024, 1280};
  const auto original = last;
  auto skip = [&](uint32_t mask, uint32_t changed, Batch::Views v, uint32_t c,
                  uint32_t first) {
    assert(!page.Append(mask, n, last, v, changed, c, first));
    assert(n == 8 && buffer == snapshot && page.used == Batch::Size(3));
    assert(last == original);
  };
  skip(32, 1, last, 9, 3);
  skip(3, 4, last, 9, 3);
  skip(3, 1, last, 0, 3);
  skip(3, 1, last, 65536, 3);
  skip(3, 1, last, 9, (1u << 28) - 8);
  auto bad = last;
  bad[0] = 0;
  skip(3, 1, bad, 9, 3);
  bad[0] = 257;
  skip(3, 1, bad, 9, 3);
  bad[0] = 512;
  skip(3, 2, bad, 9, 3);
  assert(page.Append(3, n, last, original, 0, 9, (1u << 28) - 9));
  std::printf("PASS extended indirect %u draws, all masks, boundaries and exact replay\n", total);
}

void CheckPartial() {
  struct Stats {
    uint32_t appended = 0, updates = 0, bytes = 0;
  };
  std::array<uint8_t, Batch::Span::kBytes> data;
  uint32_t tested = 0;
  for (uint32_t mask = 0; mask < Batch::kMasks; ++mask) {
    for (uint32_t tail = 1; tail < Batch::kDraws; ++tail) {
      for (uint32_t blocks = 1; blocks <= 15; ++blocks) {
        Batch::Span page;
        page.Install(data.data());
        page.Commit(0, 8, Batch::Size(mask));
        Batch::Partial partial;
        Stats stats;
        uint32_t count = Batch::kDraws;
        Batch::Views live{256, 512, 768, 1024, 1280}, last = live;
        auto unexpected = [](const auto&, uint32_t) { assert(false); };
        while (count < blocks * Batch::kDraws) {
          for (uint32_t j = 0; j != 5; ++j) {
            if (mask & (1u << j)) live[j] += 256;
          }
          assert(partial.Append(page, mask, count, last, live, mask, 3,
                                3 * count, stats, unexpected));
        }
        const auto before = stats;
        const auto previous = last;
        const uint32_t checkpoint = page.used;
        std::array<Batch::Partial::Draw, Batch::kDraws> saved{};
        for (uint32_t i = 0; i < tail; ++i) {
          const uint32_t changed = mask & (5 * i + 11);
          for (uint32_t j = 0; j != 5; ++j) {
            if (changed & (1u << j)) live[j] += 768;
          }
          saved[i] = {live, changed, 3 + i * 3, 81 * i};
          assert(partial.Append(page, mask, count, last, live, changed,
                                saved[i].count, saved[i].first, stats, unexpected));
        }
        // Disturb the scratch upload to prove restoration uses CPU values.
        std::memset(data.data() + checkpoint, 0xcc, page.used - checkpoint);
        uint32_t restored = 0;
        auto check = [&](const Batch::Partial::Draw& draw, uint32_t updates) {
          assert(restored < tail);
          const auto& expected = saved[restored++];
          assert(draw.current == expected.current);
          assert(draw.first == expected.first && draw.count == expected.count);
          assert(draw.changed == expected.changed);
          assert(updates == uint32_t(std::popcount(draw.changed)));
        };
        const uint32_t changed = Batch::kAll & ~mask;
        assert(!partial.Append(page, mask, count, last, live, changed,
                               changed ? 3 : 0, 920, stats, check));
        assert(restored == tail && count == blocks * Batch::kDraws);
        assert(last == previous && page.used == checkpoint);
        assert(stats.bytes == before.bytes && stats.updates == before.updates &&
               stats.appended == before.appended);
        // Leave room for only seven draws. Do not split the next group.
        page.used = Batch::Span::kBytes - Batch::Size(mask) + 1;
        assert(!partial.Append(page, mask, count, last, previous, 0,
                               3, 9, stats, unexpected));
        assert(count == blocks * Batch::kDraws && last == previous);
        ++tested;
      }
    }
  }
  std::printf("PASS %u partial indirect boundaries, exact order and views\n", tested);
}

}  // namespace
void CheckTails() {
  constexpr uint32_t trials = 81920;
  constexpr size_t header_bytes = 8, payload_bytes = 72;
  std::mt19937 random(141733);
  uint64_t direct = 0, batched = 0, skipped = 0;
  uint32_t eligible = 0, triples = 0, quads = 0;
  uint64_t short_before = 0, short_after = 0;
  for (uint32_t trial = 0; trial < trials; ++trial) {
    const uint32_t n = 3 + trial % 5;
    uint32_t mask = (trial / 5) & 31;
    const bool ready = (trial / 160) & 1;
    const uint32_t next_mask = (trial / 320) & 31;
    Recorded before, after;
    before.current = after.current = {256, 512, 768, 1024, 1280};
    std::vector<uint64_t> seq{1, 2, 3, 4};
    Batch::Pending pending;
    const size_t start = seq.size(), published = start * 8;
    for (unsigned i = 0; i < n; ++i) {
      const size_t offset = seq.size();
      const uint32_t changed = i == (trial / 10240) % n ? mask : random() & mask;
      seq.push_back(0xBEEFu);
      seq.push_back(BoundTriangle::Draw(3 + (random() % 1000),
                                        random() % 20000));
      for (unsigned b = 0; b < 5; ++b) {
        if (changed & (1u << b))
          seq.push_back(((uint64_t(random()) + 1) << 8) | Batch::kSlots[b]);
      }
      BoundTriangle::Execute(&before, seq.data() + offset + 1,
                             uint32_t(seq.size() - offset - 1), ready);
      assert(!pending.Add(offset * 8, seq.size() * 8, published,
                          before.current, changed));
    }
    const size_t end = seq.size();
    const uint32_t updates = before.updates;
    const uint32_t roots = uint32_t(std::popcount(mask));
    const auto expected = before.current;
    const bool saves = mask ? n + updates >= 1 + roots + (n < 5 ? 8u : 6u)
                            : n >= 5;
    if (saves) assert((end - start) * 8 >= header_bytes + payload_bytes);
    assert(pending.mask == mask);
    assert(pending.TailWorthPacking(end * 8, published, header_bytes,
                                    payload_bytes) == saves);
    assert(!pending.TailWorthPacking(end * 8, published + 8, header_bytes,
                                     payload_bytes));
    assert(!pending.TailWorthPacking(end * 8 - 8, published, header_bytes,
                                     payload_bytes));
    assert(!pending.TailWorthPacking(end * 8, published, header_bytes, 4096));
    // The next draw is already recorded. A tail must not consume or move
    // any part of its header, indices or view data.
    seq.push_back(0xABCD);
    seq.push_back(BoundTriangle::Draw(45, 77));
    for (uint32_t j = 0; j < 5; ++j) {
      if (next_mask & (1u << j))
        seq.push_back(((uint64_t(random()) + 1) << 8) | Batch::kSlots[j]);
    }
    auto* stream = reinterpret_cast<const uint8_t*>(seq.data());
    auto original = seq;
    Batch::Arguments args;
    uint32_t writes;
    assert(!pending.PackForUpload(stream, end * 8, published, 8, expected, args, writes));
    assert(!pending.PackForUpload(stream, seq.size() * 8, published, 8, expected, args,
                         writes, true));
    assert(!pending.PackForUpload(stream, end * 8, published + 8, 8, expected, args,
                         writes, true));
    assert(pending.PackForUpload(stream, end * 8, published, 8, expected, args, writes,
                        true));
    assert(writes == updates && original == seq);
    std::array<uint8_t, 1024> storage{};
    std::memcpy(storage.data() + 64, args.data(), Batch::Stride(mask) * n);
    auto* following = seq.data() + end + 1;
    const uint32_t words = uint32_t(seq.size() - end - 1);
    const auto covered = Batch::BoundWrites(following, words);
    assert(covered == next_mask);
    Batch::Replay(&after, &mask, &storage, 64u, expected, mask & ~covered,
                  ready, n);
    const uint32_t reference_calls = (ready ? n : 0) + before.updates;
    const uint32_t emitted = after.executions + after.updates;
    const uint32_t avoid = uint32_t(std::popcount(mask & covered));
    assert(Batch::TailCallsSaved(end - start, 1, n, mask, ready) + avoid ==
           reference_calls - emitted);
    BoundTriangle::Execute(&before, following, words, true);
    BoundTriangle::Execute(&after, following, words, true);
    assert(after.current == before.current && after.calls == before.calls);
    if (saves && ready) {
      assert(reference_calls >= emitted + (mask ? (n < 5 ? 8u : 6u) : 4u));
      ++eligible;
      if (n < 5) {
        triples += n == 3;
        quads += n == 4;
        short_before += reference_calls;
        short_after += emitted;
      }
      direct += reference_calls;
      batched += emitted;
      skipped += avoid;
    }
  }
  assert(eligible > trials / 4 && skipped > 0);
  assert(triples && quads && short_before >= short_after + 8 * (triples + quads));
  std::printf("PASS dense tails %u triples %u quads, API calls %llu to %llu\n",
              triples, quads, (unsigned long long)short_before,
              (unsigned long long)short_after);
  uint64_t bad[] = {42, 259};
  assert(Batch::BoundWrites(bad, 2) == 0);
  assert(Batch::BoundWrites(bad, 0) == 0);
  assert(Batch::BoundWrites(bad, 7) == 0);
  std::printf("PASS tails %u runs, %u eligible with PSO, API calls %llu to %llu"
              " including %llu skipped restores\n",
              trials, eligible, (unsigned long long)direct,
              (unsigned long long)batched, (unsigned long long)skipped);
}

static void CheckSmall() {
  std::mt19937_64 rand(90);
  uint32_t accepted = 0, rejected = 0;
  constexpr uint32_t masks[] = {0, 1, 2, 3, 4, 8, 16};
  for (unsigned trial = 0; trial < 252000; ++trial) {
    const uint32_t n = 3 + trial % 6;
    const uint32_t mask = masks[(trial / 6) % 7];
    Batch::Pending pending;
    std::array<uint64_t, 72> input;
    input.fill(0xabcddcba10100101ull);
    Batch::Views final = {256, 512, 768, 1024, 1280};
    size_t cursor = 2;
    for (uint32_t i = 0; i < n; ++i) {
      const auto start = cursor;
      uint32_t changed = i == trial % n ? mask : uint32_t(rand()) & mask;
      input[cursor++] = 0;
      input[cursor++] = BoundTriangle::Draw(1 + rand() % 65535,
                                             rand() % 900000);
      for (uint32_t j = 0; j < 5; ++j) {
        if (!(changed & (1u << j))) continue;
        for (uint32_t duplicates = 1u + (rand() % 7u == 1); duplicates; --duplicates) {
          final[j] = (uint64_t(rand() & 0xffffffffu) + 1u) << 8;
          input[cursor++] = final[j] | Batch::kSlots[j];
        }
      }
      assert(cursor <= input.size());
      pending.Add(start * 8, cursor * 8, 16, final, changed);
    }
    size_t bytes = cursor * 8, published = 16;
    bool tail = n != Batch::kDraws;
    const uint32_t slot = rand() % 5;
    const uint32_t k = rand() % n;
    const uint32_t draw = uint32_t(pending.offsets[k] / 8 + 1);
    switch ((trial / 42) % 18) {
      case 0: input[draw] &= ~uint64_t(0xffffffffu); break;
      case 1: input[draw] |= 1u << 16; break;
      case 2: input[draw] |= uint64_t(1) << 61; break;
      case 3: pending.offsets[k] += rand() % 11 + 1; break;
      case 4: pending.initial[slot] ^= 1; break;
      case 5: final[slot] += 256; break;
      case 6: published += 1; break;
      case 7: pending.offsets[k] = SIZE_MAX - 3; break;
      case 8: input[draw + 1] = 0; break;
      case 9: input[draw + 1] ^= 127; break;
      case 10: --bytes; break;
      case 11: tail = !tail; break;
      case 12: pending.mask = rand() % 32; break;
    }
    const auto saved = input;
    auto* src = reinterpret_cast<const uint8_t*>(input.data());
    Batch::Arguments generic{}, optimized{};
    generic.fill(UINT64_MAX);
    optimized.fill(UINT64_MAX);
    uint32_t a = 0, b = 0;
    bool ok = pending.Pack(src, bytes, published, 8, final, generic, a, tail);
    assert(pending.PackForUpload(src, bytes, published, 8, final, optimized, b,
                                 tail) == ok);
    assert(input == saved);
    if (ok) {
      ++accepted;
      assert(a == b && generic == optimized);
    } else {
      ++rejected;
    }
  }
  assert(accepted && rejected);
  std::printf("PASS small signatures %u accepted, %u rejected, exact payloads\n",
              accepted, rejected);
}
int main() { Check(); CheckExtended(); CheckPartial(); CheckTails(); CheckSmall(); }
