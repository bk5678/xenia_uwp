/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Standalone CPU test. Build with C++20, assertions enabled and -Isrc.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "xenia/gpu/pm4_register_run.h"

namespace {
using xe::gpu::RegisterRun;
using xe::gpu::RegisterRunBudget;

constexpr uint32_t kBanks[][2] = {
    {0x2000, 0x2800}, {0x4000, 0x4800}, {0x4800, 0x48C0}, {0x4900, 0x4928}};

struct Result {
  RegisterRun run{};
  uint32_t first = 0;
  uint32_t words = 0;
};

Result TestOne(uint32_t header, uint32_t field, uint32_t bytes,
               uint32_t skew = 0) {
  alignas(16) std::array<uint32_t, 8> data = {xe::byte_swap(header),
                                              xe::byte_swap(field)};
  assert(bytes + skew <= sizeof(data));
  Result result;
  result.run = RegisterRun::Consume(
      header, reinterpret_cast<uint8_t*>(data.data()) + skew, bytes,
      [&](uint32_t first, uint32_t* ptr, uint32_t words) {
        assert(!result.words && words);
        assert(ptr == data.data() + ((header >> 30) ? 2 : 1));
        result.first = first;
        result.words = words;
      });
  return result;
}

void CheckRegisterBanks() {
  for (uint32_t i = 0; i < 65536; ++i) {
    for (uint32_t n = 1; n <= 6; ++n) {
      bool expected = false;
      for (const auto& bank : kBanks) {
        if (i >= bank[0] && i + n <= bank[1]) expected = true;
      }
      for (uint32_t op : {0u, 0x55u, 0x56u}) {
        const uint32_t header = op ? 0xC0000000u | (op << 8) | (n << 16)
                                   : i | ((n - 1) << 16);
        const uint32_t bytes = 4 * (n + (op ? 2 : 1));
        const Result r = TestOne(header, i, bytes);
        assert(bool(r.run.bytes) == expected);
        if (expected) {
          assert(r.run.packets == 1 && r.run.bytes == bytes);
          assert(r.first == i && r.words == n);
          assert(RegisterRun::Candidate(header));
          assert(!TestOne(header, i, bytes - 1).run.bytes);
        }
        if (op) assert(!TestOne(header | 1, i, bytes).run.packets);
      }
    }
  }
}

void CheckTypedConstants() {
  constexpr uint32_t bases[] = {0x4000, 0x4800, 0x4900, 0x4908, 0x2000};
  constexpr uint32_t counts[] = {2048, 192, 40, 32, 2048};
  for (uint32_t type = 0; type < 256; ++type) {
    for (uint32_t i = 0; i < 2048; ++i) {
      const auto r = TestOne(0xC0012D00u, (type << 16) | i, 12);
      assert(bool(r.run.bytes) == (type < 5 && i < counts[type]));
      if (r.run.bytes) assert(r.first == bases[type] + i && r.words == 1);
    }
  }
}

void CheckFallback() {
  for (uint32_t header : {0u, 0xCDCDCDCDu, 0x0BADF00Du, 0x80000000u,
                          0x40000000u, 0xC0032200u, 0xC0022F00u, 0xC0012D01u,
                          0xC0002D00u, 0x0000A000u, 0x00000578u, 0x00001925u,
                          0x000048C0u, 0x00004928u, 0x3FFF2000u}) {
    assert(!TestOne(header, 0, 28).run.packets);
  }
  assert(!TestOne(0x2000, 1, 16, 1).run.bytes);
  assert(!RegisterRun::Supported(0x2000, 0));
  assert(!RegisterRun::Supported(0xFFFFFFFFu, 2));

  std::vector<uint32_t> batch;
  for (uint32_t i = 0; i < 131; ++i) {
    batch.push_back(xe::byte_swap(0x00002000u));
    batch.push_back(xe::byte_swap(i));
  }
  uint32_t seen = 0;
  auto count = [&](uint32_t first, uint32_t* data, uint32_t words) {
    assert(first == 0x2000 && words == 1 && xe::byte_swap(*data) == seen);
    ++seen;
  };
  auto* start = reinterpret_cast<uint8_t*>(batch.data());
  const uint32_t bytes = uint32_t(batch.size()) * 4;
  auto run = RegisterRun::Consume(0x2000, start, bytes, count);
  assert(run.bytes == 1024 && run.packets == 128 && seen == 128);
  auto rest = RegisterRun::Consume(0x2000, start + run.bytes,
                                   bytes - run.bytes, count);
  assert(rest.packets == 3 && seen == 131);

  batch[4] = xe::byte_swap(0xC0032200u);
  seen = 0;
  run = RegisterRun::Consume(0x2000, start, bytes, count);
  assert(run.packets == 2 && run.bytes == 16 && seen == 2);
}

void CheckCooldown() {
  RegisterRunBudget b;
  b.EndFrame(true, 100, 460, 105);
  assert(b.Allow());
  b.EndFrame(true, 200, 560, 205);
  for (uint32_t i = 0; i < 7; ++i) {
    assert(!b.Allow());
    b.ResetCounters();
    b.EndFrame(false, 0, 0, 0);
  }
  assert(b.Allow());
  b.EndFrame(true, 100, 401, 200);
  assert(b.Allow());
  b.EndFrame(true, 200, 801, 450);
  assert(!b.Allow());
}
}  // namespace

int main() {
  CheckRegisterBanks();
  CheckTypedConstants();
  CheckFallback();
  CheckCooldown();
  std::puts("PASS register banks, typed constants, fallback and cooldown");
}
