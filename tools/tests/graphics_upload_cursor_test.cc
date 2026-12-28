// Standalone C++20 test. Link with ui/graphics_upload_buffer_pool.cc.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "xenia/ui/graphics_upload_buffer_pool.h"

namespace {
using Record = std::array<uint64_t, 3>;

class TestPool : public xe::ui::GraphicsUploadBufferPool {
 public:
  explicit TestPool(size_t capacity) : GraphicsUploadBufferPool(capacity) {}
  struct TestPage : Page {
    size_t id;
  };
  bool fail = false;
  size_t created = 0;
  size_t hits = 0;
  std::vector<Record> flushed;

  Page* CreatePageImplementation() override {
    if (fail) return nullptr;
    auto* page = new TestPage;
    page->id = ++created;
    return page;
  }
  void FlushPageWrites(Page* page, size_t start, size_t size) override {
    flushed.push_back({static_cast<TestPage*>(page)->id, start, size});
  }
  Record Reserve(uint64_t serial, size_t size, unsigned kind, bool fast) {
    size_t offset = 0, length = size;
    auto* before = writable_first_;
    Page* page;
    if (kind == 0) {
      page = fast ? RequestAligned<256>(serial, size, offset)
                  : Request(serial, size, 256, offset);
    } else if (kind == 1) {
      page = RequestPartial(serial, size, 64, offset, length);
    } else {
      page = Request(serial, size, 16, offset);
    }
    if (!page) return {};
    if (before == page) ++hits;
    if (page->last_submission_index_ != serial) std::abort();
    return {static_cast<TestPage*>(page)->id, offset, length};
  }
  bool Matches(const TestPool& other) const {
    auto same = [](const Page* a, const Page* b) {
      for (; a && b; a = a->next_, b = b->next_) {
        if (static_cast<const TestPage*>(a)->id !=
                static_cast<const TestPage*>(b)->id ||
            a->last_submission_index_ != b->last_submission_index_) {
          return false;
        }
      }
      return !a && !b;
    };
    return current_page_used_ == other.current_page_used_ &&
           current_page_flushed_ == other.current_page_flushed_ &&
           same(writable_first_, other.writable_first_) &&
           same(submitted_first_, other.submitted_first_) &&
           created == other.created && flushed == other.flushed;
  }
};
}  // namespace

#ifndef UPLOAD_BENCHMARK
int main() {
  std::mt19937 random(8127);
  for (size_t capacity : {4096, 32768, 2097152}) {
    TestPool ref(capacity), opt(capacity);
    uint64_t serial = 1;
    ref.fail = opt.fail = true;
    if (ref.Reserve(serial, 512, 0, false) != Record{} ||
        opt.Reserve(serial, 512, 0, true) != Record{}) std::abort();
    ref.fail = opt.fail = false;
    for (uint32_t n = 0; n < 300000; ++n) {
      if (!(n % 29)) {
        ++serial;
        if (serial > 3) {
          ref.Reclaim(serial - 3);
          opt.Reclaim(serial - 3);
        }
      }
      if (!(n % 103)) {
        ref.FlushWrites();
        opt.FlushWrites();
      }
      if (!(n % 8191)) {
        ref.ChangeSubmissionTimeline();
        opt.ChangeSubmissionTimeline();
        serial = 1;
      }
      if (!(n % 24733)) {
        ref.ClearCache();
        opt.ClearCache();
      }
      const unsigned kind = (random() & 15) ? 0 : 1 + (random() & 1);
      const size_t size = (n % 19 && !kind)
                              ? 256 * (1 + random() % 16)
                              : 1 + random() % 4096;
      if (ref.Reserve(serial, size, kind, false) !=
          opt.Reserve(serial, size, kind, true)) std::abort();
      if (!(n % 59)) {
        if (!opt.Matches(ref)) std::abort();
        opt.flushed.clear();
        ref.flushed.clear();
      }
    }
    if (!opt.Matches(ref)) std::abort();
  }
  std::puts("PASS 900000 reservations, flushes, timeline changes and reclaims");
}
#endif
