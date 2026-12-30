// Standalone C++20 tests for the host playback clock and queue feedback.
// No audio device, game data or recordings are used.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia/apu/render_queue.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <thread>

using xe::apu::RenderQueue;

struct Load {
  const char* name;
  unsigned period_ms;
  unsigned work;
  unsigned jitter;
  unsigned spike;
  unsigned every;
  unsigned missing;
  unsigned ratio = 100;
};

struct Replay {
  uint64_t consumed = 0, missing = 0, passes = 0, starving = 0;
  uint64_t submitted = 0, checks = 0, sum = 0, duration_us = 0;
  uint64_t held = 0;
  unsigned peak = 0;
  void Add(const Replay& other) {
    consumed += other.consumed;
    missing += other.missing;
    passes += other.passes;
    starving += other.starving;
    submitted += other.submitted;
    checks += other.checks;
    sum += other.sum;
    duration_us += other.duration_us;
    held += other.held;
    peak = std::max(peak, other.peak);
  }
};

// The mixer runs on its own clock, independently of the guest worker. Packet
// tags check order and lifetime even when the pass ends halfway into a packet.
Replay Run(const Load& load, uint32_t seed, uint32_t target) {
  std::mt19937 rng(seed);
  RenderQueue queue;
  queue.Configure(target);
  const uint64_t period = load.period_ms * 1000;
  const unsigned nominal = 533300 / load.ratio;
  const unsigned count = 48 * load.period_ms * load.ratio / 100;
  uint64_t next_pass = rng() % period;
  unsigned available = 0, offset = 0;
  int slots = 64;
  bool playing = false;
  uint64_t due = 0, now = 0, next_tag = 0, read_tag = 0;
  unsigned callbacks = 0;
  Replay out;
  std::array<uint64_t,64> tags{};
  auto mix = [&] {
    if (!playing) return;
    ++out.passes;
    unsigned need = count;
    while (need && available) {
      assert(tags[read_tag % tags.size()] == read_tag);
      auto n = std::min(256u - offset, need);
      need -= n;
      offset += n;
      out.consumed += n;
      if (offset == 256) {
        ++read_tag;
        --available;
        ++slots;
        assert(slots <= 64);
        if (target) queue.Completed();
        offset = 0;
      }
    }
    queue.ProcessingPass(need * 24);
    out.missing += need;
    if (need) ++out.starving;
  };
  auto advance = [&](uint64_t t) {
    assert(t >= now);
    while (next_pass <= t) {
      mix();
      next_pass += period;
    }
    now = t;
  };
  while (now < 120000000) {
    if (target) assert(available == queue.depth());
    if (target) queue.TryRefill(now, 400, due);
    const uint64_t fire = std::max(now, due > 400 ? due - 400 : 0);
    if (!target) due = std::max(due, now) + nominal;
    advance(fire + rng() % load.jitter);
    bool pump = true;
    if (target) {
      auto base = std::max(now, due);
      pump = queue.Schedule(nominal, now, due);
      assert(due >= base + nominal * 3 / 10);
      assert(due <= base + nominal * 12 / 10);
      assert(!queue.urgent() || (pump && queue.depth() < 9));
    }
    if (!pump) {
      ++out.held;
      continue;
    }
    if (!target && !slots) continue;
    if (!target) --slots;
    ++callbacks;
    unsigned execution = 100 + rng() % load.work;
    if (load.every && callbacks % load.every == 0) execution += load.spike;
    advance(now + execution);
    if (load.missing && callbacks % load.missing == 0) continue;
    if (target) {
      assert(slots > 0);
      --slots;
    }
    assert(available < 64);
    if (playing) {
      out.sum += available * 256 - offset;
      ++out.checks;
    }
    tags[next_tag % tags.size()] = next_tag;
    ++next_tag;
    ++out.submitted;
    bool start = target ? queue.Submitted(available, now) : true;
    ++available;
    out.peak = std::max(out.peak, available);
    if (target) {
      assert(slots + int(available) == 64);
      assert(start == (next_tag == queue.prime()));
    }
    if (start) playing = true;
    RenderQueue::Stats s;
    if (queue.TakeStats(s)) {
      assert(s.frames == 1024 && s.low <= s.high);
      assert(s.avg_x100 >= s.low * 100 && s.avg_x100 <= s.high * 100);
      assert(!s.errors && s.max_gap_us > 0 && s.elapsed_us > 0);
      assert(s.decisions >= s.frames && s.unanswered <= s.decisions &&
             s.rescues <= s.decisions - s.unanswered);
    }
  }
  out.duration_us = now;
  assert(out.consumed + out.missing == count * out.passes);
  assert(out.consumed + available * 256 - offset == out.submitted * 256);
  if (target) assert(out.peak <= target + 4 && out.submitted > 8000);
  return out;
}

// Exercise the worker decision with a real previous submission, including
// re-selection after a wake event, lost responses and a depleted mixer.
void TestRefill() {
  constexpr uint64_t tick = 5333, slack = 400;
  RenderQueue queue;
  uint64_t due = 1800;
  assert(!queue.TryRefill(500, slack, due) && due == 1800);
  queue.Configure(24);
  for (unsigned i = 0; i < 8; ++i) queue.Submitted(i, 100 + 100 * i);
  assert(!queue.TryRefill(900, slack, due) && due == 1800);
  for (unsigned i = 0; i < 6; ++i) queue.Completed();
  assert(queue.Schedule(tick, 1800, due) && due == 3399 && queue.urgent());
  assert(!queue.TryRefill(1900, slack, due) && due == 3399);
  queue.Submitted(2, 2100);
  auto reject = [&](uint64_t now, uint64_t deadline) {
    uint64_t selected = deadline;
    assert(!queue.TryRefill(now, slack, selected) && selected == deadline);
  };
  reject(2000, due);                 // clock moved backwards
  reject(2100, 2100 + tick);         // not a short recovery interval
  reject(due - slack, due);          // no timed wait
  reject(due + 1, due);              // late already
  reject(2100 + tick, 3000 + tick);  // stale after suspension
  assert(queue.TryRefill(2150, slack, due) && due == 2150);
  reject(2151, 3399);                // interrupted wait cannot reuse the packet
  assert(queue.Schedule(tick, 2160, due) && due == 3759);
  queue.Submitted(3, 2300);
  reject(2350, due);                 // must pace the next request
  reject(2360, due);
  assert(queue.Schedule(tick, 3759, due) && queue.urgent());
  queue.Submitted(4, 3800);
  reject(3810, due);  // no progress by the mixer since the last refill
  queue.Completed();
  assert(queue.TryRefill(3900, slack, due) && due == 3900);
  assert(queue.Schedule(tick, 3900, due));
  queue.Submitted(4, 4100);
  reject(4200, due);
  assert(queue.Schedule(tick, due, due) && queue.urgent());
  queue.Submitted(5, due - 1300);
  reject(due - 1200, due);           // hysteresis alone cannot authorize work
  for (unsigned i = 0; i < 5; ++i) queue.Completed();
  queue.Submitted(1, due - 1100);
  reject(due - 1000, due);           // multiple submissions
  RenderQueue::Stats stats;
  for (int period = 0; period < 2; ++period) {
    for (unsigned i = 0; i < (period ? 1024u : 1018u); ++i) {
      queue.Completed();
      queue.Submitted(1, due + i * tick);
    }
    assert(queue.TakeStats(stats) && stats.refills == (period ? 0u : 2u));
    assert(!queue.TakeStats(stats));
    due += 1024 * tick;
  }
}

int main() {
  TestRefill();
  constexpr uint32_t title = 0x4156081C;
  for (int i=-16;i<=1024;++i) {
    assert(!RenderQueue::Target(title+1, i));
    assert(RenderQueue::Target(title, i)==unsigned(i>=6 && i<=24 ? i : 0));
  }
  // Simulate asynchronous submission while the worker was waiting. Only
  // evidence of fresh production can request shorter recovery intervals.
  RenderQueue direct;
  direct.Configure(24);
  uint64_t due = 0;
  assert(direct.Schedule(5333, 500, due) && due == 5833);
  for (unsigned i = 0; i < 8; ++i) direct.Submitted(i, 510 + i * 600);
  for (unsigned i = 0; i < 6; ++i) direct.Completed();
  assert(direct.Schedule(5333, 5833, due) && due == 7432 && direct.urgent());
  for (unsigned n = 0; n < 512; ++n) {
    const auto wake = due + 1000;
    assert(direct.Schedule(5333, wake, due) && !direct.urgent());
    assert(due == wake + 5333);
  }
  // Resuming cannot accumulate hundreds of overdue requests. Drain the
  // stream, recover, then check that the emergency priority is released.
  for (unsigned n = 0; n < 2; ++n) direct.Completed();
  due += 10000000;
  for (unsigned n = 0; n < 12; ++n) {
    direct.Submitted(n, due);
    const auto wake = due + 150;
    assert(direct.Schedule(5333, wake, due));
    assert(direct.urgent() == (n < 8));
    assert(due > wake);
  }
  RenderQueue behind;
  assert(behind.Plan(5333, 1000).delay_us == 5333);
  behind.Configure(24);
  assert(behind.Plan(5333, 1000).delay_us == 5333);
  behind.Submitted(0, 2000);
  assert(behind.Plan(5333, 1000).delay_us == 2199);
  assert(behind.Plan(5333, 2000).delay_us == 5333);  // no new submission
  behind.Submitted(1, 5200);
  assert(behind.Plan(5333, 9000).delay_us == 1600);
  behind.Submitted(2, 8800);
  assert(behind.Plan(5333, 10666).delay_us == 3199);  // long stall
  RenderQueue adaptive;
  adaptive.Configure(16);
  for (unsigned n=1; n<=8; ++n) {
    adaptive.Submitted(n-1,n*5333);
  }
  assert(adaptive.target()==12);
  adaptive.Submitted(0,8*5333+90000);
  assert(adaptive.target()==16);
  for (unsigned n=1;n<=4500;++n) {
    adaptive.Submitted(10,8*5333+90000+n*5333ull);
  }
  assert(adaptive.target()==12);
  RenderQueue extended;
  extended.Configure(24);
  for (unsigned n=1; n<=8; ++n) extended.Submitted(n-1,n*5333);
  extended.Submitted(0,8*5333+99800);
  assert(extended.target()==23);
  for (unsigned n=1; n<3000; ++n) {
    extended.Submitted(10,8*5333+99800+n*5333ull);
  }
  assert(extended.target()==12);
  RenderQueue q;
  assert(!q.active());
  q.Configure(10);
  q.ProcessingPass(640);
  for (unsigned i = 0; i < 14; ++i) {
    assert(q.Submitted(i, i * 5333) == (i + 1 == q.prime()));
  }
  assert(!q.Plan(5333).pump);
  for (unsigned i = 0; i < 14; ++i) q.Completed();
  assert(q.depth()==0);
  q.ProcessingPass(240);
  q.VoiceError();
  for (unsigned i=14;i<1032;++i) {
    assert(!q.Submitted(0, i * 5333));
    q.Completed();
  }
  RenderQueue::Stats s;
  assert(q.TakeStats(s) && s.frames==1024 && s.held==1 && s.starved==1 &&
         s.empty==1018 && s.errors==1 && !q.TakeStats(s));
  // Real-time callback and submission run concurrently.
  std::thread mixer([&] {
    for (unsigned i=0;i<100000;++i) {
      q.ProcessingPass(i % 19 == 0);
      if (i % 983 == 0) q.VoiceError();
    }
  });
  unsigned glitches=0,errors=0;
  for (unsigned i=0;i<1024*100;++i) {
    q.Submitted(10, i * 5333ull);
    q.Completed();
    if (q.TakeStats(s)) {glitches+=s.starved;errors+=s.errors;}
  }
  mixer.join();
  for (unsigned i=0;i<1024;++i) {q.Submitted(10,i*5333ull);q.Completed();}
  assert(q.TakeStats(s) && glitches+s.starved==5264 && errors+s.errors==102);
  constexpr Load loads[]={
    {"quiet",10,280,350,0,0,0},
    {"background",10,970,950,3700,71,0},
    {"rapid",10,1300,1500,9200,43,0},
    {"crowd",10,2500,1760,14400,26,0},
    {"bursts",10,2100,1800,31000,66,0},
    {"long_gap",10,2900,2350,57000,103,0},
    {"severe",10,3000,2700,96000,133,0},
    {"deferred",10,1500,1350,4200,21,40},
    {"fine_mixer",5,2300,1410,20500,43,0},
    {"coarse_mixer",20,1440,1500,22900,52,0},
    {"half_clock",10,1550,980,16000,77,0,50},
    {"fast_clock",10,810,670,7700,32,0,150},
  };
  for (const auto& row:loads) {
    Replay base;
    for (unsigned target:{0u,6u,8u,10u,12u,14u,16u,18u,20u,22u,24u}) {
      Replay total;
      for (int j=0;j<16;++j) total.Add(Run(row,45013+j*257,target));
      if (!target) base=total;
      if (target>=10) {
        assert(total.missing<=base.missing);
        assert(total.submitted*100<=total.duration_us*row.ratio/5200);
      }
      printf("case,%s,%u,%llu,%llu,%llu,%llu,%.3f,%u,%llu\n",
             row.name,target,(unsigned long long)total.passes,
             (unsigned long long)total.starving,(unsigned long long)total.missing,
             (unsigned long long)total.submitted,total.sum/(48.*total.checks),
             total.peak,(unsigned long long)total.held);
    }
  }
  printf("PASS 12 loads, 16 seeds, 11 settings, 120 seconds per case\n");
}
