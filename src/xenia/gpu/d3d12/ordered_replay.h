#ifndef XENIA_GPU_D3D12_ORDERED_REPLAY_H_
#define XENIA_GPU_D3D12_ORDERED_REPLAY_H_

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace xe::gpu::d3d12 {

// Single producer, single consumer over a fixed-address append-only stream.
// Publish only completed command boundaries. During a batch the worker is
// the sole recorder on the D3D list. Drain hands ownership back to the producer
// before any tail replay, Close, allocator reuse, stream reset, or teardown.
class OrderedReplay {
 public:
  using Consumer = std::function<void(size_t, size_t)>;

  explicit OrderedReplay(Consumer play)
      : play_(std::move(play)), worker_([this] { Run(); }) {}
  OrderedReplay(const OrderedReplay&) = delete;
  OrderedReplay& operator=(const OrderedReplay&) = delete;

  ~OrderedReplay() {
    Drain();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    worker_.join();
  }

  // Coalesce adjacent published spans when the worker is busy. The producer
  // may keep writing beyond end without touching any published bytes.
  void Publish(size_t end) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      published_ = end;
    }
    ready_.notify_one();
  }

  size_t Drain() {
    std::unique_lock<std::mutex> lock(mutex_);
    drained_.wait(lock, [this] { return completed_ == published_; });
    const size_t end = completed_;
    published_ = completed_ = 0;
    return end;
  }

 private:
  void Run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return stopping_ || published_ != completed_; });
      if (stopping_) return;
      const size_t begin = completed_;
      const size_t end = published_;
      lock.unlock();
      play_(begin, end);
      lock.lock();
      completed_ = end;
      if (completed_ == published_) drained_.notify_one();
    }
  }

  Consumer play_;
  std::mutex mutex_;
  std::condition_variable ready_, drained_;
  bool stopping_ = false;
  size_t published_ = 0, completed_ = 0;
  // Last member: every field used by Run must already be constructed.
  std::thread worker_;
};

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_ORDERED_REPLAY_H_
