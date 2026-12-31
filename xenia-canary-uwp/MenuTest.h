#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

#include "xenia-canary-uwp/LaunchOnce.h"

namespace xe::kernel::xam::menu_test {

// Single-session, opt-in game menu smoke test. No system input, network,
// directory scanning, commands, absolute paths from data or background jobs.
// A valid launch marker is consumed on the first automatic launch. A real
// controller action always wins. No filesystem polling in normal sessions.
constexpr uint32_t kTitle = 0x4156081Cu;
constexpr uint64_t kLifetimeMs = 300000;
constexpr uint64_t kPulseMs = 103;
constexpr unsigned kLimit = 22;

inline uint64_t Now() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count());
}

class Session {
 public:
  bool active() const { return active_.load(std::memory_order_acquire); }

  bool Begin(const std::filesystem::path& state, uint64_t now) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (seen_) return false;
    seen_ = true;
    const auto token = ::UWP::launch_once::Consume(state / "xenia-menu-check.txt");
    if (token.empty()) return false;
    root_ = state;
    prefix_ = "xenia-menu-" + token + "-";
    start_ = next_ = now;
    active_.store(true, std::memory_order_release);
    return true;
  }

  struct Pulse {
    bool connected = false;
    uint16_t buttons = 0;
    uint32_t change = 0;
    unsigned step = 0;
  };

  Pulse Read(uint32_t title, uint64_t now, bool manual, bool allow_step) {
    if (!active()) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active()) return {};
    if (manual || title != kTitle || now - start_ >= kLifetimeMs) {
      return Stop();
    }
    if (held_ && now - pressed_ >= kPulseMs) {
      held_ = 0;
      ++serial_;
    }
    unsigned step = 0;
    if (now >= next_ && allow_step && !held_) {
      if (seq_ > kLimit) return Stop();
      next_ = now + 300;
      const auto file = root_ / (prefix_ + std::to_string(seq_) + ".txt");
      std::error_code ec;
      if (std::filesystem::is_regular_file(
              std::filesystem::symlink_status(file, ec))) {
        std::ifstream stream(file, std::ios::binary);
        if (!stream) return {true, 0, serial_};
        char text[7] = {};
        stream.read(text, sizeof(text));
        auto length = stream.gcount();
        bool failed = stream.bad();
        stream.close();
        if (failed || length != 6 ||
            std::string_view(text, 5) != "STEP:" ||
            !std::filesystem::remove(file, ec)) {
          return Stop();
        }
        switch (text[5]) {
          case 'U': held_ = 0x0001; break;  // D-pad up
          case 'D': held_ = 0x0002; break;  // D-pad down
          case 'L': held_ = 0x0004; break;
          case 'R': held_ = 0x0008; break;
          case 'S': held_ = 0x0010; break;  // Start
          case 'A': held_ = 0x1000; break;
          case 'B': held_ = 0x2000; break;
          default: return Stop();
        }
        step = seq_++;
        pressed_ = now;
        ++serial_;
        next_ = now + 800;
      }
    }
    return {true, held_, serial_, step};
  }

 private:
  Pulse Stop() {
    held_ = 0;
    active_.store(false, std::memory_order_release);
    return {};
  }
  std::mutex mutex_;
  std::atomic<bool> active_{false};
  bool seen_ = false;
  std::filesystem::path root_;
  std::string prefix_;
  unsigned seq_ = 1;
  uint16_t held_ = 0;
  uint32_t serial_ = 1;
  uint64_t start_ = 0, pressed_ = 0, next_ = 0;
};

inline Session& Current() {
  static Session s;
  return s;
}

}  // namespace xe::kernel::xam::menu_test
