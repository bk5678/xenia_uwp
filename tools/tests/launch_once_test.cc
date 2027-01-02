// Build as a standalone C++17 test. Run it in a temporary directory.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "xenia-canary-uwp/LaunchOnce.h"

#include <cassert>
#include <cstdio>

namespace fs = std::filesystem;
using UWP::launch_once::Consume;
using UWP::launch_once::Find;

int main() {
  const auto root = fs::current_path();
  const auto marker = root / "test-launch-once.txt";
  assert(!fs::exists(marker));
  assert(Consume(marker).empty());
  const std::string id("1122ABCD");
  for (const auto& text : {id, id + "\n", id + "\r\n",
                           std::string("1122abcd")}) {
    std::ofstream(marker, std::ios::binary) << text;
    assert(Consume(marker) == id);
    assert(!fs::exists(marker));
    assert(Consume(marker).empty());
  }
  for (const auto& text : {std::string(), std::string("00000000"),
                           std::string("1122A..D"), id.substr(0, 7),
                           id + std::string(1, '\0'), id + "a", id + " ",
                           id + "\n1", id + "\r", id + "\n" + id,
                           std::string(1024, 'a')}) {
    std::ofstream(marker, std::ios::binary) << text;
    assert(Consume(marker).empty());
    assert(!fs::exists(marker));
  }
  fs::create_directory(marker);
  assert(Consume(marker).empty() && fs::is_directory(marker));
  fs::remove(marker);
  auto to_path = [](const std::string& s) { return fs::path(s); };
  auto normalize = [](const fs::path& p) { return p.lexically_normal(); };
  auto lookup = [&id](const std::string&) { return id; };
  auto path = (root / "game" / "default.xex").string();
  std::vector<std::string> roots = {(root / "game").string()};
  std::vector<std::tuple<std::string, std::string>> games = {
      {"other.xex", ""}, {(root / "game" / "other.xex").string(), ""},
      {(root / "game" / "child" / "default.xex").string(), ""},
      {(root / "default.xex").string(), ""}};
  auto find = [&](const std::string& title) {
    return Find(title, games, roots, to_path, normalize, lookup);
  };
  assert(find(id).empty());
  games.emplace_back(path, "");
  assert(find("AABBCCDD").empty());
  assert(find("").empty());
  assert(find(id) == path);
  roots.push_back(root.string());
  assert(find(id).empty());
  const auto file = root / "default.xex";
  assert(!fs::exists(file));
  unsigned calls = 0;
  bool signature = true;
  std::string actual = "4156081C";
  auto one = [&](std::string title, std::string directory) {
    return UWP::launch_once::SingleRoot(title, directory, to_path,
        [](const auto& x) { return x.string(); }, normalize,
        [&](const auto& x) { return signature && x == file; },
        [&](const auto& name) {
          assert(name == file.string());
          ++calls;
          return actual;
        });
  };
  assert(one(actual, root.string()).empty());
  std::ofstream(file) << "test";
  assert(one(id, root.string()).empty());
  assert(one(actual, "").empty());
  assert(one(actual, "relative").empty());
  assert(one(actual, root.string() + ";" + root.string()).empty());
  assert(one(actual, root.string() + ";;").empty());
  signature = false;
  assert(one(actual, root.string()).empty());
  assert(!calls);
  signature = true;
  assert(one(actual, root.string() + ";") == file.string());
  assert(one(actual, root.string()) == file.string());
  actual = "00000000";
  assert(one("4156081C", root.string()).empty());
  assert(calls == 3);
  fs::remove(file);
  fs::create_directory(file);
  assert(one("4156081C", root.string()).empty());
  fs::remove(file);
  std::puts("PASS single use, malformed input, no path arguments, title and "
            "directory checks, ambiguous library, no launch loop");
}
