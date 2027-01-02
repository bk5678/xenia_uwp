#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace UWP {
namespace launch_once {

// Consume a single eight-digit title ID from private application data.
// A request never supplies a path or arguments. Only a default.xex already
// found at the root of a configured library may be selected.
inline std::string Consume(const std::filesystem::path& marker) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(
          std::filesystem::symlink_status(marker, error))) {
    return {};
  }
  std::ifstream stream(marker, std::ios::binary);
  if (!stream) return {};
  char bytes[11] = {};
  stream.read(bytes, sizeof(bytes));
  const auto count = stream.gcount();
  const bool failed = stream.bad();
  stream.close();
  if (!std::filesystem::remove(marker, error) || failed || count < 8 ||
      count > 10) {
    return {};
  }
  std::string id(bytes, static_cast<size_t>(count));
  if (id.size() == 10 && id.substr(8) == "\r\n") id.resize(8);
  if (id.size() == 9 && id.back() == '\n') id.resize(8);
  if (id.size() != 8 || id == "00000000" ||
      id.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
    return {};
  }
  for (char& c : id) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return id;
}

template <typename ToPath, typename Normalize, typename TitleId>
std::string Find(
    const std::string& id,
    const std::vector<std::tuple<std::string, std::string>>& games,
    const std::vector<std::string>& roots, ToPath to_path, Normalize normalize,
    TitleId title_id) {
  if (id.empty()) return {};
  std::string selected;
  for (const auto& game : games) {
    const auto& name = std::get<0>(game);
    auto path = to_path(name);
    if (!path.is_absolute()) continue;
    auto actual = normalize(path);
    bool allowed = false;
    for (const auto& root : roots) {
      const auto directory = to_path(root);
      if (directory.is_absolute() &&
          normalize(directory / "default.xex") == actual) {
        allowed = true;
        break;
      }
    }
    if (!allowed || title_id(name) != id) continue;
    if (!selected.empty()) return {};
    selected = name;
  }
  return selected;
}

// A one-shot request may avoid a recursive content scan only when the
// configured library has exactly one absolute root. Never derive a path
// from the marker. Keep the same title lookup and normalized root checks.
template <typename ToPath, typename FromPath, typename Normalize,
          typename IsExecutable, typename TitleId>
std::string SingleRoot(const std::string& id, std::string root,
                       ToPath to_path, FromPath from_path, Normalize normalize,
                       IsExecutable executable, TitleId title_id) {
  if (id != "4156081C" || root.empty()) return {};
  if (root.back() == ';') root.pop_back();
  if (root.empty() || root.find(';') != std::string::npos ||
      root.find(char(0)) != std::string::npos) return {};
  namespace fs = std::filesystem;
  const auto directory = to_path(root);
  if (!directory.is_absolute()) return {};
  std::error_code ec;
  if (!fs::is_directory(fs::symlink_status(directory, ec)) || ec) return {};
  const auto file = directory / "default.xex";
  if (!fs::is_regular_file(fs::symlink_status(file, ec)) || ec ||
      !executable(file)) return {};
  const auto name = from_path(file);
  return Find(id, {{name, ""}}, {root}, to_path, normalize, title_id);
}

}  // namespace launch_once
}  // namespace UWP
