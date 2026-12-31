#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xe::kernel::xam {

// Return a fixed category only. Never log paths, profile data, free text,
// memory addresses or the contents of the guest's launch parameters.
inline const char* ClassifyRelaunch(const std::vector<uint8_t>& data) {
  if (data.empty()) return "empty";
  const size_t limit = std::min<size_t>(data.size(), 65536);
  std::string normalized;
  normalized.reserve(limit);
  for (size_t i = 0; i < limit; ++i) {
    auto c = data[i];
    if (!c) continue;
    if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    normalized.push_back(c >= 32 && c < 127 ? static_cast<char>(c) : ' ');
  }
  auto has = [&normalized](std::string_view key) {
    return normalized.find(key) != std::string::npos;
  };
  if (has("mt_alloc") || has("string memory") || has("string pool")) {
    return "string-pool";
  }
  if (has("disk full") || has("disk space") || has("free space") ||
      has("storage full")) return "storage";
  if (has("syntax") || has("compile error") || has("uninitializ") ||
      has("unknown function")) return "script-compile";
  if (has("variable limit") || has("script variable") || has("program buffer") ||
      has("script stack")) return "script-limit";
  if (has("precache") || has("configstring") || has("model limit") ||
      has("max_models")) return "asset-limit";
  if (has("stringtable") || has("string table")) return "table";
  if (has("out of memory") || has("hunk_") || has("allocat") ||
      has("memory limit")) return "allocation";
  if (has("script error") || has("script runtime")) return "script";
  if (has("fastfile") || has("bad asset") || has("bad map")) return "asset";
  return "unclassified";
}
}  // namespace xe::kernel::xam
