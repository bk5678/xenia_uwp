# Shared GPU memory range-validation cache experiment

Based on 1.1.7.37, which is a diagnostic-only derivative of working 1.1.7.35.

`shared_memory_range_cache` defaults to false. Enabling it skips only the page-validity scan for an exact inclusive page range already found fully valid. Allocation/residency checks still run. Entries are accessed under the existing global critical-region lock; CPU invalidations evict overlapping entries after invalidation bounds expand. Frame/cache reset, trace preparation and lifecycle changes clear the table. Uploads, draw ordering, textures, gameplay and visual quality are unchanged.

The table stores 16 positive results. Hash collisions cause misses, never assumed validity. Unrelated guest writes retain unaffected cached ranges. Upload paths are not cached until a later scan independently establishes full validity. `WAW_FRAME` includes range_requests and range_cache_hits to check whether the optimization applies to the measured workload.

Validation: clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I . tools/tests/validated_range_cache_test.cc -o /tmp/test-range-cache && /tmp/test-range-cache. Includes first/last-page and overlap cases, collisions, resets, 300,000 randomized operations against independent page validity and 900,000 additional probes. Integration audit covers all page-invalidating assignments in shared_memory.cc.

The prior diagnostic showed draw-processing load rising sharply with scene complexity. Its emission bucket includes buffer validation but does not isolate validation's exact cost. This experiment is justified as a removable hot-path optimization, not a confirmed dominant fix. Run the same route with the cache disabled/enabled at equal resolution, mod, zombie count and sampling settings. Compare frame intervals, render-thread CPU and hit ratio; retain only if benefit and correctness are established on Xbox. No FPS claim is made by local tests.
