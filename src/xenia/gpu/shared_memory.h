/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#ifndef XENIA_GPU_SHARED_MEMORY_H_
#define XENIA_GPU_SHARED_MEMORY_H_

#include "xenia/memory.h"
#include "xenia/gpu/draw_stream.h"
#include "xenia/gpu/geometry_footprint.h"
#include "xenia/gpu/geometry_index.h"
#include "xenia/gpu/geometry_upload.h"
#include "xenia/gpu/stream_upload_window.h"
#include "xenia/gpu/write_locality.h"
#include "xenia/gpu/watch_ahead.h"
#include "xenia/gpu/validated_range_cache.h"

namespace xe {
namespace gpu {

// Manages memory for unconverted textures, resolve targets, vertex and index
// buffers that can be accessed from shaders with Xenon physical addresses, with
// system page size granularity.
class SharedMemory {
 public:
  static constexpr uint32_t kBufferSizeLog2 = 29;
  static constexpr uint32_t kBufferSize = 1 << kBufferSizeLog2;

  virtual ~SharedMemory();
  // Call in the implementation-specific ClearCache.
  virtual void ClearCache();
  virtual void SetSystemPageBlocksValidWithGpuDataWritten();

  typedef void (*GlobalWatchCallback)(
      const global_unique_lock_type& global_lock, void* context,
      uint32_t address_first, uint32_t address_last, bool invalidated_by_gpu);
  typedef void* GlobalWatchHandle;
  // Registers a callback invoked when something is invalidated in the GPU
  // memory copy by the CPU or (if triggered explicitly - such as by a resolve)
  // by the GPU. It will be fired for writes to pages previously requested, but
  // may also be fired regardless of whether it was used by GPU emulation - for
  // example, if the game changes protection level of a memory range containing
  // the watched range.
  //
  // The callback is called within the global critical region.
  GlobalWatchHandle RegisterGlobalWatch(GlobalWatchCallback callback,
                                        void* callback_context);
  void UnregisterGlobalWatch(GlobalWatchHandle handle);
  typedef void (*WatchCallback)(const global_unique_lock_type& global_lock,
                                void* context, void* data, uint64_t argument,
                                bool invalidated_by_gpu);
  typedef void* WatchHandle;
  // Registers a callback invoked when the specified memory range is invalidated
  // in the GPU memory copy by the CPU or (if triggered explicitly - such as by
  // a resolve) by the GPU. It will be fired for writes to pages previously
  // requested, but may also be fired regardless of whether it was used by GPU
  // emulation - for example, if the game changes protection level of a memory
  // range containing the watched range.
  //
  // Generally the context is the subsystem pointer (for example, the texture
  // cache), the data is the object (such as a texture), and the argument is
  // additional subsystem/object-specific data (such as whether the range
  // belongs to the base mip level or to the rest of the mips).
  //
  // Called with the global critical region locked. Do NOT watch or unwatch
  // ranges from within it! The watch for the callback is cancelled after the
  // callback - the handle becomes invalid.
  WatchHandle WatchMemoryRange(uint32_t start, uint32_t length,
                               WatchCallback callback, void* callback_context,
                               void* callback_data, uint64_t callback_argument);
  // Unregisters previously registered watched memory range.
  void UnwatchMemoryRange(WatchHandle handle);

  // Checks if the range has been updated, uploads new data if needed and
  // ensures the host GPU memory backing the range are resident. Returns true if
  // the range has been fully updated and is usable.
  // Single vertex fetches must retain the original outer lock on misses
  // until the upload has completed.
  bool RequestRange(uint32_t start, uint32_t length,
                    bool lock_through_upload = false, bool geometry = false);
  void EnablePageCheck(bool enable) { single_word_page_check_ = enable; }
  bool stream_uploads() const { return stream_uploads_; }
  bool UploadLockReuseEnabled() const { return reuse_upload_lock_; }
  void EnableUploadLockReuse(bool enabled) { reuse_upload_lock_ = enabled; }
  void EnableStreamChecks(bool enabled) { stream_checks_ = enabled; }
  bool TryUseVertexRanges(const uint32_t* addresses_dwords,
                          const uint32_t* sizes_dwords, uint32_t count);
  enum class GeometryFill { kRefused, kReady, kFailed, kIndexView };
  GeometryFill FillGeometryGaps(const uint32_t* addresses_dwords,
                                const uint32_t* sizes_dwords, uint32_t count,
                                GeometryIndex* index = nullptr,
                                uint64_t submission = 0);
  bool IndexViewCurrent(const GeometryIndex& index) const {
    return page_epoch_.Unchanged(index.stamp());
  }
  void BeginStreamUploadFrame(bool enabled, bool geometry = false,
                              bool footprints = false, bool locality = false,
                              bool windows = false, unsigned ahead = 0) {
    footprint_.Begin(enabled && footprints && stream_checks_ && geometry &&
                     memory_invalidation_callback_handle_ &&
                     page_size_log2_ == 12 &&
                     host_gpu_memory_sparse_granularity_log2_ >= 12 &&
                     (host_gpu_memory_sparse_granularity_log2_ < 32 ||
                      host_gpu_memory_sparse_granularity_log2_ == UINT32_MAX));
    if (!enabled && !stream_uploads_) return;
    auto lock = global_critical_region_.Acquire();
    stream_uploads_ = enabled;
    reuse_upload_lock_for_stats_ = enabled && reuse_upload_lock_;
    const bool local_writes = geometry && page_size_log2_ == 12 &&
                              memory_invalidation_callback_handle_;
    stream_window_.BeginFrame(enabled, local_writes);
    write_locality_.Begin(enabled && local_writes && locality);
    watch_ahead_.Begin(enabled && local_writes && reuse_upload_lock_ ? ahead : 0);
    // An aligned group fits entirely in the sparse allocation already made
    // by RequestRange, or in the permanently resident buffer.
    geometry_upload_.Begin(enabled && geometry && page_size_log2_ == 12 &&
                           host_gpu_memory_sparse_granularity_log2_ >= 16 &&
                           memory_invalidation_callback_handle_, windows);
  }
  GeometryUpload::WindowStats ConsumeGeometryWindows() {
    return geometry_upload_.TakeWindows();
  }
  WatchAhead::Stats ConsumePrearmed() {
    auto lock = global_critical_region_.Acquire();
    return watch_ahead_.Take();
  }
  WriteLocality::Stats ConsumeWriteLocality() {
    auto lock = global_critical_region_.Acquire();
    return write_locality_.Consume();
  }
  StreamUploadWindow::Counts ConsumeUploadWindowCounts() {
    auto lock = global_critical_region_.Acquire();
    return stream_window_.Consume();
  }

  struct RangeRequestStats {
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t page_hits = 0;
    uint64_t wide_hits = 0;
    uint64_t batch_hits = 0;
    uint64_t resident_hits = 0;
    uint64_t uploads = 0;
    uint64_t uploaded_pages = 0;
    uint64_t geometry_groups = 0;
    uint64_t geometry_extra = 0;
    uint64_t geometry_refused = 0;
    uint64_t resumed_uploads = 0, resumed_ranges = 0;
    uint64_t resumed_groups = 0, resumed_extra = 0, joined_ranges = 0;
    uint64_t locked_scans = 0;
    GeometryFootprint::Counts footprints;
  };
  // Called only on the GPU command processor thread, like RequestRange.
  const RangeRequestStats& PeekRangeRequestStats() const {
    return range_request_stats_;
  }
  RangeRequestStats ConsumeRangeRequestStats() {
    auto result = range_request_stats_;
    range_request_stats_ = {};
    return result;
  }
  // Returns whether every page in the range is currently valid in the host GPU
  // memory copy. Hold the global critical region if relying on this for state
  // transitions such as watch installation.
  bool IsRangeValid(uint32_t start, uint32_t length) const;

  void TryFindUploadRange(const uint32_t& block_first,
                          const uint32_t& block_last,
                          const uint32_t& page_first, const uint32_t& page_last,
                          uint32_t& range_start,
                          unsigned int& current_upload_range,
                          std::pair<uint32_t, uint32_t>* uploads);

  void TryGetNextUploadRange(uint32_t& range_start, uint64_t& block_valid,
                             const uint32_t& i,
                             unsigned int& current_upload_range,
                             std::pair<uint32_t, uint32_t>* uploads);

  // Marks the range and, if not exact_range, potentially its surroundings
  // (to up to the first GPU-written page, as an access violation exception
  // count optimization) as modified by the CPU, also invalidating GPU-written
  // pages directly in the range.
  std::pair<uint32_t, uint32_t> MemoryInvalidationCallback(
      uint32_t physical_address_start, uint32_t length, bool exact_range);

  // Marks the range as containing GPU-generated data (such as resolves),
  // triggering modification callbacks, making it valid (so pages are not
  // copied from the main memory until they're modified by the CPU) and
  // protecting it. Before writing anything from the GPU side, RequestRange must
  // be called, to make sure, if the GPU writes don't overwrite *everything* in
  // the pages they touch, the CPU data is properly loaded to the unmodified
  // regions in those pages.
  void RangeWrittenByGpu(uint32_t start, uint32_t length);

 protected:
  SharedMemory(Memory& memory);
  // Call in implementation-specific initialization.
  bool InitializeCommon();
  void InitializeSparseHostGpuMemory(uint32_t granularity_log2);
  // Call last in implementation-specific shutdown, also callable from the
  // destructor.
  void ShutdownCommon();

  // Sparse allocations are 4 MB, so not too many of them are allocated, but
  // also not to waste too much memory for padding (with 16 MB there's too
  // much).
  static constexpr uint32_t kHostGpuMemoryOptimalSparseAllocationLog2 = 22;
  static_assert(kHostGpuMemoryOptimalSparseAllocationLog2 <= kBufferSizeLog2);

  Memory& memory() const { return memory_; }

  uint32_t page_size_log2() const { return page_size_log2_; }

  uint32_t host_gpu_memory_sparse_granularity_log2() const {
    return host_gpu_memory_sparse_granularity_log2_;
  }

  // Allocations in the host buffer are aligned the same way as in the guest
  // physical memory (for instance, if an allocation is 64 KB, it can represent
  // 0-64 KB, 64-128 KB, 128-192 KB in the guest memory, and so on, but not
  // something like 16-80 KB. This is assumed by the rules for texture data
  // access in the texture cache.
  virtual bool AllocateSparseHostGpuMemoryRange(uint32_t offset_allocations,
                                                uint32_t length_allocations);

  // Mark the memory range as updated and protect it.
  void MakeRangeValid(uint32_t start, uint32_t length, bool written_by_gpu,
                      const global_unique_lock_type* held = nullptr);

  // No change in lock scope. Only lend a lock the caller would otherwise
  // hold through this entire upload. The default backend keeps its path.
  virtual uint8_t* ReserveIndexPages(uint64_t, uint32_t, GeometryIndex::Region&) {
    return nullptr;
  }
  enum class UploadAccess { kCheckEndpoints, kAllPagesChecked };
  virtual bool UploadWithLock(
      const std::pair<uint32_t, uint32_t>* ranges, uint32_t count,
      const global_unique_lock_type& held, UploadAccess access) {
    (void)held;
    (void)access;
    return UploadRanges(ranges, count);
  }

  // Uploads a range of host pages - only called if host GPU sparse memory
  // allocation succeeded if needed. While uploading, MakeRangeValid must be
  // called for each successfully uploaded range as early as possible, before
  // the memcpy, to make sure invalidation that happened during the CPU -> GPU
  // memcpy isn't missed (upload_page_ranges is in pages because of this -
  // MakeRangeValid has page granularity). upload_page_ranges are sorted in
  // ascending address order, so front and back can be used to determine the
  // overall bounds of pages to be uploaded.
  virtual bool UploadRanges(
      const std::pair<uint32_t, uint32_t>* upload_page_ranges,
      uint32_t num_upload_ranges) = 0;

  const std::vector<std::pair<uint32_t, uint32_t>>& trace_download_ranges() {
    return trace_download_ranges_;
  }
  uint32_t trace_download_page_count() const {
    return trace_download_page_count_;
  }
  // Fills trace_download_ranges() and trace_download_page_count() with
  // GPU-written ranges that need to be downloaded, and also invalidates
  // non-GPU-written ranges so only the needed data - not the all the collected
  // data - will be written in the trace. trace_download_page_count() will be 0
  // if nothing to download.
  void PrepareForTraceDownload();
  // Release memory used for trace download ranges, to be called after
  // downloading or in cases when download is dropped.
  void ReleaseTraceDownloadRanges();

 private:
  Memory& memory_;

  // Log2 of invalidation granularity (the system page size, but the dependency
  // on it is not hard - the access callback takes a range as an argument, and
  // touched pages of the buffer of this size will be invalidated).
  uint32_t page_size_log2_;

  bool EnsureHostGpuMemoryAllocated(uint32_t start, uint32_t length);
  uint32_t host_gpu_memory_sparse_granularity_log2_ = UINT32_MAX;
  std::vector<uint64_t> host_gpu_memory_sparse_allocated_;
  uint32_t host_gpu_memory_sparse_allocations_ = 0;
  uint32_t host_gpu_memory_sparse_used_bytes_ = 0;

  void* memory_invalidation_callback_handle_ = nullptr;
  void* memory_data_provider_handle_ = nullptr;
  static constexpr unsigned int MAX_UPLOAD_RANGES = 65536;

  // Ranges that need to be uploaded, generated by GetRangesToUpload (a
  // persistently allocated vector).
  // std::vector<std::pair<uint32_t, uint32_t>> upload_ranges_;
  FixedVMemVector<MAX_UPLOAD_RANGES * sizeof(std::pair<uint32_t, uint32_t>)>
      upload_ranges_;

  // Mutex between the guest memory subsystem and the command processor, to be
  // locked when checking or updating validity of pages/ranges and when firing
  // watches.
  static constexpr xe::global_critical_region global_critical_region_{};

  // ***************************************************************************
  // Things below should be fully protected by global_critical_region.
  // ***************************************************************************

  struct SystemPageFlagsBlock {
    // Whether each page is up to date in the GPU buffer.
    uint64_t valid;
    // Subset of valid pages - whether each page in the GPU buffer contains data
    // that was written on the GPU, thus should not be invalidated spuriously.
    uint64_t valid_and_gpu_written;
  };

  // chrispy: todo, systempageflagsblock should be 3 different arrays
  //  Flags for each 64 system pages, interleaved as blocks, so bit scan can be
  //  used to quickly extract ranges.
  // std::vector<SystemPageFlagsBlock> system_page_flags_;

  uint64_t *system_page_flags_valid_ = nullptr,
           *system_page_flags_valid_and_gpu_written_ = nullptr;
  unsigned num_system_page_flags_ = 0;
  // Writers hold global_critical_region_. Exact-key probes use atomic loads.
  bool single_word_page_check_ = false;
  bool stream_checks_ = false;
  // The GPU thread changes the switch under the lock. Guest callbacks
  // read it and access the history only under the same lock.
  bool stream_uploads_ = false;
  bool reuse_upload_lock_ = false;
  bool reuse_upload_lock_for_stats_ = false;
  StreamUploadWindow stream_window_;
  WriteLocality write_locality_;
  WatchAhead watch_ahead_;
  GeometryFootprint footprint_;
  GeometryUpload geometry_upload_;
  PageReadEpoch page_epoch_;
  ValidatedRangeCache validated_range_cache_;
  // GPU-thread-only counters; memory invalidation callbacks do not touch these.
  RangeRequestStats range_request_stats_;
  static std::pair<uint32_t, uint32_t> MemoryInvalidationCallbackThunk(
      void* context_ptr, uint32_t physical_address_start, uint32_t length,
      bool exact_range);

  struct GlobalWatch {
    GlobalWatchCallback callback;
    void* callback_context;
  };
  std::vector<GlobalWatch*> global_watches_;
  struct WatchNode;
  // Watched range placed by other GPU subsystems.
  struct WatchRange {
    union {
      struct {
        WatchCallback callback;
        void* callback_context;
        void* callback_data;
        uint64_t callback_argument;
        WatchNode* node_first;
        uint32_t page_first;
        uint32_t page_last;
      };
      WatchRange* next_free;
    };
  };
  // Node for faster checking of watches when pages have been written to - all
  // 512 MB are split into smaller equally sized buckets, and then ranges are
  // linearly checked.
  struct WatchNode {
    union {
      struct {
        WatchRange* range;
        // Link to another node of this watched range in the next bucket.
        WatchNode* range_node_next;
        // Links to nodes belonging to other watched ranges in the bucket.
        WatchNode* bucket_node_previous;
        WatchNode* bucket_node_next;
      };
      WatchNode* next_free;
    };
  };
  static constexpr uint32_t kWatchBucketSizeLog2 = 22;
  static constexpr uint32_t kWatchBucketCount =
      1 << (kBufferSizeLog2 - kWatchBucketSizeLog2);
  WatchNode* watch_buckets_[kWatchBucketCount] = {};
  // Allocation from pools - taking new WatchRanges and WatchNodes from the free
  // list, and if there are none, creating a pool if the current one is fully
  // used, and linearly allocating from the current pool.
  static constexpr uint32_t kWatchRangePoolSize = 8192;
  static constexpr uint32_t kWatchNodePoolSize = 8192;
  std::vector<WatchRange*> watch_range_pools_;
  std::vector<WatchNode*> watch_node_pools_;
  uint32_t watch_range_current_pool_allocated_ = 0;
  uint32_t watch_node_current_pool_allocated_ = 0;
  WatchRange* watch_range_first_free_ = nullptr;
  WatchNode* watch_node_first_free_ = nullptr;

  // GPU-written memory downloading for traces. <Start address, length>.
  std::vector<std::pair<uint32_t, uint32_t>> trace_download_ranges_;
  uint32_t trace_download_page_count_ = 0;

  // Triggers the watches (global and per-range), removing triggered range
  // watches.
  void FireWatches(uint32_t page_first, uint32_t page_last,
                   bool invalidated_by_gpu);
  // Unlinks and frees the range and its nodes. Call this in the global critical
  // region.
  void UnlinkWatchRange(WatchRange* range);
};

}  // namespace gpu
}  // namespace xe

#endif  // XENIA_GPU_SHARED_MEMORY_H_
