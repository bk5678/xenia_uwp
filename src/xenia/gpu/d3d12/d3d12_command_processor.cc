/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/d3d12/d3d12_command_processor.h"

#include "xenia/gpu/d3d12/indirect_command.h"
#include "xenia/gpu/d3d12/register_patch.h"

#include "xenia/gpu/pm4_draw_stream.h"

#include <chrono>
#include <cstring>
#include <exception>
#include "xenia/apu/audio_system.h"
#include "xenia/base/assert.h"
#include "xenia/base/byte_order.h"
#include "xenia/base/clock.h"
#include "xenia/base/block_profile.h"
#include "xenia/base/guest_cost.h"
#include "xenia/base/scene_cache.h"
#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/base/platform_win.h"
#include "xenia/base/recent_draw_log.h"
#include "xenia/emulator.h"
#include "xenia/gpu/d3d12/d3d12_graphics_system.h"
#include "xenia/gpu/d3d12/d3d12_shader.h"
#include "xenia/gpu/d3d12/draw_constant_copy.h"
#include "xenia/gpu/d3d12/draw_fetch_plan.h"
#include "xenia/gpu/geometry_batch.h"
#include "xenia/gpu/draw_util.h"
#include "xenia/gpu/gpu_flags.h"
#include "xenia/gpu/packet_disassembler.h"
#include "xenia/gpu/registers.h"
#include "xenia/gpu/xenos.h"
#include "xenia/gpu/xenos_zpd_report.h"
#include "xenia/kernel/kernel_state.h"
#include "xenia/ui/d3d12/d3d12_presenter.h"
#include "xenia/ui/d3d12/d3d12_util.h"

DEFINE_bool(d3d12_bindless, true,
            "Use bindless resources where available - may improve performance, "
            "but may make debugging more complicated.",
            "D3D12");

DEFINE_bool(d3d12_submit_on_primary_buffer_end, true,
            "Submit the command list when a PM4 primary buffer ends if it's "
            "possible to submit immediately to try to reduce frame latency.",
            "D3D12");
DEFINE_bool(d3d12_clear_memory_page_state, true,
            "Refresh state of memory pages to enable gpu written data. (Use "
            "for 'Team Ninja' Games to fix missing character models)",
            "D3D12");

DECLARE_bool(clear_memory_page_state);
DECLARE_bool(gpu_allow_invalid_upload_range);
DECLARE_bool(waw_frame_report);
DECLARE_bool(depth_bias_shader_offset);
DECLARE_uint32(recent_draw_log_count);
DEFINE_uint32(waw_join_primaries, 0,
              "WaW only. Keep at most one already-queued primary boundary "
              "inside the current submission. 0 off, 1 on, 2 compare.", "GPU");
DEFINE_uint32(waw_packet_runs, 0,
              "WaW only. Group contiguous register writes and draws. "
              "0 off, 1 on, 2 compare.", "GPU");
DEFINE_bool(waw_upload_comparison, false,
            "WaW only. Reuse held locks, compare real D3D upload times by "
            "size and keep the established copy on inconclusive results.",
            "GPU");
DEFINE_uint32(waw_watch_ahead, 0,
              "WaW only. Group write watches over 4, 8 or 16 recently "
              "revoked pages. Never reuse data based on a hint.", "GPU");
DEFINE_bool(waw_write_locality, false,
            "WaW only. Keep watches on adjacent graphics pages after "
            "recurring writes. Requires streaming and geometry uploads.",
            "GPU");
DEFINE_bool(waw_upload_survey, false,
            "WaW only. Sample upload cost and byte equality of recurring "
            "CPU pages. No changes to transfer or validity decisions.", "GPU");
DEFINE_uint32(waw_geometry_windows, 0,
              "WaW only. Reuse vertex demand across moving list boundaries "
              "in a checked 64 KiB sector (0 off, 1 on, 2 compare).", "GPU");
DEFINE_uint32(waw_geometry_uploads, 0,
              "WaW only. Group recurring CPU-invalidated geometry uploads. "
              "Requires waw_stream_uploads. 0 off, 1 on, 2 compare.", "GPU");
DEFINE_uint32(waw_stream_uploads, 0,
              "WaW only. Retain unaffected upload pages and group physical "
              "write watches. 0 off, 1 on, 2 compare.", "GPU");
DEFINE_uint32(waw_resident_draws, 0,
              "WaW only. Reuse read-only texture state and pack validated "
              "resident indexed draws. 0 off, 1 on, 2 compare.", "GPU");
DEFINE_uint32(waw_indirect_draws, 1,
              "WaW only. Group compatible bindless triangle draws on D3D12. "
              "Requires waw_packed_triangles. 0 off, 1 on, 2 compare.", "GPU");
DEFINE_bool(waw_index_uploads, false,
            "Bind isolated DMA lists from the upload heap during WaW triangle runs.",
            "GPU");
DEFINE_bool(waw_geometry_footprints, true,
            "WaW only. Reuse proven geometry pages during a stable memory "
            "generation, with a low-locality fallback.", "GPU");
DEFINE_bool(waw_geometry_resume, true,
            "WaW only. Fill small missing geometry ranges on verified indexed "
            "draws without restarting pipeline preparation.", "GPU");
DEFINE_bool(waw_stream_context, true,
            "Track fixed context writes and fetch coverage in a validated "
            "WaW D3D12 draw stream.", "GPU");
DEFINE_bool(waw_indirect_tails, true,
            "WaW only. Group 5-7 draws with no view changes or six calls saved. "
            "Require eight calls saved for 3-4. Requires waw_indirect_draws.", "GPU");
DEFINE_bool(waw_extend_indirect, true,
            "WaW only. Continue adjacent compatible indirect draws within "
            "the unpublished command list. Requires waw_indirect_draws.", "GPU");
DEFINE_bool(waw_packed_triangles, false,
            "WaW only. Group eligible constant uploads, bindings and the "
            "indexed draw into one replay record.", "GPU");
DEFINE_uint32(waw_triangle_runs, 0,
              "WaW only. Fuse repeated clipped, resident D3D12 draw setup. "
              "0 off, 1 on, 2 compare with frame report.", "GPU");
DEFINE_uint32(waw_triangle_draws, 0,
              "WaW only. Reuse consecutive validated triangle raster state "
              "and bindless inputs. 0 off, 1 on, 2 compare with frame report.",
              "GPU");
DEFINE_uint32(waw_stream_draws, 0,
              "WaW only. Validate grouped vertex ranges and repeated shader "
              "writes. 0 off, 1 on, 2 alternate with frame report.", "GPU");
DEFINE_uint32(waw_command_priority, 0,
              "WaW only. Let the GPU command thread run one priority level "
              "above normal. 0 off, 1 on, 2 compare with frame report.", "GPU");
DEFINE_uint32(waw_fast_draws, 0,
              "WaW only. Reuse validated triangle pipeline inputs and page "
              "validity. 0 off, 1 on, 2 alternate with frame report.", "GPU");
DEFINE_uint32(waw_reuse_targets, 0,
              "WaW only. Reuse identical host render target ownership decisions. "
              "0 off, 1 on, 2 alternate with frame report.", "GPU");
DEFINE_uint32(waw_compact_draws, 0,
              "WaW only. Reuse shared index views and group contiguous "
              "float constants. 0 off, 1 on, 2 alternating with frame report.",
              "GPU");
DEFINE_uint32(waw_ordered_replay, 0,
              "WaW only, with async pipelines. 0: serial recording, "
              "1: overlap completed command prefixes, 2: alternate in "
              "120-swap measurement windows with waw_frame_report.", "GPU");
DECLARE_bool(shared_memory_range_cache);
DEFINE_bool(waw_draw_path_timing, true,
            "WaW only. Sparsely time normal draw dispatch with waw_frame_report.",
            "GPU");
DEFINE_uint32(waw_draw_sample_interval, 0,
              "Diagnostic draw wall-time sampling interval. 0 disables; "
              "values below 257 are clamped to 257. Requires waw_frame_report.",
              "GPU");
DECLARE_bool(readback_resolve_half_pixel_offset);

namespace xe {
namespace gpu {
namespace d3d12 {

// Generated with `xb buildshaders`.
namespace shaders {
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/apply_gamma_pwl_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/apply_gamma_pwl_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/apply_gamma_table_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/apply_gamma_table_fxaa_luma_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/fxaa_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/fxaa_extreme_cs.h"
#include "xenia/gpu/shaders/bytecode/d3d12_5_1/resolve_downscale_cs.h"
}  // namespace shaders

D3D12CommandProcessor::D3D12CommandProcessor(
    D3D12GraphicsSystem* graphics_system, kernel::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state),
      deferred_command_list_(*this) {}
D3D12CommandProcessor::~D3D12CommandProcessor() = default;

void D3D12CommandProcessor::ClearCaches() {
  CommandProcessor::ClearCaches();
  cache_clear_requested_ = true;
}

void D3D12CommandProcessor::InitializeShaderStorage(
    const std::filesystem::path& cache_root, uint32_t title_id, bool blocking,
    std::function<void()> completion_callback) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking,
                                            nullptr);
  pipeline_cache_->InitializeShaderStorage(cache_root, title_id, blocking,
                                           std::move(completion_callback));
}

void D3D12CommandProcessor::GetShaderStoragePreloadProgress(
    size_t& total_out, size_t& done_out) const {
  total_out = pipeline_cache_->GetShaderStoragePreloadTotal();
  done_out = pipeline_cache_->GetShaderStoragePreloadDone();
}

void D3D12CommandProcessor::RequestFrameTrace(
    const std::filesystem::path& root_path) {
  // Capture with PIX if attached.
  //if (GetD3D12Provider().GetGraphicsAnalysis() != nullptr) {
  //  pix_capture_requested_.store(true, std::memory_order_relaxed);
  //  return;
  //}
  CommandProcessor::RequestFrameTrace(root_path);
}

void D3D12CommandProcessor::TracePlaybackWroteMemory(uint32_t base_ptr,
                                                     uint32_t length) {
  shared_memory_->MemoryInvalidationCallback(base_ptr, length, true);
  primitive_processor_->MemoryInvalidationCallback(base_ptr, length, true);
}

void D3D12CommandProcessor::RestoreEdramSnapshot(const void* snapshot) {
  // Starting a new frame because descriptors may be needed.
  if (!BeginSubmission(true)) {
    return;
  }
  render_target_cache_->RestoreEdramSnapshot(snapshot);
}

void D3D12CommandProcessor::PollCompletedSubmission() {
  // Strict ZPD just needs the completion timeline updated and any ready query
  // resolves drained here.
  completion_timeline_->AwaitSubmissionAndUpdateCompleted(0);
  PumpQueryResolves();
}

bool D3D12CommandProcessor::PushTransitionBarrier(
    ID3D12Resource* resource, D3D12_RESOURCE_STATES old_state,
    D3D12_RESOURCE_STATES new_state, UINT subresource) {
  if (old_state == new_state) {
    return false;
  }
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.Transition.pResource = resource;
  barrier.Transition.Subresource = subresource;
  barrier.Transition.StateBefore = old_state;
  barrier.Transition.StateAfter = new_state;
  barriers_.push_back(barrier);
  return true;
}

void D3D12CommandProcessor::PushAliasingBarrier(ID3D12Resource* old_resource,
                                                ID3D12Resource* new_resource) {
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.Aliasing.pResourceBefore = old_resource;
  barrier.Aliasing.pResourceAfter = new_resource;
  barriers_.push_back(barrier);
}

void D3D12CommandProcessor::PushUAVBarrier(ID3D12Resource* resource) {
  D3D12_RESOURCE_BARRIER barrier;
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  barrier.UAV.pResource = resource;
  barriers_.push_back(barrier);
}

void D3D12CommandProcessor::SubmitBarriers() {
  UINT barrier_count = UINT(barriers_.size());
  if (barrier_count != 0) {
    deferred_command_list_.D3DResourceBarrier(barrier_count, barriers_.data());
    barriers_.clear();
  }
}

ID3D12RootSignature* D3D12CommandProcessor::GetRootSignature(
    const DxbcShader* vertex_shader, const DxbcShader* pixel_shader,
    bool tessellated) {
  if (bindless_resources_used_) {
    return tessellated ? root_signature_bindless_ds_
                       : root_signature_bindless_vs_;
  }

  D3D12_SHADER_VISIBILITY vertex_visibility =
      tessellated ? D3D12_SHADER_VISIBILITY_DOMAIN
                  : D3D12_SHADER_VISIBILITY_VERTEX;

  uint32_t texture_count_vertex =
      uint32_t(vertex_shader->GetTextureBindingsAfterTranslation().size());
  uint32_t sampler_count_vertex =
      uint32_t(vertex_shader->GetSamplerBindingsAfterTranslation().size());
  uint32_t texture_count_pixel =
      pixel_shader
          ? uint32_t(pixel_shader->GetTextureBindingsAfterTranslation().size())
          : 0;
  uint32_t sampler_count_pixel =
      pixel_shader
          ? uint32_t(pixel_shader->GetSamplerBindingsAfterTranslation().size())
          : 0;

  // Better put the pixel texture/sampler in the lower bits probably because it
  // changes often.
  uint32_t index = 0;
  uint32_t index_offset = 0;
  index |= texture_count_pixel << index_offset;
  index_offset += D3D12Shader::kMaxTextureBindingIndexBits;
  index |= sampler_count_pixel << index_offset;
  index_offset += D3D12Shader::kMaxSamplerBindingIndexBits;
  index |= texture_count_vertex << index_offset;
  index_offset += D3D12Shader::kMaxTextureBindingIndexBits;
  index |= sampler_count_vertex << index_offset;
  index_offset += D3D12Shader::kMaxSamplerBindingIndexBits;
  index |= uint32_t(vertex_visibility == D3D12_SHADER_VISIBILITY_DOMAIN)
           << index_offset;
  ++index_offset;
  assert_true(index_offset <= 32);

  // Try an existing root signature.
  auto it = root_signatures_bindful_.find(index);
  if (it != root_signatures_bindful_.end()) {
    return it->second;
  }

  // Create a new one.
  D3D12_ROOT_SIGNATURE_DESC desc;
  D3D12_ROOT_PARAMETER parameters[kRootParameter_Bindful_Count_Max];
  desc.NumParameters = kRootParameter_Bindful_Count_Base;
  desc.pParameters = parameters;
  desc.NumStaticSamplers = 0;
  desc.pStaticSamplers = nullptr;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  // Base parameters.

  // Fetch constants.
  {
    auto& parameter = parameters[kRootParameter_Bindful_FetchConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        uint32_t(DxbcShaderTranslator::CbufferRegister::kFetchConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  // Vertex float constants.
  {
    auto& parameter = parameters[kRootParameter_Bindful_FloatConstantsVertex];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        uint32_t(DxbcShaderTranslator::CbufferRegister::kFloatConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = vertex_visibility;
  }

  // Pixel float constants.
  {
    auto& parameter = parameters[kRootParameter_Bindful_FloatConstantsPixel];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        uint32_t(DxbcShaderTranslator::CbufferRegister::kFloatConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  }

  // System constants.
  {
    auto& parameter = parameters[kRootParameter_Bindful_SystemConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        uint32_t(DxbcShaderTranslator::CbufferRegister::kSystemConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  // Bool and loop constants.
  {
    auto& parameter = parameters[kRootParameter_Bindful_BoolLoopConstants];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameter.Descriptor.ShaderRegister =
        uint32_t(DxbcShaderTranslator::CbufferRegister::kBoolLoopConstants);
    parameter.Descriptor.RegisterSpace = 0;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  // Shared memory and, if ROVs are used, EDRAM and the ZPD counter.
  D3D12_DESCRIPTOR_RANGE shared_memory_and_edram_ranges[4];
  {
    auto& parameter = parameters[kRootParameter_Bindful_SharedMemoryAndEdram];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 2;
    parameter.DescriptorTable.pDescriptorRanges =
        shared_memory_and_edram_ranges;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    shared_memory_and_edram_ranges[0].RangeType =
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    shared_memory_and_edram_ranges[0].NumDescriptors = 1;
    shared_memory_and_edram_ranges[0].BaseShaderRegister =
        uint32_t(DxbcShaderTranslator::SRVMainRegister::kSharedMemory);
    shared_memory_and_edram_ranges[0].RegisterSpace =
        uint32_t(DxbcShaderTranslator::SRVSpace::kMain);
    shared_memory_and_edram_ranges[0].OffsetInDescriptorsFromTableStart = 0;
    shared_memory_and_edram_ranges[1].RangeType =
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    shared_memory_and_edram_ranges[1].NumDescriptors = 1;
    shared_memory_and_edram_ranges[1].BaseShaderRegister =
        UINT(DxbcShaderTranslator::UAVRegister::kSharedMemory);
    shared_memory_and_edram_ranges[1].RegisterSpace = 0;
    shared_memory_and_edram_ranges[1].OffsetInDescriptorsFromTableStart = 1;
    if (render_target_cache_->GetPath() ==
        RenderTargetCache::Path::kPixelShaderInterlock) {
      ++parameter.DescriptorTable.NumDescriptorRanges;
      shared_memory_and_edram_ranges[2].RangeType =
          D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      shared_memory_and_edram_ranges[2].NumDescriptors = 1;
      shared_memory_and_edram_ranges[2].BaseShaderRegister =
          UINT(DxbcShaderTranslator::UAVRegister::kEdram);
      shared_memory_and_edram_ranges[2].RegisterSpace = 0;
      shared_memory_and_edram_ranges[2].OffsetInDescriptorsFromTableStart = 2;
      ++parameter.DescriptorTable.NumDescriptorRanges;
      shared_memory_and_edram_ranges[3].RangeType =
          D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      shared_memory_and_edram_ranges[3].NumDescriptors = 1;
      shared_memory_and_edram_ranges[3].BaseShaderRegister =
          UINT(DxbcShaderTranslator::UAVRegister::kZpdRovCounter);
      shared_memory_and_edram_ranges[3].RegisterSpace = 0;
      shared_memory_and_edram_ranges[3].OffsetInDescriptorsFromTableStart = 3;
    }
  }

  // Extra parameters.

  // Pixel textures.
  D3D12_DESCRIPTOR_RANGE range_textures_pixel;
  if (texture_count_pixel > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_textures_pixel;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    range_textures_pixel.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_textures_pixel.NumDescriptors = texture_count_pixel;
    range_textures_pixel.BaseShaderRegister =
        uint32_t(DxbcShaderTranslator::SRVMainRegister::kBindfulTexturesStart);
    range_textures_pixel.RegisterSpace =
        uint32_t(DxbcShaderTranslator::SRVSpace::kMain);
    range_textures_pixel.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  // Pixel samplers.
  D3D12_DESCRIPTOR_RANGE range_samplers_pixel;
  if (sampler_count_pixel > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_samplers_pixel;
    parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    range_samplers_pixel.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    range_samplers_pixel.NumDescriptors = sampler_count_pixel;
    range_samplers_pixel.BaseShaderRegister = 0;
    range_samplers_pixel.RegisterSpace = 0;
    range_samplers_pixel.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  // Vertex textures.
  D3D12_DESCRIPTOR_RANGE range_textures_vertex;
  if (texture_count_vertex > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_textures_vertex;
    parameter.ShaderVisibility = vertex_visibility;
    range_textures_vertex.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range_textures_vertex.NumDescriptors = texture_count_vertex;
    range_textures_vertex.BaseShaderRegister =
        uint32_t(DxbcShaderTranslator::SRVMainRegister::kBindfulTexturesStart);
    range_textures_vertex.RegisterSpace =
        uint32_t(DxbcShaderTranslator::SRVSpace::kMain);
    range_textures_vertex.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  // Vertex samplers.
  D3D12_DESCRIPTOR_RANGE range_samplers_vertex;
  if (sampler_count_vertex > 0) {
    auto& parameter = parameters[desc.NumParameters];
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable.NumDescriptorRanges = 1;
    parameter.DescriptorTable.pDescriptorRanges = &range_samplers_vertex;
    parameter.ShaderVisibility = vertex_visibility;
    range_samplers_vertex.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    range_samplers_vertex.NumDescriptors = sampler_count_vertex;
    range_samplers_vertex.BaseShaderRegister = 0;
    range_samplers_vertex.RegisterSpace = 0;
    range_samplers_vertex.OffsetInDescriptorsFromTableStart = 0;
    ++desc.NumParameters;
  }

  ID3D12RootSignature* root_signature =
      ui::d3d12::util::CreateRootSignature(GetD3D12Provider(), desc);
  if (root_signature == nullptr) {
    XELOGE(
        "Failed to create a root signature with {} pixel textures, {} pixel "
        "samplers, {} vertex textures and {} vertex samplers",
        texture_count_pixel, sampler_count_pixel, texture_count_vertex,
        sampler_count_vertex);
    return nullptr;
  }
  root_signatures_bindful_.emplace(index, root_signature);
  return root_signature;
}
XE_NOINLINE
XE_COLD
uint32_t D3D12CommandProcessor::GetRootBindfulExtraParameterIndices(
    const DxbcShader* vertex_shader, const DxbcShader* pixel_shader,
    RootBindfulExtraParameterIndices& indices_out) {
  uint32_t index = kRootParameter_Bindful_Count_Base;
  if (pixel_shader &&
      !pixel_shader->GetTextureBindingsAfterTranslation().empty()) {
    indices_out.textures_pixel = index++;
  } else {
    indices_out.textures_pixel = RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (pixel_shader &&
      !pixel_shader->GetSamplerBindingsAfterTranslation().empty()) {
    indices_out.samplers_pixel = index++;
  } else {
    indices_out.samplers_pixel = RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (!vertex_shader->GetTextureBindingsAfterTranslation().empty()) {
    indices_out.textures_vertex = index++;
  } else {
    indices_out.textures_vertex =
        RootBindfulExtraParameterIndices::kUnavailable;
  }
  if (!vertex_shader->GetSamplerBindingsAfterTranslation().empty()) {
    indices_out.samplers_vertex = index++;
  } else {
    indices_out.samplers_vertex =
        RootBindfulExtraParameterIndices::kUnavailable;
  }
  return index;
}

uint64_t D3D12CommandProcessor::RequestViewBindfulDescriptors(
    uint64_t previous_heap_index, uint32_t count_for_partial_update,
    uint32_t count_for_full_update, D3D12_CPU_DESCRIPTOR_HANDLE& cpu_handle_out,
    D3D12_GPU_DESCRIPTOR_HANDLE& gpu_handle_out) {
  assert_false(bindless_resources_used_);
  assert_true(submission_open_);
  uint32_t descriptor_index;
  uint64_t current_heap_index = view_bindful_heap_pool_->Request(
      frame_current_, previous_heap_index, count_for_partial_update,
      count_for_full_update, descriptor_index);
  if (current_heap_index ==
      ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    // There was an error.
    return ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  }
  ID3D12DescriptorHeap* heap = view_bindful_heap_pool_->GetLastRequestHeap();
  if (view_bindful_heap_current_ != heap) {
    view_bindful_heap_current_ = heap;
    deferred_command_list_.SetDescriptorHeaps(view_bindful_heap_current_,
                                              sampler_bindful_heap_current_);
  }
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  cpu_handle_out = provider.OffsetViewDescriptor(
      view_bindful_heap_pool_->GetLastRequestHeapCPUStart(), descriptor_index);
  gpu_handle_out = provider.OffsetViewDescriptor(
      view_bindful_heap_pool_->GetLastRequestHeapGPUStart(), descriptor_index);
  return current_heap_index;
}

uint32_t D3D12CommandProcessor::RequestPersistentViewBindlessDescriptor() {
  assert_true(bindless_resources_used_);
  if (!view_bindless_heap_free_.empty()) {
    uint32_t descriptor_index = view_bindless_heap_free_.back();
    view_bindless_heap_free_.pop_back();
    return descriptor_index;
  }
  if (view_bindless_heap_allocated_ >= kViewBindlessHeapSize) {
    return UINT32_MAX;
  }
  return view_bindless_heap_allocated_++;
}

void D3D12CommandProcessor::ReleaseViewBindlessDescriptorImmediately(
    uint32_t descriptor_index) {
  assert_true(bindless_resources_used_);
  view_bindless_heap_free_.push_back(descriptor_index);
}

bool D3D12CommandProcessor::RequestOneUseSingleViewDescriptors(
    uint32_t count, ui::d3d12::util::DescriptorCpuGpuHandlePair* handles_out) {
  assert_true(submission_open_);
  if (!count) {
    return true;
  }
  assert_not_null(handles_out);
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  if (bindless_resources_used_) {
    // Request separate bindless descriptors that will be freed when this
    // submission is completed by the GPU.
    if (count > kViewBindlessHeapSize - view_bindless_heap_allocated_ +
                    view_bindless_heap_free_.size()) {
      return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t descriptor_index;
      if (!view_bindless_heap_free_.empty()) {
        descriptor_index = view_bindless_heap_free_.back();
        view_bindless_heap_free_.pop_back();
      } else {
        descriptor_index = view_bindless_heap_allocated_++;
      }
      view_bindless_one_use_descriptors_.emplace_back(descriptor_index,
                                                      GetCurrentSubmission());
      handles_out[i] =
          std::make_pair(provider.OffsetViewDescriptor(
                             view_bindless_heap_cpu_start_, descriptor_index),
                         provider.OffsetViewDescriptor(
                             view_bindless_heap_gpu_start_, descriptor_index));
    }
  } else {
    // Request a range within the current heap for bindful resources path.
    D3D12_CPU_DESCRIPTOR_HANDLE cpu_handle_start;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_handle_start;
    if (RequestViewBindfulDescriptors(
            ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid, count, count,
            cpu_handle_start, gpu_handle_start) ==
        ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
      return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
      handles_out[i] =
          std::make_pair(provider.OffsetViewDescriptor(cpu_handle_start, i),
                         provider.OffsetViewDescriptor(gpu_handle_start, i));
    }
  }
  return true;
}

ui::d3d12::util::DescriptorCpuGpuHandlePair
D3D12CommandProcessor::GetSystemBindlessViewHandlePair(
    SystemBindlessView view) const {
  assert_true(bindless_resources_used_);
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  return std::make_pair(provider.OffsetViewDescriptor(
                            view_bindless_heap_cpu_start_, uint32_t(view)),
                        provider.OffsetViewDescriptor(
                            view_bindless_heap_gpu_start_, uint32_t(view)));
}

ui::d3d12::util::DescriptorCpuGpuHandlePair
D3D12CommandProcessor::GetEdramUintPow2BindlessSRVHandlePair(
    uint32_t element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kEdramR32UintSRV;
      break;
    case 3:
      view = SystemBindlessView::kEdramR32G32UintSRV;
      break;
    case 4:
      view = SystemBindlessView::kEdramR32G32B32A32UintSRV;
      break;
    default:
      assert_unhandled_case(element_size_bytes_pow2);
      view = SystemBindlessView::kEdramR32UintSRV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

ui::d3d12::util::DescriptorCpuGpuHandlePair
D3D12CommandProcessor::GetEdramUintPow2BindlessUAVHandlePair(
    uint32_t element_size_bytes_pow2) const {
  SystemBindlessView view;
  switch (element_size_bytes_pow2) {
    case 2:
      view = SystemBindlessView::kEdramR32UintUAV;
      break;
    case 3:
      view = SystemBindlessView::kEdramR32G32UintUAV;
      break;
    case 4:
      view = SystemBindlessView::kEdramR32G32B32A32UintUAV;
      break;
    default:
      assert_unhandled_case(element_size_bytes_pow2);
      view = SystemBindlessView::kEdramR32UintUAV;
  }
  return GetSystemBindlessViewHandlePair(view);
}

uint64_t D3D12CommandProcessor::RequestSamplerBindfulDescriptors(
    uint64_t previous_heap_index, uint32_t count_for_partial_update,
    uint32_t count_for_full_update, D3D12_CPU_DESCRIPTOR_HANDLE& cpu_handle_out,
    D3D12_GPU_DESCRIPTOR_HANDLE& gpu_handle_out) {
  assert_false(bindless_resources_used_);
  assert_true(submission_open_);
  uint32_t descriptor_index;
  uint64_t current_heap_index = sampler_bindful_heap_pool_->Request(
      frame_current_, previous_heap_index, count_for_partial_update,
      count_for_full_update, descriptor_index);
  if (current_heap_index ==
      ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    // There was an error.
    return ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  }
  ID3D12DescriptorHeap* heap = sampler_bindful_heap_pool_->GetLastRequestHeap();
  if (sampler_bindful_heap_current_ != heap) {
    sampler_bindful_heap_current_ = heap;
    deferred_command_list_.SetDescriptorHeaps(view_bindful_heap_current_,
                                              sampler_bindful_heap_current_);
  }
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  cpu_handle_out = provider.OffsetSamplerDescriptor(
      sampler_bindful_heap_pool_->GetLastRequestHeapCPUStart(),
      descriptor_index);
  gpu_handle_out = provider.OffsetSamplerDescriptor(
      sampler_bindful_heap_pool_->GetLastRequestHeapGPUStart(),
      descriptor_index);
  return current_heap_index;
}

ID3D12Resource* D3D12CommandProcessor::RequestScratchGPUBuffer(
    uint32_t size, D3D12_RESOURCE_STATES state) {
  assert_true(submission_open_);
  assert_false(scratch_buffer_used_);
  if (!submission_open_ || scratch_buffer_used_ || size == 0) {
    return nullptr;
  }

  if (size <= scratch_buffer_size_) {
    PushTransitionBarrier(scratch_buffer_, scratch_buffer_state_, state);
    scratch_buffer_state_ = state;
    scratch_buffer_used_ = true;
    return scratch_buffer_;
  }

  size = xe::align(size, kScratchBufferSizeIncrement);

  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  D3D12_RESOURCE_DESC buffer_desc;
  ui::d3d12::util::FillBufferResourceDesc(
      buffer_desc, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  ID3D12Resource* buffer;
  if (FAILED(device->CreateCommittedResource(
          &ui::d3d12::util::kHeapPropertiesDefault,
          provider.GetHeapFlagCreateNotZeroed(), &buffer_desc, state, nullptr,
          IID_PPV_ARGS(&buffer)))) {
    XELOGE("Failed to create a {} MB scratch GPU buffer", size >> 20);
    return nullptr;
  }
  if (scratch_buffer_ != nullptr) {
    resources_for_deletion_.emplace_back(GetCurrentSubmission(),
                                         scratch_buffer_);
  }
  scratch_buffer_ = buffer;
  scratch_buffer_size_ = size;
  scratch_buffer_state_ = state;
  scratch_buffer_used_ = true;
  return scratch_buffer_;
}

void D3D12CommandProcessor::ReleaseScratchGPUBuffer(
    ID3D12Resource* buffer, D3D12_RESOURCE_STATES new_state) {
  assert_true(submission_open_);
  assert_true(scratch_buffer_used_);
  scratch_buffer_used_ = false;
  if (buffer == scratch_buffer_) {
    scratch_buffer_state_ = new_state;
  }
}

void D3D12CommandProcessor::SetExternalPipeline(ID3D12PipelineState* pipeline) {
  ++fixed_state_change_;
  triangle_state_valid_ = false;
  if (current_external_pipeline_ != pipeline) {
    current_external_pipeline_ = pipeline;
    current_guest_pipeline_ = nullptr;
    deferred_command_list_.D3DSetPipelineState(pipeline);
  }
}

void D3D12CommandProcessor::SetExternalGraphicsRootSignature(
    ID3D12RootSignature* root_signature) {
  ++fixed_state_change_;
  triangle_state_valid_ = false;
  if (current_graphics_root_signature_ != root_signature) {
    current_graphics_root_signature_ = root_signature;
    deferred_command_list_.D3DSetGraphicsRootSignature(root_signature);
  }
  // Force-invalidate because setting a non-guest root signature.
  current_graphics_root_up_to_date_ = 0;
}

void D3D12CommandProcessor::SetViewport(const D3D12_VIEWPORT& viewport) {
  ++fixed_state_change_;
  triangle_state_valid_ = false;
#if XE_ARCH_AMD64 == 1
  __m128 zero_register = _mm_setzero_ps();
  __m128 ff_viewport_low4 = _mm_loadu_ps(&ff_viewport_.TopLeftX);
  __m128 ff_viewport_high2 =
      _mm_loadl_pi(zero_register, (const __m64*)&ff_viewport_.MinDepth);

  __m128 viewport_low4 = _mm_loadu_ps(&viewport.TopLeftX);
  __m128 viewport_high2 =
      _mm_loadl_pi(zero_register, (const __m64*)&viewport.MinDepth);

  __m128 first_four_cmp = _mm_cmpeq_ps(ff_viewport_low4, viewport_low4);
  __m128 last_two_cmp = _mm_cmpeq_ps(ff_viewport_high2, viewport_high2);

  __m128 combined_condition = _mm_and_ps(first_four_cmp, last_two_cmp);

  int movmask = _mm_movemask_ps(combined_condition);

  XE_UNLIKELY_IF(ff_viewport_update_needed_ || movmask != 0b1111)
#else
  ff_viewport_update_needed_ |= ff_viewport_.TopLeftX != viewport.TopLeftX;
  ff_viewport_update_needed_ |= ff_viewport_.TopLeftY != viewport.TopLeftY;
  ff_viewport_update_needed_ |= ff_viewport_.Width != viewport.Width;
  ff_viewport_update_needed_ |= ff_viewport_.Height != viewport.Height;
  ff_viewport_update_needed_ |= ff_viewport_.MinDepth != viewport.MinDepth;
  ff_viewport_update_needed_ |= ff_viewport_.MaxDepth != viewport.MaxDepth;
  if (XE_UNLIKELY(ff_viewport_update_needed_))
#endif
  {
    ff_viewport_ = viewport;
    deferred_command_list_.RSSetViewport(ff_viewport_);
    ff_viewport_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetScissorRect(const D3D12_RECT& scissor_rect) {
  ++fixed_state_change_;
  triangle_state_valid_ = false;
#if XE_ARCH_AMD64 == 1
  // vtune suggested that this and SetViewport be vectorized, high retiring
  // figure
  __m128i scissor_m128 = _mm_loadu_si128((const __m128i*)&scissor_rect);
  __m128i ff_scissor_m128 = _mm_loadu_si128((const __m128i*)&ff_scissor_);
  __m128i comparison_result = _mm_cmpeq_epi32(scissor_m128, ff_scissor_m128);
  if (ff_scissor_update_needed_ ||
      _mm_movemask_epi8(comparison_result) != 0xFFFF)
#else
  ff_scissor_update_needed_ |= ff_scissor_.left != scissor_rect.left;
  ff_scissor_update_needed_ |= ff_scissor_.top != scissor_rect.top;
  ff_scissor_update_needed_ |= ff_scissor_.right != scissor_rect.right;
  ff_scissor_update_needed_ |= ff_scissor_.bottom != scissor_rect.bottom;

  if (ff_scissor_update_needed_)
#endif
  {
    ff_scissor_ = scissor_rect;
    deferred_command_list_.RSSetScissorRect(ff_scissor_);
    ff_scissor_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetStencilReference(uint32_t stencil_ref) {
  ++fixed_state_change_;
  triangle_state_valid_ = false;
  ff_stencil_ref_update_needed_ |= ff_stencil_ref_ != stencil_ref;
  if (ff_stencil_ref_update_needed_) {
    ff_stencil_ref_ = stencil_ref;
    deferred_command_list_.D3DOMSetStencilRef(stencil_ref);
    ff_stencil_ref_update_needed_ = false;
  }
}

void D3D12CommandProcessor::SetPrimitiveTopology(
    D3D12_PRIMITIVE_TOPOLOGY primitive_topology) {
  if (primitive_topology_ != primitive_topology) {
    primitive_topology_ = primitive_topology;
    deferred_command_list_.D3DIASetPrimitiveTopology(primitive_topology);
  }
}

std::string D3D12CommandProcessor::GetWindowTitleText() const {
  std::ostringstream title;
  title << "Direct3D 12";
  if (render_target_cache_) {
    // Rasterizer-ordered views are a feature very rarely used as of 2020 and
    // that faces adoption complications (outside of Direct3D - on Vulkan - at
    // least), but crucial to Xenia - raise awareness of its usage.
    // https://github.com/KhronosGroup/Vulkan-Ecosystem/issues/27#issuecomment-455712319
    // "In Xenia's title bar "D3D12 ROV" can be seen, which was a surprise, as I
    //  wasn't aware that Xenia D3D12 backend was using Raster Order Views
    //  feature" - oscarbg in that issue.
    switch (render_target_cache_->GetPath()) {
      case RenderTargetCache::Path::kHostRenderTargets:
        title << " - RTV/DSV";
        break;
      case RenderTargetCache::Path::kPixelShaderInterlock:
        title << " - ROV";
        break;
      default:
        break;
    }
    uint32_t draw_resolution_scale_x =
        texture_cache_ ? texture_cache_->draw_resolution_scale_x() : 1;
    uint32_t draw_resolution_scale_y =
        texture_cache_ ? texture_cache_->draw_resolution_scale_y() : 1;
    if (draw_resolution_scale_x > 1 || draw_resolution_scale_y > 1) {
      title << ' ' << draw_resolution_scale_x << 'x' << draw_resolution_scale_y;
    }
  }
  auto* audio_system = kernel_state_->emulator()->audio_system();
  if (audio_system) {
    title << " - " << audio_system->name();
  }
  return title.str();
}

bool D3D12CommandProcessor::SetupContext() {
  if (!CommandProcessor::SetupContext()) {
    XELOGE("Failed to initialize base command processor context");
    return false;
  }

  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  ID3D12CommandQueue* direct_queue = provider.GetDirectQueue();

  completion_timeline_ = ui::d3d12::D3D12GPUCompletionTimeline::Create(device);
  queue_operations_since_submission_completion_timeline_ =
      ui::d3d12::D3D12GPUCompletionTimeline::Create(device);
  if (!completion_timeline_ ||
      !queue_operations_since_submission_completion_timeline_) {
    return false;
  }

  // Create the command list and one allocator because it's needed for a command
  // list.
  ID3D12CommandAllocator* command_allocator;
  if (FAILED(device->CreateCommandAllocator(
          D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&command_allocator)))) {
    XELOGE("Failed to create a command allocator");
    return false;
  }
  command_allocator_writable_first_ = new CommandAllocator;
  command_allocator_writable_first_->command_allocator = command_allocator;
  command_allocator_writable_first_->last_usage_submission = 0;
  command_allocator_writable_first_->next = nullptr;
  command_allocator_writable_last_ = command_allocator_writable_first_;
  if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                       command_allocator, nullptr,
                                       IID_PPV_ARGS(&command_list_)))) {
    XELOGE("Failed to create the graphics command list");
    return false;
  }
  // Initially in open state, wait until a deferred command list submission.
  command_list_->Close();
  command_list_->QueryInterface(IID_PPV_ARGS(&command_list_1_));
  command_list_->QueryInterface(IID_PPV_ARGS(&command_list_2_));

  bindless_resources_used_ =
      cvars::d3d12_bindless &&
      provider.GetResourceBindingTier() >= D3D12_RESOURCE_BINDING_TIER_2;

  // Get the draw resolution scale for the render target cache and the texture
  // cache.
  uint32_t draw_resolution_scale_x, draw_resolution_scale_y;
  bool draw_resolution_scale_not_clamped =
      TextureCache::GetConfigDrawResolutionScale(draw_resolution_scale_x,
                                                 draw_resolution_scale_y);

  bool has_tiled_resources =
      provider.GetTiledResourcesTier() >= D3D12_TILED_RESOURCES_TIER_1;
  if (!TextureCache::ClampDrawResolutionScaleToMaxSupported(
          draw_resolution_scale_x, draw_resolution_scale_y, has_tiled_resources,
          provider.GetVirtualAddressBitsPerResource())) {
    draw_resolution_scale_not_clamped = false;
  }
  if (!draw_resolution_scale_not_clamped) {
    XELOGW(
        "The requested draw resolution scale is not supported by the device or "
        "the emulator, reducing to {}x{}",
        draw_resolution_scale_x, draw_resolution_scale_y);
  }

  shared_memory_ =
      std::make_unique<D3D12SharedMemory>(*this, *memory_, trace_writer_);
  if (!shared_memory_->Initialize()) {
    XELOGE("Failed to initialize shared memory");
    return false;
  }

  // Initialize the render target cache before configuring binding - need to
  // know if using rasterizer-ordered views for the bindless root signature.
  render_target_cache_ = std::make_unique<D3D12RenderTargetCache>(
      *register_file_, *memory_, trace_writer_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this, bindless_resources_used_);
  if (!render_target_cache_->Initialize()) {
    XELOGE("Failed to initialize the render target cache");
    return false;
  }

  // Initialize resource binding.
  constant_buffer_pool_ = std::make_unique<ui::d3d12::D3D12UploadBufferPool>(
      provider,
      std::max(ui::d3d12::D3D12UploadBufferPool::kDefaultPageSize,
               sizeof(float) * 4 * D3D12_REQ_CONSTANT_BUFFER_ELEMENT_COUNT));
  if (bindless_resources_used_) {
    D3D12_DESCRIPTOR_HEAP_DESC view_bindless_heap_desc;
    view_bindless_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    view_bindless_heap_desc.NumDescriptors = kViewBindlessHeapSize;
    view_bindless_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    view_bindless_heap_desc.NodeMask = 0;
    if (FAILED(device->CreateDescriptorHeap(
            &view_bindless_heap_desc, IID_PPV_ARGS(&view_bindless_heap_)))) {
      XELOGE("Failed to create the bindless CBV/SRV/UAV descriptor heap");
      return false;
    }
    view_bindless_heap_cpu_start_ =
        view_bindless_heap_->GetCPUDescriptorHandleForHeapStart();
    view_bindless_heap_gpu_start_ =
        view_bindless_heap_->GetGPUDescriptorHandleForHeapStart();
    view_bindless_heap_allocated_ = uint32_t(SystemBindlessView::kCount);

    D3D12_DESCRIPTOR_HEAP_DESC sampler_bindless_heap_desc;
    sampler_bindless_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    sampler_bindless_heap_desc.NumDescriptors = kSamplerHeapSize;
    sampler_bindless_heap_desc.Flags =
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    sampler_bindless_heap_desc.NodeMask = 0;
    if (FAILED(device->CreateDescriptorHeap(
            &sampler_bindless_heap_desc,
            IID_PPV_ARGS(&sampler_bindless_heap_current_)))) {
      XELOGE("Failed to create the bindless sampler descriptor heap");
      return false;
    }
    sampler_bindless_heap_cpu_start_ =
        sampler_bindless_heap_current_->GetCPUDescriptorHandleForHeapStart();
    sampler_bindless_heap_gpu_start_ =
        sampler_bindless_heap_current_->GetGPUDescriptorHandleForHeapStart();
    sampler_bindless_heap_allocated_ = 0;
  } else {
    view_bindful_heap_pool_ =
        std::make_unique<ui::d3d12::D3D12DescriptorHeapPool>(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            kViewBindfulHeapSize);
    sampler_bindful_heap_pool_ =
        std::make_unique<ui::d3d12::D3D12DescriptorHeapPool>(
            device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerHeapSize);
  }

  if (bindless_resources_used_) {
    // Global bindless resource root signatures.
    // No CBV or UAV descriptor ranges with any descriptors to be allocated
    // dynamically (via RequestPersistentViewBindlessDescriptor or
    // RequestOneUseSingleViewDescriptors) should be here, because they would
    // overlap the unbounded SRV range, which is not allowed on Nvidia Fermi!
    D3D12_ROOT_SIGNATURE_DESC root_signature_bindless_desc;
    D3D12_ROOT_PARAMETER
    root_parameters_bindless[kRootParameter_Bindless_Count];
    root_signature_bindless_desc.NumParameters = kRootParameter_Bindless_Count;
    root_signature_bindless_desc.pParameters = root_parameters_bindless;
    root_signature_bindless_desc.NumStaticSamplers = 0;
    root_signature_bindless_desc.pStaticSamplers = nullptr;
    root_signature_bindless_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    // Fetch constants.
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_FetchConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kFetchConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    // Vertex float constants.
    {
      auto& parameter = root_parameters_bindless
          [kRootParameter_Bindless_FloatConstantsVertex];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kFloatConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    }
    // Pixel float constants.
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_FloatConstantsPixel];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kFloatConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    // Pixel shader descriptor indices.
    {
      auto& parameter = root_parameters_bindless
          [kRootParameter_Bindless_DescriptorIndicesPixel];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kDescriptorIndices);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    // Vertex shader descriptor indices.
    {
      auto& parameter = root_parameters_bindless
          [kRootParameter_Bindless_DescriptorIndicesVertex];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kDescriptorIndices);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
    }
    // System constants.
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_SystemConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kSystemConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    // Bool and loop constants.
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_BoolLoopConstants];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      parameter.Descriptor.ShaderRegister =
          uint32_t(DxbcShaderTranslator::CbufferRegister::kBoolLoopConstants);
      parameter.Descriptor.RegisterSpace = 0;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    // Shared memory SRV and UAV.
    D3D12_DESCRIPTOR_RANGE root_shared_memory_view_ranges[2];
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_SharedMemory];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      parameter.DescriptorTable.NumDescriptorRanges =
          uint32_t(xe::countof(root_shared_memory_view_ranges));
      parameter.DescriptorTable.pDescriptorRanges =
          root_shared_memory_view_ranges;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      {
        auto& range = root_shared_memory_view_ranges[0];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister =
            UINT(DxbcShaderTranslator::SRVMainRegister::kSharedMemory);
        range.RegisterSpace = UINT(DxbcShaderTranslator::SRVSpace::kMain);
        range.OffsetInDescriptorsFromTableStart = 0;
      }
      {
        auto& range = root_shared_memory_view_ranges[1];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister =
            UINT(DxbcShaderTranslator::UAVRegister::kSharedMemory);
        range.RegisterSpace = 0;
        range.OffsetInDescriptorsFromTableStart = 1;
      }
    }
    // Sampler heap.
    D3D12_DESCRIPTOR_RANGE root_bindless_sampler_range;
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_SamplerHeap];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      // Will be appending.
      parameter.DescriptorTable.NumDescriptorRanges = 1;
      parameter.DescriptorTable.pDescriptorRanges =
          &root_bindless_sampler_range;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      root_bindless_sampler_range.RangeType =
          D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
      root_bindless_sampler_range.NumDescriptors = UINT_MAX;
      root_bindless_sampler_range.BaseShaderRegister = 0;
      root_bindless_sampler_range.RegisterSpace = 0;
      root_bindless_sampler_range.OffsetInDescriptorsFromTableStart = 0;
    }
    // View heap.
    D3D12_DESCRIPTOR_RANGE root_bindless_view_ranges[5];
    {
      auto& parameter =
          root_parameters_bindless[kRootParameter_Bindless_ViewHeap];
      parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      // Will be appending.
      parameter.DescriptorTable.NumDescriptorRanges = 0;
      parameter.DescriptorTable.pDescriptorRanges = root_bindless_view_ranges;
      parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      // EDRAM.
      if (render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kPixelShaderInterlock) {
        assert_true(parameter.DescriptorTable.NumDescriptorRanges <
                    xe::countof(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable
                                                    .NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister =
            UINT(DxbcShaderTranslator::UAVRegister::kEdram);
        // ROV ZPD counter.
        range.RegisterSpace = 0;
        range.OffsetInDescriptorsFromTableStart =
            UINT(SystemBindlessView::kEdramR32UintUAV);
        assert_true(parameter.DescriptorTable.NumDescriptorRanges <
                    xe::countof(root_bindless_view_ranges));
        auto& counter_range =
            root_bindless_view_ranges[parameter.DescriptorTable
                                          .NumDescriptorRanges++];
        counter_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        counter_range.NumDescriptors = 1;
        counter_range.BaseShaderRegister =
            UINT(DxbcShaderTranslator::UAVRegister::kZpdRovCounter);
        counter_range.RegisterSpace = 0;
        counter_range.OffsetInDescriptorsFromTableStart =
            UINT(SystemBindlessView::kZpdROVCounterRawUAV);
      }
      // Used UAV and SRV ranges must not overlap on Nvidia Fermi, so textures
      // have OffsetInDescriptorsFromTableStart after all static descriptors of
      // other types.
      // 2D array textures.
      {
        assert_true(parameter.DescriptorTable.NumDescriptorRanges <
                    xe::countof(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable
                                                    .NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            UINT(DxbcShaderTranslator::SRVSpace::kBindlessTextures2DArray);
        range.OffsetInDescriptorsFromTableStart =
            UINT(SystemBindlessView::kUnboundedSRVsStart);
      }
      // 3D textures.
      {
        assert_true(parameter.DescriptorTable.NumDescriptorRanges <
                    xe::countof(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable
                                                    .NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            UINT(DxbcShaderTranslator::SRVSpace::kBindlessTextures3D);
        range.OffsetInDescriptorsFromTableStart =
            UINT(SystemBindlessView::kUnboundedSRVsStart);
      }
      // Cube textures.
      {
        assert_true(parameter.DescriptorTable.NumDescriptorRanges <
                    xe::countof(root_bindless_view_ranges));
        auto& range = root_bindless_view_ranges[parameter.DescriptorTable
                                                    .NumDescriptorRanges++];
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = UINT_MAX;
        range.BaseShaderRegister = 0;
        range.RegisterSpace =
            UINT(DxbcShaderTranslator::SRVSpace::kBindlessTexturesCube);
        range.OffsetInDescriptorsFromTableStart =
            UINT(SystemBindlessView::kUnboundedSRVsStart);
      }
    }
    root_signature_bindless_vs_ = ui::d3d12::util::CreateRootSignature(
        provider, root_signature_bindless_desc);
    if (!root_signature_bindless_vs_) {
      XELOGE(
          "Failed to create the global root signature for bindless resources, "
          "the version for use without tessellation");
      return false;
    }
    root_parameters_bindless[kRootParameter_Bindless_FloatConstantsVertex]
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_DOMAIN;
    root_parameters_bindless[kRootParameter_Bindless_DescriptorIndicesVertex]
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_DOMAIN;
    root_signature_bindless_ds_ = ui::d3d12::util::CreateRootSignature(
        provider, root_signature_bindless_desc);
    if (!root_signature_bindless_ds_) {
      XELOGE(
          "Failed to create the global root signature for bindless resources, "
          "the version for use with tessellation");
      return false;
    }
  }

  primitive_processor_ = std::make_unique<D3D12PrimitiveProcessor>(
      *register_file_, *memory_, trace_writer_, *shared_memory_, *this);
  if (!primitive_processor_->Initialize()) {
    XELOGE("Failed to initialize the geometric primitive processor");
    return false;
  }

  texture_cache_ = D3D12TextureCache::Create(
      *register_file_, *shared_memory_, draw_resolution_scale_x,
      draw_resolution_scale_y, *this, bindless_resources_used_);
  if (!texture_cache_) {
    XELOGE("Failed to initialize the texture cache");
    return false;
  }

  // Fallback for query segment normalization when no draw pinned a scale.
  zpd_draw_resolution_scale_x_ = draw_resolution_scale_x;
  zpd_draw_resolution_scale_y_ = draw_resolution_scale_y;

  pipeline_cache_ = std::make_unique<PipelineCache>(*this, *register_file_,
                                                    *render_target_cache_.get(),
                                                    bindless_resources_used_);
  if (!pipeline_cache_->Initialize()) {
    XELOGE("Failed to initialize the graphics pipeline cache");
    return false;
  }

  D3D12_HEAP_FLAGS heap_flag_create_not_zeroed =
      provider.GetHeapFlagCreateNotZeroed();

  // Create gamma ramp resources.
  gamma_ramp_256_entry_table_up_to_date_ = false;
  gamma_ramp_pwl_up_to_date_ = false;
  D3D12_RESOURCE_DESC gamma_ramp_buffer_desc;
  ui::d3d12::util::FillBufferResourceDesc(
      gamma_ramp_buffer_desc, (256 + 128 * 3) * 4, D3D12_RESOURCE_FLAG_NONE);
  // The first action will be uploading.
  gamma_ramp_buffer_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
  if (FAILED(device->CreateCommittedResource(
          &ui::d3d12::util::kHeapPropertiesDefault, heap_flag_create_not_zeroed,
          &gamma_ramp_buffer_desc, gamma_ramp_buffer_state_, nullptr,
          IID_PPV_ARGS(&gamma_ramp_buffer_)))) {
    XELOGE("Failed to create the gamma ramp buffer");
    return false;
  }
  // The upload buffer is frame-buffered.
  gamma_ramp_buffer_desc.Width *= kQueueFrames;

  if (!GetD3D12Provider().CreateUploadResource(
          heap_flag_create_not_zeroed, &gamma_ramp_buffer_desc,
          D3D12_RESOURCE_STATE_GENERIC_READ,
          IID_PPV_ARGS(&gamma_ramp_upload_buffer_))) {
    XELOGE("Failed to create the gamma ramp upload buffer");
    return false;
  }

  if (FAILED(gamma_ramp_upload_buffer_->Map(
          0, nullptr,
          reinterpret_cast<void**>(&gamma_ramp_upload_buffer_mapping_)))) {
    XELOGE("Failed to map the gamma ramp upload buffer");
    gamma_ramp_upload_buffer_mapping_ = nullptr;
    return false;
  }

  // Initialize compute pipelines for output with gamma ramp.
  D3D12_ROOT_PARAMETER
  apply_gamma_root_parameters[UINT(ApplyGammaRootParameter::kCount)];
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_constants =
        apply_gamma_root_parameters[UINT(ApplyGammaRootParameter::kConstants)];
    apply_gamma_root_parameter_constants.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    apply_gamma_root_parameter_constants.Constants.ShaderRegister = 0;
    apply_gamma_root_parameter_constants.Constants.RegisterSpace = 0;
    apply_gamma_root_parameter_constants.Constants.Num32BitValues =
        sizeof(ApplyGammaConstants) / sizeof(uint32_t);
    apply_gamma_root_parameter_constants.ShaderVisibility =
        D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_dest;
  apply_gamma_root_descriptor_range_dest.RangeType =
      D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  apply_gamma_root_descriptor_range_dest.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_dest.BaseShaderRegister = 0;
  apply_gamma_root_descriptor_range_dest.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_dest.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_dest =
        apply_gamma_root_parameters[UINT(
            ApplyGammaRootParameter::kDestination)];
    apply_gamma_root_parameter_dest.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_dest.DescriptorTable.NumDescriptorRanges = 1;
    apply_gamma_root_parameter_dest.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_dest;
    apply_gamma_root_parameter_dest.ShaderVisibility =
        D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_source;
  apply_gamma_root_descriptor_range_source.RangeType =
      D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  apply_gamma_root_descriptor_range_source.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_source.BaseShaderRegister = 1;
  apply_gamma_root_descriptor_range_source.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_source.OffsetInDescriptorsFromTableStart =
      0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_source =
        apply_gamma_root_parameters[UINT(ApplyGammaRootParameter::kSource)];
    apply_gamma_root_parameter_source.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_source.DescriptorTable.NumDescriptorRanges = 1;
    apply_gamma_root_parameter_source.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_source;
    apply_gamma_root_parameter_source.ShaderVisibility =
        D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE apply_gamma_root_descriptor_range_ramp;
  apply_gamma_root_descriptor_range_ramp.RangeType =
      D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  apply_gamma_root_descriptor_range_ramp.NumDescriptors = 1;
  apply_gamma_root_descriptor_range_ramp.BaseShaderRegister = 0;
  apply_gamma_root_descriptor_range_ramp.RegisterSpace = 0;
  apply_gamma_root_descriptor_range_ramp.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& apply_gamma_root_parameter_gamma_ramp =
        apply_gamma_root_parameters[UINT(ApplyGammaRootParameter::kRamp)];
    apply_gamma_root_parameter_gamma_ramp.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    apply_gamma_root_parameter_gamma_ramp.DescriptorTable.NumDescriptorRanges =
        1;
    apply_gamma_root_parameter_gamma_ramp.DescriptorTable.pDescriptorRanges =
        &apply_gamma_root_descriptor_range_ramp;
    apply_gamma_root_parameter_gamma_ramp.ShaderVisibility =
        D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC apply_gamma_root_signature_desc;
  apply_gamma_root_signature_desc.NumParameters =
      UINT(ApplyGammaRootParameter::kCount);
  apply_gamma_root_signature_desc.pParameters = apply_gamma_root_parameters;
  apply_gamma_root_signature_desc.NumStaticSamplers = 0;
  apply_gamma_root_signature_desc.pStaticSamplers = nullptr;
  apply_gamma_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  *(apply_gamma_root_signature_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateRootSignature(provider,
                                           apply_gamma_root_signature_desc);
  if (!apply_gamma_root_signature_) {
    XELOGE("Failed to create the gamma ramp application root signature");
    return false;
  }
  *(apply_gamma_table_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(
          device, shaders::apply_gamma_table_cs,
          sizeof(shaders::apply_gamma_table_cs),
          apply_gamma_root_signature_.Get());
  if (!apply_gamma_table_pipeline_) {
    XELOGE(
        "Failed to create the 256-entry table gamma ramp application compute "
        "pipeline");
    return false;
  }
  *(apply_gamma_table_fxaa_luma_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(
          device, shaders::apply_gamma_table_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_table_fxaa_luma_cs),
          apply_gamma_root_signature_.Get());
  if (!apply_gamma_table_fxaa_luma_pipeline_) {
    XELOGE(
        "Failed to create the 256-entry table gamma ramp application compute "
        "pipeline with perceptual luma output");
    return false;
  }
  *(apply_gamma_pwl_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(
          device, shaders::apply_gamma_pwl_cs,
          sizeof(shaders::apply_gamma_pwl_cs),
          apply_gamma_root_signature_.Get());
  if (!apply_gamma_pwl_pipeline_) {
    XELOGE("Failed to create the PWL gamma ramp application compute pipeline");
    return false;
  }
  *(apply_gamma_pwl_fxaa_luma_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(
          device, shaders::apply_gamma_pwl_fxaa_luma_cs,
          sizeof(shaders::apply_gamma_pwl_fxaa_luma_cs),
          apply_gamma_root_signature_.Get());
  if (!apply_gamma_pwl_fxaa_luma_pipeline_) {
    XELOGE(
        "Failed to create the PWL gamma ramp application compute pipeline with "
        "perceptual luma output");
    return false;
  }

  // Initialize compute pipelines for post-processing anti-aliasing.
  D3D12_ROOT_PARAMETER fxaa_root_parameters[UINT(FxaaRootParameter::kCount)];
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_constants =
        fxaa_root_parameters[UINT(ApplyGammaRootParameter::kConstants)];
    fxaa_root_parameter_constants.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    fxaa_root_parameter_constants.Constants.ShaderRegister = 0;
    fxaa_root_parameter_constants.Constants.RegisterSpace = 0;
    fxaa_root_parameter_constants.Constants.Num32BitValues =
        sizeof(FxaaConstants) / sizeof(uint32_t);
    fxaa_root_parameter_constants.ShaderVisibility =
        D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE fxaa_root_descriptor_range_dest;
  fxaa_root_descriptor_range_dest.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  fxaa_root_descriptor_range_dest.NumDescriptors = 1;
  fxaa_root_descriptor_range_dest.BaseShaderRegister = 0;
  fxaa_root_descriptor_range_dest.RegisterSpace = 0;
  fxaa_root_descriptor_range_dest.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_dest =
        fxaa_root_parameters[UINT(FxaaRootParameter::kDestination)];
    fxaa_root_parameter_dest.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    fxaa_root_parameter_dest.DescriptorTable.NumDescriptorRanges = 1;
    fxaa_root_parameter_dest.DescriptorTable.pDescriptorRanges =
        &fxaa_root_descriptor_range_dest;
    fxaa_root_parameter_dest.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_DESCRIPTOR_RANGE fxaa_root_descriptor_range_source;
  fxaa_root_descriptor_range_source.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  fxaa_root_descriptor_range_source.NumDescriptors = 1;
  fxaa_root_descriptor_range_source.BaseShaderRegister = 0;
  fxaa_root_descriptor_range_source.RegisterSpace = 0;
  fxaa_root_descriptor_range_source.OffsetInDescriptorsFromTableStart = 0;
  {
    D3D12_ROOT_PARAMETER& fxaa_root_parameter_source =
        fxaa_root_parameters[UINT(FxaaRootParameter::kSource)];
    fxaa_root_parameter_source.ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    fxaa_root_parameter_source.DescriptorTable.NumDescriptorRanges = 1;
    fxaa_root_parameter_source.DescriptorTable.pDescriptorRanges =
        &fxaa_root_descriptor_range_source;
    fxaa_root_parameter_source.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_STATIC_SAMPLER_DESC fxaa_root_sampler;
  fxaa_root_sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  fxaa_root_sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  fxaa_root_sampler.MipLODBias = 0.0f;
  fxaa_root_sampler.MaxAnisotropy = 1;
  fxaa_root_sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  fxaa_root_sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
  fxaa_root_sampler.MinLOD = 0.0f;
  fxaa_root_sampler.MaxLOD = 0.0f;
  fxaa_root_sampler.ShaderRegister = 0;
  fxaa_root_sampler.RegisterSpace = 0;
  fxaa_root_sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC fxaa_root_signature_desc;
  fxaa_root_signature_desc.NumParameters = UINT(FxaaRootParameter::kCount);
  fxaa_root_signature_desc.pParameters = fxaa_root_parameters;
  fxaa_root_signature_desc.NumStaticSamplers = 1;
  fxaa_root_signature_desc.pStaticSamplers = &fxaa_root_sampler;
  fxaa_root_signature_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  *(fxaa_root_signature_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateRootSignature(provider, fxaa_root_signature_desc);
  if (!fxaa_root_signature_) {
    XELOGE("Failed to create the FXAA root signature");
    return false;
  }
  *(fxaa_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(device, shaders::fxaa_cs,
                                             sizeof(shaders::fxaa_cs),
                                             fxaa_root_signature_.Get());
  if (!fxaa_pipeline_) {
    XELOGE("Failed to create the FXAA compute pipeline");
    return false;
  }
  *(fxaa_extreme_pipeline_.ReleaseAndGetAddressOf()) =
      ui::d3d12::util::CreateComputePipeline(device, shaders::fxaa_extreme_cs,
                                             sizeof(shaders::fxaa_extreme_cs),
                                             fxaa_root_signature_.Get());
  if (!fxaa_pipeline_) {
    XELOGE("Failed to create the extreme-quality FXAA compute pipeline");
    return false;
  }

  // Initialize the resolve downscale compute pipeline for scaled resolution
  // readback.
  {
    D3D12_ROOT_PARAMETER resolve_downscale_root_parameters[UINT(
        ResolveDownscaleRootParameter::kCount)];
    {
      D3D12_ROOT_PARAMETER& resolve_downscale_root_parameter_constants =
          resolve_downscale_root_parameters[UINT(
              ResolveDownscaleRootParameter::kConstants)];
      resolve_downscale_root_parameter_constants.ParameterType =
          D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
      resolve_downscale_root_parameter_constants.Constants.ShaderRegister = 0;
      resolve_downscale_root_parameter_constants.Constants.RegisterSpace = 0;
      resolve_downscale_root_parameter_constants.Constants.Num32BitValues =
          sizeof(ResolveDownscaleConstants) / sizeof(uint32_t);
      resolve_downscale_root_parameter_constants.ShaderVisibility =
          D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_DESCRIPTOR_RANGE resolve_downscale_root_descriptor_range_source;
    resolve_downscale_root_descriptor_range_source.RangeType =
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    resolve_downscale_root_descriptor_range_source.NumDescriptors = 1;
    resolve_downscale_root_descriptor_range_source.BaseShaderRegister = 0;
    resolve_downscale_root_descriptor_range_source.RegisterSpace = 0;
    resolve_downscale_root_descriptor_range_source
        .OffsetInDescriptorsFromTableStart = 0;
    {
      D3D12_ROOT_PARAMETER& resolve_downscale_root_parameter_source =
          resolve_downscale_root_parameters[UINT(
              ResolveDownscaleRootParameter::kSource)];
      resolve_downscale_root_parameter_source.ParameterType =
          D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      resolve_downscale_root_parameter_source.DescriptorTable
          .NumDescriptorRanges = 1;
      resolve_downscale_root_parameter_source.DescriptorTable
          .pDescriptorRanges = &resolve_downscale_root_descriptor_range_source;
      resolve_downscale_root_parameter_source.ShaderVisibility =
          D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_DESCRIPTOR_RANGE resolve_downscale_root_descriptor_range_dest;
    resolve_downscale_root_descriptor_range_dest.RangeType =
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    resolve_downscale_root_descriptor_range_dest.NumDescriptors = 1;
    resolve_downscale_root_descriptor_range_dest.BaseShaderRegister = 0;
    resolve_downscale_root_descriptor_range_dest.RegisterSpace = 0;
    resolve_downscale_root_descriptor_range_dest
        .OffsetInDescriptorsFromTableStart = 0;
    {
      D3D12_ROOT_PARAMETER& resolve_downscale_root_parameter_dest =
          resolve_downscale_root_parameters[UINT(
              ResolveDownscaleRootParameter::kDestination)];
      resolve_downscale_root_parameter_dest.ParameterType =
          D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      resolve_downscale_root_parameter_dest.DescriptorTable
          .NumDescriptorRanges = 1;
      resolve_downscale_root_parameter_dest.DescriptorTable.pDescriptorRanges =
          &resolve_downscale_root_descriptor_range_dest;
      resolve_downscale_root_parameter_dest.ShaderVisibility =
          D3D12_SHADER_VISIBILITY_ALL;
    }
    D3D12_ROOT_SIGNATURE_DESC resolve_downscale_root_signature_desc;
    resolve_downscale_root_signature_desc.NumParameters =
        UINT(ResolveDownscaleRootParameter::kCount);
    resolve_downscale_root_signature_desc.pParameters =
        resolve_downscale_root_parameters;
    resolve_downscale_root_signature_desc.NumStaticSamplers = 0;
    resolve_downscale_root_signature_desc.pStaticSamplers = nullptr;
    resolve_downscale_root_signature_desc.Flags =
        D3D12_ROOT_SIGNATURE_FLAG_NONE;
    *(resolve_downscale_root_signature_.ReleaseAndGetAddressOf()) =
        ui::d3d12::util::CreateRootSignature(
            provider, resolve_downscale_root_signature_desc);
    if (!resolve_downscale_root_signature_) {
      XELOGE("Failed to create the resolve downscale root signature");
      return false;
    }
    *(resolve_downscale_pipeline_.ReleaseAndGetAddressOf()) =
        ui::d3d12::util::CreateComputePipeline(
            device, shaders::resolve_downscale_cs,
            sizeof(shaders::resolve_downscale_cs),
            resolve_downscale_root_signature_.Get());
    if (!resolve_downscale_pipeline_) {
      XELOGE("Failed to create the resolve downscale compute pipeline");
      return false;
    }
  }

  if (bindless_resources_used_) {
    // Create the system bindless descriptors once all resources are
    // initialized.
    // kNullRawSRV.
    ui::d3d12::util::CreateBufferRawSRV(
        device,
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kNullRawSRV)),
        nullptr, 0);
    // kNullRawUAV.
    ui::d3d12::util::CreateBufferRawUAV(
        device,
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kNullRawUAV)),
        nullptr, 0);
    // kNullTexture2DArray.
    D3D12_SHADER_RESOURCE_VIEW_DESC null_srv_desc;
    null_srv_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    null_srv_desc.Shader4ComponentMapping =
        D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(
            D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0,
            D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0,
            D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0,
            D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0);
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    null_srv_desc.Texture2DArray.MostDetailedMip = 0;
    null_srv_desc.Texture2DArray.MipLevels = 1;
    null_srv_desc.Texture2DArray.FirstArraySlice = 0;
    null_srv_desc.Texture2DArray.ArraySize = 1;
    null_srv_desc.Texture2DArray.PlaneSlice = 0;
    null_srv_desc.Texture2DArray.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kNullTexture2DArray)));
    // kNullTexture3D.
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    null_srv_desc.Texture3D.MostDetailedMip = 0;
    null_srv_desc.Texture3D.MipLevels = 1;
    null_srv_desc.Texture3D.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kNullTexture3D)));
    // kNullTextureCube.
    null_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
    null_srv_desc.TextureCube.MostDetailedMip = 0;
    null_srv_desc.TextureCube.MipLevels = 1;
    null_srv_desc.TextureCube.ResourceMinLODClamp = 0.0f;
    device->CreateShaderResourceView(
        nullptr, &null_srv_desc,
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kNullTextureCube)));
    // kSharedMemoryRawSRV.
    shared_memory_->WriteRawSRVDescriptor(provider.OffsetViewDescriptor(
        view_bindless_heap_cpu_start_,
        uint32_t(SystemBindlessView::kSharedMemoryRawSRV)));
    // kSharedMemoryRawUAV.
    shared_memory_->WriteRawUAVDescriptor(provider.OffsetViewDescriptor(
        view_bindless_heap_cpu_start_,
        uint32_t(SystemBindlessView::kSharedMemoryRawUAV)));
    // kEdramRawSRV.
    render_target_cache_->WriteEdramRawSRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramRawSRV)));
    // kEdramR32UintSRV.
    render_target_cache_->WriteEdramUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32UintSRV)),
        2);
    // kEdramR32G32UintSRV.
    render_target_cache_->WriteEdramUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32G32UintSRV)),
        3);
    // kEdramR32G32B32A32UintSRV.
    render_target_cache_->WriteEdramUintPow2SRVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32G32B32A32UintSRV)),
        4);
    // kEdramRawUAV.
    render_target_cache_->WriteEdramRawUAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramRawUAV)));
    // kEdramR32UintUAV.
    render_target_cache_->WriteEdramUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32UintUAV)),
        2);
    // kEdramR32G32UintUAV.
    render_target_cache_->WriteEdramUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32G32UintUAV)),
        3);
    // kEdramR32G32B32A32UintUAV.
    render_target_cache_->WriteEdramUintPow2UAVDescriptor(
        provider.OffsetViewDescriptor(
            view_bindless_heap_cpu_start_,
            uint32_t(SystemBindlessView::kEdramR32G32B32A32UintUAV)),
        4);
    // kZpdROVCounterRawUAV.
    WriteZPDROVCounterRawUAVDescriptor(provider.OffsetViewDescriptor(
        view_bindless_heap_cpu_start_,
        uint32_t(SystemBindlessView::kZpdROVCounterRawUAV)));
    // kGammaRampTableSRV.
    WriteGammaRampSRV(false,
                      provider.OffsetViewDescriptor(
                          view_bindless_heap_cpu_start_,
                          uint32_t(SystemBindlessView::kGammaRampTableSRV)));
    // kGammaRampPWLSRV.
    WriteGammaRampSRV(true,
                      provider.OffsetViewDescriptor(
                          view_bindless_heap_cpu_start_,
                          uint32_t(SystemBindlessView::kGammaRampPWLSRV)));
  }

  // Initialize the ZPD occlusion query pool and resources.
  zpd_host_query_pool_ = std::make_unique<D3D12ZPDQueryPool>();
  EnsureZPDQueryResources();

  pix_capture_requested_.store(false, std::memory_order_relaxed);
  pix_capturing_ = false;

  // Just not to expose uninitialized memory.
  std::memset(&system_constants_, 0, sizeof(system_constants_));

  return true;
}

void D3D12CommandProcessor::SetCommandPriority(bool enable) {
  // IssueSwap runs on the GPU worker. Never change process priority or
  // guest thread policy. Leave pre-existing non-normal priorities alone.
  if (enable && !priority_owner_) {
    if (GetThreadPriority(GetCurrentThread()) == THREAD_PRIORITY_NORMAL &&
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL)) {
      priority_owner_ = GetCurrentThreadId();
    }
  } else if (!enable && priority_owner_ &&
             priority_owner_ == GetCurrentThreadId()) {
    if (GetThreadPriority(GetCurrentThread()) != THREAD_PRIORITY_ABOVE_NORMAL ||
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL)) {
      priority_owner_ = 0;
    }
  }
}

void D3D12CommandProcessor::ShutdownContext() {
  guest_cost::Begin(false);
  SetCommandPriority(false);
  AwaitAllQueueOperationsCompletion();
  // Join before releasing command storage, pipeline objects or D3D interfaces.
  replay_worker_.reset();
  replay_published_ = 0;
  replay_eligible_ = false;

  for (auto& pair : readback_buffers_) {
    ui::d3d12::util::ReleaseAndNull(pair.second.buffers[0]);
    ui::d3d12::util::ReleaseAndNull(pair.second.buffers[1]);
  }
  readback_buffers_.clear();

  ui::d3d12::util::ReleaseAndNull(memexport_readback_buffer_);
  memexport_readback_buffer_size_ = 0;

  ShutdownZPDQueryResources();
  zpd_host_query_pool_.reset();

  ui::d3d12::util::ReleaseAndNull(scratch_buffer_);
  scratch_buffer_size_ = 0;

  for (const std::pair<uint64_t, ID3D12Resource*>& resource_for_deletion :
       resources_for_deletion_) {
    resource_for_deletion.second->Release();
  }
  resources_for_deletion_.clear();

  fxaa_source_texture_submission_ = 0;
  fxaa_source_texture_.Reset();

  resolve_downscale_buffer_.Reset();
  resolve_downscale_buffer_size_ = 0;
  resolve_downscale_pipeline_.Reset();
  resolve_downscale_root_signature_.Reset();

  fxaa_extreme_pipeline_.Reset();
  fxaa_pipeline_.Reset();
  fxaa_root_signature_.Reset();

  apply_gamma_pwl_fxaa_luma_pipeline_.Reset();
  apply_gamma_pwl_pipeline_.Reset();
  apply_gamma_table_fxaa_luma_pipeline_.Reset();
  apply_gamma_table_pipeline_.Reset();
  apply_gamma_root_signature_.Reset();

  // Unmapping will be done implicitly by the destruction.
  gamma_ramp_upload_buffer_mapping_ = nullptr;
  gamma_ramp_upload_buffer_.Reset();
  gamma_ramp_buffer_.Reset();

  texture_cache_.reset();

  pipeline_cache_.reset();

  primitive_processor_.reset();

  // Shut down binding - bindless descriptors may be owned by subsystems like
  // the texture cache.

  // Root signatures are used by pipelines, thus freed after the pipelines.
  for (auto& signature : indirect_triangles_) {
    ui::d3d12::util::ReleaseAndNull(signature);
  }
  indirect_attempted_ = indirect_available_ = use_indirect_ = false;
  ui::d3d12::util::ReleaseAndNull(root_signature_bindless_ds_);
  ui::d3d12::util::ReleaseAndNull(root_signature_bindless_vs_);
  for (auto it : root_signatures_bindful_) {
    it.second->Release();
  }
  root_signatures_bindful_.clear();

  if (bindless_resources_used_) {
    texture_cache_bindless_sampler_map_.clear();
    for (const auto& sampler_bindless_heap_overflowed :
         sampler_bindless_heaps_overflowed_) {
      sampler_bindless_heap_overflowed.first->Release();
    }
    sampler_bindless_heaps_overflowed_.clear();
    sampler_bindless_heap_allocated_ = 0;
    ui::d3d12::util::ReleaseAndNull(sampler_bindless_heap_current_);
    view_bindless_one_use_descriptors_.clear();
    view_bindless_heap_free_.clear();
    ui::d3d12::util::ReleaseAndNull(view_bindless_heap_);
  } else {
    sampler_bindful_heap_pool_.reset();
    view_bindful_heap_pool_.reset();
  }
  constant_buffer_pool_.reset();

  render_target_cache_.reset();

  shared_memory_.reset();

  deferred_command_list_.Reset();
  ui::d3d12::util::ReleaseAndNull(command_list_1_);
  ui::d3d12::util::ReleaseAndNull(command_list_2_);
  ui::d3d12::util::ReleaseAndNull(command_list_);
  ClearCommandAllocatorCache();

  frame_open_ = false;
  frame_current_ = 1;
  frame_completed_ = 0;
  std::memset(closed_frame_submissions_, 0, sizeof(closed_frame_submissions_));

  queue_operations_since_submission_completion_timeline_.reset();

  submission_open_ = false;
  completion_timeline_.reset();

  device_removed_ = false;

  CommandProcessor::ShutdownContext();
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteRegisterForceinline(uint32_t index,
                                                     uint32_t value) {
  // Parallel range check: is index within any of these GPU register ranges?
  // Each range maps to a bit in movmask (by byte pair position).
  register_file_->values[index] = value;
#if XE_ARCH_AMD64
  __m128i to_rangecheck = _mm_set1_epi16(static_cast<short>(index));
  __m128i lower_bounds = _mm_setr_epi16(
      XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 - 1,
      XE_GPU_REG_SHADER_CONSTANT_000_X - 1,
      XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 - 1, XE_GPU_REG_SCRATCH_REG0 - 1,
      XE_GPU_REG_COHER_STATUS_HOST - 1, XE_GPU_REG_DC_LUT_RW_INDEX - 1, 0, 0);
  __m128i upper_bounds = _mm_setr_epi16(
      XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1,
      XE_GPU_REG_SHADER_CONSTANT_511_W + 1,
      XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1, XE_GPU_REG_SCRATCH_REG7 + 1,
      XE_GPU_REG_COHER_STATUS_HOST + 1, XE_GPU_REG_DC_LUT_30_COLOR + 1, 0, 0);
  __m128i is_above_lower = _mm_cmpgt_epi16(to_rangecheck, lower_bounds);
  __m128i is_below_upper = _mm_cmplt_epi16(to_rangecheck, upper_bounds);
  __m128i is_within_range = _mm_and_si128(is_above_lower, is_below_upper);
  uint32_t movmask = static_cast<uint32_t>(_mm_movemask_epi8(is_within_range));
#else
  auto in_range = [index](uint32_t lo, uint32_t hi) -> uint32_t {
    return (index > lo && index < hi) ? 0x3 : 0;
  };
  uint32_t movmask = 0;
  movmask |= in_range(XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 - 1,
                      XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1)
             << 0;
  movmask |= in_range(XE_GPU_REG_SHADER_CONSTANT_000_X - 1,
                      XE_GPU_REG_SHADER_CONSTANT_511_W + 1)
             << 2;
  movmask |= in_range(XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 - 1,
                      XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1)
             << 4;
  movmask |= in_range(XE_GPU_REG_SCRATCH_REG0 - 1, XE_GPU_REG_SCRATCH_REG7 + 1)
             << 6;
  movmask |= in_range(XE_GPU_REG_COHER_STATUS_HOST - 1,
                      XE_GPU_REG_COHER_STATUS_HOST + 1)
             << 8;
  movmask |=
      in_range(XE_GPU_REG_DC_LUT_RW_INDEX - 1, XE_GPU_REG_DC_LUT_30_COLOR + 1)
      << 10;
#endif

  if (movmask) {
    if (movmask & (1 << 3)) {
      if (frame_open_) {
        uint32_t float_constant_index =
            (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
        uint64_t float_constant_mask = 1ULL << (float_constant_index & 63);

        if (float_constant_index >= 256) {
          float_constant_index =
              static_cast<unsigned char>(float_constant_index);
          if (current_float_constant_map_pixel_[float_constant_index >> 6] &
              float_constant_mask) {  // take advantage of x86
                                      // modulus shift
            cbuffer_binding_float_pixel_.up_to_date = false;
          }
        } else {
          if (current_float_constant_map_vertex_[float_constant_index >> 6] &
              float_constant_mask) {
            cbuffer_binding_float_vertex_.up_to_date = false;
          }
        }
      }
    } else if (movmask & (1 << 5)) {
      cbuffer_binding_bool_loop_.up_to_date = false;
    } else if (movmask & (1 << 1)) {
      InvalidateFetchWords(index, 1);

      texture_cache_->TextureFetchConstantWritten(
          (index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
    } else {
      HandleSpecialRegisterWrite(index, value);
    }
  } else {
    _ReadWriteBarrier();
    return;
  }
}
// todo: bit-pack the bools and use bitarith to reduce branches
void D3D12CommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  LogRegisterSet(index, value);
  WriteRegisterForceinline(index, value);
}

void D3D12CommandProcessor::WriteRegistersFromMem(uint32_t start_index,
                                                  uint32_t* base,
                                                  uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<0, 0xFFFF>(start_index, base,
                                                      num_registers);
}

void D3D12CommandProcessor::WriteALURangeFromRing(xe::RingBuffer* ring,
                                                  uint32_t base,
                                                  uint32_t num_times) {
  WriteRegisterRangeFromRing_WithKnownBound<
      XE_GPU_REG_SHADER_CONSTANT_000_X, XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0>(
      ring, base + XE_GPU_REG_SHADER_CONSTANT_000_X, num_times);
}

void D3D12CommandProcessor::WriteFetchRangeFromRing(xe::RingBuffer* ring,
                                                    uint32_t base,
                                                    uint32_t num_times) {
  WriteRegisterRangeFromRing_WithKnownBound<0x4800, 0x5002>(ring, base + 0x4800,
                                                            num_times);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteBoolRangeFromRing(xe::RingBuffer* ring,
                                                   uint32_t base,
                                                   uint32_t num_times) {
  // D3D12CommandProcessor::WriteRegisterRangeFromRing(ring, base + 0x4900,
  //                                                   num_times);

  WriteRegisterRangeFromRing_WithKnownBound<0x4900, 0x5002>(ring, base + 0x4900,
                                                            num_times);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteLoopRangeFromRing(xe::RingBuffer* ring,
                                                   uint32_t base,
                                                   uint32_t num_times) {
  // D3D12CommandProcessor::WriteRegisterRangeFromRing(ring, base + 0x4908,
  //                                                   num_times);

  WriteRegisterRangeFromRing_WithKnownBound<0x4908, 0x5002>(ring, base + 0x4908,
                                                            num_times);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteREGISTERSRangeFromRing(xe::RingBuffer* ring,
                                                        uint32_t base,
                                                        uint32_t num_times) {
  // D3D12CommandProcessor::WriteRegisterRangeFromRing(ring, base + 0x2000,
  //                                                  num_times);

  WriteRegisterRangeFromRing_WithKnownBound<0x2000, 0x2000 + 0x800>(
      ring, base + 0x2000, num_times);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteALURangeFromMem(uint32_t start_index,
                                                 uint32_t* base,
                                                 uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<
      XE_GPU_REG_SHADER_CONSTANT_000_X, XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0>(
      start_index + 0x4000, base, num_registers);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteFetchRangeFromMem(uint32_t start_index,
                                                   uint32_t* base,
                                                   uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<0x4800, 0x5002>(start_index + 0x4800,
                                                           base, num_registers);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteBoolRangeFromMem(uint32_t start_index,
                                                  uint32_t* base,
                                                  uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<0x4900, 0x5002>(start_index + 0x4900,
                                                           base, num_registers);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteLoopRangeFromMem(uint32_t start_index,
                                                  uint32_t* base,
                                                  uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<0x4908, 0x5002>(start_index + 0x4908,
                                                           base, num_registers);
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteREGISTERSRangeFromMem(uint32_t start_index,
                                                       uint32_t* base,
                                                       uint32_t num_registers) {
  WriteRegisterRangeFromMem_WithKnownBound<0x2000, 0x2000 + 0x800>(
      start_index + 0x2000, base, num_registers);
}
/*
wraparound rarely happens, so its best to hoist this out of
writeregisterrangefromring, and structure the two functions so that this can be
tail called
*/
XE_NOINLINE
void D3D12CommandProcessor::WriteRegisterRangeFromRing_WraparoundCase(
    xe::RingBuffer* ring, uint32_t base, uint32_t num_registers) {
  // we already brought it into L2 earlier
  RingBuffer::ReadRange range =
      ring->BeginPrefetchedRead<swcache::PrefetchTag::Level1>(num_registers *
                                                              sizeof(uint32_t));

  uint32_t num_regs_firstrange =
      static_cast<uint32_t>(range.first_length / sizeof(uint32_t));

  D3D12CommandProcessor::WriteRegistersFromMem(
      base, reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.first)),
      num_regs_firstrange);

  D3D12CommandProcessor::WriteRegistersFromMem(
      base + num_regs_firstrange,
      reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.second)),
      num_registers - num_regs_firstrange);

  ring->EndRead(range);
}
void D3D12CommandProcessor::WriteRegisterRangeFromRing(xe::RingBuffer* ring,
                                                       uint32_t base,
                                                       uint32_t num_registers) {
  RingBuffer::ReadRange range =
      ring->BeginRead(num_registers * sizeof(uint32_t));

  XE_LIKELY_IF(!range.second) {
    WriteRegistersFromMem(
        base, reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.first)),
        num_registers);

    ring->EndRead(range);
  }
  else {
    return WriteRegisterRangeFromRing_WraparoundCase(ring, base, num_registers);
  }
}

template <uint32_t register_lower_bound, uint32_t register_upper_bound>
constexpr bool bounds_may_have_reg(uint32_t reg) {
  return reg >= register_lower_bound && reg < register_upper_bound;
}

template <uint32_t register_lower_bound, uint32_t register_upper_bound>
constexpr bool bounds_may_have_bounds(uint32_t reg, uint32_t last_reg) {
  return bounds_may_have_reg<register_lower_bound, register_upper_bound>(reg) ||
         bounds_may_have_reg<register_lower_bound, register_upper_bound>(
             last_reg);
}
XE_FORCEINLINE
void D3D12CommandProcessor::WriteShaderConstantsFromMem(
    uint32_t start_index, uint32_t* base, uint32_t num_registers) {
  bool installed = false;
  if (stream_draws_ && num_registers &&
      start_index < RegisterFile::kRegisterCount &&
      num_registers <= RegisterFile::kRegisterCount - start_index) {
    auto* dest = &register_file_->values[start_index];
    if (stream_context_ && num_registers <= RegisterPatch::kMaximum &&
        (num_registers >= 9 || num_registers == 5 || num_registers == 7)) {
      const auto patch = RegisterPatch::Apply(dest, base, num_registers);
      if (!patch.count) {
        ++repeated_constants_;
        return;
      }
      installed = true;
      trimmed_shader_words_ += num_registers - patch.count;
      start_index += patch.first;
      num_registers = patch.count;
    } else {
      const auto update = draw_stream_enabled_
                              ? DrawStream::Replace(dest, base, num_registers)
                              : DrawStream::Update::kUnsupported;
      installed = update == DrawStream::Update::kChanged;
      if (!installed && (update == DrawStream::Update::kSame ||
                         RepeatedShaderWords(dest, base, num_registers))) {
        ++repeated_constants_;
        return;
      }
    }
  }
  if (frame_open_ && num_registers) {
    const uint32_t component = start_index - XE_GPU_REG_SHADER_CONSTANT_000_X;
    if (cbuffer_binding_float_vertex_.up_to_date &&
        TouchesFloatBank(current_float_constant_map_vertex_, 0, component,
                         num_registers)) {
      cbuffer_binding_float_vertex_.up_to_date = false;
    }
    if (cbuffer_binding_float_pixel_.up_to_date &&
        TouchesFloatBank(current_float_constant_map_pixel_, 256, component,
                         num_registers)) {
      cbuffer_binding_float_pixel_.up_to_date = false;
    }
  }

  // maybe use non-temporal copy if possible...
  if (!installed) {
    copy_and_swap_32_unaligned(&register_file_->values[start_index], base,
                               num_registers);
  }
}
XE_FORCEINLINE
void D3D12CommandProcessor::WriteBoolLoopFromMem(uint32_t start_index,
                                                 uint32_t* base,
                                                 uint32_t num_registers) {
  if (stream_context_ && num_registers &&
      num_registers <= RegisterPatch::kMaximum &&
      start_index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
      start_index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1 - num_registers) {
    const auto patch = RegisterPatch::Apply(
        &register_file_->values[start_index], base, num_registers);
    if (patch.count) {
      cbuffer_binding_bool_loop_.up_to_date = false;
    } else {
      ++repeated_controls_;
    }
    return;
  }
  cbuffer_binding_bool_loop_.up_to_date = false;
  copy_and_swap_32_unaligned(&register_file_->values[start_index], base,
                             num_registers);
}
XE_FORCEINLINE
void D3D12CommandProcessor::InvalidateFetchWords(uint32_t first,
                                               uint32_t length) {
  if (stream_context_ && cbuffer_binding_fetch_.up_to_date) {
    static_assert(FetchCoverage::kAll == FetchUploadPlan::kAll);
    const uint32_t previous = current_fetch_lines_;
    current_fetch_lines_ = FetchCoverage::AfterWrite(
        previous, first - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0, length);
    if (current_fetch_lines_) {
      preserved_fetches_ += current_fetch_lines_ == previous;
      fetch_written_ = true;
      return;
    }
  }
  cbuffer_binding_fetch_.up_to_date = false;
}

XE_FORCEINLINE
void D3D12CommandProcessor::WriteFetchFromMem(uint32_t start_index,
                                              uint32_t* base,
                                              uint32_t num_registers) {
  bool installed = false;
  if (stream_draws_ && num_registers &&
      start_index < RegisterFile::kRegisterCount &&
      num_registers <= RegisterFile::kRegisterCount - start_index) {
    auto* dest = &register_file_->values[start_index];
    if (stream_context_ && num_registers <= RegisterPatch::kMaximum &&
        num_registers > 6) {
      const auto patch = RegisterPatch::Apply(dest, base, num_registers);
      if (!patch.count) {
        ++repeated_fetches_;
        return;
      }
      installed = true;
      trimmed_shader_words_ += num_registers - patch.count;
      start_index += patch.first;
      num_registers = patch.count;
    } else {
      const auto update = draw_stream_enabled_
                              ? DrawStream::Replace(dest, base, num_registers)
                              : DrawStream::Update::kUnsupported;
      installed = update == DrawStream::Update::kChanged;
      if (!installed && (update == DrawStream::Update::kSame ||
                         RepeatedShaderWords(dest, base, num_registers))) {
        ++repeated_fetches_;
        return;
      }
    }
  }
  InvalidateFetchWords(start_index, num_registers);

  uint32_t first_fetch =
      ((start_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) / 6);
  uint32_t last_fetch =  // i think last_fetch should be inclusive if its modulo
                         // is nz...
      (((start_index + num_registers - 1) -
        XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) /
       6);
  texture_cache_->TextureFetchConstantsWritten(first_fetch, last_fetch);

  if (!installed) {
    copy_and_swap_32_unaligned(&register_file_->values[start_index], base,
                               num_registers);
  }
}

void D3D12CommandProcessor::WritePossiblySpecialRegistersFromMem(
    uint32_t start_index, uint32_t* base, uint32_t numregs) {
  uint32_t end = numregs + start_index;
  for (uint32_t index = start_index; index < end; ++index, ++base) {
    uint32_t value = xe::load_and_swap<uint32_t>(base);

    register_file_->values[index] = value;

    unsigned expr = 0;

    expr |= (index - XE_GPU_REG_SCRATCH_REG0 < 8);

    expr |= (index == XE_GPU_REG_COHER_STATUS_HOST);

    expr |= ((index - XE_GPU_REG_DC_LUT_RW_INDEX) <=
             (XE_GPU_REG_DC_LUT_30_COLOR - XE_GPU_REG_DC_LUT_RW_INDEX));

    if (expr == 0) {
    } else {
      HandleSpecialRegisterWrite(index, value);
    }
  }
}
template <uint32_t register_lower_bound, uint32_t register_upper_bound>
XE_FORCEINLINE void
D3D12CommandProcessor::WriteRegisterRangeFromMem_WithKnownBound(
    uint32_t start_index, uint32_t* base, uint32_t num_registers) {
  uint32_t end = start_index + num_registers;
  LogRegisterSets(start_index, base, num_registers);
  uint32_t current_index = start_index;

  // Each callback advances the cursor. A packet crossing a register bank
  // must consume only the remaining words, even after the first split.
  auto get_end_before_qty = [&end, &current_index](uint32_t regnum) {
    return std::min<uint32_t>(regnum, end) - current_index;
  };
#define REGULAR_WRITE_CALLBACK(s, e, i, b, n) \
  copy_and_swap_32_unaligned(&register_file_->values[i], b, n)
#define WRITE_FETCH_CONSTANTS_CALLBACK(str, er, ind, b, n) \
  WriteFetchFromMem(ind, b, n)
#define SPECIAL_REG_RANGE_CALLBACK(str, edr, ind, bs, n) \
  WritePossiblySpecialRegistersFromMem(ind, bs, n)
#define WRITE_SHADER_CONSTANTS_CALLBACK(start_range, end_range, index, base, \
                                        n)                                   \
  WriteShaderConstantsFromMem(index, base, n)
#define WRITE_BOOL_LOOP_CALLBACK(s, e, i, b, n) WriteBoolLoopFromMem(i, b, n)

#define DO_A_RANGE(start_range, end_range, cb)                       \
  if constexpr (start_range >= register_lower_bound ||               \
                end_range > register_lower_bound) {                  \
    if (current_index < (end_range)) {                               \
      uint32_t ntowrite = get_end_before_qty(end_range);             \
      cb((start_range), (end_range), current_index, base, ntowrite); \
      current_index += ntowrite;                                     \
      base += ntowrite;                                              \
    }                                                                \
    if (current_index >= end) {                                      \
      return;                                                        \
    }                                                                \
  }

#define REFRESH_MSVC_RANGE()                              \
  XE_MSVC_ASSUME(current_index >= register_lower_bound && \
                 current_index < register_upper_bound)

  REFRESH_MSVC_RANGE();

  DO_A_RANGE(0, XE_GPU_REG_SCRATCH_REG0, REGULAR_WRITE_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_SCRATCH_REG0, XE_GPU_REG_DC_LUT_30_COLOR + 1,
             SPECIAL_REG_RANGE_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_DC_LUT_30_COLOR + 1, XE_GPU_REG_SHADER_CONSTANT_000_X,
             REGULAR_WRITE_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_SHADER_CONSTANT_000_X,
             XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0,
             WRITE_SHADER_CONSTANTS_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0,
             XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5 + 1,
             WRITE_FETCH_CONSTANTS_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031,
             XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1, WRITE_BOOL_LOOP_CALLBACK);
  REFRESH_MSVC_RANGE();
  DO_A_RANGE(XE_GPU_REG_SHADER_CONSTANT_LOOP_31 + 1, 65536,
             REGULAR_WRITE_CALLBACK);
}
template <uint32_t register_lower_bound, uint32_t register_upper_bound>
XE_FORCEINLINE void
D3D12CommandProcessor::WriteRegisterRangeFromRing_WithKnownBound(
    xe::RingBuffer* ring, uint32_t base, uint32_t num_registers) {
  RingBuffer::ReadRange range =
      ring->BeginRead(num_registers * sizeof(uint32_t));

  XE_LIKELY_IF(!range.second) {
    WriteRegisterRangeFromMem_WithKnownBound<register_lower_bound,
                                             register_upper_bound>(
        base, reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.first)),
        num_registers);

    ring->EndRead(range);
  }
  else {
    return WriteRegisterRangeFromRing_WraparoundCase(ring, base, num_registers);
  }
}
XE_NOINLINE
void D3D12CommandProcessor::WriteOneRegisterFromRing(uint32_t base,
                                                     uint32_t num_times) {
  auto read = reader_.BeginPrefetchedRead<swcache::PrefetchTag::Level1>(
      num_times * sizeof(uint32_t));

  uint32_t first_length = read.first_length / sizeof(uint32_t);

  for (uint32_t i = 0; i < first_length; ++i) {
    D3D12CommandProcessor::WriteRegister(
        base, xe::load_and_swap<uint32_t>(read.first + (sizeof(uint32_t) * i)));
  }

  XE_UNLIKELY_IF(read.second) {
    uint32_t second_length = read.second_length / sizeof(uint32_t);

    for (uint32_t i = 0; i < second_length; ++i) {
      D3D12CommandProcessor::WriteRegister(
          base,
          xe::load_and_swap<uint32_t>(read.second + (sizeof(uint32_t) * i)));
    }
  }
  reader_.EndRead(read);
}
void D3D12CommandProcessor::OnGammaRamp256EntryTableValueWritten() {
  gamma_ramp_256_entry_table_up_to_date_ = false;
}

void D3D12CommandProcessor::OnGammaRampPWLValueWritten() {
  gamma_ramp_pwl_up_to_date_ = false;
}

void D3D12CommandProcessor::IssueSwap(uint32_t frontbuffer_ptr,
                                      uint32_t frontbuffer_width,
                                      uint32_t frontbuffer_height) {
  SCOPE_profile_cpu_f("gpu");

  const uint64_t session = graphics_system_->title_session();
  const bool report = cvars::waw_frame_report &&
                      static_cast<uint32_t>(session) == 0x4156081C;
  if (session != waw_session_ || report != waw_reporting_) {
    guest_cost::Begin(report && cvars::waw_upload_survey);
    scene_cache::playing.store(false, std::memory_order_relaxed);
    waw_session_ = session;
    waw_window_ = {};
    waw_draw_paths_ = {};
    waw_edges_ = {};
    waw_work_.Reset();
    frame_activity::Take();
    inherited_contexts_ = audited_contexts_ = 0;
    preserved_fetches_ = avoided_uploads_ = 0;
    retained_contexts_ = trimmed_shader_words_ = repeated_controls_ = 0;
    waw_cadence_.Reset();
    display::Feedback().Set(session, 0, display::kTick);
    deferred_command_list_.ConsumeIndirectStats();
    waw_cpu_baseline_valid_ = false;
    waw_guest_thread_ticks_.clear();
    waw_draw_sample_serial_ = 0;
    late_carry_ = 0;
    bound_triangles_ = bound_views_ = rebound_raster_hits_ = 0;
    joined_draws_ = kept_targets_ = kept_scales_ = 0;
    read_only_reuses_ = 0;
    resident_attempts_ = resident_packets_ = 0;
    run_budget_ = {};
    joined_primaries_ = 0;
    run_matches_ = run_checks_ = run_hits_ = depth_run_hits_ = 0;
    geometry_misses_ = geometry_resumed_ = 0;
    gap_stats_ = {};
    index_view_.stats = {};
    register_groups_ = register_packets_ = short_draw_packets_ = 0;
    run_resumes_ = stream_draws_read_ = stream_skipped_ = 0;
    stream_handoffs_ = stream_forwarded_ = stream_padding_ = 0;
    stream_flag_events_ = 0;
    packet_budget_ = {};
    packet_runs_ = false;
    replay_compare_enabled_ = compact_compare_enabled_ = false;
    priority_period_ = false;
    repeated_constants_ = repeated_fetches_ = 0;
    swap_tail_ms_ = 0;
    native_indices_ = raster_audits_ = 0;
    static_raster_hits_ = descriptor_hits_ = 0;
    swap_source_ms_ = swap_acquire_ms_ = swap_close_ms_ = queue_execute_ms_ = 0;
    replay_serial_lists_ = replay_parallel_lists_ = 0;
    replay_total_bytes_ = replay_parallel_bytes_ = 0;
    replay_finish_ms_ = 0;
    shared_memory_->ConsumeRangeRequestStats();
    shared_memory_->ConsumeUploadWindowCounts();
    shared_memory_->ConsumeGeometryWindows();
    shared_memory_->ConsumeWriteLocality();
    shared_memory_->ConsumePrearmed();
    Clock::ConsumeTickReadEstimate();
    render_target_cache_->ConsumeHostTargetHits();
    texture_cache_->ResetSamplerCounters();
    waw_reporting_ = report;
    measure_ring_idle_ = report;
    ring_idle_ms_ = register_wait_ms_ = 0;
    ring_idle_count_ = index_reuses_ = packed_uploads_ = 0;
    pipeline_candidates_ = pipeline_hits_ = pipeline_checks_ = 0;
  }
  packet_budget_.EndFrame(packet_runs_, register_groups_, register_packets_,
                          short_draw_packets_);
  if (!packet_budget_.Allow()) packet_runs_ = false;
  if (report) {
    ChargeDrawModes();
    const auto now = std::chrono::steady_clock::now();
    // Read CPU accounting only at window boundaries, not on every frame/draw.
    uint64_t render_cpu_ticks = 0, process_cpu_ticks = 0;
    std::unordered_map<uint32_t, uint64_t> guest_cpu_ticks;
    std::unordered_map<uint32_t, std::string> guest_names;
    bool cpu_valid = false;
    const bool cpu_boundary = waw_window_.previous_ms < 0.0 ||
        waw_window_.count + 1 == GuestSwapWindow::kIntervals;
    if (cpu_boundary) {
      FILETIME created{}, exited{}, kernel{}, user{};
      auto ticks = [](const FILETIME& value) -> uint64_t {
        return (uint64_t(value.dwHighDateTime) << 32) | value.dwLowDateTime;
      };
      const bool thread_ok = GetThreadTimes(GetCurrentThread(), &created,
                                            &exited, &kernel, &user) != FALSE;
      if (thread_ok) render_cpu_ticks = ticks(kernel) + ticks(user);
      const bool process_ok = GetProcessTimes(GetCurrentProcess(), &created,
                                              &exited, &kernel, &user) != FALSE;
      if (process_ok) process_cpu_ticks = ticks(kernel) + ticks(user);
      cpu_valid = thread_ok && process_ok;
      // XThread owns the host thread handle. Hold an object_ref while reading it,
      // and sample only every 120 guest swaps to keep profiling overhead small.
      if (kernel_state_) {
        for (uint32_t id : kernel_state_->GetAllThreadIDs()) {
          auto guest = kernel_state_->GetThreadByID(id);
          if (!guest || !guest->thread()) continue;
          auto* host = guest->thread();
          FILETIME thread_created{}, thread_exited{}, thread_kernel{},
              thread_user{};
          if (GetThreadTimes(static_cast<HANDLE>(host->native_handle()),
                             &thread_created, &thread_exited, &thread_kernel,
                             &thread_user)) {
            guest_cpu_ticks[id] = ticks(thread_kernel) + ticks(thread_user);
            guest_names[id] = host->name();
          }
        }
      }
    }
    if (waw_window_.previous_ms < 0.0) {
      waw_render_cpu_ticks_ = render_cpu_ticks;
      waw_process_cpu_ticks_ = process_cpu_ticks;
      waw_cpu_baseline_valid_ = cpu_valid;
      waw_guest_thread_ticks_ = guest_cpu_ticks;
    }
    const auto& per_swap = shared_memory_->PeekRangeRequestStats();
    const bool complete = waw_window_.AddTimedSwap(
        now, per_swap.uploads, per_swap.uploaded_pages);
    const auto& deadline = waw_window_.deadline;
    if (cvars::waw_upload_survey) {
      const auto jit = guest_cost::Take(guest_cost::kTranslate);
      const auto io = guest_cost::Take(guest_cost::kRead);
      const auto tex = guest_cost::Take(guest_cost::kTexture);
      if (jit.us >= 800 || io.us >= 800 || tex.us >= 7000 ||
          (deadline.interval && (jit.calls || io.calls))) {
        XELOGI("WAW_LOAD frame={} translations={} jit_us={} reads={} "
               "read_us={} textures={} texture_us={}", deadline.interval,
               jit.calls, jit.us, io.calls, io.us, tex.calls, tex.us);
      }
    }
    waw_edges_.Record(deadline.report.count);
    waw_work_.Record(deadline.report.count, waw_window_.draws,
                     frame_activity::Take());
    scene_cache::playing.store(
        scene_cache::Scene(waw_work_.DrawsAt(deadline.report.count)),
        std::memory_order_relaxed);
    auto& feedback = display::Feedback();
    const int64_t now_ns = display::Ns(now);
    const int64_t cadence_ns = waw_cadence_.Observe(
        now_ns, feedback.output.Get(session), feedback.tick.Get(session));
    feedback.Set(session, now_ns, cadence_ns);
    // Report the first miss immediately, even if this window never fills.
    // Do not print a separate line on every late swap during a slowdown.
    if (deadline.first_failure) {
      XELOGI("WAW_OVER15 frame={} ns={}", deadline.interval,
             deadline.report.ns[deadline.report.count - 1]);
    }
    if (complete) {
      const auto& budget = waw_window_.budget.report;
      auto& sorted = waw_window_.intervals_ms;
      // Report tail latency and the actual number of missed frame budgets,
      // including isolated stalls invisible in the average and p95.
      uint32_t over_30 = 0, over_40ms = 0, over_50ms = 0;
      uint32_t streak = late_carry_, longest_streak = 0;
      for (double ms : sorted) {
        const bool late = ms > (1000.0 / 30.0);
        over_30 += uint32_t(late);
        over_40ms += uint32_t(ms > 40.0);
        over_50ms += uint32_t(ms > 50.0);
        streak = late ? streak + 1 : 0;
        longest_streak = std::max(longest_streak, streak);
      }
      late_carry_ = streak;
      std::sort(sorted.begin(), sorted.end());
      double total = 0.0;
      for (double interval : sorted) total += interval;
      const bool cpu_delta_valid = cpu_valid && waw_cpu_baseline_valid_ &&
          render_cpu_ticks >= waw_render_cpu_ticks_ &&
          process_cpu_ticks >= waw_process_cpu_ticks_;
      const double render_cpu_ms = cpu_delta_valid
          ? double(render_cpu_ticks - waw_render_cpu_ticks_) / 10000.0 : -1.0;
      const double process_cpu_ms = cpu_delta_valid
          ? double(process_cpu_ticks - waw_process_cpu_ticks_) / 10000.0 : -1.0;
      double guest_threads_cpu_ms = 0.0;
      std::vector<std::pair<uint32_t, double>> guest_deltas;
      for (const auto& [id, current] : guest_cpu_ticks) {
        auto previous = waw_guest_thread_ticks_.find(id);
        if (previous == waw_guest_thread_ticks_.end() ||
            current < previous->second) continue;
        double delta_ms = double(current - previous->second) / 10000.0;
        guest_threads_cpu_ms += delta_ms;
        guest_deltas.emplace_back(id, delta_ms);
      }
      std::sort(guest_deltas.begin(), guest_deltas.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
      std::string guest_top;
      for (size_t i = 0; i < std::min<size_t>(guest_deltas.size(), 8); ++i) {
        const auto [id, ms] = guest_deltas[i];
        if (i) guest_top += ",";
        guest_top += std::to_string(id) + ":" + guest_names[id] + ":" +
                     std::to_string(int(ms + 0.5));
      }
      const auto range_stats = shared_memory_->ConsumeRangeRequestStats();
      const auto windows = shared_memory_->ConsumeUploadWindowCounts();
      const auto locality = shared_memory_->ConsumeWriteLocality();
      const auto ahead = shared_memory_->ConsumePrearmed();
      const auto indirect = deferred_command_list_.ConsumeIndirectStats();
      XELOGI("WAW_FRAME n={} end={} swap_fps={:.2f} p50_ms={:.2f} "
             "p95_ms={:.2f} max_ms={:.2f} draw_attempts={} "
             "pending_pipeline_draws={} submission_fence_wait_ms={:.2f} "
             "submission_fence_waits={} query_pool_wait_ms={:.2f} "
             "query_pool_waits={} query_resolve_wait_ms={:.2f} "
             "query_resolve_waits={} cpu_timing_valid={} "
             "render_thread_cpu_ms={:.3f} render_thread_cpu_pct={:.2f} "
             "process_cpu_ms={:.3f} draw_samples={} "
             "sampled_prep_wall_ms={:.3f} sampled_rt_wall_ms={:.3f} "
             "sampled_pipeline_wall_ms={:.3f} sampled_texture_wall_ms={:.3f} "
             "sampled_binding_wall_ms={:.3f} sampled_emit_wall_ms={:.3f} "
             "range_requests={} range_cache_hits={} "
             "guest_threads_cpu_ms={:.3f} guest_top_cpu_ms={} "
             "primary_ends={} primary_submits={} anchored_clock={} "
             "tick_reads_est={} overlap_lists={} serial_lists={} "
             "overlap_bytes={} total_bytes={} replay_finish_ms={:.3f} "
             "ring_idle_ms={:.3f} ring_idle_count={} compact_draws={} "
             "index_reuses={} packed_uploads={} target_hits={} "
             "swap_work_ms={:.3f} register_wait_ms={:.3f} "
             "fast_draws={} pipeline_candidates={} pipeline_hits={} "
             "page_hits={} sampler_hits={} sampler_lookups={} "
             "pipeline_checks={} pipeline_failed={} sampler_failed={} "
             "stream_draws={} priority_draws={} wide_hits={} batch_hits={} "
             "resident_hits={} locked_scans={} uploads={} "
             "constant_repeats={} fetch_repeats={} swap_tail_ms={:.3f} "
             "triangle_draws={} direct_indices={} raster_hits={} "
             "descriptor_hits={} raster_checks={} raster_failed={} "
             "swap_source_ms={:.3f} swap_acquire_ms={:.3f} "
             "swap_close_ms={:.3f} queue_execute_ms={:.3f} "
             "over_30_budget={} over_40ms={} over_50ms={} "
             "late_streak={} p99_ms={:.2f} run_matches={} run_checks={} "
             "run_hits={} run_failed={} joined_primaries={} rebound_raster={} "
             "bound_triangles={} bound_views={} resident_draws={} "
             "read_only_reuses={} resident_attempts={} resident_packets={} "
             "upload_pages={} upload_frames={} write_events={} "
             "tight_writes={} kept_pages={} write_sweeps={} depth_reuse={} run_resumes={} "
             "stream_draw_packets={} stream_skipped={} "
             "register_groups={} register_packets={} short_draw_packets={} "
             "geometry_groups={} geometry_extra={} geometry_refused={} "
             "write_halves={} write_conflicts={} "
             "local_writes={} local_kept={} local_conflicts={} "
             "over_35_budget={} rolling_35_count={} rolling_35_misses={} "
             "rolling_35_worst_ms={:.3f} "
             "measured_draws={} measured_uploads={} measured_pages={} "
             "late_draws={} late_uploads={} late_pages={} "
             "worst_draws={} worst_uploads={} worst_pages={} "
             "joined_draws={} kept_targets={} kept_scales={} mode_batches={} "
             "indirect_ready={} indirect_groups={} indirect_updates={} "
             "indirect_direct={} indirect_replaced={} indirect_restores={} "
             "indirect_appended={} indirect_bytes={} indirect_spans={} "
             "stream_handoffs={} stream_forwarded={} stream_padding={}",
             sorted.size(), deadline.interval, sorted.size() * 1000.0 /
             std::max(total, 0.001), (sorted[59] + sorted[60]) * 0.5,
             sorted[113], sorted.back(), waw_window_.draws,
             waw_window_.pending_pipeline_draws,
             waw_window_.submission_wait.milliseconds, waw_window_.submission_wait.calls,
             waw_window_.query_pool_wait.milliseconds, waw_window_.query_pool_wait.calls,
             waw_window_.query_resolve_wait.milliseconds, waw_window_.query_resolve_wait.calls,
             cpu_delta_valid, render_cpu_ms,
             cpu_delta_valid ? render_cpu_ms * 100.0 / std::max(total, 0.001) : -1.0,
             process_cpu_ms, waw_window_.draw_samples,
             waw_window_.draw_phase_ms[0], waw_window_.draw_phase_ms[1],
             waw_window_.draw_phase_ms[2], waw_window_.draw_phase_ms[3],
             waw_window_.draw_phase_ms[4], waw_window_.draw_phase_ms[5],
             range_stats.requests, range_stats.cache_hits,
             guest_threads_cpu_ms, guest_top,
             waw_window_.primary_ends, waw_window_.primary_submits,
             Clock::IsAnchored(), Clock::ConsumeTickReadEstimate(),
             replay_parallel_lists_, replay_serial_lists_,
             replay_parallel_bytes_, replay_total_bytes_, replay_finish_ms_,
             ring_idle_ms_, ring_idle_count_, waw_window_.modes.compact,
             index_reuses_ + run_hits_, packed_uploads_,
             render_target_cache_->ConsumeHostTargetHits(),
             waw_window_.swap_work_ms, register_wait_ms_, waw_window_.modes.fast,
             pipeline_candidates_ + run_hits_, pipeline_hits_ + run_hits_,
             range_stats.page_hits,
             texture_cache_->sampler_memo_hits(),
             texture_cache_->sampler_memo_lookups(), pipeline_checks_,
             uint32_t(pipeline_reuse_failed_),
             uint32_t(texture_cache_->sampler_memo_failed()),
             waw_window_.modes.stream, waw_window_.modes.priority, range_stats.wide_hits,
             range_stats.batch_hits, range_stats.resident_hits,
             range_stats.locked_scans, range_stats.uploads,
             repeated_constants_, repeated_fetches_, swap_tail_ms_,
             waw_window_.modes.triangles, native_indices_ + run_hits_,
             static_raster_hits_ + run_hits_,
             descriptor_hits_, raster_audits_, uint32_t(triangle_failed_),
             swap_source_ms_, swap_acquire_ms_, swap_close_ms_,
             queue_execute_ms_, over_30, over_40ms, over_50ms, longest_streak,
             sorted[118], run_matches_, run_checks_, run_hits_,
             uint32_t(triangle_runs_failed_), joined_primaries_,
             rebound_raster_hits_, bound_triangles_, bound_views_,
             waw_window_.modes.resident, read_only_reuses_, resident_attempts_,
             resident_packets_, range_stats.uploaded_pages, windows.frames,
             windows.faults, windows.narrow, windows.kept, windows.sweeps,
             depth_run_hits_, run_resumes_, stream_draws_read_, stream_skipped_,
             register_groups_, register_packets_,
             short_draw_packets_, range_stats.geometry_groups,
             range_stats.geometry_extra, range_stats.geometry_refused,
             windows.halves, windows.conflicts,
             windows.local, windows.local_kept, windows.local_conflicts,
             budget.over_target, budget.windows, budget.misses,
             budget.worst_window_ms,
             budget.measured.draws, budget.measured.uploads, budget.measured.pages,
             budget.late.draws, budget.late.uploads, budget.late.pages,
             budget.worst.draws, budget.worst.uploads, budget.worst.pages,
             joined_draws_, kept_targets_, kept_scales_,
             waw_window_.modes.batches, uint32_t(use_indirect_),
             indirect.groups, indirect.updates, indirect.fallbacks,
             uint64_t(indirect.groups - indirect.tail_groups) *
                     IndirectTriangles::kDraws +
                 indirect.appended + indirect.tail_draws,
             indirect.restores, indirect.appended, indirect.bytes,
             indirect.spans, stream_handoffs_, stream_forwarded_,
             stream_padding_);
      const auto cadence = waw_cadence_.Finish(
          waw_window_.draws, total / sorted.size(),
          queue_execute_ms_ / sorted.size());
      XELOGI("WAW_PACE end={} samples={} ready={} adjusted={} locked={} "
             "source={} hz={:.6f} residual={:.5f} phase={:.5f} target={:.5f} "
             "period={} stopped={}",
             deadline.interval, cadence.samples, cadence.good,
             cadence.adjusted, cadence.locked, cadence.source, cadence.hz,
             cadence.residual, cadence.phase, cadence.target, cadence.period,
             uint32_t(cadence.stopped));
      uint32_t selected_lengths = 0, locks_saved = 0;
      const auto copies = shared_memory_->ConsumeUploadComparison(
          selected_lengths, locks_saved);
      XELOGI("WAW_COPY end={} eligible={} pages={} linear={} linear_pages={} "
             "reused_locks={} exact={} direct={} adjacent={} "
             "reference={} reference_pages={} reference_ns={} "
             "candidate={} candidate_pages={} candidate_ns={} "
             "epochs={} wins={} med_old_ns={} med_new_ns={} mask={} skipped={}",
             deadline.interval, copies.eligible, copies.eligible_pages,
             copies.streamed, copies.streamed_pages, locks_saved,
             windows.exact_pages, windows.direct_pages, windows.adjacent_pages,
             copies.sampled[0], copies.timed_pages[0], copies.ns[0],
             copies.sampled[1], copies.timed_pages[1], copies.ns[1],
             copies.decisions, copies.wins, copies.median_old, copies.median_new,
             selected_lengths, copies.skipped);
      if (locality.frames) {
        XELOGI("WAW_LOCAL end={} frames={} trials={} trims={} pages={} "
               "retries={} prefix={} active={} backoff={}",
               deadline.interval, locality.frames, locality.trials,
               locality.trims, locality.pages, locality.retries,
               locality.prefix, locality.active, locality.backoff);
      }
      if (cvars::waw_watch_ahead) {
        XELOGI("WAW_PREP end={} groups={} pages={} used={} revoked={}",
               deadline.interval, ahead.groups, ahead.pages, ahead.used,
               ahead.revoked);
      }
      XELOGI("WAW_BATCH end={} tails={} tail_draws={} api_saved={} "
             "skipped_restores={} small_groups={} small_draws={} "
             "triples={} quads={}",
             deadline.interval, indirect.tail_groups, indirect.tail_draws,
             indirect.tail_saved, indirect.skipped_restores,
             indirect.small_groups, indirect.small_draws, indirect.triples,
             indirect.quads);
      const auto paths = waw_draw_paths_.Consume();
      XELOGI("WAW_PATH end={} "
             "run={},{},{},{} resume={},{},{},{} resident={},{},{},{} "
             "general={},{},{},{} upload={},{},{},{} "
             "audit={},{},{},{} failed={},{},{},{}",
             deadline.interval,
             paths[DrawPathTimer::kRun].n, paths[DrawPathTimer::kRun].ns,
             paths[DrawPathTimer::kRun].peak, paths[DrawPathTimer::kRun].pages,
             paths[DrawPathTimer::kResume].n, paths[DrawPathTimer::kResume].ns,
             paths[DrawPathTimer::kResume].peak, paths[DrawPathTimer::kResume].pages,
             paths[DrawPathTimer::kResident].n, paths[DrawPathTimer::kResident].ns,
             paths[DrawPathTimer::kResident].peak, paths[DrawPathTimer::kResident].pages,
             paths[DrawPathTimer::kGeneral].n, paths[DrawPathTimer::kGeneral].ns,
             paths[DrawPathTimer::kGeneral].peak, paths[DrawPathTimer::kGeneral].pages,
             paths[DrawPathTimer::kUpload].n, paths[DrawPathTimer::kUpload].ns,
             paths[DrawPathTimer::kUpload].peak, paths[DrawPathTimer::kUpload].pages,
             paths[DrawPathTimer::kAudit].n, paths[DrawPathTimer::kAudit].ns,
             paths[DrawPathTimer::kAudit].peak, paths[DrawPathTimer::kAudit].pages,
             paths[DrawPathTimer::kFailed].n, paths[DrawPathTimer::kFailed].ns,
             paths[DrawPathTimer::kFailed].peak, paths[DrawPathTimer::kFailed].pages);
      XELOGI("WAW_TRANSFER end={} resume_enabled={} lock_reuse={} "
             "fills={} ranges={} groups={} extra={} joined={}",
             deadline.interval, uint32_t(resume_geometry_),
             uint32_t(shared_memory_->UploadLockReuseEnabled()),
             range_stats.resumed_uploads, range_stats.resumed_ranges,
             range_stats.resumed_groups, range_stats.resumed_extra,
             range_stats.joined_ranges);
      const auto blocks = block_profile::Take();
      if (blocks.total) {
        const auto& b = blocks.kinds;
        const auto& s = blocks.sizes;
        XELOGI("WAW_BLOCKS end={} total={} sizes={},{},{},{},{} other={} "
               "jump={} test={} read_test={} read={} write={} copy={} "
               "vector={} shuffle={} scalar={} direct={} indirect={} "
               "external={} returns={} barrier={} clock={}",
               deadline.interval, blocks.total, s[0], s[1], s[2], s[3], s[4],
               b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9],
               b[10], b[11], b[12], b[13], b[14], b[15]);
      }
      const auto survey = shared_memory_->TakeUploadSurvey();
      if (survey.frames) {
        XELOGI("WAW_SURVEY end={} frames={} calls={} parts={} pages={} "
               "seen={} again={} equal={} recent={} recent_equal={} "
               "few_edits={} many_edits={} ready={} protect={} transfer={} "
               "finish={} peak={}",
               deadline.interval, survey.frames, survey.calls, survey.parts,
               survey.pages, survey.observed, survey.again, survey.equal,
               survey.recent, survey.recent_equal, survey.few_edits,
               survey.other, survey.prepare, survey.protect, survey.transfer,
               survey.finish, survey.peak);
      }
      const auto additional = shared_memory_->ConsumeGeometryWindows();
      XELOGI("WAW_WINDOWS end={} frames={} requests={} crossing={} missing={} "
             "stale={} cooling={} hits={} pages={}",
             deadline.interval, additional.frames, additional.requests,
             additional.crossing, additional.missing, additional.stale,
             additional.cooling, additional.hits, additional.pages);
      const auto& ib = index_view_.stats;
      XELOGI("WAW_INDEX end={} enabled={} candidates={} copies={} pages={} "
             "reused={} limited={} unavailable={} retry={} draws={} continued={}",
             deadline.interval, uint32_t(index_view_.enabled()), ib.candidates,
             ib.copies, ib.pages, ib.reused, ib.limited, ib.unavailable,
             ib.retry, ib.draws, ib.continued);
      XELOGI("WAW_GAPS end={} inputs={} skipped={} refused={} failed={} "
             "retry={} slow={} with_upload={} uploads={} pages={} "
             "moving={} wide={}",
             deadline.interval, gap_stats_.inputs, gap_stats_.skipped,
             gap_stats_.refused, gap_stats_.failed, gap_stats_.retry,
             gap_stats_.slow, gap_stats_.with_upload, gap_stats_.uploads,
             gap_stats_.pages, range_stats.footprints.moving_indices,
             range_stats.footprints.wide_hits);
      XELOGI("WAW_CONTEXT end={} enabled={} inherited={} checked={} disabled={} "
             "mmio={} untouched_writes={} avoided_fetches={} "
             "retained={} trimmed_words={} control_repeats={} "
             "geometry_misses={} geometry_resumed={} footprint_probes={} "
             "footprint_reused={} footprint_bypassed={} flag_events={}",
             deadline.interval, uint32_t(stream_context_), inherited_contexts_,
             audited_contexts_, uint32_t(stream_context_failed_),
             uint32_t(graphics_system_->has_context_mmio()),
             preserved_fetches_, avoided_uploads_, retained_contexts_,
             trimmed_shader_words_, repeated_controls_,
             geometry_misses_, geometry_resumed_, range_stats.footprints.probes,
             range_stats.footprints.reused, range_stats.footprints.bypassed,
             stream_flag_events_);
      inherited_contexts_ = audited_contexts_ = 0;
      preserved_fetches_ = avoided_uploads_ = 0;
      retained_contexts_ = trimmed_shader_words_ = repeated_controls_ = 0;
      const auto& strict = deadline.report;
      XELOGI("WAW_EDGE end={} width={} height={} mask={}", deadline.interval,
             frontbuffer_width, frontbuffer_height, waw_edges_.Mask());
      XELOGI("WAW_WORK end={} activity={} draws={} actions={}",
             deadline.interval, waw_work_.Activity(), waw_work_.Draws(),
             waw_work_.Actions());
      if (waw_work_.HasTest()) {
        XELOGI("WAW_TEST end={} phases={}", deadline.interval,
               waw_work_.TestPhases());
      }
      waw_work_.Reset();
      XELOGI("WAW_DEADLINE end={} n={} misses={} invalid={} max_ns={} "
             "longest={} late_draws={} late_uploads={} late_pages={} ns={}",
             deadline.interval, strict.count, strict.missed, strict.invalid,
             strict.peak_ns, strict.longest, strict.late.draws,
             strict.late.uploads, strict.late.pages, strict.Intervals());
      bound_triangles_ = bound_views_ = rebound_raster_hits_ = 0;
      joined_draws_ = kept_targets_ = kept_scales_ = 0;
      read_only_reuses_ = 0;
      resident_attempts_ = resident_packets_ = 0;
      joined_primaries_ = 0;
      run_matches_ = run_checks_ = run_hits_ = depth_run_hits_ = 0;
      geometry_misses_ = geometry_resumed_ = 0;
      gap_stats_ = {};
      index_view_.stats = {};
      register_groups_ = register_packets_ = short_draw_packets_ = 0;
      run_resumes_ = stream_draws_read_ = stream_skipped_ = 0;
      stream_handoffs_ = stream_forwarded_ = stream_padding_ = 0;
      stream_flag_events_ = 0;
      packet_budget_.ResetCounters();
      native_indices_ = raster_audits_ = 0;
      static_raster_hits_ = descriptor_hits_ = 0;
      swap_source_ms_ = swap_acquire_ms_ = swap_close_ms_ = queue_execute_ms_ = 0;
      repeated_constants_ = repeated_fetches_ = 0;
      swap_tail_ms_ = 0;
      if (replay_compare_enabled_) priority_period_ = !priority_period_;
      texture_cache_->ResetSamplerCounters();
      ring_idle_ms_ = register_wait_ms_ = 0;
      ring_idle_count_ = index_reuses_ = packed_uploads_ = 0;
      pipeline_candidates_ = pipeline_hits_ = pipeline_checks_ = 0;
      // Two independent comparisons in one run. When both are enabled
      // exercise serial, overlap, compact, combined, then repeat.
      if (cvars::waw_ordered_replay != 2 || replay_compare_enabled_) {
        compact_compare_enabled_ = !compact_compare_enabled_;
      }
      replay_compare_enabled_ = !replay_compare_enabled_;
      replay_serial_lists_ = replay_parallel_lists_ = 0;
      replay_total_bytes_ = replay_parallel_bytes_ = 0;
      replay_finish_ms_ = 0;
      waw_render_cpu_ticks_ = render_cpu_ticks;
      waw_process_cpu_ticks_ = process_cpu_ticks;
      waw_cpu_baseline_valid_ = cpu_valid;
      waw_guest_thread_ticks_ = std::move(guest_cpu_ticks);
      waw_window_.StartNext();
    }
  }

  SetCommandPriority(static_cast<uint32_t>(session) == 0x4156081C &&
                     (cvars::waw_command_priority == 1 ||
                      (cvars::waw_command_priority == 2 && report &&
                       priority_period_)));
  std::chrono::steady_clock::time_point guest_submitted{};

  ui::Presenter* presenter = graphics_system_->presenter();
  if (!presenter) {
    return;
  }

  const auto swap_started = report ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
  // In case the swap command is the only one in the frame.
  if (!BeginSubmission(true)) {
    return;
  }

  // Obtain the actual front buffer size to pass to RefreshGuestOutput,
  // resolution-scaled if it's a resolve destination, or not otherwise.
  D3D12_SHADER_RESOURCE_VIEW_DESC swap_texture_srv_desc;
  xenos::TextureFormat frontbuffer_format;
  ID3D12Resource* swap_texture_resource = texture_cache_->RequestSwapTexture(
      swap_texture_srv_desc, frontbuffer_format);
  if (!swap_texture_resource) {
    return;
  }
  D3D12_RESOURCE_DESC swap_texture_desc = swap_texture_resource->GetDesc();

  auto aspect = graphics_system_->GetScaledAspectRatio();

  const auto source_ready = report ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
  if (report) {
    swap_source_ms_ += std::chrono::duration<double, std::milli>(
        source_ready - swap_started).count();
  }
  presenter->RefreshGuestOutput(
      uint32_t(swap_texture_desc.Width), uint32_t(swap_texture_desc.Height),
      aspect.first, aspect.second,
      [this, &swap_texture_srv_desc, frontbuffer_format, swap_texture_resource,
       &swap_texture_desc, report, &guest_submitted, source_ready](
          ui::Presenter::GuestOutputRefreshContext& context) -> bool {
        if (report) {
          static_cast<ui::d3d12::D3D12Presenter::D3D12GuestOutputRefreshContext&>(
              context).timing = {waw_session_, waw_window_.deadline.interval + 1};
          swap_acquire_ms_ += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - source_ready).count();
        }
        const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
        ID3D12Device* device = provider.GetDevice();

        SwapPostEffect swap_post_effect = GetActualSwapPostEffect();
        bool use_fxaa = swap_post_effect == SwapPostEffect::kFxaa ||
                        swap_post_effect == SwapPostEffect::kFxaaExtreme;
        if (use_fxaa) {
          // Make sure the texture of the correct size is available for FXAA.
          if (fxaa_source_texture_) {
            D3D12_RESOURCE_DESC fxaa_source_texture_desc =
                fxaa_source_texture_->GetDesc();
            if (fxaa_source_texture_desc.Width != swap_texture_desc.Width ||
                fxaa_source_texture_desc.Height != swap_texture_desc.Height) {
              if (GetCompletedSubmission() < fxaa_source_texture_submission_) {
                fxaa_source_texture_->AddRef();
                resources_for_deletion_.emplace_back(
                    fxaa_source_texture_submission_,
                    fxaa_source_texture_.Get());
              }
              fxaa_source_texture_.Reset();
              fxaa_source_texture_submission_ = 0;
            }
          }
          if (!fxaa_source_texture_) {
            D3D12_RESOURCE_DESC fxaa_source_texture_desc;
            fxaa_source_texture_desc.Dimension =
                D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            fxaa_source_texture_desc.Alignment = 0;
            fxaa_source_texture_desc.Width = swap_texture_desc.Width;
            fxaa_source_texture_desc.Height = swap_texture_desc.Height;
            fxaa_source_texture_desc.DepthOrArraySize = 1;
            fxaa_source_texture_desc.MipLevels = 1;
            fxaa_source_texture_desc.Format = kFxaaSourceTextureFormat;
            fxaa_source_texture_desc.SampleDesc.Count = 1;
            fxaa_source_texture_desc.SampleDesc.Quality = 0;
            fxaa_source_texture_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            fxaa_source_texture_desc.Flags =
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(device->CreateCommittedResource(
                    &ui::d3d12::util::kHeapPropertiesDefault,
                    provider.GetHeapFlagCreateNotZeroed(),
                    &fxaa_source_texture_desc,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                    IID_PPV_ARGS(&fxaa_source_texture_)))) {
              XELOGE("Failed to create the FXAA input texture");
              swap_post_effect = SwapPostEffect::kNone;
              use_fxaa = false;
            }
          }
        }

        // This is according to D3D::InitializePresentationParameters from a
        // game executable, which initializes the 256-entry table gamma ramp for
        // 8_8_8_8 output and the PWL gamma ramp for 2_10_10_10.
        // TODO(Triang3l): Choose between the table and PWL based on
        // DC_LUTA_CONTROL, support both for all formats (and also different
        // increments for PWL).
        bool use_pwl_gamma_ramp =
            frontbuffer_format == xenos::TextureFormat::k_2_10_10_10 ||
            frontbuffer_format ==
                xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16;

        context.SetIs8bpc(!use_pwl_gamma_ramp && !use_fxaa);

        // Upload the new gamma ramp, using the upload buffer for the current
        // frame (will close the frame after this anyway, so can't write
        // multiple times per frame).
        if (!(use_pwl_gamma_ramp ? gamma_ramp_pwl_up_to_date_
                                 : gamma_ramp_256_entry_table_up_to_date_)) {
          uint32_t gamma_ramp_offset_bytes = use_pwl_gamma_ramp ? 256 * 4 : 0;
          uint32_t gamma_ramp_upload_offset_bytes =
              uint32_t(frame_current_ % kQueueFrames) * ((256 + 128 * 3) * 4) +
              gamma_ramp_offset_bytes;
          uint32_t gamma_ramp_size_bytes =
              (use_pwl_gamma_ramp ? 128 * 3 : 256) * 4;
          if (std::endian::native != std::endian::little &&
              use_pwl_gamma_ramp) {
            // R16G16 is first R16, where the shader expects the base, and
            // second G16, where the delta should be, but gamma_ramp_pwl_rgb()
            // is an array of 32-bit DC_LUT_PWL_DATA registers - swap 16 bits in
            // each 32.
            auto gamma_ramp_pwl_upload_buffer =
                reinterpret_cast<reg::DC_LUT_PWL_DATA*>(
                    gamma_ramp_upload_buffer_mapping_ +
                    gamma_ramp_upload_offset_bytes);
            const reg::DC_LUT_PWL_DATA* gamma_ramp_pwl = gamma_ramp_pwl_rgb();
            for (size_t i = 0; i < 128 * 3; ++i) {
              reg::DC_LUT_PWL_DATA& gamma_ramp_pwl_upload_buffer_entry =
                  gamma_ramp_pwl_upload_buffer[i];
              reg::DC_LUT_PWL_DATA gamma_ramp_pwl_entry = gamma_ramp_pwl[i];
              gamma_ramp_pwl_upload_buffer_entry.base =
                  gamma_ramp_pwl_entry.delta;
              gamma_ramp_pwl_upload_buffer_entry.delta =
                  gamma_ramp_pwl_entry.base;
            }
          } else {
            std::memcpy(
                gamma_ramp_upload_buffer_mapping_ +
                    gamma_ramp_upload_offset_bytes,
                use_pwl_gamma_ramp
                    ? static_cast<const void*>(gamma_ramp_pwl_rgb())
                    : static_cast<const void*>(gamma_ramp_256_entry_table()),
                gamma_ramp_size_bytes);
          }
          PushTransitionBarrier(gamma_ramp_buffer_.Get(),
                                gamma_ramp_buffer_state_,
                                D3D12_RESOURCE_STATE_COPY_DEST);
          gamma_ramp_buffer_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
          SubmitBarriers();
          deferred_command_list_.D3DCopyBufferRegion(
              gamma_ramp_buffer_.Get(), gamma_ramp_offset_bytes,
              gamma_ramp_upload_buffer_.Get(), gamma_ramp_upload_offset_bytes,
              gamma_ramp_size_bytes);
          (use_pwl_gamma_ramp ? gamma_ramp_pwl_up_to_date_
                              : gamma_ramp_256_entry_table_up_to_date_) = true;
        }

        // Destination, source, and if bindful, gamma ramp.
        ui::d3d12::util::DescriptorCpuGpuHandlePair apply_gamma_descriptors[3];
        ui::d3d12::util::DescriptorCpuGpuHandlePair
            apply_gamma_descriptor_gamma_ramp;
        if (!RequestOneUseSingleViewDescriptors(
                bindless_resources_used_ ? 2 : 3, apply_gamma_descriptors)) {
          return false;
        }
        // Must not call anything that can change the descriptor heap from now
        // on!
        if (bindless_resources_used_) {
          apply_gamma_descriptor_gamma_ramp = GetSystemBindlessViewHandlePair(
              use_pwl_gamma_ramp ? SystemBindlessView::kGammaRampPWLSRV
                                 : SystemBindlessView::kGammaRampTableSRV);
        } else {
          apply_gamma_descriptor_gamma_ramp = apply_gamma_descriptors[2];
          WriteGammaRampSRV(use_pwl_gamma_ramp,
                            apply_gamma_descriptor_gamma_ramp.first);
        }

        ID3D12Resource* guest_output_resource =
            static_cast<
                ui::d3d12::D3D12Presenter::D3D12GuestOutputRefreshContext&>(
                context)
                .resource_uav_capable();

        if (use_fxaa) {
          fxaa_source_texture_submission_ = GetCurrentSubmission();
        }

        ID3D12Resource* apply_gamma_dest =
            use_fxaa ? fxaa_source_texture_.Get() : guest_output_resource;
        D3D12_RESOURCE_STATES apply_gamma_dest_initial_state =
            use_fxaa ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                     : ui::d3d12::D3D12Presenter::kGuestOutputInternalState;
        static_cast<ui::d3d12::D3D12Presenter::D3D12GuestOutputRefreshContext&>(
            context)
            .resource_uav_capable();
        PushTransitionBarrier(apply_gamma_dest, apply_gamma_dest_initial_state,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        // From now on, even in case of failure, apply_gamma_dest must be
        // transitioned back to apply_gamma_dest_initial_state!
        D3D12_UNORDERED_ACCESS_VIEW_DESC apply_gamma_dest_uav_desc;
        apply_gamma_dest_uav_desc.Format =
            use_fxaa ? kFxaaSourceTextureFormat
                     : ui::d3d12::D3D12Presenter::kGuestOutputFormat;
        apply_gamma_dest_uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        apply_gamma_dest_uav_desc.Texture2D.MipSlice = 0;
        apply_gamma_dest_uav_desc.Texture2D.PlaneSlice = 0;
        device->CreateUnorderedAccessView(apply_gamma_dest, nullptr,
                                          &apply_gamma_dest_uav_desc,
                                          apply_gamma_descriptors[0].first);

        device->CreateShaderResourceView(swap_texture_resource,
                                         &swap_texture_srv_desc,
                                         apply_gamma_descriptors[1].first);

        PushTransitionBarrier(gamma_ramp_buffer_.Get(),
                              gamma_ramp_buffer_state_,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        gamma_ramp_buffer_state_ =
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        deferred_command_list_.D3DSetComputeRootSignature(
            apply_gamma_root_signature_.Get());
        ApplyGammaConstants apply_gamma_constants;
        apply_gamma_constants.size[0] = uint32_t(swap_texture_desc.Width);
        apply_gamma_constants.size[1] = uint32_t(swap_texture_desc.Height);
        deferred_command_list_.D3DSetComputeRoot32BitConstants(
            UINT(ApplyGammaRootParameter::kConstants),
            sizeof(apply_gamma_constants) / sizeof(uint32_t),
            &apply_gamma_constants, 0);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            UINT(ApplyGammaRootParameter::kDestination),
            apply_gamma_descriptors[0].second);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            UINT(ApplyGammaRootParameter::kSource),
            apply_gamma_descriptors[1].second);
        deferred_command_list_.D3DSetComputeRootDescriptorTable(
            UINT(ApplyGammaRootParameter::kRamp),
            apply_gamma_descriptor_gamma_ramp.second);
        ID3D12PipelineState* apply_gamma_pipeline;
        if (use_pwl_gamma_ramp) {
          apply_gamma_pipeline = use_fxaa
                                     ? apply_gamma_pwl_fxaa_luma_pipeline_.Get()
                                     : apply_gamma_pwl_pipeline_.Get();
        } else {
          apply_gamma_pipeline =
              use_fxaa ? apply_gamma_table_fxaa_luma_pipeline_.Get()
                       : apply_gamma_table_pipeline_.Get();
        }
        SetExternalPipeline(apply_gamma_pipeline);
        SubmitBarriers();
        uint32_t group_count_x = (uint32_t(swap_texture_desc.Width) + 15) / 16;
        uint32_t group_count_y = (uint32_t(swap_texture_desc.Height) + 7) / 8;
        deferred_command_list_.D3DDispatch(group_count_x, group_count_y, 1);

        // Apply FXAA.
        if (use_fxaa) {
          // Destination and source.
          ui::d3d12::util::DescriptorCpuGpuHandlePair fxaa_descriptors[2];
          if (!RequestOneUseSingleViewDescriptors(
                  uint32_t(xe::countof(fxaa_descriptors)), fxaa_descriptors)) {
            // Failed to obtain descriptors for FXAA - just copy after gamma
            // ramp application without applying FXAA.
            PushTransitionBarrier(apply_gamma_dest,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE);
            PushTransitionBarrier(
                guest_output_resource,
                ui::d3d12::D3D12Presenter::kGuestOutputInternalState,
                D3D12_RESOURCE_STATE_COPY_DEST);
            SubmitBarriers();
            deferred_command_list_.D3DCopyResource(guest_output_resource,
                                                   apply_gamma_dest);
            PushTransitionBarrier(apply_gamma_dest,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE,
                                  apply_gamma_dest_initial_state);
            PushTransitionBarrier(
                guest_output_resource, D3D12_RESOURCE_STATE_COPY_DEST,
                ui::d3d12::D3D12Presenter::kGuestOutputInternalState);
            return false;
          } else {
            assert_true(apply_gamma_dest_initial_state ==
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            PushTransitionBarrier(apply_gamma_dest,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                  apply_gamma_dest_initial_state);
            PushTransitionBarrier(
                guest_output_resource,
                ui::d3d12::D3D12Presenter::kGuestOutputInternalState,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // From now on, even in case of failure, guest_output_resource must
            // be transitioned back to kGuestOutputInternalState!
            deferred_command_list_.D3DSetComputeRootSignature(
                fxaa_root_signature_.Get());
            FxaaConstants fxaa_constants;
            fxaa_constants.size[0] = uint32_t(swap_texture_desc.Width);
            fxaa_constants.size[1] = uint32_t(swap_texture_desc.Height);
            fxaa_constants.size_inv[0] = 1.0f / float(fxaa_constants.size[0]);
            fxaa_constants.size_inv[1] = 1.0f / float(fxaa_constants.size[1]);
            deferred_command_list_.D3DSetComputeRoot32BitConstants(
                UINT(FxaaRootParameter::kConstants),
                sizeof(fxaa_constants) / sizeof(uint32_t), &fxaa_constants, 0);
            D3D12_UNORDERED_ACCESS_VIEW_DESC fxaa_dest_uav_desc;
            fxaa_dest_uav_desc.Format =
                ui::d3d12::D3D12Presenter::kGuestOutputFormat;
            fxaa_dest_uav_desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            fxaa_dest_uav_desc.Texture2D.MipSlice = 0;
            fxaa_dest_uav_desc.Texture2D.PlaneSlice = 0;
            device->CreateUnorderedAccessView(guest_output_resource, nullptr,
                                              &fxaa_dest_uav_desc,
                                              fxaa_descriptors[0].first);
            deferred_command_list_.D3DSetComputeRootDescriptorTable(
                UINT(FxaaRootParameter::kDestination),
                fxaa_descriptors[0].second);
            D3D12_SHADER_RESOURCE_VIEW_DESC fxaa_source_srv_desc;
            fxaa_source_srv_desc.Format = kFxaaSourceTextureFormat;
            fxaa_source_srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            fxaa_source_srv_desc.Shader4ComponentMapping =
                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            fxaa_source_srv_desc.Texture2D.MostDetailedMip = 0;
            fxaa_source_srv_desc.Texture2D.MipLevels = 1;
            fxaa_source_srv_desc.Texture2D.PlaneSlice = 0;
            fxaa_source_srv_desc.Texture2D.ResourceMinLODClamp = 0.0f;
            device->CreateShaderResourceView(fxaa_source_texture_.Get(),
                                             &fxaa_source_srv_desc,
                                             fxaa_descriptors[1].first);
            deferred_command_list_.D3DSetComputeRootDescriptorTable(
                UINT(FxaaRootParameter::kSource), fxaa_descriptors[1].second);
            SetExternalPipeline(swap_post_effect == SwapPostEffect::kFxaaExtreme
                                    ? fxaa_extreme_pipeline_.Get()
                                    : fxaa_pipeline_.Get());
            SubmitBarriers();
            deferred_command_list_.D3DDispatch(group_count_x, group_count_y, 1);
            PushTransitionBarrier(
                guest_output_resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ui::d3d12::D3D12Presenter::kGuestOutputInternalState);
          }
        } else {
          assert_true(apply_gamma_dest_initial_state ==
                      ui::d3d12::D3D12Presenter::kGuestOutputInternalState);
          PushTransitionBarrier(apply_gamma_dest,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                apply_gamma_dest_initial_state);
        }

        // Need to submit all the commands before giving the image back to the
        // presenter so it can submit its own commands for displaying it to the
        // queue.
        SubmitBarriers();
        const auto before_close = report ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
        EndSubmission(true);
        if (report) {
          guest_submitted = std::chrono::steady_clock::now();
          swap_close_ms_ += std::chrono::duration<double, std::milli>(
              guest_submitted - before_close).count();
        }
        return true;
      });

  // End the frame even if did not present for any reason (the image refresher
  // was not called), to prevent leaking per-frame resources.
  EndSubmission(true);
  if (report) {
    if (guest_submitted != std::chrono::steady_clock::time_point{}) {
      swap_tail_ms_ += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - guest_submitted).count();
    }
    waw_window_.swap_work_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - swap_started).count();
  }
}

void D3D12CommandProcessor::PrepareForWait() {
  // Never wait with work deferred by this optimization. In particular, a
  // guest wait packet may be waiting for something in the previous batch.
  if (joined_primary_ && submission_open_) EndSubmission(false);
  CommandProcessor::PrepareForWait();
}

void D3D12CommandProcessor::OnPrimaryBufferEnd() {
  if (waw_reporting_) ++waw_window_.primary_ends;
  // Pump any completed resolves now since the guest is likely about to poll.
  PumpQueryResolves();
  PumpPendingRetire();

  if (cvars::d3d12_submit_on_primary_buffer_end && submission_open_ &&
      CanEndSubmissionImmediately()) {
    // A primary buffer is not a frame. When the next batch has already
    // been published, avoid closing a list only to submit a second tiny
    // list for the same frame. Retain all normal swap, readback, wait,
    // ownership and strict query boundaries. Never combine executed lists.
    if (triangle_draws_ && frame_open_ && !joined_primary_ &&
        (cvars::waw_join_primaries == 1 ||
         (cvars::waw_join_primaries == 2 && waw_reporting_ && priority_period_)) &&
        trace_state_ == TraceState::kDisabled && GetZPDMode() == ZPDMode::kFast &&
        !zpd_active_segment_.logical_active && reader_.empty() &&
        CanJoinQueuedPrimary(uint32_t(reader_.write_offset()), primary_buffer_size_,
                             write_ptr_index_.load(std::memory_order_acquire),
                             deferred_command_list_.recorded_bytes(),
                             DeferredCommandList::MAX_SIZEOF_COMMANDLIST)) {
      joined_primary_ = true;
      ++joined_primaries_;
      return;
    }
    if (waw_reporting_) ++waw_window_.primary_submits;
    EndSubmission(false);
  }
}

Shader* D3D12CommandProcessor::LoadShader(xenos::ShaderType shader_type,
                                          uint32_t guest_address,
                                          const uint32_t* host_address,
                                          uint32_t dword_count) {
  return pipeline_cache_->LoadShader(shader_type, host_address, dword_count);
}

bool D3D12CommandProcessor::TryBoundTriangle(const RegisterFile& regs,
                                             const DirectTriangleIndex& index,
                                             D3D12Shader* vs, D3D12Shader* ps) {
  // Both callers have checked the shader pair, root signature,
  // descriptors' texture inputs, pipeline, memory residency and index view.
  // A pending transition or descriptor refresh must use the regular path.
  constexpr uint32_t fetch = kRootParameter_Bindless_FetchConstants;
  constexpr uint32_t vertex = kRootParameter_Bindless_FloatConstantsVertex;
  constexpr uint32_t pixel = kRootParameter_Bindless_FloatConstantsPixel;
  constexpr uint32_t system = kRootParameter_Bindless_SystemConstants;
  constexpr uint32_t boolean = kRootParameter_Bindless_BoolLoopConstants;
  static_assert(fetch == 0 && vertex == 1 && pixel == 2 && system == 5 &&
                boolean == 6 && D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 256);
  constexpr uint32_t all_roots = (1u << kRootParameter_Bindless_Count) - 1;
  if (!vs || !bindless_resources_used_ ||
      (current_graphics_root_up_to_date_ & all_roots) != all_roots ||
      !cbuffer_binding_descriptor_indices_vertex_.up_to_date ||
      !cbuffer_binding_descriptor_indices_pixel_.up_to_date ||
      current_shared_memory_binding_is_uav_.value_or(true) ||
      !barriers_.empty() || !shared_memory_->ReadyForReading() ||
      primitive_topology_ != D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) {
    return false;
  }
  const uint32_t fetch_mask = last_triangle_state_.used_textures;
  if (!vs->SamplerFetchesCovered(fetch_mask) ||
      (ps && !ps->SamplerFetchesCovered(fetch_mask))) {
    return false;
  }

  const uint32_t lines = FetchUploadPlan::Required(vs, ps);
  const bool write_fetch = !cbuffer_binding_fetch_.up_to_date ||
                           (lines & ~current_fetch_lines_);
  if (fetch_written_) {
    avoided_uploads_ += !write_fetch;
    fetch_written_ = false;
  }
  const bool write_vs = !cbuffer_binding_float_vertex_.up_to_date;
  // A depth-only PSO already has valid descriptor tables. No pixel shader
  // reads constants here. Preserve their dirty bit for the next color draw.
  const bool write_ps = ps && !cbuffer_binding_float_pixel_.up_to_date;
  const bool write_system = !cbuffer_binding_system_.up_to_date;
  const bool write_bool = !cbuffer_binding_bool_loop_.up_to_date;
  const uint32_t count = uint32_t(write_fetch) + uint32_t(write_vs) +
                         uint32_t(write_ps) + uint32_t(write_system) +
                         uint32_t(write_bool);
  if (count) {
    // Reserve all changed constants in one aligned slice. On allocation
    // failure no state has been committed and the regular path may retry.
    constexpr uint32_t kFetchBytes = 32 * 6 * sizeof(uint32_t);
    constexpr uint32_t kBoolBytes = (8 + 32) * sizeof(uint32_t);
    auto float_bytes = [](const D3D12Shader* shader) {
      return 16u * std::max(uint32_t(1),
                            uint32_t(shader->constant_register_map().float_count));
    };
    BoundTriangle::Layout layout;
    const uint32_t sys_off = write_system ? layout.Add(sizeof(system_constants_)) : 0;
    const uint32_t vs_off = write_vs ? layout.Add(float_bytes(vs)) : 0;
    const uint32_t ps_off = write_ps ? layout.Add(float_bytes(ps)) : 0;
    const uint32_t bool_off = write_bool ? layout.Add(kBoolBytes) : 0;
    const uint32_t fetch_off = write_fetch ? layout.Add(kFetchBytes) : 0;
    D3D12_GPU_VIRTUAL_ADDRESS base;
    uint8_t* data = constant_buffer_pool_->RequestConstants(
        frame_current_, layout.bytes, base);
    if (!data) return false;
    assert_zero(base & 255);
    if (write_system) {
      std::memcpy(data + sys_off, &system_constants_, sizeof(system_constants_));
      cbuffer_binding_system_ = {base + sys_off, true};
    }
    if (write_vs) {
      vs->CopyUsedFloats(&regs[XE_GPU_REG_SHADER_CONSTANT_000_X], data + vs_off);
      cbuffer_binding_float_vertex_ = {base + vs_off, true};
      ++packed_uploads_;
    }
    if (write_ps) {
      ps->CopyUsedFloats(&regs[XE_GPU_REG_SHADER_CONSTANT_256_X], data + ps_off);
      cbuffer_binding_float_pixel_ = {base + ps_off, true};
      ++packed_uploads_;
    }
    if (write_bool) {
      CopyDrawConstants<kBoolBytes>(
          data + bool_off, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031]);
      cbuffer_binding_bool_loop_ = {base + bool_off, true};
    }
    if (write_fetch) {
      FetchUploadPlan::Copy(
          data + fetch_off, &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0], lines);
      current_fetch_lines_ = lines;
      cbuffer_binding_fetch_ = {base + fetch_off, true};
    }
  }

  // Use the same binding order as BindRootConstants. No list prefix is
  // published between reserving and finishing this record.
  // Host targets, ordinary vertex processing, no memory exports or
  // primitive restart. Both callers require an unchanged direct R16 view.
  // The recorder also checks adjacency, the command boundary and bindings.
  if (!count && deferred_command_list_.ExtendBoundTriangle(
                    index.count, index.start >> 1, count, replay_published_)) {
    ++descriptor_hits_;
    ++bound_triangles_;
    ++joined_draws_;
    return true;
  }
  ++descriptor_hits_;
  ++bound_triangles_;
  bound_views_ += count;
  // Depth-only draws may leave the pixel constants dirty. Never refer to
  // the stale address. An indirect group with no pixel updates leaves the
  // existing binding alone, exactly like the direct command stream.
  const bool offer = use_indirect_ &&
      current_graphics_root_signature_ == root_signature_bindless_vs_ &&
      !pix_capturing_ && trace_state_ == TraceState::kDisabled &&
      !trace_writer_.is_open();
  uint32_t changed = 0;
  IndirectTriangles::Views views;
  if (offer) {
    changed = uint32_t(write_fetch) | (uint32_t(write_vs) << 1) |
              (uint32_t(write_ps) << 2) | (uint32_t(write_system) << 3) |
              (uint32_t(write_bool) << 4);
    views = {cbuffer_binding_fetch_.address, cbuffer_binding_float_vertex_.address,
             cbuffer_binding_float_pixel_.up_to_date
                 ? cbuffer_binding_float_pixel_.address : 0,
             cbuffer_binding_system_.address, cbuffer_binding_bool_loop_.address};
    if (deferred_command_list_.TryAppendIndirect(
            replay_published_, views, changed, index.count, index.start >> 1)) {
      return true;
    }
  }
  auto* record = deferred_command_list_.WriteBoundTriangle(
      index.count, index.start >> 1, count);
  if (write_fetch) *record++ = cbuffer_binding_fetch_.address | fetch;
  if (write_vs) *record++ = cbuffer_binding_float_vertex_.address | vertex;
  if (write_ps) *record++ = cbuffer_binding_float_pixel_.address | pixel;
  if (write_system) *record++ = cbuffer_binding_system_.address | system;
  if (write_bool) *record++ = cbuffer_binding_bool_loop_.address | boolean;
  if (offer) {
    deferred_command_list_.OfferIndirectTriangles(
        indirect_triangles_, replay_published_, views, changed);
  }
  return true;
}

bool D3D12CommandProcessor::TryResidentTriangle(
    const RegisterFile& regs, const DirectTriangleIndex& index,
    D3D12Shader* vs, D3D12Shader* ps) {
  // The regular path has processed primitives, draw extent, ownership,
  // shaders, pipeline, raster state and textures. Only shorten the tail
  // when all geometry pages still share one coherent resident snapshot.
  if (!vs || !submission_open_ || !frame_open_ || device_removed_ ||
      shared_index_format_ != DXGI_FORMAT_R16_UINT ||
      !current_guest_pipeline_ ||
      current_guest_pipeline_ != ready_triangle_pipeline_.ready ||
      !barriers_.empty() || !shared_memory_->ReadyForReading()) {
    return false;
  }
  ++resident_attempts_;
  TriangleRunRanges ranges;
  if (!ranges.CollectPlanned(regs, vs->constant_register_map().short_vertex_fetches,
                             index, cvars::gpu_allow_invalid_fetch_constants) ||
      !shared_memory_->TryUseVertexRanges(ranges.addresses, ranges.lengths,
                                         ranges.count) ||
      !TryBoundTriangle(regs, index, vs, ps)) {
    return false;
  }
  ++index_reuses_;
  ++resident_packets_;
  if (run_budget_.ResumeAfterResident()) ++run_resumes_;
  memexport_ranges_.clear();
  triangle_state_valid_ = true;
  if (replay_eligible_ && submission_open_ &&
      deferred_command_list_.recorded_bytes() - replay_published_ >= 32768) {
    PublishReplayPrefix();
  }
  return true;
}

bool D3D12CommandProcessor::MatchTriangleRun(const RegisterFile& regs,
                                              DirectTriangleIndex& index,
                                              D3D12Shader* vs, D3D12Shader* ps,
                                              bool inherited) {
  const auto& last = last_triangle_state_;
  const auto& memo = ready_triangle_pipeline_;
  // Inherit eligibility only from a successfully completed triangle draw.
  // The root signature, actual pipeline, current submission, index view,
  // query scale and resource states must still be usable. This path never
  // opens a frame, creates a resource or uploads a missing guest page.
  if (!vs || !memo.ready || memo.ready != current_guest_pipeline_ ||
      memo.inputs.vertex != vs || memo.inputs.pixel != ps ||
      !submission_open_ || !frame_open_ || device_removed_ ||
      !bindless_resources_used_ || shared_index_format_ != DXGI_FORMAT_R16_UINT ||
      !cvars::async_shader_compilation || cvars::depth_bias_shader_offset ||
      ff_viewport_update_needed_ || ff_scissor_update_needed_ ||
      ff_blend_factor_update_needed_ || ff_stencil_ref_update_needed_ ||
      last.scale_x != 1 || last.scale_y != 1 ||
      last.targets != memo.bound_targets ||
      !texture_cache_->CanRepeatReadOnlyTextures(last.used_textures) ||
      last.anisotropy != cvars::anisotropic_override ||
      last.volume_as_2d != cvars::gpu_3d_to_2d_texture ||
      last.gamma_as_unorm != render_target_cache_->gamma_render_target_as_unorm16() ||
      last.truncate_fixed != render_target_cache_->IsFixed16TruncatedToMinus1To1() ||
      !DirectTriangleIndex::Try(regs, D3D12SharedMemory::kBufferSize, index)) {
    return false;
  }
  const uint32_t flags =
      (uint32_t(cvars::force_depth_clamp) << 1) |
      (uint32_t(render_target_cache_->depth_float24_convert_in_pixel_shader()) << 2) |
      (uint32_t(render_target_cache_->depth_float24_round()) << 3);
  if (memo.inputs.flags != flags ||
      (!inherited &&
       !MatchTriangleRegisters(regs, memo.inputs, last, resident_draws_)) ||
      !render_target_cache_->CanContinueTriangleRun(resident_draws_) ||
      !pipeline_cache_->GetD3D12PipelineByHandle(memo.ready) ||
      pipeline_cache_->GetRootSignatureByHandle(memo.ready) !=
          current_graphics_root_signature_) {
    return false;
  }
  return true;
}

bool D3D12CommandProcessor::DrawTriangleRun(
    const RegisterFile& regs, const DirectTriangleIndex& index,
    D3D12Shader* vs, D3D12Shader* ps) {
  // The index and vertex pages have just passed one coherent residency
  // probe. Shader constants and index limits still change independently.
  // Every run hit is also a native draw, pipeline candidate and hit,
  // repeated raster and reused index. Add run_hits_ at the three audit
  // points and the report instead of updating five more counters per draw.
  ++run_hits_;
  previous_pipeline_hit_ = true;
  const uint32_t previous_fixed = fixed_state_change_;
  kept_targets_ += render_target_cache_->ContinueTriangleRun();
  if (NeedsQueryScale(zpd_active_segment_.logical_active,
                      zpd_active_segment_.scale_area, 1)) {
    UpdateZPDScale(1);
  } else {
    ++kept_scales_;
  }
  if (UpdateTriangleIndices(regs, index.endian, system_constants_)) {
    cbuffer_binding_system_.up_to_date = false;
  }
  if (!packed_triangles_ || !TryBoundTriangle(regs, index, vs, ps)) {
    if (!UpdateBindings(vs, ps, current_graphics_root_signature_, false, true)) {
      ready_triangle_pipeline_.Reset();
      return false;
    }
    SetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    shared_memory_->UseForReading();
    SubmitBarriers();
    deferred_command_list_.D3DDrawIndexedInstanced(index.count, 1, index.start >> 1,
                                                   0, 0);
  }
  triangle_state_valid_ = previous_fixed == fixed_state_change_ &&
                          submission_open_ && current_guest_pipeline_ &&
                          current_guest_pipeline_ == ready_triangle_pipeline_.ready;
  if (replay_eligible_ && submission_open_ &&
      deferred_command_list_.recorded_bytes() - replay_published_ >= 32768) {
    PublishReplayPrefix();
  }
  return true;
}

bool D3D12CommandProcessor::IssueDraw(xenos::PrimitiveType primitive_type,
                                      uint32_t index_count,
                                      IndexBufferInfo* index_buffer_info,
                                      bool major_mode_explicit) {
  return IssueTrackedDraw(primitive_type, nullptr);
}

XE_FORCEINLINE bool D3D12CommandProcessor::IssueTrackedDraw(
    xenos::PrimitiveType primitive_type, DrawContext* path) {
  if (waw_reporting_) {
    ++waw_window_.draws;
    const uint32_t interval = cvars::waw_draw_sample_interval;
    if (interval && (++waw_draw_sample_serial_ % std::max(interval, 257u)) == 1) {
      // Explicit phase diagnostics only mark draws that enter the general
      // path naturally. Do not charge their extra clock reads to normal work.
      return IssueDrawCore(primitive_type, path, true);
    }
    if (cvars::waw_draw_path_timing && waw_draw_paths_.Due()) {
      return TimeTrackedDraw(primitive_type, path);
    }
  }
  return IssueDrawCore(primitive_type, path, false);
}

XE_NOINLINE bool D3D12CommandProcessor::TimeTrackedDraw(
    xenos::PrimitiveType primitive_type, DrawContext* path) {
  auto snapshot = [this]() {
    const auto& stats = shared_memory_->PeekRangeRequestStats();
    return DrawPathTimer::Snapshot{run_hits_, geometry_resumed_,
                                  resident_packets_, run_checks_,
                                  stats.uploads, stats.uploaded_pages};
  };
  return waw_draw_paths_.Measure(snapshot, [&]() {
    return IssueDrawCore(primitive_type, path, false);
  });
}

bool D3D12CommandProcessor::IssueDrawCore(
    xenos::PrimitiveType primitive_type, DrawContext* path, bool sample_draw) {
  const bool adjacent = path && path->Take();
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  // An early return may have altered draw state even when it emitted nothing.
  // Commit a replacement only on successful completion of a regular draw.
  const uint32_t previous_fixed = fixed_state_change_;
  const bool previous_triangle = std::exchange(triangle_state_valid_, false);
  const RegisterFile& regs = *register_file_;

  bool audit_run = false;
  if (previous_triangle && triangle_runs_ && !triangle_failed_ &&
      !triangle_runs_failed_ && !pipeline_reuse_failed_ &&
      primitive_type == xenos::PrimitiveType::kTriangleList &&
      !cvars::recent_draw_log_count && run_budget_.Probe()) {
    DirectTriangleIndex index;
    auto* vs = static_cast<D3D12Shader*>(active_vertex_shader());
    auto* ps = static_cast<D3D12Shader*>(active_pixel_shader());
    // Match the effective pixel stage, just like the full draw path.
    // A previous color draw may leave a shader bound for the depth pass.
    // Only reuse an already verified depth pipeline, and never suppress a
    // color shader whose coverage, depth or exports can affect the result.
    const bool check_depth = ps && !ready_triangle_pipeline_.inputs.pixel &&
                             ready_triangle_pipeline_.ready;
    if (check_depth) {
      const auto mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
      if (mode == xenos::EdramMode::kDepthOnly ||
          (mode == xenos::EdramMode::kColorDepth && ps->is_ucode_analyzed() &&
           !draw_util::IsPixelShaderNeededWithRasterization(*ps, regs))) {
        ps = nullptr;
      }
    }
    bool inherited = adjacent && stream_context_ &&
                     !graphics_system_->has_context_mmio();
    if (inherited && ((++inherited_contexts_ & 127) == 1)) {
      ++audited_contexts_;
      // Check before emitting anything. On disagreement disable inheritance
      // immediately and let the general path re-evaluate this very draw.
      if (!MatchTriangleRegisters(regs, ready_triangle_pipeline_.inputs,
                                  last_triangle_state_, resident_draws_)) {
        stream_context_failed_ = true;
        stream_context_ = false;
        inherited = false;
      }
    }
    if (MatchTriangleRun(regs, index, vs, ps, inherited)) {
      ++run_matches_;
      // Match counters also include audit draws, unsupported input shapes
      // and residency misses. Attribute actual fallback transfers directly,
      // without inserting a clock or extra work on the resident path.
      const auto fallback = [&]() {
        const auto& stats = shared_memory_->PeekRangeRequestStats();
        const auto uploads = stats.uploads;
        const auto pages = stats.uploaded_pages;
        bool ok = IssueGeneralDraw(primitive_type, previous_fixed,
                                   previous_triangle, false, sample_draw);
        ++gap_stats_.slow;
        gap_stats_.with_upload += stats.uploads > uploads;
        gap_stats_.uploads += stats.uploads - uploads;
        gap_stats_.pages += stats.uploaded_pages - pages;
        return ok;
      };
      TriangleRunRanges ranges;
      if (ranges.CollectPlanned(
              regs, vs->constant_register_map().short_vertex_fetches, index,
              cvars::gpu_allow_invalid_fetch_constants)) {
        // Periodically execute the reference path, including primitive,
        // pipeline and raster validation. A miss never emits a partial draw.
        if (waw_reporting_ && (++run_serial_ & 255) == 1) {
          audit_run = true;
          ++run_checks_;
        } else {
          const auto ready = [&] {
            return shared_memory_->TryUseVertexRanges(
                ranges.addresses, ranges.lengths, ranges.count);
          };
          bool temporary_index = false;
          if (!ready()) {
            ++geometry_misses_;
            auto filled = SharedMemory::GeometryFill::kRefused;
            if (resume_geometry_ && shared_memory_->UploadLockReuseEnabled() &&
                shared_memory_->ReadyForReading() &&
                barriers_.empty() && !pix_capturing_ &&
                trace_state_ == TraceState::kDisabled &&
                !trace_writer_.is_open()) {
              const bool staging =
                  index_view_.enabled() && !cvars::gpu_allow_invalid_upload_range;
              filled = shared_memory_->FillGeometryGaps(
                  ranges.addresses, ranges.lengths, ranges.count,
                  staging ? &index_view_ : nullptr,
                  staging ? GetCurrentSubmission() : 0);
              if (filled == SharedMemory::GeometryFill::kRefused) {
                ++gap_stats_.refused;
              }
            } else {
              ++gap_stats_.skipped;
            }
            if (filled == SharedMemory::GeometryFill::kFailed) {
              ++gap_stats_.failed;
              return false;
            }
            if (filled == SharedMemory::GeometryFill::kReady) {
              // COPY_DEST must be closed before using the shared index view.
              // Recheck resources and geometry after releasing the lock.
              shared_memory_->UseForReading();
              SubmitBarriers();
            }
            temporary_index = filled == SharedMemory::GeometryFill::kIndexView;
            if ((!temporary_index && filled != SharedMemory::GeometryFill::kReady) ||
                !shared_memory_->ReadyForReading() || !barriers_.empty() ||
                !MatchTriangleRun(regs, index, vs, ps, false) ||
                (temporary_index
                     ? (!index_view_.Contains(index.start, index.count) ||
                        !shared_memory_->IndexViewCurrent(index_view_))
                     : !ready())) {
              gap_stats_.retry += filled == SharedMemory::GeometryFill::kReady;
              index_view_.stats.retry += temporary_index;
              return fallback();
            }
            ++geometry_resumed_;
          }
          ++run_budget_.hits;
          if (check_depth && !ps) ++depth_run_hits_;
          bool ok;
          if (temporary_index) {
            // This run already owns the full shared R16 view. A private
            // binding is recorded only after revalidation, and the original
            // binding is restored before any subsequent draw.
            ok = index_view_.Draw(
                shared_memory_->GetGPUAddress(), D3D12SharedMemory::kBufferSize,
                index.start, index.count,
                [&](uint64_t address, uint32_t size, bool restore) {
                  D3D12_INDEX_BUFFER_VIEW view = {address, size, DXGI_FORMAT_R16_UINT};
                  if (deferred_command_list_.BindUploadedIndices(
                          view, restore, replay_published_)) {
                    ++index_view_.stats.continued;
                  }
                },
                [&](uint32_t start) {
                  const DirectTriangleIndex adjusted{start, index.count, index.endian};
                  return DrawTriangleRun(regs, adjusted, vs, ps);
                });
          } else {
            ok = DrawTriangleRun(regs, index, vs, ps);
          }
          if (ok && path && triangle_state_valid_ && stream_context_) {
            path->Establish();
          }
          return ok;
        }
      } else {
        ++gap_stats_.inputs;
        return fallback();
      }
    }
  }

  return IssueGeneralDraw(primitive_type, previous_fixed, previous_triangle,
                          audit_run, sample_draw);
}

// The general path contains the large primitive, viewport and export
// scratch arrays. Only enter it for a miss or an audit. Never consume
// the previous snapshot a second time on fallback.
bool D3D12CommandProcessor::IssueGeneralDraw(
    xenos::PrimitiveType primitive_type, uint32_t previous_fixed,
    bool previous_triangle, bool audit_run, bool sample_draw) {
  GuestDrawSample<> draw_sample(sample_draw ? &waw_window_ : nullptr);
  const RegisterFile& regs = *register_file_;
  xenos::EdramMode edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (edram_mode == xenos::EdramMode::kCopy) {
    // Special copy handling.
    return IssueCopy();
  }

  if (regs.Get<reg::RB_SURFACE_INFO>().surface_pitch == 0) {
    // Doesn't actually draw.
    // TODO(Triang3l): Do something so memexport still works in this case maybe?
    // Unlikely that zero would even really be legal though.
    return true;
  }

  // Vertex shader analysis.
  auto vertex_shader = static_cast<D3D12Shader*>(active_vertex_shader());
  if (!vertex_shader) {
    // Always need a vertex shader.
    return false;
  }
  pipeline_cache_->AnalyzeShaderUcode(*vertex_shader);

  const bool memexport_used_vertex = vertex_shader->memexport_eM_written() != 0;

  // Pixel shader analysis.
  bool primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  bool is_rasterization_done =
      draw_util::IsRasterizationPotentiallyDone(regs, primitive_polygonal);
  D3D12Shader* pixel_shader = nullptr;
  if (is_rasterization_done) {
    // See xenos::EdramMode for explanation why the pixel shader is only used
    // when it's kColorDepth here.
    if (edram_mode == xenos::EdramMode::kColorDepth) {
      pixel_shader = static_cast<D3D12Shader*>(active_pixel_shader());
      if (pixel_shader) {
        pipeline_cache_->AnalyzeShaderUcode(*pixel_shader);
        if (!draw_util::IsPixelShaderNeededWithRasterization(*pixel_shader,
                                                             regs)) {
          pixel_shader = nullptr;
        }
      }
    }
  } else {
    // Disabling pixel shader for this case is also required by the pipeline
    // cache.
    if (!memexport_used_vertex) {
      // This draw has no effect.
      return true;
    }
  }

  const bool memexport_used_pixel =
      pixel_shader && (pixel_shader->memexport_eM_written() != 0);
  const bool memexport_used = memexport_used_vertex || memexport_used_pixel;

  if (!BeginSubmission(true)) {
    return false;
  }

  // Process primitives.
  PrimitiveProcessor::ProcessingResult primitive_processing_result;
  DirectTriangleIndex direct;
  const bool direct_index =
      triangle_draws_ && !triangle_failed_ &&
      DirectTriangleIndex::Try(regs, D3D12SharedMemory::kBufferSize, direct);
  if (direct_index) {
    ++native_indices_;
    if (audit_run || (waw_reporting_ && ((native_indices_ + run_hits_) & 1023) == 1)) {
      // The full path owns residency and supplies the actual result here.
      if (!primitive_processor_->Process(primitive_processing_result)) {
        return false;
      }
      const auto& actual = primitive_processing_result;
      if (actual.guest_primitive_type != xenos::PrimitiveType::kTriangleList ||
          actual.host_primitive_type != xenos::PrimitiveType::kTriangleList ||
          actual.host_vertex_shader_type != Shader::HostVertexShaderType::kVertex ||
          actual.host_draw_vertex_count != direct.count ||
          actual.guest_index_base != direct.start ||
          actual.host_index_format != xenos::IndexFormat::kInt16 ||
          actual.host_shader_index_endian != direct.endian ||
          actual.host_primitive_reset_enabled || actual.line_loop_closing_index ||
          actual.index_buffer_type !=
              PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA) {
        triangle_failed_ = true;
        XELOGW("Direct index check failed, using general primitive processing");
      }
    } else {
      if (!shared_memory_->RequestRange(direct.start, direct.count * 2u, false,
                                        true)) {
        return false;
      }
      auto& result = primitive_processing_result;
      result.guest_primitive_type = xenos::PrimitiveType::kTriangleList;
      result.host_primitive_type = xenos::PrimitiveType::kTriangleList;
      result.host_vertex_shader_type = Shader::HostVertexShaderType::kVertex;
      result.tessellation_mode = regs.Get<reg::VGT_HOS_CNTL>().tess_mode;
      result.host_draw_vertex_count = direct.count;
      result.line_loop_closing_index = 0;
      result.index_buffer_type =
          PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA;
      result.guest_index_base = direct.start;
      result.host_index_format = xenos::IndexFormat::kInt16;
      result.host_shader_index_endian = direct.endian;
      result.host_primitive_reset_enabled = false;
      result.host_index_buffer_handle = SIZE_MAX;
    }
  } else if (!primitive_processor_->Process(primitive_processing_result)) {
    return false;
  }
  if (!primitive_processing_result.host_draw_vertex_count) {
    // Nothing to draw.
    return true;
  }

  reg::RB_DEPTHCONTROL normalized_depth_control =
      draw_util::GetNormalizedDepthControl(regs);
  uint32_t normalized_color_mask =
      pixel_shader ? draw_util::GetNormalizedColorMask(
                         regs, pixel_shader->writes_color_targets())
                   : 0;
  draw_util::HostDepthPolygonOffset host_depth_polygon_offset;
  bool apply_host_depth_polygon_offset =
      pixel_shader && !pixel_shader->writes_depth() &&
      render_target_cache_->GetPath() ==
          RenderTargetCache::Path::kHostRenderTargets &&
      draw_util::GetHostDepthPolygonOffsetIfNeeded(
          regs, primitive_polygonal, normalized_depth_control,
          normalized_color_mask, host_depth_polygon_offset);

  draw_sample.Mark(1);
  // Set up the render targets - this may perform dispatches and draws.
  if (!render_target_cache_->Update(is_rasterization_done,
                                    normalized_depth_control,
                                    normalized_color_mask, *vertex_shader)) {
    ready_triangle_pipeline_.Reset();
    return false;
  }

  // Create the pipeline (for this, need the actually used render target formats
  // from the render target cache), translating the shaders - doing this now to
  // obtain the used textures.
  draw_sample.Mark(2);
  const bool host_render_targets_used =
      render_target_cache_->GetPath() == RenderTargetCache::Path::kHostRenderTargets;
  uint32_t bound_depth_and_color_render_target_bits;
  void* pipeline_handle;
  ID3D12RootSignature* root_signature;
  // Only immutable, already-ready asynchronous pipelines. Never reuse
  // across submissions, a changed target set or an external pipeline.
  const bool candidate =
      fast_draws_ && !pipeline_reuse_failed_ && host_render_targets_used &&
      is_rasterization_done &&
      !memexport_used && cvars::async_shader_compilation &&
      primitive_type == xenos::PrimitiveType::kTriangleList &&
      regs.Get<reg::VGT_DRAW_INITIATOR>().prim_type ==
          xenos::PrimitiveType::kTriangleList &&
      primitive_processing_result.host_primitive_type ==
          xenos::PrimitiveType::kTriangleList &&
      primitive_processing_result.host_vertex_shader_type ==
          Shader::HostVertexShaderType::kVertex &&
      !primitive_processing_result.host_primitive_reset_enabled;
  DrawPipelineInputs inputs;
  bool use_previous = false;
  if (candidate) {
    ++pipeline_candidates_;
    inputs = DrawPipelineInputs::Capture(
        regs, vertex_shader, pixel_shader, normalized_depth_control.value,
        normalized_color_mask, apply_host_depth_polygon_offset,
        cvars::force_depth_clamp,
        render_target_cache_->depth_float24_convert_in_pixel_shader(),
        render_target_cache_->depth_float24_round());
    use_previous = ready_triangle_pipeline_.Take(
                       current_guest_pipeline_, inputs,
                       render_target_cache_->SameHostTargets()) &&
                   pipeline_cache_->GetD3D12PipelineByHandle(
                       current_guest_pipeline_) != nullptr;
  } else {
    ready_triangle_pipeline_.Reset();
  }
  // In measurement mode periodically run a hit through the full path,
  // compare the actual resolved handle, and use the full result.
  if (use_previous) ++pipeline_hits_;
  const bool audit_pipeline =
      use_previous && (audit_run ||
                       (waw_reporting_ && (((pipeline_hits_ + run_hits_) & 511) == 1)));
  if (use_previous && !audit_pipeline) {
    pipeline_handle = current_guest_pipeline_;
    bound_depth_and_color_render_target_bits =
        ready_triangle_pipeline_.bound_targets;
    root_signature = pipeline_cache_->GetRootSignatureByHandle(pipeline_handle);
    ready_triangle_pipeline_.ready = pipeline_handle;
  } else {
    // Shader modifications.
    uint32_t ps_param_gen_pos = UINT32_MAX;
    uint32_t interpolator_mask =
        pixel_shader ? (vertex_shader->writes_interpolators() &
                        pixel_shader->GetInterpolatorInputMask(
                            regs.Get<reg::SQ_PROGRAM_CNTL>(),
                            regs.Get<reg::SQ_CONTEXT_MISC>(), ps_param_gen_pos))
                     : 0;
    DxbcShaderTranslator::Modification vertex_shader_modification =
        pipeline_cache_->GetCurrentVertexShaderModification(
            *vertex_shader, primitive_processing_result.host_vertex_shader_type,
            interpolator_mask);
    DxbcShaderTranslator::Modification pixel_shader_modification =
        pixel_shader
            ? pipeline_cache_->GetCurrentPixelShaderModification(
                  *pixel_shader, interpolator_mask, ps_param_gen_pos,
                  normalized_depth_control, apply_host_depth_polygon_offset)
            : DxbcShaderTranslator::Modification(0);

    D3D12Shader::D3D12Translation* vertex_shader_translation =
        static_cast<D3D12Shader::D3D12Translation*>(
            vertex_shader->GetOrCreateTranslation(
                vertex_shader_modification.value));
    D3D12Shader::D3D12Translation* pixel_shader_translation =
        pixel_shader ? static_cast<D3D12Shader::D3D12Translation*>(
                           pixel_shader->GetOrCreateTranslation(
                               pixel_shader_modification.value))
                     : nullptr;
    uint32_t bound_depth_and_color_render_target_formats
        [1 + xenos::kMaxColorRenderTargets];
    if (host_render_targets_used) {
      bound_depth_and_color_render_target_bits =
          render_target_cache_->GetLastUpdateBoundRenderTargets(
              bound_depth_and_color_render_target_formats);
    } else {
      bound_depth_and_color_render_target_bits = 0;
    }
    if (!pipeline_cache_->ConfigurePipeline(
            vertex_shader_translation, pixel_shader_translation,
            primitive_processing_result, normalized_depth_control,
            normalized_color_mask, apply_host_depth_polygon_offset,
            bound_depth_and_color_render_target_bits,
            bound_depth_and_color_render_target_formats, &pipeline_handle,
            &root_signature)) {
      return false;
    }

    if (cvars::async_shader_compilation) {
      if (pipeline_cache_->GetD3D12PipelineByHandle(pipeline_handle) == nullptr) {
        if (waw_reporting_) ++waw_window_.pending_pipeline_draws;
        XELOGGPU(
            "Skipping draw - pipeline not ready: VS {:016X} mod {:016X}, PS "
            "{:016X} mod {:016X}",
            vertex_shader->ucode_data_hash(), vertex_shader_modification.value,
            pixel_shader ? pixel_shader->ucode_data_hash() : 0,
            pixel_shader_modification.value);
        return true;
      }
      // Re-fetch root signature now that pipeline is ready.
      root_signature = pipeline_cache_->GetRootSignatureByHandle(pipeline_handle);
    }
    if (audit_pipeline) {
      ++pipeline_checks_;
      if (current_guest_pipeline_ != pipeline_handle ||
          ready_triangle_pipeline_.bound_targets !=
              bound_depth_and_color_render_target_bits) {
        pipeline_reuse_failed_ = true;
        XELOGW("Pipeline comparison failed, retaining full pipeline setup");
      }
    }
    if (candidate && !pipeline_reuse_failed_) {
      ready_triangle_pipeline_.Remember(
          inputs, pipeline_handle, bound_depth_and_color_render_target_bits);
    }
  }

  // Update the textures - this may bind pipelines.
  draw_sample.Mark(3);
  uint32_t used_texture_mask =
      vertex_shader->GetUsedTextureMaskAfterTranslation() |
      (pixel_shader != nullptr
           ? pixel_shader->GetUsedTextureMaskAfterTranslation()
           : 0);
  // Even if a continuation was skipped, a full target and pipeline check
  // can leave the same read-only resources current. Reuse only within this
  // submission. A dirty fetch, CPU invalidation or changed volume mode
  // goes through the usual load and transition logic.
  const bool resident_candidate =
      resident_draws_ && direct_index && previous_triangle && use_previous &&
      !sample_draw && !audit_pipeline && !audit_run && !memexport_used &&
      !triangle_failed_ && !triangle_runs_failed_ && !pipeline_reuse_failed_ &&
      !cvars::recent_draw_log_count && previous_fixed == fixed_state_change_ &&
      current_guest_pipeline_ == pipeline_handle &&
      current_graphics_root_signature_ == root_signature &&
      last_triangle_state_.used_textures == used_texture_mask &&
      last_triangle_state_.anisotropy == cvars::anisotropic_override &&
      last_triangle_state_.volume_as_2d == cvars::gpu_3d_to_2d_texture;
  const bool repeat_textures =
      resident_candidate &&
      texture_cache_->CanRepeatReadOnlyTextures(used_texture_mask);
  if (repeat_textures) {
    ++read_only_reuses_;
  } else {
    guest_cost::Scope cost(guest_cost::kTexture);
    texture_cache_->RequestTextures(used_texture_mask);
  }
  const bool same_texture_inputs =
      repeat_textures || texture_cache_->reused_texture_inputs();
  const bool same_pipeline_after_textures =
      current_guest_pipeline_ == pipeline_handle &&
      current_graphics_root_signature_ == root_signature;
  draw_sample.Mark(4);

  // Bind the pipeline after configuring it and doing everything that may bind
  // other pipelines.
  if (current_guest_pipeline_ != pipeline_handle) {
    deferred_command_list_.SetPipelineStateHandle(
        reinterpret_cast<void*>(pipeline_handle));
    current_guest_pipeline_ = pipeline_handle;
    current_external_pipeline_ = nullptr;
  }

  // Get dynamic rasterizer state. Using the resolution scale of this draw,
  // which may be 1x1 because of draw_resolution_scale_threshold.
  uint32_t draw_resolution_scale_x = render_target_cache_->GetDrawScaleX();
  uint32_t draw_resolution_scale_y = render_target_cache_->GetDrawScaleY();
  // ZPD segments can't mix scales. The resolved sample count is divided by
  // one scale area per segment. Split before the ROV counter index goes
  // into system constants.
  UpdateZPDScale(draw_resolution_scale_x * draw_resolution_scale_y);
  // An ordinary PSO hit has already compared the shader pair and fixed
  // pipeline registers. Track the rest independently. Always check texture
  // inputs, update depth query scale and process guest constant writes.
  // Two different pipelines in a row are a poor time to build another
  // snapshot. Resume when a pipeline repeats. Skipped snapshots remain
  // invalid even if an earlier draw used the same shader.
  const bool record_snapshot =
      !triangle_runs_ || previous_pipeline_hit_ || use_previous;
  previous_pipeline_hit_ = use_previous;
  const bool can_cache_raster =
      record_snapshot && triangle_draws_ && !triangle_failed_ && candidate &&
      primitive_polygonal &&
      !pipeline_reuse_failed_ && !regs.Get<reg::PA_CL_CLIP_CNTL>().ucp_ena &&
      !primitive_processing_result.line_loop_closing_index;
  TriangleRasterInputs raster;
  bool reuse_raster = false;
  bool check_raster = false;
  if (can_cache_raster) {
    raster = {draw_resolution_scale_x, draw_resolution_scale_y,
              used_texture_mask, bound_depth_and_color_render_target_bits,
              cvars::anisotropic_override,
              render_target_cache_->gamma_render_target_as_unorm16(),
              render_target_cache_->IsFixed16TruncatedToMinus1To1(),
              cvars::gpu_3d_to_2d_texture, TriangleRasterInputs::Capture(regs)};
    reuse_raster =
        previous_triangle && previous_fixed == fixed_state_change_ &&
        use_previous && (audit_run || !audit_pipeline) &&
        same_pipeline_after_textures &&
        !ff_viewport_update_needed_ && !ff_scissor_update_needed_ &&
        !ff_blend_factor_update_needed_ && !ff_stencil_ref_update_needed_ &&
        last_triangle_state_ == raster;
    if (reuse_raster) {
      ++static_raster_hits_;
      check_raster = audit_run ||
                     (waw_reporting_ && ((static_raster_hits_ + run_hits_) & 255) == 1);
      if (!same_texture_inputs) {
        ++rebound_raster_hits_;
        if (UpdateTextureConstants(*texture_cache_, used_texture_mask,
                                   system_constants_)) {
          cbuffer_binding_system_.up_to_date = false;
        }
      }
      if (UpdateTriangleIndices(regs,
                                primitive_processing_result.host_shader_index_endian,
                                system_constants_)) {
        cbuffer_binding_system_.up_to_date = false;
      }
    }
  }
  if (!reuse_raster || check_raster) {
    // The scratch copy is only needed on sparse integrity checks.
    alignas(16) unsigned char predicted[sizeof(system_constants_)];
    size_t before_fixed = 0;
    if (check_raster) {
      ++raster_audits_;
      std::memcpy(predicted, &system_constants_, sizeof(predicted));
      before_fixed = deferred_command_list_.recorded_bytes();
    }
    draw_util::ViewportInfo viewport_info;
    draw_util::GetViewportInfoArgs gviargs{};

    gviargs.Setup(
        draw_resolution_scale_x, draw_resolution_scale_y,
        draw_resolution_scale_x > 1
            ? texture_cache_->draw_resolution_scale_x_divisor()
            : divisors::MagicDiv(1),
        draw_resolution_scale_y > 1
            ? texture_cache_->draw_resolution_scale_y_divisor()
            : divisors::MagicDiv(1),
        true, D3D12_VIEWPORT_BOUNDS_MAX, D3D12_VIEWPORT_BOUNDS_MAX, false,
        normalized_depth_control,
        host_render_targets_used &&
            render_target_cache_->depth_float24_convert_in_pixel_shader(),
        host_render_targets_used, pixel_shader && pixel_shader->writes_depth());
    gviargs.SetupRegisterValues(regs);

    if (gviargs == previous_viewport_info_args_) {
      viewport_info = previous_viewport_info_;
    } else {
      draw_util::GetHostViewportInfo(&gviargs, viewport_info);
      previous_viewport_info_args_ = gviargs;
      previous_viewport_info_ = viewport_info;
    }
    // todo: use SIMD for getscissor + scaling here, should reduce code size more
    draw_util::Scissor scissor;
    draw_util::GetScissor(regs, scissor);
  #if XE_ARCH_AMD64 == 1
    __m128i* scisp = (__m128i*)&scissor;
    *scisp = _mm_mullo_epi32(
        *scisp, _mm_setr_epi32(draw_resolution_scale_x, draw_resolution_scale_y,
                               draw_resolution_scale_x, draw_resolution_scale_y));
  #else
    scissor.offset[0] *= draw_resolution_scale_x;
    scissor.offset[1] *= draw_resolution_scale_y;
    scissor.extent[0] *= draw_resolution_scale_x;
    scissor.extent[1] *= draw_resolution_scale_y;
  #endif
    // Update viewport, scissor, blend factor and stencil reference.
    UpdateFixedFunctionState(viewport_info, scissor, primitive_polygonal,
                             normalized_depth_control, normalized_color_mask,
                             bound_depth_and_color_render_target_bits);

    // Update system constants before uploading them.
    // TODO(Triang3l): With ROV, pass the disabled render target mask for safety.
    UpdateSystemConstantValues(
        memexport_used, primitive_polygonal,
        primitive_processing_result.line_loop_closing_index,
        primitive_processing_result.host_shader_index_endian, viewport_info,
        used_texture_mask, normalized_depth_control, normalized_color_mask,
        apply_host_depth_polygon_offset ? &host_depth_polygon_offset : nullptr);
    if (check_raster &&
        (std::memcmp(predicted, &system_constants_, sizeof(predicted)) ||
         before_fixed != deferred_command_list_.recorded_bytes())) {
      triangle_failed_ = true;
      XELOGW("Raster state check failed, retaining full setup");
    }
  }

  // A CPU write can dirty a texture after the initial probe. That is a
  // normal invalidation, and the full request above handles the reload.
  if (audit_run &&
      (!use_previous || triangle_failed_ || pipeline_reuse_failed_ ||
       (same_texture_inputs && !reuse_raster))) {
    triangle_runs_failed_ = true;
    XELOGW("Triangle run validation failed, retaining normal draw processing");
  }

  const bool repeat_bindings =
      reuse_raster && !check_raster && same_texture_inputs;
  if (resident_candidate && repeat_bindings &&
      TryResidentTriangle(regs, direct, vertex_shader, pixel_shader)) {
    return true;
  }

  // Update constant buffers, descriptors and root parameters.
  if (!UpdateBindings(vertex_shader, pixel_shader, root_signature,
                      memexport_used, repeat_bindings)) {
    return false;
  }
  draw_sample.Mark(5);
  // Must not call anything that can change the descriptor heap from now on!

  // Ensure vertex buffers are resident.
  // TODO(Triang3l): Cache residency for ranges in a way similar to how texture
  // validity is tracked.
  const Shader::ConstantRegisterMap& constant_map_vertex =
      vertex_shader->constant_register_map();
  // Captured from within the scope below for RecentDrawLogRecord() further
  // down, which needs the first vertex fetch's base address (in dwords) to
  // help diagnose whether a run of otherwise-identical draws is walking
  // sequential vertex data (a precondition for safely batching them).
  uint32_t recent_draw_log_vfetch_address = 0;
  bool recent_draw_log_has_vfetch_address = false;
  {
    uint32_t vfetch_addresses[96];
    uint32_t vfetch_sizes[96];
    uint32_t vfetch_current_queued = 0;
    const auto& plan = constant_map_vertex.short_vertex_fetches;
    if (packed_triangles_ &&
        plan.Read(regs, cvars::gpu_allow_invalid_fetch_constants,
                  vfetch_addresses, vfetch_sizes)) {
      vfetch_current_queued = plan.count;
    } else {
      // Preserve diagnostics and full support for large layouts. Discard
      // any partial output from the quick check on an invalid descriptor.
      for (uint32_t i = 0;
           i < xe::countof(constant_map_vertex.vertex_fetch_bitmap); ++i) {
        uint32_t vfetch_bits_remaining =
            constant_map_vertex.vertex_fetch_bitmap[i];
        uint32_t j;
        while (xe::bit_scan_forward(vfetch_bits_remaining, &j)) {
          vfetch_bits_remaining = xe::clear_lowest_bit(vfetch_bits_remaining);
          uint32_t vfetch_index = i * 32 + j;
          xenos::xe_gpu_vertex_fetch_t vfetch_constant =
              regs.GetVertexFetch(vfetch_index);
          switch (vfetch_constant.type) {
            case xenos::FetchConstantType::kVertex:
              break;
            case xenos::FetchConstantType::kInvalidVertex:
              if (cvars::gpu_allow_invalid_fetch_constants) {
                break;
              }
              XELOGW(
                  "Vertex fetch constant {} ({:08X} {:08X}) has \"invalid\" "
                  "type! "
                  "This is incorrect behavior, but you can try bypassing this by "
                  "launching Xenia with "
                  "--gpu_allow_invalid_fetch_constants=true.",
                  vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
              return false;
            default:
              XELOGW(
                  "Vertex fetch constant {} ({:08X} {:08X}) is completely "
                  "invalid!",
                  vfetch_index, vfetch_constant.dword_0, vfetch_constant.dword_1);
              return false;
          }
          vfetch_addresses[vfetch_current_queued] = vfetch_constant.address;
          vfetch_sizes[vfetch_current_queued++] = vfetch_constant.size;
        }
      }
    }

    if (vfetch_current_queued) {
      recent_draw_log_vfetch_address = vfetch_addresses[0];
      recent_draw_log_has_vfetch_address = true;
      // so far, i have never seen vfetch_current_queued > 4. 1 is most common,
      // 2 happens occasionally. did not test many games though pre-acquire the
      // critical region so we're not repeatedly re-acquiring it in requestrange
      // Retain the common snapshot for multi-buffer draws. For a single
      // fetch RequestRange itself serializes a miss, and a hit only reads
      // one published key. Preserve the original path with caching off.
      if (vfetch_current_queued < 2 ||
          !shared_memory_->TryUseVertexRanges(
              vfetch_addresses, vfetch_sizes, vfetch_current_queued)) {
        auto shared_memory_request_range_hoisted =
            global_critical_region::AcquireDeferred();
        if (vfetch_current_queued > 1 || !cvars::shared_memory_range_cache) {
          shared_memory_request_range_hoisted.lock();
        }

        for (uint32_t i = 0; i < vfetch_current_queued; ++i) {
          if (!shared_memory_->RequestRange(vfetch_addresses[i] << 2,
                                            vfetch_sizes[i] << 2, true, true)) {
            XELOGE(
                "Failed to request vertex buffer at 0x{:08X} (size {}) in the "
                "shared memory",
                vfetch_addresses[i] << 2, vfetch_sizes[i] << 2);
            return false;
          }
        }
      }
    }
  }
  // Gather memexport ranges and ensure the heaps for them are resident, and
  // also load the data surrounding the export and to fill the regions that
  // won't be modified by the shaders.
  memexport_ranges_.clear();
  if (memexport_used_vertex) {
    draw_util::AddMemExportRanges(regs, *vertex_shader, memexport_ranges_);
  }
  if (memexport_used_pixel) {
    draw_util::AddMemExportRanges(regs, *pixel_shader, memexport_ranges_);
  }
  for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
    if (!shared_memory_->RequestRange(memexport_range.base_address_dwords << 2,
                                      memexport_range.size_bytes)) {
      XELOGE(
          "Failed to request memexport stream at 0x{:08X} (size {}) in the "
          "shared memory",
          memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
      return false;
    }
  }
  // Primitive topology.
  D3D_PRIMITIVE_TOPOLOGY primitive_topology;
  if (primitive_processing_result.IsTessellated()) {
    switch (primitive_processing_result.host_primitive_type) {
      // TODO(Triang3l): Support all primitive types.
      case xenos::PrimitiveType::kTriangleList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kQuadList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kTrianglePatch:
        primitive_topology =
            (regs.Get<reg::VGT_HOS_CNTL>().tess_mode ==
             xenos::TessellationMode::kAdaptive)
                ? D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST
                : D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST;
        break;
      case xenos::PrimitiveType::kQuadPatch:
        primitive_topology =
            (regs.Get<reg::VGT_HOS_CNTL>().tess_mode ==
             xenos::TessellationMode::kAdaptive)
                ? D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST
                : D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST;
        break;
      default:
        XELOGE(
            "Host tessellated primitive type {} returned by the primitive "
            "processor is not supported by the Direct3D 12 command processor",
            uint32_t(primitive_processing_result.host_primitive_type));
        assert_unhandled_case(primitive_processing_result.host_primitive_type);
        return false;
    }
  } else {
    switch (primitive_processing_result.host_primitive_type) {
      case xenos::PrimitiveType::kPointList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
        break;
      case xenos::PrimitiveType::kLineList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
        break;
      case xenos::PrimitiveType::kLineStrip:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
        break;
      case xenos::PrimitiveType::kTriangleList:
      case xenos::PrimitiveType::kRectangleList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        break;
      case xenos::PrimitiveType::kTriangleStrip:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
        break;
      case xenos::PrimitiveType::kQuadList:
        primitive_topology = D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
        break;
      default:
        XELOGE(
            "Host primitive type {} returned by the primitive processor is not "
            "supported by the Direct3D 12 command processor",
            uint32_t(primitive_processing_result.host_primitive_type));
        assert_unhandled_case(primitive_processing_result.host_primitive_type);
        return false;
    }
  }
  SetPrimitiveTopology(primitive_topology);
  // Must not call anything that may change the primitive topology from now on!

  // Hoisted since both RecentDrawLogRecord() calls below need it, and it's
  // otherwise repeated a third time elsewhere in this function.
  uint64_t recent_draw_log_pixel_shader_hash =
      pixel_shader ? pixel_shader->ucode_data_hash() : 0;

  // Draw.
  if (primitive_processing_result.index_buffer_type ==
      PrimitiveProcessor::ProcessedIndexBufferType::kNone) {
    if (!memexport_used) {
      shared_memory_->UseForReading();

    } else {
      shared_memory_->UseForWriting();
    }
    SubmitBarriers();
    // Recorded immediately before the actual draw call, not any earlier -
    // the indexed branch below can still bail out (return false) resolving
    // its index buffer, and a draw that was never submitted to the GPU
    // shouldn't be logged as one that was.
    xe::RecentDrawLogRecord(vertex_shader->ucode_data_hash(),
                            recent_draw_log_pixel_shader_hash,
                            primitive_processing_result.host_draw_vertex_count,
                            /*indexed=*/false, recent_draw_log_vfetch_address,
                            recent_draw_log_has_vfetch_address,
                            memexport_ranges_.empty()
                                ? 0
                                : memexport_ranges_[0].base_address_dwords,
                            !memexport_ranges_.empty());
    deferred_command_list_.D3DDrawInstanced(
        primitive_processing_result.host_draw_vertex_count, 1, 0, 0);
  } else {
    uint32_t first_index = 0;
    bool shared_index_view = false;
    D3D12_INDEX_BUFFER_VIEW index_buffer_view;
    index_buffer_view.SizeInBytes =
        primitive_processing_result.host_draw_vertex_count;
    if (primitive_processing_result.host_index_format ==
        xenos::IndexFormat::kInt16) {
      index_buffer_view.SizeInBytes *= sizeof(uint16_t);
      index_buffer_view.Format = DXGI_FORMAT_R16_UINT;
    } else {
      index_buffer_view.SizeInBytes *= sizeof(uint32_t);
      index_buffer_view.Format = DXGI_FORMAT_R32_UINT;
    }
    ID3D12Resource* scratch_index_buffer = nullptr;
    switch (primitive_processing_result.index_buffer_type) {
      case PrimitiveProcessor::ProcessedIndexBufferType::kGuestDMA: {
        if (memexport_used) {
          // If the shared memory is a UAV, it can't be used as an index buffer
          // (UAV is a read/write state, index buffer is a read-only state).
          // Need to copy the indices to a buffer in the index buffer state.
          scratch_index_buffer = RequestScratchGPUBuffer(
              index_buffer_view.SizeInBytes, D3D12_RESOURCE_STATE_COPY_DEST);
          if (scratch_index_buffer == nullptr) {
            return false;
          }
          shared_memory_->UseAsCopySource();
          SubmitBarriers();
          deferred_command_list_.D3DCopyBufferRegion(
              scratch_index_buffer, 0, shared_memory_->GetBuffer(),
              primitive_processing_result.guest_index_base,
              index_buffer_view.SizeInBytes);
          PushTransitionBarrier(scratch_index_buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_INDEX_BUFFER);
          index_buffer_view.BufferLocation =
              scratch_index_buffer->GetGPUVirtualAddress();
        } else {
          const uint32_t offset = primitive_processing_result.guest_index_base;
          const uint32_t width = index_buffer_view.Format == DXGI_FORMAT_R16_UINT
                                     ? 2u : 4u;
          shared_index_view = compact_draws_ && SharedIndexOffset(
              offset, width, primitive_processing_result.host_draw_vertex_count,
              D3D12SharedMemory::kBufferSize, first_index);
          index_buffer_view.BufferLocation = shared_memory_->GetGPUAddress();
          if (shared_index_view) {
            index_buffer_view.SizeInBytes = D3D12SharedMemory::kBufferSize;
          } else {
            index_buffer_view.BufferLocation += offset;
          }
        }
      } break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostConverted:
        index_buffer_view.BufferLocation =
            primitive_processor_->GetConvertedIndexBufferGpuAddress(
                primitive_processing_result.host_index_buffer_handle);
        break;
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForAuto:
      case PrimitiveProcessor::ProcessedIndexBufferType::kHostBuiltinForDMA:
        index_buffer_view.BufferLocation =
            primitive_processor_->GetBuiltinIndexBufferGpuAddress(
                primitive_processing_result.host_index_buffer_handle);
        break;
      default:
        assert_unhandled_case(primitive_processing_result.index_buffer_type);
        return false;
    }
    // All IA index bindings in this backend flow through this point.
    // Non-shared draws invalidate reuse, as does a new command list.
    if (shared_index_view && shared_index_format_ == index_buffer_view.Format) {
      ++index_reuses_;
    } else {
      deferred_command_list_.D3DIASetIndexBuffer(&index_buffer_view);
      shared_index_format_ = shared_index_view ? index_buffer_view.Format
                                               : DXGI_FORMAT_UNKNOWN;
    }
    if (memexport_used) {
      shared_memory_->UseForWriting();
    } else {
      shared_memory_->UseForReading();
    }
    SubmitBarriers();
    xe::RecentDrawLogRecord(vertex_shader->ucode_data_hash(),
                            recent_draw_log_pixel_shader_hash,
                            primitive_processing_result.host_draw_vertex_count,
                            /*indexed=*/true, recent_draw_log_vfetch_address,
                            recent_draw_log_has_vfetch_address,
                            memexport_ranges_.empty()
                                ? 0
                                : memexport_ranges_[0].base_address_dwords,
                            !memexport_ranges_.empty());
    deferred_command_list_.D3DDrawIndexedInstanced(
        primitive_processing_result.host_draw_vertex_count, 1, first_index, 0, 0);
    if (scratch_index_buffer != nullptr) {
      ReleaseScratchGPUBuffer(scratch_index_buffer,
                              D3D12_RESOURCE_STATE_INDEX_BUFFER);
    }
  }

  if (memexport_used) {
    // Make sure this memexporting draw is ordered with other work using shared
    // memory as a UAV.
    // TODO(Triang3l): Find some PM4 command that can be used for indication of
    // when memexports should be awaited?
    shared_memory_->MarkUAVWritesCommitNeeded();
    // Invalidate textures in memexported memory and watch for changes.
    for (const draw_util::MemExportRange& memexport_range : memexport_ranges_) {
      shared_memory_->RangeWrittenByGpu(
          memexport_range.base_address_dwords << 2, memexport_range.size_bytes);
    }
    if (GetGPUSetting(GPUSetting::ReadbackMemexport)) {
      // Read the exported data on the CPU.
      uint32_t memexport_total_size = 0;
      for (const draw_util::MemExportRange& memexport_range :
           memexport_ranges_) {
        memexport_total_size += memexport_range.size_bytes;
      }
      if (memexport_total_size != 0) {
        ID3D12Resource* readback_buffer =
            RequestReadbackBuffer(memexport_total_size);
        if (readback_buffer != nullptr) {
          shared_memory_->UseAsCopySource();
          SubmitBarriers();
          ID3D12Resource* shared_memory_buffer = shared_memory_->GetBuffer();
          uint32_t readback_buffer_offset = 0;
          for (const draw_util::MemExportRange& memexport_range :
               memexport_ranges_) {
            uint32_t memexport_range_size = memexport_range.size_bytes;
            deferred_command_list_.D3DCopyBufferRegion(
                readback_buffer, readback_buffer_offset, shared_memory_buffer,
                memexport_range.base_address_dwords << 2, memexport_range_size);
            readback_buffer_offset += memexport_range_size;
          }
          if (AwaitAllQueueOperationsCompletion()) {
            D3D12_RANGE readback_range;
            readback_range.Begin = 0;
            readback_range.End = memexport_total_size;
            void* readback_mapping;
            if (SUCCEEDED(readback_buffer->Map(0, &readback_range,
                                               &readback_mapping))) {
              const uint8_t* readback_bytes =
                  reinterpret_cast<const uint8_t*>(readback_mapping);
              for (const draw_util::MemExportRange& memexport_range :
                   memexport_ranges_) {
                std::memcpy(memory_->TranslatePhysical(
                                memexport_range.base_address_dwords << 2),
                            readback_bytes, memexport_range.size_bytes);
                readback_bytes += memexport_range.size_bytes;
              }
              D3D12_RANGE readback_write_range = {};
              readback_buffer->Unmap(0, &readback_write_range);
            }
          }
        }
      }
    }
  }

  if (can_cache_raster && !triangle_failed_ && submission_open_ &&
      current_guest_pipeline_ == pipeline_handle) {
    if (!reuse_raster) last_triangle_state_ = raster;
    triangle_state_valid_ = true;
  }
  if (replay_eligible_ && submission_open_ &&
      deferred_command_list_.recorded_bytes() - replay_published_ >= 32768) {
    PublishReplayPrefix();
  }
  return true;
}

void D3D12CommandProcessor::PublishReplayPrefix() {
  // IssueDraw has finished populating all arguments. The command stream
  // never reallocates. Only the worker may touch the D3D command list
  // from first publication until Drain returns at EndSubmission.
  if (!replay_published_) {
    if (!command_allocator_writable_first_) return;
    if (!replay_worker_) {
      try {
        replay_worker_ = std::make_unique<OrderedReplay>(
            [this](size_t begin, size_t end) {
              deferred_command_list_.ExecuteRange(
                  command_list_, command_list_1_, command_list_2_, begin, end,
                  replay_pipeline_);
            });
      } catch (const std::exception&) {
        replay_worker_failed_ = true;
        replay_eligible_ = false;
        XELOGW("Ordered command replay unavailable; retaining serial replay");
        return;
      }
    }
    auto* allocator = command_allocator_writable_first_->command_allocator;
    if (FAILED(allocator->Reset()) ||
        FAILED(command_list_->Reset(allocator, nullptr))) {
      replay_eligible_ = false;
      return;
    }
    replay_pipeline_ = nullptr;
  }
  if (use_indirect_) {
    deferred_command_list_.FinishIndirectTail(indirect_triangles_,
                                               replay_published_);
  }
  replay_published_ = deferred_command_list_.recorded_bytes();
  replay_worker_->Publish(replay_published_);
}

void D3D12CommandProcessor::InitializeTrace() {
  CommandProcessor::InitializeTrace();

  if (!BeginSubmission(false)) {
    return;
  }
  bool render_target_cache_submitted =
      render_target_cache_->InitializeTraceSubmitDownloads();
  bool shared_memory_submitted =
      shared_memory_->InitializeTraceSubmitDownloads();
  if (!render_target_cache_submitted && !shared_memory_submitted) {
    return;
  }
  AwaitAllQueueOperationsCompletion();
  if (render_target_cache_submitted) {
    render_target_cache_->InitializeTraceCompleteDownloads();
  }
  if (shared_memory_submitted) {
    shared_memory_->InitializeTraceCompleteDownloads();
  }
}

bool D3D12CommandProcessor::IssueCopy() {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES
  if (!BeginSubmission(true)) {
    return false;
  }
  ReadbackResolveMode readback_mode = GetReadbackResolveMode();
  if (readback_mode == ReadbackResolveMode::kDisabled) {
    uint32_t written_address, written_length;
    return render_target_cache_->Resolve(*memory_, *shared_memory_,
                                         *texture_cache_, written_address,
                                         written_length);
  } else {
    return IssueCopy_ReadbackResolvePath();
  }
}
XE_NOINLINE
bool D3D12CommandProcessor::IssueCopy_ReadbackResolvePath() {
  uint32_t written_address, written_length;
  reg::RB_COPY_DEST_INFO copy_dest_info;
  bool is_scaled;
  if (!render_target_cache_->Resolve(*memory_, *shared_memory_, *texture_cache_,
                                     written_address, written_length,
                                     &copy_dest_info, &is_scaled)) {
    return false;
  }
  if (!written_length) {
    return true;
  }

  // Skip all the GPU readback work if the destination memory isn't writable.
  VirtualHeap* physical_heap = memory_->GetPhysicalHeap();
  bool memory_accessible = false;
  if (physical_heap) {
    HeapAllocationInfo alloc_info;
    if (physical_heap->QueryRegionInfo(written_address, &alloc_info) &&
        (alloc_info.state & kMemoryAllocationCommit) &&
        (alloc_info.protect & kMemoryProtectWrite)) {
      uint32_t end_address = written_address + written_length;
      uint32_t region_end = alloc_info.base_address + alloc_info.region_size;
      if (end_address <= region_end) {
        memory_accessible = true;
      }
    }
  }
  if (!memory_accessible) {
    return true;
  }

  // With resolution scaling, the resolve went to the scaled resolve buffer,
  // and a compute downscale back to 1x is needed before readback. If any
  // prerequisite fails, skip the readback - that was previously the behavior
  // for every scaled resolve. If applicable, native resolves due to a scale
  // threshold went to shared memory and are read back directly.
  uint32_t readback_length = written_length;
  uint32_t downscale_pixel_size_log2 = 0;
  uint32_t downscale_tile_count = 0;
  uint64_t downscale_source_offset = 0;
  ID3D12Resource* downscale_source_buffer = nullptr;
  if (is_scaled) {
    // The same destination format and texel size derivation that
    // GetResolveInfo calculated the written extent with.
    downscale_pixel_size_log2 =
        draw_util::GetResolveDownscalePixelSizeLog2(copy_dest_info);
    if (downscale_pixel_size_log2 > 3) {
      // 128bpp - not supported by the tiled scaled addressing reversal in the
      // downscale shader.
      XELOGGPU(
          "Skipping readback of a resolution-scaled resolve to a 128bpp "
          "destination - not supported by the downscale shader");
      return true;
    }
    // The scaled addressing is periodic per guest group - the written extent
    // must be group-aligned for the reversal to be valid (tiled destinations
    // are 32x32-tile-aligned, so this normally holds).
    uint32_t group_bytes_log2 = downscale_pixel_size_log2 <= 2 ? 7 : 6;
    if (written_address & ((UINT32_C(1) << group_bytes_log2) - 1)) {
      XELOGGPU(
          "Skipping readback of a resolution-scaled resolve to 0x{:08X} - the "
          "destination is not aligned to the scaled addressing group size",
          written_address);
      return true;
    }
    uint32_t tile_bytes = (32 * 32) << downscale_pixel_size_log2;
    downscale_tile_count = written_length / tile_bytes;
    if (!downscale_tile_count) {
      return true;
    }
    if (written_length % tile_bytes) {
      // Only whole 32x32-texel tiles are downscaled - don't copy a garbage
      // tail to the guest.
      readback_length = downscale_tile_count * tile_bytes;
      XELOGGPU(
          "Readback of a resolution-scaled resolve to 0x{:08X}: length {} is "
          "not a multiple of the {}-byte tile, truncating to {}",
          written_address, written_length, tile_bytes, readback_length);
    }
    // The scaled resolve range made current by the render target cache during
    // the resolve must contain the written extent.
    uint32_t scale_area = texture_cache_->draw_resolution_scale_x() *
                          texture_cache_->draw_resolution_scale_y();
    uint64_t scaled_start = uint64_t(written_address) * scale_area;
    uint64_t scaled_length = uint64_t(readback_length) * scale_area;
    uint64_t range_start_scaled =
        texture_cache_->GetCurrentScaledResolveRangeStartScaled();
    uint64_t range_length_scaled =
        texture_cache_->GetCurrentScaledResolveRangeLengthScaled();
    if (!range_length_scaled || scaled_start < range_start_scaled ||
        scaled_start + scaled_length >
            range_start_scaled + range_length_scaled) {
      XELOGGPU(
          "Skipping readback of a resolution-scaled resolve to 0x{:08X} - the "
          "written extent is not within the current scaled resolve range",
          written_address);
      return true;
    }
    downscale_source_buffer =
        texture_cache_->GetCurrentScaledResolveBufferResource();
    if (!downscale_source_buffer) {
      return true;
    }
    downscale_source_offset =
        scaled_start -
        texture_cache_->GetCurrentScaledResolveBufferBaseOffset();
  }

  uint64_t resolve_key =
      MakeReadbackResolveKey(written_address, written_length);
  ReadbackBuffer& rb = readback_buffers_[resolve_key];
  rb.last_used_frame = frame_current_;

  uint32_t write_index = rb.current_index;
  uint32_t size = AlignReadbackBufferSize(readback_length);

  // Allocate/resize write buffer if needed
  if (size > rb.sizes[write_index]) {
    const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    D3D12_RESOURCE_DESC buffer_desc;
    ui::d3d12::util::FillBufferResourceDesc(buffer_desc, size,
                                            D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* buffer;
    if (SUCCEEDED(device->CreateCommittedResource(
            &ui::d3d12::util::kHeapPropertiesReadback,
            provider.GetHeapFlagCreateNotZeroed(), &buffer_desc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) {
      if (rb.buffers[write_index] != nullptr) {
        rb.buffers[write_index]->Release();
      }
      rb.buffers[write_index] = buffer;
      rb.sizes[write_index] = size;
    } else {
      XELOGE("Failed to create a {} MB readback buffer", size >> 20);
      return true;
    }
  }

  ReadbackResolveMode readback_mode = GetReadbackResolveMode();
  uint32_t read_index = readback_mode == ReadbackResolveMode::kFast
                            ? 1 - write_index
                            : write_index;
  bool read_cache_miss = readback_mode == ReadbackResolveMode::kFast &&
                         (rb.buffers[read_index] == nullptr ||
                          readback_length > rb.sizes[read_index]);

  if (is_scaled) {
    // Scaled path: downscale on the GPU, then copy the 1x data to the
    // readback buffer.
    if (size > resolve_downscale_buffer_size_) {
      const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
      ID3D12Device* device = provider.GetDevice();
      D3D12_RESOURCE_DESC buffer_desc;
      ui::d3d12::util::FillBufferResourceDesc(
          buffer_desc, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
      ID3D12Resource* buffer;
      if (SUCCEEDED(device->CreateCommittedResource(
              &ui::d3d12::util::kHeapPropertiesDefault,
              provider.GetHeapFlagCreateNotZeroed(), &buffer_desc,
              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
              IID_PPV_ARGS(&buffer)))) {
        // Defer the release of the old buffer - it may still be referenced
        // by commands recorded for previous resolves.
        if (resolve_downscale_buffer_) {
          resources_for_deletion_.emplace_back(
              GetCurrentSubmission(), resolve_downscale_buffer_.Detach());
        }
        resolve_downscale_buffer_.Attach(buffer);
        resolve_downscale_buffer_size_ = size;
      } else {
        XELOGE("Failed to create a {} MB resolve downscale buffer", size >> 20);
        return true;
      }
    }

    ui::d3d12::util::DescriptorCpuGpuHandlePair downscale_descriptors[2];
    if (!RequestOneUseSingleViewDescriptors(2, downscale_descriptors)) {
      XELOGE("Failed to allocate descriptors for the resolve downscale");
      return true;
    }

    const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    uint32_t scale_area = texture_cache_->draw_resolution_scale_x() *
                          texture_cache_->draw_resolution_scale_y();
    // Both offsets are group-aligned, so they also satisfy the 16-byte raw
    // view alignment.
    uint32_t aligned_scaled_length =
        uint32_t(xe::align<uint64_t>(uint64_t(readback_length) * scale_area,
                                     D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT));
    ui::d3d12::util::CreateBufferRawSRV(
        device, downscale_descriptors[0].first, downscale_source_buffer,
        aligned_scaled_length, downscale_source_offset);
    uint32_t aligned_readback_length =
        xe::align(readback_length, uint32_t(D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT));
    ui::d3d12::util::CreateBufferRawUAV(device, downscale_descriptors[1].first,
                                        resolve_downscale_buffer_.Get(),
                                        aligned_readback_length, 0);

    // The resolve wrote to the scaled resolve buffer via a UAV - transition
    // it to a shader resource for the downscale.
    texture_cache_->TransitionCurrentScaledResolveRange(
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    SubmitBarriers();

    SetExternalPipeline(resolve_downscale_pipeline_.Get());
    deferred_command_list_.D3DSetComputeRootSignature(
        resolve_downscale_root_signature_.Get());
    ResolveDownscaleConstants downscale_constants;
    downscale_constants.scale_x = texture_cache_->draw_resolution_scale_x();
    downscale_constants.scale_y = texture_cache_->draw_resolution_scale_y();
    downscale_constants.pixel_size_log2 = downscale_pixel_size_log2;
    downscale_constants.tile_count = downscale_tile_count;
    // The source SRV is created at the offset of the written extent, so the
    // shader reads from the start of the bound range.
    downscale_constants.source_offset_bytes = 0;
    downscale_constants.half_pixel_offset =
        uint32_t(cvars::readback_resolve_half_pixel_offset);
    deferred_command_list_.D3DSetComputeRoot32BitConstants(
        UINT(ResolveDownscaleRootParameter::kConstants),
        sizeof(downscale_constants) / sizeof(uint32_t), &downscale_constants,
        0);
    deferred_command_list_.D3DSetComputeRootDescriptorTable(
        UINT(ResolveDownscaleRootParameter::kSource),
        downscale_descriptors[0].second);
    deferred_command_list_.D3DSetComputeRootDescriptorTable(
        UINT(ResolveDownscaleRootParameter::kDestination),
        downscale_descriptors[1].second);
    // One thread group per 32x32 tile.
    deferred_command_list_.D3DDispatch(downscale_tile_count, 1, 1);

    // Copy the downscaled data to the readback buffer.
    PushTransitionBarrier(resolve_downscale_buffer_.Get(),
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
    SubmitBarriers();
    deferred_command_list_.D3DCopyBufferRegion(rb.buffers[write_index], 0,
                                               resolve_downscale_buffer_.Get(),
                                               0, readback_length);
    // Return the buffers to their steady states.
    PushTransitionBarrier(resolve_downscale_buffer_.Get(),
                          D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    texture_cache_->TransitionCurrentScaledResolveRange(
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    SubmitBarriers();
  } else {
    // Non-scaled path: copy resolved data from the shared memory to the
    // current frame's buffer.
    shared_memory_->UseAsCopySource();
    SubmitBarriers();
    ID3D12Resource* shared_memory_buffer = shared_memory_->GetBuffer();
    deferred_command_list_.D3DCopyBufferRegion(
        rb.buffers[write_index], 0, shared_memory_buffer, written_address,
        readback_length);
  }

  if (readback_mode != ReadbackResolveMode::kFast) {
    // Wait for GPU to finish (accurate but slow)
    if (!AwaitAllQueueOperationsCompletion()) {
      return true;
    }
  } else if (read_cache_miss) {
    // Delayed sync, but the previous buffer doesn't exist - use the current
    // buffer with a sync as a fallback.
    read_index = write_index;
    if (!AwaitAllQueueOperationsCompletion()) {
      return true;
    }
  }

  ID3D12Resource* read_source = rb.buffers[read_index];
  if (read_source != nullptr && readback_length <= rb.sizes[read_index]) {
    D3D12_RANGE readback_range;
    readback_range.Begin = 0;
    readback_range.End = readback_length;
    void* readback_mapping;
    if (SUCCEEDED(read_source->Map(0, &readback_range, &readback_mapping))) {
      // Memory accessibility already checked at the start of this function
      // chrispy: this memcpy needs to be optimized as much as possible
      auto physaddr = memory_->TranslatePhysical(written_address);
      memory::vastcpy(physaddr, (uint8_t*)readback_mapping, readback_length);
      D3D12_RANGE readback_write_range = {};
      read_source->Unmap(0, &readback_write_range);
    }
  }
  return true;
}

void D3D12CommandProcessor::AwaitSubmissionForReport(
    uint64_t submission, GuestWaitCounter& counter) {
  if (!waw_reporting_) {
    completion_timeline_->AwaitSubmissionAndUpdateCompleted(submission);
    return;
  }
  completion_timeline_->AwaitSubmissionAndUpdateCompleted(
      submission, [&counter](auto wait) { counter.Measure(wait); });
}

void D3D12CommandProcessor::CheckSubmissionCompletion(
    uint64_t await_submission) {
  if (await_submission >= GetCurrentSubmission()) {
    if (submission_open_) {
      EndSubmission(false);
    }
    // Ending an open submission should result in queue operations done directly
    // (like UpdateTileMappings) to be tracked within the scope of that
    // submission, but just in case of a failure, or queue operations being done
    // outside of a submission, await explicitly.
    if (queue_operations_done_since_submission_signal_) {
      ID3D12CommandQueue* direct_queue = GetD3D12Provider().GetDirectQueue();
      if (SUCCEEDED(queue_operations_since_submission_completion_timeline_
                        ->SignalAndAdvance(direct_queue)) &&
          queue_operations_since_submission_completion_timeline_
              ->AwaitAllSubmissions()) {
        queue_operations_done_since_submission_signal_ = false;
      } else {
        XELOGE(
            "Failed to await the completion of an out-of-submission "
            "Direct3D 12 queue operation");
      }
    }
    // A submission won't be ended if it hasn't been started, or if ending
    // has failed - clamp the index.
    await_submission = GetCurrentSubmission() - 1;
  }

  AwaitSubmissionForReport(await_submission, waw_window_.submission_wait);

  const uint64_t completed_submission = GetCompletedSubmission();

  // Reclaim command allocators.
  while (command_allocator_submitted_first_) {
    if (command_allocator_submitted_first_->last_usage_submission >
        completed_submission) {
      break;
    }
    if (command_allocator_writable_last_) {
      command_allocator_writable_last_->next =
          command_allocator_submitted_first_;
    } else {
      command_allocator_writable_first_ = command_allocator_submitted_first_;
    }
    command_allocator_writable_last_ = command_allocator_submitted_first_;
    command_allocator_submitted_first_ =
        command_allocator_submitted_first_->next;
    command_allocator_writable_last_->next = nullptr;
  }
  if (!command_allocator_submitted_first_) {
    command_allocator_submitted_last_ = nullptr;
  }

  // Release single-use bindless descriptors.
  while (!view_bindless_one_use_descriptors_.empty()) {
    if (view_bindless_one_use_descriptors_.front().second >
        completed_submission) {
      break;
    }
    ReleaseViewBindlessDescriptorImmediately(
        view_bindless_one_use_descriptors_.front().first);
    view_bindless_one_use_descriptors_.pop_front();
  }

  // Delete transient resources marked for deletion.
  while (!resources_for_deletion_.empty()) {
    if (resources_for_deletion_.front().first > completed_submission) {
      break;
    }
    resources_for_deletion_.front().second->Release();
    resources_for_deletion_.pop_front();
  }

  shared_memory_->CompletedSubmissionUpdated();

  render_target_cache_->CompletedSubmissionUpdated();

  primitive_processor_->CompletedSubmissionUpdated();

  texture_cache_->CompletedSubmissionUpdated(completed_submission);

  // Pull completed query resolves so logical ZPD reports can retire.
  PumpQueryResolves();
}

void D3D12CommandProcessor::InitIndirectTriangles(ID3D12Device* device) {
  indirect_attempted_ = true;
  if (!root_signature_bindless_vs_) return;
  static_assert(IndirectTriangles::kSlots[0] == kRootParameter_Bindless_FetchConstants &&
                IndirectTriangles::kSlots[1] == kRootParameter_Bindless_FloatConstantsVertex &&
                IndirectTriangles::kSlots[2] == kRootParameter_Bindless_FloatConstantsPixel &&
                IndirectTriangles::kSlots[3] == kRootParameter_Bindless_SystemConstants &&
                IndirectTriangles::kSlots[4] == kRootParameter_Bindless_BoolLoopConstants);
  // Make signatures once, outside the draw loop. If a variant isn't
  // supported, groups with that exact mask keep their direct records.
  for (uint32_t mask = 0; mask < IndirectTriangles::kMasks; ++mask) {
    ID3D12CommandSignature* signature = nullptr;
    if (SUCCEEDED(CreateTriangleSignature(device, root_signature_bindless_vs_,
                                          mask, &signature)) && signature) {
      indirect_triangles_[mask] = signature;
      indirect_available_ = true;
    }
  }
  if (!indirect_available_) {
    XELOGW("Indirect triangles unavailable, continuing with direct draws");
  }
}

bool D3D12CommandProcessor::BeginSubmission(bool is_guest_command) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  if (device_removed_) {
    return false;
  }

  bool is_opening_frame = is_guest_command && !frame_open_;
  if (submission_open_ && !is_opening_frame) {
    return true;
  }

  // Check if the device is still available.
  ID3D12Device* device = GetD3D12Provider().GetDevice();
  HRESULT device_removed_reason =
      xe::ui::d3d12::util::LogDeviceRemovedReason(device, "D3D12 device removed");
  if (FAILED(device_removed_reason)) {
    device_removed_ = true;
    // BeginSubmission runs on every single GPU submission - far more often
    // than the presenter's Present() (once per displayed frame) - so this is
    // very likely to be the first place a device loss is actually observed.
    // Dump the recent-draws log here rather than relying solely on Present()
    // to do it, since OnHostGpuLossFromAnyThread below leads to a fatal exit
    // that would otherwise skip past it entirely for this detection order.
    xe::RecentDrawLogDump();
    graphics_system_->OnHostGpuLossFromAnyThread(device_removed_reason !=
                                                 DXGI_ERROR_DEVICE_REMOVED);
    return false;
  }

  // Check the fence - needed for all kinds of submissions (to reclaim transient
  // resources early) and specifically for frames (not to queue too many), and
  // await the availability of the current frame.
  CheckSubmissionCompletion(
      is_opening_frame
          ? closed_frame_submissions_[frame_current_ % kQueueFrames]
          : 0);
  // TODO(Triang3l): If failed to await (completed submission < awaited frame
  // submission), do something like dropping the draw command that wanted to
  // open the frame.
  if (is_opening_frame) {
    // Update the completed frame index, also obtaining the actual completed
    // frame number (since the CPU may be actually less than 3 frames behind)
    // before reclaiming resources tracked with the frame number.
    frame_completed_ =
        std::max(frame_current_, uint64_t(kQueueFrames)) - kQueueFrames;
    for (uint64_t frame = frame_completed_ + 1; frame < frame_current_;
         ++frame) {
      if (closed_frame_submissions_[frame % kQueueFrames] >
          GetCompletedSubmission()) {
        break;
      }
      frame_completed_ = frame;
    }
  }

  if (!submission_open_) {
    submission_open_ = true;

    // Start a new deferred command list - will submit it to the real one in the
    // end of the submission (when async pipeline creation requests are
    // fulfilled).
    assert_zero(replay_published_);
    shared_index_format_ = DXGI_FORMAT_UNKNOWN;
    // This may be inside the first draw. Its attempt was recorded with
    // the previous flags, so flush before replacing any of them.
    if (waw_reporting_) ChargeDrawModes();
    compact_draws_ =
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        (cvars::waw_compact_draws == 1 ||
         (cvars::waw_compact_draws == 2 && waw_reporting_ &&
          compact_compare_enabled_));
    ready_triangle_pipeline_.Reset();
    fast_draws_ =
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        (cvars::waw_fast_draws == 1 ||
         (cvars::waw_fast_draws == 2 && waw_reporting_ &&
          replay_compare_enabled_));
    shared_memory_->EnablePageCheck(fast_draws_);
    stream_draws_ =
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        (cvars::waw_stream_draws == 1 ||
         (cvars::waw_stream_draws == 2 && waw_reporting_ &&
          replay_compare_enabled_));
    ++fixed_state_change_;
    triangle_state_valid_ = false;
    triangle_draws_ =
        fast_draws_ && (cvars::waw_triangle_draws == 1 ||
                        (cvars::waw_triangle_draws == 2 && waw_reporting_ &&
                         replay_compare_enabled_));
    previous_pipeline_hit_ = true;
    triangle_runs_ = triangle_draws_ && stream_draws_ && compact_draws_ &&
                     (cvars::waw_triangle_runs == 1 ||
                      (cvars::waw_triangle_runs == 2 && waw_reporting_ &&
                       replay_compare_enabled_));
    packed_triangles_ = triangle_runs_ && cvars::waw_packed_triangles;
    use_indirect_ = packed_triangles_ && root_signature_bindless_vs_ &&
                    trace_state_ == TraceState::kDisabled &&
                    !trace_writer_.is_open() && !pix_capturing_ &&
                    (cvars::waw_indirect_draws == 1 ||
                     (cvars::waw_indirect_draws == 2 && waw_reporting_ &&
                      replay_compare_enabled_));
    if (use_indirect_) {
      if (!indirect_attempted_) InitIndirectTriangles(device);
      use_indirect_ = indirect_available_;
    }
    deferred_command_list_.EnableIndirectExtension(
        use_indirect_ && cvars::waw_extend_indirect,
        use_indirect_ && cvars::waw_indirect_tails);
    resident_draws_ =
        packed_triangles_ && (cvars::waw_resident_draws == 1 ||
                              (cvars::waw_resident_draws == 2 &&
                               waw_reporting_ && replay_compare_enabled_));
    texture_cache_->EnableResidentDraws(resident_draws_);
    // Mixed streams need not contain consecutive register packets. A
    // single write between two indexed draws is common in a depth pass.
    draw_stream_enabled_ = resident_draws_ && cvars::waw_packet_runs == 1;
    resume_geometry_ = resident_draws_ && triangle_runs_ &&
                       cvars::waw_geometry_resume;
    stream_context_ = packed_triangles_ && draw_stream_enabled_ &&
                      cvars::waw_stream_context && !stream_context_failed_;
    fetch_written_ = false;
    packet_runs_ = stream_draws_ && !draw_stream_enabled_ &&
                   packet_budget_.Allow() &&
                   (cvars::waw_packet_runs == 1 ||
                    (cvars::waw_packet_runs == 2 && waw_reporting_ &&
                     replay_compare_enabled_));
    shared_memory_->EnableStreamChecks(stream_draws_);
    texture_cache_->EnableStreamChecks(stream_draws_);
    render_target_cache_->EnableHostTargetReuse(
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        (fast_draws_ || cvars::waw_reuse_targets == 1 ||
         (cvars::waw_reuse_targets == 2 && waw_reporting_ &&
          replay_compare_enabled_)));
    deferred_command_list_.Reset();
    // In async mode IssueDraw checks that a pipeline is ready before
    // recording it. Non-async mode may resolve handles only at EndSubmission.
    replay_eligible_ =
        !replay_worker_failed_ && cvars::async_shader_compilation &&
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        (cvars::waw_ordered_replay == 1 ||
         (cvars::waw_ordered_replay == 2 && waw_reporting_ &&
          replay_compare_enabled_));

    // Resume the active query segment.
    if (GetZPDMode() != ZPDMode::kFake && zpd_active_segment_.logical_active) {
      OpenQuerySegment(false);
    }

    // Reset cached state of the command list.
    ff_viewport_update_needed_ = true;
    ff_scissor_update_needed_ = true;
    ff_blend_factor_update_needed_ = true;
    ff_stencil_ref_update_needed_ = true;
    current_guest_pipeline_ = nullptr;
    current_external_pipeline_ = nullptr;
    current_graphics_root_signature_ = nullptr;
    current_graphics_root_up_to_date_ = 0;
    if (bindless_resources_used_) {
      deferred_command_list_.SetDescriptorHeaps(view_bindless_heap_,
                                                sampler_bindless_heap_current_);
    } else {
      view_bindful_heap_current_ = nullptr;
      sampler_bindful_heap_current_ = nullptr;
    }
    primitive_topology_ = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;

    render_target_cache_->BeginSubmission();

    primitive_processor_->BeginSubmission();

    texture_cache_->BeginSubmission(GetCurrentSubmission());
  }

  if (is_opening_frame) {
    frame_open_ = true;
    const bool streaming =
        static_cast<uint32_t>(graphics_system_->title_session()) == 0x4156081C &&
        stream_draws_ && (cvars::waw_stream_uploads == 1 ||
            (cvars::waw_stream_uploads == 2 && waw_reporting_ &&
             replay_compare_enabled_));
    const bool safe = trace_state_ == TraceState::kDisabled &&
                      !trace_writer_.is_open() && !pix_capturing_ &&
                      !cvars::gpu_allow_invalid_upload_range;
    const auto policy = GeometryPolicy::Resolve(
        streaming, safe, resume_geometry_,
        cvars::waw_upload_comparison && cvars::waw_stream_uploads == 1);
    index_view_.Begin(streaming && policy.reuse && safe && resume_geometry_ &&
                      packed_triangles_ && cvars::waw_index_uploads);
    shared_memory_->BeginUploadSurvey(
        graphics_system_->title_session(), streaming && safe && waw_reporting_ &&
                                              cvars::waw_upload_survey);
    shared_memory_->BeginUploadComparison(
        graphics_system_->title_session(), policy.compare, policy.reuse);
    shared_memory_->BeginStreamUploadFrame(
        streaming,
        safe && (cvars::waw_geometry_uploads == 1 ||
                 (cvars::waw_geometry_uploads == 2 && waw_reporting_ &&
                  replay_compare_enabled_)),
        cvars::waw_geometry_footprints && !pix_capturing_,
        safe && cvars::waw_write_locality,
        safe && (cvars::waw_geometry_windows == 1 ||
                 (cvars::waw_geometry_windows == 2 && waw_reporting_ &&
                  replay_compare_enabled_)),
        safe ? cvars::waw_watch_ahead : 0u);

    // Swap all readback buffers for delayed sync (one frame behind)
    for (auto& pair : readback_buffers_) {
      pair.second.current_index = 1 - pair.second.current_index;
    }

    // Evict old readback buffers only when map gets too large to prevent
    // unbounded memory growth. Don't do this every frame as it's expensive.
    if (readback_buffers_.size() > kMaxReadbackBuffers) {
      for (auto it = readback_buffers_.begin();
           it != readback_buffers_.end();) {
        // Evict if not used recently
        if (frame_current_ > kReadbackBufferEvictionAgeFrames &&
            it->second.last_used_frame <
                frame_current_ - kReadbackBufferEvictionAgeFrames) {
          // Release both buffers
          if (it->second.buffers[0] != nullptr) {
            it->second.buffers[0]->Release();
          }
          if (it->second.buffers[1] != nullptr) {
            it->second.buffers[1]->Release();
          }
          it = readback_buffers_.erase(it);
        } else {
          ++it;
        }
      }
    }

    // Reset bindings that depend on the data stored in the pools.
    std::memset(current_float_constant_map_vertex_, 0,
                sizeof(current_float_constant_map_vertex_));
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
    cbuffer_binding_system_.up_to_date = false;
    cbuffer_binding_float_vertex_.up_to_date = false;
    cbuffer_binding_float_pixel_.up_to_date = false;
    cbuffer_binding_bool_loop_.up_to_date = false;
    cbuffer_binding_fetch_.up_to_date = false;
    current_shared_memory_binding_is_uav_.reset();
    if (bindless_resources_used_) {
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
    } else {
      draw_view_bindful_heap_index_ =
          ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
      draw_sampler_bindful_heap_index_ =
          ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
      bindful_textures_written_vertex_ = false;
      bindful_textures_written_pixel_ = false;
      bindful_samplers_written_vertex_ = false;
      bindful_samplers_written_pixel_ = false;
    }

    // Reclaim pool pages - no need to do this every small submission since some
    // may be reused.
    constant_buffer_pool_->Reclaim(frame_completed_);
    if (!bindless_resources_used_) {
      view_bindful_heap_pool_->Reclaim(frame_completed_);
      sampler_bindful_heap_pool_->Reclaim(frame_completed_);
    }

    //pix_capturing_ =
    //    pix_capture_requested_.exchange(false, std::memory_order_relaxed);
    //if (pix_capturing_) {
    //  IDXGraphicsAnalysis* graphics_analysis =
    //      GetD3D12Provider().GetGraphicsAnalysis();
    //  if (graphics_analysis != nullptr) {
    //    graphics_analysis->BeginCapture();
    //  }
    //}

    primitive_processor_->BeginFrame();

    texture_cache_->BeginFrame();
  }

  return true;
}

bool D3D12CommandProcessor::EndSubmission(bool is_swap) {
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();

  // Make sure there is a command allocator to write commands to.
  if (submission_open_ && !command_allocator_writable_first_) {
    ID3D12CommandAllocator* command_allocator;
    if (FAILED(provider.GetDevice()->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            IID_PPV_ARGS(&command_allocator)))) {
      XELOGE("Failed to create a command allocator");
      // Try to submit later. Completely dropping the submission is not
      // permitted because resources would be left in an undefined state.
      return false;
    }
    command_allocator_writable_first_ = new CommandAllocator;
    command_allocator_writable_first_->command_allocator = command_allocator;
    command_allocator_writable_first_->last_usage_submission = 0;
    command_allocator_writable_first_->next = nullptr;
    command_allocator_writable_last_ = command_allocator_writable_first_;
  }

  bool is_closing_frame = is_swap && frame_open_;

  if (is_closing_frame) {
    texture_cache_->EndFrame();

    primitive_processor_->EndFrame();
  }

  if (submission_open_) {
    assert_false(scratch_buffer_used_);

    // We can't close the command list with an active query - D3D12 requirement.
    // Close the active segment and emit ResolveQueryData before executing.
    if (GetZPDMode() != ZPDMode::kFake) {
      CloseQuerySegment();
      RecordZPDResolveBatch();
    }

    if (use_indirect_ && frame_open_) {
      deferred_command_list_.FinishIndirectTail(indirect_triangles_,
                                                 replay_published_);
    }
    pipeline_cache_->EndSubmission();

    // Submit barriers now because resources with the queued barriers may be
    // destroyed between frames.
    SubmitBarriers();

    // TODO(Triang3l): Error checking.

    ID3D12CommandQueue* direct_queue = provider.GetDirectQueue();

    // Submit the deferred command list.
    // Only one deferred command list must be executed in the same
    // ExecuteCommandLists - the boundaries of ExecuteCommandLists are a full
    // UAV and aliasing barrier, and subsystems of the emulator assume it
    // happens between Xenia submissions.
    ID3D12CommandAllocator* command_allocator =
        command_allocator_writable_first_->command_allocator;
    const auto start = waw_reporting_ ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point{};
    size_t offset = 0;
    if (replay_published_) {
      offset = replay_worker_->Drain();
      assert_true(offset == replay_published_);
      replay_published_ = 0;
    } else {
      command_allocator->Reset();
      command_list_->Reset(command_allocator, nullptr);
      replay_pipeline_ = nullptr;
    }
    const size_t end = deferred_command_list_.recorded_bytes();
    // Record the final partial span on this thread. Pipeline state carries
    // across all spans, including draws immediately after a boundary.
    deferred_command_list_.ExecuteRange(command_list_, command_list_1_,
                                       command_list_2_, offset, end,
                                       replay_pipeline_);
    command_list_->Close();
    if (waw_reporting_) {
      if (offset) ++replay_parallel_lists_;
      else ++replay_serial_lists_;
      replay_total_bytes_ += end;
      replay_parallel_bytes_ += offset;
      replay_finish_ms_ += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
    }
    ID3D12CommandList* execute_command_lists[] = {command_list_};
    const auto before_execute = waw_reporting_ ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point{};
    direct_queue->ExecuteCommandLists(1, execute_command_lists);
    if (waw_reporting_) {
      queue_execute_ms_ += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - before_execute).count();
    }
    command_allocator_writable_first_->last_usage_submission =
        GetCurrentSubmission();
    if (command_allocator_submitted_last_) {
      command_allocator_submitted_last_->next =
          command_allocator_writable_first_;
    } else {
      command_allocator_submitted_first_ = command_allocator_writable_first_;
    }
    command_allocator_submitted_last_ = command_allocator_writable_first_;
    command_allocator_writable_first_ = command_allocator_writable_first_->next;
    command_allocator_submitted_last_->next = nullptr;
    if (!command_allocator_writable_first_) {
      command_allocator_writable_last_ = nullptr;
    }
    completion_timeline_->SignalAndAdvance(direct_queue);

    joined_primary_ = false;
    submission_open_ = false;

    // Pump ZPD query process. This drains any resolves that became readable
    // from completed work and retires reports unblocked by those resolves.
    // Strict mode may block here before any guest visible progress continues.
    PumpQueryResolves();
    PumpPendingRetire();

    // Queue operations done directly (like UpdateTileMappings) will be awaited
    // alongside the last submission if needed.
    queue_operations_done_since_submission_signal_ = false;
  }

  if (is_closing_frame) {
    if (cvars::clear_memory_page_state) {
      shared_memory_->SetSystemPageBlocksValidWithGpuDataWritten();
    }
    // Close the capture after submitting.
    //if (pix_capturing_) {
    //  IDXGraphicsAnalysis* graphics_analysis = provider.GetGraphicsAnalysis();
    //  if (graphics_analysis != nullptr) {
    //    graphics_analysis->EndCapture();
    //  }
    //  pix_capturing_ = false;
    //}
    frame_open_ = false;
    // Submission already closed now, so minus 1.
    closed_frame_submissions_[(frame_current_++) % kQueueFrames] =
        GetCurrentSubmission() - 1;

    if (cache_clear_requested_ && AwaitAllQueueOperationsCompletion()) {
      cache_clear_requested_ = false;

      ClearCommandAllocatorCache();

      ui::d3d12::util::ReleaseAndNull(scratch_buffer_);
      scratch_buffer_size_ = 0;

      if (bindless_resources_used_) {
        texture_cache_bindless_sampler_map_.clear();
        for (const auto& sampler_bindless_heap_overflowed :
             sampler_bindless_heaps_overflowed_) {
          sampler_bindless_heap_overflowed.first->Release();
        }
        sampler_bindless_heaps_overflowed_.clear();
        sampler_bindless_heap_allocated_ = 0;
      } else {
        sampler_bindful_heap_pool_->ClearCache();
        view_bindful_heap_pool_->ClearCache();
      }
      constant_buffer_pool_->ClearCache();

      texture_cache_->ClearCache();

      // Not clearing the root signatures as they're referenced by pipelines,
      // which are not destroyed.

      primitive_processor_->ClearCache();

      render_target_cache_->ClearCache();

      shared_memory_->ClearCache();
    }
  }

  return true;
}

bool D3D12CommandProcessor::CanEndSubmissionImmediately() const {
  return !submission_open_ || !pipeline_cache_->IsCreatingPipelines();
}

void D3D12CommandProcessor::ClearCommandAllocatorCache() {
  while (command_allocator_submitted_first_) {
    auto next = command_allocator_submitted_first_->next;
    command_allocator_submitted_first_->command_allocator->Release();
    delete command_allocator_submitted_first_;
    command_allocator_submitted_first_ = next;
  }
  command_allocator_submitted_last_ = nullptr;
  while (command_allocator_writable_first_) {
    auto next = command_allocator_writable_first_->next;
    command_allocator_writable_first_->command_allocator->Release();
    delete command_allocator_writable_first_;
    command_allocator_writable_first_ = next;
  }
  command_allocator_writable_last_ = nullptr;
}

void D3D12CommandProcessor::UpdateFixedFunctionState(
    const draw_util::ViewportInfo& viewport_info,
    const draw_util::Scissor& scissor, bool primitive_polygonal,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    uint32_t bound_depth_and_color_render_target_bits) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  // Viewport.
  D3D12_VIEWPORT viewport;
  viewport.TopLeftX = float(viewport_info.xy_offset[0]);
  viewport.TopLeftY = float(viewport_info.xy_offset[1]);
  viewport.Width = float(viewport_info.xy_extent[0]);
  viewport.Height = float(viewport_info.xy_extent[1]);
  viewport.MinDepth = viewport_info.z_min;
  viewport.MaxDepth = viewport_info.z_max;
  SetViewport(viewport);

  // Scissor.
  D3D12_RECT scissor_rect;
  scissor_rect.left = LONG(scissor.offset[0]);
  scissor_rect.top = LONG(scissor.offset[1]);
  scissor_rect.right = LONG(scissor.offset[0] + scissor.extent[0]);
  scissor_rect.bottom = LONG(scissor.offset[1] + scissor.extent[1]);
  if (waw_reporting_) {
    waw_edges_.current.Clip(viewport.TopLeftX, viewport.Width, viewport.Height,
                            scissor_rect.left, scissor_rect.right);
  }
  SetScissorRect(scissor_rect);

  if (render_target_cache_->GetPath() ==
      RenderTargetCache::Path::kHostRenderTargets) {
    const RegisterFile& regs = *register_file_;

    // Blend factor.
    float blend_factor[] = {
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE),
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA),
    };
    if (!GetD3D12Provider().IsAlphaBlendFactorSupported()) {
      bool color_uses_constant_color = false;
      bool color_uses_constant_alpha = false;
      for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
        // Ignore unbound targets and targets that don't write RGB, since their
        // color blend factors don't affect the host output merger.
        if (!(bound_depth_and_color_render_target_bits &
              (uint32_t(1) << (1 + i))) ||
            !((normalized_color_mask >> (i * 4)) & 0b0111)) {
          continue;
        }
        auto blend_control = regs.Get<reg::RB_BLENDCONTROL>(
            reg::RB_BLENDCONTROL::rt_register_indices[i]);
        // Direct3D 12 ignores blend factors for MIN and MAX.
        if (blend_control.color_comb_fcn == xenos::BlendOp::kMin ||
            blend_control.color_comb_fcn == xenos::BlendOp::kMax) {
          continue;
        }
        const xenos::BlendFactor color_blend_factors[] = {
            blend_control.color_srcblend, blend_control.color_destblend};
        for (xenos::BlendFactor color_blend_factor : color_blend_factors) {
          switch (color_blend_factor) {
            case xenos::BlendFactor::kConstantColor:
            case xenos::BlendFactor::kOneMinusConstantColor:
              color_uses_constant_color = true;
              break;
            case xenos::BlendFactor::kConstantAlpha:
            case xenos::BlendFactor::kOneMinusConstantAlpha:
              color_uses_constant_alpha = true;
              break;
            default:
              break;
          }
        }
      }
      // Legacy D3D12 has only a four-component constant-color factor. If the
      // draw needs only the scalar constant-alpha factor, emulate it by
      // replicating A. Mixed constant-color and constant-alpha use can't be
      // represented exactly, so preserve the color factor in that case.
      if (color_uses_constant_alpha && !color_uses_constant_color) {
        blend_factor[0] = blend_factor[3];
        blend_factor[1] = blend_factor[3];
        blend_factor[2] = blend_factor[3];
      }
    }
    // std::memcmp instead of != so in case of NaN, every draw won't be
    // invalidating it.
    ff_blend_factor_update_needed_ |=
        std::memcmp(ff_blend_factor_, blend_factor, sizeof(float) * 4) != 0;
    if (ff_blend_factor_update_needed_) {
      std::memcpy(ff_blend_factor_, blend_factor, sizeof(float) * 4);
      deferred_command_list_.D3DOMSetBlendFactor(ff_blend_factor_);
      ff_blend_factor_update_needed_ = false;
    }

    // Stencil reference value. Per-face reference not supported by Direct3D 12,
    // choose the back face one only if drawing only back faces.
    Register stencil_ref_mask_reg;
    auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
    if (primitive_polygonal && normalized_depth_control.backface_enable &&
        pa_su_sc_mode_cntl.cull_front && !pa_su_sc_mode_cntl.cull_back) {
      stencil_ref_mask_reg = XE_GPU_REG_RB_STENCILREFMASK_BF;
    } else {
      stencil_ref_mask_reg = XE_GPU_REG_RB_STENCILREFMASK;
    }
    uint32_t stencil_ref =
        regs.Get<reg::RB_STENCILREFMASK>(stencil_ref_mask_reg).stencilref;
    ff_stencil_ref_update_needed_ |= ff_stencil_ref_ != stencil_ref;
    if (ff_stencil_ref_update_needed_) {
      ff_stencil_ref_ = stencil_ref;
      deferred_command_list_.D3DOMSetStencilRef(ff_stencil_ref_);
      ff_stencil_ref_update_needed_ = false;
    }
  }
}
template <bool primitive_polygonal, bool edram_rov_used>
XE_NOINLINE void D3D12CommandProcessor::UpdateSystemConstantValues_Impl(
    bool shared_memory_is_uav, uint32_t line_loop_closing_index,
    xenos::Endian index_endian, const draw_util::ViewportInfo& viewport_info,
    uint32_t used_texture_mask, reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset) {
  const RegisterFile& regs = *register_file_;
  auto pa_cl_clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  auto pa_cl_vte_cntl = regs.Get<reg::PA_CL_VTE_CNTL>();
  auto pa_su_sc_mode_cntl = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  auto rb_alpha_ref = regs.Get<float>(XE_GPU_REG_RB_ALPHA_REF);
  auto rb_colorcontrol = regs.Get<reg::RB_COLORCONTROL>();
  auto rb_depth_info = regs.Get<reg::RB_DEPTH_INFO>();
  auto rb_stencilrefmask = regs.Get<reg::RB_STENCILREFMASK>();
  auto rb_stencilrefmask_bf =
      regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
  auto rb_surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  auto sq_context_misc = regs.Get<reg::SQ_CONTEXT_MISC>();
  auto sq_program_cntl = regs.Get<reg::SQ_PROGRAM_CNTL>();
  auto vgt_draw_initiator = regs.Get<reg::VGT_DRAW_INITIATOR>();
  uint32_t vgt_indx_offset = regs.Get<reg::VGT_INDX_OFFSET>().indx_offset;
  uint32_t vgt_max_vtx_indx = regs.Get<reg::VGT_MAX_VTX_INDX>().max_indx;
  uint32_t vgt_min_vtx_indx = regs.Get<reg::VGT_MIN_VTX_INDX>().min_indx;

  // Resolution scale of this draw.
  // 1x1 with draw_resolution_scale_threshold (RTV only)
  uint32_t draw_resolution_scale_x = render_target_cache_->GetDrawScaleX();
  uint32_t draw_resolution_scale_y = render_target_cache_->GetDrawScaleY();

  // Get the color info register values for each render target. Also, for ROV,
  // exclude components that don't exist in the format from the write mask.
  // Don't exclude fully overlapping render targets, however - two render
  // targets with the same base address are used in the lighting pass of
  // 4D5307E6, for example, with the needed one picked with dynamic control
  // flow.
  reg::RB_COLOR_INFO color_infos[4];
  float rt_clamp[4][4];
  // Two UINT32_MAX if no components actually existing in the RT are written.
  uint32_t rt_keep_masks[4][2];
  for (uint32_t i = 0; i < 4; ++i) {
    auto color_info = regs.Get<reg::RB_COLOR_INFO>(
        reg::RB_COLOR_INFO::rt_register_indices[i]);
    color_infos[i] = color_info;
    if (edram_rov_used) {
      RenderTargetCache::GetPSIColorFormatInfo(
          color_info.color_format, (normalized_color_mask >> (i * 4)) & 0b1111,
          rt_clamp[i][0], rt_clamp[i][1], rt_clamp[i][2], rt_clamp[i][3],
          rt_keep_masks[i][0], rt_keep_masks[i][1]);
    }
  }

  // Disable depth and stencil if it aliases a color render target (for
  // instance, during the XBLA logo in 58410954, though depth writing is already
  // disabled there).
  bool depth_stencil_enabled = normalized_depth_control.stencil_enable ||
                               normalized_depth_control.z_enable;
  if (edram_rov_used && depth_stencil_enabled) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (rb_depth_info.depth_base == color_infos[i].color_base &&
          (rt_keep_masks[i][0] != UINT32_MAX ||
           rt_keep_masks[i][1] != UINT32_MAX)) {
        depth_stencil_enabled = false;
        break;
      }
    }
  }

  uint32_t dirty = 0u;
  ArchFloatMask dirty_float_mask = floatmask_zero;

  auto update_dirty_floatmask = [&dirty_float_mask](float x, float y) {
    dirty_float_mask =
        ArchORFloatMask(dirty_float_mask, ArchCmpneqFloatMask(x, y));
  };
  /*
        chrispy: instead of (cmp x, y; setnz lobyte; or mask, lobyte;
        we can do (xor z, x, y; or mask, z)
        this ought to have much better throughput on all processors
  */
  auto update_dirty_uint32_cmp = [&dirty](uint32_t x, uint32_t y) {
    dirty |= (x ^ y);
  };

  // Flags.
  uint32_t flags = 0;
  // Whether shared memory is an SRV or a UAV. Because a resource can't be in a
  // read-write (UAV) and a read-only (SRV, IBV) state at once, if any shader in
  // the pipeline uses memexport, the shared memory buffer must be a UAV.
  if (shared_memory_is_uav) {
    flags |= DxbcShaderTranslator::kSysFlag_SharedMemoryIsUAV;
  }
  // W0 division control.
  // http://www.x.org/docs/AMD/old/evergreen_3D_registers_v2.pdf
  // 8: VTX_XY_FMT = true: the incoming XY have already been multiplied by 1/W0.
  //               = false: multiply the X, Y coordinates by 1/W0.
  // 9: VTX_Z_FMT = true: the incoming Z has already been multiplied by 1/W0.
  //              = false: multiply the Z coordinate by 1/W0.
  // 10: VTX_W0_FMT = true: the incoming W0 is not 1/W0. Perform the reciprocal
  //                        to get 1/W0.
  if (pa_cl_vte_cntl.vtx_xy_fmt) {
    flags |= DxbcShaderTranslator::kSysFlag_XYDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_z_fmt) {
    flags |= DxbcShaderTranslator::kSysFlag_ZDividedByW;
  }
  if (pa_cl_vte_cntl.vtx_w0_fmt) {
    flags |= DxbcShaderTranslator::kSysFlag_WNotReciprocal;
  }
  // Whether the primitive is polygonal and SV_IsFrontFace matters.
  if constexpr (primitive_polygonal) {
    flags |= DxbcShaderTranslator::kSysFlag_PrimitivePolygonal;
  }
  // Primitive type.
  if (draw_util::IsPrimitiveLine(regs)) {
    flags |= DxbcShaderTranslator::kSysFlag_PrimitiveLine;
  }
  // Depth format.
  if (rb_depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8) {
    flags |= DxbcShaderTranslator::kSysFlag_DepthFloat24;
  }
  // Alpha test.
  xenos::CompareFunction alpha_test_function =
      rb_colorcontrol.alpha_test_enable ? rb_colorcontrol.alpha_func
                                        : xenos::CompareFunction::kAlways;
  flags |= uint32_t(alpha_test_function)
           << DxbcShaderTranslator::kSysFlag_AlphaPassIfLess_Shift;
  // Gamma writing.
  if (!(edram_rov_used ||
        render_target_cache_->gamma_render_target_as_unorm16())) {
    for (uint32_t i = 0; i < 4; ++i) {
      if (color_infos[i].color_format ==
          xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        flags |= DxbcShaderTranslator::kSysFlag_ConvertColor0ToGamma << i;
      }
    }
  }
  if constexpr (edram_rov_used) {
    if (depth_stencil_enabled) {
      flags |= DxbcShaderTranslator::kSysFlag_ROVDepthStencil;
      if (normalized_depth_control.z_enable) {
        flags |= uint32_t(normalized_depth_control.zfunc)
                 << DxbcShaderTranslator::kSysFlag_ROVDepthPassIfLess_Shift;
        if (normalized_depth_control.z_write_enable) {
          flags |= DxbcShaderTranslator::kSysFlag_ROVDepthWrite;
        }
      } else {
        // In case stencil is used without depth testing - always pass, and
        // don't modify the stored depth.
        flags |= DxbcShaderTranslator::kSysFlag_ROVDepthPassIfLess |
                 DxbcShaderTranslator::kSysFlag_ROVDepthPassIfEqual |
                 DxbcShaderTranslator::kSysFlag_ROVDepthPassIfGreater;
      }
      if (normalized_depth_control.stencil_enable) {
        flags |= DxbcShaderTranslator::kSysFlag_ROVStencilTest;
      }
      // Hint - if not applicable to the shader, will not have effect.
      if (alpha_test_function == xenos::CompareFunction::kAlways &&
          !rb_colorcontrol.alpha_to_mask_enable) {
        flags |= DxbcShaderTranslator::kSysFlag_ROVDepthStencilEarlyWrite;
      }
    }
  }
  update_dirty_uint32_cmp(system_constants_.flags, flags);
  system_constants_.flags = flags;

  // Tessellation factor range, plus 1.0 according to the images in
  // https://www.slideshare.net/blackdevilvikas/next-generation-graphics-programming-on-xbox-360
  auto tessellation_factor_min =
      regs.Get<float>(XE_GPU_REG_VGT_HOS_MIN_TESS_LEVEL) + 1.0f;
  auto tessellation_factor_max =
      regs.Get<float>(XE_GPU_REG_VGT_HOS_MAX_TESS_LEVEL) + 1.0f;

  update_dirty_floatmask(system_constants_.tessellation_factor_range_min,
                         tessellation_factor_min);

  system_constants_.tessellation_factor_range_min = tessellation_factor_min;
  update_dirty_floatmask(system_constants_.tessellation_factor_range_max,
                         tessellation_factor_max);
  system_constants_.tessellation_factor_range_max = tessellation_factor_max;

  // Line loop closing index (or 0 when drawing other primitives or using an
  // index buffer).

  update_dirty_uint32_cmp(system_constants_.line_loop_closing_index,
                          line_loop_closing_index);
  system_constants_.line_loop_closing_index = line_loop_closing_index;

  // Index or tessellation edge factor buffer endianness.
  update_dirty_uint32_cmp(
      static_cast<uint32_t>(system_constants_.vertex_index_endian),
      static_cast<uint32_t>(index_endian));
  system_constants_.vertex_index_endian = index_endian;

  // Vertex index offset.

  update_dirty_uint32_cmp(system_constants_.vertex_index_offset,
                          vgt_indx_offset);
  system_constants_.vertex_index_offset = vgt_indx_offset;

  // Vertex index range.

  update_dirty_uint32_cmp(system_constants_.vertex_index_min, vgt_min_vtx_indx);
  update_dirty_uint32_cmp(system_constants_.vertex_index_max, vgt_max_vtx_indx);

  system_constants_.vertex_index_min = vgt_min_vtx_indx;
  system_constants_.vertex_index_max = vgt_max_vtx_indx;

  // User clip planes (UCP_ENA_#), when not CLIP_DISABLE.
  // The shader knows only the total count - tightly packing the user clip
  // planes that are actually used.
  if (!pa_cl_clip_cntl.clip_disable) {
    float* user_clip_plane_write_ptr = system_constants_.user_clip_planes[0];
    uint32_t user_clip_planes_remaining = pa_cl_clip_cntl.ucp_ena;
    uint32_t user_clip_plane_index;
    while (xe::bit_scan_forward(user_clip_planes_remaining,
                                &user_clip_plane_index)) {
      user_clip_planes_remaining =
          xe::clear_lowest_bit(user_clip_planes_remaining);
      const void* user_clip_plane_regs =
          &regs[XE_GPU_REG_PA_CL_UCP_0_X + user_clip_plane_index * 4];
      if (std::memcmp(user_clip_plane_write_ptr, user_clip_plane_regs,
                      4 * sizeof(float))) {
        dirty = true;
        std::memcpy(user_clip_plane_write_ptr, user_clip_plane_regs,
                    4 * sizeof(float));
      }
      user_clip_plane_write_ptr += 4;
    }
  }

  // Conversion to Direct3D 12 normalized device coordinates.
  for (uint32_t i = 0; i < 3; ++i) {
    update_dirty_floatmask(system_constants_.ndc_scale[i],
                           viewport_info.ndc_scale[i]);

    update_dirty_floatmask(system_constants_.ndc_offset[i],
                           viewport_info.ndc_offset[i]);

    system_constants_.ndc_scale[i] = viewport_info.ndc_scale[i];
    system_constants_.ndc_offset[i] = viewport_info.ndc_offset[i];
  }

  // Point size.
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<reg::PA_SU_POINT_MINMAX>();
    auto pa_su_point_size = regs.Get<reg::PA_SU_POINT_SIZE>();
    float point_vertex_diameter_min =
        float(pa_su_point_minmax.min_size) * (2.0f / 16.0f);
    float point_vertex_diameter_max =
        float(pa_su_point_minmax.max_size) * (2.0f / 16.0f);
    float point_constant_diameter_x =
        float(pa_su_point_size.width) * (2.0f / 16.0f);
    float point_constant_diameter_y =
        float(pa_su_point_size.height) * (2.0f / 16.0f);

    update_dirty_floatmask(system_constants_.point_vertex_diameter_min,
                           point_vertex_diameter_min);

    update_dirty_floatmask(system_constants_.point_vertex_diameter_max,
                           point_vertex_diameter_max);

    update_dirty_floatmask(system_constants_.point_constant_diameter[0],
                           point_constant_diameter_x);
    update_dirty_floatmask(system_constants_.point_constant_diameter[1],
                           point_constant_diameter_y);

    system_constants_.point_vertex_diameter_min = point_vertex_diameter_min;
    system_constants_.point_vertex_diameter_max = point_vertex_diameter_max;
    system_constants_.point_constant_diameter[0] = point_constant_diameter_x;
    system_constants_.point_constant_diameter[1] = point_constant_diameter_y;
    // 2 because 1 in the NDC is half of the viewport's axis, 0.5 for diameter
    // to radius conversion to avoid multiplying the per-vertex diameter by an
    // additional constant in the shader.
    float point_screen_diameter_to_ndc_radius_x =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_x)) /
        std::max(viewport_info.xy_extent[0], uint32_t(1));
    float point_screen_diameter_to_ndc_radius_y =
        (/* 0.5f * 2.0f * */ float(draw_resolution_scale_y)) /
        std::max(viewport_info.xy_extent[1], uint32_t(1));

    update_dirty_floatmask(
        system_constants_.point_screen_diameter_to_ndc_radius[0],
        point_screen_diameter_to_ndc_radius_x);

    update_dirty_floatmask(
        system_constants_.point_screen_diameter_to_ndc_radius[1],
        point_screen_diameter_to_ndc_radius_y);

    system_constants_.point_screen_diameter_to_ndc_radius[0] =
        point_screen_diameter_to_ndc_radius_x;
    system_constants_.point_screen_diameter_to_ndc_radius[1] =
        point_screen_diameter_to_ndc_radius_y;
  }

  // Texture signedness / gamma.
  uint32_t textures_resolution_scaled = 0;
  uint32_t textures_remaining = used_texture_mask;
  uint32_t texture_index;
  while (xe::bit_scan_forward(textures_remaining, &texture_index)) {
    textures_remaining = xe::clear_lowest_bit(textures_remaining);
    uint32_t& texture_signs_uint =
        system_constants_.texture_swizzled_signs[texture_index >> 2];
    uint32_t texture_signs_shift = (texture_index & 3) * 8;
    uint8_t texture_signs =
        texture_cache_->GetActiveTextureSwizzledSigns(texture_index);
    uint32_t texture_signs_shifted = uint32_t(texture_signs)
                                     << texture_signs_shift;
    uint32_t texture_signs_mask = uint32_t(0b11111111) << texture_signs_shift;

    update_dirty_uint32_cmp((texture_signs_uint & texture_signs_mask),
                            texture_signs_shifted);

    texture_signs_uint =
        (texture_signs_uint & ~texture_signs_mask) | texture_signs_shifted;
    // cache misses here, we're accessing the texture bindings out of order
    uint32_t texture_integer_scale_bits =
        texture_cache_->GetActiveIntegerScaleBits(texture_index);
    update_dirty_uint32_cmp(
        system_constants_.texture_integer_scale_bits[texture_index],
        texture_integer_scale_bits);
    system_constants_.texture_integer_scale_bits[texture_index] =
        texture_integer_scale_bits;
    textures_resolution_scaled |=
        uint32_t(texture_cache_->IsActiveTextureResolutionScaled(texture_index))
        << texture_index;
  }

  update_dirty_uint32_cmp(system_constants_.textures_resolution_scaled,
                          textures_resolution_scaled);
  system_constants_.textures_resolution_scaled = textures_resolution_scaled;

  // Log2 of sample count, for alpha to mask and with ROV, for EDRAM address
  // calculation with MSAA.
  uint32_t sample_count_log2_x =
      rb_surface_info.msaa_samples >= xenos::MsaaSamples::k4X ? 1 : 0;
  uint32_t sample_count_log2_y =
      rb_surface_info.msaa_samples >= xenos::MsaaSamples::k2X ? 1 : 0;

  update_dirty_uint32_cmp(system_constants_.sample_count_log2[0],
                          sample_count_log2_x);
  update_dirty_uint32_cmp(system_constants_.sample_count_log2[1],
                          sample_count_log2_y);
  system_constants_.sample_count_log2[0] = sample_count_log2_x;
  system_constants_.sample_count_log2[1] = sample_count_log2_y;

  // Alpha test and alpha to coverage.
  update_dirty_floatmask(system_constants_.alpha_test_reference, rb_alpha_ref);
  system_constants_.alpha_test_reference = rb_alpha_ref;
  uint32_t alpha_to_mask = rb_colorcontrol.alpha_to_mask_enable
                               ? (rb_colorcontrol.value >> 24) | (1 << 8)
                               : 0;

  update_dirty_uint32_cmp(system_constants_.alpha_to_mask, alpha_to_mask);
  system_constants_.alpha_to_mask = alpha_to_mask;

  uint32_t edram_tile_dwords_scaled =
      xenos::kEdramTileWidthSamples * xenos::kEdramTileHeightSamples *
      (draw_resolution_scale_x * draw_resolution_scale_y);

  // EDRAM pitch for ROV writing.
  if constexpr (edram_rov_used) {
    // Align, then multiply by 32bpp tile size in dwords.
    uint32_t edram_32bpp_tile_pitch_dwords_scaled =
        ((rb_surface_info.surface_pitch *
          (rb_surface_info.msaa_samples >= xenos::MsaaSamples::k4X ? 2 : 1)) +
         (xenos::kEdramTileWidthSamples - 1)) /
        xenos::kEdramTileWidthSamples * edram_tile_dwords_scaled;
    update_dirty_uint32_cmp(
        system_constants_.edram_32bpp_tile_pitch_dwords_scaled,
        edram_32bpp_tile_pitch_dwords_scaled);
    system_constants_.edram_32bpp_tile_pitch_dwords_scaled =
        edram_32bpp_tile_pitch_dwords_scaled;
  }

#if XE_ARCH_AMD64 == 1
  __m128i rt_clamp_dirty = _mm_set1_epi8((char)0xff);
#endif
  // Color exponent bias and ROV render target writing.
  for (uint32_t i = 0; i < 4; ++i) {
    reg::RB_COLOR_INFO color_info = color_infos[i];
    // Exponent bias is in bits 20:25 of RB_COLOR_INFO.
    int32_t color_exp_bias = color_info.color_exp_bias;
    if (color_info.color_format == xenos::ColorRenderTargetFormat::k_16_16 ||
        color_info.color_format ==
            xenos::ColorRenderTargetFormat::k_16_16_16_16) {
      if (render_target_cache_->GetPath() ==
              RenderTargetCache::Path::kHostRenderTargets &&
          !render_target_cache_->IsFixed16TruncatedToMinus1To1()) {
        // Remap from -32...32 to -1...1 by dividing the output values by 32,
        // losing blending correctness, but getting the full range.
        color_exp_bias -= 5;
      }
    }
    auto color_exp_bias_scale = xe::memory::Reinterpret<float>(
        int32_t(0x3F800000 + (color_exp_bias << 23)));

    update_dirty_floatmask(system_constants_.color_exp_bias[i],
                           color_exp_bias_scale);

    system_constants_.color_exp_bias[i] = color_exp_bias_scale;
    if constexpr (edram_rov_used) {
      update_dirty_uint32_cmp(system_constants_.edram_rt_keep_mask[i][0],
                              rt_keep_masks[i][0]);

      system_constants_.edram_rt_keep_mask[i][0] = rt_keep_masks[i][0];

      update_dirty_uint32_cmp(system_constants_.edram_rt_keep_mask[i][1],
                              rt_keep_masks[i][1]);

      system_constants_.edram_rt_keep_mask[i][1] = rt_keep_masks[i][1];
      if (rt_keep_masks[i][0] != UINT32_MAX ||
          rt_keep_masks[i][1] != UINT32_MAX) {
        uint32_t rt_base_dwords_scaled =
            color_info.color_base * edram_tile_dwords_scaled;
        update_dirty_uint32_cmp(
            system_constants_.edram_rt_base_dwords_scaled[i],
            rt_base_dwords_scaled);
        system_constants_.edram_rt_base_dwords_scaled[i] =
            rt_base_dwords_scaled;
        uint32_t format_flags =
            RenderTargetCache::AddPSIColorFormatFlags(color_info.color_format);
        update_dirty_uint32_cmp(system_constants_.edram_rt_format_flags[i],
                                format_flags);
        system_constants_.edram_rt_format_flags[i] = format_flags;
        // Can't do float comparisons here because NaNs would result in always
        // setting the dirty flag.

#if XE_ARCH_AMD64 == 1

        __m128i edram_rt_clamp_loaded = _mm_loadu_si128(
            (const __m128i*)&system_constants_.edram_rt_clamp[i]);
        __m128i rt_clamp_loaded = _mm_loadu_si128((const __m128i*)&rt_clamp[i]);

        rt_clamp_dirty = _mm_and_si128(
            rt_clamp_dirty,
            _mm_cmpeq_epi8(edram_rt_clamp_loaded, rt_clamp_loaded));
        _mm_storeu_si128((__m128i*)&system_constants_.edram_rt_clamp[i],
                         rt_clamp_loaded);
#else
        dirty |= std::memcmp(system_constants_.edram_rt_clamp[i], rt_clamp[i],
                             4 * sizeof(float)) != 0;
        std::memcpy(system_constants_.edram_rt_clamp[i], rt_clamp[i],
                    4 * sizeof(float));

#endif
        uint32_t blend_factors_ops =
            regs[reg::RB_BLENDCONTROL::rt_register_indices[i]] & 0x1FFF1FFF;

        update_dirty_uint32_cmp(system_constants_.edram_rt_blend_factors_ops[i],
                                blend_factors_ops);

        system_constants_.edram_rt_blend_factors_ops[i] = blend_factors_ops;
      }
    }
  }
#if XE_ARCH_AMD64 == 1
  if constexpr (edram_rov_used) {
    update_dirty_uint32_cmp(
        static_cast<uint32_t>(_mm_movemask_epi8(rt_clamp_dirty)), 0xFFFFU);
  }

#endif
  if constexpr (!edram_rov_used) {
    if (host_depth_polygon_offset) {
      draw_util::HostDepthPolygonOffset polygon_offset =
          *host_depth_polygon_offset;
      float scale_factor =
          float(std::max(draw_resolution_scale_x, draw_resolution_scale_y));
      polygon_offset.front_scale *= scale_factor;
      polygon_offset.back_scale *= scale_factor;
      update_dirty_floatmask(system_constants_.edram_poly_offset_front_scale,
                             polygon_offset.front_scale);
      system_constants_.edram_poly_offset_front_scale =
          polygon_offset.front_scale;
      update_dirty_floatmask(system_constants_.edram_poly_offset_front_offset,
                             polygon_offset.front_offset);
      system_constants_.edram_poly_offset_front_offset =
          polygon_offset.front_offset;
      update_dirty_floatmask(system_constants_.edram_poly_offset_back_scale,
                             polygon_offset.back_scale);
      system_constants_.edram_poly_offset_back_scale =
          polygon_offset.back_scale;
      update_dirty_floatmask(system_constants_.edram_poly_offset_back_offset,
                             polygon_offset.back_offset);
      system_constants_.edram_poly_offset_back_offset =
          polygon_offset.back_offset;
    }
  }
  if constexpr (edram_rov_used) {
    uint32_t depth_base_dwords_scaled =
        rb_depth_info.depth_base * edram_tile_dwords_scaled;
    update_dirty_uint32_cmp(system_constants_.edram_depth_base_dwords_scaled,
                            depth_base_dwords_scaled);

    system_constants_.edram_depth_base_dwords_scaled = depth_base_dwords_scaled;

    uint32_t zpd_rov_counter_index = UINT32_MAX;
    if (zpd_active_query_is_rov_ && zpd_active_query_index_ != UINT32_MAX &&
        zpd_host_query_pool_->rov_initialized()) {
      zpd_rov_counter_index = zpd_active_query_index_;
    }
    update_dirty_uint32_cmp(system_constants_.zpd_rov_counter_index,
                            zpd_rov_counter_index);
    system_constants_.zpd_rov_counter_index = zpd_rov_counter_index;

    // For non-polygons, front polygon offset is used, and it's enabled if
    // POLY_OFFSET_PARA_ENABLED is set, for polygons, separate front and back
    // are used.
    float poly_offset_front_scale = 0.0f, poly_offset_front_offset = 0.0f;
    float poly_offset_back_scale = 0.0f, poly_offset_back_offset = 0.0f;
    if (primitive_polygonal) {
      if (pa_su_sc_mode_cntl.poly_offset_front_enable) {
        poly_offset_front_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
      }
      if (pa_su_sc_mode_cntl.poly_offset_back_enable) {
        poly_offset_back_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_SCALE);
        poly_offset_back_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_BACK_OFFSET);
      }
    } else {
      if (pa_su_sc_mode_cntl.poly_offset_para_enable) {
        poly_offset_front_scale =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_SCALE);
        poly_offset_front_offset =
            regs.Get<float>(XE_GPU_REG_PA_SU_POLY_OFFSET_FRONT_OFFSET);
        poly_offset_back_scale = poly_offset_front_scale;
        poly_offset_back_offset = poly_offset_front_offset;
      }
    }
    // With non-square resolution scaling, make sure the worst-case impact is
    // reverted (slope only along the scaled axis), thus max. More bias is
    // better than less bias, because less bias means Z fighting with the
    // background is more likely.
    float poly_offset_scale_factor =
        xenos::kPolygonOffsetScaleSubpixelUnit *
        std::max(draw_resolution_scale_x, draw_resolution_scale_y);
    poly_offset_front_scale *= poly_offset_scale_factor;
    poly_offset_back_scale *= poly_offset_scale_factor;
    update_dirty_floatmask(system_constants_.edram_poly_offset_front_scale,
                           poly_offset_front_scale);

    system_constants_.edram_poly_offset_front_scale = poly_offset_front_scale;

    update_dirty_floatmask(system_constants_.edram_poly_offset_front_offset,
                           poly_offset_front_offset);

    system_constants_.edram_poly_offset_front_offset = poly_offset_front_offset;
    update_dirty_floatmask(system_constants_.edram_poly_offset_back_scale,
                           poly_offset_back_scale);
    system_constants_.edram_poly_offset_back_scale = poly_offset_back_scale;
    update_dirty_floatmask(system_constants_.edram_poly_offset_back_offset,
                           poly_offset_back_offset);
    system_constants_.edram_poly_offset_back_offset = poly_offset_back_offset;

    if (depth_stencil_enabled && normalized_depth_control.stencil_enable) {
      update_dirty_uint32_cmp(system_constants_.edram_stencil_front_reference,
                              rb_stencilrefmask.stencilref);

      system_constants_.edram_stencil_front_reference =
          rb_stencilrefmask.stencilref;
      update_dirty_uint32_cmp(system_constants_.edram_stencil_front_read_mask,
                              rb_stencilrefmask.stencilmask);
      system_constants_.edram_stencil_front_read_mask =
          rb_stencilrefmask.stencilmask;
      update_dirty_uint32_cmp(system_constants_.edram_stencil_front_write_mask,
                              rb_stencilrefmask.stencilwritemask);
      system_constants_.edram_stencil_front_write_mask =
          rb_stencilrefmask.stencilwritemask;
      uint32_t stencil_func_ops =
          (normalized_depth_control.value >> 8) & ((1 << 12) - 1);
      update_dirty_uint32_cmp(system_constants_.edram_stencil_front_func_ops,
                              stencil_func_ops);
      system_constants_.edram_stencil_front_func_ops = stencil_func_ops;

      if (primitive_polygonal && normalized_depth_control.backface_enable) {
        update_dirty_uint32_cmp(system_constants_.edram_stencil_back_reference,
                                rb_stencilrefmask_bf.stencilref);
        system_constants_.edram_stencil_back_reference =
            rb_stencilrefmask_bf.stencilref;
        update_dirty_uint32_cmp(system_constants_.edram_stencil_back_read_mask,
                                rb_stencilrefmask_bf.stencilmask);
        system_constants_.edram_stencil_back_read_mask =
            rb_stencilrefmask_bf.stencilmask;
        update_dirty_uint32_cmp(system_constants_.edram_stencil_back_write_mask,
                                rb_stencilrefmask_bf.stencilwritemask);
        system_constants_.edram_stencil_back_write_mask =
            rb_stencilrefmask_bf.stencilwritemask;
        uint32_t stencil_func_ops_bf =
            (normalized_depth_control.value >> 20) & ((1 << 12) - 1);
        update_dirty_uint32_cmp(system_constants_.edram_stencil_back_func_ops,
                                stencil_func_ops_bf);
        system_constants_.edram_stencil_back_func_ops = stencil_func_ops_bf;
      } else {
        dirty |= std::memcmp(system_constants_.edram_stencil_back,
                             system_constants_.edram_stencil_front,
                             4 * sizeof(uint32_t)) != 0;
        std::memcpy(system_constants_.edram_stencil_back,
                    system_constants_.edram_stencil_front,
                    4 * sizeof(uint32_t));
      }
    }
    update_dirty_floatmask(system_constants_.edram_blend_constant[0],
                           regs.Get<float>(XE_GPU_REG_RB_BLEND_RED));

    system_constants_.edram_blend_constant[0] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_RED);

    update_dirty_floatmask(system_constants_.edram_blend_constant[1],
                           regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN));

    system_constants_.edram_blend_constant[1] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_GREEN);
    update_dirty_floatmask(system_constants_.edram_blend_constant[2],
                           regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE));

    system_constants_.edram_blend_constant[2] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_BLUE);
    update_dirty_floatmask(system_constants_.edram_blend_constant[3],
                           regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA));

    system_constants_.edram_blend_constant[3] =
        regs.Get<float>(XE_GPU_REG_RB_BLEND_ALPHA);
  }
  dirty |= ArchFloatMaskSignbit(dirty_float_mask);

  cbuffer_binding_system_.up_to_date &= !dirty;
}

void D3D12CommandProcessor::UpdateSystemConstantValues(
    bool shared_memory_is_uav, bool primitive_polygonal,
    uint32_t line_loop_closing_index, xenos::Endian index_endian,
    const draw_util::ViewportInfo& viewport_info, uint32_t used_texture_mask,
    reg::RB_DEPTHCONTROL normalized_depth_control,
    uint32_t normalized_color_mask,
    const draw_util::HostDepthPolygonOffset* host_depth_polygon_offset) {
  bool edram_rov_used = render_target_cache_->GetPath() ==
                        RenderTargetCache::Path::kPixelShaderInterlock;

  if (!edram_rov_used) {
    if (primitive_polygonal) {
      UpdateSystemConstantValues_Impl<true, false>(
          shared_memory_is_uav, line_loop_closing_index, index_endian,
          viewport_info, used_texture_mask, normalized_depth_control,
          normalized_color_mask, host_depth_polygon_offset);
    } else {
      UpdateSystemConstantValues_Impl<false, false>(
          shared_memory_is_uav, line_loop_closing_index, index_endian,
          viewport_info, used_texture_mask, normalized_depth_control,
          normalized_color_mask, host_depth_polygon_offset);
    }
  } else {
    if (primitive_polygonal) {
      UpdateSystemConstantValues_Impl<true, true>(
          shared_memory_is_uav, line_loop_closing_index, index_endian,
          viewport_info, used_texture_mask, normalized_depth_control,
          normalized_color_mask, nullptr);
    } else {
      UpdateSystemConstantValues_Impl<false, true>(
          shared_memory_is_uav, line_loop_closing_index, index_endian,
          viewport_info, used_texture_mask, normalized_depth_control,
          normalized_color_mask, nullptr);
    }
  }
}

void D3D12CommandProcessor::BindRootConstants(
    uint32_t root_parameter_fetch_constants,
    uint32_t root_parameter_float_constants_vertex,
    uint32_t root_parameter_float_constants_pixel,
    uint32_t root_parameter_system_constants,
    uint32_t root_parameter_bool_loop_constants) {
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_fetch_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_fetch_constants, cbuffer_binding_fetch_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_fetch_constants;
  }
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_float_constants_vertex))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_float_constants_vertex,
        cbuffer_binding_float_vertex_.address);
    current_graphics_root_up_to_date_ |=
        1u << root_parameter_float_constants_vertex;
  }
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_float_constants_pixel))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_float_constants_pixel,
        cbuffer_binding_float_pixel_.address);
    current_graphics_root_up_to_date_ |=
        1u << root_parameter_float_constants_pixel;
  }
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_system_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_system_constants, cbuffer_binding_system_.address);
    current_graphics_root_up_to_date_ |= 1u << root_parameter_system_constants;
  }
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_bool_loop_constants))) {
    deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
        root_parameter_bool_loop_constants, cbuffer_binding_bool_loop_.address);
    current_graphics_root_up_to_date_ |= 1u
                                         << root_parameter_bool_loop_constants;
  }
}

bool D3D12CommandProcessor::UpdateBindings(const D3D12Shader* vertex_shader,
                                           const D3D12Shader* pixel_shader,
                                           ID3D12RootSignature* root_signature,
                                           bool shared_memory_is_uav,
                                           bool same_inputs) {
  const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
  ID3D12Device* device = provider.GetDevice();
  const RegisterFile& regs = *register_file_;

#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES

  // Set the new root signature.
  if (current_graphics_root_signature_ != root_signature) {
    current_graphics_root_signature_ = root_signature;
    if (!bindless_resources_used_) {
      GetRootBindfulExtraParameterIndices(
          vertex_shader, pixel_shader, current_graphics_root_bindful_extras_);
    }
    // Changing the root signature invalidates all bindings.
    current_graphics_root_up_to_date_ = 0;
    deferred_command_list_.D3DSetGraphicsRootSignature(root_signature);
  }

  // Select the root parameter indices depending on the used binding model.
  uint32_t root_parameter_fetch_constants =
      bindless_resources_used_ ? kRootParameter_Bindless_FetchConstants
                               : kRootParameter_Bindful_FetchConstants;
  uint32_t root_parameter_float_constants_vertex =
      bindless_resources_used_ ? kRootParameter_Bindless_FloatConstantsVertex
                               : kRootParameter_Bindful_FloatConstantsVertex;
  uint32_t root_parameter_float_constants_pixel =
      bindless_resources_used_ ? kRootParameter_Bindless_FloatConstantsPixel
                               : kRootParameter_Bindful_FloatConstantsPixel;
  uint32_t root_parameter_system_constants =
      bindless_resources_used_ ? kRootParameter_Bindless_SystemConstants
                               : kRootParameter_Bindful_SystemConstants;
  uint32_t root_parameter_bool_loop_constants =
      bindless_resources_used_ ? kRootParameter_Bindless_BoolLoopConstants
                               : kRootParameter_Bindful_BoolLoopConstants;
  uint32_t root_parameter_shared_memory_and_bindful_edram =
      bindless_resources_used_ ? kRootParameter_Bindless_SharedMemory
                               : kRootParameter_Bindful_SharedMemoryAndEdram;

  //
  // Update root constant buffers that are common for bindful and bindless.
  //

  // These are the constant base addresses/ranges for shaders.
  // We have these hardcoded right now cause nothing seems to differ on the Xbox
  // 360 (however, OpenGL ES on Adreno 200 on Android has different ranges).
  assert_true(regs[XE_GPU_REG_SQ_VS_CONST] == 0x000FF000 ||
              regs[XE_GPU_REG_SQ_VS_CONST] == 0x00000000);
  assert_true(regs[XE_GPU_REG_SQ_PS_CONST] == 0x000FF100 ||
              regs[XE_GPU_REG_SQ_PS_CONST] == 0x00000000);
  // Check if the float constant layout is still the same and get the counts.
  const Shader::ConstantRegisterMap& float_constant_map_vertex =
      vertex_shader->constant_register_map();
  uint32_t float_constant_count_vertex = float_constant_map_vertex.float_count;
  for (uint32_t i = 0; i < 4; ++i) {
    if (current_float_constant_map_vertex_[i] !=
        float_constant_map_vertex.float_bitmap[i]) {
      current_float_constant_map_vertex_[i] =
          float_constant_map_vertex.float_bitmap[i];
      // If no float constants at all, we can reuse any buffer for them, so not
      // invalidating.
      if (float_constant_count_vertex) {
        cbuffer_binding_float_vertex_.up_to_date = false;
      }
    }
  }
  uint32_t float_constant_count_pixel = 0;
  if (pixel_shader != nullptr) {
    const Shader::ConstantRegisterMap& float_constant_map_pixel =
        pixel_shader->constant_register_map();
    float_constant_count_pixel = float_constant_map_pixel.float_count;
    for (uint32_t i = 0; i < 4; ++i) {
      if (current_float_constant_map_pixel_[i] !=
          float_constant_map_pixel.float_bitmap[i]) {
        current_float_constant_map_pixel_[i] =
            float_constant_map_pixel.float_bitmap[i];
        if (float_constant_count_pixel) {
          cbuffer_binding_float_pixel_.up_to_date = false;
        }
      }
    }
  } else {
    std::memset(current_float_constant_map_pixel_, 0,
                sizeof(current_float_constant_map_pixel_));
  }

  // Write the constant buffer data.
  if (!cbuffer_binding_system_.up_to_date) {
    uint8_t* system_constants = constant_buffer_pool_->Request(
        frame_current_, sizeof(system_constants_),
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_system_.address);
    if (system_constants == nullptr) {
      return false;
    }
    std::memcpy(system_constants, &system_constants_,
                sizeof(system_constants_));
    cbuffer_binding_system_.up_to_date = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_system_constants);
  }
  if (!cbuffer_binding_float_vertex_.up_to_date) {
    // Even if the shader doesn't need any float constants, a valid binding must
    // still be provided, so if the first draw in the frame with the current
    // root signature doesn't have float constants at all, still allocate an
    // empty buffer.
    uint8_t* float_constants = constant_buffer_pool_->Request(
        frame_current_,
        sizeof(float) * 4 * std::max(float_constant_count_vertex, uint32_t(1)),
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_float_vertex_.address);
    if (float_constants == nullptr) {
      return false;
    }
    if (compact_draws_) {
      ++packed_uploads_;
      vertex_shader->CopyUsedFloats(
          &regs[XE_GPU_REG_SHADER_CONSTANT_000_X], float_constants);
    } else {
      for (uint32_t i = 0; i < 4; ++i) {
        uint64_t float_constant_map_entry =
            float_constant_map_vertex.float_bitmap[i];
        uint32_t float_constant_index;
        while (xe::bit_scan_forward(float_constant_map_entry,
                                    &float_constant_index)) {
          float_constant_map_entry =
              xe::clear_lowest_bit(float_constant_map_entry);
          std::memcpy(float_constants,
                      &regs[XE_GPU_REG_SHADER_CONSTANT_000_X + (i << 8) +
                            (float_constant_index << 2)],
                      4 * sizeof(float));
          float_constants += 4 * sizeof(float);
        }
      }
    }
    cbuffer_binding_float_vertex_.up_to_date = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_float_constants_vertex);
  }
  if (!cbuffer_binding_float_pixel_.up_to_date) {
    uint8_t* float_constants = constant_buffer_pool_->Request(
        frame_current_,
        sizeof(float) * 4 * std::max(float_constant_count_pixel, uint32_t(1)),
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_float_pixel_.address);
    if (float_constants == nullptr) {
      return false;
    }
    if (pixel_shader != nullptr) {
      const Shader::ConstantRegisterMap& float_constant_map_pixel =
          pixel_shader->constant_register_map();
      if (compact_draws_) {
        ++packed_uploads_;
        pixel_shader->CopyUsedFloats(
            &regs[XE_GPU_REG_SHADER_CONSTANT_256_X], float_constants);
      } else {
        for (uint32_t i = 0; i < 4; ++i) {
          uint64_t float_constant_map_entry =
              float_constant_map_pixel.float_bitmap[i];
          uint32_t float_constant_index;
          while (xe::bit_scan_forward(float_constant_map_entry,
                                      &float_constant_index)) {
            float_constant_map_entry =
                xe::clear_lowest_bit(float_constant_map_entry);
            std::memcpy(float_constants,
                        &regs[XE_GPU_REG_SHADER_CONSTANT_256_X + (i << 8) +
                              (float_constant_index << 2)],
                        4 * sizeof(float));
            float_constants += 4 * sizeof(float);
          }
        }
      }
    }
    cbuffer_binding_float_pixel_.up_to_date = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_float_constants_pixel);
  }
  if (!cbuffer_binding_bool_loop_.up_to_date) {
    constexpr uint32_t kBoolLoopConstantsSize = (8 + 32) * sizeof(uint32_t);
    uint8_t* bool_loop_constants = constant_buffer_pool_->Request(
        frame_current_, kBoolLoopConstantsSize,
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_bool_loop_.address);
    if (bool_loop_constants == nullptr) {
      return false;
    }
    if (packed_triangles_) {
      CopyDrawConstants<kBoolLoopConstantsSize>(
          bool_loop_constants, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031]);
    } else {
      xe::smallcpy_const<kBoolLoopConstantsSize>(
          bool_loop_constants, &regs[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031]);
    }

    cbuffer_binding_bool_loop_.up_to_date = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_bool_loop_constants);
  }
  // A PSO switch can expose additional fetch slots even with no register
  // writes. A partial upload is usable only for a subset of the same bank.
  const uint32_t fetch_lines = packed_triangles_ && bindless_resources_used_
                                   ? FetchUploadPlan::Required(vertex_shader,
                                                               pixel_shader)
                                   : FetchUploadPlan::kAll;
  const bool upload_fetch = !cbuffer_binding_fetch_.up_to_date ||
                            (fetch_lines & ~current_fetch_lines_);
  if (fetch_written_) {
    avoided_uploads_ += !upload_fetch;
    fetch_written_ = false;
  }
  if (upload_fetch) {
    constexpr uint32_t kFetchConstantsSize = 32 * 6 * sizeof(uint32_t);
    uint8_t* fetch_constants = constant_buffer_pool_->Request(
        frame_current_, kFetchConstantsSize,
        D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
        &cbuffer_binding_fetch_.address);
    if (fetch_constants == nullptr) {
      return false;
    }
    if (packed_triangles_) {
      FetchUploadPlan::Copy(fetch_constants,
                            &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
                            fetch_lines);
    } else {
      xe::smallcpy_const<kFetchConstantsSize>(
          fetch_constants, &regs[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0]);
    }

    current_fetch_lines_ = fetch_lines;
    cbuffer_binding_fetch_.up_to_date = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_fetch_constants);
  }

  //
  // Update descriptors.
  //

  if (!current_shared_memory_binding_is_uav_.has_value() ||
      current_shared_memory_binding_is_uav_.value() != shared_memory_is_uav) {
    current_shared_memory_binding_is_uav_ = shared_memory_is_uav;
    current_graphics_root_up_to_date_ &=
        ~(1u << root_parameter_shared_memory_and_bindful_edram);
  }

  // Retain descriptor tables only when the same shader pair sees the same
  // texture inputs. Sampler-only fetch slots need independent validation, so
  // use the full path for those. All five constant buffers remain dynamic.
  if (same_inputs && bindless_resources_used_ &&
      cbuffer_binding_descriptor_indices_vertex_.up_to_date &&
      cbuffer_binding_descriptor_indices_pixel_.up_to_date) {
    constexpr uint32_t tables =
        (1u << kRootParameter_Bindless_DescriptorIndicesVertex) |
        (1u << kRootParameter_Bindless_DescriptorIndicesPixel) |
        (1u << kRootParameter_Bindless_ViewHeap) |
        (1u << kRootParameter_Bindless_SamplerHeap) |
        (1u << kRootParameter_Bindless_SharedMemory);
    const uint32_t fetch_mask = last_triangle_state_.used_textures;
    if ((current_graphics_root_up_to_date_ & tables) == tables &&
        vertex_shader->SamplerFetchesCovered(fetch_mask) &&
        (!pixel_shader || pixel_shader->SamplerFetchesCovered(fetch_mask))) {
      ++descriptor_hits_;
      BindRootConstants(root_parameter_fetch_constants,
                        root_parameter_float_constants_vertex,
                        root_parameter_float_constants_pixel,
                        root_parameter_system_constants,
                        root_parameter_bool_loop_constants);
      return true;
    }
  }

  // Get textures and samplers used by the vertex shader, check if the last used
  // samplers are compatible and update them.
  size_t texture_layout_uid_vertex =
      vertex_shader->GetTextureBindingLayoutUserUID();
  size_t sampler_layout_uid_vertex =
      vertex_shader->GetSamplerBindingLayoutUserUID();
  const std::vector<D3D12Shader::TextureBinding>& textures_vertex =
      vertex_shader->GetTextureBindingsAfterTranslation();
  const std::vector<D3D12Shader::SamplerBinding>& samplers_vertex =
      vertex_shader->GetSamplerBindingsAfterTranslation();
  size_t texture_count_vertex = textures_vertex.size();
  size_t sampler_count_vertex = samplers_vertex.size();
  if (sampler_count_vertex) {
    if (current_sampler_layout_uid_vertex_ != sampler_layout_uid_vertex) {
      current_sampler_layout_uid_vertex_ = sampler_layout_uid_vertex;
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
      bindful_samplers_written_vertex_ = false;
    }
    current_samplers_vertex_.resize(
        std::max(current_samplers_vertex_.size(), sampler_count_vertex));
    for (size_t i = 0; i < sampler_count_vertex; ++i) {
      if (i + 2 < sampler_count_vertex) {
        texture_cache_->PrefetchSamplerParameters(samplers_vertex[i + 2]);
      }
      D3D12TextureCache::SamplerParameters parameters =
          texture_cache_->GetSamplerParameters(samplers_vertex[i], fast_draws_);
      if (current_samplers_vertex_[i] != parameters) {
        cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
        bindful_samplers_written_vertex_ = false;
        current_samplers_vertex_[i] = parameters;
      }
    }
  }

  // Get textures and samplers used by the pixel shader, check if the last used
  // samplers are compatible and update them.
  size_t texture_layout_uid_pixel, sampler_layout_uid_pixel;
  const std::vector<D3D12Shader::TextureBinding>* textures_pixel;
  const std::vector<D3D12Shader::SamplerBinding>* samplers_pixel;
  size_t texture_count_pixel, sampler_count_pixel;
  if (pixel_shader != nullptr) {
    texture_layout_uid_pixel = pixel_shader->GetTextureBindingLayoutUserUID();
    sampler_layout_uid_pixel = pixel_shader->GetSamplerBindingLayoutUserUID();
    textures_pixel = &pixel_shader->GetTextureBindingsAfterTranslation();
    texture_count_pixel = textures_pixel->size();
    samplers_pixel = &pixel_shader->GetSamplerBindingsAfterTranslation();
    sampler_count_pixel = samplers_pixel->size();
    if (sampler_count_pixel) {
      if (current_sampler_layout_uid_pixel_ != sampler_layout_uid_pixel) {
        current_sampler_layout_uid_pixel_ = sampler_layout_uid_pixel;
        cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
        bindful_samplers_written_pixel_ = false;
      }
      current_samplers_pixel_.resize(std::max(current_samplers_pixel_.size(),
                                              size_t(sampler_count_pixel)));
      const auto samplers_pixel_derefed = samplers_pixel->data();

      for (uint32_t i = 0; i < sampler_count_pixel; ++i) {
        if (i + 2 < sampler_count_pixel) {
          texture_cache_->PrefetchSamplerParameters(
              samplers_pixel_derefed[i + 2]);
        }
        D3D12TextureCache::SamplerParameters parameters =
            texture_cache_->GetSamplerParameters(samplers_pixel_derefed[i], fast_draws_);
        if (current_samplers_pixel_[i] != parameters) {
          current_samplers_pixel_[i] = parameters;
          cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
          bindful_samplers_written_pixel_ = false;
        }
      }
    }
  } else {
    texture_layout_uid_pixel = PipelineCache::kLayoutUIDEmpty;
    sampler_layout_uid_pixel = PipelineCache::kLayoutUIDEmpty;
    textures_pixel = nullptr;
    texture_count_pixel = 0;
    samplers_pixel = nullptr;
    sampler_count_pixel = 0;
  }

  assert_true(sampler_count_vertex + sampler_count_pixel <= kSamplerHeapSize);

  if (bindless_resources_used_) {
    //
    // Bindless descriptors path.
    //

    // Check if need to write new descriptor indices.
    // Samplers have already been checked.
    if (texture_count_vertex &&
        cbuffer_binding_descriptor_indices_vertex_.up_to_date &&
        (current_texture_layout_uid_vertex_ != texture_layout_uid_vertex ||
         !texture_cache_->AreActiveTextureSRVKeysUpToDate(
             current_texture_srv_keys_vertex_.data(), textures_vertex.data(),
             texture_count_vertex))) {
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
    }
    if (texture_count_pixel &&
        cbuffer_binding_descriptor_indices_pixel_.up_to_date &&
        (current_texture_layout_uid_pixel_ != texture_layout_uid_pixel ||
         !texture_cache_->AreActiveTextureSRVKeysUpToDate(
             current_texture_srv_keys_pixel_.data(), textures_pixel->data(),
             texture_count_pixel))) {
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
    }

    // Get sampler descriptor indices, write new samplers, and handle sampler
    // heap overflow if it happens.
    if ((sampler_count_vertex &&
         !cbuffer_binding_descriptor_indices_vertex_.up_to_date) ||
        (sampler_count_pixel &&
         !cbuffer_binding_descriptor_indices_pixel_.up_to_date)) {
      for (uint32_t i = 0; i < 2; ++i) {
        if (i) {
          // Overflow happened - invalidate sampler bindings because their
          // descriptor indices can't be used anymore (and even if heap creation
          // fails, because current_sampler_bindless_indices_#_ are in an
          // undefined state now) and switch to a new sampler heap.
          cbuffer_binding_descriptor_indices_vertex_.up_to_date = false;
          cbuffer_binding_descriptor_indices_pixel_.up_to_date = false;
          ID3D12DescriptorHeap* sampler_heap_new;
          if (!sampler_bindless_heaps_overflowed_.empty() &&
              sampler_bindless_heaps_overflowed_.front().second <=
                  GetCompletedSubmission()) {
            sampler_heap_new = sampler_bindless_heaps_overflowed_.front().first;
            sampler_bindless_heaps_overflowed_.pop_front();
          } else {
            D3D12_DESCRIPTOR_HEAP_DESC sampler_heap_new_desc;
            sampler_heap_new_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            sampler_heap_new_desc.NumDescriptors = kSamplerHeapSize;
            sampler_heap_new_desc.Flags =
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            sampler_heap_new_desc.NodeMask = 0;
            if (FAILED(device->CreateDescriptorHeap(
                    &sampler_heap_new_desc, IID_PPV_ARGS(&sampler_heap_new)))) {
              XELOGE(
                  "Failed to create a new bindless sampler descriptor heap "
                  "after an overflow of the previous one");
              return false;
            }
          }
          // Only change the heap if a new heap was created successfully, not to
          // leave the values in an undefined state in case CreateDescriptorHeap
          // has failed.
          sampler_bindless_heaps_overflowed_.push_back(std::make_pair(
              sampler_bindless_heap_current_, GetCurrentSubmission()));
          sampler_bindless_heap_current_ = sampler_heap_new;
          sampler_bindless_heap_cpu_start_ =
              sampler_bindless_heap_current_
                  ->GetCPUDescriptorHandleForHeapStart();
          sampler_bindless_heap_gpu_start_ =
              sampler_bindless_heap_current_
                  ->GetGPUDescriptorHandleForHeapStart();
          sampler_bindless_heap_allocated_ = 0;
          // The only thing the heap is used for now is texture cache samplers -
          // invalidate all of them.
          texture_cache_bindless_sampler_map_.clear();
          deferred_command_list_.SetDescriptorHeaps(
              view_bindless_heap_, sampler_bindless_heap_current_);
          current_graphics_root_up_to_date_ &=
              ~(1u << kRootParameter_Bindless_SamplerHeap);
        }
        bool samplers_overflowed = false;
        if (sampler_count_vertex &&
            !cbuffer_binding_descriptor_indices_vertex_.up_to_date) {
          current_sampler_bindless_indices_vertex_.resize(
              std::max(current_sampler_bindless_indices_vertex_.size(),
                       size_t(sampler_count_vertex)));
          for (uint32_t j = 0; j < sampler_count_vertex; ++j) {
            D3D12TextureCache::SamplerParameters sampler_parameters =
                current_samplers_vertex_[j];
            uint32_t sampler_index;
            auto it = texture_cache_bindless_sampler_map_.find(
                sampler_parameters.value);
            if (it != texture_cache_bindless_sampler_map_.end()) {
              sampler_index = it->second;
            } else {
              if (sampler_bindless_heap_allocated_ >= kSamplerHeapSize) {
                samplers_overflowed = true;
                break;
              }
              sampler_index = sampler_bindless_heap_allocated_++;
              texture_cache_->WriteSampler(
                  sampler_parameters,
                  provider.OffsetSamplerDescriptor(
                      sampler_bindless_heap_cpu_start_, sampler_index));
              texture_cache_bindless_sampler_map_.emplace(
                  sampler_parameters.value, sampler_index);
            }
            current_sampler_bindless_indices_vertex_[j] = sampler_index;
          }
        }
        if (samplers_overflowed) {
          continue;
        }
        if (sampler_count_pixel &&
            !cbuffer_binding_descriptor_indices_pixel_.up_to_date) {
          current_sampler_bindless_indices_pixel_.resize(
              std::max(current_sampler_bindless_indices_pixel_.size(),
                       size_t(sampler_count_pixel)));
          for (uint32_t j = 0; j < sampler_count_pixel; ++j) {
            D3D12TextureCache::SamplerParameters sampler_parameters =
                current_samplers_pixel_[j];
            uint32_t sampler_index;
            auto it = texture_cache_bindless_sampler_map_.find(
                sampler_parameters.value);
            if (it != texture_cache_bindless_sampler_map_.end()) {
              sampler_index = it->second;
            } else {
              if (sampler_bindless_heap_allocated_ >= kSamplerHeapSize) {
                samplers_overflowed = true;
                break;
              }
              sampler_index = sampler_bindless_heap_allocated_++;
              texture_cache_->WriteSampler(
                  sampler_parameters,
                  provider.OffsetSamplerDescriptor(
                      sampler_bindless_heap_cpu_start_, sampler_index));
              texture_cache_bindless_sampler_map_.emplace(
                  sampler_parameters.value, sampler_index);
            }
            current_sampler_bindless_indices_pixel_[j] = sampler_index;
          }
        }
        if (!samplers_overflowed) {
          break;
        }
      }
    }

    if (!cbuffer_binding_descriptor_indices_vertex_.up_to_date) {
      uint32_t* descriptor_indices =
          reinterpret_cast<uint32_t*>(constant_buffer_pool_->Request(
              frame_current_,
              std::max(texture_count_vertex + sampler_count_vertex, size_t(1)) *
                  sizeof(uint32_t),
              D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
              &cbuffer_binding_descriptor_indices_vertex_.address));
      if (!descriptor_indices) {
        return false;
      }
      for (size_t i = 0; i < texture_count_vertex; ++i) {
        if (i + 8 < texture_count_vertex) {
          texture_cache_->PrefetchTextureBinding<swcache::PrefetchTag::Level2>(
              textures_vertex[i + 8].fetch_constant);
        }
        const D3D12Shader::TextureBinding& texture = textures_vertex[i];
        descriptor_indices[texture.bindless_descriptor_index] =
            texture_cache_->GetActiveTextureBindlessSRVIndex(texture) -
            uint32_t(SystemBindlessView::kUnboundedSRVsStart);
      }
      current_texture_layout_uid_vertex_ = texture_layout_uid_vertex;
      if (texture_count_vertex) {
        current_texture_srv_keys_vertex_.resize(
            std::max(current_texture_srv_keys_vertex_.size(),
                     size_t(texture_count_vertex)));
        texture_cache_->WriteActiveTextureSRVKeys(
            current_texture_srv_keys_vertex_.data(), textures_vertex.data(),
            texture_count_vertex);
      }
      // Current samplers have already been updated.
      for (size_t i = 0; i < sampler_count_vertex; ++i) {
        descriptor_indices[samplers_vertex[i].bindless_descriptor_index] =
            current_sampler_bindless_indices_vertex_[i];
      }
      cbuffer_binding_descriptor_indices_vertex_.up_to_date = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << kRootParameter_Bindless_DescriptorIndicesVertex);
    }

    if (!cbuffer_binding_descriptor_indices_pixel_.up_to_date) {
      uint32_t* descriptor_indices =
          reinterpret_cast<uint32_t*>(constant_buffer_pool_->Request(
              frame_current_,
              std::max(texture_count_pixel + sampler_count_pixel, size_t(1)) *
                  sizeof(uint32_t),
              D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT, nullptr, nullptr,
              &cbuffer_binding_descriptor_indices_pixel_.address));
      if (!descriptor_indices) {
        return false;
      }
      for (size_t i = 0; i < texture_count_pixel; ++i) {
        const D3D12Shader::TextureBinding& texture = (*textures_pixel)[i];
        descriptor_indices[texture.bindless_descriptor_index] =
            texture_cache_->GetActiveTextureBindlessSRVIndex(texture) -
            uint32_t(SystemBindlessView::kUnboundedSRVsStart);
      }
      current_texture_layout_uid_pixel_ = texture_layout_uid_pixel;
      if (texture_count_pixel) {
        current_texture_srv_keys_pixel_.resize(
            std::max(current_texture_srv_keys_pixel_.size(),
                     size_t(texture_count_pixel)));
        texture_cache_->WriteActiveTextureSRVKeys(
            current_texture_srv_keys_pixel_.data(), textures_pixel->data(),
            texture_count_pixel);
      }
      // Current samplers have already been updated.
      for (size_t i = 0; i < sampler_count_pixel; ++i) {
        descriptor_indices[(*samplers_pixel)[i].bindless_descriptor_index] =
            current_sampler_bindless_indices_pixel_[i];
      }
      cbuffer_binding_descriptor_indices_pixel_.up_to_date = true;
      current_graphics_root_up_to_date_ &=
          ~(1u << kRootParameter_Bindless_DescriptorIndicesPixel);
    }
  } else {
    bool retflag;
    bool retval = UpdateBindings_BindfulPath(
        texture_layout_uid_vertex, textures_vertex, texture_layout_uid_pixel,
        textures_pixel, sampler_count_vertex, sampler_count_pixel, retflag);
    if (retflag) {
      return retval;
    }
  }

  // Update the root parameters.
  BindRootConstants(root_parameter_fetch_constants,
                    root_parameter_float_constants_vertex,
                    root_parameter_float_constants_pixel,
                    root_parameter_system_constants,
                    root_parameter_bool_loop_constants);
  if (!(current_graphics_root_up_to_date_ &
        (1u << root_parameter_shared_memory_and_bindful_edram))) {
    assert_true(current_shared_memory_binding_is_uav_.has_value());
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_handle_shared_memory_and_bindful_edram;
    if (bindless_resources_used_) {
      gpu_handle_shared_memory_and_bindful_edram =
          provider.OffsetViewDescriptor(
              view_bindless_heap_gpu_start_,
              uint32_t(current_shared_memory_binding_is_uav_.value()
                           ? SystemBindlessView ::
                                 kNullRawSRVAndSharedMemoryRawUAVStart
                           : SystemBindlessView ::
                                 kSharedMemoryRawSRVAndNullRawUAVStart));
    } else {
      gpu_handle_shared_memory_and_bindful_edram =
          current_shared_memory_binding_is_uav_.value()
              ? gpu_handle_shared_memory_uav_and_edram_
              : gpu_handle_shared_memory_srv_and_edram_;
    }
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        root_parameter_shared_memory_and_bindful_edram,
        gpu_handle_shared_memory_and_bindful_edram);
    current_graphics_root_up_to_date_ |=
        1u << root_parameter_shared_memory_and_bindful_edram;
  }
  if (bindless_resources_used_) {
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameter_Bindless_DescriptorIndicesPixel))) {
      deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
          kRootParameter_Bindless_DescriptorIndicesPixel,
          cbuffer_binding_descriptor_indices_pixel_.address);
      current_graphics_root_up_to_date_ |=
          1u << kRootParameter_Bindless_DescriptorIndicesPixel;
    }
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameter_Bindless_DescriptorIndicesVertex))) {
      deferred_command_list_.D3DSetGraphicsRootConstantBufferView(
          kRootParameter_Bindless_DescriptorIndicesVertex,
          cbuffer_binding_descriptor_indices_vertex_.address);
      current_graphics_root_up_to_date_ |=
          1u << kRootParameter_Bindless_DescriptorIndicesVertex;
    }
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameter_Bindless_SamplerHeap))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
          kRootParameter_Bindless_SamplerHeap,
          sampler_bindless_heap_gpu_start_);
      current_graphics_root_up_to_date_ |=
          1u << kRootParameter_Bindless_SamplerHeap;
    }
    if (!(current_graphics_root_up_to_date_ &
          (1u << kRootParameter_Bindless_ViewHeap))) {
      deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
          kRootParameter_Bindless_ViewHeap, view_bindless_heap_gpu_start_);
      current_graphics_root_up_to_date_ |= 1u
                                           << kRootParameter_Bindless_ViewHeap;
    }
  } else {
    UpdateBindings_UpdateRootBindful();
  }

  return true;
}
XE_COLD
XE_NOINLINE
void D3D12CommandProcessor::UpdateBindings_UpdateRootBindful() {
  uint32_t extra_index;
  extra_index = current_graphics_root_bindful_extras_.textures_pixel;
  if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
      !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        extra_index, gpu_handle_textures_pixel_);
    current_graphics_root_up_to_date_ |= 1u << extra_index;
  }
  extra_index = current_graphics_root_bindful_extras_.samplers_pixel;
  if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
      !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        extra_index, gpu_handle_samplers_pixel_);
    current_graphics_root_up_to_date_ |= 1u << extra_index;
  }
  extra_index = current_graphics_root_bindful_extras_.textures_vertex;
  if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
      !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        extra_index, gpu_handle_textures_vertex_);
    current_graphics_root_up_to_date_ |= 1u << extra_index;
  }
  extra_index = current_graphics_root_bindful_extras_.samplers_vertex;
  if (extra_index != RootBindfulExtraParameterIndices::kUnavailable &&
      !(current_graphics_root_up_to_date_ & (1u << extra_index))) {
    deferred_command_list_.D3DSetGraphicsRootDescriptorTable(
        extra_index, gpu_handle_samplers_vertex_);
    current_graphics_root_up_to_date_ |= 1u << extra_index;
  }
}
XE_NOINLINE
XE_COLD
bool D3D12CommandProcessor::UpdateBindings_BindfulPath(
    const size_t texture_layout_uid_vertex,
    const std::vector<xe::gpu::DxbcShader::TextureBinding>& textures_vertex,
    const size_t texture_layout_uid_pixel,
    const std::vector<xe::gpu::DxbcShader::TextureBinding>* textures_pixel,
    const size_t sampler_count_vertex, const size_t sampler_count_pixel,
    bool& retflag) {
  retflag = true;
  auto& provider = this->GetD3D12Provider();
  size_t texture_count_pixel = textures_pixel ? textures_pixel->size() : 0;
  size_t texture_count_vertex = textures_vertex.size();
  //
  // Bindful descriptors path.
  //

  // See what descriptors need to be updated.
  // Samplers have already been checked.
  bool write_textures_vertex =
      texture_count_vertex &&
      (!bindful_textures_written_vertex_ ||
       current_texture_layout_uid_vertex_ != texture_layout_uid_vertex ||
       !texture_cache_->AreActiveTextureSRVKeysUpToDate(
           current_texture_srv_keys_vertex_.data(), textures_vertex.data(),
           texture_count_vertex));
  bool write_textures_pixel =
      texture_count_pixel &&
      (!bindful_textures_written_pixel_ ||
       current_texture_layout_uid_pixel_ != texture_layout_uid_pixel ||
       !texture_cache_->AreActiveTextureSRVKeysUpToDate(
           current_texture_srv_keys_pixel_.data(), textures_pixel->data(),
           texture_count_pixel));
  bool write_samplers_vertex =
      sampler_count_vertex && !bindful_samplers_written_vertex_;
  bool write_samplers_pixel =
      sampler_count_pixel && !bindful_samplers_written_pixel_;
  bool edram_rov_used = render_target_cache_->GetPath() ==
                        RenderTargetCache::Path::kPixelShaderInterlock;

  // Allocate the descriptors.
  size_t view_count_partial_update = 0;
  if (write_textures_vertex) {
    view_count_partial_update += texture_count_vertex;
  }
  if (write_textures_pixel) {
    view_count_partial_update += texture_count_pixel;
  }
  // Shared memory SRV and null UAV + null SRV and shared memory UAV +
  // textures.
  size_t view_count_full_update =
      4 + texture_count_vertex + texture_count_pixel;
  if (edram_rov_used) {
    // + EDRAM UAV and ZPD counter UAV in two tables (with the shared memory
    // SRV and with the shared memory UAV).
    view_count_full_update += 4;
  }
  D3D12_CPU_DESCRIPTOR_HANDLE view_cpu_handle;
  D3D12_GPU_DESCRIPTOR_HANDLE view_gpu_handle;
  uint32_t descriptor_size_view = provider.GetViewDescriptorSize();
  uint64_t view_heap_index = RequestViewBindfulDescriptors(
      draw_view_bindful_heap_index_, uint32_t(view_count_partial_update),
      uint32_t(view_count_full_update), view_cpu_handle, view_gpu_handle);
  if (view_heap_index ==
      ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    XELOGE("Failed to allocate view descriptors");
    return false;
  }
  size_t sampler_count_partial_update = 0;
  if (write_samplers_vertex) {
    sampler_count_partial_update += sampler_count_vertex;
  }
  if (write_samplers_pixel) {
    sampler_count_partial_update += sampler_count_pixel;
  }
  D3D12_CPU_DESCRIPTOR_HANDLE sampler_cpu_handle = {};
  D3D12_GPU_DESCRIPTOR_HANDLE sampler_gpu_handle = {};
  uint32_t descriptor_size_sampler = provider.GetSamplerDescriptorSize();
  uint64_t sampler_heap_index =
      ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  if (sampler_count_vertex != 0 || sampler_count_pixel != 0) {
    sampler_heap_index = RequestSamplerBindfulDescriptors(
        draw_sampler_bindful_heap_index_,
        uint32_t(sampler_count_partial_update),
        uint32_t(sampler_count_vertex + sampler_count_pixel),
        sampler_cpu_handle, sampler_gpu_handle);
    if (sampler_heap_index ==
        ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
      XELOGE("Failed to allocate sampler descriptors");
      return false;
    }
  }
  if (draw_view_bindful_heap_index_ != view_heap_index) {
    // Need to update all view descriptors.
    write_textures_vertex = texture_count_vertex != 0;
    write_textures_pixel = texture_count_pixel != 0;
    bindful_textures_written_vertex_ = false;
    bindful_textures_written_pixel_ = false;
    // If updating fully, write the shared memory SRV and UAV descriptors and,
    // if needed, the EDRAM and ZPD counter descriptors.
    // SRV + null UAV + EDRAM + ZPD counter.
    gpu_handle_shared_memory_srv_and_edram_ = view_gpu_handle;
    shared_memory_->WriteRawSRVDescriptor(view_cpu_handle);
    view_cpu_handle.ptr += descriptor_size_view;
    view_gpu_handle.ptr += descriptor_size_view;
    ui::d3d12::util::CreateBufferRawUAV(provider.GetDevice(), view_cpu_handle,
                                        nullptr, 0);
    view_cpu_handle.ptr += descriptor_size_view;
    view_gpu_handle.ptr += descriptor_size_view;
    if (edram_rov_used) {
      render_target_cache_->WriteEdramUintPow2UAVDescriptor(view_cpu_handle, 2);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      WriteZPDROVCounterRawUAVDescriptor(view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
    }
    // Null SRV + UAV + EDRAM + ZPD counter.
    gpu_handle_shared_memory_uav_and_edram_ = view_gpu_handle;
    ui::d3d12::util::CreateBufferRawSRV(provider.GetDevice(), view_cpu_handle,
                                        nullptr, 0);
    view_cpu_handle.ptr += descriptor_size_view;
    view_gpu_handle.ptr += descriptor_size_view;
    shared_memory_->WriteRawUAVDescriptor(view_cpu_handle);
    view_cpu_handle.ptr += descriptor_size_view;
    view_gpu_handle.ptr += descriptor_size_view;
    if (edram_rov_used) {
      render_target_cache_->WriteEdramUintPow2UAVDescriptor(view_cpu_handle, 2);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
      WriteZPDROVCounterRawUAVDescriptor(view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
    }
    current_graphics_root_up_to_date_ &=
        ~(1u << kRootParameter_Bindful_SharedMemoryAndEdram);
  }
  if (sampler_heap_index !=
          ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid &&
      draw_sampler_bindful_heap_index_ != sampler_heap_index) {
    write_samplers_vertex = sampler_count_vertex != 0;
    write_samplers_pixel = sampler_count_pixel != 0;
    bindful_samplers_written_vertex_ = false;
    bindful_samplers_written_pixel_ = false;
  }

  // Write the descriptors.
  if (write_textures_vertex) {
    assert_true(current_graphics_root_bindful_extras_.textures_vertex !=
                RootBindfulExtraParameterIndices::kUnavailable);
    gpu_handle_textures_vertex_ = view_gpu_handle;
    for (size_t i = 0; i < texture_count_vertex; ++i) {
      texture_cache_->WriteActiveTextureBindfulSRV(textures_vertex[i],
                                                   view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
    }
    current_texture_layout_uid_vertex_ = texture_layout_uid_vertex;
    current_texture_srv_keys_vertex_.resize(std::max(
        current_texture_srv_keys_vertex_.size(), size_t(texture_count_vertex)));
    texture_cache_->WriteActiveTextureSRVKeys(
        current_texture_srv_keys_vertex_.data(), textures_vertex.data(),
        texture_count_vertex);
    bindful_textures_written_vertex_ = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << current_graphics_root_bindful_extras_.textures_vertex);
  }
  if (write_textures_pixel) {
    assert_true(current_graphics_root_bindful_extras_.textures_pixel !=
                RootBindfulExtraParameterIndices::kUnavailable);
    gpu_handle_textures_pixel_ = view_gpu_handle;
    for (size_t i = 0; i < texture_count_pixel; ++i) {
      texture_cache_->WriteActiveTextureBindfulSRV((*textures_pixel)[i],
                                                   view_cpu_handle);
      view_cpu_handle.ptr += descriptor_size_view;
      view_gpu_handle.ptr += descriptor_size_view;
    }
    current_texture_layout_uid_pixel_ = texture_layout_uid_pixel;
    current_texture_srv_keys_pixel_.resize(std::max(
        current_texture_srv_keys_pixel_.size(), size_t(texture_count_pixel)));
    texture_cache_->WriteActiveTextureSRVKeys(
        current_texture_srv_keys_pixel_.data(), textures_pixel->data(),
        texture_count_pixel);
    bindful_textures_written_pixel_ = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << current_graphics_root_bindful_extras_.textures_pixel);
  }
  if (write_samplers_vertex) {
    assert_true(current_graphics_root_bindful_extras_.samplers_vertex !=
                RootBindfulExtraParameterIndices::kUnavailable);
    gpu_handle_samplers_vertex_ = sampler_gpu_handle;
    for (size_t i = 0; i < sampler_count_vertex; ++i) {
      texture_cache_->WriteSampler(current_samplers_vertex_[i],
                                   sampler_cpu_handle);
      sampler_cpu_handle.ptr += descriptor_size_sampler;
      sampler_gpu_handle.ptr += descriptor_size_sampler;
    }
    // Current samplers have already been updated.
    bindful_samplers_written_vertex_ = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << current_graphics_root_bindful_extras_.samplers_vertex);
  }
  if (write_samplers_pixel) {
    assert_true(current_graphics_root_bindful_extras_.samplers_pixel !=
                RootBindfulExtraParameterIndices::kUnavailable);
    gpu_handle_samplers_pixel_ = sampler_gpu_handle;
    for (size_t i = 0; i < sampler_count_pixel; ++i) {
      texture_cache_->WriteSampler(current_samplers_pixel_[i],
                                   sampler_cpu_handle);
      sampler_cpu_handle.ptr += descriptor_size_sampler;
      sampler_gpu_handle.ptr += descriptor_size_sampler;
    }
    // Current samplers have already been updated.
    bindful_samplers_written_pixel_ = true;
    current_graphics_root_up_to_date_ &=
        ~(1u << current_graphics_root_bindful_extras_.samplers_pixel);
  }

  // Wrote new descriptors on the current page.
  draw_view_bindful_heap_index_ = view_heap_index;
  if (sampler_heap_index !=
      ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid) {
    draw_sampler_bindful_heap_index_ = sampler_heap_index;
  }
  retflag = false;
  return {};
}

ID3D12Resource* D3D12CommandProcessor::RequestReadbackBuffer(uint32_t size) {
  if (size == 0) {
    return nullptr;
  }

  size = AlignReadbackBufferSize(size);

  if (size > memexport_readback_buffer_size_) {
    const ui::d3d12::D3D12Provider& provider = GetD3D12Provider();
    ID3D12Device* device = provider.GetDevice();
    D3D12_RESOURCE_DESC buffer_desc;
    ui::d3d12::util::FillBufferResourceDesc(buffer_desc, size,
                                            D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* buffer;
    if (FAILED(device->CreateCommittedResource(
            &ui::d3d12::util::kHeapPropertiesReadback,
            provider.GetHeapFlagCreateNotZeroed(), &buffer_desc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buffer)))) {
      XELOGE("Failed to create a {} MB readback buffer", size >> 20);
      return nullptr;
    }
    if (memexport_readback_buffer_ != nullptr) {
      memexport_readback_buffer_->Release();
    }
    memexport_readback_buffer_ = buffer;
    memexport_readback_buffer_size_ = size;
  }
  return memexport_readback_buffer_;
}

void D3D12CommandProcessor::EnsureZPDQueryResources() {
  if (GetZPDMode() == ZPDMode::kFake || !zpd_host_query_pool_) {
    return;
  }

  bool can_recreate = !zpd_active_segment_.logical_active &&
                      !zpd_active_segment_.segment_active &&
                      zpd_active_query_index_ == UINT32_MAX &&
                      !zpd_active_query_is_rov_ &&
                      !zpd_host_query_pool_->has_pending_resolve_batch() &&
                      zpd_resolves_in_flight_.empty();
  bool needs_rov_counter = render_target_cache_ &&
                           render_target_cache_->GetPath() ==
                               RenderTargetCache::Path::kPixelShaderInterlock;
  zpd_query_pool_needs_rov_counter_ = needs_rov_counter;
  // The ROV counter clear uses WriteBufferImmediate, so only initialize when
  // CommandList2 is available.
  bool can_initialize_rov_counter = needs_rov_counter && command_list_2_;

  bool resources_initialized = zpd_host_query_pool_->EnsureInitialized(
      GetD3D12Provider(), kZPDQueryPoolCapacity, can_recreate,
      can_initialize_rov_counter);
  ID3D12Resource* rov_counter_buffer = nullptr;
  uint32_t rov_counter_capacity = 0;
  if (resources_initialized && zpd_host_query_pool_->rov_initialized()) {
    rov_counter_buffer = zpd_host_query_pool_->rov_counter_buffer();
    rov_counter_capacity = zpd_host_query_pool_->capacity();
  }
  if (bindless_resources_used_) {
    WriteZPDROVCounterRawUAVDescriptor(GetD3D12Provider().OffsetViewDescriptor(
        view_bindless_heap_cpu_start_,
        uint32_t(SystemBindlessView::kZpdROVCounterRawUAV)));
  } else if (bindful_zpd_rov_counter_buffer_ != rov_counter_buffer ||
             bindful_zpd_rov_counter_capacity_ != rov_counter_capacity) {
    // If the ROV counter appears or changes after a bindful page was built,
    // then an old page can end up counting into a null/stale UAV. So invalidate
    // it and let the normal bindful rebuild pick up the current counter.
    bindful_zpd_rov_counter_buffer_ = rov_counter_buffer;
    bindful_zpd_rov_counter_capacity_ = rov_counter_capacity;
    draw_view_bindful_heap_index_ =
        ui::d3d12::D3D12DescriptorHeapPool::kHeapIndexInvalid;
  }
  if (zpd_query_pool_needs_rov_counter_ && !IsZPDQueryPoolReady()) {
    if (!command_list_2_) {
      XELOGW(
          "ZPD/D3D12: ROV counter unavailable because CommandList2 is not "
          "available; keeping counter index sentinel active");
    } else {
      XELOGW(
          "ZPD/D3D12: ROV counter resources unavailable; keeping counter index "
          "sentinel active");
    }
  }
}

bool D3D12CommandProcessor::IsZPDQueryPoolReady() const {
  if (!zpd_host_query_pool_ || !zpd_host_query_pool_->rtv_initialized()) {
    return false;
  }
  if (!zpd_query_pool_needs_rov_counter_) {
    return true;
  }
  return zpd_host_query_pool_->rov_initialized();
}

bool D3D12CommandProcessor::CanOpenZPDQuery() const { return submission_open_; }

CommandProcessor::QueryOpenResult D3D12CommandProcessor::OpenZPDQuery(
    ReportHandle report_handle, bool can_close_submission) {
  bool use_rov_counter_path = zpd_query_pool_needs_rov_counter_ &&
                              zpd_host_query_pool_->rov_initialized();
  bool is_pool_exhausted = !zpd_host_query_pool_->has_free_indices();

  if (is_pool_exhausted) {
    PumpQueryResolves();
    is_pool_exhausted = !zpd_host_query_pool_->has_free_indices();
  }

  bool waited_for_submission = false;

  if (is_pool_exhausted) {
    if (GetZPDMode() == ZPDMode::kFast || GetZPDMode() == ZPDMode::kFastAlt) {
      return QueryOpenResult::kPoolExhausted;
    }

    uint64_t wait_for = 0;
    if (!zpd_resolves_in_flight_.empty()) {
      wait_for = zpd_resolves_in_flight_.front().submission;
    }

    uint64_t completed_submission = GetCompletedSubmission();
    if (wait_for > completed_submission) {
      if (wait_for >= GetCurrentSubmission()) {
        if (can_close_submission) {
          if (!EndSubmission(false)) {
            return QueryOpenResult::kFailed;
          }
        }
        return QueryOpenResult::kDeferred;
      }

      AwaitSubmissionForReport(wait_for, waw_window_.query_pool_wait);
      waited_for_submission = true;
      PumpQueryResolves();
      is_pool_exhausted = !zpd_host_query_pool_->has_free_indices();
    }
  }

  if (is_pool_exhausted) {
    return waited_for_submission ? QueryOpenResult::kPoolExhausted
                                 : QueryOpenResult::kDeferred;
  }

  if (!zpd_host_query_pool_->AcquireQueryIndex(zpd_active_query_index_,
                                               zpd_active_query_generation_)) {
    return QueryOpenResult::kFailed;
  }

  zpd_active_query_is_rov_ = use_rov_counter_path;

  // ROV queries don't use D3D12 occlusion queries at all.
  // While the segment is open, the translated pixel shader accumulates passed
  // MSAA samples into one counter slot selected via zpd_rov_counter_index.
  // Clear the slot here so a recycled index never inherits old counts.
  if (zpd_active_query_is_rov_) {
    zpd_host_query_pool_->ClearROVCounter(deferred_command_list_,
                                          zpd_active_query_index_);
    return QueryOpenResult::kOpened;
  }

  zpd_host_query_pool_->BeginQuery(deferred_command_list_,
                                   zpd_active_query_index_);
  return QueryOpenResult::kOpened;
}

bool D3D12CommandProcessor::CloseZPDQuery(ReportHandle report_handle,
                                          uint64_t& out_submission) {
  if (zpd_active_query_is_rov_) {
    zpd_host_query_pool_->QueueQueryResolve(zpd_active_query_index_, true);
  } else {
    zpd_host_query_pool_->EndQuery(deferred_command_list_,
                                   zpd_active_query_index_);
    zpd_host_query_pool_->QueueQueryResolve(zpd_active_query_index_, false);
  }

  PendingQueryResolve resolve;
  resolve.submission = GetCurrentSubmission();
  resolve.query_index = zpd_active_query_index_;
  resolve.query_generation = zpd_active_query_generation_;
  resolve.scale_area = GetZPDScaleArea();
  resolve.uses_rov_counter = zpd_active_query_is_rov_;
  resolve.report_handle = report_handle;
  zpd_resolves_in_flight_.push_back(resolve);

  out_submission = resolve.submission;

  zpd_active_query_index_ = UINT32_MAX;
  zpd_active_query_generation_ = 0;
  zpd_active_query_is_rov_ = false;
  return true;
}

bool D3D12CommandProcessor::DiscardZPDQuery() {
  if (zpd_active_query_is_rov_) {
    // The slot counter may be dirty if draws ran between OpenZPDQuery and here,
    // but the next OpenZPDQuery will zero it before any new shader accumulates.
    zpd_host_query_pool_->ReleaseQueryIndex(zpd_active_query_index_,
                                            zpd_active_query_generation_);
    zpd_active_query_index_ = UINT32_MAX;
    zpd_active_query_generation_ = 0;
    zpd_active_query_is_rov_ = false;
    return true;
  }

  // D3D12 requires a paired EndQuery before the slot can be released.
  // EndSubmission flushes it so the slot can be freed without a resolve.
  zpd_host_query_pool_->EndQuery(deferred_command_list_,
                                 zpd_active_query_index_);
  if (!EndSubmission(false)) {
    return false;
  }
  zpd_host_query_pool_->ReleaseQueryIndex(zpd_active_query_index_,
                                          zpd_active_query_generation_);
  zpd_active_query_index_ = UINT32_MAX;
  zpd_active_query_generation_ = 0;
  zpd_active_query_is_rov_ = false;
  return true;
}

void D3D12CommandProcessor::PumpQueryResolves() {
  if (GetZPDMode() == ZPDMode::kFake || !zpd_host_query_pool_) {
    return;
  }

  uint64_t completed = GetCompletedSubmission();
  if (completed == 0) {
    return;
  }

  while (!zpd_resolves_in_flight_.empty()) {
    if (zpd_resolves_in_flight_.front().submission > completed) {
      break;
    }
    PendingQueryResolve resolve = zpd_resolves_in_flight_.front();
    zpd_resolves_in_flight_.pop_front();

    if (zpd_host_query_pool_->GenerationMatches(resolve.query_index,
                                                resolve.query_generation)) {
      uint64_t raw_samples = zpd_host_query_pool_->GetQueryReadbackValue(
          resolve.query_index, resolve.uses_rov_counter);
      zpd_host_query_pool_->ReleaseQueryIndex(resolve.query_index,
                                              resolve.query_generation);
      OnZPDQueryResolved(resolve.report_handle, raw_samples,
                         resolve.scale_area);
    }
  }
}

bool D3D12CommandProcessor::AwaitQueryResolve(ReportHandle report_handle,
                                              uint64_t wait_for_submission) {
  if (GetZPDMode() == ZPDMode::kFake) {
    return false;
  }

  PumpQueryResolves();

  auto it = logical_zpd_reports_.find(report_handle);
  if (it == logical_zpd_reports_.end()) {
    return true;
  }
  if (it->second.pending_segments == 0 && it->second.ended) {
    return true;
  }
  if (wait_for_submission == 0) {
    return false;
  }

  // Ensure the submission is flushed.
  if (wait_for_submission >= GetCurrentSubmission()) {
    if (!submission_open_) {
      return false;
    }
    if (!CanEndSubmissionImmediately()) {
      pipeline_cache_->AwaitPipelineCompletion();
    }
    if (!CanEndSubmissionImmediately() || !EndSubmission(false)) {
      return false;
    }
  }

  if (wait_for_submission > GetCompletedSubmission()) {
    AwaitSubmissionForReport(wait_for_submission, waw_window_.query_resolve_wait);
  }

  PumpQueryResolves();

  it = logical_zpd_reports_.find(report_handle);
  return it == logical_zpd_reports_.end() ||
         (it->second.pending_segments == 0 && it->second.ended);
}

void D3D12CommandProcessor::RecordZPDResolveBatch() {
  zpd_host_query_pool_->FlushResolveBatch(deferred_command_list_,
                                          submission_open_);
}

void D3D12CommandProcessor::WriteGammaRampSRV(
    bool is_pwl, D3D12_CPU_DESCRIPTOR_HANDLE handle) const {
  ID3D12Device* device = GetD3D12Provider().GetDevice();
  D3D12_SHADER_RESOURCE_VIEW_DESC desc;
  desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
  desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Buffer.StructureByteStride = 0;
  desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
  if (is_pwl) {
    desc.Format = DXGI_FORMAT_R16G16_UINT;
    desc.Buffer.FirstElement = 256 * 4 / 4;
    desc.Buffer.NumElements = 128 * 3;
  } else {
    desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
    desc.Buffer.FirstElement = 0;
    desc.Buffer.NumElements = 256;
  }
  device->CreateShaderResourceView(gamma_ramp_buffer_.Get(), &desc, handle);
}

void D3D12CommandProcessor::WriteZPDROVCounterRawUAVDescriptor(
    D3D12_CPU_DESCRIPTOR_HANDLE handle) const {
  ID3D12Device* device = GetD3D12Provider().GetDevice();
  if (zpd_host_query_pool_ && zpd_host_query_pool_->rov_initialized()) {
    ui::d3d12::util::CreateBufferRawUAV(
        device, handle, zpd_host_query_pool_->rov_counter_buffer(),
        sizeof(uint32_t) * zpd_host_query_pool_->capacity());
    return;
  }

  ui::d3d12::util::CreateBufferRawUAV(device, handle, nullptr, 0);
}

bool D3D12CommandProcessor::ExecuteDrawStream() {
  const uint32_t pos = reader_.read_offset();
  const uint32_t left = reader_.capacity() - pos;
  // Leave the initial full-ring case and the physical wrap to the regular
  // reader. In particular, a full indirect buffer starts with read_count 0.
  const uint32_t available = reader_.read_count();
  if (left < 12 || available < 8) {
    return ExecutePacketInternal<false>();
  }
  auto* start = reader_.buffer() + pos;
  DrawContext context;
  static_assert(!DrawContext::Relevant(XE_GPU_REG_VGT_DRAW_INITIATOR, 1));
  static_assert(!DrawContext::Relevant(XE_GPU_REG_VGT_DMA_BASE, 1));
  static_assert(!DrawContext::Relevant(XE_GPU_REG_VGT_DMA_SIZE, 1));
  const auto batch = DrawStream::Consume(
      start, std::min(left - 4, available), (bin_select_ & bin_mask_) != 0,
      [this, &context](uint32_t first, uint32_t* data, uint32_t words) {
        // Decode has already rejected cross-bank and special writes.
        LogRegisterSets(first, data, words);
        if (first < 0x4000) {
          auto* dest = &register_file_->values[first];
          if (stream_context_ && words <= RegisterPatch::kMaximum &&
              context.Watching(first, words)) {
            const auto patch = RegisterPatch::Apply(dest, data, words);
            if (patch.count) context.Write(first + patch.first, patch.count);
            retained_contexts_ += !patch.count;
            return;
          }
          context.Write(first, words);
          if (words == 1) {
            dest[0] = xe::byte_swap(data[0]);
          } else if (words == 2) {
            dest[0] = xe::byte_swap(data[0]);
            dest[1] = xe::byte_swap(data[1]);
          } else {
            copy_and_swap_32_unaligned(dest, data, words);
          }
        } else if (first < 0x4800) {
          WriteShaderConstantsFromMem(first, data, words);
        } else if (first < 0x48C0) {
          WriteFetchFromMem(first, data, words);
        } else {
          WriteBoolLoopFromMem(first, data, words);
        }
      },
      [this, &context](reg::VGT_DRAW_INITIATOR vgt, uint32_t base,
                       reg::VGT_DMA_SIZE dma, bool token) {
        auto& regs = *register_file_;
        regs.values[XE_GPU_REG_VGT_DRAW_INITIATOR] = vgt.value;
        const bool indexed = vgt.source_select == xenos::SourceSelect::kDMA;
        // Auto-index draws only write VGT_DRAW_INITIATOR. The next DMA
        // packet must still see the old base and size until it sets them.
        if (indexed) {
          regs.values[XE_GPU_REG_VGT_DMA_BASE] = base;
          regs.values[XE_GPU_REG_VGT_DMA_SIZE] = dma.value;
        }
        const auto query = regs.Get<reg::PA_SC_VIZ_QUERY>();
        if (!(query.viz_query_ena && query.kill_pix_post_hi_z)) {
          if (!IssueTrackedDraw(vgt.prim_type, &context)) {
            XELOGE("{}({}, {}, {}): Failed in backend",
                   token ? "PM4_DRAW_INDX" : "PM4_DRAW_INDX_2",
                   uint32_t(vgt.num_indices), uint32_t(vgt.prim_type),
                   uint32_t(vgt.source_select));
            return false;
          }
        }
        return draw_stream_enabled_ && !trace_writer_.is_open();
      },
      [this](uint32_t bytes) { reader_.AdvanceReadLinear(bytes); },
      [this, &context](uint32_t opcode, uint32_t packet, uint32_t count) {
        if (opcode == xenos::PM4_EVENT_WRITE) {
          // Only the flag form is accepted. The normal handler updates
          // VGT_EVENT_INITIATOR, outside both sets of fixed draw inputs.
          static_assert(!DrawContext::Relevant(XE_GPU_REG_VGT_EVENT_INITIATOR, 1));
          return ExecutePacketType3_EVENT_WRITE(packet, count);
        }
        context.Forget();
        if (opcode == xenos::PM4_LOAD_ALU_CONSTANT) {
          return ExecutePacketType3_LOAD_ALU_CONSTANT(packet, count);
        }
        if (opcode == xenos::PM4_IM_LOAD) {
          return ExecutePacketType3_IM_LOAD(packet, count);
        }
        return ExecutePacketType3_INVALIDATE_STATE(packet, count);
      });
  register_groups_ += batch.writes != 0;
  register_packets_ += batch.writes;
  stream_draws_read_ += batch.draws;
  stream_skipped_ += batch.skipped;
  stream_padding_ += batch.padding;
  stream_forwarded_ += batch.forwarded;
  stream_flag_events_ += batch.events;
  if (batch.failed) return false;
  if (batch.header) {
    // Deliver the inspected header once, after all earlier writes. Its
    // payload still uses all normal count, wrap, tracing and error checks.
    ++stream_handoffs_;
    reader_.AdvanceReadLinear(4);
    return ExecutePacketInternal<false, true>(batch.header);
  }
  return batch.bytes != 0 || ExecutePacketInternal<false>();
}

bool D3D12CommandProcessor::WriteRegisterRun(uint32_t packet) {
  // ExecutePacket has already consumed the header. Leave a word before
  // the physical wrap so the split-range handler retains the boundary.
  const uint32_t pos = reader_.read_offset();
  const uint32_t left = reader_.capacity() - pos;
  if (pos < 4 || left < 8) return false;
  const uint32_t bytes = 4 + std::min(left - 4, reader_.read_count());
  const RegisterRun run = RegisterRun::Consume(
      packet, reader_.buffer() + pos - 4, bytes,
      [this](uint32_t first, uint32_t* data, uint32_t words) {
        // Reuse all original write callbacks and cache invalidations.
        WriteRegisterRangeFromMem_WithKnownBound<0x2000, 0x4928>(
            first, data, words);
      });
  if (!run.packets) return false;
  reader_.AdvanceRead(run.bytes - 4);
  ++register_groups_;
  register_packets_ += run.packets;
  return true;
}

#define COMMAND_PROCESSOR D3D12CommandProcessor
#define XE_D3D12_PACKET_RUNS
#include "../pm4_command_processor_implement.h"
#undef XE_D3D12_PACKET_RUNS
#undef COMMAND_PROCESSOR
}  // namespace d3d12
}  // namespace gpu
}  // namespace xe
