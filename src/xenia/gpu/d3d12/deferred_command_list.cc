/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2019 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/gpu/d3d12/deferred_command_list.h"

#include "xenia/base/assert.h"
#include "xenia/base/math.h"
#include "xenia/base/profiling.h"
#include "xenia/gpu/d3d12/d3d12_command_processor.h"
#include "xenia/gpu/gpu_flags.h"

namespace xe {
namespace gpu {
namespace d3d12 {

DeferredCommandList::DeferredCommandList(
    const D3D12CommandProcessor& command_processor, size_t initial_size)
    : command_processor_(command_processor) {
  command_stream_.reserve(initial_size / sizeof(uintmax_t));
}

void DeferredCommandList::Reset() {
  command_stream_.clear();
  indirect_span_ = {};
  indirect_buffer_ = nullptr;
  indirect_base_ = 0;
  triangle_tail_ = {};
  index_tail_ = {};
  pending_.count = 0;
}

bool DeferredCommandList::TryAppendIndirect(
    size_t published, const IndirectTriangles::Views& current,
    uint32_t changed, uint32_t n, uint32_t first) {
  if (!extend_indirect_ || pending_.count ||
      !indirect_span_.Adjacent(recorded_bytes(), published)) {
    return false;
  }
  // The command stream has a fixed base and each entry is uint64_t-aligned.
  // Its tail was written by OfferIndirectTriangles on this same thread.
  auto& args = *reinterpret_cast<IndirectArguments*>(
      command_stream_.data() + indirect_span_.begin +
      kCommandHeaderSizeElements * sizeof(uintmax_t));
  return indirect_partial_.Append(
      indirect_span_, args.mask, args.draws, args.last, current, changed, n,
      first, indirect_stats_,
      [this, published](const IndirectTriangles::Partial::Draw& draw,
                        uint32_t updates) {
        auto* record = WriteBoundTriangle(draw.count, draw.first, updates);
        for (uint32_t bits = draw.changed; bits; bits &= bits - 1) {
          const uint32_t k = uint32_t(std::countr_zero(bits));
          *record++ = draw.current[k] | IndirectTriangles::kSlots[k];
        }
        pending_.Add(triangle_tail_.begin, triangle_tail_.end, published,
                     draw.current, draw.changed);
      });
}

// Called on the producer after the last direct record has been completed.
// The replay thread may already own a prefix of the same command buffer.
void DeferredCommandList::OfferIndirectTriangles(
    ID3D12CommandSignature* const (&signatures)[IndirectTriangles::kMasks],
    size_t published, const IndirectTriangles::Views& current,
    uint32_t changed) {
  if (short_runs_ && pending_.count >= IndirectTriangles::kTail &&
      pending_.offsets[pending_.count] != triangle_tail_.begin) {
    FinishIndirectTail(signatures, published);
  }
  if (!pending_.Add(triangle_tail_.begin, triangle_tail_.end, published,
                    current, changed)) {
    if (short_runs_ && pending_.count >= IndirectTriangles::kTail &&
        (pending_.mask || pending_.count >= IndirectTriangles::kNoChanges)) {
      pending_last_ = current;
    }
    return;
  }
  PackIndirect(signatures[pending_.mask], published, current, false);
}

void DeferredCommandList::FinishIndirectTail(
    ID3D12CommandSignature* const (&signatures)[IndirectTriangles::kMasks],
    size_t published) {
  if (short_runs_ && pending_.count >= IndirectTriangles::kTail &&
      pending_.mask < IndirectTriangles::kMasks) {
    PackIndirect(signatures[pending_.mask], published, pending_last_, true);
  }
  pending_.count = 0;
}

void DeferredCommandList::PackIndirect(
    ID3D12CommandSignature* signature, size_t published,
    const IndirectTriangles::Views& current, bool tail) {
  constexpr size_t header = kCommandHeaderSizeElements * sizeof(uintmax_t);
  // A full group always fits. For short groups require actual space in
  // the unpublished records, including their root changes, before packing.
  static_assert(sizeof(IndirectArguments) + header <=
                IndirectTriangles::kNoChanges * (header + sizeof(uint64_t)));
  if (tail && !pending_.TailWorthPacking(
                  recorded_bytes(), published, header, sizeof(IndirectArguments))) {
    pending_.count = 0;
    return;
  }
  static_assert(sizeof(CommandHeader) == header);
  const uint32_t count = pending_.count;
  const uint32_t mask = pending_.mask;
  const size_t end = tail ? pending_.offsets[count] : recorded_bytes();
  IndirectTriangles::Arguments commands;
  uint32_t views = 0;
  const bool valid = signature && pending_.PackForUpload(
      command_stream_.data(), end, published, header, current, commands, views,
      tail);
  const size_t begin = pending_.offsets[0];
  pending_.count = 0;
  if (!valid) {
    ++indirect_stats_.fallbacks;
    return;
  }

  // The upload heap stays in GENERIC_READ (includes INDIRECT_ARGUMENT)
  // and is reclaimed only after this frame's fence, just like the CBVs.
  ID3D12Resource* buffer = nullptr;
  size_t offset = 0;
  const uint32_t bytes = IndirectTriangles::Stride(mask) * count;
  uint8_t* mapped = nullptr;
  if (extend_indirect_) {
    if (!indirect_span_.Fits(bytes)) {
      auto* storage = command_processor_.GetConstantBufferPool().Request(
          command_processor_.GetCurrentFrame(), IndirectTriangles::Span::kBytes,
          64, &indirect_buffer_, &indirect_base_, nullptr);
      indirect_span_.Install(indirect_buffer_ ? storage : nullptr);
      if (indirect_span_.data) ++indirect_stats_.spans;
    }
    if (indirect_span_.data) {
      buffer = indirect_buffer_;
      offset = indirect_base_ + indirect_span_.Aligned();
      mapped = indirect_span_.data + indirect_span_.Aligned();
    }
  }
  if (!mapped) {
    mapped = command_processor_.GetConstantBufferPool().Request(
        command_processor_.GetCurrentFrame(), bytes, 64, &buffer,
        &offset, nullptr);
  }
  if (!mapped || !buffer) {
    ++indirect_stats_.fallbacks;
    return;
  }
  std::memcpy(mapped, commands.data(), bytes);

  // The direct stream remains intact until the upload has succeeded.
  IndirectArguments args{signature, buffer, uint64_t(offset), current, mask,
                         count};
  if (tail) {
    // A barrier, another state change, or even a new triangle may follow.
    // Retain exactly the old extent as a padded record. Do not move the
    // following bytes or change any worker offsets.
    const uint32_t words =
        uint32_t((end - begin - header) / sizeof(uintmax_t));
    CommandHeader record{Command::kIndirectTriangles, words};
    auto* dst = command_stream_.data() + begin;
    std::memcpy(dst, &record, header);
    std::memcpy(dst + header, &args, sizeof(args));
    if (triangle_tail_.end <= end) triangle_tail_ = {};
    if (extend_indirect_ && indirect_span_.data) {
      // A sealed tail can never be extended or rewound.
      indirect_span_.Commit(0, 0, bytes);
    }
    ++indirect_stats_.tail_groups;
    indirect_stats_.triples += count == 3;
    indirect_stats_.quads += count == 4;
    indirect_stats_.tail_draws += count;
  } else {
    command_stream_.resize(begin);
    triangle_tail_ = {};
    std::memcpy(WriteCommand(Command::kIndirectTriangles, sizeof(args)), &args,
                sizeof(args));
    if (extend_indirect_ && indirect_span_.data) {
      indirect_span_.Commit(begin, recorded_bytes(), bytes);
    }
  }
  indirect_stats_.bytes += bytes;
  ++indirect_stats_.groups;
  if (IndirectTriangles::ShortSignature(mask, tail)) {
    ++indirect_stats_.small_groups;
    indirect_stats_.small_draws += count;
  }
  indirect_stats_.updates += views;
  indirect_stats_.restores += uint32_t(std::popcount(mask));
}

void DeferredCommandList::ExecuteRange(
    ID3D12GraphicsCommandList* command_list,
    ID3D12GraphicsCommandList1* command_list_1,
    ID3D12GraphicsCommandList2* command_list_2, size_t begin, size_t end,
    ID3D12PipelineState*& current_pipeline_state) {
#if XE_GPU_FINE_GRAINED_DRAW_SCOPES
  SCOPE_profile_cpu_f("gpu");
#endif  // XE_GPU_FINE_GRAINED_DRAW_SCOPES
  assert_true(begin <= end && end <= MAX_SIZEOF_COMMANDLIST);
  assert_true((begin | end) % sizeof(uintmax_t) == 0);
  const uintmax_t* stream =
      reinterpret_cast<const uintmax_t*>(command_stream_.data() + begin);
  size_t stream_remaining = (end - begin) / sizeof(uintmax_t);
  uint32_t skipped_restores = 0, tail_saved = 0;
  while (stream_remaining != 0) {
    const CommandHeader& header =
        *reinterpret_cast<const CommandHeader*>(stream);
    stream += kCommandHeaderSizeElements;
    stream_remaining -= kCommandHeaderSizeElements;
    switch (header.command) {
      case Command::kD3DClearDepthStencilView: {
        auto& args =
            *reinterpret_cast<const ClearDepthStencilViewHeader*>(stream);
        command_list->ClearDepthStencilView(
            args.depth_stencil_view, args.clear_flags, args.depth, args.stencil,
            args.num_rects,
            args.num_rects ? reinterpret_cast<const D3D12_RECT*>(&args + 1)
                           : nullptr);
      } break;
      case Command::kD3DClearRenderTargetView: {
        auto& args =
            *reinterpret_cast<const ClearRenderTargetViewHeader*>(stream);
        command_list->ClearRenderTargetView(
            args.render_target_view, args.color_rgba, args.num_rects,
            args.num_rects ? reinterpret_cast<const D3D12_RECT*>(&args + 1)
                           : nullptr);
      } break;
      case Command::kD3DClearUnorderedAccessViewUint: {
        auto& args =
            *reinterpret_cast<const ClearUnorderedAccessViewHeader*>(stream);
        command_list->ClearUnorderedAccessViewUint(
            args.view_gpu_handle_in_current_heap, args.view_cpu_handle,
            args.resource, args.values_uint, args.num_rects,
            args.num_rects ? reinterpret_cast<const D3D12_RECT*>(&args + 1)
                           : nullptr);
      } break;
      case Command::kD3DCopyBufferRegion: {
        auto& args =
            *reinterpret_cast<const D3DCopyBufferRegionArguments*>(stream);
        command_list->CopyBufferRegion(args.dst_buffer, args.dst_offset,
                                       args.src_buffer, args.src_offset,
                                       args.num_bytes);
      } break;
      case Command::kD3DCopyResource: {
        auto& args = *reinterpret_cast<const D3DCopyResourceArguments*>(stream);
        command_list->CopyResource(args.dst_resource, args.src_resource);
      } break;
      case Command::kCopyTexture: {
        auto& args = *reinterpret_cast<const CopyTextureArguments*>(stream);
        command_list->CopyTextureRegion(&args.dst, 0, 0, 0, &args.src, nullptr);
      } break;
      case Command::kD3DCopyTextureRegion: {
        auto& args =
            *reinterpret_cast<const D3DCopyTextureRegionArguments*>(stream);
        command_list->CopyTextureRegion(
            &args.dst, args.dst_x, args.dst_y, args.dst_z, &args.src,
            args.has_src_box ? &args.src_box : nullptr);
      } break;
      case Command::kD3DDispatch: {
        if (current_pipeline_state != nullptr) {
          auto& args = *reinterpret_cast<const D3DDispatchArguments*>(stream);
          command_list->Dispatch(args.thread_group_count_x,
                                 args.thread_group_count_y,
                                 args.thread_group_count_z);
        }
      } break;
      case Command::kIndirectTriangles: {
        const auto& args = *reinterpret_cast<const IndirectArguments*>(stream);
        // ExecuteIndirect clears the affected roots. A following record in
        // this same replay range may replace them before their first use.
        // Never inspect an unpublished byte or step across a command.
        uint32_t replace = 0;
        const size_t size = header.arguments_size_elements;
        if (args.mask && stream_remaining >= size + kCommandHeaderSizeElements) {
          const auto* next =
              reinterpret_cast<const CommandHeader*>(stream + size);
          const size_t at = size + kCommandHeaderSizeElements;
          if (next->arguments_size_elements <= stream_remaining - at) {
            if (next->command == Command::kBoundTriangle) {
              replace = IndirectTriangles::BoundWrites(
                  reinterpret_cast<const uint64_t*>(stream + at),
                  next->arguments_size_elements);
            } else if (next->command == Command::kIndirectTriangles &&
                       next->arguments_size_elements * sizeof(uintmax_t) >=
                           sizeof(IndirectArguments)) {
              const auto* following =
                  reinterpret_cast<const IndirectArguments*>(stream + at);
              replace = following->mask;
            }
          }
        }
        if (args.draws < IndirectTriangles::kDraws) {
          tail_saved += IndirectTriangles::TailCallsSaved(
              size + kCommandHeaderSizeElements, kCommandHeaderSizeElements,
              args.draws, args.mask, current_pipeline_state != nullptr);
        }
        skipped_restores += uint32_t(std::popcount(args.mask & replace));
        IndirectTriangles::Replay(command_list, args.signature, args.buffer,
                                  args.offset, args.last, args.mask & ~replace,
                                  current_pipeline_state != nullptr, args.draws);
      } break;
      case Command::kBoundTriangle: {
        static_assert(sizeof(uintmax_t) == sizeof(uint64_t));
        assert_true(header.arguments_size_elements >= 1 &&
                    header.arguments_size_elements <= 1 + BoundTriangle::kMaxBindings);
        BoundTriangle::Execute(
            command_list, reinterpret_cast<const uint64_t*>(stream),
            header.arguments_size_elements, current_pipeline_state != nullptr);
      } break;
      case Command::kD3DDrawIndexedInstanced: {
        if (current_pipeline_state != nullptr) {
          auto& args =
              *reinterpret_cast<const D3DDrawIndexedInstancedArguments*>(
                  stream);
          command_list->DrawIndexedInstanced(
              args.index_count_per_instance, args.instance_count,
              args.start_index_location, args.base_vertex_location,
              args.start_instance_location);
        }
      } break;
      case Command::kD3DDrawInstanced: {
        if (current_pipeline_state != nullptr) {
          auto& args =
              *reinterpret_cast<const D3DDrawInstancedArguments*>(stream);
          command_list->DrawInstanced(
              args.vertex_count_per_instance, args.instance_count,
              args.start_vertex_location, args.start_instance_location);
        }
      } break;
      case Command::kD3DBeginQuery: {
        auto& args = *reinterpret_cast<const D3DQueryArguments*>(stream);
        command_list->BeginQuery(args.query_heap, args.query_type,
                                 args.query_index);
      } break;
      case Command::kD3DEndQuery: {
        auto& args = *reinterpret_cast<const D3DQueryArguments*>(stream);
        command_list->EndQuery(args.query_heap, args.query_type,
                               args.query_index);
      } break;
      case Command::kD3DResolveQueryData: {
        auto& args =
            *reinterpret_cast<const D3DResolveQueryDataArguments*>(stream);
        command_list->ResolveQueryData(
            args.query_heap, args.query_type, args.start_index,
            args.query_count, args.destination_buffer, args.destination_offset);
      } break;
      case Command::kD3DIASetIndexBuffer: {
        auto view = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(stream);
        command_list->IASetIndexBuffer(
            view->Format != DXGI_FORMAT_UNKNOWN ? view : nullptr);
      } break;
      case Command::kD3DIASetPrimitiveTopology: {
        command_list->IASetPrimitiveTopology(
            *reinterpret_cast<const D3D12_PRIMITIVE_TOPOLOGY*>(stream));
      } break;
      case Command::kD3DIASetVertexBuffers: {
        static_assert(alignof(D3D12_VERTEX_BUFFER_VIEW) <= alignof(uintmax_t));
        auto& args =
            *reinterpret_cast<const D3DIASetVertexBuffersHeader*>(stream);
        command_list->IASetVertexBuffers(
            args.start_slot, args.num_views,
            reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(D3DIASetVertexBuffersHeader),
                          alignof(D3D12_VERTEX_BUFFER_VIEW))));
      } break;
      case Command::kD3DOMSetBlendFactor: {
        command_list->OMSetBlendFactor(reinterpret_cast<const FLOAT*>(stream));
      } break;
      case Command::kD3DOMSetRenderTargets: {
        auto& args =
            *reinterpret_cast<const D3DOMSetRenderTargetsArguments*>(stream);
        command_list->OMSetRenderTargets(
            args.num_render_target_descriptors, args.render_target_descriptors,
            args.rts_single_handle_to_descriptor_range ? true : false,
            args.depth_stencil ? &args.depth_stencil_descriptor : nullptr);
      } break;
      case Command::kD3DOMSetStencilRef: {
        command_list->OMSetStencilRef(*reinterpret_cast<const UINT*>(stream));
      } break;
      case Command::kD3DResourceBarrier: {
        static_assert(alignof(D3D12_RESOURCE_BARRIER) <= alignof(uintmax_t));
        command_list->ResourceBarrier(
            *reinterpret_cast<const UINT*>(stream),
            reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(
                reinterpret_cast<const uint8_t*>(stream) +
                xe::align(sizeof(UINT), alignof(D3D12_RESOURCE_BARRIER))));
      } break;
      case Command::kRSSetScissorRect: {
        command_list->RSSetScissorRects(
            1, reinterpret_cast<const D3D12_RECT*>(stream));
      } break;
      case Command::kRSSetViewport: {
        command_list->RSSetViewports(
            1, reinterpret_cast<const D3D12_VIEWPORT*>(stream));
      } break;
      case Command::kD3DSetComputeRoot32BitConstants: {
        auto args =
            reinterpret_cast<const SetRoot32BitConstantsHeader*>(stream);
        command_list->SetComputeRoot32BitConstants(
            args->root_parameter_index, args->num_32bit_values_to_set, args + 1,
            args->dest_offset_in_32bit_values);
      } break;
      case Command::kD3DSetGraphicsRoot32BitConstants: {
        auto args =
            reinterpret_cast<const SetRoot32BitConstantsHeader*>(stream);
        command_list->SetGraphicsRoot32BitConstants(
            args->root_parameter_index, args->num_32bit_values_to_set, args + 1,
            args->dest_offset_in_32bit_values);
      } break;
      case Command::kD3DSetComputeRootConstantBufferView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetComputeRootConstantBufferView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kD3DSetGraphicsRootConstantBufferView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetGraphicsRootConstantBufferView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kD3DSetComputeRootDescriptorTable: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorTableArguments*>(stream);
        command_list->SetComputeRootDescriptorTable(args.root_parameter_index,
                                                    args.base_descriptor);
      } break;
      case Command::kD3DSetGraphicsRootDescriptorTable: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorTableArguments*>(stream);
        command_list->SetGraphicsRootDescriptorTable(args.root_parameter_index,
                                                     args.base_descriptor);
      } break;
      case Command::kD3DSetComputeRootShaderResourceView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetComputeRootShaderResourceView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kD3DSetGraphicsRootShaderResourceView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetGraphicsRootShaderResourceView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kD3DSetComputeRootSignature: {
        command_list->SetComputeRootSignature(
            *reinterpret_cast<ID3D12RootSignature* const*>(stream));
      } break;
      case Command::kD3DSetGraphicsRootSignature: {
        command_list->SetGraphicsRootSignature(
            *reinterpret_cast<ID3D12RootSignature* const*>(stream));
      } break;
      case Command::kD3DSetComputeRootUnorderedAccessView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetComputeRootUnorderedAccessView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kD3DSetGraphicsRootUnorderedAccessView: {
        auto& args =
            *reinterpret_cast<const SetRootDescriptorArguments*>(stream);
        command_list->SetGraphicsRootUnorderedAccessView(
            args.root_parameter_index, args.buffer_location);
      } break;
      case Command::kSetDescriptorHeaps: {
        auto& args =
            *reinterpret_cast<const SetDescriptorHeapsArguments*>(stream);
        UINT num_descriptor_heaps = 0;
        ID3D12DescriptorHeap* descriptor_heaps[2];
        if (args.cbv_srv_uav_descriptor_heap != nullptr) {
          descriptor_heaps[num_descriptor_heaps++] =
              args.cbv_srv_uav_descriptor_heap;
        }
        if (args.sampler_descriptor_heap != nullptr) {
          descriptor_heaps[num_descriptor_heaps++] =
              args.sampler_descriptor_heap;
        }
        command_list->SetDescriptorHeaps(num_descriptor_heaps,
                                         descriptor_heaps);
      } break;
      case Command::kD3DSetPipelineState: {
        current_pipeline_state =
            *reinterpret_cast<ID3D12PipelineState* const*>(stream);
        if (current_pipeline_state) {
          command_list->SetPipelineState(current_pipeline_state);
        }
      } break;
      case Command::kSetPipelineStateHandle: {
        current_pipeline_state = command_processor_.GetD3D12PipelineByHandle(
            *reinterpret_cast<void* const*>(stream));
        if (current_pipeline_state) {
          command_list->SetPipelineState(current_pipeline_state);
        }
      } break;
      case Command::kD3DSetSamplePositions: {
        if (command_list_1 != nullptr) {
          auto& args =
              *reinterpret_cast<const D3DSetSamplePositionsArguments*>(stream);
          command_list_1->SetSamplePositions(
              args.num_samples_per_pixel, args.num_pixels,
              (args.num_samples_per_pixel && args.num_pixels)
                  ? const_cast<D3D12_SAMPLE_POSITION*>(args.sample_positions)
                  : nullptr);
        }
      } break;
      case Command::kD3DWriteBufferImmediate: {
        if (command_list_2 != nullptr) {
          auto& args =
              *reinterpret_cast<const D3DWriteBufferImmediateArguments*>(
                  stream);
          D3D12_WRITEBUFFERIMMEDIATE_PARAMETER param;
          param.Dest = args.dest;
          param.Value = args.value;
          D3D12_WRITEBUFFERIMMEDIATE_MODE mode =
              D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;
          command_list_2->WriteBufferImmediate(1, &param, &mode);
        }
      } break;
      default:
        assert_unhandled_case(header.command);
        break;
    }
    stream += header.arguments_size_elements;
    stream_remaining -= header.arguments_size_elements;
  }
  if (tail_saved) {
    tail_saved_.fetch_add(tail_saved, std::memory_order_relaxed);
  }
  if (skipped_restores) {
    skipped_restores_.fetch_add(skipped_restores, std::memory_order_relaxed);
  }
}

void* DeferredCommandList::WriteCommand(Command command,
                                        size_t arguments_size_bytes) {
  size_t arguments_size_elements =
      round_up(arguments_size_bytes, sizeof(uintmax_t), false);

  size_t offset = command_stream_.size();
  constexpr size_t kCommandHeaderSizeBytes =
      kCommandHeaderSizeElements * sizeof(uintmax_t);
  command_stream_.resize(offset + kCommandHeaderSizeBytes +
                         arguments_size_elements);
  CommandHeader& header =
      *reinterpret_cast<CommandHeader*>(command_stream_.data() + offset);
  header.command = command;
  header.arguments_size_elements =
      uint32_t(arguments_size_elements) / sizeof(uintmax_t);
  return command_stream_.data() + (offset + kCommandHeaderSizeBytes);
}

}  // namespace d3d12
}  // namespace gpu
}  // namespace xe
