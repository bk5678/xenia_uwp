/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */
#ifndef XENIA_GPU_D3D12_INDIRECT_COMMAND_H_
#define XENIA_GPU_D3D12_INDIRECT_COMMAND_H_

#include "xenia/gpu/d3d12/indirect_triangles.h"
#include "xenia/ui/d3d12/d3d12_api.h"

namespace xe::gpu::d3d12 {

// Also exercised with a D3D12 WARP device in the Windows tests.
inline HRESULT CreateTriangleSignature(ID3D12Device* device,
                                       ID3D12RootSignature* root,
                                       uint32_t mask,
                                       ID3D12CommandSignature** result) {
  static_assert(sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) == 5 * sizeof(uint32_t));
  D3D12_INDIRECT_ARGUMENT_DESC arguments[6] = {};
  if (mask >= IndirectTriangles::kMasks) return E_INVALIDARG;
  uint32_t n = 0;
  for (uint32_t i = 0; i != 5; ++i) {
    if (!(mask & (1u << i))) continue;
    arguments[n].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW;
    arguments[n++].ConstantBufferView.RootParameterIndex =
        IndirectTriangles::kSlots[i];
  }
  arguments[n++].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
  D3D12_COMMAND_SIGNATURE_DESC desc = {};
  desc.ByteStride = IndirectTriangles::Stride(mask);
  desc.NumArgumentDescs = n;
  desc.pArgumentDescs = arguments;
  return device->CreateCommandSignature(&desc, mask ? root : nullptr,
                                        IID_PPV_ARGS(result));
}

}  // namespace xe::gpu::d3d12
#endif  // XENIA_GPU_D3D12_INDIRECT_COMMAND_H_
