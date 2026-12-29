// Windows D3D12 runtime test. WARP is used to compare pixels, not to estimate
// the frame rate of a physical console.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "xenia/gpu/d3d12/indirect_command.h"

namespace {
using Microsoft::WRL::ComPtr;
using Batch = xe::gpu::d3d12::IndirectTriangles;
using xe::gpu::d3d12::CreateTriangleSignature;
constexpr UINT kRows = 64;
constexpr UINT kWidth = 288;
constexpr UINT kHeight = kRows * 8;
constexpr UINT kPitch = 1280;
constexpr UINT kIndex = 0x4000;
constexpr UINT kArgs = 0x5000;
constexpr UINT kImageBytes = kHeight * kPitch;
constexpr DXGI_FORMAT kFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
static_assert(kArgs + kRows * sizeof(Batch::Arguments) <= 65536);
static_assert(kIndex + 54 <= kArgs);

void Check(HRESULT hr, int line) {
  if (FAILED(hr)) {
    std::fprintf(stderr, "D3D12 test failure line %d, HRESULT %08x\n",
                 line, unsigned(hr));
    std::exit(1);
  }
}
#define CHECK_HR(expr) Check((expr), __LINE__)

const char kShader[] = R"(
cbuffer Fetch : register(b0) { float4 a; };
cbuffer Vertex : register(b1) { float4 b; };
cbuffer Pixel : register(b2) { float4 c; };
cbuffer SystemData : register(b5) { float4 d; };
cbuffer LoopData : register(b6) { float4 e; };
float4 VS(uint id : SV_VertexID) : SV_Position {
  uint v = id % 3;
  float x = -1.0 + (float(id / 3) + 0.5) * (2.0 / 9.0);
  return float4(x + (v == 0 ? -0.09 : v == 1 ? 0.09 : 0.0),
                v == 2 ? 0.92 : -0.92, 0.5, 1.0);
}
float4 PS() : SV_Target {
  return float4(a.x * 0.25 + b.x * 0.5, c.x, d.x, e.x);
}
)";

ComPtr<ID3DBlob> Compile(const char* entry, const char* target) {
  ComPtr<ID3DBlob> shader, errors;
  HRESULT hr = D3DCompile(kShader, sizeof(kShader) - 1, nullptr, nullptr,
                           nullptr, entry, target, 0, 0, &shader, &errors);
  if (FAILED(hr) && errors) {
    std::fputs(static_cast<const char*>(errors->GetBufferPointer()), stderr);
  }
  CHECK_HR(hr);
  return shader;
}

ComPtr<ID3D12Resource> Buffer(ID3D12Device* device, UINT size,
                              D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state) {
  D3D12_HEAP_PROPERTIES properties{};
  properties.Type = heap;
  properties.CreationNodeMask = properties.VisibleNodeMask = 1;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size;
  desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ComPtr<ID3D12Resource> resource;
  CHECK_HR(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE,
                                           &desc, state, nullptr,
                                           IID_PPV_ARGS(&resource)));
  return resource;
}

void Run() {
  ComPtr<IDXGIFactory4> factory;
  ComPtr<IDXGIAdapter> warp;
  ComPtr<ID3D12Device> device;
  CHECK_HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
  CHECK_HR(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)));
  CHECK_HR(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0,
                              IID_PPV_ARGS(&device)));

  D3D12_ROOT_PARAMETER parameters[7]{};
  for (UINT i = 0; i < 7; ++i) {
    parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameters[i].Descriptor.ShaderRegister = i;
    parameters[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }
  D3D12_ROOT_SIGNATURE_DESC rs{};
  rs.NumParameters = 7;
  rs.pParameters = parameters;
  rs.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
  ComPtr<ID3DBlob> blob;
  CHECK_HR(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1,
                                       &blob, nullptr));
  ComPtr<ID3D12RootSignature> root;
  CHECK_HR(device->CreateRootSignature(0, blob->GetBufferPointer(),
                                        blob->GetBufferSize(), IID_PPV_ARGS(&root)));
  ComPtr<ID3D12CommandSignature> signatures[Batch::kMasks];
  for (UINT mask = 0; mask < Batch::kMasks; ++mask) {
    CHECK_HR(CreateTriangleSignature(device.Get(), root.Get(), mask,
                                      signatures[mask].GetAddressOf()));
  }
  auto vs = Compile("VS", "vs_5_0");
  auto ps = Compile("PS", "ps_5_0");
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pipeline{};
  pipeline.pRootSignature = root.Get();
  pipeline.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
  pipeline.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
  pipeline.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pipeline.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pipeline.RasterizerState.DepthClipEnable = TRUE;
  auto& blend = pipeline.BlendState.RenderTarget[0];
  blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
  blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
  blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
  blend.LogicOp = D3D12_LOGIC_OP_NOOP;
  blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pipeline.SampleMask = UINT_MAX;
  pipeline.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pipeline.NumRenderTargets = 1;
  pipeline.RTVFormats[0] = kFormat;
  pipeline.SampleDesc.Count = 1;
  ComPtr<ID3D12PipelineState> pso;
  CHECK_HR(device->CreateGraphicsPipelineState(&pipeline, IID_PPV_ARGS(&pso)));

  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  hd.NumDescriptors = 1;
  ComPtr<ID3D12DescriptorHeap> heap;
  CHECK_HR(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
  const auto rtv = heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_HEAP_PROPERTIES properties{};
  properties.Type = D3D12_HEAP_TYPE_DEFAULT;
  properties.CreationNodeMask = properties.VisibleNodeMask = 1;
  D3D12_RESOURCE_DESC tex{};
  tex.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  tex.Width = kWidth;
  tex.Height = kHeight;
  tex.DepthOrArraySize = tex.MipLevels = tex.SampleDesc.Count = 1;
  tex.Format = kFormat;
  tex.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  ComPtr<ID3D12Resource> output;
  CHECK_HR(device->CreateCommittedResource(
      &properties, D3D12_HEAP_FLAG_NONE, &tex,
      D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&output)));
  device->CreateRenderTargetView(output.Get(), nullptr, rtv);
  auto upload = Buffer(device.Get(), 65536, D3D12_HEAP_TYPE_UPLOAD,
                       D3D12_RESOURCE_STATE_GENERIC_READ);
  auto readback = Buffer(device.Get(), 2 * kImageBytes, D3D12_HEAP_TYPE_READBACK,
                         D3D12_RESOURCE_STATE_COPY_DEST);
  const uint64_t base = upload->GetGPUVirtualAddress();
  D3D12_RANGE empty{};
  void* dest = nullptr;
  CHECK_HR(upload->Map(0, &empty, &dest));
  auto* bytes = static_cast<uint8_t*>(dest);
  uint16_t indices[27]{};
  for (uint16_t i = 0; i < 27; ++i) indices[i] = i;
  std::memcpy(bytes + kIndex, indices, sizeof(indices));
  for (UINT j = 0; j < 5; ++j) {
    for (UINT i = 0; i < 8; ++i) {
      float data[] = {float(17 + 23 * i + 3 * j) / 255.0f, 0, 0, 1};
      std::memcpy(bytes + (8 * j + i) * 256, data, sizeof(data));
    }
  }
  std::array<std::array<Batch::Views, Batch::kDraws>, kRows> rows{};
  // Exercise every signature twice, including draw-only and all roots.
  for (UINT r = 0; r < kRows; ++r) {
    const UINT mask = r & 31;
    Batch::Views views{};
    std::array<uint64_t, Batch::kDraws * 7> records{};
    Batch::Pending pending;
    size_t cursor = 0;
    for (UINT i = 0; i < Batch::kDraws; ++i) {
      const size_t start = cursor;
      records[cursor++] = 0;
      records[cursor++] = 3 | (uint64_t(i * 3) << 32);
      const UINT writes = i == (r / 32) * 7 ? mask : ((r + 3 * i) & mask);
      for (UINT j = 0; j < 5; ++j) {
        if (!i || (writes & (1u << j))) {
          views[j] = base + (8 * j + ((r + i) & 7)) * 256;
        }
        if (writes & (1u << j)) {
          records[cursor++] = views[j] | Batch::kSlots[j];
        }
      }
      rows[r][i] = views;
      assert(pending.Add(start * 8, cursor * 8, 0, views, writes) ==
             (i + 1 == Batch::kDraws));
    }
    assert(pending.mask == mask);
    Batch::Arguments payload;
    UINT updates = 0;
    assert(pending.Pack(reinterpret_cast<const uint8_t*>(records.data()),
                        cursor * 8, 0, 8, views, payload, updates));
    std::memcpy(bytes + kArgs + r * sizeof(payload), payload.data(),
                Batch::Size(mask));
  }
  upload->Unmap(0, nullptr);

  D3D12_COMMAND_QUEUE_DESC q{};
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> cmd;
  CHECK_HR(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
  CHECK_HR(device->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&allocator)));
  CHECK_HR(device->CreateCommandList(0, q.Type, allocator.Get(), pso.Get(),
                                     IID_PPV_ARGS(&cmd)));
  cmd->SetGraphicsRootSignature(root.Get());
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  const D3D12_INDEX_BUFFER_VIEW ib{base + kIndex, sizeof(indices), DXGI_FORMAT_R16_UINT};
  cmd->IASetIndexBuffer(&ib);
  D3D12_RECT clip{0, 0, LONG(kWidth), LONG(kHeight)};
  cmd->RSSetScissorRects(1, &clip);
  const float clear[4]{};
  for (UINT path = 0; path < 2; ++path) {
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    cmd->ClearRenderTargetView(rtv, clear, 0, nullptr);
    for (UINT r = 0; r < kRows; ++r) {
      D3D12_VIEWPORT vp{0, float(r * 8), float(kWidth), 8, 0, 1};
      cmd->RSSetViewports(1, &vp);
      if (path) {
        const UINT mask = r & 31;
        for (UINT j = 0; j < 5; ++j) {
          cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[r][0][j]);
        }
        Batch::Replay(cmd.Get(), signatures[mask].Get(), upload.Get(),
                      kArgs + r * sizeof(Batch::Arguments),
                      rows[r].back(), mask, true);
      } else {
        for (UINT i = 0; i < Batch::kDraws; ++i) {
          for (UINT j = 0; j < 5; ++j) {
            cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[r][i][j]);
          }
          cmd->DrawIndexedInstanced(3, 1, i * 3, 0, 0);
        }
      }
      // A ninth direct draw must inherit all five final views.
      cmd->DrawIndexedInstanced(3, 1, 24, 0, 0);
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = output.Get();
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cmd->ResourceBarrier(1, &barrier);
    D3D12_TEXTURE_COPY_LOCATION from{}, to{};
    from.pResource = output.Get();
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.pResource = readback.Get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Offset = path * kImageBytes;
    to.PlacedFootprint.Footprint = {kFormat, kWidth, kHeight, 1, kPitch};
    cmd->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    if (!path) {
      barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
      barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
      cmd->ResourceBarrier(1, &barrier);
    }
  }
  CHECK_HR(cmd->Close());
  ID3D12CommandList* lists[] = {cmd.Get()};
  queue->ExecuteCommandLists(1, lists);
  ComPtr<ID3D12Fence> fence;
  CHECK_HR(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  HANDLE done = CreateEvent(nullptr, FALSE, FALSE, nullptr);
  assert(done);
  CHECK_HR(queue->Signal(fence.Get(), 1));
  CHECK_HR(fence->SetEventOnCompletion(1, done));
  assert(WaitForSingleObject(done, 30000) == WAIT_OBJECT_0);
  CloseHandle(done);
  CHECK_HR(device->GetDeviceRemovedReason());
  void* result = nullptr;
  CHECK_HR(readback->Map(0, nullptr, &result));
  auto* reference = static_cast<const uint8_t*>(result);
  auto* batched = reference + kImageBytes;
  for (UINT y = 0; y < kHeight; ++y) {
    assert(!std::memcmp(reference + y * kPitch, batched + y * kPitch, kWidth * 4));
  }
  for (UINT r = 0; r < kRows; ++r) {
    auto* row = batched + (r * 8 + 4) * kPitch;
    for (UINT x = 0; x < 9; ++x) {
      auto* center = row + (32 * x + 16) * 4;
      const auto& views = rows[r][x < 8 ? x : 7];
      for (UINT j = 2; j < 5; ++j) {
        UINT value = UINT((views[j] - base) / 256) & 7;
        assert(center[j - 1] == 17 + 23 * value + 3 * j);
      }
      if (x == 8) assert(!std::memcmp(center, center - 128, 4));
    }
  }
  readback->Unmap(0, &empty);
  std::puts("PASS indirect D3D12 WARP, 147456 identical pixels, 64 inherited draws, 32 signatures");
}
}  // namespace
int main() { Run(); }
