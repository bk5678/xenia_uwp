// Windows D3D12 runtime test. WARP is used to compare pixels, not to estimate
// the frame rate of a physical console.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "xenia/gpu/d3d12/indirect_command.h"
#include "xenia/gpu/geometry_index.h"
#include "xenia/gpu/d3d12/bound_triangle.h"

namespace {
using Microsoft::WRL::ComPtr;
using Batch = xe::gpu::d3d12::IndirectTriangles;
using xe::gpu::d3d12::CreateTriangleSignature;
constexpr UINT kRows = 320;
constexpr UINT kColumns = Batch::kMaxDraws + 1;
static_assert(kColumns == 129);  // Matches kShader.
constexpr UINT kWidth = kColumns * 16;
constexpr UINT kHeight = kRows * 8;
constexpr UINT kPitch = (4 * kWidth + 255) & ~255u;
constexpr UINT kIndex = 0x4000;
constexpr UINT kArgs = 0x5000;
constexpr UINT kImageBytes = kHeight * kPitch;
constexpr DXGI_FORMAT kFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
constexpr UINT kUploadBytes = kArgs + kRows * Batch::Span::kBytes;
static_assert(kIndex + 3 * kColumns * sizeof(uint16_t) <= kArgs);

constexpr UINT Draws(UINT row) {
  if (row < 32) return Batch::kDraws;
  if (row < 64) return Batch::kDraws + 1 + row % 7;
  if (row < 96) return Batch::kMaxDraws;
  if (row < 192) return 5 + (row - 96) / Batch::kMasks;
  // Two patterns on three and four draws, with all 32 signatures.
  return 3 + ((row / Batch::kMasks) & 1);
}

// Keep one complete set of CPU-side records for each signature and
// schedule. Neither timing path can read back the mapped upload heap.
struct Source {
  Batch::Pending pending;
  std::array<uint64_t, Batch::kDraws * 7> words{};
  __declspec(noinline) void Prepare(uint8_t* destination, const Batch::Views& last,
                                    bool specialize) const {
    Batch::Arguments out;
    const auto* records = reinterpret_cast<const uint8_t*>(words.data());
    UINT updates = 0;
    const UINT n = pending.count;
    const bool tail = n < Batch::kDraws;
    const size_t bytes = pending.offsets[n];
    const bool ok = specialize
        ? pending.PackForUpload(records, bytes, 0, 8, last, out, updates, tail)
        : pending.Pack(records, bytes, 0, 8, last, out, updates, tail);
    assert(ok);
    std::memcpy(destination, out.data(), n * Batch::Stride(pending.mask));
  }
};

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
  float x = -1.0 + (float(id / 3) + 0.5) * (2.0 / 129.0);
  return float4(x + (v == 0 ? -0.006 : v == 1 ? 0.006 : 0.0),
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
  auto upload = Buffer(device.Get(), kUploadBytes, D3D12_HEAP_TYPE_UPLOAD,
                       D3D12_RESOURCE_STATE_GENERIC_READ);
  auto readback = Buffer(device.Get(), 3 * kImageBytes, D3D12_HEAP_TYPE_READBACK,
                         D3D12_RESOURCE_STATE_COPY_DEST);
  const uint64_t base = upload->GetGPUVirtualAddress();
  D3D12_RANGE empty{};
  void* dest = nullptr;
  CHECK_HR(upload->Map(0, &empty, &dest));
  auto* bytes = static_cast<uint8_t*>(dest);
  uint16_t indices[kColumns * 3]{};
  for (uint16_t i = 0; i < kColumns * 3; ++i) indices[i] = i;
  std::memcpy(bytes + kIndex, indices, sizeof(indices));
  for (UINT j = 0; j < 5; ++j) {
    for (UINT i = 0; i < 8; ++i) {
      float data[] = {float(17 + 23 * i + 3 * j) / 255.0f, 0, 0, 1};
      std::memcpy(bytes + (8 * j + i) * 256, data, sizeof(data));
    }
  }
  std::vector<std::array<Batch::Views, Batch::kMaxDraws>> rows(kRows);
  std::vector<Source> sources(kRows);
  // Every signature with one full block, a partial extension and 128 draws.
  for (UINT r = 0; r < kRows; ++r) {
    const UINT mask = r & 31;
    Batch::Views views{};
    auto& records = sources[r].words;
    auto& pending = sources[r].pending;
    size_t cursor = 0;
    const UINT initial = Draws(r) < Batch::kDraws ? Draws(r) : Batch::kDraws;
    for (UINT i = 0; i < initial; ++i) {
      const size_t start = cursor;
      records[cursor++] = 0;
      records[cursor++] = 3 | (uint64_t(i * 3) << 32);
      const UINT writes = (r >= 256 || i == ((r / 32) & 1) * (initial - 1))
                              ? mask : ((r + 3 * i) & mask);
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
    assert(pending.PackForUpload(reinterpret_cast<const uint8_t*>(records.data()),
                        cursor * 8, 0, 8, views, payload, updates,
                        initial < Batch::kDraws));
    Batch::Span page;
    page.Install(bytes + kArgs + r * Batch::Span::kBytes);
    const UINT packed_bytes = Batch::Stride(mask) * initial;
    std::memcpy(page.data, payload.data(), packed_bytes);
    page.Commit(0, 8, packed_bytes);
    auto last = views;
    uint32_t count = initial;
    for (UINT i = Batch::kDraws; i < Draws(r); ++i) {
      const UINT writes = (r + 3 * i) & mask;
      for (UINT j = 0; j < 5; ++j) {
        if (writes & (1u << j)) {
          views[j] = base + (8 * j + ((r + i) & 7)) * 256;
        }
      }
      rows[r][i] = views;
      assert(page.Append(mask, count, last, views, writes, 3, i * 3));
    }
    assert(count == Draws(r) && page.used == count * Batch::Stride(mask));
  }
  upload->Unmap(0, nullptr);

  // Use a different permutation in the transient buffer. Incorrect rebasing
  // or an omitted restore must move visible triangles. Offset the first
  // index by a halfword and place the guest list well away from zero.
  using xe::gpu::GeometryIndex;
  using xe::gpu::GeometryGaps;
  constexpr UINT first = 0x379;
  auto rebase = [](UINT i) { return 1 + ((73 * i + 11) % kColumns) * 3; };
  std::array<uint16_t, 2048> second{};
  for (UINT i = 0; i < kColumns; ++i) {
    std::memcpy(&second[rebase(i)], indices + 3 * i, 6);
  }
  auto dynamic = Buffer(device.Get(), 8192, D3D12_HEAP_TYPE_UPLOAD,
                        D3D12_RESOURCE_STATE_GENERIC_READ);
  auto shared = Buffer(device.Get(), 16384, D3D12_HEAP_TYPE_DEFAULT,
                       D3D12_RESOURCE_STATE_COPY_DEST);
  void* mapped = nullptr;
  CHECK_HR(dynamic->Map(0, &empty, &mapped));
  GeometryGaps holes;
  GeometryIndex capture[2];
  uint32_t continued = 0;
  uint32_t addresses[] = {first * 1024, 32};
  uint32_t lengths[] = {1024, 4};
  holes.spans[0] = {first, 1};
  holes.pages = holes.count = 1;
  for (UINT lane = 0; lane < 2; ++lane) {
    // Adjacent records use different suballocations. Give them independent
    // guest offsets and index layouts to catch a stale first-index offset.
    capture[lane].Begin(true);
    addresses[0] = (first + lane) * 1024;
    holes.spans[0] = {first + lane, 1};
    assert(capture[lane].Stage(holes, addresses, lengths, 2, 1, 2,
        [&](UINT size, GeometryIndex::Region& region) {
          assert(size == 4096);
          region = {dynamic->GetGPUVirtualAddress(), 8192, 4096 * lane};
          return static_cast<uint8_t*>(mapped) + 4096 * lane;
        }, [&](UINT base, UINT size) {
          assert(base == (first + lane) * 4096 && size == 4096);
          return reinterpret_cast<uint8_t*>(second.data());
        }));
    std::rotate(second.rbegin(), second.rbegin() + 7, second.rend());
  }
  dynamic->Unmap(0, nullptr);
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
  auto transition = [&](bool readable) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = shared.Get();
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_INDEX_BUFFER |
                              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (!readable) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    cmd->ResourceBarrier(1, &b);
  };
  cmd->CopyBufferRegion(shared.Get(), 0, upload.Get(), kIndex, sizeof(indices));
  transition(true);
  const D3D12_INDEX_BUFFER_VIEW ib{shared->GetGPUVirtualAddress(), 16384, DXGI_FORMAT_R16_UINT};
  auto bind = [&](uint64_t address, UINT size) {
    D3D12_INDEX_BUFFER_VIEW view{address, size, DXGI_FORMAT_R16_UINT};
    cmd->IASetIndexBuffer(&view);
  };
  cmd->IASetIndexBuffer(&ib);
  // Emulate deferred records for the two IA calls. Flush at every other
  // observer, including the publication test and the inherited final draw.
  xe::gpu::IndexViewTail tail;
  bool pending_restore = false;
  size_t cursor = 0, published = 0;
  auto flush = [&]() {
    if (pending_restore) bind(ib.BufferLocation, ib.SizeInBytes);
    tail = {};
    pending_restore = false;
  };
  auto stage_bind = [&](uint64_t address, UINT size, bool restoring) {
    if (restoring) {
      assert(address == ib.BufferLocation && size == ib.SizeInBytes);
      tail.Restore(cursor, cursor + 24);
      cursor += 24;
      pending_restore = true;
      return;
    }
    if (tail.Enter(address, size, cursor, published, [&](size_t pos) {
          assert(pos >= published && pending_restore);
          pending_restore = false;
          cursor = pos;
        })) {
      ++continued;
    } else {
      if (pending_restore) bind(ib.BufferLocation, ib.SizeInBytes);
      pending_restore = false;
      bind(address, size);
      cursor += 24;
    }
  };
  D3D12_RECT clip{0, 0, LONG(kWidth), LONG(kHeight)};
  cmd->RSSetScissorRects(1, &clip);
  const float clear[4]{};
  for (UINT path = 0; path < 3; ++path) {
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    cmd->ClearRenderTargetView(rtv, clear, 0, nullptr);
    for (UINT r = 0; r < kRows; ++r) {
      D3D12_VIEWPORT vp{0, float(r * 8), float(kWidth), 8, 0, 1};
      cmd->RSSetViewports(1, &vp);
      if (path == 1 || (path == 2 && (r % 4) == 3)) {
        const UINT mask = r & 31;
        for (UINT j = 0; j < 5; ++j) {
          cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[r][0][j]);
        }
        // Also exercise a following direct draw that overwrites only
        // some roots. The rest must still be inherited from this group.
        const UINT override_mask = r >= 96 ? (0x15u ^ (r >> 5)) & mask : 0;
        uint64_t following[6] = {0};
        UINT words = 1;
        for (UINT j = 0; j < 5; ++j) {
          if (override_mask & (1u << j)) {
            following[words++] = rows[r][Draws(r) - 1][j] | Batch::kSlots[j];
          }
        }
        const UINT replaced = Batch::BoundWrites(following, words);
        assert(replaced == override_mask);
        Batch::Replay(cmd.Get(), signatures[mask].Get(), upload.Get(),
                      kArgs + r * Batch::Span::kBytes,
                      rows[r][Draws(r) - 1], mask & ~replaced, true, Draws(r));
        for (UINT i = 1; i < words; ++i) {
          cmd->SetGraphicsRootConstantBufferView(
              UINT(following[i] & 255), following[i] & ~uint64_t(255));
        }
      } else {
        for (UINT i = 0; i < Draws(r); ++i) {
          for (UINT j = 0; j < 5; ++j) {
            cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[r][i][j]);
          }
          if (path == 2 && ((i + r) % 3)) {
            UINT lane = i & 1;
            if (!(i % 13)) published = cursor;
            assert(capture[lane].Draw(ib.BufferLocation, ib.SizeInBytes,
                (first + lane) * 4096 + 2 * (rebase(i) + 7 * lane), 3,
                stage_bind, [&](UINT offset) {
                  cmd->DrawIndexedInstanced(3, 1, offset / 2, 0, 0);
                  cursor += 32;
                  return true;
                }));
          } else {
            flush();
            cmd->DrawIndexedInstanced(3, 1, i * 3, 0, 0);
          }
        }
      }
      flush();
      // A final direct draw must inherit all five final views.
      cmd->DrawIndexedInstanced(3, 1, Draws(r) * 3, 0, 0);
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
    if (path < 2) {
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
    assert(!std::memcmp(reference + y * kPitch,
                        batched + kImageBytes + y * kPitch, kWidth * 4));
  }
  for (UINT r = 0; r < kRows; ++r) {
    auto* row = batched + (r * 8 + 4) * kPitch;
    for (UINT x = 0; x <= Draws(r); ++x) {
      auto* center = row + (16 * x + 8) * 4;
      const auto& views = rows[r][x < Draws(r) ? x : x - 1];
      for (UINT j = 2; j < 5; ++j) {
        UINT value = UINT((views[j] - base) / 256) & 7;
        assert(center[j - 1] == 17 + 23 * value + 3 * j);
      }
      if (x == Draws(r)) assert(!std::memcmp(center, center - 64, 4));
    }
  }
  readback->Unmap(0, &empty);
  const UINT staged = capture[0].stats.draws + capture[1].stats.draws;
  assert(staged > 2000 && continued > 500);
  std::printf("PASS index D3D12 WARP %u pixels %u temporary draws %u continued, mixed indirect and shared bindings\n",
              kWidth * kHeight, staged, continued);

  // Isolate native D3D12 recording overhead. The rendered pixel comparison
  // above is independent. These timed lists are never submitted and do not
  // measure GPU time, presentation, console speed or game frame rate.
  constexpr UINT repeats = 1024;
  // Compare recording alone with the sum of packing, copying into real
  // upload memory and recording. Lists are closed but never submitted.
  // This deliberately charges all work to one thread with no overlap.
  enum Mode { kDirect, kPrepared, kGeneric, kSmall };
  auto scratch = Buffer(device.Get(), repeats * sizeof(Batch::Arguments),
                        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  void* mapping = nullptr;
  CHECK_HR(scratch->Map(0, &empty, &mapping));
  auto* target = static_cast<uint8_t*>(mapping);
  std::memset(target, 0, repeats * sizeof(Batch::Arguments));
  auto measure = [&](UINT r, Mode mode) {
    const UINT mask = r & 31, draws = Draws(r);
    CHECK_HR(allocator->Reset());
    CHECK_HR(cmd->Reset(allocator.Get(), pso.Get()));
    cmd->SetGraphicsRootSignature(root.Get());
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cmd->IASetIndexBuffer(&ib);
    cmd->RSSetScissorRects(1, &clip);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, float(r * 8), float(kWidth), 8, 0, 1};
    cmd->RSSetViewports(1, &vp);
    std::array<UINT, Batch::kDraws> writes{};
    for (UINT i = 0; i < draws; ++i) {
      writes[i] = (r >= 256 || i == ((r / 32) & 1) * (draws - 1))
                      ? mask : ((r + 3 * i) & mask);
    }
    for (UINT j = 0; j < 5; ++j) {
      cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[r][0][j]);
    }
    // The first draw resets every signature root on each repetition.
    // These rows always have a full first write.
    assert(writes[0] == mask);
    const auto& source = sources[r];
    const auto& pending = source.pending;
    assert(pending.count == draws);
    const UINT stride = (Batch::Stride(mask) * draws + 63u) & ~63u;
    const auto t = std::chrono::steady_clock::now();
    for (UINT i = 0; i < repeats; ++i) {
      if (mode == kGeneric || mode == kSmall) {
        source.Prepare(target + i * stride, rows[r][draws - 1], mode == kSmall);
        Batch::Replay(cmd.Get(), signatures[mask].Get(), scratch.Get(),
                      i * stride, rows[r][draws - 1], mask, true, draws);
      } else if (mode == kPrepared) {
        Batch::Replay(cmd.Get(), signatures[mask].Get(), upload.Get(),
                      kArgs + r * Batch::Span::kBytes, rows[r][draws - 1],
                      mask, true, draws);
      } else {
        for (UINT k = 0; k < draws; ++k) {
          const auto begin = pending.offsets[k] / 8;
          const auto words = (pending.offsets[k + 1] / 8) - begin - 1;
          xe::gpu::d3d12::BoundTriangle::Execute(
              cmd.Get(), source.words.data() + begin + 1, UINT(words), true);
        }
      }
    }
    const double ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t).count() / repeats;
    CHECK_HR(cmd->Close());
    return ns;
  };
  // Measure all 32 view masks for each short length and the full eight.
  for (UINT index = 0; index < 256; ++index) {
    const UINT row = index < 128 ? (96 + index) % 192 : index + 64;
    std::array<std::array<double, 9>, 4> ns{};
    for (UINT t = 0; t < 9; ++t) {
      for (UINT i = 0; i < 4; ++i) {
        auto mode = Mode((i + t) % 4);
        ns[mode][t] = measure(row, mode);
      }
    }
    for (auto& times : ns) std::sort(times.begin(), times.end());
    bool eligible = Draws(row) == Batch::kDraws ||
        sources[row].pending.TailWorthPacking(
            sources[row].pending.offsets[Draws(row)], 0, 8, 72);
    if (row >= 192) {
      std::printf("D3D12 short n=%u mask=%u eligible=%u direct=%.2f prepared=%.2f "
                  "generic=%.2f small=%.2f dense=%u ns\n", Draws(row), row & 31,
                  UINT(eligible), ns[kDirect][4], ns[kPrepared][4],
                  ns[kGeneric][4], ns[kSmall][4], UINT(row >= 256));
      continue;
    }
    std::printf("D3D12 CPU n=%u mask=%u eligible=%u direct=%.2f prepared=%.2f "
                "generic=%.2f small=%.2f ns\n", Draws(row), row & 31,
                UINT(eligible), ns[kDirect][4], ns[kPrepared][4],
                ns[kGeneric][4], ns[kSmall][4]);
  }
  scratch->Unmap(0, nullptr);
  // Compare command recording with the same mapped-memory writes. The
  // original path transitions, copies and transitions back. The transient
  // path binds and restores once per private run. Include the uncombined
  // control. Each list records the same number of triangles and CPU copies.
  constexpr UINT copies = 256;
  auto pages = Buffer(device.Get(), copies * 16384, D3D12_HEAP_TYPE_UPLOAD,
                      D3D12_RESOURCE_STATE_GENERIC_READ);
  void* cpu = nullptr;
  CHECK_HR(pages->Map(0, &empty, &cpu));
  std::vector<uint8_t> data(copies * 16384);
  for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(31 * i + 13);
  auto record = [&](UINT size, UINT draws, UINT direct) {
    CHECK_HR(allocator->Reset());
    CHECK_HR(cmd->Reset(allocator.Get(), pso.Get()));
    cmd->SetGraphicsRootSignature(root.Get());
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cmd->IASetIndexBuffer(&ib);
    cmd->RSSetScissorRects(1, &clip);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(kWidth), 8, 0, 1};
    cmd->RSSetViewports(1, &vp);
    for (UINT j = 0; j < 5; ++j)
      cmd->SetGraphicsRootConstantBufferView(Batch::kSlots[j], rows[0][0][j]);
    const uint64_t base = pages->GetGPUVirtualAddress();
    const auto t = std::chrono::steady_clock::now();
    for (UINT i = 0; i < copies; ++i) {
      const UINT offset = i * size;
      std::memcpy(static_cast<uint8_t*>(cpu) + offset, data.data() + offset, size);
      if (!direct) {
        transition(false);
        cmd->CopyBufferRegion(shared.Get(), 0, pages.Get(), offset, size);
        transition(true);
      }
      for (UINT j = 0; j < draws; ++j) {
        if (direct == 1 || (direct == 2 && !j)) bind(base, copies * 16384);
        cmd->DrawIndexedInstanced(3, 1, j * 3 + (direct ? offset / 2 : 0), 0, 0);
        if (direct == 1 || (direct == 2 && j + 1 == draws))
          bind(ib.BufferLocation, ib.SizeInBytes);
      }
    }
    double ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t).count() / copies;
    CHECK_HR(cmd->Close());
    return ns;
  };
  for (UINT size : {4096u, 8192u, 12288u, 16384u}) {
    for (UINT n : {1u, 2u, 4u, 8u, 16u}) {
      std::array<std::array<double, 15>, 3> timing{};
      for (int i = -1; i < 15; ++i) {
        for (int m = 0; m < 3; ++m) {
          UINT direct = UINT((i + m + 1) % 3);
          const double ns = record(size, n, direct);
          if (i >= 0) timing[direct][i] = ns;
        }
      }
      for (auto& t : timing) std::sort(t.begin(), t.end());
      std::printf("D3D12 index bytes=%u draws=%u shared=%.2f staged=%.2f separate=%.2f ns\n",
                  size, n, timing[0][7], timing[2][7], timing[1][7]);
    }
  }
  pages->Unmap(0, nullptr);
  std::printf("PASS indirect D3D12 WARP, %u identical pixels, %u inherited "
              "draws, 32 signatures, 3 through 15 and 128 draws\n",
              kWidth * kHeight, kRows);
}
}  // namespace
int main() { Run(); }
