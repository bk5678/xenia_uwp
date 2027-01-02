// Released under the BSD license in LICENSE.
// HIR compilation and stock Xenia sequence selection. No game code.
#define XENIA_CODEGEN_LIBRARY
#include "probe.cc"
#include <immintrin.h>
#include <chrono>
#include <random>
#include "xenia/base/block_profile.h"
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/backend/x64/x64_emitter.h"
#include "xenia/cpu/backend/code_cache_base.h"

namespace xe { extern size_t lab_granularity; }
namespace cvars {
extern bool waw_block_profile;
extern bool elide_e0_check, emit_inline_mmio_checks, waw_word_streams;
extern bool waw_guest_math, waw_partial_vectors, waw_numeric_streams, waw_single_streams,
            waw_mode_paths, waw_dot_streams, waw_guest_links, waw_vector_chains;
}

extern "C" const void* HostTestXmmTable();
using Context=ppc::PPCContext;
using Header=host::X64BackendContext;

// The real context and guest memory start on page boundaries. Preserve
// that relationship and place the backend immediately before the context.
struct alignas(4096) State {
  uint8_t padding[4096 - sizeof(Header)];
  Header header;
  Context cpu;
  alignas(4096) uint8_t memory[8192];
};
static_assert(offsetof(State,cpu) == 4096);
static_assert(offsetof(State,cpu) - offsetof(State,header) == sizeof(Header));

struct Run : Xbyak::CodeGenerator {
  using Fn=void(*)(void*,void*,const void*,unsigned);
  Fn invoke;
  Run() {
    // SysV parameters are already in RDI (membase) and RSI (context).
    push(rbx); push(rbp); push(r12); push(r13); push(r14); push(r15);
    sub(rsp,56);
    mov(qword[rsp+32],rdx);
    mov(dword[rsp+40],ecx);
    mov(rbp,reinterpret_cast<uintptr_t>(HostTestXmmTable()));
    Xbyak::Label again;
    L(again);
    mov(ecx,0x82000840u);
    call(qword[rsp+32]);
    dec(dword[rsp+40]);
    jnz(again);
    vzeroupper();
    add(rsp,56);
    pop(r15); pop(r14); pop(r13); pop(r12); pop(rbp); pop(rbx);
    ret();
    ready();
    invoke=getCode<Fn>();
  }
};

// Match the plugin-enabled title configuration by default. The second
// lane validates the immutable-code policy without using it for timings.
static bool plugin = true;

static void CheckPolicy() {
  ppc::PPCHIRBuilder b(nullptr);
  for (bool allow : {false,true}) {
    for (bool writable : {false,true}) {
      b.ConfigureWaWMath(allow,writable);
      if (b.fuse_integer_conditions() != (allow || !writable) ||
          b.optimize_integer_branches() != (!allow && !writable)) std::abort();
    }
  }
}

enum Kernel { kReads, kWrites, kXYZ, kXYZW, kScalarJoin, kMixed, kMixedBranch, kSingle, kLoad32, kStore32, kModeStress, kVectorStress, kWords };
const char* names[] = {"lfd","stfd","dot3","dot4","join","mixed","mixed-join","single","lfs","stfs"};
// Mode stress is separate from the paired numeric and dot tests. Isolate
// only the mode switch. Always execute the main operation, and branch over
// an optional second operation. Opposite-mode edges defeat propagation.
static constexpr uint32_t patterns[] = {
  0, ~0u, 0x00FF00FF, 0x0F0F0F0F, 0x55555555, 0xFF18FB07,
  0x33333333, 0x03E7C1FE
};
static unsigned laneForOp(int step) { return 1 + (step % 8); }
static bool conditionalMode(unsigned pattern, int step, int variant) {
  const bool a = ((pattern >> step) & 1) != 0;
  const bool b = ((pattern >> ((step + 1) & 31)) & 1) != 0;
  return variant == 0 ? a : variant == 1 ? b :
         variant == 2 ? !a : (step % 4 == 3 ? !a : a);
}
static void BuildModes(ppc::PPCHIRBuilder& b, int index, int variant) {
  const uint32_t pattern = patterns[index];
  uint32_t pc = 0x82084000;
  auto add = [&](int step, bool vmx) {
    b.SourceOffset(pc);
    pc += 4;
    b.trace_info_.dest_count = 0;
    if (vmx) {
      const unsigned reg = 40 + laneForOp(step);
      b.StoreVR(reg, b.VectorAdd(b.LoadVR(reg), b.LoadVR(12), FLOAT32_TYPE));
    } else {
      const auto slot = offsetof(Context,f) + laneForOp(step) * 8;
      auto* x = b.LoadContext(slot,FLOAT64_TYPE);
      auto* y = b.LoadContext(offsetof(Context,f) + 14 * 8,FLOAT64_TYPE);
      b.StoreContext(slot,b.Add(x,y));
    }
  };
  for (int i = 0; i < 32; ++i) {
    add(i, (pattern >> i) & 1);
    auto* skip = b.NewLabel();
    b.SourceOffset(pc);
    pc += 4;
    auto* cr = b.LoadContext(offsetof(Context,cr0) + (i & 3), INT8_TYPE);
    b.BranchTrue(cr,skip);
    add(i,conditionalMode(pattern,i,variant));
    b.MarkLabel(skip);
  }
  add(32,pattern & 1);
}


namespace xe::cpu::ppc {
int InstrEmit_vaddfp128(PPCHIRBuilder&,const InstrData&);
int InstrEmit_vsubfp128(PPCHIRBuilder&,const InstrData&);
int InstrEmit_vmulfp128(PPCHIRBuilder&,const InstrData&);
int InstrEmit_vmaddfp128(PPCHIRBuilder&,const InstrData&);
}

struct VectorOperands {
  unsigned a, b, d;
};

static VectorOperands VectorFields(unsigned n, unsigned variant, unsigned j) {
  VectorOperands fields{12,45+j,91+j};
  if (variant == 1) fields.b = fields.a;
  if (variant == 2 && j) fields.b = 90+j;
  if (variant == 3 && j == n/2) fields.d = fields.a;
  if (variant == 4) fields.a += j/2;
  if (variant == 5) fields.d = fields.a;
  if (variant == 7) fields.a += j;
  return fields;
}

static void BuildVectors(ppc::PPCHIRBuilder& b, int n, int shape) {
  const int variant = shape & 7;
  auto* handler = shape < 8 ? ppc::InstrEmit_vaddfp128 :
                  shape < 16 ? ppc::InstrEmit_vsubfp128 :
                  shape < 24 ? ppc::InstrEmit_vmulfp128 :
                               ppc::InstrEmit_vmaddfp128;
  uint32_t pc = 0x82088000;
  for (int j = 0; j < n; ++j) {
    auto fields = VectorFields(n,variant,j);
    auto a = fields.a, r = fields.b, d = fields.d;
    Label* skip = nullptr;
    if (variant == 6) {
      skip = b.NewLabel();
      b.SourceOffset(pc);
      pc += 4;
      b.BranchTrue(b.LoadContext(offsetof(Context,cr0) + (j & 3), INT8_TYPE),skip);
    }
    ppc::InstrData op{};
    op.address = pc;
    b.SourceOffset(pc);
    pc += 4;
    b.trace_info_.dest_count = 0;
    auto& v = op.VX128;
    v.VA128l = a & 31; v.VA128h = (a >> 5) & 1; v.VA128H = a >> 6;
    v.VB128l = r & 31; v.VB128h = r >> 5;
    v.VD128l = d & 31; v.VD128h = d >> 5;
    if (handler(b,op)) std::abort();
    if (skip) b.MarkLabel(skip);
  }
}

static void WordInstructions(ppc::PPCHIRBuilder& b, int n, int shape, unsigned base);
static void Build(ppc::PPCHIRBuilder& b, Kernel group, int n, int variant,
                  unsigned address_base) {
  b.ConfigureWaWMath(plugin,plugin);
  if (!b.fuse_integer_conditions() || b.optimize_integer_branches() == plugin)
    std::abort();
  uint32_t pc=0x82004000;
  auto mark = [&] {
    b.SourceOffset(pc);
    pc+=4;
    b.trace_info_.dest_count = 0;
  };
  auto fields = [&](bool write, bool single) {
    for(int j=0;j<n;++j) {
      ppc::InstrData i{};
      i.address=pc; mark();
      i.D.RT = 1+j;
      i.D.RA = address_base ? address_base : (write ? 7 : 3);
      int stride = variant==1 ? -8 : variant==2 ? 4 : variant==3 ? 17 : 8;
      i.D.DS = uint16_t(32+j*stride);
      int fail = single ? (write ? ppc::InstrEmit_stfs(b,i) : ppc::InstrEmit_lfs(b,i))
                        : (write ? ppc::InstrEmit_stfd(b,i) : ppc::InstrEmit_lfd(b,i));
      if(fail) std::abort();
    }
  };
  auto products = [&](bool xyz) {
    for (int j=0;j<n;++j) {
      ppc::InstrData i{};
      i.address=pc; mark();
      auto& v=i.VX128;
      unsigned a=12, c=45+j, out=91+j;
      if (variant==1) c = a;
      if (variant==2 && (j&1)) std::swap(a,c);
      if (variant==3 && j==2) out = a;
      v.VA128l=a&31; v.VA128h=(a>>5)&1; v.VA128H=a>>6;
      v.VB128l=c&31; v.VB128h=c>>5;
      v.VD128l=out&31; v.VD128h=out>>5;
      if(xyz ? ppc::InstrEmit_vmsum3fp128(b,i) :
               ppc::InstrEmit_vmsum4fp128(b,i)) std::abort();
    }
  };
  auto scalar = [&] {
    auto add = [&](unsigned j) {
      mark();
      size_t slot=offsetof(Context,f)+8*(1+j%n);
      auto* lhs=b.LoadContext(slot,FLOAT64_TYPE);
      auto* rhs=b.LoadContext(offsetof(Context,f)+8*14,FLOAT64_TYPE);
      b.StoreContext(slot,b.Add(lhs,rhs));
    };
    for(int j=0;j<n;++j) {
      auto* skip=b.NewLabel();
      add(j);
      mark();
      auto* cr=b.LoadContext(offsetof(Context,cr0)+(j%4),INT8_TYPE);
      if(j&1) b.BranchTrue(cr,skip); else b.BranchFalse(cr,skip);
      add(j+1);
      b.MarkLabel(skip);
    }
    add(0);
  };
  switch(group) {
    case kWords: WordInstructions(b,n,variant,address_base); break;
    case kVectorStress: BuildVectors(b,n,variant); break;
    case kModeStress: BuildModes(b,n,variant); break;
    case kReads: fields(false,false); break;
    case kWrites: fields(true,false); break;
    case kXYZ: products(true); break;
    case kXYZW: products(false); break;
    case kScalarJoin: scalar(); break;
    case kMixed:
      fields(false,false);
      products(variant&1);
      fields(true,false);
      break;
    case kMixedBranch:
      fields(false,false); scalar();
      products(variant&1);
      fields(true,false);
      break;
    case kLoad32: fields(false,true); break;
    case kStore32: fields(true,true); break;
    case kSingle:
      fields(false,true); products(variant&1); fields(true,true);
      break;
  }
}

struct Native {
  host::X64Emitter e;
  backend::EmitFunctionInfo info{};
  Native(Kernel kernel,int n,int variant,bool movbe,bool speed,
         bool allow_memory = true, unsigned address_base = 0,
         unsigned switches = 7, bool compact_words = true)
      : e(nullptr,nullptr) {
    ppc::PPCHIRBuilder b(nullptr);
    b.MakeCurrent();
    Build(b,kernel,n,variant,address_base);
    Compile(b,movbe);
    // Same guest_math baseline in both. The new switches are controlled
    // individually. No low address table for partial VMX in this test.
    cvars::waw_guest_math=true;
    cvars::waw_word_streams=speed && compact_words;
    cvars::waw_partial_vectors=false;
    cvars::waw_numeric_streams=speed && (switches & 1) && allow_memory && kernel!=kModeStress;
    cvars::waw_single_streams=speed && kernel!=kModeStress;
    cvars::waw_dot_streams=speed && (switches & 2) && kernel!=kModeStress;
    cvars::waw_guest_links=speed && (switches & 4) && kernel!=kModeStress;
    cvars::waw_mode_paths=speed;
    cvars::waw_vector_chains=speed && kernel!=kModeStress;
    if (kernel == kVectorStress) {
      cvars::waw_guest_links=false;
      cvars::waw_mode_paths=false;
      cvars::waw_numeric_streams=false;
      cvars::waw_single_streams=false;
      cvars::waw_dot_streams=false;
    }
    e.feature_flags_=movbe ? xe::amd64::kX64EmitMovbe : 0;
    if (!e.Emit(&b,info)) std::abort();
    e.ready();
    b.RemoveCurrent();
  }
  bool SameCode(const Native& other) const {
    return e.getSize() == other.e.getSize() &&
           !std::memcmp(e.getCode(),other.e.getCode(),e.getSize());
  }
  ~Native() {
    e.tail_code_.clear();
    for (auto* label:e.label_cache_) delete label;
    e.label_cache_.clear();
  }
};

void seed(State& s, std::mt19937& rng, unsigned run) {
  auto bytes=reinterpret_cast<uint8_t*>(&s);
  std::memset(bytes,0,sizeof(s));
  auto fill=[&](void* base,size_t count) {
    for(size_t i=0; i<count; i+=4) {
      uint32_t x=rng();
      if((run%8)==0) {
        static constexpr uint32_t exceptional[]={
          0,0x80000000,0x7f800000,0xff800000,0x7fa00001,0x7fc12345,0x00000001,
          0x80000001,0x7f7fffff,0xff7fffff,0x3f800000,0x33800000};
        x=exceptional[x%12];
      }
      if(!run)x=0x3F000000 | (x&0x007fffffu);
      std::memcpy(reinterpret_cast<uint8_t*>(base)+i,&x,4);
    }
  };
  fill(s.memory,sizeof(s.memory));fill(&s.cpu.f,sizeof(s.cpu.f));fill(&s.cpu.v,sizeof(s.cpu.v));
  for(int i=0;i<4;++i) bytes[offsetof(State,cpu)+offsetof(Context,cr0)+i]=(run>>i)&1;
  s.header.flags=(rng()&0xFFFFFFFE)|(run&1u);
  s.header.Ox1000=0x1000;
  s.header.mxcsr_fpu=0x1F80|(((run>>1)&3)<<13);
  s.header.mxcsr_vmx=0x1F80|((run&8)?0x8040:0);
  s.cpu.r[3]=0x1234000000000800ull+(run%16);
  s.cpu.r[7]=(run%7) ? 4096+run%16 : s.cpu.r[3]+7;
}
static unsigned RunAt(const Run& bridge, const void* entry, State& s, unsigned n) {
  unsigned saved=_mm_getcsr();
  _mm_setcsr((s.header.flags&1)?s.header.mxcsr_vmx:s.header.mxcsr_fpu);
  bridge.invoke(s.memory,&s.cpu,entry,n);
  const auto after=_mm_getcsr();
  _mm_setcsr(saved);
  return after;
}

static unsigned execute(const Run& bridge, const Native& code, State& s, unsigned n) {
  return RunAt(bridge,code.e.getCode(),s,n);
}

// Independent simple reference using finite inputs. All vector inputs
// are small multiples of 1/8, so every product, sum and result is exact.
void fixture(State& s, Kernel group, int n, int variant, unsigned branch) {
  std::memset(&s,0,sizeof(s));
  s.header.flags=2;
  s.header.Ox1000=0x1000;
  s.header.mxcsr_fpu=0x1F80;
  s.header.mxcsr_vmx=0x9FC0;
  s.cpu.r[3]=0x1234000000000800ull+(branch&7);
  s.cpu.r[7]=4096+(branch&3);
  auto* cr=reinterpret_cast<uint8_t*>(&s.cpu)+offsetof(Context,cr0);
  for(int k=0;k<4;++k) cr[k]=(branch>>k)&1;
  for(int k=0;k<32;++k) s.cpu.f[k]=double(k+1)*0.5;
  s.cpu.f[14]=0.125;
  for(int k=0;k<128;++k) {
    for(int lane=0;lane<4;++lane) s.cpu.v[k].f32[lane]=
        float((lane*3+k*7+branch)%13+1)*0.125f;
  }
  for(int j=0;j<n;++j) {
    int delta=variant==1 ? -8 : variant==2 ? 4 : variant==3 ? 17 : 8;
    auto* dest=s.memory+uint32_t(s.cpu.r[3])+32+j*delta;
    if(group==kSingle || group==kLoad32 || group==kStore32) {
      float x=(j+1)*0.25f;
      auto* raw=reinterpret_cast<uint8_t*>(&x);
      for(int k=0;k<4;++k) dest[k]=raw[3-k];
    } else {
      double x=(j+1)*0.25;
      auto* raw=reinterpret_cast<uint8_t*>(&x);
      for(int k=0;k<8;++k) dest[k]=raw[7-k];
    }
  }
}
void reference(State& s,Kernel group,int n,int variant) {
  int step[]={8,-8,4,17};
  auto transfer = [&](bool write) {
    const bool single=group==kSingle || group==kLoad32 || group==kStore32;
    const int width=single ? 4 : 8;
    for(int j=0;j<n;++j) {
      auto* p=s.memory+uint32_t(s.cpu.r[write?7:3])+32+j*step[variant];
      int index=1+j;
      float f=0.0f;
      auto* dst=reinterpret_cast<uint8_t*>(&s.cpu.f[index]);
      if(single) {
        if(write) f=float(s.cpu.f[index]);
        dst=reinterpret_cast<uint8_t*>(&f);
      }
      for(int k=0;k<width;++k) {
        if(write)p[k]=dst[width-k-1];
        else dst[width-k-1]=p[k];
      }
      if(single&&!write)s.cpu.f[index]=double(f);
    }
  };
  if(group==kReads || group==kLoad32 || group==kMixed || group==kMixedBranch || group==kSingle) transfer(false);
  if(group==kScalarJoin || group==kMixedBranch) {
    const auto* cr=reinterpret_cast<uint8_t*>(&s.cpu)+offsetof(Context,cr0);
    for(int j=0;j<n;++j) {
      s.cpu.f[1+j]+=s.cpu.f[14];
      bool skip=(j&1) ? cr[j%4]!=0 : cr[j%4]==0;
      if(!skip)s.cpu.f[1+(j+1)%n]+=s.cpu.f[14];
    }
    s.cpu.f[1]+=s.cpu.f[14];
  }
  if(group==kXYZ||group==kXYZW||group==kMixed||group==kMixedBranch||group==kSingle) {
    bool three=group==kXYZ || (group!=kXYZW && (variant&1));
    for(int j=0;j<n;++j) {
      auto& x=s.cpu.v[12];
      auto& y=s.cpu.v[variant==1 ? 12 : 45+j];
      auto& out=s.cpu.v[variant==3 && j==2 ? 12 : 91+j];
      double acc=0;
      for(int lane=0;lane<(three?3:4);++lane)
        acc+=double(x.f32[lane])*double(y.f32[lane]);
      for(int lane=0;lane<4;++lane)out.f32[lane]=float(acc);
    }
  }
  if(group==kWrites || group==kStore32 ||group==kMixed ||group==kMixedBranch||group==kSingle) transfer(true);
}
bool same(const State& a,const State& b) {
  return !std::memcmp(&a.cpu,&b.cpu,sizeof(a.cpu)) &&
         !std::memcmp(a.memory,b.memory,sizeof(a.memory));
}

// All lab bodies are self-contained. Local branches are relative, the
// XMM constants are register-relative and guest function calls are disabled.
// Compare at the very same four instruction addresses, alternating which
// copy occupies each slot. A 1 MiB allocation per emitter used to correlate
// code placement with the switch under test, even for identical bytes.
struct Measurements {
  std::array<double,2> mean{};
  std::array<std::array<double,4>,2> site{};
};

template <typename Fill>
static Measurements Paired(const Run& bridge, const Native& baseline,
                           const Native& candidate, unsigned loops, Fill fill,
                           bool twins = false) {
  constexpr unsigned samples = 11, stride = 65536;
  Xbyak::CodeGenerator slots(2 * stride, Xbyak::DontSetProtectRWE);
  const Native* versions[2] = {&baseline,&candidate};
  State scratch{}, saved{};
  Measurements result;
  // For very small functions, time both variants at the same low six
  // address bits in each pair and then swap the two physical pages.
  for (unsigned pass = 0; pass < (twins ? 8u : 4u); ++pass) {
    const unsigned flip = pass & 1;
    const void* entry[2];
    slots.setProtectModeRW();
    for (unsigned v = 0; v < 2; ++v) {
      unsigned slot = v ^ flip;
      const auto& emitter = versions[v]->e;
      if (emitter.getSize() > stride-64) std::abort();
      const unsigned offset = twins ? (pass / 2) : (2 * (pass / 2) + slot);
      const size_t cursor = slot * stride + offset * 16;
      const auto& info = versions[v]->info;
      const size_t pad = info.PrefixBytes(uintptr_t(slots.getCode()) + cursor);
      if (pad > 16 || (pad & 15u)) std::abort();
      slots.setSize(cursor + pad);
      if (info.align_mixed && (uintptr_t(slots.getCurr()) & 31)) std::abort();
      entry[v] = slots.getCurr();
      slots.db(emitter.getCode(),emitter.getSize());
    }
    slots.setProtectModeRE();
    std::array<double,samples> times[2]{};
    for (int round = -1; round < int(samples); ++round) {
      unsigned saved_csr = 0;
      for (unsigned i = 0; i < 2; ++i) {
        const unsigned v = (i + round + 1 + flip) & 1;
        fill(scratch);
        auto start = std::chrono::steady_clock::now();
        const unsigned csr = RunAt(bridge,entry[v],scratch,loops);
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (round >= 0) {
          times[v][round] = std::chrono::duration<double,std::nano>(elapsed).count()/loops;
        }
        if (!i) {
          saved_csr = csr;
          std::memcpy(&saved,&scratch,sizeof(State));
        } else if (saved_csr != csr || std::memcmp(&saved,&scratch,sizeof(State))) {
          std::abort();
        }
        if (round == -1) {
          // Check the relocated body against the original address as well.
          State oracle{};
          fill(oracle);
          if (execute(bridge,*versions[v],oracle,loops) != csr ||
              std::memcmp(&scratch,&oracle,sizeof(State))) std::abort();
        }
      }
    }
    for (unsigned v = 0; v < 2; ++v) {
      auto& row = times[v];
      std::sort(row.begin(),row.end());
      const unsigned position = twins ? pass / 2 : 2 * (pass / 2) + (v ^ flip);
      const double fraction = row[samples/2] * (twins ? 0.5 : 1.0);
      result.site[v][position] += fraction;
      result.mean[v] += fraction * 0.25;
    }
  }
  return result;
}

void time_pair(const Run& bridge,Native& a,Native& b,Kernel k,int width,
               int variant,unsigned movbe) {
  auto t = Paired(bridge,a,b,8192,[&](State& s) { fixture(s,k,width,variant,5); });
  std::printf("timing %s %u %d %d %.4f %.4f\n",names[k],movbe,width,variant,
              t.mean[0],t.mean[1]);
  std::printf("sites %s %u %d %d %d",names[k],movbe,width,variant,a.SameCode(b));
  for (const auto& row : t.site) for (double ns : row) std::printf(" %.5f",ns);
  std::printf("\n");
}


static void ReferenceModes(State& s, int index, int variant, unsigned branch) {
  const uint32_t pattern = patterns[index];
  auto add = [&](int step, bool vmx) {
    if (vmx) {
      for (int lane = 0; lane < 4; ++lane)
        s.cpu.v[40 + laneForOp(step)].f32[lane] += s.cpu.v[12].f32[lane];
    } else {
      s.cpu.f[laneForOp(step)] += s.cpu.f[14];
    }
  };
  for (int i = 0; i < 32; ++i) {
    add(i,(pattern >> i) & 1);
    if (!(branch & (1u << (i & 3)))) add(i,conditionalMode(pattern,i,variant));
  }
  add(32,pattern & 1);
}

static int ExerciseModes(const Run& bridge) {
  constexpr unsigned loops = 4096;
  std::mt19937 rng(82225);
  State a{}, b{}, oracle{};
  unsigned pairs = 0, inputs = 0, unchanged = 0;
  for (int i = 0; i < 8; ++i) {
    for (int v = 0; v < 4; ++v) {
      Native baseline(kModeStress,i,v,true,false);
      Native candidate(kModeStress,i,v,true,true);
      const bool uniform = i < 2 && v < 2;
      if (candidate.e.mode_paths() != uniform ||
          candidate.SameCode(baseline) == uniform) {
        std::fprintf(stderr,"wrong mode policy or generated code %d %d\n",i,v);
        return 1;
      }
      if (!uniform) ++unchanged;
      ++pairs;
      for (unsigned j = 0; j < 16; ++j) {
        fixture(a,kScalarJoin,8,0,j);
        std::memcpy(&b,&a,sizeof(a));
        std::memcpy(&oracle,&a,sizeof(a));
        ReferenceModes(oracle,i,v,j);
        auto old_csr = execute(bridge,baseline,a,1);
        auto new_csr = execute(bridge,candidate,b,1);
        if (old_csr != new_csr || !same(oracle,a) || !same(oracle,b)) {
          std::fprintf(stderr,"mode reference mismatch %d %d %u\n",i,v,j);
          return 1;
        }
      }
      for (unsigned j = 0; j < 128; ++j) {
        seed(a,rng,j);
        std::memcpy(&b,&a,sizeof(a));
        auto old_csr = execute(bridge,baseline,a,1+j%3);
        auto new_csr = execute(bridge,candidate,b,1+j%3);
        if (old_csr != new_csr || std::memcmp(&a,&b,sizeof(a))) {
          std::fprintf(stderr,"mode state mismatch %d %d %u\n",i,v,j);
          return 1;
        }
        ++inputs;
      }
      for (unsigned branch : {0u, 5u, 10u, 15u}) {
        auto t = Paired(bridge,baseline,candidate,loops,[&](State& s) {
          fixture(s,kScalarJoin,8,0,branch);
        });
        std::printf("mode %d %d %u %.4f %.4f\n",i,v,branch,t.mean[0],t.mean[1]);
      }
    }
  }
  if (unchanged != 28) return 1;
  std::printf("PASS mode policy 28 mixed functions byte-identical, 4 uniform optimized\n");
  std::printf("PASS Xenia mode stress %u code pairs, %u full states, %u reference cases\n",
              pairs,inputs,pairs*16);
  return 0;
}


static int ExerciseVectors(const Run& bridge) {
  std::mt19937 rng(8304213);
  State a{},b{},oracle{};
  unsigned changed = 0, saved = 0;
  constexpr unsigned loops = 8192;
  for (int n : {4,8,12,16}) {
    for (int shape = 0; shape < 32; ++shape) {
      Native base(kVectorStress,n,shape,true,false);
      Native fast(kVectorStress,n,shape,true,true);
      const bool different = !base.SameCode(fast);
      int v = shape & 7;
      if (different != (v < 5 && v != 3 && n >= 5) || (different && fast.e.getSize() >= base.e.getSize())) {
        std::fprintf(stderr,"vector selection mismatch n=%d shape=%d old=%zu new=%zu\n",
                     n,shape,base.e.getSize(),fast.e.getSize());
        return 1;
      }
      changed += different;
      saved += unsigned(base.e.getSize() - fast.e.getSize());
      for (unsigned branch = 0; branch < 16; ++branch) {
        fixture(a,kScalarJoin,8,0,branch);
        std::memcpy(&b,&a,sizeof(a));
        std::memcpy(&oracle,&a,sizeof(a));
        for (int j=0; j<n; ++j) {
          if (v == 6 && ((branch >> (j & 3)) & 1)) continue;
          const auto fields = VectorFields(n,v,j);
          for (int lane=0; lane<4; ++lane) {
            const float lhs = oracle.cpu.v[fields.a].f32[lane];
            const float rhs = oracle.cpu.v[fields.b].f32[lane];
            auto& out = oracle.cpu.v[fields.d].f32[lane];
            if (shape < 8) out = lhs + rhs;
            else if (shape < 16) out = lhs - rhs;
            else if (shape < 24) out = lhs * rhs;
            else out = (lhs * rhs) + out;
          }
        }
        auto old_csr = execute(bridge,base,a,1);
        auto new_csr = execute(bridge,fast,b,1);
        if (!same(oracle,a) || !same(oracle,b) || old_csr != new_csr) {
          std::fprintf(stderr,"vector reference mismatch n=%d shape=%d branch=%u\n",n,shape,branch);
          return 1;
        }
      }
      for (unsigned j = 0; j < 128; ++j) {
        seed(a,rng,j);
        std::memcpy(&b,&a,sizeof(a));
        auto old_csr = execute(bridge,base,a,1+j%3);
        auto new_csr = execute(bridge,fast,b,1+j%3);
        if (old_csr != new_csr || std::memcmp(&a,&b,sizeof(a))) {
          std::fprintf(stderr,"vector state mismatch n=%d shape=%d case=%u\n",n,shape,j);
          return 1;
        }
      }
      if (!different) continue;
      auto t = Paired(bridge,base,fast,loops,[&](State& scratch) {
          fixture(scratch,kScalarJoin,8,0,5);
          // Repeated arithmetic remains finite, including dependencies
          // on the destination register in multiple invocations.
          for (int r = 12; r < 29; ++r)
            for (int lane = 0; lane < 4; ++lane) scratch.cpu.v[r].f32[lane] = 1;
          for (int lane = 0; lane < 4; ++lane) {
            for (int r = 45; r < 61; ++r) scratch.cpu.v[r].f32[lane] = 1;
            if (shape >= 24 && v == 2) scratch.cpu.v[12].f32[lane] = 0.0009765625f;
            if (shape >= 24 && v == 3) scratch.cpu.v[45+n/2].f32[lane] = 0;
          }
      });
      std::printf("vector %d %d %d %.4f %.4f\n",shape/8,v,n,t.mean[0],t.mean[1]);
    }
  }
  if (changed != 48 || !saved) return 1;
  std::printf("PASS plugin vector inputs 48 shorter, 80 unchanged, 16384 states, 2048 references, %u bytes saved\n",saved);
  return 0;
}

// Confirm the actual emitter accepts ordinary bases while leaving stack,
// TLS, 4 KiB granularity and inline MMIO on their prior sequences. The
// fixtures are ordinary RAM. No hardware or device access is performed.
static int ExerciseBases(const Run& bridge) {
  std::mt19937 rng(451811);
  State a{}, b{};
  unsigned pairs=0, optimized=0, controls=0, states=0;
  for (unsigned setup=0; setup<4; ++setup) {
    cvars::elide_e0_check = setup != 0;
    cvars::emit_inline_mmio_checks = setup == 2;
    xe::lab_granularity = setup == 3 ? 4096 : 65536;
    for (bool movbe : {false,true}) {
      for (unsigned base : {1u,3u,7u,13u,31u}) {
        for (auto k : {kReads,kWrites,kLoad32,kStore32}) {
          for (int n : {3,4,5,8}) {
            for (int v : {0,1,2,3}) {
              Native unchanged(k,n,v,movbe,true,false,base);
              Native fast(k,n,v,movbe,true,true,base);
              const bool special = base==1 || base==13;
              const bool eligible = setup<2 && !(setup==1 && special) &&
                  (n>=5 || k==kLoad32 || k==kStore32);
              if (unchanged.SameCode(fast)==eligible) {
                std::fprintf(stderr,"base policy mismatch setup=%u r%u %s %d %d\n",
                             setup,base,names[k],n,v);
                return 1;
              }
              ++pairs;
              if (eligible) ++optimized;
              else ++controls;
              for (unsigned trial=0; trial<8; ++trial) {
                seed(a,rng,trial);
                a.cpu.r[base] = 0x1234000000000800ull + trial;
                std::memcpy(&b,&a,sizeof(a));
                auto old_csr = execute(bridge,unchanged,a,1+trial%2);
                auto new_csr = execute(bridge,fast,b,1+trial%2);
                if (old_csr != new_csr || std::memcmp(&a,&b,sizeof(a))) std::abort();
                ++states;
              }
            }
          }
        }
      }
    }
  }
  if (pairs!=2560 || optimized!=768 || controls!=1792 || states!=20480) return 1;
  std::printf("PASS address policy 2560 pairs, 768 optimized, 1792 controls, 20480 states\n");
  return 0;
}

// Change just one subset of the independent stream, dot and private
// call-slot optimizations at a time. Preserve the production mode policy.
// Keep the same synthetic control flow and all four code placements.
static int ExerciseMixed(const Run& bridge) {
  unsigned checked = 0;
  for (auto kernel : {kMixedBranch,kSingle}) {
    for (bool movbe : {false,true}) {
      for (int n = 3; n <= 8; ++n) {
        for (int v = 0; v < 4; ++v) {
          Native control(kernel,n,v,movbe,false);
          for (unsigned mask=1; mask<=7; ++mask) {
            Native candidate(kernel,n,v,movbe,true,true,0,mask);
            const bool same = candidate.SameCode(control);
            if (control.info.align_mixed || (same && candidate.info.align_mixed))
              std::abort();
            if (kernel == kMixedBranch && !movbe && n == 5 && v == 3 && mask == 7) {
              if (!candidate.info.align_mixed) {
                std::fprintf(stderr, "Missing mixed code placement guard\n");
                return 1;
              }
              std::printf("PASS mixed code placement guard, 4 input slots\n");
            }
            auto t = Paired(bridge,control,candidate,4096,[&](State& s) {
              fixture(s,kernel,n,v,5);
            });
            std::printf("mix %s %d %d %d %u %d",names[kernel],movbe,n,v,mask,same);
            for (unsigned i=0;i<4;++i) {
              std::printf(" %.4f %.4f",t.site[0][i],t.site[1][i]);
            }
            std::printf("\n");
            ++checked;
          }
        }
      }
    }
  }
  std::printf("PASS mixed controls %u pairs across 4 placements\n",checked);
  return checked == 672 ? 0 : 1;
}

#include "words.inc"
#include "spread.inc"

int main(int argc, char** argv) {
  const Run bridge;
  CheckPolicy();
  plugin = argc < 2 || std::strcmp(argv[1],"full") != 0;
  cvars::elide_e0_check = argc < 2 || std::strcmp(argv[1],"noelide") != 0;
  const bool measure = argc > 1 && !std::strcmp(argv[1],"bench");
  if (argc > 1 && !std::strcmp(argv[1],"spread")) return spread::Exercise();
  if (argc > 1 && !std::strcmp(argv[1],"bases")) return ExerciseBases(bridge);
  if (argc > 1 && !std::strcmp(argv[1],"mix")) return ExerciseMixed(bridge);
  if (argc > 1 && !std::strcmp(argv[1],"words")) return ExerciseWords(bridge,argc>2);
  if (argc > 1 && !std::strcmp(argv[1],"vectors")) return ExerciseVectors(bridge);
  if (argc > 1 && !std::strcmp(argv[1],"modes")) return ExerciseModes(bridge);
  if (argc > 1 && !std::strcmp(argv[1],"profile")) {
    std::mt19937 rng(357);
    unsigned cases = 0;
    for (bool movbe : {false,true}) {
      for (int group = 0; group <= kStore32; ++group) {
        for (int variant = 0; variant < 4; ++variant) {
          cvars::waw_block_profile = false;
          Native normal(Kernel(group),7,variant,movbe,true);
          cvars::waw_block_profile = true;
          Native profiled(Kernel(group),7,variant,movbe,true);
          xe::block_profile::Take();
          for (unsigned j = 0; j < 64; ++j) {
            State a{}, b{};
            seed(a,rng,j);
            a.cpu.profile_phase = j&1 ? UINT32_MAX : 0;
            std::memcpy(&b,&a,sizeof(a));
            auto f0 = execute(bridge,normal,a,1);
            auto f1 = execute(bridge,profiled,b,1);
            if (b.cpu.profile_phase == a.cpu.profile_phase) return 3;
            b.cpu.profile_phase = a.cpu.profile_phase;
            if (f0 != f1 || std::memcmp(&a,&b,sizeof(a))) return 4;
            ++cases;
          }
          auto totals = xe::block_profile::Take();
          if (totals.total != 32 || xe::block_profile::Take().total) return 5;
        }
      }
    }
    std::printf("PASS profiled and unprofiled guest state, %u comparisons\n",cases);
    return cases ? 0 : 1;
  }
  static_assert(std::is_trivially_copyable_v<State>);
  unsigned inputs=0,changed=0,pairs=0;
  std::mt19937 random(614061);
  State before{},after{},expected{};
  // This test exercises normal guest RAM. Do not put a fixture at the
  // synthetic high-address boundary, even if a host ASLR slide is unusual.
  if (uint32_t(uintptr_t(&before.cpu)) < 65536 ||
      uint32_t(uintptr_t(&after.cpu)) < 65536) return 3;
  unsigned oracle=0, singles=0, doubles=0, scalar=0;
  for(bool movbe:{false,true}) {
    for(int group=0;group<=kStore32;++group) {
      uint64_t old_size=0,new_size=0,old_total=0,new_total=0;
      unsigned different=0;
      for(int width=3;width<=8;++width) {
        for(int variant=0;variant<4;++variant) {
          Native base(Kernel(group),width,variant,movbe,false);
          Native candidate(Kernel(group),width,variant,movbe,true);
          const bool original = width < 5 &&
              (group == kReads || group == kWrites || group == kSingle);
          if (candidate.SameCode(base) != original) {
            std::fprintf(stderr,"short policy mismatch %s %d %d %d\n",
                         names[group],width,variant,movbe);
            return 1;
          }
          if (group == kReads || group == kWrites ||
              group == kLoad32 || group == kStore32) {
            Native no_memory(Kernel(group),width,variant,movbe,true,false);
            const bool small = (group == kReads || group == kWrites) && width < 5;
            if (candidate.SameCode(no_memory) != small) {
              std::fprintf(stderr,"wrong memory policy %s %d %d\n",
                           names[group],width,variant);
              return 1;
            }
            if (small) ++scalar;
            else if (group == kReads || group == kWrites) ++doubles;
            else ++singles;
          }
          ++pairs;
          old_size+=base.info.code_size.body;
          new_size+=candidate.info.code_size.body;
          old_total+=base.e.getSize();
          new_total+=candidate.e.getSize();
          if(base.e.getSize()!=candidate.e.getSize() ||
             std::memcmp(base.e.getCode(),candidate.e.getCode(),base.e.getSize())) ++different;
          for(unsigned branch=0;branch<16;++branch) {
            fixture(before,Kernel(group),width,variant,branch);
            fixture(after,Kernel(group),width,variant,branch);
            fixture(expected,Kernel(group),width,variant,branch);
            reference(expected,Kernel(group),width,variant);
            execute(bridge,base,before,1);
            execute(bridge,candidate,after,1);
            if(!same(expected,before)||!same(expected,after)) {
              auto* q=reinterpret_cast<uint8_t*>(&expected.cpu);
              auto* p=reinterpret_cast<uint8_t*>(&after.cpu);
              unsigned byte=0;
              while(byte<sizeof(Context)&&q[byte]==p[byte]) ++byte;
              std::fprintf(stderr,"Oracle mismatch %s movbe=%d n=%d variant=%d branch=%u byte=%u base_ok=%d candidate_ok=%d\n",
                  names[group],int(movbe),width,variant,branch,byte,
                  same(expected,before),same(expected,after));
              return 1;
            }
            ++oracle;
          }
          if(measure)time_pair(bridge,base,candidate,Kernel(group),width,variant,movbe);
          for(unsigned j=0;j<64;++j) {
            seed(before,random,j);
            std::memcpy(&after,&before,sizeof(before));
            auto flags1=execute(bridge,base,before,1+j%2);
            auto flags2=execute(bridge,candidate,after,1+j%2);
            if (std::memcmp(&before,&after,sizeof(before)) || flags1!=flags2) {
              size_t byte=0;
              auto* p=reinterpret_cast<uint8_t*>(&before);
              auto* q=reinterpret_cast<uint8_t*>(&after);
              while(byte<sizeof(before) && p[byte]==q[byte]) ++byte;
              std::fprintf(stderr,"FAILED %s movbe=%d n=%d variant=%d input=%u byte=%zu csr=%x/%x\n",
                  names[group],int(movbe),width,variant,j,byte,flags1,flags2);
              return 1;
            }
            ++inputs;
          }
        }
      }
      changed+=different;
      std::printf("%s movbe=%d body=%llu/%llu total=%llu/%llu differing=%u/24\n",
                  names[group],int(movbe),old_size,new_size,old_total,new_total,different);
      std::fflush(stdout);
    }
  }
  std::printf("PASS numeric guard elide_e0=%u, inline_mmio=%u, granularity=%zu\n",
              unsigned(cvars::elide_e0_check),unsigned(cvars::emit_inline_mmio_checks),
              xe::lab_granularity);
  std::printf("PASS PPC policy plugins=%u writable=%u trim_stores=%u\n",
              unsigned(plugin),unsigned(plugin),unsigned(!plugin));
  if (scalar != 32 || singles != 96 || doubles != 64) return 1;
  std::printf("PASS memory policy 32 short groups byte-identical, 64 double and 96 single optimized\n");
  std::printf("PASS Xenia Emit %u code pairs, %u changed, %u full state comparisons\n",pairs,changed,inputs);
  std::printf("PASS %u independent reference cases, both builds\n",oracle);
  return pairs == 480 && changed == 432 ? 0 : 2;
}
