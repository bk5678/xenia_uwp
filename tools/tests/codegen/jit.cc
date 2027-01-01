// Released under the BSD license in LICENSE.
// HIR compilation and stock Xenia sequence selection. No game code.
#define XENIA_CODEGEN_LIBRARY
#include "probe.cc"
#include <immintrin.h>
#include <chrono>
#include <random>
#include "xenia/cpu/backend/x64/x64_backend.h"
#include "xenia/cpu/backend/x64/x64_emitter.h"
#include "xenia/cpu/backend/code_cache_base.h"

namespace cvars {
extern bool waw_guest_math, waw_partial_vectors, waw_numeric_streams, waw_single_streams,
            waw_mode_paths, waw_dot_streams, waw_guest_links;
}

extern "C" const void* HostTestXmmTable();
using Context=ppc::PPCContext;
using Header=host::X64BackendContext;

struct alignas(64) State {
  Header header;
  Context cpu;
  alignas(64) uint8_t memory[8192];
};
static_assert(offsetof(State,cpu) == sizeof(Header));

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

enum Kernel { kReads, kWrites, kXYZ, kXYZW, kScalarJoin, kMixed, kMixedBranch, kSingle, kLoad32, kStore32 };
const char* names[] = {"lfd","stfd","dot3","dot4","join","mixed","mixed-join","single","lfs","stfs"};
static void Build(ppc::PPCHIRBuilder& b, Kernel group, int n, int variant) {
  b.fuse_integer_conditions_ = true;
  b.optimize_integer_branches_ = true;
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
      i.D.RA = write ? 7 : 3;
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
  Native(Kernel kernel,int n,int variant,bool movbe,bool speed)
      : e(nullptr,nullptr) {
    ppc::PPCHIRBuilder b(nullptr);
    b.MakeCurrent();
    Build(b,kernel,n,variant);
    Compile(b,movbe);
    // Same guest_math baseline in both. The new switches are controlled
    // individually. No low address table for partial VMX in this test.
    cvars::waw_guest_math=true;
    cvars::waw_partial_vectors=false;
    cvars::waw_numeric_streams=speed;
    cvars::waw_single_streams=speed;
    cvars::waw_dot_streams=speed;
    cvars::waw_guest_links=speed;
    cvars::waw_mode_paths=speed;
    e.feature_flags_=movbe ? xe::amd64::kX64EmitMovbe : 0;
    if (!e.Emit(&b,info)) std::abort();
    e.ready();
    b.RemoveCurrent();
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
static unsigned execute(const Run& bridge, const Native& code, State& s, unsigned n) {
  unsigned saved=_mm_getcsr();
  _mm_setcsr((s.header.flags&1)?s.header.mxcsr_vmx:s.header.mxcsr_fpu);
  bridge.invoke(s.memory,&s.cpu,code.e.getCode(),n);
  const auto after=_mm_getcsr();
  _mm_setcsr(saved);
  return after;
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

void time_pair(const Run& bridge,Native& a,Native& b,Kernel k,int width,
               int variant,unsigned movbe) {
  constexpr unsigned samples=11,loops=8192;
  std::array<double,samples> measured[2]{};
  State s[2]{};
  for(int round=-1;round<int(samples);++round) {
    for(unsigned i=0;i<2;++i) {
      unsigned j=(i+round+1)&1;
      fixture(s[j],k,width,variant,5);
      const auto& code=j?b:a;
      auto start=std::chrono::steady_clock::now();
      execute(bridge,code,s[j],loops);
      auto elapsed=std::chrono::steady_clock::now()-start;
      if(round>=0) measured[j][round]=
          std::chrono::duration<double,std::nano>(elapsed).count()/loops;
    }
    if(!same(s[0],s[1]))std::abort();
  }
  for(auto& v:measured)std::sort(v.begin(),v.end());
  std::printf("timing %s %u %d %d %.4f %.4f\n",names[k],movbe,width,variant,
              measured[0][samples/2],measured[1][samples/2]);
}

int main(int argc, char**) {
  const Run bridge;
  static_assert(std::is_trivially_copyable_v<State>);
  unsigned inputs=0,changed=0,pairs=0;
  std::mt19937 random(614061);
  State before{},after{},expected{};
  // This test exercises normal guest RAM. Do not put a fixture at the
  // synthetic high-address boundary, even if a host ASLR slide is unusual.
  if (uint32_t(uintptr_t(&before.cpu)) < 65536 ||
      uint32_t(uintptr_t(&after.cpu)) < 65536) return 3;
  unsigned oracle=0;
  for(bool movbe:{false,true}) {
    for(int group=0;group<=kStore32;++group) {
      uint64_t old_size=0,new_size=0,old_total=0,new_total=0;
      unsigned different=0;
      for(int width=3;width<=8;++width) {
        for(int variant=0;variant<4;++variant) {
          Native base(Kernel(group),width,variant,movbe,false);
          Native candidate(Kernel(group),width,variant,movbe,true);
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
          if(argc>1)time_pair(bridge,base,candidate,Kernel(group),width,variant,movbe);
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
  std::printf("PASS Xenia Emit %u code pairs, %u changed, %u full state comparisons\n",pairs,changed,inputs);
  std::printf("PASS %u independent reference cases, both builds\n",oracle);
  return changed==pairs ? 0 : 2;
}
