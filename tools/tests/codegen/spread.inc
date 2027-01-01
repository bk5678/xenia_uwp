// Released under the BSD license in LICENSE.
// Sweep instruction working sets. Each entry is native code from the
// same HIR compiler as the single-routine tests. This is a dispatch
// experiment, without a game or a graphics device.
#include <vector>

namespace spread {
struct Dispatch : Xbyak::CodeGenerator {
  using Fn = void (*)(void*,void*,const void* const*,unsigned);
  Fn invoke;
  Dispatch() {
    push(rbx); push(rbp); push(r12); push(r13); push(r14); push(r15);
    sub(rsp,56);
    mov(qword[rsp+32],rdx);
    mov(dword[rsp+40],ecx);
    mov(rbp,reinterpret_cast<uintptr_t>(HostTestXmmTable()));
    Xbyak::Label again;
    L(again);
    mov(rax,qword[rsp+32]);
    add(qword[rsp+32],8);
    mov(ecx,0x82000840u);
    call(qword[rax]);
    dec(dword[rsp+40]);
    jnz(again);
    vzeroupper();
    add(rsp,56);
    pop(r15); pop(r14); pop(r13); pop(r12); pop(rbp); pop(rbx);
    ret();
    ready();
    invoke = getCode<Fn>();
  }
};

using Body = std::vector<uint8_t>;
using Set = std::vector<Body>;
constexpr unsigned largest = 1024, calls = 16384;

struct Program {
  std::array<Set,3> program;
  std::array<std::vector<backend::EmitFunctionInfo>,3> layout;
  void Generate(bool movbe) {
    std::mt19937 rng(398114);
    for (auto& pool : program) pool.clear();
    for (auto& pool : layout) pool.clear();
    for (unsigned i=0; i<largest*2; ++i) {
      const bool integer = !(i % 2);
      Kernel kernel = integer ? kWords : Kernel(rng()%10);
      unsigned n = integer ? std::array<unsigned,6>{2,3,4,5,6,8}[rng()%6]
                           : 3 + rng()%6;
      const int shape = rng() % (integer ? 36u : 4u);
      const unsigned base = integer ? std::array<unsigned,4>{1,3,3,13}[rng()%4] : 0;
      for (unsigned v=0; v<3; ++v) {
        // Isolate code growth in short checked word operations from the
        // other compiler changes without changing the guest program.
        const bool compact = !(v==2 && base==3 && n<6);
        Native code(kernel,n,shape,movbe,v!=0,true,base,7,compact);
        const auto* data = code.e.getCode();
        if (!code.e.getSize() || code.e.getSize()>4096) std::abort();
        program[v].emplace_back(data,data+code.e.getSize());
        layout[v].push_back(code.info);
      }
    }
  }
};

void Run(const Program& programs, const Dispatch& d, bool movbe,
         unsigned n, unsigned kind, bool shuffled) {
  // identical, integer, numeric, equal interleave, short word policy control
  constexpr const char* labels[] = {"same","integer","numeric","blend","short"};
  const unsigned control = kind==4 ? 2u : 0u;
  const unsigned version = kind==0 ? 0u : 1u;
  std::array<unsigned,2> choices{control,version};
  std::vector<unsigned> order(n);
  for (unsigned i=0; i<n; ++i) order[i]=i;
  std::mt19937 rng(9933);
  if (shuffled) std::shuffle(order.begin(),order.end(),rng);
  constexpr size_t stride = 8u << 20;
  Xbyak::CodeGenerator space(2*stride,Xbyak::DontSetProtectRWE);
  std::vector<const void*> tables[2];
  for (auto& v:tables) v.resize(calls);
  std::array<size_t,2> footprint{};
  std::array<double,2> mean{};
  State initial{},scratch{},saved{};
  seed(initial,rng,5);
  initial.cpu.r[1]=1024;
  initial.cpu.r[13]=6144;
  constexpr int samples=9;
  int checked=0;
  unsigned original=_mm_getcsr();
  for (unsigned pass=0; pass<4; ++pass) {
    space.setProtectModeRW();
    for (unsigned v=0; v<2; ++v) {
      unsigned slot = v^(pass&1);
      size_t cursor = slot*stride+pass*16;
      size_t first = cursor;
      std::array<const void*,largest> entries{};
      for (unsigned i=0; i<n; ++i) {
        const unsigned k = (kind==1 || kind==4) ? 2*i : kind==2 ? 2*i+1 : i;
        const auto& body = programs.program[choices[v]][k];
        const auto& info = programs.layout[choices[v]][k];
        cursor += info.PrefixBytes(uintptr_t(space.getCode())+cursor);
        space.setSize(cursor);
        entries[i] = space.getCurr();
        if (info.align_mixed && (uintptr_t(entries[i]) & 31u)) std::abort();
        space.db(body.data(),body.size());
        // Round to 16 bytes and reserve a representative 16 byte gap
        // for unwind data. No Windows unwinder is called here.
        cursor += ((body.size()+15u)&~size_t(15u))+16u;
      }
      if (cursor > (slot+1)*stride) std::abort();
      if (!pass) footprint[v]=cursor-first;
      for (unsigned i=0; i<calls; ++i) tables[v][i]=entries[order[i%n]];
    }
    space.setProtectModeRE();
    std::array<double,samples> t[2]{};
    for (int sample=-1; sample<samples; ++sample) {
      unsigned before=0;
      for (unsigned x=0; x<2; ++x) {
        unsigned v=(x+pass+sample+1)&1;
        std::memcpy(&scratch,&initial,sizeof(State));
        _mm_setcsr((scratch.header.flags&1) ? scratch.header.mxcsr_vmx :
                                              scratch.header.mxcsr_fpu);
        const auto begin=std::chrono::steady_clock::now();
        d.invoke(scratch.memory,&scratch.cpu,tables[v].data(),calls);
        const double ns=std::chrono::duration<double,std::nano>(
            std::chrono::steady_clock::now()-begin).count()/calls;
        const unsigned csr=_mm_getcsr();
        _mm_setcsr(original);
        if (sample>=0) t[v][sample]=ns;
        if (!x) {
          before=csr;
          std::memcpy(&saved,&scratch,sizeof(State));
        } else if (csr!=before || std::memcmp(&saved,&scratch,sizeof(State))) {
          std::fprintf(stderr,"Working set mismatch type=%s movbe=%u n=%u pass=%u\n",
                       labels[kind],unsigned(movbe),n,pass);
          std::abort();
        } else ++checked;
      }
    }
    for (int v=0; v<2; ++v) {
      std::sort(t[v].begin(),t[v].end());
      mean[v]+=0.25*t[v][samples/2];
    }
  }
  std::printf("spread %s %u %u %u %zu %zu %.5f %.5f %d\n",
      labels[kind],unsigned(movbe),n,unsigned(shuffled),
      footprint[0],footprint[1],mean[0],mean[1],checked);
}

int Exercise() {
  Dispatch dispatch;
  Program program;
  for (bool movbe:{false,true}) {
    program.Generate(movbe);
    for (unsigned n:{32u,256u,1024u}) {
      for (unsigned k=0;k<5;++k) {
        for (bool shuffled:{false,true}) Run(program,dispatch,movbe,n,k,shuffled);
      }
    }
  }
  std::puts("PASS working sets 60 cases with 2400 paired states");
  return 0;
}
}  // namespace spread
