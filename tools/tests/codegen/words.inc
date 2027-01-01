// Released under the BSD license in LICENSE.
// Compare the real PPC decoders and emitter against an independent byte
// reference. The bridge passes ordinary test RAM without any game module.
#include <sys/mman.h>
#include <new>

namespace xe::cpu::ppc {
int InstrEmit_lbz(PPCHIRBuilder&, const InstrData&);
int InstrEmit_lhz(PPCHIRBuilder&, const InstrData&);
int InstrEmit_lha(PPCHIRBuilder&, const InstrData&);
int InstrEmit_lwz(PPCHIRBuilder&, const InstrData&);
int InstrEmit_stb(PPCHIRBuilder&, const InstrData&);
int InstrEmit_sth(PPCHIRBuilder&, const InstrData&);
int InstrEmit_stw(PPCHIRBuilder&, const InstrData&);
}

static int WordOpcode(int kind,int j) {
  if (kind == 7) return j & 3;
  if (kind == 8) return 4 + j % 3;
  return kind;
}
static int WordStep(int shape,int j) {
  switch (shape & 3) {
    case 0: return j*4;
    case 1: return 60-j*7;
    case 2: return -22+j;
    default: return -31 + 13*j;
  }
}
static void WordInstructions(ppc::PPCHIRBuilder& b, int n, int shape, unsigned base) {
  using namespace xe::cpu::ppc;
  static const auto ops = std::array{InstrEmit_lbz,InstrEmit_lhz,InstrEmit_lha,
      InstrEmit_lwz,InstrEmit_stb,InstrEmit_sth,InstrEmit_stw};
  for (int j=0;j<n;++j) {
    InstrData instr{};
    instr.address=0x82110000 + 4*j;
    b.SourceOffset(instr.address);
    b.trace_info_.dest_count=0;
    instr.D.RA=base;
    instr.D.RT=16+j;
    instr.D.DS=uint16_t(WordStep(shape,j));
    if (ops[WordOpcode(shape/4,j)](b,instr)) std::abort();
  }
}

static void SeedWord(State& s, unsigned base, unsigned trial) {
  std::memset(&s,0,sizeof(s));
  s.header.Ox1000=4096;
  s.header.flags=2u;
  s.header.mxcsr_fpu=0x1F80;
  s.header.mxcsr_vmx=0x9FC0;
  for (unsigned r=0;r<32;++r)
    s.cpu.r[r]=0xfcd93411342bc7ffULL ^ (r+trial*8)*0x98123456764dfb17ULL;
  s.cpu.r[base]=0x8987654300000000ULL + 1024 + (trial%16);
  for (int j=900;j<1280;++j) s.memory[j]=uint8_t(j*113 + (trial+5)*57);
}

static void WordReference(Context& ctx, uint8_t* memory, int n, int shape,
                          unsigned base, bool windows) {
  for (int j=0;j<n;++j) {
    const int opcode=WordOpcode(shape/4,j);
    constexpr int widths[]={1,2,2,4,1,2,4};
    const int count=widths[opcode];
    uint32_t address=uint32_t(ctx.r[base])+WordStep(shape,j);
    if (windows && address>=0xE0000000u) address+=4096;
    uint8_t* dest=memory+address;
    if (opcode<4) {
      uint64_t v=0;
      for (int i=0;i<count;++i) v=(v<<8)|dest[i];
      if (opcode==2 && (v & 0x8000)) v|=0xffffffffffff0000ULL;
      ctx.r[16+j]=v;
    } else {
      for (int i=0;i<count;++i) dest[i]=uint8_t(ctx.r[16+j]>>(8*(count-1-i)));
    }
  }
}

// Reserve address space, then commit only the few test windows. Use the
// same context low word as ThreadState::AllocateContext. The guards leave
// room for unaligned scalar accesses that start at the last guest byte.
struct BoundaryRam {
  static constexpr size_t span=size_t(1)<<32;
  static constexpr size_t page=65536;
  static constexpr uint32_t split=0xE0000000;
  static constexpr size_t bytes=span+3*page;
  uint8_t* ram;
  uint8_t* where;
  State* s;
  static uint8_t* Reserve() {
    auto p=static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0));
    if (p==MAP_FAILED) std::abort();
    return p;
  }
  static void Open(uint8_t* pos,size_t size) {
    if (mprotect(pos,size,PROT_READ|PROT_WRITE)) std::abort();
  }
  BoundaryRam() {
    where=Reserve();
    ram=Reserve();
    auto offset=uint32_t(split-uint32_t(uintptr_t(where)));
    const size_t pos=offset<page ? span+offset : offset;
    Open(where+pos-page,2*page);
    static_assert(sizeof(State)<page && alignof(State)==4096);
    s=::new (where+pos-4096) State{};
    if (uint32_t(uintptr_t(&s->cpu))!=split) std::abort();
    Open(ram,page);
    Open(ram+span-page,page*2);
    Open(ram+split-page,page*2);
  }
  ~BoundaryRam() {
    s->~State();
    if (munmap(where,bytes)||munmap(ram,bytes)) std::abort();
  }
  static constexpr std::array<size_t,5> slices={
    0,4096-256,span-4096-256,span-256,split-256
  };
  static constexpr size_t extra=split+4096-256;
  template<typename Visit> void Each(Visit visit) {
    for (auto off:slices) visit(ram+off,off);
    visit(ram+extra,extra);
  }
  void Start(uint32_t addr) {
    SeedWord(*s,3,addr);
    s->cpu.r[3]=0x1111ffff00000000ULL+addr;
    Each([](uint8_t* p,size_t off) {
      for (unsigned i=0;i<512;++i) p[i]=uint8_t((i*37)^((off>>10)*5));
    });
  }
  void CompareTo(BoundaryRam& other) {
    if (std::memcmp(s,other.s,sizeof(State))) std::abort();
    Each([&](uint8_t* p,size_t off) {
      if (std::memcmp(p,other.ram+off,512)) std::abort();
    });
  }
};
static int ExerciseWords(const Run& bridge,bool bench) {
  unsigned pairs=0,changed=0,ordinary=0,limits=0;
  State a{},b{},reference{};
  BoundaryRam left,right;
  for (unsigned base : {3u,1u,13u}) {
    for (bool movbe : {false,true}) {
      for (int kind=0;kind<9;++kind) {
        for (int n : {2,3,4,5,6,8}) {
          for (int layout=0;layout<4;++layout) {
            const int shape=kind*4+layout;
            Native stock(kWords,n,shape,movbe,true,true,base,7,false);
            Native fast(kWords,n,shape,movbe,true,true,base,7,true);
            const bool different=!stock.SameCode(fast);
            const bool load=kind<4 || kind==7;
            const bool expect=base==3 ? n>=(load ? 6 : 3) : (load ? n<6 : n<3);
            if (different!=expect) {
              std::fprintf(stderr,"word selection mismatch r%u n%d kind%d layout%d movbe%d\n",
                           base,n,kind,layout,movbe);
              return 1;
            }
            ++pairs;
            changed+=different;
            for (unsigned j=0;j<16;++j) {
              SeedWord(a,base,j);
              std::memcpy(&b,&a,sizeof(a));
              std::memcpy(&reference,&a,sizeof(a));
              WordReference(reference.cpu,reference.memory,n,shape,base,false);
              auto csr1 = execute(bridge,stock,a,1);
              auto csr2 = execute(bridge,fast,b,1);
              if (csr1!=csr2 || std::memcmp(&a,&b,sizeof(a)) ||
                  std::memcmp(&reference,&a,sizeof(a))) {
                std::fprintf(stderr,"word mismatch r%u n%d shape%d movbe%d input%u baseline_ok%d\n",
                    base,n,shape,movbe,j,!std::memcmp(&reference,&a,sizeof(a)));
                return 1;
              }
              ++ordinary;
            }
            if (base==3) {
              for (uint32_t addr:{0u,1u,16u,33u,0xDFFFFFC0u,0xDFFFFFF0u,
                    0xDFFFFFFFu,0xE0000000u,0xE0000005u,0xE0000020u,
                    0xFFFFEFC0u,0xFFFFEFFEu,0xFFFFF000u,0xFFFFF010u,
                    0xFFFFFFF0u,0xFFFFFFFFu}) {
                right.Start(addr);
                WordReference(right.s->cpu,right.ram,n,shape,base,true);
                for (auto* body:{&stock,&fast}) {
                  left.Start(addr);
                  bridge.invoke(left.ram,&left.s->cpu,body->e.getCode(),1);
                  left.CompareTo(right);
                }
                ++limits;
              }
            }
            if (bench && base!=13) {
              auto t = Paired(bridge, stock, fast, 32768,
                  [&](State& s) { SeedWord(s, base, 5); }, true);
              std::printf("word %u %u %d %d %d %d %zu %zu %.5f %.5f\n",base,
                         unsigned(movbe),kind,n,layout,different,stock.e.getSize(),fast.e.getSize(),
                         t.mean[0],t.mean[1]);
            }
          }
        }
      }
    }
  }
  if (pairs!=1296 || ordinary!=20736 || limits!=6912 || changed!=624) return 1;
  std::printf("PASS integer streams %u pairs, %u changed, %u normal, %u boundary references\n",
              pairs,changed,ordinary,limits);
  return 0;
}
