#include <exasim/operators.hpp>
#include <backend/Discretization/CompositeHDG/operator_check.hpp>
#ifndef COMPOSITE_TEST_DIM
#define COMPOSITE_TEST_DIM 3
#endif
using Shape=exasim::composite::Shape<COMPOSITE_TEST_DIM>;
constexpr int ND=COMPOSITE_TEST_DIM,P=Shape::P,PF=Shape::PF,Q=Shape::Q,M=Shape::M,NC=Shape::NC,BF=Shape::BF,HS=Shape::HS,NF=4*ND-1;

const ExasimDriverABI& GetHelmholtzModelABI(int){throw runtime_error("unused");}
const ExasimDriverABI& GetLinearElasticityModelABI(int){throw runtime_error("unused");}

static void testSourcew(double*,double*,double*,const double*,const double*,const double*,const double*,const double*,const double*,double,int,int,int,int,int,int,int,int){}
// Algebra-only mock: no physical model is evaluated by this fixture.
static ExasimDriverABI testAbi=[] {ExasimDriverABI a{};a.abi_version=kExasimDriverABIVersion;a.struct_size=sizeof(ExasimDriverABI);a.ncu=NC;a.ncw=1;a.hdgjac.HdgFlux=testSourcew;a.hdgjac.HdgSource=testSourcew;a.hdgjac.HdgSourcew=testSourcew;return a;}();
extern "C" const exasim::composite::ModelV1* GetExasimCompositeHdgModelV1(const ExasimDriverABI* a,int modelnumber){static exasim::composite::ModelV1 m{1,sizeof(exasim::composite::ModelV1),ND==3?1u:2u,100,testSourcew};return modelnumber==100 && a->hdgjac.HdgSourcew==testSourcew?&m:nullptr;}

// compositeasmreuse (field_split.hpp): the Schwarz inverse and its trace basis are kept for
// asm_reuse setups, applied unchanged while reused, rebuilt after the period or after a
// poor linear solve, and the rebuilt inverse matches a build without reuse.
#ifdef HAVE_HIP
static constexpr int backend=3;
struct TestBlas {
 hipblasHandle_t handle{};
 TestBlas(){CHECK_HIPBLAS(hipblasCreate(&handle));CHECK_HIPBLAS(hipblasSetStream(handle,exasim_stream::compute()));CHECK_HIPBLAS(hipblasSetPointerMode(handle,HIPBLAS_POINTER_MODE_HOST));}
 ~TestBlas(){hipblasDestroy(handle);}
};
#else
static constexpr int backend=0;
struct TestBlas {int handle=0;};
#endif
using V=Kokkos::View<double*>;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static std::vector<double> host(V v){auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),v);return {h.data(),h.data()+h.extent(0)};}
static void put(V v,const std::vector<double>& values){auto h=Kokkos::create_mirror_view(v);std::copy(values.begin(),values.end(),h.data());Kokkos::deep_copy(v,h);}
static double diff(const std::vector<double>& a,const std::vector<double>& b){double d=0.;for(size_t i=0;i<a.size();++i)d=std::max(d,std::abs(a[i]-b[i])/(1.+std::abs(b[i])));return d;}
// Diagonally dominant compact H for both elements; scale changes every entry.
static std::vector<double> compactH(double scale){
 std::vector<double> h(2*HS,0.);
 for(int e=0;e<2;++e)for(int field=0;field<5;++field){const int m=field?Q:BF,off=field?BF*BF+(field-1)*Q*Q:0;
  for(int c=0;c<m;++c)for(int r=0;r<m;++r)h[size_t(e)*HS+off+r+m*c]=scale*((r==c?5.:0.)+.001*std::sin(.017*(r+3*c)+e+field));}
 return h;
}
static void setBasis(V basis,double shift){
 std::vector<double> values(basis.extent(0));
 for(size_t p=0;p<values.size()/9;++p){double sum=0.;for(int s=0;s<5;++s){values[9*p+s]=.01+(s+1)*(.1+.001*((p+int(10*shift))%7));sum+=values[9*p+s];}
  for(int s=0;s<5;++s)values[9*p+s]/=sum;for(int s=0;s<4;++s)values[9*p+5+s]=.13*(s+1)+.002*(p%3)+shift;}
 put(basis,values);
}
int main(int argc,char** argv){
 Kokkos::initialize(argc,argv);int code=0;
 try{
  TestBlas blas;
  commonstruct c{};c.grid.nd=ND;c.grid.npe=P;c.grid.npf=PF;c.meshsizes.nfe=2*ND;c.meshsizes.ne=2;c.meshsizes.ne1=2;c.meshsizes.neb=1;c.meshsizes.nf=NF;
  c.components.ncu=NC;c.components.nc=Shape::state;c.components.nco=Shape::other;c.components.ncw=1;c.solverparams.preconditioner=1;c.backend=backend;
  c.compositeConfig.enabled=true;c.compositeConfig.batch=1;c.driver_abi=&testAbi;c.modelnumber=100;c.mpiRank=0;c.cublasHandle=blas.handle;
  auto c0=c;c.compositeConfig.asmReuse=2;
  fieldsplit::Context ctx,plain;ctx.init(c);plain.init(c0);
  check(ctx.asm_reuse==2 && plain.asm_reuse==0,"asm_reuse from configuration");
  check(ctx.bytes()==fieldsplit::Context::plannedBytes(c) && plain.bytes()==fieldsplit::Context::plannedBytes(c0),"allocation ledger");
  Kokkos::View<int*> ec("ec",2*Q),f2e("f2e",4*NF);auto eh=Kokkos::create_mirror_view(ec),fh=Kokkos::create_mirror_view(f2e);
  for(int e=0;e<2;e++)for(int lf=0;lf<2*ND;lf++)for(int node=0;node<PF;node++)eh[e*Q+lf*PF+node]=lf==0?(e?PF-1-node:node):PF*(e?lf+2*ND-1:lf)+node;
  for(int f=0;f<NF;f++){fh[4*f]=f<2*ND?0:1;fh[4*f+1]=f<2*ND?f:f-(2*ND-1);fh[4*f+2]=-1;fh[4*f+3]=-1;}
  fh[2]=1;fh[3]=0;Kokkos::deep_copy(ec,eh);Kokkos::deep_copy(f2e,fh);
  meshstruct mesh{};mesh.elemcon=ec.data();mesh.f2e=f2e.data();
  V ch("H",2*HS),be("ASM",2*HS),be0("ASM plain",2*HS),temp("temp",size_t(M)*M),x("x",2*M),y("y",2*M);
  std::vector<int> pivots(M);resstruct res{};res.ipiv=pivots.data();res.H=ch.data();tempstruct tmp{};tmp.tempn=temp.data();
  std::vector<double> xv(2*M);for(size_t k=0;k<xv.size();++k)xv[k]=std::sin(.031*k);put(x,xv);
  auto apply=[&](fieldsplit::Context& k,V matrix,commonstruct& cc){fieldsplit::multiply(k,y.data(),matrix.data(),x.data(),0,2,mesh,cc,backend,true);return host(y);};
  auto applySecond=[&](fieldsplit::Context& k,V matrix,commonstruct& cc){
   fieldsplit::multiply(k,y.data()+M,matrix.data()+fieldsplit::ASMstorageSlots(k),x.data()+M,1,1,mesh,cc,backend,true);
   auto all=host(y);return std::vector<double>(all.begin()+M,all.end());};
  auto reference=[&](double scale,double shift){   // build without reuse on the same inputs
   put(ch,compactH(scale));setBasis(plain.vy,shift);setBasis(plain.ty,shift);
   fieldsplit::schwarz(plain,be0.data(),ch.data(),res,mesh,tmp,c0,backend);return apply(plain,be0,c0);};

  // Setup 1: built. Same apply as a build without reuse.
  put(ch,compactH(1.));setBasis(ctx.vy,0.);setBasis(ctx.ty,0.);
  fieldsplit::schwarz(ctx,be.data(),ch.data(),res,mesh,tmp,c,backend);
  check(ctx.asm_cache.valid && ctx.asm_cache.builds==1 && ctx.asm_cache.age==1,"first setup builds");
  const auto y1=apply(ctx,be,c),r1=reference(1.,0.);
  printf("COMPOSITE_ASM_REUSE build_vs_plain=%.3e\n",diff(y1,r1));check(diff(y1,r1)<1.e-12,"reused build differs from plain build");
  const auto y1b=applySecond(ctx,be,c);check(diff(y1b,std::vector<double>(y1.begin()+M,y1.end()))<1.e-14,"element offset into reused inverse");

  // Setup 2: reused. New H, new trace basis and a scribbled res.K leave the apply unchanged.
  put(ch,compactH(1.3));setBasis(ctx.ty,.05);Kokkos::deep_copy(be,7.);
  fieldsplit::schwarz(ctx,be.data(),ch.data(),res,mesh,tmp,c,backend);
  check(ctx.asm_cache.builds==1 && ctx.asm_cache.reuses==1 && ctx.asm_cache.age==2,"second setup reuses");
  const auto y2=apply(ctx,be,c);check(diff(y2,y1)==0.,"reused apply changed");
  const auto live=host(ctx.ty);check(live!=host(ctx.asm_cache.basis),"cached basis tracks the live basis");

  // Setup 3: period reached, rebuilt from the new H and basis.
  fieldsplit::schwarz(ctx,be.data(),ch.data(),res,mesh,tmp,c,backend);
  check(ctx.asm_cache.builds==2 && ctx.asm_cache.age==1,"rebuild after the period");
  const auto y3=apply(ctx,be,c),r3=reference(1.3,.05);
  printf("COMPOSITE_ASM_REUSE rebuild_vs_plain=%.3e changed=%.3e\n",diff(y3,r3),diff(y3,y1));
  check(diff(y3,r3)<1.e-12,"rebuilt inverse differs from plain build");check(diff(y3,y1)>1.e-6,"rebuild did not take the new inputs");

  // Setup 4: a poor linear solve forces a rebuild before the period ends.
  c.asmRefreshRequested=true;put(ch,compactH(.8));setBasis(ctx.ty,.1);
  fieldsplit::schwarz(ctx,be.data(),ch.data(),res,mesh,tmp,c,backend);
  check(ctx.asm_cache.builds==3 && ctx.asm_cache.age==1 && !c.asmRefreshRequested,"poor solve forces a rebuild");
  const auto y4=apply(ctx,be,c),r4=reference(.8,.1);check(diff(y4,r4)<1.e-12,"forced rebuild differs from plain build");
  printf("COMPOSITE_ASM_REUSE_PASS builds=%u reuses=%u\n",ctx.asm_cache.builds,ctx.asm_cache.reuses);
 }catch(const std::exception& e){fprintf(stderr,"COMPOSITE_ASM_REUSE_FAIL %s\n",e.what());code=1;}
 Kokkos::finalize();return code;
}
