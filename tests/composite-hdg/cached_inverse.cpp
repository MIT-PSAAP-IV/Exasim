#include <exasim/operators.hpp>
#include <backend/Discretization/CompositeHDG/operator_check.hpp>
#include <cassert>
#include <cmath>
#ifndef COMPOSITE_TEST_DIM
#define COMPOSITE_TEST_DIM 3
#endif
using Shape=exasim::composite::Shape<COMPOSITE_TEST_DIM>;
constexpr int ND=COMPOSITE_TEST_DIM,P=Shape::P,PF=Shape::PF,Q=Shape::Q,N=Shape::N,M=Shape::M,NC=Shape::NC,FLOW=Shape::flow,AF=Shape::AF,BF=Shape::BF,HS=Shape::HS,FS=Shape::FS;

const ExasimDriverABI& GetHelmholtzModelABI(int){throw runtime_error("unused");}
const ExasimDriverABI& GetLinearElasticityModelABI(int){throw runtime_error("unused");}

static void testSourcew(double*,double*,double*,const double*,const double*,const double*,const double*,const double*,const double*,double,int,int,int,int,int,int,int,int){}
// Algebra-only mock: no physical model is evaluated by this fixture.
static ExasimDriverABI testAbi=[] {ExasimDriverABI a{};a.abi_version=kExasimDriverABIVersion;a.struct_size=sizeof(ExasimDriverABI);a.ncu=NC;a.ncw=1;a.hdgjac.HdgFlux=testSourcew;a.hdgjac.HdgSource=testSourcew;a.hdgjac.HdgSourcew=testSourcew;return a;}();
extern "C" const exasim::composite::ModelV1* GetExasimCompositeHdgModelV1(const ExasimDriverABI* a,int modelnumber){static exasim::composite::ModelV1 m{1,sizeof(exasim::composite::ModelV1),ND==3?1u:2u,100,testSourcew};return modelnumber==100 && a->hdgjac.HdgSourcew==testSourcew?&m:nullptr;}

// HIP cached LU inverse (cached_inverse.hpp). (1) The MFMA inverse (mfma_inverse.hpp) at
// every composite block size, against a direct hipBLAS getri of the same LU, with timings.
// (2) More matrices than one element batch: the hipBLAS calls are made in groups of
// ctx.batch. Every inverse is checked against its input, and the result must not depend
// on the group size beyond rounding.
#ifdef HAVE_HIP
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static std::vector<double> run(int n,int count,int group,const std::vector<double>& input){
 hipblasHandle_t handle{};CHECK_HIPBLAS(hipblasCreate(&handle));CHECK_HIPBLAS(hipblasSetStream(handle,exasim_stream::compute()));
 fieldsplit::Context ctx;ctx.cached_inverse=true;ctx.validate=true;ctx.batch=group;
 ctx.pivots=Kokkos::View<int*>("pivots",size_t(n)*count);ctx.info=Kokkos::View<int*>("info",count);
 ctx.aPointers=Kokkos::View<uintptr_t*>("a",count);ctx.cPointers=Kokkos::View<uintptr_t*>("c",count);
 Kokkos::View<double*> a("a",input.size()),c("c",input.size());Kokkos::View<int*> ipiv("ipiv",size_t(n)*count);
 auto h=Kokkos::create_mirror_view(a);std::copy(input.begin(),input.end(),h.data());Kokkos::deep_copy(a,h);
 fieldsplit::inverse(ctx,handle,a.data(),c.data(),ipiv.data(),n,count,3);
 Kokkos::fence();Kokkos::deep_copy(h,a);hipblasDestroy(handle);
 return {h.data(),h.data()+h.extent(0)};
}
// Every per-matrix hipBLAS info value must be 0 before its output is used.
static void checkInfo(const Kokkos::View<int*>& info,const char* what){
 auto h=Kokkos::create_mirror_view(info);Kokkos::deep_copy(h,info);
 for(size_t k=0;k<h.extent(0);++k)if(h(k))throw std::runtime_error(std::string(what)+" info="+std::to_string(h(k))+" for matrix "+std::to_string(k));
}
static std::vector<double> randomBlocks(int n,int count){
 std::vector<double> input(size_t(n)*n*count);unsigned s=12345u+n;
 auto rnd=[&]{s=s*1664525u+1013904223u;return double(s>>8)/double(1u<<24)-0.5;};
 for(int k=0;k<count;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i)
  input[size_t(k)*n*n+i+n*j]=rnd()+(i==j?(k%5==0?-0.1:2.0)*n*0.05:0.);  // some blocks need pivoting
 return input;
}
// Direct hipBLAS getrf+getri reference; returns the inverses and the getri time (ms).
static std::vector<double> getriReference(int n,int count,const std::vector<double>& input,float& ms){
 hipblasHandle_t handle{};CHECK_HIPBLAS(hipblasCreate(&handle));
 Kokkos::View<double*> a("a",input.size()),c("c",input.size());Kokkos::View<int*> piv("piv",size_t(n)*count),info("info",count);
 Kokkos::View<uintptr_t*> ap("ap",count),cp("cp",count);
 auto h=Kokkos::create_mirror_view(a);std::copy(input.begin(),input.end(),h.data());Kokkos::deep_copy(a,h);
 auto A=a.data(),C=c.data();auto pa=ap.data(),pc=cp.data();
 Kokkos::parallel_for("ptr",count,KOKKOS_LAMBDA(int k){pa[k]=reinterpret_cast<uintptr_t>(A+size_t(k)*n*n);pc[k]=reinterpret_cast<uintptr_t>(C+size_t(k)*n*n);});
 Kokkos::fence();
 CHECK_HIPBLAS(hipblasDgetrfBatched(handle,n,reinterpret_cast<double**>(pa),n,piv.data(),info.data(),count));
 Kokkos::fence();checkInfo(info,"reference getrf");
 hipEvent_t t0,t1;CHECK(hipEventCreate(&t0));CHECK(hipEventCreate(&t1));CHECK(hipEventRecord(t0,0));
 CHECK_HIPBLAS(hipblasDgetriBatched(handle,n,reinterpret_cast<double**>(pa),n,piv.data(),reinterpret_cast<double**>(pc),n,info.data(),count));
 CHECK(hipEventRecord(t1,0));CHECK(hipEventSynchronize(t1));CHECK(hipEventElapsedTime(&ms,t0,t1));
 checkInfo(info,"reference getri");
 Kokkos::deep_copy(h,c);hipblasDestroy(handle);
 return {h.data(),h.data()+h.extent(0)};
}
// MFMA inverse from the same LU; returns the inverses and the kernel time (ms), or empty if unsupported.
static std::vector<double> mfmaInverse(int n,int count,const std::vector<double>& input,float& ms){
 hipblasHandle_t handle{};CHECK_HIPBLAS(hipblasCreate(&handle));
 Kokkos::View<double*> a("a",input.size()),c("c",input.size());Kokkos::View<int*> piv("piv",size_t(n)*count),info("info",count);
 Kokkos::View<uintptr_t*> ap("ap",count);
 auto h=Kokkos::create_mirror_view(a);std::copy(input.begin(),input.end(),h.data());Kokkos::deep_copy(a,h);
 auto A=a.data();auto pa=ap.data();
 Kokkos::parallel_for("ptr",count,KOKKOS_LAMBDA(int k){pa[k]=reinterpret_cast<uintptr_t>(A+size_t(k)*n*n);});
 Kokkos::fence();
 CHECK_HIPBLAS(hipblasDgetrfBatched(handle,n,reinterpret_cast<double**>(pa),n,piv.data(),info.data(),count));
 CHECK(hipDeviceSynchronize());checkInfo(info,"MFMA input getrf");
 hipEvent_t t0,t1;CHECK(hipEventCreate(&t0));CHECK(hipEventCreate(&t1));CHECK(hipEventRecord(t0,0));
 const bool used=fieldsplit::compositeMfmaInverse(a.data(),piv.data(),c.data(),n,count,0);
 CHECK(hipEventRecord(t1,0));CHECK(hipEventSynchronize(t1));CHECK(hipEventElapsedTime(&ms,t0,t1));
 hipblasDestroy(handle);if(!used)return {};
 Kokkos::deep_copy(h,c);return {h.data(),h.data()+h.extent(0)};
}
int main(int argc,char** argv){Kokkos::initialize(argc,argv);int code=0;try{
 // MFMA inverse against hipBLAS getri at every CNS5air block size (compile-time extents) and at
 // runtime extents: odd sizes, tile boundaries, other species counts/orders/element types, the maximum.
 printf("COMPOSITE_MFMA_INVERSE device_supported=%d\n",int(fieldsplit::compositeMfmaDevice()));
 for(int n:{12,36,48,54,108,135,270, 1,7,16,17,24,40,63,90,120,200,256,288}) {
  const int count=n>=108?1024:4096;const auto input=randomBlocks(n,count);
  float tg=0.f,tm=0.f;const auto ref=getriReference(n,count,input,tg);const auto inv=mfmaInverse(n,count,input,tm);
  if(inv.empty()){check(!fieldsplit::compositeMfmaDevice(),"MFMA inverse declined a supported size");printf("COMPOSITE_MFMA_INVERSE n=%d skipped (no FP64 MFMA)\n",n);continue;}
  double diff=0.,worst=0.;
  for(size_t i=0;i<inv.size();++i){
   check(std::isfinite(inv[i])&&std::isfinite(ref[i]),"MFMA or getri inverse is not finite");  // std::max would drop a NaN
   diff=std::max(diff,std::abs(inv[i]-ref[i])/(1.+std::abs(ref[i])));
  }
  for(int k=0;k<count;k+=count/8) {
   const double* A=input.data()+size_t(k)*n*n;const double* X=inv.data()+size_t(k)*n*n;
   for(int j=0;j<n;++j)for(int i=0;i<n;++i){double sum=0.;for(int l=0;l<n;++l)sum+=A[i+n*l]*X[l+n*j];check(std::isfinite(sum),"MFMA AX is not finite");worst=std::max(worst,std::abs(sum-(i==j?1.:0.)));}
  }
  printf("COMPOSITE_MFMA_INVERSE n=%d matrices=%d max_rel_diff_vs_getri=%.3e max|AX-I|=%.3e getri_ms=%.3f mfma_ms=%.3f\n",n,count,diff,worst,tg,tm);
  check(diff<1.e-10,"MFMA inverse differs from getri");check(worst<1.e-8,"MFMA inverse residual");
 }
 {const int n=fieldsplit::maxMfmaInverse+1;const auto input=randomBlocks(n,2);float tm=0.f;
  check(mfmaInverse(n,2,input,tm).empty(),"MFMA inverse accepted a size above its maximum");}
 for(int n:{27,54,270}) {
  const int count=37;const auto input=randomBlocks(n,count);
  const auto whole=run(n,count,count,input);
  double worst=0.,spread=0.;
  for(int group:{1,8,count}) {
   const auto inv=run(n,count,group,input);
   for(int k=0;k<count;++k) {
    const double* A=input.data()+size_t(k)*n*n;const double* X=inv.data()+size_t(k)*n*n;
    for(int j=0;j<n;++j)for(int i=0;i<n;++i){
     double sum=0.;for(int l=0;l<n;++l)sum+=A[i+n*l]*X[l+n*j];
     check(std::isfinite(sum),"cached inverse is not finite");  // std::max would drop a NaN
     worst=std::max(worst,std::abs(sum-(i==j?1.:0.)));
    }
   }
   for(size_t i=0;i<inv.size();++i){
    check(std::isfinite(inv[i])&&std::isfinite(whole[i]),"cached inverse is not finite");
    spread=std::max(spread,std::abs(inv[i]-whole[i])/(1.+std::abs(whole[i])));
   }
  }
  printf("COMPOSITE_CACHED_INVERSE n=%d matrices=%d max|AX-I|=%.3e max_group_spread=%.3e\n",n,count,worst,spread);
  check(worst<1.e-8,"cached inverse residual");check(spread<1.e-8,"cached inverse depends on group size");
 }
 printf("COMPOSITE_CACHED_INVERSE_PASS\n");
 }catch(const std::exception& e){fprintf(stderr,"COMPOSITE_CACHED_INVERSE_FAIL %s\n",e.what());code=1;}Kokkos::finalize();return code;}
#else
int main(){return 0;}
#endif
