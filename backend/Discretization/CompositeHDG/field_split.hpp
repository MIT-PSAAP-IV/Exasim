#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <limits>
#include "composite_finite.hpp"
#include "../../Common/storage_index.hpp"
#include "../../Solution/newton_schedule.hpp"
#ifdef HAVE_HIP
#include "../../Common/hip_storage.hpp"
#endif
namespace fieldsplit {
using View=Kokkos::View<double*>;
// Composite dimensions of this run: the split comes from the resolved model contract
// (readInput), or is resolved here for callers that build commonstruct directly.
template<class C> inline exasim::composite::Dimensions dimensions(const C& c){
 auto split=c.compositeConfig.split;
 if(split.basis==exasim::composite::unresolved)split=exasim::composite::resolveModel(*c.driver_abi,c.modelnumber,c.grid.nd).split;
 return exasim::composite::dimensions(c.grid.nd,c.grid.npe,c.grid.npf,c.meshsizes.nfe,c.components.ncu,c.components.nc,c.components.nco,split);
}
inline int checkedCount(uint64_t count,const char* name){
 if(count>uint64_t(std::numeric_limits<int>::max()))throw std::runtime_error(std::string("3D HDG array extent exceeds signed 32-bit interface: ")+name+" count="+std::to_string(count));
 return int(count);
}
inline size_t checkedStorage(uint64_t count,const char* name){
 return exasim::index::storageCount<double>(count,name);
}
// Use the same execution stream as the previous Kokkos operation, preserving
// assembly/communication ordering. CPU/CUDA retain their existing chunk path.
template<class T> inline void setStorage(T* p,T value,size_t n){
 exasim::index::storageCount<T>(n,"setStorage");
#ifdef HAVE_HIP
 CHECK(exasim::index::forEachHip(n,Kokkos::DefaultExecutionSpace().hip_stream(),
       [=] __device__ (auto i){p[i]=value;}));return;
#endif
 if(n<=size_t(std::numeric_limits<int>::max())){ArraySetValue(p,value,int(n));return;}
 constexpr size_t chunk=size_t(1)<<28;
 for(size_t off=0;off<n;off+=chunk)ArraySetValue(p+off,value,int(std::min(chunk,n-off)));
}
template<class T> inline void copyStorage(T* dst,const T* src,size_t n){
 exasim::index::storageCount<T>(n,"copyStorage");
#ifdef HAVE_HIP
 CHECK(exasim::index::forEachHip(n,Kokkos::DefaultExecutionSpace().hip_stream(),
       [=] __device__ (auto i){dst[i]=src[i];}));return;
#endif
 if(n<=size_t(std::numeric_limits<int>::max())){ArrayCopy(dst,src,int(n));return;}
 constexpr size_t chunk=size_t(1)<<28;
 for(size_t off=0;off<n;off+=chunk)ArrayCopy(dst+off,src+off,int(std::min(chunk,n-off)));
}
// Batch allocation policy: applications may reduce storage only together with
// a matching whole-function implementation. Counts are doubles per element.
struct BatchStorage {size_t h,f,work,k,d,b,g;bool work_in_arena=false;};
template<class C> inline BatchStorage nativeBatchStorage(const C& c) {
 const auto d=fieldsplit::dimensions(c);
 const size_t nv=size_t(c.grid.npe)*c.components.ncu;
 const size_t nt=size_t(c.grid.npf)*c.meshsizes.nfe*c.components.ncu;
 const size_t nq=size_t(c.grid.npe)*c.components.ncq;
 return {size_t(d.M)*d.M,size_t(d.N)*d.M,size_t(d.work),nt*nv,nv*nv,nv*nq,nt*nq};
}
template<class ExecutionSpace> struct HDGStoragePolicy {
 template<class C> static BatchStorage plan(const C& c){return nativeBatchStorage(c);}
};
#ifdef EXASIM_HDG_STORAGE_OVERRIDE_HEADER
#include EXASIM_HDG_STORAGE_OVERRIDE_HEADER
#endif
template<class C> inline BatchStorage batchStorage(const C& c) {
 return HDGStoragePolicy<Kokkos::DefaultExecutionSpace>::plan(c);
}
#ifndef USE_FLOAT
#include "boundary_storage.hpp"
struct Context;
#include "shapes.hpp"
struct Context {
 exasim::composite::Model model{};
 exasim::composite::Dimensions dims{};
 int kernel=0; // KernelKind (shapes.hpp): compiled CNS5air P2 shapes or the runtime shapes
 bool validate=false,validated=false;
 bool enabled=false,shared=true,cached_inverse=false,species_batch=true,asm_fp32=false,species_kron=false;
 int dimension=3;
 int n=0,m=0,ne=0,owned=0,batch=0;
 // compositeasmreuse: keep the FP32 Schwarz inverse for asm_reuse preconditioner setups
 // (0: rebuild at every setup). The inverse lives in its own buffer, because assembly and
 // the Krylov vectors reuse res.K, together with the trace basis it was built in.
 int asm_reuse=0;
 struct AsmCache {View inverse,basis;int age=0;bool valid=false;unsigned builds=0,reuses=0;} asm_cache;
 std::shared_ptr<void> extension; // Optional case-owned policy state; released before Kokkos teardown.
 View hf,ff,ownedWork,vy,ty,vecin,vecout,thermal;
 Kokkos::View<double*,Kokkos::MemoryTraits<Kokkos::Unmanaged>> work;
 void borrowWork(double* ptr,size_t count){
  if(ownedWork.extent(0))throw std::runtime_error("cannot borrow over owned field workspace");
  work=decltype(work)(ptr,count);
 }
 BoundaryRows boundary;
 Kokkos::View<int*> asm_status,pivots,info,basisPivots;
 Kokkos::View<uintptr_t*> aPointers,cPointers;
 // Basis workspace per point: reacting-flow thermal state, or the model-basis staging
 // (state, w, L and an inverse work block).
 static size_t basisDoubles(const exasim::composite::Dimensions& d,int ncw){
  return d.basis==exasim::composite::reactingFlow?size_t(d.thermal):size_t(d.NC)+ncw+2*size_t(d.NC)*d.NC;
 }
 // Matrices per inverse call (LU pivots/pointers): element blocks, or model-basis points.
 static size_t inverseMatrices(const exasim::composite::Dimensions& d,size_t batch){
  size_t v=size_t(d.maxMatrices)*batch;if(d.basis==exasim::composite::modelBasis)v=std::max(v,batch*d.P);return v;
 }
 static size_t pivotCount(const exasim::composite::Dimensions& d,size_t batch){
  size_t v=size_t(d.maxBlock)*batch;if(d.basis==exasim::composite::modelBasis)v=std::max(v,batch*d.P*d.NC);return v;
 }
 template<class C> static size_t plannedBytes(const C& c){
  const auto d=fieldsplit::dimensions(c);
  const size_t batch=c.meshsizes.neb,owned=c.meshsizes.ne1,nf=c.meshsizes.nf;
  const auto storage=batchStorage(c);
  size_t bytes=8*(batch*(storage.h+storage.f+(storage.work_in_arena?0:storage.work))+owned*d.P*size_t(d.Y)+nf*d.PF*size_t(d.Y)+2*size_t(std::max(d.N,d.M))*owned+batch*d.P*basisDoubles(d,c.components.ncw))+sizeof(int);
  if(d.basis==exasim::composite::modelBasis)bytes+=sizeof(int)*batch*d.P*d.NC;
#ifdef HAVE_HIP
  bytes+=sizeof(int)*(pivotCount(d,batch)+inverseMatrices(d,batch))+sizeof(uintptr_t)*2*inverseMatrices(d,batch);
#endif
  if(c.compositeConfig.asmReuse>0)bytes+=8*(owned*size_t((d.HS+1)/2)+nf*d.PF*size_t(d.Y));
  return bytes+BoundaryRows::plannedBytes(c);
 }
 void init(const commonstruct& c){
  enabled=c.compositeConfig.enabled;asm_fp32=enabled;
  if(!enabled)return;
  if((c.meshsizes.nfe!=2*c.grid.nd&&c.meshsizes.nfe!=c.grid.nd+1)||c.solverparams.preconditioner!=1||c.couplingparams.coupledinterface>0||c.outputparams.debugMode)
    throw std::runtime_error("compositehdg requires triangle/tetrahedron or quadrilateral/hexahedron HDG, elemental ASM, no coupled interfaces/debug dumps");
  if(c.backend==2)throw std::runtime_error("compositehdg CUDA is not validated; use HIP or CPU");
  model=exasim::composite::resolveModel(*c.driver_abi,c.modelnumber,c.grid.nd);
  if(c.compositeConfig.split.basis!=exasim::composite::unresolved && std::memcmp(&c.compositeConfig.split,&model.split,sizeof(model.split)))
    throw std::runtime_error("compositehdg: model split changed after the input was read");
  auto cc=c;cc.compositeConfig.split=model.split;dims=fieldsplit::dimensions(cc);
  if(dims.basis==exasim::composite::reactingFlow && c.components.ncw!=1)
    throw std::runtime_error("compositehdg reacting flow requires one w field (temperature)");
  kernel=selectKernel(dims);
  const auto& d=dims;
  validate=std::getenv("EXASIM_COMPOSITE_VALIDATE")!=nullptr;
  dimension=d.nd;n=d.N;m=d.M;
  ne=c.meshsizes.ne;owned=c.meshsizes.ne1;batch=c.meshsizes.neb;
  exasim::index::storageProduct<double>(d.HS,ne,"compact H");
  exasim::index::storageProduct<double>(d.FS,ne,"compact F");
  const auto storage=batchStorage(c);
  hf=View("FS batch full H",storage.h*batch);ff=View("FS batch full F",storage.f*batch);
  // Sequential group work: A,E,G,S,rv,rh,zv,F. Neither full assembly input
  // is overwritten until every group has been extracted and condensed.
  if(!storage.work_in_arena){ownedWork=View("FS sequential field workspace",size_t(batch)*storage.work);work=ownedWork;}
  vy=View("FS volume basis",size_t(owned)*d.P*d.Y);ty=View("FS trace basis",size_t(c.meshsizes.nf)*d.PF*d.Y);
  // Volume (N) and trace (M) vectors share these; either can be larger (N>M for quads at P>=4).
  vecin=View("FS packed volume or trace input",size_t(std::max(d.N,d.M))*owned);vecout=View("FS packed output",size_t(std::max(d.N,d.M))*owned);
  thermal=View("FS basis workspace",size_t(batch)*d.P*basisDoubles(d,c.components.ncw));
  if(d.basis==exasim::composite::modelBasis)basisPivots=Kokkos::View<int*>("FS basis pivots",size_t(batch)*d.P*d.NC);
  asm_status=Kokkos::View<int*>("FS ASM validity",1);
  asm_reuse=c.compositeConfig.asmReuse;
  if(asm_reuse>0){asm_cache.inverse=View("FS reused FP32 ASM inverse",size_t(owned)*((d.HS+1)/2));asm_cache.basis=View("FS reused ASM trace basis",ty.extent(0));}
#ifdef HAVE_HIP
  cached_inverse=c.backend==3;
  pivots=Kokkos::View<int*>("FS LU pivots",pivotCount(d,batch));
  info=Kokkos::View<int*>("FS LU info",inverseMatrices(d,batch));
  aPointers=Kokkos::View<uintptr_t*>("FS LU inputs",inverseMatrices(d,batch));cPointers=Kokkos::View<uintptr_t*>("FS LU outputs",inverseMatrices(d,batch));
#endif
 }
 void initBoundary(const commonstruct& c,const meshstruct& mesh){boundary.init(c,mesh);}
 void clear(){extension.reset();boundary.clear();asm_cache=AsmCache{};hf=View();ff=View();work={};ownedWork=View();vy=View();ty=View();vecin=View();vecout=View();thermal=View();asm_status={};pivots={};info={};basisPivots={};aPointers={};cPointers={};}
 size_t bytes()const{return boundary.bytes()+8*(asm_cache.inverse.extent(0)+asm_cache.basis.extent(0)+hf.extent(0)+ff.extent(0)+ownedWork.extent(0)+vy.extent(0)+ty.extent(0)+vecin.extent(0)+vecout.extent(0)+thermal.extent(0))+sizeof(int)*(asm_status.extent(0)+pivots.extent(0)+info.extent(0)+basisPivots.extent(0))+sizeof(uintptr_t)*(aPointers.extent(0)+cPointers.extent(0));}
};

#include "cached_inverse.hpp"
inline int Hstride(Context& ctx){return ctx.dims.HS;}
inline int Fstride(Context& ctx){return ctx.dims.FS;}
inline int ASMstride(Context& ctx){return Hstride(ctx);}
// FP32 ASM inverses use an even float stride, so each element starts on a double slot.
inline int ASMstorageSlots(Context& ctx){return ctx.asm_fp32?(Hstride(ctx)+1)/2:Hstride(ctx);}
inline bool fullLocalEnabled(){return false;}
// Assembly destinations for the current batch. Native H/F use the supplied
// global full-matrix offset; composite hf/ff hold only one batch, starting at
// zero. uEquationHDG assembles and condenses each batch before reusing them.
// condense() persists the results separately at res.H + e1*HS and res.F + e1*FS;
// applying this native offset to hf/ff would overrun the batch workspace.
template<class S> inline S* H(Context* ctx,S* p,size_t offset){if constexpr(std::is_same_v<S,double>) { if(ctx) return ctx->hf.data(); } return p+offset;}
template<class S> inline S* F(Context* ctx,S* p,size_t offset){if constexpr(std::is_same_v<S,double>) { if(ctx) return ctx->ff.data(); } return p+offset;}
extern "C" void dgetrs_(const char*,const int*,const int*,double*,const int*,const int*,double*,const int*,int*);
#include "kernels.hpp"
#include "core_hdg.hpp"
// Calls f(Policy{}) for the shape selected at init. The compiled CNS5air shapes go through
// CoreHDG<ND>, which a case may specialize (core_hdg.hpp); the runtime shapes use CoreOps.
template<class F> inline void dispatch(Context& ctx,F&& f){
 switch(ctx.kernel){
  case kernelCns5air3d:f(CoreHDG<3>{});break;
  case kernelCns5air2d:f(CoreHDG<2>{});break;
  case kernelReacting:f(CoreOps<DynamicReacting>{});break;
  default:f(CoreOps<DynamicDense>{});break;
 }
}
inline void freeze(Context& ctx,const solstruct& sol,const appstruct& app,const commonstruct& c){EXASIM_PROFILE_SCOPE("hdg.freeze_basis");dispatch(ctx,[&](auto k){decltype(k)::freeze(ctx,sol,app,c);});}
inline void clearBatch(Context& ctx,int count){dispatch(ctx,[&](auto k){decltype(k)::clearBatch(ctx,count);});}
inline void condense(Context& ctx,double* D,double* B,double* C,double* Hfull,double* Ru,double* Rh,resstruct& res,meshstruct& mesh,tempstruct& tmp,commonstruct& common,int e1,int count,int backend){
 dispatch(ctx,[&](auto k){decltype(k)::condense(ctx,D,B,C,Hfull,Ru,Rh,res,mesh,tmp,common,e1,count,backend);});
}
inline void multiply(Context& ctx,double* out,double* matrix,const double* in,int e1,int count,meshstruct& mesh,commonstruct& c,int backend,bool isASM=false){
 EXASIM_PROFILE_SCOPE(isASM?"hdg.local_asm_apply":"hdg.local_operator");
 struct BasisSwap {View& a;View& b;BasisSwap(View& x,View& y):a(x),b(y){std::swap(a,b);} ~BasisSwap(){std::swap(a,b);}};
 std::unique_ptr<BasisSwap> swap;
 if(isASM && ctx.asm_reuse>0) {
  // Apply the reused inverse in the trace basis it was built in.
  if(!ctx.asm_cache.valid)throw std::runtime_error("composite ASM reuse: Schwarz inverse not built");
  matrix=ctx.asm_cache.inverse.data()+size_t(e1)*ASMstorageSlots(ctx);
  swap=std::make_unique<BasisSwap>(ctx.ty,ctx.asm_cache.basis);
 }
 dispatch(ctx,[&](auto k){decltype(k)::multiply(ctx,out,matrix,in,e1,count,mesh,c,backend,isASM);});
}
inline void recover(Context& ctx,double* w,double* f,const double* ve,meshstruct& mesh,commonstruct& c,int backend){
 EXASIM_PROFILE_SCOPE("hdg.local_recovery");
 dispatch(ctx,[&](auto k){decltype(k)::recover(ctx,w,f,ve,mesh,c,backend);});
}
// With compositeasmreuse=N the inverse is rebuilt when it is missing, after N setups, or
// when the previous linear solve was poor (commonstruct::asmRefreshRequested, set by the
// Newton loop); otherwise the previous inverse is kept. A Newton schedule plan
// (commonstruct::preconditionerAction) replaces that policy for its update. Every rank
// takes the same decision.
inline void schwarz(Context& ctx,double* BE,const double* AE,resstruct& res,meshstruct& mesh,tempstruct& tmp,commonstruct& c,int backend){
 auto& cache=ctx.asm_cache;
 if(ctx.asm_reuse>0) {
  if(!ctx.asm_fp32)throw std::runtime_error("composite ASM reuse requires the FP32 Schwarz inverse");
  // A Newton schedule plan (common.preconditionerAction) overrides the reuse policy.
  int refresh=c.preconditionerAction==int(exasim::PreconditionerAction::Rebuild) ? 1 :
              c.preconditionerAction==int(exasim::PreconditionerAction::Reuse) ? int(!cache.valid) :
              int(!cache.valid || cache.age>=ctx.asm_reuse || c.asmRefreshRequested);
#ifdef HAVE_MPI
  MPI_Allreduce(MPI_IN_PLACE,&refresh,1,MPI_INT,MPI_MAX,EXASIM_COMM_LOCAL);
#endif
  c.asmRefreshRequested=false;
  exasim::newtonSchedule().noteSetup(refresh!=0);
  if(!refresh){++cache.age;++cache.reuses;return;}
  BE=cache.inverse.data();cache.valid=false;
 }
 dispatch(ctx,[&](auto k){decltype(k)::schwarz(ctx,BE,AE,res,mesh,tmp,c,backend);});
 if(ctx.asm_reuse>0){Kokkos::deep_copy(cache.basis,ctx.ty);cache.valid=true;cache.age=1;++cache.builds;}
}
template<class... Args> void afterSolve(Context& ctx,Args&&... args){
 dispatch(ctx,[&](auto k){decltype(k)::afterSolve(ctx,args...);});
}
template<class... Args> bool preconditionedMultiply(Context& ctx,Args&&... args){
 bool done=false;
 dispatch(ctx,[&](auto k){done=decltype(k)::preconditionedMultiply(ctx,args...);});
 return done;
}
// Shape-specific implementation helpers stay on Kernels<S>; only the
// context-dispatched operations above are exposed at namespace scope.

// Other scalar/index instantiations can still compile the unchanged native path.
// The shape/config gate rejects composite mode before these are reachable.
template<class S,class I> inline void recover(Context&,S*,S*,const S*,meshstructT<S,I>&,commonstructT<S,I>&,int){throw std::runtime_error("unsupported composite scalar/index");}
template<class S,class I> inline void multiply(Context&,S*,S*,const S*,int,int,meshstructT<S,I>&,commonstructT<S,I>&,int,bool=false){throw std::runtime_error("unsupported composite scalar/index");}

#else
// A float-state build retains the native solver; composite mode is rejected by
// validateShape before allocation. Keep the opt-in feature out of its kernels.
struct Context {
 bool enabled=false;
 void borrowWork(double*,size_t){throw std::runtime_error("compositehdg requires double-state build");}
 template<class C> static size_t plannedBytes(const C&){return 0;}
 template<class C> void init(const C&){throw std::runtime_error("compositehdg requires double-state build");}
 template<class C,class M> void initBoundary(const C&,const M&){throw std::runtime_error("unsupported composite scalar");}
 void clear(){} size_t bytes()const{return 0;}
};
inline int Hstride(Context&){throw std::runtime_error("compositehdg requires double-state build");}
inline int Fstride(Context&){throw std::runtime_error("compositehdg requires double-state build");}
inline int ASMstorageSlots(Context&){throw std::runtime_error("compositehdg requires double-state build");}
template<class S> inline S* H(Context*,S* p,size_t offset){return p+offset;}
template<class S> inline S* F(Context*,S* p,size_t offset){return p+offset;}
template<class... Args> void freeze(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void clearBatch(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void condense(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void recover(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void multiply(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void schwarz(Args&&...){throw std::runtime_error("unsupported composite scalar");}
template<class... Args> void afterSolve(Context&,Args&&...){}
template<class... Args> bool preconditionedMultiply(Context&,Args&&...){return false;}
#endif

}
