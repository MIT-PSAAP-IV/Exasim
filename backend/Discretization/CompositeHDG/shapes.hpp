// Included inside fieldsplit before Context. Element/split shapes for Kernels<S>.
//
// Every shape exposes the same names. In StaticReacting they are constant expressions,
// so the original CNS5air P2 kernels keep compile-time extents; the runtime shapes
// carry the same values as data captured by the kernels.
//   P,PF,Q,NC,STATE,N,M      element nodes, face nodes, element trace nodes, components
//   HS,FS,HA                 compact H/F entries per element; FP32 ASM floats per element
//   Y                        basis doubles per point
//   NG; size/base/diag/hoff/foff(g)   groups of transformed components
//   L(c,old,y), T(old,c,y)   point basis: new = L old, old = T new
// Reacting-flow shapes also expose ns, dep, FLOW and species(k), the k-th independent species.

// Reacting-flow basis (any species count): y = [mass fractions (ns), thermal directions (ns-1)].
template<class D> struct ReactingOps {
 KOKKOS_INLINE_FUNCTION const D& self()const{return static_cast<const D&>(*this);}
 KOKKOS_INLINE_FUNCTION int species(int k)const{return k<self().dep?k:k+1;}
 KOKKOS_INLINE_FUNCTION double T(int old,int c,const double* y)const{
  const D& s=self();
  if(c==0)return old<s.ns?y[old]:0.;
  if(c<s.FLOW)return old==c+s.ns-1?1.:0.;
  if(old==s.NC-1)return y[s.ns+c-s.FLOW];
  return old==species(c-s.FLOW)?1.:(old==s.dep?-1.:0.);
 }
 KOKKOS_INLINE_FUNCTION double L(int c,int old,const double* y)const{
  const D& s=self();
  if(c==0)return old<s.ns?1.:0.;
  if(c==s.FLOW-1){if(old==s.NC-1)return 1.;if(old>=s.ns)return 0.;double v=0.;for(int k=0;k<s.ns-1;k++)v+=y[s.ns+k]*y[species(k)];for(int k=0;k<s.ns-1;k++)if(old==species(k))v-=y[s.ns+k];return v;}
  if(c<s.FLOW-1)return old==c+s.ns-1?1.:0.;
  return (old==species(c-s.FLOW)?1.:0.)-(old<s.ns?y[species(c-s.FLOW)]:0.);
 }
};

template<int ND,int NP,int NPF,int NS,int DEP> struct StaticReacting : ReactingOps<StaticReacting<ND,NP,NPF,NS,DEP>> {
 static constexpr bool reacting=true;
 static constexpr int nd=ND,P=NP,PF=NPF,Q=NPF*2*ND,ns=NS,dep=DEP,maxNS=NS,NC=NS+ND+1,STATE=NC*(ND+1),FLOW=ND+2;
 static constexpr int N=P*NC,M=Q*NC,Y=2*NS-1,NG=2;
 static constexpr int HS=Q*FLOW*Q*FLOW+(NS-1)*Q*Q,FS=P*FLOW*Q*FLOW+(NS-1)*P*Q,HA=HS+(HS&1);
 KOKKOS_INLINE_FUNCTION static constexpr int size(int g){return g?NS-1:FLOW;}
 KOKKOS_INLINE_FUNCTION static constexpr int base(int g){return g?FLOW:0;}
 KOKKOS_INLINE_FUNCTION static constexpr bool diag(int g){return g!=0;}
 KOKKOS_INLINE_FUNCTION static constexpr int hoff(int g){return g?Q*FLOW*Q*FLOW:0;}
 KOKKOS_INLINE_FUNCTION static constexpr int foff(int g){return g?P*FLOW*Q*FLOW:0;}
 static bool matches(const exasim::composite::Dimensions& d){
  return d.basis==exasim::composite::reactingFlow && d.nd==ND && d.P==NP && d.PF==NPF && d.faces==2*ND &&
         d.species==NS && d.dependent==DEP;
 }
 template<class C> static StaticReacting make(const C&){return {};}
};

struct DynamicShape {
 int nd=0,P=0,PF=0,Q=0,NC=0,STATE=0,N=0,M=0,HS=0,FS=0,HA=0,Y=0,NG=0,ns=0,dep=0,FLOW=0;
 int sz[exasim::composite::maxGroups]={},bs[exasim::composite::maxGroups]={},dg[exasim::composite::maxGroups]={};
 int ho[exasim::composite::maxGroups]={},fo[exasim::composite::maxGroups]={};
 KOKKOS_INLINE_FUNCTION int size(int g)const{return sz[g];}
 KOKKOS_INLINE_FUNCTION int base(int g)const{return bs[g];}
 KOKKOS_INLINE_FUNCTION bool diag(int g)const{return dg[g]!=0;}
 KOKKOS_INLINE_FUNCTION int hoff(int g)const{return ho[g];}
 KOKKOS_INLINE_FUNCTION int foff(int g)const{return fo[g];}
 void set(const exasim::composite::Dimensions& d){
  nd=d.nd;P=d.P;PF=d.PF;Q=d.Q;NC=d.NC;STATE=d.state;N=d.N;M=d.M;HS=d.HS;FS=d.FS;HA=d.HS+(d.HS&1);Y=d.Y;NG=d.groups;
  ns=d.species;dep=d.dependent;FLOW=d.basis==exasim::composite::reactingFlow?d.nd+2:0;
  for(int g=0;g<exasim::composite::maxGroups;g++){sz[g]=d.size[g];bs[g]=d.base[g];dg[g]=d.diagonal[g];ho[g]=d.hoff[g];fo[g]=d.foff[g];}
 }
};
struct DynamicReacting : DynamicShape, ReactingOps<DynamicReacting> {
 static constexpr bool reacting=true;
 static constexpr int maxNS=exasim::composite::maxSpecies;
 template<class C> static DynamicReacting make(const C& ctx){DynamicReacting s;s.set(ctx.dims);return s;}
};
// Model basis: y = [L row-major (NC*NC), T = L^-1 row-major (NC*NC)].
struct DynamicDense : DynamicShape {
 static constexpr bool reacting=false;
 static constexpr int maxNS=1;
 KOKKOS_INLINE_FUNCTION double L(int c,int old,const double* y)const{return y[c*NC+old];}
 KOKKOS_INLINE_FUNCTION double T(int old,int c,const double* y)const{return y[NC*NC+old*NC+c];}
 KOKKOS_INLINE_FUNCTION int species(int)const{return 0;}
 template<class C> static DynamicDense make(const C& ctx){DynamicDense s;s.set(ctx.dims);return s;}
};
using StaticCns5air3d=StaticReacting<3,27,9,5,3>;
using StaticCns5air2d=StaticReacting<2,9,3,5,3>;
enum KernelKind { kernelCns5air3d=0, kernelCns5air2d=1, kernelReacting=2, kernelDense=3 };
inline int selectKernel(const exasim::composite::Dimensions& d){
 if(StaticCns5air3d::matches(d))return kernelCns5air3d;
 if(StaticCns5air2d::matches(d))return kernelCns5air2d;
 return d.basis==exasim::composite::reactingFlow?kernelReacting:kernelDense;
}
