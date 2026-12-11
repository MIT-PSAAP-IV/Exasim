// Included inside fieldsplit after Context, shapes and inverse().
// Kernels<S> for one element/split shape S (shapes.hpp). With a StaticReacting shape all
// extents are compile-time constants and the operation order is that of the original
// CNS5air P2 kernels. Packed layouts per element:
//   volume  p + P*c (component-major);
//   trace   group g occupies [Q*base(g), Q*(base(g)+size(g))), node-major within the group.
// Compact H/F per element: a coupled group keeps its full trace block (and volume x trace
// block in F) at hoff(g)/foff(g); a trace-diagonal group keeps size(g) Q x Q (P x Q) blocks.
#define COMPOSITE_SHAPE(src) const S s=S::make(src); \
 [[maybe_unused]] const int P=s.P,PF=s.PF,Q=s.Q,NC=s.NC,STATE=s.STATE,N=s.N,M=s.M,HS=s.HS,FS=s.FS,HA=s.HA,Y=s.Y,NG=s.NG
template<class S> struct Kernels {
using Shape=S;
KOKKOS_INLINE_FUNCTION static int traceGroup(const S& s,int r){int g=0;while(g+1<s.NG && r>=s.Q*s.base(g+1))++g;return g;}
KOKKOS_INLINE_FUNCTION static int volumeGroup(const S& s,int r){int g=0;while(g+1<s.NG && r>=s.P*s.base(g+1))++g;return g;}
KOKKOS_INLINE_FUNCTION static int packedIndex(const S& s,int c,int p,bool trace){
 if(!trace)return p+s.P*c;
 int idx=0;for(int g=0;g<s.NG;g++)if(c>=s.base(g)&&c<s.base(g)+s.size(g))idx=s.Q*s.base(g)+s.size(g)*p+c-s.base(g);
 return idx;
}

static void freezeReacting(Context& ctx,const solstruct& sol,const appstruct& app,const commonstruct& c){ COMPOSITE_SHAPE(ctx);
 const int ND=s.nd,NS=s.ns,DEP=s.dep,OTHER=ctx.dims.other;
 auto v=ctx.vy,t=ctx.ty;auto u=sol.udg,h=sol.uh;
 Kokkos::parallel_for("COMPOSITE volume fractions",ctx.owned*P,KOKKOS_LAMBDA(int k){int e=k/P,i=k%P;double rho=0.;for(int j=0;j<NS;j++)rho+=u[size_t(e)*STATE*P+j*P+i];for(int j=0;j<NS;j++)v[Y*k+j]=u[size_t(e)*STATE*P+j*P+i]/rho;for(int j=NS;j<Y;j++)v[Y*k+j]=0.;});
 Kokkos::parallel_for("COMPOSITE trace fractions",c.meshsizes.nf*PF,KOKKOS_LAMBDA(int k){double rho=0.;for(int j=0;j<NS;j++)rho+=h[size_t(k)*NC+j];for(int j=0;j<NS;j++)t[Y*k+j]=h[size_t(k)*NC+j]/rho;for(int j=NS;j<Y;j++)t[Y*k+j]=0.;});
 if(!ctx.thermal.extent(0))return;
 const int cap=ctx.batch*P;auto xp=ctx.thermal.data(),up=xp+ND*cap,op=up+STATE*cap,wp=op+OTHER*cap,src=wp+cap,fu=src+cap,fw=fu+STATE*cap;
 auto eos=c.driver_abi->hdgjac.HdgSourcew;
 for(int trace=0;trace<2;trace++){
  int points=trace?c.meshsizes.nf*PF:ctx.owned*P;auto dest=trace?t:v;auto ww=sol.wdg;
  for(int first=0;first<points;first+=cap){int ng=std::min(cap,points-first);
   ArraySetValue(xp,0.,ND*ng);ArraySetValue(op,0.,OTHER*ng);ArraySetValue(up,0.,STATE*ng);
   Kokkos::parallel_for("COMPOSITE thermal state",ng,KOKKOS_LAMBDA(int k){int p=first+k;for(int j=0;j<NC;j++)up[k+ng*j]=trace?h[size_t(p)*NC+j]:u[size_t(p/P)*STATE*P+j*P+p%P];wp[k]=trace?1.:ww[p];});
   int iters=trace?8:1;
   for(int it=0;it<iters;it++){eos(src,fu,fw,xp,up,op,wp,app.uinf,app.physicsparam,c.timestate.time,ctx.model.modelnumber,ng,STATE,NC,ND,ND,OTHER,1);
    if(trace&&it+1<iters)Kokkos::parallel_for("COMPOSITE trace EOS estimate",ng,KOKKOS_LAMBDA(int k){double next=wp[k]-src[k]/fw[k];wp[k]=next>0.01?next:0.01;});}
   Kokkos::parallel_for("COMPOSITE thermal directions",ng*(NS-1),KOKKOS_LAMBDA(int k){int i=k%ng,j=k/ng;dest[Y*(first+i)+NS+j]=-(fu[i+ng*s.species(j)]-fu[i+ng*DEP])/fu[i+ng*(NC-1)];});
  }
 }
}
// Model basis: L from the model transform (identity without one), T = L^-1 per point.
static void freezeDense(Context& ctx,const solstruct& sol,const appstruct& app,const commonstruct& c,int backend){ COMPOSITE_SHAPE(ctx);
 const int ncw=c.components.ncw,cap=ctx.batch*P,nn=NC*NC;
 auto u=sol.udg,h=sol.uh,ww=sol.wdg;auto up=ctx.thermal.data(),wp=up+size_t(NC)*cap,Lp=wp+size_t(ncw)*cap,Cw=Lp+size_t(nn)*cap;
 for(int trace=0;trace<2;trace++){
  int points=trace?c.meshsizes.nf*PF:ctx.owned*P;auto dest=trace?ctx.ty:ctx.vy;
  for(int first=0;first<points;first+=cap){int ng=std::min(cap,points-first);
   if(ctx.model.transform){
    Kokkos::parallel_for("COMPOSITE basis state",ng,KOKKOS_LAMBDA(int k){int p=first+k;for(int j=0;j<NC;j++)up[k+ng*j]=trace?h[size_t(p)*NC+j]:u[size_t(p/P)*STATE*P+j*P+p%P];if(!trace)for(int j=0;j<ncw;j++)wp[k+ng*j]=ww[size_t(p/P)*ncw*P+j*P+p%P];});
    ctx.model.transform(Lp,up,trace?nullptr:wp,app.uinf,app.physicsparam,c.timestate.time,ctx.model.modelnumber,ng,NC,ncw,s.nd);
   } else Kokkos::parallel_for("COMPOSITE identity basis",ng*nn,KOKKOS_LAMBDA(int k){int i=k%nn;Lp[k]=double(i/NC==i%NC);});
   Kokkos::parallel_for("COMPOSITE basis L",ng*nn,KOKKOS_LAMBDA(int k){dest[size_t(Y)*(first+k/nn)+k%nn]=Lp[k];});
   // Inverting the row-major blocks as column-major matrices gives the row-major inverses.
   inverse(ctx,c.cublasHandle,Lp,Cw,ctx.basisPivots.data(),NC,ng,backend);
   Kokkos::parallel_for("COMPOSITE basis T",ng*nn,KOKKOS_LAMBDA(int k){dest[size_t(Y)*(first+k/nn)+nn+k%nn]=Lp[k];});
  }
 }
}
static void freeze(Context& ctx,const solstruct& sol,const appstruct& app,const commonstruct& c){ if(!ctx.enabled)return;
 if constexpr(S::reacting)freezeReacting(ctx,sol,app,c);else freezeDense(ctx,sol,app,c,c.backend);
}
static void clearBatch(Context& ctx,int count){if(ctx.enabled){const auto& d=ctx.dims;ArraySetValue(ctx.hf.data(),0.,d.M*d.M*count);ArraySetValue(ctx.ff.data(),0.,d.N*d.M*count);}}
static void extractGeneric(Context& ctx,double* out,const double* in,bool rt,bool ct,int g,int e1,int count,const meshstruct& mesh){ COMPOSITE_SHAPE(ctx);
 const int comps=s.size(g),base=s.base(g),nr=rt?M:N,nc=ct?M:N,a=(rt?Q:P)*comps,b=(ct?Q:P)*comps;
 auto vy=ctx.vy,ty=ctx.ty;auto ec=mesh.elemcon;
 Kokkos::parallel_for("COMPOSITE transformed field",a*b*count,KOKKOS_LAMBDA(int k){
  int r=k%a,col=(k/a)%b,e=k/(a*b),rp=rt?r/comps:r%P,rc=base+(rt?r%comps:r/P),cp=ct?col/comps:col%P,cc=base+(ct?col%comps:col/P);
  const double* yr=rt?ty.data()+Y*ec[(e1+e)*Q+rp]:vy.data()+Y*((e1+e)*P+rp);
  const double* yc=ct?ty.data()+Y*ec[(e1+e)*Q+cp]:vy.data()+Y*((e1+e)*P+cp);
  double sum=0.;for(int i=0;i<NC;i++){double l=s.L(rc,i,yr);if(l!=0.)for(int j=0;j<NC;j++){double t=s.T(j,cc,yc);if(t!=0.)sum+=l*in[size_t(e)*nr*nc+(rt?NC*rp+i:rp+P*i)+nr*(ct?NC*cp+j:cp+P*j)]*t;}}
  out[k]=sum;
 });
}
#include "sparse_transform.hpp"

static void packResidual(Context& ctx,double* out,const double* in,bool trace,int e1,int count,const meshstruct& mesh){ COMPOSITE_SHAPE(ctx);
 const int n=trace?M:N,points=trace?Q:P;auto vy=ctx.vy,ty=ctx.ty;auto ec=mesh.elemcon;
 Kokkos::parallel_for("COMPOSITE pack",n*count,KOKKOS_LAMBDA(int k){int e=k/n,p=(k%n)/NC,c=k%NC;const double* y=trace?ty.data()+Y*ec[(e1+e)*Q+p]:vy.data()+Y*((e1+e)*P+p);double sum=0.;for(int j=0;j<NC;j++)sum+=s.L(c,j,y)*in[size_t(e)*n+(trace?NC*p+j:p+points*j)];out[size_t(e)*n+packedIndex(s,c,p,trace)]=sum;});
}
static void unpack(Context& ctx,double* out,const double* in,bool trace,int e1,int count,const meshstruct& mesh){ COMPOSITE_SHAPE(ctx);
 const int n=trace?M:N;auto vy=ctx.vy,ty=ctx.ty;auto ec=mesh.elemcon;
 Kokkos::parallel_for("COMPOSITE unpack",n*count,KOKKOS_LAMBDA(int k){int e=k/n,r=k%n,p=trace?r/NC:r%P,c=trace?r%NC:r/P;const double* y=trace?ty.data()+Y*ec[(e1+e)*Q+p]:vy.data()+Y*((e1+e)*P+p);double sum=0.;for(int j=0;j<NC;j++)sum+=s.T(c,j,y)*in[size_t(e)*n+packedIndex(s,j,p,trace)];out[k]=sum;});
}
// Persist group g of one batch: full blocks for a coupled group, component diagonals otherwise.
static void compress(Context& ctx,double* out,const double* in,bool recovery,int g,int count){ COMPOSITE_SHAPE(ctx);
 const int cg=s.size(g),pa=recovery?P:Q,a=pa*cg,b=Q*cg,stride=recovery?FS:HS,off=recovery?s.foff(g):s.hoff(g);
 if(!s.diag(g)){Kokkos::parallel_for("COMPOSITE persist coupled group",a*b*count,KOKKOS_LAMBDA(int k){int e=k/(a*b);out[size_t(e)*stride+off+k%(a*b)]=in[k];});}
 else Kokkos::parallel_for("COMPOSITE persist group diagonals",cg*pa*Q*count,KOKKOS_LAMBDA(int k){int r=k%pa,col=(k/pa)%Q,j=(k/(pa*Q))%cg,e=k/(cg*pa*Q);int ri=recovery?r+P*j:cg*r+j;out[size_t(e)*stride+off+j*pa*Q+r+pa*col]=in[size_t(e)*a*b+ri+a*(cg*col+j)];});
}
#include "local_reference.hpp"
#include "boundary_kernels.hpp"

static void condense(Context& ctx,double* D,double* B,double* C,double* Hfull,double* Ru,double* Rh,resstruct& res,meshstruct& mesh,tempstruct& tmp,commonstruct& common,int e1,int count,int backend){ COMPOSITE_SHAPE(ctx);
 const bool check=ctx.validate&&!ctx.validated&&common.mpiRank==0;auto pv=ctx.vecin.data(),ph=ctx.vecout.data();
 schurVectorRu(tmp.tempn,Ru,P,NC,count);packResidual(ctx,pv,tmp.tempn,false,e1,count,mesh);
 schurVectorRh(tmp.tempn,Rh,Q,NC,count);packResidual(ctx,ph,tmp.tempn,true,e1,count,mesh);
 boundaryPrepare(ctx,C,Hfull,Rh,mesh,common,e1,count);
 for(int g=0;g<NG;g++){
  const int cg=s.size(g),a=P*cg,b=Q*cg,vo=P*s.base(g),ho=Q*s.base(g);
  auto A=ctx.work.data(),E=A+size_t(a)*a*count,G=E+size_t(a)*b*count,Sm=G+size_t(b)*a*count,rv=Sm+size_t(b)*b*count,rh=rv+a*count,zv=rh+b*count,Fout=zv+a*count;
  extract(ctx,A,D,false,false,g,e1,count,mesh);extract(ctx,E,B,false,true,g,e1,count,mesh);extract(ctx,G,C,true,false,g,e1,count,mesh);extract(ctx,Sm,Hfull,true,true,g,e1,count,mesh);
  Kokkos::parallel_for("COMPOSITE gather volume RHS",a*count,KOKKOS_LAMBDA(int k){rv[k]=pv[(k/a)*N+vo+k%a];});
  Kokkos::parallel_for("COMPOSITE gather trace RHS",b*count,KOKKOS_LAMBDA(int k){rh[k]=ph[(k/b)*M+ho+k%b];});
  std::unique_ptr<LocalReference> reference;if(check)reference=std::make_unique<LocalReference>(s,a,b,g,A,E,G,Sm,rv,rh,backend);
  inverse(ctx,common.cublasHandle,A,tmp.tempn,res.ipiv,a,count,backend);
  PGEMNMStridedBached(common.cublasHandle,a,b,a,-1.,A,a,E,a,0.,Fout,a,count,backend);
  PGEMNMStridedBached(common.cublasHandle,a,1,a,1.,A,a,rv,a,0.,zv,a,count,backend);
  PGEMNMStridedBached(common.cublasHandle,b,b,a,1.,G,b,Fout,a,1.,Sm,b,count,backend);
  PGEMNMStridedBached(common.cublasHandle,b,1,a,-1.,G,b,zv,a,1.,rh,b,count,backend);
  compress(ctx,res.H+size_t(e1)*HS,Sm,false,g,count);compress(ctx,res.F+size_t(e1)*FS,Fout,true,g,count);
  if(reference)reference->check(Fout,zv,Sm,rh,res.H+size_t(e1)*HS,res.F+size_t(e1)*FS,backend);
  Kokkos::parallel_for("COMPOSITE scatter volume RHS",a*count,KOKKOS_LAMBDA(int k){pv[(k/a)*N+vo+k%a]=zv[k];});
  Kokkos::parallel_for("COMPOSITE scatter trace RHS",b*count,KOKKOS_LAMBDA(int k){ph[(k/b)*M+ho+k%b]=rh[k];});
 }
 boundaryFinish(ctx,res.F+size_t(e1)*FS,res.H+size_t(e1)*HS,pv,ph,common,e1,count);
 unpack(ctx,Ru,pv,false,e1,count,mesh);unpack(ctx,Rh,ph,true,e1,count,mesh);ctx.validated=true;
}
// Compact H (trace rows) or F (volume rows) times a packed trace vector. FP32 ASM
// inverses use the even float stride HA.
template<class Scalar>static void product(Context& ctx,double* out,const Scalar* matrix,const double* in,bool recovery,int count){ COMPOSITE_SHAPE(ctx);
 const int rows=recovery?N:M,pa=recovery?P:Q,stride=recovery?FS:(std::is_same_v<Scalar,float>?HA:HS);
 Kokkos::parallel_for("COMPOSITE compact product",rows*count,KOKKOS_LAMBDA(int k){int e=k/rows,r=k%rows;const Scalar* a=matrix+size_t(e)*stride;const double* x=in+size_t(e)*M;double sum=0.;
  // Group loop with a constant trip count for static shapes: each group's extents fold to constants.
  for(int g=0;g<NG;g++){const int cg=s.size(g),lo=pa*s.base(g);if(r<lo||r>=lo+pa*cg)continue;
   const int lr=r-lo,xb=Q*s.base(g),off=recovery?s.foff(g):s.hoff(g);
   if(!s.diag(g)){const int rg=pa*cg;for(int j=0;j<Q*cg;j++)sum+=double(a[off+lr+rg*j])*x[xb+j];}
   else{int p=recovery?lr%P:lr/cg,c=recovery?lr/P:lr%cg;for(int j=0;j<Q;j++)sum+=double(a[off+c*pa*Q+p+pa*j])*x[xb+cg*j+c];}}
  out[k]=sum;});
}
static void multiply(Context& ctx,double* out,double* matrix,const double* in,int e1,int count,meshstruct& mesh,commonstruct& c,int backend,bool isASM=false){
 if(!count)return;auto x=ctx.vecin.data(),y=ctx.vecout.data();packResidual(ctx,x,in,true,e1,count,mesh);
 if(isASM&&ctx.asm_fp32)product(ctx,y,reinterpret_cast<const float*>(matrix),x,false,count);else product(ctx,y,matrix,x,false,count);
 if(!isASM)boundaryProduct(ctx,y,x,e1,count);
 unpack(ctx,out,y,true,e1,count,mesh);
}
static void recover(Context& ctx,double* w,double* f,const double* ve,meshstruct& mesh,commonstruct& c,int backend){
 int count=c.meshsizes.ne1;auto x=ctx.vecin.data(),y=ctx.vecout.data();packResidual(ctx,x,ve,true,0,count,mesh);product(ctx,y,f,x,true,count);unpack(ctx,x,y,false,0,count,mesh);ArrayAXPBY(w,w,x,1.,1.,ctx.dims.N*count);
}
// Elemental additive Schwarz on the compact trace blocks: each element block plus the
// matching blocks of its face neighbours, inverted and stored in FP32 (stride HA) or FP64.
static void schwarz(Context& ctx,double* BE,const double* AE,resstruct& res,meshstruct& mesh,tempstruct& tmp,commonstruct& c,int backend){ COMPOSITE_SHAPE(ctx);
 auto w=ctx.hf.data();auto ec=mesh.elemcon,f2e=mesh.f2e;auto bad=ctx.asm_status.data();Kokkos::deep_copy(ctx.asm_status,0);const bool fp32=ctx.asm_fp32;auto packed=reinterpret_cast<float*>(BE);
 for(int first=0;first<ctx.owned;first+=ctx.batch){int count=std::min(ctx.batch,ctx.owned-first);
  for(int g=0;g<NG;g++){
   const bool dg=s.diag(g);const int cg=s.size(g),fields=dg?cg:1,m=dg?Q:Q*cg,q=m*m,comps=dg?1:cg,hb=s.hoff(g);
   Kokkos::parallel_for("COMPOSITE ASM gather",q*count*fields,KOKKOS_LAMBDA(int k){int block=k/q,e=first+block%count,field=block/count,r=k%q%m,col=(k%q)/m,off=hb+field*q;double value=AE[size_t(e)*HS+off+r+m*col];int lf=r/(PF*comps);
    if(lf==col/(PF*comps)){int f=ec[Q*e+PF*lf]/PF,a=f2e[4*f],b=f2e[4*f+2],neighbor=e==a?b:a,nlf=e==a?f2e[4*f+3]:f2e[4*f+1];
     if(neighbor>=0){int gr=ec[Q*e+r/comps],gc=ec[Q*e+col/comps],nr=-1,nc=-1;for(int node=0;node<PF;node++){int gn=ec[Q*neighbor+PF*nlf+node];if(gn==gr)nr=node;if(gn==gc)nc=node;}
      if(nr<0||nc<0)Kokkos::atomic_add(bad,1);else{int rr=comps*(PF*nlf+nr)+r%comps,cc=comps*(PF*nlf+nc)+col%comps;value+=AE[size_t(neighbor)*HS+off+rr+m*cc];}}
    }w[k]=value;});
   inverse(ctx,c.cublasHandle,w,tmp.tempn,res.ipiv,m,count*fields,backend);
   Kokkos::parallel_for("COMPOSITE ASM inverse store",q*count*fields,KOKKOS_LAMBDA(int k){int block=k/q,e=first+block%count,field=block/count,off=hb+field*q;double value=w[k];
    if(exasim::composite::invalidInverseValue(value,fp32))Kokkos::atomic_add(bad,1);
    if(fp32)packed[size_t(e)*HA+off+k%q]=float(value);else BE[size_t(e)*HS+off+k%q]=value;});
  }
 }
 int status=0;TemplateCopytoHost(&status,bad,1,backend);if(status)throw std::runtime_error("COMPOSITE ASM invalid orientation or nonfinite/out-of-range inverse");
}

};
#undef COMPOSITE_SHAPE
