#include <exasim/operators.hpp>
#include <backend/Discretization/CompositeHDG/operator_check.hpp>
#include <functional>

// Composite HDG beyond CNS5air P2: reacting flow with other species counts and polynomial
// orders, and model-defined splits (ModelV2). Each case condenses two elements that share
// one face, with EXASIM_COMPOSITE_VALIDATE on: every group's condensation is checked against
// an independent host LU solve, the point bases (L T = I), the sparse reacting transform
// against the generic one, and the compact products against a dense reference. The Schwarz
// inverses are checked against host inverses of the assembled face-coupled blocks.
// Where the compiled CNS5air kernels apply, the runtime kernels must reproduce them, and a
// model basis carrying the reacting-flow L/T must reproduce the reacting-flow operators.

const ExasimDriverABI& GetHelmholtzModelABI(int){throw runtime_error("unused");}
const ExasimDriverABI& GetLinearElasticityModelABI(int){throw runtime_error("unused");}
static void testSourcew(double*,double*,double*,const double*,const double*,const double*,const double*,const double*,const double*,double,int,int,int,int,int,int,int,int){}
static ExasimDriverABI testAbi=[] {ExasimDriverABI a{};a.abi_version=kExasimDriverABIVersion;a.struct_size=sizeof(ExasimDriverABI);a.ncw=1;a.hdgjac.HdgFlux=testSourcew;a.hdgjac.HdgSource=testSourcew;a.hdgjac.HdgSourcew=testSourcew;return a;}();
static exasim::composite::ModelV2 currentModel;
extern "C" const exasim::composite::ModelV2* GetExasimCompositeHdgModelV2(const ExasimDriverABI* a,int modelnumber){
 return modelnumber==currentModel.modelnumber && a->hdgjac.HdgSourcew==testSourcew?&currentModel:nullptr;
}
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
static void check(bool ok,const std::string& why){if(!ok)throw std::runtime_error(why);}
static std::vector<double> host(double* p,size_t n){std::vector<double> h(n);TemplateCopytoHost(h.data(),p,n,backend);return h;}
static std::vector<double> host(V v){return host(v.data(),v.extent(0));}
static void put(V v,const std::vector<double>& values){auto h=Kokkos::create_mirror_view(v);std::copy(values.begin(),values.end(),h.data());Kokkos::deep_copy(v,h);}
static double rel(const std::vector<double>& a,const std::vector<double>& b){double n=0.,d=0.;for(size_t i=0;i<a.size();++i){n+=(a[i]-b[i])*(a[i]-b[i]);d+=b[i]*b[i];}return std::sqrt(n/std::max(d,1.e-300));}

// Point basis of a model split: L = I + a state-dependent perturbation within each group.
static void testTransform(double* L,const double* u,const double* w,const double*,const double*,double,int,int n,int ncu,int ncw,int){
 const bool trace=w==nullptr;
 Kokkos::parallel_for("test model basis",n*ncu*ncu,KOKKOS_LAMBDA(int k){int p=k/(ncu*ncu),i=(k/ncu)%ncu,j=k%ncu;
  double state=u[p+n*j]+(trace||ncw<1?0.:.1*w[p]);L[k]=double(i==j)+.05*sin(1.3*i+.7*j+state);});
}

struct Case {
 const char* name;int nd,porder;exasim::composite::ModelV2 model;bool freezeBasis;int elemtype=1; // 0 simplex, 1 tensor
};
struct Run { std::vector<double> H,F,asm32,asm64,mul,asmMul,rec; };

struct Fixture {
 commonstruct c{};int ND,P,PF,FACES,Q,NF,NC;exasim::composite::Dimensions d;
 Kokkos::View<int*> ec,f2e;meshstruct mesh{};
 V D,C,Ru,Rh,temp,ch,cf,be,u,uh,w;std::vector<int> pivots;resstruct res{};tempstruct tmp{};solstruct sol{};appstruct app{};
 Fixture(const Case& k,TestBlas& blas){
  ND=k.nd;P=exasim::composite::elementNodes(ND,k.porder,k.elemtype);PF=exasim::composite::elementNodes(ND-1,k.porder,k.elemtype);
  FACES=exasim::composite::elementFaces(ND,k.elemtype);Q=FACES*PF;NF=2*FACES-1;NC=k.model.ncu;
  c.grid.nd=ND;c.grid.elemtype=k.elemtype;c.grid.npe=P;c.grid.npf=PF;c.meshsizes.nfe=FACES;c.meshsizes.ne=2;c.meshsizes.ne1=2;c.meshsizes.neb=1;c.meshsizes.nf=NF;
  c.components.ncu=NC;c.components.nc=NC*(ND+1);c.components.nco=3;c.components.ncw=1;c.solverparams.preconditioner=1;c.backend=backend;
  c.compositeConfig.enabled=true;c.compositeConfig.batch=1;c.driver_abi=&testAbi;c.modelnumber=k.model.modelnumber;c.mpiRank=0;c.cublasHandle=blas.handle;
  testAbi.ncu=NC;currentModel=k.model;if(k.model.basis==exasim::composite::reactingFlow)currentModel.sourcew=testSourcew;
  d=fieldsplit::dimensions(c);
  ec=Kokkos::View<int*>("ec",2*Q);f2e=Kokkos::View<int*>("f2e",4*NF);auto eh=Kokkos::create_mirror_view(ec),fh=Kokkos::create_mirror_view(f2e);
  // Element 0 owns faces 0..FACES-1; element 1 shares face 0 (nodes reversed) and owns the rest.
  for(int e=0;e<2;e++)for(int lf=0;lf<FACES;lf++)for(int node=0;node<PF;node++)eh[e*Q+lf*PF+node]=lf==0?(e?PF-1-node:node):PF*(e?lf+FACES-1:lf)+node;
  for(int f=0;f<NF;f++){fh[4*f]=f<FACES?0:1;fh[4*f+1]=f<FACES?f:f-(FACES-1);fh[4*f+2]=-1;fh[4*f+3]=-1;}
  fh[2]=1;fh[3]=0;Kokkos::deep_copy(ec,eh);Kokkos::deep_copy(f2e,fh);mesh.elemcon=ec.data();mesh.f2e=f2e.data();
  const int N=d.N,M=d.M,big=std::max(N,M);
  D=V("D",N*N);C=V("C",M*N);Ru=V("Ru",N);Rh=V("Rh",M);temp=V("temp",size_t(big)*big);ch=V("H",2*d.HS);cf=V("F",2*d.FS);be=V("ASM",2*d.HS+2);
  pivots.resize(big);res.ipiv=pivots.data();res.H=ch.data();res.F=cf.data();tmp.tempn=temp.data();
  u=V("udg",2*P*c.components.nc);uh=V("uh",NF*PF*NC);w=V("wdg",2*P);sol.udg=u.data();sol.uh=uh.data();sol.wdg=w.data();
  // Local copies: a device lambda must not reach the views through this host object.
  auto uv=u,uhv=uh,wv=w;
  Kokkos::parallel_for("state",uv.extent(0),KOKKOS_LAMBDA(int i){uv[i]=.3+.2*sin(.37*i);});
  Kokkos::parallel_for("trace state",uhv.extent(0),KOKKOS_LAMBDA(int i){uhv[i]=.4+.2*cos(.29*i);});
  Kokkos::parallel_for("w state",wv.extent(0),KOKKOS_LAMBDA(int i){wv[i]=1.+.1*i;});
 }
 // Reacting-flow point data: positive mass fractions and thermal directions.
 std::vector<double> reactingY(size_t points,int ns)const{
  const int Y=2*ns-1;std::vector<double> y(points*Y);
  for(size_t p=0;p<points;++p){double sum=0.;for(int s=0;s<ns;++s){y[Y*p+s]=.01+(s+1)*(.1+.001*(p%7));sum+=y[Y*p+s];}
   for(int s=0;s<ns;++s)y[Y*p+s]/=sum;for(int s=0;s<ns-1;++s)y[Y*p+ns+s]=.13*(s+1)+.002*(p%3);}
  return y;
 }
 void setBasis(fieldsplit::Context& ctx,int ns,bool denseFromReacting){
  for(int trace=0;trace<2;trace++){auto basis=trace?ctx.ty:ctx.vy;const size_t points=basis.extent(0)/d.Y;
   if(!denseFromReacting){put(basis,reactingY(points,ns));continue;}
   // Model basis holding the reacting-flow L and T at the same points.
   auto rd=exasim::composite::dimensions(ND,P,PF,FACES,NC,NC*(ND+1),3,exasim::composite::reactingSplit(ns,currentModel.dependent));
   fieldsplit::DynamicReacting rs;rs.set(rd);auto y=reactingY(points,ns);std::vector<double> b(points*d.Y);const int nn=NC*NC;
   for(size_t p=0;p<points;++p)for(int i=0;i<NC;++i)for(int j=0;j<NC;++j){b[d.Y*p+i*NC+j]=rs.L(i,j,&y[rd.Y*p]);b[d.Y*p+nn+j*NC+i]=rs.T(j,i,&y[rd.Y*p]);}
   put(basis,b);}
 }
 Run run(fieldsplit::Context& ctx){
  const int N=d.N,M=d.M;Run r;
  for(int e=0;e<2;e++){
   fieldsplit::clearBatch(ctx,1);auto B=ctx.ff.data();auto H=ctx.hf.data();auto Dv=D,Cv=C,Ruv=Ru,Rhv=Rh;
   Kokkos::parallel_for("D fill",N*N,KOKKOS_LAMBDA(int k){Dv[k]=double(k%N==k/N)*10.+.0001*sin(k*.02+e);});
   Kokkos::parallel_for("BC fill",N*M,KOKKOS_LAMBDA(int k){B[k]=.001*sin(.013*k+e);Cv[k]=.002*cos(.017*k+e);});
   Kokkos::parallel_for("H fill",M*M,KOKKOS_LAMBDA(int k){H[k]=double(k%M==k/M)*5.+.0003*sin(.019*k+e);});
   Kokkos::parallel_for("RHS fill",M,KOKKOS_LAMBDA(int k){Rhv[k]=cos(.1*k);if(k<N)Ruv[k]=sin(.1*k);});
   ctx.validated=false;
   fieldsplit::condense(ctx,D.data(),B,C.data(),H,Ru.data(),Rh.data(),res,mesh,tmp,c,e,1,backend);
  }
  r.H=host(ch);r.F=host(cf);
  V x("x",2*M),y("y",2*M),xv("xv",2*N),wv("wv",2*N);
  Kokkos::parallel_for("x",2*M,KOKKOS_LAMBDA(int k){x[k]=cos(.031*k);});Kokkos::parallel_for("wv",2*N,KOKKOS_LAMBDA(int k){wv[k]=.1*sin(.07*k);});
  fieldsplit::multiply(ctx,y.data(),res.H,x.data(),0,2,mesh,c,backend,false);r.mul=host(y);
  fieldsplit::recover(ctx,wv.data(),res.F,x.data(),mesh,c,backend);r.rec=host(wv);
  for(int fp=1;fp>=0;fp--){ctx.asm_fp32=fp;fieldsplit::schwarz(ctx,be.data(),ch.data(),res,mesh,tmp,c,backend);
   if(fp){std::vector<float> packed(2*(ctx.dims.HS+(ctx.dims.HS&1)));TemplateCopytoHost(packed.data(),reinterpret_cast<float*>(be.data()),packed.size(),backend);r.asm32.assign(packed.begin(),packed.end());
    fieldsplit::multiply(ctx,y.data(),be.data(),x.data(),0,2,mesh,c,backend,true);r.asmMul=host(y);}
   else r.asm64=host(be.data(),2*ctx.dims.HS);}
  ctx.asm_fp32=true;
  return r;
 }
 // Host inverse of each element's face-coupled Schwarz block for every group.
 void checkSchwarz(const Run& r){
  double worst32=0.,worst64=0.;const int HS=d.HS,HA=HS+(HS&1);
  for(int e=0;e<2;e++)for(int g=0;g<d.groups;g++){const bool dg=d.diagonal[g];const int cg=d.size[g],fields=dg?cg:1,comps=dg?1:cg;int m=dg?Q:Q*cg;
   for(int field=0;field<fields;field++){const int off=d.hoff[g]+field*m*m;std::vector<double> a(m*m),inv(m*m,0.);std::vector<int> piv(m);
    for(int col=0;col<m;col++)for(int row=0;row<m;row++){double v=r.H[size_t(e)*HS+off+row+m*col];
     if(row<PF*comps&&col<PF*comps){int rr=(PF-1-row/comps)*comps+row%comps,cc=(PF-1-col/comps)*comps+col%comps;v+=r.H[size_t(1-e)*HS+off+rr+m*cc];}a[row+m*col]=v;inv[row+m*col]=double(row==col);}
    int status=0;dgetrf_(&m,&m,a.data(),&m,piv.data(),&status);check(!status,"host ASM factor");char op='N';fieldsplit::dgetrs_(&op,&m,&m,a.data(),&m,piv.data(),inv.data(),&m,&status);check(!status,"host ASM solve");
    std::vector<double> g32(m*m),g64(m*m),r32(m*m);for(int k=0;k<m*m;k++){g32[k]=r.asm32[size_t(e)*HA+off+k];g64[k]=r.asm64[size_t(e)*HS+off+k];r32[k]=double(float(inv[k]));}
    worst32=std::max(worst32,rel(g32,r32));worst64=std::max(worst64,rel(g64,inv));}}
  printf("GENERAL_SPLIT_ASM fp32=%.3e fp64=%.3e\n",worst32,worst64);check(worst32<1.e-6&&worst64<1.e-11,"Schwarz inverse disagrees with host reference");
 }
};

static double entryDiff(const std::vector<double>& x,const std::vector<double>& y){double m=0.;for(size_t i=0;i<x.size();++i)m=std::max(m,std::abs(x[i]-y[i])/(1.+std::abs(y[i])));return m;}
// FP64 operators, and the FP32 Schwarz inverse with its product.
static double maxDiff(const Run& a,const Run& b){return std::max({entryDiff(a.H,b.H),entryDiff(a.F,b.F),entryDiff(a.asm64,b.asm64),entryDiff(a.mul,b.mul),entryDiff(a.rec,b.rec)});}
static double maxDiff32(const Run& a,const Run& b){return std::max(entryDiff(a.asm32,b.asm32),entryDiff(a.asmMul,b.asmMul));}

int main(int argc,char** argv){
 setenv("EXASIM_COMPOSITE_VALIDATE","1",1);
 Kokkos::initialize(argc,argv);int code=0;
 try{
  TestBlas blas;
  using namespace exasim::composite;
  const std::vector<Case> cases={
   {"cns5air-3d-p2",3,2,reactingFlowModel(100,3,5,3),false},
   {"cns5air-2d-p2",2,2,reactingFlowModel(100,2,5,3),false},
   {"reacting7-3d-p1",3,1,reactingFlowModel(101,3,7,2),false},
   {"reacting3-2d-p3",2,3,reactingFlowModel(102,2,3,0),false},
   {"split-3d-p1",3,1,splitModel(103,3,9,{{3,false},{2,true},{4,false}},testTransform),true},
   {"split-identity-2d-p2",2,2,splitModel(104,2,8,{{1,true},{3,false},{4,true}}),true},
   // Simplices: same kernels, faces = nd+1 and simplex node counts.
   {"cns5air-tri-p2",2,2,reactingFlowModel(105,2,5,3),false,0},
   {"cns5air-tet-p2",3,2,reactingFlowModel(106,3,5,3),false,0},
   {"reacting4-tet-p3",3,3,reactingFlowModel(107,3,4,1),false,0},
   {"split-tri-p3",2,3,splitModel(108,2,6,{{2,false},{1,true},{3,false}},testTransform),true,0},
   {"split-tet-p1",3,1,splitModel(109,3,7,{{4,false},{3,true}},testTransform),true,0},
   // Volume nodes exceed trace nodes (N>M): 25 vs 20 per component on a P4 quadrilateral.
   {"split1-quad-p4",2,4,splitModel(111,2,1,{{1,false}}),true},
   {"reacting3-quad-p4",2,4,reactingFlowModel(112,2,3,0),false},
  };
  for(const auto& k:cases){
   Fixture f(k,blas);fieldsplit::Context ctx;ctx.init(f.c);
   check(ctx.bytes()==fieldsplit::Context::plannedBytes(f.c),std::string("allocation ledger ")+k.name);
   check(ctx.vecin.extent(0)>=size_t(std::max(ctx.dims.N,ctx.dims.M))*f.c.meshsizes.ne1,"packed vectors hold volume and trace data");
   {// compositebc face decoding on one two-element batch: entries are face + FACES*element.
    auto cc=f.c;cc.meshsizes.neb=2;cc.compositeConfig.batch=2;cc.compositeConfig.boundaryCodes={1};
    Int blocks[3]={1,2,0},prefix[2]={0,2};cc.eblks=blocks;cc.meshsizes.nbe=cc.meshsizes.nbe1=1;cc.meshsizes.maxnbc=1;cc.nboufaces=prefix;
    Kokkos::View<int*> bfv("boundary faces",2);auto bh=Kokkos::create_mirror_view(bfv);bh(0)=f.FACES;bh(1)=f.FACES-1;Kokkos::deep_copy(bfv,bh);
    meshstruct bm=f.mesh;bm.boufaces=bfv.data();bm.szboufaces=2;
    fieldsplit::Context bc;bc.init(cc);bc.initBoundary(cc,bm);
    check(bc.bytes()==fieldsplit::Context::plannedBytes(cc),"boundary allocation ledger");
    auto el=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),bc.boundary.elements);
    auto fa=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),bc.boundary.faces);
    check(el.extent(0)==2&&el(0)==1&&fa(0)==0&&el(1)==0&&fa(1)==f.FACES-1,"compositebc face decoding");
   }
   const bool reacting=k.model.basis==reactingFlow;const int ns=k.model.species;
   if(k.freezeBasis)fieldsplit::freeze(ctx,f.sol,f.app,f.c);else f.setBasis(ctx,ns,false);
   fieldsplit::selfCheck(ctx,f.sol,f.app,f.mesh,f.c,backend,false);
   auto r=f.run(ctx);f.checkSchwarz(r);
   printf("GENERAL_SPLIT_CASE %s kernel=%d groups=%d HS=%d FS=%d\n",k.name,ctx.kernel,ctx.dims.groups,ctx.dims.HS,ctx.dims.FS);
   if(ctx.kernel==fieldsplit::kernelCns5air3d||ctx.kernel==fieldsplit::kernelCns5air2d){
    // Runtime reacting kernels against the compiled CNS5air kernels.
    ctx.kernel=fieldsplit::kernelReacting;auto rd=f.run(ctx);const double dyn=std::max(maxDiff(rd,r),maxDiff32(rd,r));
    printf("GENERAL_SPLIT_RUNTIME_VS_COMPILED %s max=%.3e H=%.3e F=%.3e asm64=%.3e mul=%.3e rec=%.3e asm32=%.3e asmMul=%.3e\n",k.name,dyn,entryDiff(rd.H,r.H),entryDiff(rd.F,r.F),entryDiff(rd.asm64,r.asm64),entryDiff(rd.mul,r.mul),entryDiff(rd.rec,r.rec),entryDiff(rd.asm32,r.asm32),entryDiff(rd.asmMul,r.asmMul));check(dyn<=1.e-14,"runtime reacting kernels differ from compiled kernels");
   }
   if(reacting){
    // A model basis carrying the reacting-flow L/T, with the same two groups.
    Case dk=k;dk.model=splitModel(110,k.nd,k.model.ncu,{{k.nd+2,false},{ns-1,true}});dk.model.dependent=k.model.dependent;
    Fixture fd(dk,blas);fieldsplit::Context dense;dense.init(fd.c);check(dense.kernel==fieldsplit::kernelDense,"model basis kernel");
    currentModel.dependent=k.model.dependent;fd.setBasis(dense,ns,true);fieldsplit::selfCheck(dense,fd.sol,fd.app,fd.mesh,fd.c,backend,false);
    auto rdense=fd.run(dense);const double md=maxDiff(rdense,r),md32=maxDiff32(rdense,r);
    printf("GENERAL_SPLIT_MODEL_BASIS_VS_REACTING %s fp64=%.3e fp32=%.3e\n",k.name,md,md32);check(md<1.e-10&&md32<1.e-6,"model basis with reacting L/T differs from reacting kernels");
   }
  }
  // Declarations the backend must reject.
  auto rejects=[](auto f){bool r=false;try{f();}catch(const std::exception&){r=true;}return r;};
  check(rejects([]{dimensions(3,27,9,9,36,3,reactingSplit(5,5));}),"dependent species out of range");
  check(rejects([]{dimensions(3,27,9,10,40,3,reactingSplit(5,3));}),"ncu disagrees with species");
  check(rejects([]{Split s;s.basis=modelBasis;s.groups=2;s.size[0]=4;s.size[1]=4;dimensions(3,8,4,9,36,3,s);}),"groups must cover ncu");
  check(rejects([]{Split s;s.basis=modelBasis;s.groups=0;dimensions(3,8,4,9,36,3,s);}),"empty split");
  printf("GENERAL_SPLIT_PASS\n");
 }catch(const std::exception& e){fprintf(stderr,"GENERAL_SPLIT_FAIL %s\n",e.what());code=1;}
 Kokkos::finalize();return code;
}
