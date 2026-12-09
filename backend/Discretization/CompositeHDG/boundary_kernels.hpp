// Included inside Kernels<S>; all blocks column-major, bases frozen for this solve.
// The selected full rows use the compact volume elimination, not native D inverse.
KOKKOS_INLINE_FUNCTION static int boundaryTraceIndex(const S& s,int node,int component){return packedIndex(s,component,node,true);}
// Compact F entry (volume-packed row, trace-packed column); zero outside the stored blocks.
KOKKOS_INLINE_FUNCTION static double boundaryF(const S& s,const double* f,int row,int col){
 const int P=s.P,Q=s.Q,g=volumeGroup(s,row);if(traceGroup(s,col)!=g)return 0.;
 const int cg=s.size(g),lr=row-P*s.base(g),lc=col-Q*s.base(g);
 if(!s.diag(g))return f[s.foff(g)+lr+P*cg*lc];
 if(lr/P!=lc%cg)return 0.;
 return f[s.foff(g)+P*Q*(lr/P)+lr%P+P*(lc/cg)];
}
// Compact H entry (trace-packed row and column); zero outside the stored blocks.
KOKKOS_INLINE_FUNCTION static double boundaryH(const S& s,const double* h,int row,int col){
 const int Q=s.Q,g=traceGroup(s,row);if(traceGroup(s,col)!=g)return 0.;
 const int cg=s.size(g),lr=row-Q*s.base(g),lc=col-Q*s.base(g);
 if(!s.diag(g))return h[s.hoff(g)+lr+Q*cg*lc];
 if(lr%cg!=lc%cg)return 0.;
 return h[s.hoff(g)+Q*Q*(lr%cg)+lr/cg+Q*(lc/cg)];
}
static void boundaryPrepare(Context& ctx,const double* C,const double* H,const double* Rh,const meshstruct& mesh,const commonstruct& c,int e1,int count){
 auto& sel=ctx.boundary;if(!sel.active)return; COMPOSITE_SHAPE(ctx);
 const int BOUNDARY_ROWS=PF*NC;auto range=sel.batch(e1,count);const int first=range.first,nf=range.second;
 auto es=sel.elements,fs=sel.faces;auto outC=sel.C,outH=sel.delta,outR=sel.rhs;auto vy=ctx.vy,ty=ctx.ty;auto ec=mesh.elemcon;
 Kokkos::parallel_for("COMPOSITE boundary full transformed C",nf*BOUNDARY_ROWS*N,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,col=(k/BOUNDARY_ROWS)%N,p=first+k/(BOUNDARY_ROWS*N),e=es[p]-e1,node=PF*fs[p]+r/NC,rc=r%NC;
  int cn=col%P,cc=col/P;
  const double* yr=ty.data()+Y*ec[Q*es[p]+node];const double* yc=vy.data()+Y*(P*es[p]+cn);
  double v=0.;for(int i=0;i<NC;i++){double l=s.L(rc,i,yr);if(l!=0.)for(int j=0;j<NC;j++){double t=s.T(j,cc,yc);if(t!=0.)v+=l*C[size_t(e)*M*N+NC*node+i+M*(cn+P*j)]*t;}}
  outC[size_t(p)*BOUNDARY_ROWS*N+r+BOUNDARY_ROWS*col]=v;
 });
 Kokkos::parallel_for("COMPOSITE boundary full transformed H",nf*BOUNDARY_ROWS*M,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,col=(k/BOUNDARY_ROWS)%M,p=first+k/(BOUNDARY_ROWS*M),e=es[p]-e1,node=PF*fs[p]+r/NC,rc=r%NC;
  int g=traceGroup(s,col),cg=s.size(g),lc=col-Q*s.base(g),cn=lc/cg,cc=s.base(g)+lc%cg;
  const double* yr=ty.data()+Y*ec[Q*es[p]+node];const double* yc=ty.data()+Y*ec[Q*es[p]+cn];
  double v=0.;for(int i=0;i<NC;i++){double l=s.L(rc,i,yr);if(l!=0.)for(int j=0;j<NC;j++){double t=s.T(j,cc,yc);if(t!=0.)v+=l*H[size_t(e)*M*M+NC*node+i+M*(NC*cn+j)]*t;}}
  outH[size_t(p)*BOUNDARY_ROWS*M+r+BOUNDARY_ROWS*col]=v;
 });
 Kokkos::parallel_for("COMPOSITE boundary original transformed RHS",nf*BOUNDARY_ROWS,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,p=first+k/BOUNDARY_ROWS,e=es[p]-e1,node=PF*fs[p]+r/NC,rc=r%NC;const double* yr=ty.data()+Y*ec[Q*es[p]+node];
  double v=0.;for(int j=0;j<NC;j++)v+=s.L(rc,j,yr)*Rh[Q*count*j+Q*e+node];outR[size_t(p)*BOUNDARY_ROWS+r]=v;
 });
}
static void boundaryFinish(Context& ctx,const double* F,const double* H,const double* z,double* rh,const commonstruct& c,int e1,int count){
 auto& sel=ctx.boundary;if(!sel.active)return; COMPOSITE_SHAPE(ctx);
 const int BOUNDARY_ROWS=PF*NC;auto range=sel.batch(e1,count);const int first=range.first,nf=range.second;
 auto es=sel.elements,fs=sel.faces;auto fullC=sel.C,delta=sel.delta,rhs=sel.rhs;
 Kokkos::parallel_for("COMPOSITE boundary complete Schur row correction",nf*BOUNDARY_ROWS*M,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,col=(k/BOUNDARY_ROWS)%M,p=first+k/(BOUNDARY_ROWS*M),e=es[p]-e1,row=boundaryTraceIndex(s,PF*fs[p]+r/NC,r%NC);
  double v=delta[size_t(p)*BOUNDARY_ROWS*M+r+BOUNDARY_ROWS*col];for(int j=0;j<N;j++)v+=fullC[size_t(p)*BOUNDARY_ROWS*N+r+BOUNDARY_ROWS*j]*boundaryF(s,F+size_t(e)*FS,j,col);
  delta[size_t(p)*BOUNDARY_ROWS*M+r+BOUNDARY_ROWS*col]=v-boundaryH(s,H+size_t(e)*HS,row,col);
 });
 Kokkos::parallel_for("COMPOSITE boundary consistent condensed RHS",nf*BOUNDARY_ROWS,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,p=first+k/BOUNDARY_ROWS,e=es[p]-e1,row=boundaryTraceIndex(s,PF*fs[p]+r/NC,r%NC);double v=rhs[size_t(p)*BOUNDARY_ROWS+r];
  for(int j=0;j<N;j++)v-=fullC[size_t(p)*BOUNDARY_ROWS*N+r+BOUNDARY_ROWS*j]*z[size_t(e)*N+j];rh[size_t(e)*M+row]=v;
 });
}
static void boundaryProduct(Context& ctx,double* y,const double* x,int e1,int count){
 auto& sel=ctx.boundary;if(!sel.active)return; COMPOSITE_SHAPE(ctx);
 if(e1<0 || count<0 || e1>ctx.owned || count>ctx.owned-e1)throw std::runtime_error("COMPOSITE boundary requires owned matvec range");
 const int BOUNDARY_ROWS=PF*NC;auto es=sel.elements,fs=sel.faces;auto delta=sel.delta;int nf=es.extent(0);
 Kokkos::parallel_for("COMPOSITE boundary operator rows",nf*BOUNDARY_ROWS,KOKKOS_LAMBDA(int k){
  int r=k%BOUNDARY_ROWS,p=k/BOUNDARY_ROWS,e=es[p]-e1;if(e<0 || e>=count)return;int row=boundaryTraceIndex(s,PF*fs[p]+r/NC,r%NC);
  double v=0.;for(int j=0;j<M;j++)v+=delta[size_t(p)*BOUNDARY_ROWS*M+r+BOUNDARY_ROWS*j]*x[size_t(e)*M+j];y[size_t(e)*M+row]+=v;
 });
}
