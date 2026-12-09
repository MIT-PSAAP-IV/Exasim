// Included inside Kernels<S>. Reacting-flow bases only: the same L J T contraction as
// extractGeneric, with only the nonzero basis entries. A model basis uses extractGeneric.
template<bool RT,bool CT>KOKKOS_INLINE_FUNCTION static double columnAction(const S& s,const double* j,int rp,int cp,int old,int c,const double* y){
 const int nr=RT?s.M:s.N,NC=s.NC,P=s.P,NS=s.ns;int r=RT?NC*rp+old:rp+P*old;
 if(c==0){double v=0.;for(int k=0;k<NS;k++)v+=j[r+nr*(CT?NC*cp+k:cp+P*k)]*y[k];return v;}
 if(c<s.FLOW)return j[r+nr*(CT?NC*cp+c+NS-1:cp+P*(c+NS-1))];
 int sp=s.species(c-s.FLOW),cs=CT?NC*cp+sp:cp+P*sp,cn=CT?NC*cp+s.dep:cp+s.dep*P,ce=CT?NC*cp+NC-1:cp+(NC-1)*P;
 return j[r+nr*cs]-j[r+nr*cn]+y[NS+c-s.FLOW]*j[r+nr*ce];
}
template<bool RT,bool CT>static void extractSparse(Context& ctx,double* out,const double* in,int g,int e1,int count,const meshstruct& mesh){ COMPOSITE_SHAPE(ctx);
 const int nr=RT?M:N,nc=CT?M:N,comps=s.size(g),base=s.base(g),a=(RT?Q:P)*comps,b=(CT?Q:P)*comps,NS=s.ns,FLOW=s.FLOW;
 auto vy=ctx.vy,ty=ctx.ty;auto ec=mesh.elemcon;
 Kokkos::parallel_for("COMPOSITE sparse transform",a*b*count,KOKKOS_LAMBDA(int k){int r=k%a,col=(k/a)%b,e=k/(a*b),rp=RT?r/comps:r%P,rc=base+(RT?r%comps:r/P),cp=CT?col/comps:col%P,cc=base+(CT?col%comps:col/P);
  const double* yr=RT?ty.data()+Y*ec[(e1+e)*Q+rp]:vy.data()+Y*((e1+e)*P+rp);const double* yc=CT?ty.data()+Y*ec[(e1+e)*Q+cp]:vy.data()+Y*((e1+e)*P+cp);const double* j=in+size_t(e)*nr*nc;double value=0.;
  if(rc>=1&&rc< FLOW-1)value=columnAction<RT,CT>(s,j,rp,cp,rc+NS-1,cc,yc);
  else{double rows[S::maxNS],sum=0.;for(int i=0;i<NS;i++){rows[i]=columnAction<RT,CT>(s,j,rp,cp,i,cc,yc);sum+=rows[i];}
   if(rc==0)value=sum;
   else if(rc>=FLOW)value=rows[s.species(rc-FLOW)]-yr[s.species(rc-FLOW)]*sum;
   else{value=columnAction<RT,CT>(s,j,rp,cp,NC-1,cc,yc);for(int i=0;i<NS-1;i++)value+=yr[NS+i]*(yr[s.species(i)]*sum-rows[s.species(i)]);}}
  out[k]=value;});
}
static void extract(Context& ctx,double* out,const double* in,bool rt,bool ct,int g,int e1,int count,const meshstruct& mesh){
 if constexpr(S::reacting){
  if(rt){if(ct)extractSparse<true,true>(ctx,out,in,g,e1,count,mesh);else extractSparse<true,false>(ctx,out,in,g,e1,count,mesh);}
  else{if(ct)extractSparse<false,true>(ctx,out,in,g,e1,count,mesh);else extractSparse<false,false>(ctx,out,in,g,e1,count,mesh);}
 } else extractGeneric(ctx,out,in,rt,ct,g,e1,count,mesh);
}
