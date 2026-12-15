// Included inside fieldsplit after Kernels<S>. The policy replaces complete
// core operations; generic scalar, geometry and execution paths are unchanged.
template<class S> struct CoreOps : Kernels<S> {
 template<class... Args> static void afterSolve(Context&,Args&&...) {}
 // Return false to retain separate operator and preconditioner applications.
 // A replacement must include distributed face assembly between the two.
 template<class... Args> static bool preconditionedMultiply(Context&,Args&&...) {return false;}
};
// The compiled CNS5air P2 shape for each dimension; field_split dispatches it through CoreHDG.
template<int ND> using Cns5airShape=std::conditional_t<ND==3,StaticCns5air3d,StaticCns5air2d>;
template<int ND, class ExecutionSpace=Kokkos::DefaultExecutionSpace>
struct CoreHDG : CoreOps<Cns5airShape<ND>> {};

// An application can specialize CoreHDG<geometry, execution space> here. The
// header is included inside namespace fieldsplit, with all layouts available.
#ifdef EXASIM_COMPOSITE_HDG_OVERRIDE_HEADER
#include EXASIM_COMPOSITE_HDG_OVERRIDE_HEADER
#endif
