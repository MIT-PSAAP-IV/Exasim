#pragma once

#include "driver_abi.hpp"
#include "composite_config.hpp"
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace exasim::composite {

// This separate contract leaves DriverABI and existing model libraries unchanged.
// Layout 1 asserts CNS5air3D: N,O,NO,N2,O2,mx,my,mz,E;
// layout 2 asserts CNS5air2D: N,O,NO,N2,O2,mx,my,E;
// w is temperature and N2 is the dependent species in the composite basis.
// HdgSourcew is the local temperature residual. Its thermodynamic derivatives
// must remain valid for zero x, q and other-data inputs used by that basis.
struct ModelV1 {
    unsigned version = 1;
    unsigned size = sizeof(ModelV1);
    unsigned layout = 1;
    int modelnumber = 0;
    ExasimDriverABI::HdgElementJacFn sourcew = nullptr;
};

inline bool validDriver(const ExasimDriverABI& abi) {
    return abi.abi_version == kExasimDriverABIVersion &&
           abi.struct_size == sizeof(ExasimDriverABI) &&
           abi.hdgjac.HdgFlux && abi.hdgjac.HdgSource && abi.hdgjac.HdgSourcew;
}

// Bind the declaration to the actual model implementation, including callbacks
// used for residual-only evaluation, time terms, boundary terms and EOS updates.
// Output/initialization callbacks may differ without changing this physics.
inline bool samePhysics(const ExasimDriverABI& a, const ExasimDriverABI& b) {
    return validDriver(a) && validDriver(b) &&
           a.volume.KokkosFlux == b.volume.KokkosFlux &&
           a.volume.KokkosSource == b.volume.KokkosSource &&
           a.volume.KokkosSourcew == b.volume.KokkosSourcew &&
           a.volume.KokkosTdfunc == b.volume.KokkosTdfunc &&
           a.volume.KokkosAvfield == b.volume.KokkosAvfield &&
           a.volume.KokkosMaterialstate == b.volume.KokkosMaterialstate &&
           a.eos.KokkosEoS == b.eos.KokkosEoS &&
           a.eos.KokkosEoSdu == b.eos.KokkosEoSdu &&
           a.eos.KokkosEoSdw == b.eos.KokkosEoSdw &&
           a.hdgjac.HdgFlux == b.hdgjac.HdgFlux &&
           a.hdgjac.HdgSource == b.hdgjac.HdgSource &&
           a.hdgjac.HdgTdfunc == b.hdgjac.HdgTdfunc &&
           a.hdgjac.HdgSourcew == b.hdgjac.HdgSourcew &&
           a.hdgjac.HdgSourcewonly == b.hdgjac.HdgSourcewonly &&
           a.hdgjac.HdgEoS == b.hdgjac.HdgEoS &&
           a.hdgjac.HdgMaterialstate == b.hdgjac.HdgMaterialstate &&
           a.hdgjac.HdgFbou == b.hdgjac.HdgFbou &&
           a.hdgjac.HdgFbouonly == b.hdgjac.HdgFbouonly &&
           a.hdgjac.HdgFint == b.hdgjac.HdgFint &&
           a.hdgjac.HdgFintonly == b.hdgjac.HdgFintonly &&
           a.hdgjac.HdgFext == b.hdgjac.HdgFext &&
           a.hdgjac.HdgFextonly == b.hdgjac.HdgFextonly;
}

inline bool compatibleSizes(const ExasimDriverABI& abi, int modelnumber, int nd=3) {
    if(nd!=2 && nd!=3)return false;
    const auto sizes = abi.GetModelSizes ? abi.GetModelSizes(modelnumber) : ModelSizes{};
    // Zero means unspecified in DriverABI. Runtime component checks still apply.
    return (!abi.ncu || abi.ncu == 6+nd) && (!abi.ncw || abi.ncw == 1) &&
           (!sizes.ncu || sizes.ncu == 6+nd) && (!sizes.ncw || sizes.ncw == 1);
}

// Use only after the model author has checked the semantic contract above.
// The explicit declaration, never the dimension test, grants this capability.
template<int ND> class Cns5airProvider {
    static_assert(ND==2 || ND==3);
    ExasimDriverABI expected_;
    ModelV1 model_;
public:
    Cns5airProvider(int modelnumber, const ExasimDriverABI& expected)
        : expected_(expected), model_{1, sizeof(ModelV1), ND==3?1u:2u, modelnumber,
                                     expected.hdgjac.HdgSourcew} {
        if (!validDriver(expected_) || !compatibleSizes(expected_, modelnumber, ND))
            throw std::invalid_argument("compositehdg: incompatible dimension-matched CNS5air provider ABI");
    }

    const ModelV1* query(const ExasimDriverABI* actual, int modelnumber) const {
        return actual && modelnumber == model_.modelnumber &&
               samePhysics(expected_, *actual) && compatibleSizes(*actual, modelnumber, ND)
            ? &model_ : nullptr;
    }
};
using Cns5air3dProvider=Cns5airProvider<3>;
using Cns5air2dProvider=Cns5airProvider<2>;
} // namespace exasim::composite

#if defined(__APPLE__)
// Mach-O requires weak_import and -U,_GetExasimCompositeHdgModelV1 at link time.
// Exasim's CMake targets propagate that symbol-specific option to consumers.
extern "C" const exasim::composite::ModelV1*
GetExasimCompositeHdgModelV1(const ExasimDriverABI*, int modelnumber) __attribute__((weak_import));
#elif defined(__GNUC__) || defined(__clang__)
extern "C" const exasim::composite::ModelV1*
GetExasimCompositeHdgModelV1(const ExasimDriverABI*, int modelnumber) __attribute__((weak));
#endif

namespace exasim::composite {
inline ModelV1 requireModel(const ExasimDriverABI& abi, int modelnumber, int nd=3) {
#if defined(__GNUC__) || defined(__clang__)
    if (validDriver(abi) && compatibleSizes(abi, modelnumber, nd) && GetExasimCompositeHdgModelV1) {
        const auto* model = GetExasimCompositeHdgModelV1(&abi, modelnumber);
        if (model && model->version == 1 && model->size == sizeof(ModelV1) &&
            model->layout == (nd==3?1u:2u) && model->modelnumber == modelnumber &&
            model->sourcew && model->sourcew == abi.hdgjac.HdgSourcew)
            return *model;
    }
#endif
    throw std::invalid_argument(
        "compositehdg needs an explicitly registered dimension-matched CNS5air ModelV1 provider; "
        "see backend/Model/CompositeHDG.txt");
}
} // namespace exasim::composite

// Place this in the provider translation unit, alongside its strongly referenced
// ABI getter. A separate adapter must be linked as an object/direct source, not
// an otherwise unreferenced member of a static archive: weak references alone
// do not portably extract archive members. Exactly one query export per program.
#define EXASIM_DEFINE_COMPOSITE_CNS5AIR3D_PROVIDER(MODEL_NUMBER, ABI_EXPRESSION) \
    extern "C" const exasim::composite::ModelV1* \
    GetExasimCompositeHdgModelV1(const ExasimDriverABI* abi, int modelnumber) { \
        static const exasim::composite::Cns5air3dProvider provider( \
            (MODEL_NUMBER), (ABI_EXPRESSION)); \
        return provider.query(abi, modelnumber); \
    }

#define EXASIM_DEFINE_COMPOSITE_CNS5AIR2D_PROVIDER(MODEL_NUMBER, ABI_EXPRESSION) \
    extern "C" const exasim::composite::ModelV1* \
    GetExasimCompositeHdgModelV1(const ExasimDriverABI* abi, int modelnumber) { \
        static const exasim::composite::Cns5air2dProvider provider( \
            (MODEL_NUMBER), (ABI_EXPRESSION)); \
        return provider.query(abi, modelnumber); \
    }

namespace exasim::composite {
// ---------------------------------------------------------------------------
// Contract version 2: any reacting-flow species count, or a model-defined split.
//
// basis == reactingFlow: conserved order [rho_1..rho_species, m_1..m_nd, E], w[0] is
//   temperature and HdgSourcew its local residual (as for ModelV1); `dependent` is the
//   dependent species of the composition basis. Groups are fixed: flow/thermal (nd+2,
//   coupled) and species-1 composition directions (trace-diagonal).
// basis == modelBasis: `groups` consecutive groups of transformed components with the
//   given sizes and trace-diagonal flags. `transform` fills, for n points, the row-major
//   ncu x ncu matrix L (new = L * old) from the conserved state; nullptr means identity
//   (groups of consecutive conserved components). L must be invertible at every point.
//   u holds the point states component-major (u[k + n*j]); w is the point w state for
//   volume points and nullptr for trace points. Arrays are in the backend's memory space.
using BasisFn=void(*)(double* L,const double* u,const double* w,const double* uinf,const double* param,
                      double time,int modelnumber,int n,int ncu,int ncw,int nd);
struct ModelV2 {
    unsigned version = 2;
    unsigned size = sizeof(ModelV2);
    unsigned basis = unresolved;
    int modelnumber = 0, nd = 0, ncu = 0;
    int species = 0, dependent = 0;
    ExasimDriverABI::HdgElementJacFn sourcew = nullptr;
    int groups = 0, groupSize[maxGroups] = {}, groupDiagonal[maxGroups] = {};
    BasisFn transform = nullptr;
};
inline ModelV2 reactingFlowModel(int modelnumber,int nd,int species,int dependent) {
    ModelV2 m; m.basis=reactingFlow; m.modelnumber=modelnumber; m.nd=nd; m.ncu=species+nd+1;
    m.species=species; m.dependent=dependent; return m;
}
// groups: {size, trace-diagonal} pairs in transformed-component order.
inline ModelV2 splitModel(int modelnumber,int nd,int ncu,std::initializer_list<std::pair<int,bool>> groups,BasisFn transform=nullptr) {
    ModelV2 m; m.basis=modelBasis; m.modelnumber=modelnumber; m.nd=nd; m.ncu=ncu; m.transform=transform;
    if(groups.size()>size_t(maxGroups))throw std::invalid_argument("compositehdg: too many split groups");
    for(auto g:groups){m.groupSize[m.groups]=g.first;m.groupDiagonal[m.groups]=g.second?1:0;++m.groups;}
    return m;
}
inline Split split(const ModelV2& m) {
    if(m.basis==reactingFlow)return reactingSplit(m.species,m.dependent);
    Split s; s.basis=m.basis; s.groups=m.groups;
    for(int g=0;g<maxGroups;++g){s.size[g]=m.groupSize[g];s.diagonal[g]=m.groupDiagonal[g];}
    return s;
}
// Structural checks shared by the provider and the backend.
inline void validateModel(const ModelV2& m,const ExasimDriverABI& abi) {
    if(m.version!=2 || m.size!=sizeof(ModelV2) || (m.nd!=2 && m.nd!=3) || m.ncu<1)
        throw std::invalid_argument("compositehdg: malformed ModelV2 declaration");
    if(!validDriver(abi))throw std::invalid_argument("compositehdg: incompatible driver ABI");
    const auto sizes=abi.GetModelSizes?abi.GetModelSizes(m.modelnumber):ModelSizes{};
    if((abi.ncu && abi.ncu!=m.ncu) || (sizes.ncu && sizes.ncu!=m.ncu))
        throw std::invalid_argument("compositehdg: ModelV2 ncu disagrees with the model ABI");
    if(m.basis==reactingFlow) {
        if(!m.sourcew || m.sourcew!=abi.hdgjac.HdgSourcew || (abi.ncw && abi.ncw!=1) || (sizes.ncw && sizes.ncw!=1))
            throw std::invalid_argument("compositehdg: reacting flow needs one w field and the model's HdgSourcew");
    } else if(m.basis!=modelBasis) throw std::invalid_argument("compositehdg: unknown ModelV2 basis");
    // Group and species counts against the component count.
    dimensions(m.nd,1,1,2*m.nd,m.ncu,m.ncu*(m.nd+1),0,split(m));
}
// Binds a declaration to the model implementation, as Cns5airProvider does for ModelV1.
class ModelProvider {
    ExasimDriverABI expected_;
    ModelV2 model_;
public:
    ModelProvider(ModelV2 model,const ExasimDriverABI& expected):expected_(expected),model_(model) {
        if(model_.basis==reactingFlow)model_.sourcew=expected.hdgjac.HdgSourcew;
        validateModel(model_,expected_);
    }
    const ModelV2* query(const ExasimDriverABI* actual,int modelnumber) const {
        return actual && modelnumber==model_.modelnumber && samePhysics(expected_,*actual) ? &model_ : nullptr;
    }
};
} // namespace exasim::composite

#if defined(__APPLE__)
extern "C" const exasim::composite::ModelV2*
GetExasimCompositeHdgModelV2(const ExasimDriverABI*, int modelnumber) __attribute__((weak_import));
#elif defined(__GNUC__) || defined(__clang__)
extern "C" const exasim::composite::ModelV2*
GetExasimCompositeHdgModelV2(const ExasimDriverABI*, int modelnumber) __attribute__((weak));
#endif

namespace exasim::composite {
// The model as the backend uses it, from a ModelV2 or (for CNS5air) a ModelV1 declaration.
struct Model {
    int modelnumber = 0;
    Split split;
    ExasimDriverABI::HdgElementJacFn sourcew = nullptr;
    BasisFn transform = nullptr;
};
inline Model resolveModel(const ExasimDriverABI& abi,int modelnumber,int nd) {
#if defined(__GNUC__) || defined(__clang__)
    if(GetExasimCompositeHdgModelV2 && validDriver(abi)) {
        if(const auto* m=GetExasimCompositeHdgModelV2(&abi,modelnumber)) {
            validateModel(*m,abi);
            if(m->modelnumber!=modelnumber || m->nd!=nd)
                throw std::invalid_argument("compositehdg: ModelV2 declaration is for another model or dimension");
            return {modelnumber,split(*m),m->sourcew,m->transform};
        }
    }
    if(!GetExasimCompositeHdgModelV1 && GetExasimCompositeHdgModelV2)
        throw std::invalid_argument("compositehdg needs a registered ModelV2 provider for this model; see backend/Model/CompositeHDG.txt");
#endif
    const auto v1=requireModel(abi,modelnumber,nd);
    return {modelnumber,legacySplit(),v1.sourcew,nullptr};
}
} // namespace exasim::composite

// One provider export per program (in the translation unit with the ABI getter):
//   EXASIM_DEFINE_COMPOSITE_PROVIDER(exasim::composite::reactingFlowModel(100,3,7,3), abi)
#define EXASIM_DEFINE_COMPOSITE_PROVIDER(MODEL_EXPRESSION, ABI_EXPRESSION) \
    extern "C" const exasim::composite::ModelV2* \
    GetExasimCompositeHdgModelV2(const ExasimDriverABI* abi, int modelnumber) { \
        static const exasim::composite::ModelProvider provider( \
            (MODEL_EXPRESSION), (ABI_EXPRESSION)); \
        return provider.query(abi, modelnumber); \
    }
