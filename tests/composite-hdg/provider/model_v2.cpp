#include "fixture.hpp"
#include <cassert>
#include <iostream>

// ModelV2 declarations through the provider macro, with ModelV1 absent: a 7-species
// reacting-flow model and a model-defined split, bound to the model ABI.
static ExasimDriverABI reactingABI() { auto abi = fixtureABI(); abi.ncu = 11; return abi; }
static int mode = 0;
static const exasim::composite::ModelProvider reacting(exasim::composite::reactingFlowModel(100, 3, 7, 2), reactingABI());
static ExasimDriverABI splitABI() { auto abi = fixtureABI(); abi.ncu = 9; abi.ncw = 3; return abi; }
static const exasim::composite::ModelProvider split(
    exasim::composite::splitModel(101, 3, 9, {{5, false}, {4, true}}), splitABI());
extern "C" const exasim::composite::ModelV2*
GetExasimCompositeHdgModelV2(const ExasimDriverABI* abi, int modelnumber) {
    return mode == 0 ? reacting.query(abi, modelnumber) : split.query(abi, modelnumber);
}

template<class F> static void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

int main() {
    using namespace exasim::composite;
    auto r = resolveModel(reactingABI(), 100, 3);
    assert(r.split.basis == reactingFlow && r.split.species == 7 && r.split.dependent == 2 && r.sourcew == fixtureJac);
    auto d = dimensions(3, 8, 4, 11, 44, 0, r.split);
    assert(d.groups == 2 && d.size[0] == 5 && d.size[1] == 6 && d.Y == 13);
    rejects([] { resolveModel(reactingABI(), 101, 3); });   // no declaration for this model
    rejects([] { resolveModel(reactingABI(), 100, 2); });   // other dimension
    auto changed = reactingABI(); changed.hdgjac.HdgSourcew = otherJac;
    rejects([&] { resolveModel(changed, 100, 3); });         // other physics
    // Declarations inconsistent with the model ABI.
    rejects([] { ModelProvider bad(reactingFlowModel(100, 3, 6, 2), reactingABI()); });  // ncu 10 vs 11
    rejects([] { ModelProvider bad(reactingFlowModel(100, 3, 7, 7), reactingABI()); });  // dependent
    rejects([] { auto abi = reactingABI(); abi.ncw = 2; ModelProvider bad(reactingFlowModel(100, 3, 7, 2), abi); });
    rejects([] { ModelProvider bad(splitModel(101, 3, 9, {{5, false}, {3, true}}), splitABI()); });  // 8 != 9
    mode = 1;
    auto s = resolveModel(splitABI(), 101, 3);
    assert(s.split.basis == modelBasis && s.split.groups == 2 && s.split.size[0] == 5 && s.split.diagonal[1] == 1 && !s.transform);
    std::cout << "COMPOSITE_PROVIDER_MODEL_V2_PASS\n";
}
