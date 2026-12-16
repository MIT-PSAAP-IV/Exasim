// Per-update Newton schedule: spec parsing, plans, preconditioner age and callbacks
// (backend/Solution/newton_schedule.hpp).
#include "../../backend/Solution/newton_schedule.hpp"
#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
#define EXPECT(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

using namespace exasim;

static bool rejects(const char* text) {
  try { NewtonScheduleSpec::parse(text); } catch (const std::invalid_argument&) { return true; }
  return false;
}

// Runs one nonlinear solve of `updates` updates through the schedule, as the Newton loop
// and a reusing preconditioner cache do. Returns (maxit, rebuilt) per update.
struct Step { int maxit; bool rebuilt; };
static std::vector<Step> solve(NewtonSchedule& s, int step, int stage, int updates, int nominal,
                               int iterations, double relerr, bool cacheValid = true) {
  std::vector<Step> out;
  for (int u = 0; u < updates; ++u) {
    NewtonUpdateInfo info;
    info.step = step; info.stage = stage; info.update = u; info.nominalMaxit = nominal;
    info.residual0 = 1; info.residual = 1e-3; info.tolerance = 1e-7;
    auto p = s.plan(info);
    // The cache: Rebuild always builds, Reuse builds only when nothing is cached, Default
    // stands for the discretization's own policy (here: build only when nothing is cached).
    bool rebuilt = p.preconditioner == PreconditionerAction::Rebuild || !cacheValid;
    cacheValid = true;
    s.noteSetup(rebuilt);
    s.finish(std::min(iterations, p.gmresMaxit), relerr, true, 1e-6, 1, 1e-8, 1);
    out.push_back({p.gmresMaxit, rebuilt});
  }
  return out;
}

int main() {
  // Parsing.
  EXPECT(!NewtonScheduleSpec::parse("").active());
  EXPECT(!NewtonScheduleSpec::parse(" ; log=1 ").active());
  auto a = NewtonScheduleSpec::parse("maxit=30, 20 ;rebuild=stage,age:6,poor,update:2;log=1");
  EXPECT(a.active() && a.maxit.size() == 2 && a.maxit[0] == 30 && a.maxit[1] == 20);
  EXPECT(a.rebuildSet && a.rebuildStage && a.rebuildPoor && !a.rebuildEvery && a.rebuildAge == 6);
  EXPECT(a.rebuildUpdates.size() == 1 && a.rebuildUpdates[0] == 2 && a.log);
  EXPECT(NewtonScheduleSpec::parse("rebuild=never").rebuildSet);
  EXPECT(rejects("maxit"));
  EXPECT(rejects("maxit="));
  EXPECT(rejects("maxit=0"));
  EXPECT(rejects("maxit=10x"));
  EXPECT(rejects("maxit=10;maxit=20"));
  EXPECT(rejects("rebuild=sometimes"));
  EXPECT(rejects("rebuild=age:0"));
  EXPECT(rejects("colour=blue"));
  EXPECT(rejects("log=2"));

  // GMRES limits: per update, last repeats, never above the configured limit.
  {
    NewtonSchedule s; s.setSpec("maxit=10,20,200");
    auto r = solve(s, 1, 1, 4, 100, 100, 0.01);
    EXPECT(r[0].maxit == 10 && r[1].maxit == 20 && r[2].maxit == 100 && r[3].maxit == 100);
  }
  // Without maxit the current (possibly NewtonGMRESfirst-capped) limit is kept.
  {
    NewtonSchedule s; s.setSpec("rebuild=every");
    NewtonUpdateInfo info; info.nominalMaxit = 100;
    EXPECT(s.plan(info, 10).gmresMaxit == 10);
    EXPECT(s.plan(info).gmresMaxit == 100);
  }
  // Rebuild conditions.
  {
    NewtonSchedule s; s.setSpec("rebuild=stage");
    auto r = solve(s, 1, 1, 3, 100, 10, 0.01, false);
    EXPECT(r[0].rebuilt && !r[1].rebuilt && !r[2].rebuilt);
    r = solve(s, 1, 2, 2, 100, 10, 0.01);
    EXPECT(r[0].rebuilt && !r[1].rebuilt);
  }
  {
    // Production policy: age 6 across stages, poor solves only for full-limit solves.
    NewtonSchedule s; s.setSpec("maxit=10,20;rebuild=age:6,poor");
    std::vector<bool> built;
    for (int stage = 1; stage <= 6; ++stage)
      for (auto& x : solve(s, 1, stage, 2, 100, 100, 0.05, stage > 1)) built.push_back(x.rebuilt);
    // First setup builds (nothing cached), then one build every six setups.
    for (std::size_t i = 0; i < built.size(); ++i) EXPECT(built[i] == (i % 6 == 0));
  }
  {
    // A solve at the full limit that misses the tolerance is poor: the next setup rebuilds.
    NewtonSchedule s; s.setSpec("rebuild=poor");
    auto r = solve(s, 1, 1, 3, 20, 20, 0.05, false);
    EXPECT(r[0].rebuilt && r[1].rebuilt && r[2].rebuilt);
    // Converged solves are not poor (the first rebuild answers the last poor solve above).
    r = solve(s, 1, 2, 3, 20, 5, 1e-8);
    EXPECT(r[0].rebuilt && !r[1].rebuilt && !r[2].rebuilt);
    // A deliberately reduced limit is not poor either.
    NewtonSchedule t; t.setSpec("maxit=10;rebuild=poor");
    r = solve(t, 1, 1, 3, 20, 20, 0.05, false);
    EXPECT(r[0].rebuilt && !r[1].rebuilt && !r[2].rebuilt);
  }
  {
    NewtonSchedule s; s.setSpec("rebuild=update:1");
    auto r = solve(s, 1, 1, 3, 100, 10, 0.01, false);
    EXPECT(r[0].rebuilt && r[1].rebuilt && !r[2].rebuilt);
  }
  {
    // Without rebuild= the discretization decides (Default).
    NewtonSchedule s; s.setSpec("maxit=5");
    NewtonUpdateInfo info; info.nominalMaxit = 100;
    EXPECT(s.plan(info).preconditioner == PreconditionerAction::Default);
  }

  // Callbacks run after the spec, in order, and see the filled-in history and age.
  {
    NewtonSchedule s; s.setSpec("maxit=10");
    std::vector<int> ages;
    s.addPlanCallback([&](const NewtonUpdateInfo& i, NewtonUpdatePlan& p) {
      ages.push_back(i.preconditionerAge);
      if (i.update == 0 && i.stage == 2) { p.gmresMaxit = 40; p.preconditioner = PreconditionerAction::Rebuild; }
    });
    s.addPlanCallback([&](const NewtonUpdateInfo& i, NewtonUpdatePlan& p) {
      if (i.lastMaxit >= 0 && i.lastRelError > 0.5) p.gmresMaxit = 1;
    });
    int observed = 0;
    s.addObserver([&](const NewtonUpdateInfo&, const NewtonUpdatePlan&, const NewtonUpdateOutcome& o) {
      ++observed; EXPECT(o.residualAfter == 1e-8);
    });
    EXPECT(s.active());
    auto r = solve(s, 1, 1, 2, 100, 100, 0.01, false);
    EXPECT(r[0].maxit == 10 && r[0].rebuilt && !r[1].rebuilt);
    r = solve(s, 1, 2, 2, 100, 100, 0.9);
    EXPECT(r[0].maxit == 40 && r[0].rebuilt && r[1].maxit == 1);
    EXPECT(observed == 4);
    EXPECT(ages.size() == 4 && ages[0] == 0 && ages[1] == 1 && ages[2] == 2 && ages[3] == 1);
  }
  {
    NewtonSchedule s;
    EXPECT(!s.active());
    s.addPlanCallback([](const NewtonUpdateInfo&, NewtonUpdatePlan& p) { p.gmresMaxit = 0; });
    bool threw = false;
    try { NewtonUpdateInfo info; info.nominalMaxit = 10; s.plan(info); } catch (const std::invalid_argument&) { threw = true; }
    EXPECT(threw);
    s.clear();
    EXPECT(!s.active());
  }

  if (failures) { std::printf("unit_newton_schedule: %d failure(s)\n", failures); return 1; }
  std::printf("unit_newton_schedule: all checks passed\n");
  return 0;
}
