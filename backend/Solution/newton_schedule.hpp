#ifndef EXASIM_NEWTON_SCHEDULE_HPP
#define EXASIM_NEWTON_SCHEDULE_HPP
// Per-update schedule for the HDG Newton solver: the GMRES iteration limit of each
// Newton update and whether the preconditioner is rebuilt or reused for it.
//
// Before every linear solve the Newton loop fills a NewtonUpdateInfo (time step, DIRK
// stage, update index, residual norms, the previous linear solve and the age of the
// preconditioner) and asks the process-wide schedule for a NewtonUpdatePlan. The plan
// starts from the configured behaviour (GMRES limit as configured, preconditioner
// decision left to the discretization's own reuse policy), then the spec is applied,
// then every registered plan callback in registration order; each may change any field.
// After the update, observers see the info, the plan and the outcome.
//
// Spec: semicolon-separated key=value pairs, e.g.
//     maxit=30,20;rebuild=stage,age:6,poor;log=1
//   maxit=a,b,c     GMRES limit of updates 0,1,2,...; the last value repeats. Never above
//                   the configured limit (GMRESiter).
//   rebuild=c1,...  rebuild the preconditioner when any condition holds, else reuse it:
//                     stage     first update of each nonlinear solve (one per DIRK stage)
//                     every     every update
//                     age:N     the preconditioner has been used N or more times
//                     update:K  update index K (0-based), may repeat
//                     poor      the previous solve hit a full (unreduced) limit, missed
//                               the linear tolerance, or was non-finite
//                     never     only when no preconditioner exists yet
//                   Without rebuild= the discretization's reuse policy decides.
//   log=1           print one NEWTON_SCHEDULE line per update on rank 0.
// An empty spec, or one with neither maxit nor rebuild, leaves the solver unchanged.
// The spec comes from setSpec (solver configuration) or, for experiments, the
// EXASIM_NEWTON_SCHEDULE environment variable read once at first use.
//
// Every input is the same on all ranks (global norms, timestate, the previous solve's
// global statistics), so plans are rank-consistent without communication; callbacks must
// keep that property.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace exasim {

enum class PreconditionerAction : int { Default = 0, Rebuild = 1, Reuse = 2 };

struct NewtonUpdateInfo {
  int step = 0, stage = 0;      // timestate.currentstep / currentstage
  int update = 0;               // Newton update index within this nonlinear solve
  int nominalMaxit = 0;         // configured GMRES limit
  double residual0 = 0;         // residual norm when the nonlinear solve started
  double residual = 0;          // residual norm before this update
  double tolerance = 0;         // nonlinear tolerance
  double linearTolerance = 0;   // effective GMRES tolerance of the previous solve
  // Previous linear solve (this nonlinear solve or an earlier one); lastMaxit < 0: none.
  int lastIterations = 0, lastMaxit = -1;
  double lastRelError = 0;
  bool lastFinite = true;
  int preconditionerAge = 0;    // setups served by the current preconditioner (0: none yet)

  bool lastPoor() const {
    if (lastMaxit < 0) return false;
    if (!lastFinite) return true;
    if (lastMaxit < nominalMaxit) return false;  // a deliberately reduced budget is not poor
    return lastIterations >= lastMaxit || lastRelError > linearTolerance;
  }
};

struct NewtonUpdatePlan {
  int gmresMaxit = 0;
  PreconditionerAction preconditioner = PreconditionerAction::Default;
};

struct NewtonUpdateOutcome {
  int iterations = 0;
  double relError = 0;
  double alpha = 1;
  double residualAfter = 0;
  bool rebuilt = false;         // whether the preconditioner setup built a new one
};

struct NewtonScheduleSpec {
  std::vector<int> maxit;
  bool rebuildSet = false;
  bool rebuildStage = false, rebuildEvery = false, rebuildPoor = false;
  int rebuildAge = 0;
  std::vector<int> rebuildUpdates;
  bool log = false;

  bool active() const { return !maxit.empty() || rebuildSet; }

  static NewtonScheduleSpec parse(const std::string& text) {
    NewtonScheduleSpec s;
    std::stringstream items(text);
    std::string item;
    auto fail = [&](const std::string& why) {
      throw std::invalid_argument("Newton schedule '" + text + "': " + why);
    };
    auto integer = [&](const std::string& v, int lo, int hi) {
      std::size_t used = 0;
      long x = 0;
      try { x = std::stol(v, &used); } catch (const std::exception&) { fail("bad integer '" + v + "'"); }
      if (used != v.size() || x < lo || x > hi) fail("integer '" + v + "' out of range");
      return int(x);
    };
    while (std::getline(items, item, ';')) {
      item = trim(item);
      if (item.empty()) continue;
      const auto eq = item.find('=');
      if (eq == std::string::npos) fail("expected key=value in '" + item + "'");
      const std::string key = trim(item.substr(0, eq)), value = trim(item.substr(eq + 1));
      std::stringstream parts(value);
      std::string part;
      if (key == "maxit") {
        if (!s.maxit.empty()) fail("maxit given twice");
        while (std::getline(parts, part, ',')) s.maxit.push_back(integer(trim(part), 1, 100000));
        if (s.maxit.empty()) fail("maxit needs at least one value");
      } else if (key == "rebuild") {
        if (s.rebuildSet) fail("rebuild given twice");
        s.rebuildSet = true;
        while (std::getline(parts, part, ',')) {
          part = trim(part);
          if (part == "stage") s.rebuildStage = true;
          else if (part == "every") s.rebuildEvery = true;
          else if (part == "poor") s.rebuildPoor = true;
          else if (part == "never") {}
          else if (part.rfind("age:", 0) == 0) s.rebuildAge = integer(part.substr(4), 1, 1000000);
          else if (part.rfind("update:", 0) == 0) s.rebuildUpdates.push_back(integer(part.substr(7), 0, 1000000));
          else fail("unknown rebuild condition '" + part + "'");
        }
      } else if (key == "log") {
        s.log = integer(value, 0, 1) == 1;
      } else {
        fail("unknown key '" + key + "'");
      }
    }
    return s;
  }

  void apply(const NewtonUpdateInfo& info, NewtonUpdatePlan& plan) const {
    if (!maxit.empty()) {
      const int k = info.update < int(maxit.size()) ? info.update : int(maxit.size()) - 1;
      plan.gmresMaxit = std::min(maxit[k], info.nominalMaxit);
    }
    if (rebuildSet) {
      bool rebuild = info.preconditionerAge == 0 || rebuildEvery ||
                     (rebuildStage && info.update == 0) ||
                     (rebuildAge > 0 && info.preconditionerAge >= rebuildAge) ||
                     (rebuildPoor && info.lastPoor());
      for (int u : rebuildUpdates) rebuild = rebuild || u == info.update;
      plan.preconditioner = rebuild ? PreconditionerAction::Rebuild : PreconditionerAction::Reuse;
    }
  }

  static std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
  }
};

class NewtonSchedule {
 public:
  using PlanCallback = std::function<void(const NewtonUpdateInfo&, NewtonUpdatePlan&)>;
  using Observer = std::function<void(const NewtonUpdateInfo&, const NewtonUpdatePlan&, const NewtonUpdateOutcome&)>;

  void setSpec(const NewtonScheduleSpec& s) { spec_ = s; specLoaded_ = true; }
  void setSpec(const std::string& text) { setSpec(NewtonScheduleSpec::parse(text)); }
  const NewtonScheduleSpec& spec() { load(); return spec_; }
  void addPlanCallback(PlanCallback f) { plans_.push_back(std::move(f)); }
  void addObserver(Observer f) { observers_.push_back(std::move(f)); }
  void clear() { spec_ = {}; specLoaded_ = true; plans_.clear(); observers_.clear(); age_ = 0; last_ = {}; }

  // Whether anything can change the solver's default behaviour.
  bool active() { load(); return spec_.active() || !plans_.empty(); }

  // Plan for the next update. info.lastXXX and preconditionerAge are filled in here from
  // the schedule's own record; the caller supplies the rest. currentMaxit is the limit the
  // solver would use without the schedule (e.g. after NewtonGMRESfirst/growth).
  NewtonUpdatePlan plan(NewtonUpdateInfo info, int currentMaxit = -1) {
    load();
    info.lastIterations = last_.iterations;
    info.lastMaxit = last_.maxit;
    info.lastRelError = last_.relError;
    info.lastFinite = last_.finite;
    info.linearTolerance = last_.tolerance;
    info.preconditionerAge = age_;
    NewtonUpdatePlan p;
    p.gmresMaxit = currentMaxit > 0 ? currentMaxit : info.nominalMaxit;
    spec_.apply(info, p);
    for (auto& f : plans_) f(info, p);
    if (p.gmresMaxit < 1) throw std::invalid_argument("Newton schedule: GMRES limit must be positive");
    current_ = info;
    plan_ = p;
    rebuiltThisUpdate_ = false;
    return p;
  }

  // Whether the current update's GMRES limit is below the configured one (a solve that
  // stops there is not a poor solve).
  bool reducedLimit() const { return plan_.gmresMaxit < current_.nominalMaxit; }

  // Called by a preconditioner cache when it serves a setup (rebuilt or reused).
  void noteSetup(bool rebuilt) {
    if (rebuilt) age_ = 1; else ++age_;
    rebuiltThisUpdate_ = rebuiltThisUpdate_ || rebuilt;
  }

  void finish(int iterations, double relError, bool finite, double linearTolerance, double alpha,
              double residualAfter, int rank) {
    last_ = {iterations, plan_.gmresMaxit, relError, finite, linearTolerance};
    NewtonUpdateOutcome o{iterations, relError, alpha, residualAfter, rebuiltThisUpdate_};
    if (spec_.log && rank == 0)
      std::printf("NEWTON_SCHEDULE step=%d stage=%d update=%d maxit=%d pc=%s age=%d iterations=%d "
                  "relerr=%.6g residual_before=%.6g residual_after=%.6g alpha=%g\n",
                  current_.step, current_.stage, current_.update, plan_.gmresMaxit,
                  o.rebuilt ? "build" : "reuse", age_, iterations, relError, current_.residual,
                  residualAfter, alpha);
    for (auto& f : observers_) f(current_, plan_, o);
  }

 private:
  struct Last { int iterations = 0, maxit = -1; double relError = 0; bool finite = true; double tolerance = 0; };
  void load() {
    if (specLoaded_) return;
    specLoaded_ = true;
    if (const char* p = std::getenv("EXASIM_NEWTON_SCHEDULE")) spec_ = NewtonScheduleSpec::parse(p);
  }
  NewtonScheduleSpec spec_;
  bool specLoaded_ = false;
  std::vector<PlanCallback> plans_;
  std::vector<Observer> observers_;
  int age_ = 0;
  Last last_;
  NewtonUpdateInfo current_;
  NewtonUpdatePlan plan_;
  bool rebuiltThisUpdate_ = false;
};

inline NewtonSchedule& newtonSchedule() {
  static NewtonSchedule s;
  return s;
}

}  // namespace exasim

#endif
