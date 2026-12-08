#ifndef EXASIM_NEWTON_GMRES_CAP_HPP
#define EXASIM_NEWTON_GMRES_CAP_HPP
// Opt-in GMRES iteration schedule across the Newton iterations of one nonlinear solve.
//
//   EXASIM_NEWTON_GMRES_FIRST=B   cap Newton iteration 0 at B GMRES iterations
//   EXASIM_NEWTON_GMRES_GROWTH=G  cap iteration k>0 at B*G^k (G in (1,1000]); without it only iteration 0 is capped
//
// The cap never exceeds the configured linearSolverMaxIter, which is restored when the
// nonlinear solve returns. Linear and nonlinear tolerances are unchanged. Early Newton
// directions rarely need a tight linear solve, so the first solves can stop sooner.
// Unset, empty, "off" or "0" leaves the configured cap untouched.
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace exasim {

struct NewtonGmresCap {
  int first = 0;       // 0: disabled
  double growth = 0;   // 0: only iteration 0 is capped

  bool enabled() const { return first > 0; }

  // GMRES iteration limit for Newton iteration k, given the configured limit.
  int limit(int nominal, int k) const {
    if (!enabled() || nominal < 1 || k < 0) return nominal;
    double cap = nominal;
    if (k == 0) cap = first;
    else if (growth > 0) cap = first * std::pow(growth, k);
    return cap < nominal ? int(std::ceil(cap)) : nominal;
  }

  static NewtonGmresCap parse(const char* firstText, const char* growthText) {
    NewtonGmresCap c;
    auto off = [](const char* p) {
      return !p || !*p || std::string(p) == "off";
    };
    if (!off(firstText) && std::string(firstText) != "0") {
      char* end = nullptr;
      const long v = std::strtol(firstText, &end, 10);
      if (*end || v < 1 || v > 100000)
        throw std::runtime_error("EXASIM_NEWTON_GMRES_FIRST must be off or a positive integer");
      c.first = int(v);
    }
    if (!off(growthText)) {
      char* end = nullptr;
      const double v = std::strtod(growthText, &end);
      if (*end || !(v > 1.0 && v <= 1000.0))
        throw std::runtime_error("EXASIM_NEWTON_GMRES_GROWTH must be off or a number in (1,1000]");
      c.growth = v;
    }
    return c;
  }

  static const NewtonGmresCap& fromEnvironment() {
    static const NewtonGmresCap c =
        parse(std::getenv("EXASIM_NEWTON_GMRES_FIRST"), std::getenv("EXASIM_NEWTON_GMRES_GROWTH"));
    return c;
  }
};

// Restores the configured GMRES limit on every exit from the nonlinear solve.
struct GmresLimitRestore {
  int& limit;
  const int nominal;
  explicit GmresLimitRestore(int& l) : limit(l), nominal(l) {}
  ~GmresLimitRestore() { limit = nominal; }
  GmresLimitRestore(const GmresLimitRestore&) = delete;
  GmresLimitRestore& operator=(const GmresLimitRestore&) = delete;
};

}  // namespace exasim

#endif
