#ifndef EXASIM_NEWTON_GMRES_CAP_HPP
#define EXASIM_NEWTON_GMRES_CAP_HPP
// Opt-in GMRES iteration schedule across the Newton iterations of one nonlinear solve.
//
//   NewtonGMRESfirst  = B   cap Newton iteration 0 at B GMRES iterations (0: off)
//   NewtonGMRESgrowth = G   cap iteration k>0 at B*G^k, G in (1,1000] (0: only iteration 0 is capped)
//
// Both are solver configuration keys (pdeapp.txt and the MATLAB/Python/Julia pde
// struct) carried in app.solversparam[4] and [5]. The cap never exceeds the configured
// linearSolverMaxIter (GMRESiter), which is restored when the nonlinear solve returns.
// Linear and nonlinear tolerances are unchanged. Early Newton directions rarely need a
// tight linear solve, so the first solves can stop sooner.
#include <cmath>
#include <stdexcept>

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

  // Validated schedule from the configured values (doubles, as stored in app.solversparam).
  static NewtonGmresCap make(double first, double growth) {
    NewtonGmresCap c;
    if (!(first == 0 || (first >= 1 && first <= 100000 && first == std::floor(first))))
      throw std::invalid_argument("NewtonGMRESfirst must be 0 (off) or a positive integer");
    if (!(growth == 0 || (growth > 1.0 && growth <= 1000.0)))
      throw std::invalid_argument("NewtonGMRESgrowth must be 0 (off) or a number in (1,1000]");
    c.first = int(first);
    c.growth = growth;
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
