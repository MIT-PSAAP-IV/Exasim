// NewtonGMRESfirst / NewtonGMRESgrowth schedule and validation (backend/Solution/newton_gmres_cap.hpp).
#include "../../backend/Solution/newton_gmres_cap.hpp"
#include <cstdio>

static int failures = 0;
#define EXPECT(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool rejects(double first, double growth) {
  try { exasim::NewtonGmresCap::make(first, growth); } catch (const std::invalid_argument&) { return true; }
  return false;
}

int main() {
  using exasim::NewtonGmresCap;
  // Disabled (the default configuration): configured limit everywhere.
  auto off = NewtonGmresCap::make(0, 0);
  EXPECT(!off.enabled());
  EXPECT(off.limit(85, 0) == 85 && off.limit(85, 3) == 85);
  // First iteration only.
  auto a = NewtonGmresCap::make(10, 0);
  EXPECT(a.limit(85, 0) == 10 && a.limit(85, 1) == 85 && a.limit(85, 5) == 85);
  EXPECT(a.limit(6, 0) == 6);  // never above the configured limit
  // Geometric growth, clamped at the configured limit: 10, 20, 40, 80, 85.
  auto g = NewtonGmresCap::make(10, 2);
  EXPECT(g.limit(85, 0) == 10 && g.limit(85, 1) == 20 && g.limit(85, 2) == 40);
  EXPECT(g.limit(85, 3) == 80 && g.limit(85, 4) == 85 && g.limit(85, 30) == 85);
  EXPECT(NewtonGmresCap::make(10, 1.5).limit(85, 1) == 15);
  EXPECT(NewtonGmresCap::make(7, 1.5).limit(85, 1) == 11);  // ceil(10.5)
  // Growth without a first cap does nothing.
  EXPECT(!NewtonGmresCap::make(0, 2).enabled());
  // Invalid configuration.
  EXPECT(rejects(-1, 0) && rejects(10.5, 0) && rejects(100001, 0) && rejects(0.5, 0));
  EXPECT(rejects(10, 1) && rejects(10, 0.5) && rejects(10, -2) && rejects(10, 1001));
  // Restore guard.
  int limit = 85;
  { exasim::GmresLimitRestore r(limit); limit = 10; }
  EXPECT(limit == 85);
  if (failures) return 1;
  std::printf("NEWTON_GMRES_CAP_TEST passed\n");
  return 0;
}
