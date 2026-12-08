// EXASIM_NEWTON_GMRES_FIRST / _GROWTH schedule and parsing (backend/Solution/newton_gmres_cap.hpp).
#include "../../backend/Solution/newton_gmres_cap.hpp"
#include <cstdio>
#include <cstdlib>

static int failures = 0;
#define EXPECT(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool rejects(const char* first, const char* growth) {
  try { exasim::NewtonGmresCap::parse(first, growth); } catch (const std::runtime_error&) { return true; }
  return false;
}

int main() {
  using exasim::NewtonGmresCap;
  // Disabled: configured limit everywhere.
  for (const char* p : {(const char*)nullptr, "", "off", "0"}) {
    auto c = NewtonGmresCap::parse(p, nullptr);
    EXPECT(!c.enabled());
    EXPECT(c.limit(85, 0) == 85 && c.limit(85, 3) == 85);
  }
  // First iteration only.
  auto a = NewtonGmresCap::parse("10", nullptr);
  EXPECT(a.limit(85, 0) == 10 && a.limit(85, 1) == 85 && a.limit(85, 5) == 85);
  EXPECT(a.limit(6, 0) == 6);  // never above the configured limit
  // Geometric growth, clamped at the configured limit: 10, 20, 40, 80, 85.
  auto g = NewtonGmresCap::parse("10", "2");
  EXPECT(g.limit(85, 0) == 10 && g.limit(85, 1) == 20 && g.limit(85, 2) == 40);
  EXPECT(g.limit(85, 3) == 80 && g.limit(85, 4) == 85 && g.limit(85, 30) == 85);
  EXPECT(NewtonGmresCap::parse("10", "1.5").limit(85, 1) == 15);
  EXPECT(NewtonGmresCap::parse("7", "1.5").limit(85, 1) == 11);  // ceil(10.5)
  // Growth without a first cap does nothing.
  EXPECT(!NewtonGmresCap::parse(nullptr, "2").enabled());
  // Invalid input.
  EXPECT(rejects("-1", nullptr) && rejects("10x", nullptr) && rejects("100001", nullptr));
  EXPECT(rejects("10", "1") && rejects("10", "0.5") && rejects("10", "2y") && rejects("10", "1001"));
  // Restore guard.
  int limit = 85;
  { exasim::GmresLimitRestore r(limit); limit = 10; }
  EXPECT(limit == 85);
  if (failures) return 1;
  std::printf("NEWTON_GMRES_CAP_TEST passed\n");
  return 0;
}
