// Host test for native M2/A4 causal visible-prefix parser -> in-process A0.
#include "q4_adelic.hpp"
#include <cstdio>
#include <string>

static int g_fail = 0;
static void check(bool cond, const char* name) { std::printf("%s %s\n", cond ? "PASS" : "FAIL", name); if (!cond) ++g_fail; }
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

int main() {
    std::string err, js;
    js = strata::q4lite::causal_solve_text("uint32_t x;\nuint32_t t = x + x + x;\nassert(t == 45u);\n", err);
    check(err.empty(), "3x=45 b32 no error");
    check(has(js, "\"status\":\"CONSTRAINTS_SOLVED\"") && has(js, "\"var\":\"x\"") &&
          has(js, "\"known\":true,\"value\":\"15\"") && has(js, "\"count\":\"1\"") && has(js, "\"verified\":true"), "3x=45 b32 x=15");
    js = strata::q4lite::causal_solve_text("uint8_t x;\nuint8_t y;\nassert(3*x == 45u);\nassert(5*y == 75u);\nassert(x - y == 0u);\n", err);
    check(err.empty() && has(js, "\"count\":\"1\"") && has(js, "\"verified\":true"), "chained 3x/5y/x=y b8 count1");
    check(has(js, "\"var\":\"x\"") && has(js, "\"value\":\"15\""), "chained x=15");
    js = strata::q4lite::causal_solve_text("uint8_t x;\nuint8_t t = x << 1;\nassert(t == 6u);\n", err);
    check(err.empty() && has(js, "\"count\":\"2\"") && has(js, "\"var\":\"x\"") && has(js, "\"fiber_values\":[\"3\",\"131\"]"), "2x=6 ambiguous fiber 3,131");
    js = strata::q4lite::causal_solve_text("uint8_t x;\nassert(2*x == 5u);\n", err);
    check(err.empty() && has(js, "\"status\":\"CONSTRAINTS_INCONSISTENT\"") && has(js, "\"count\":\"0\"") && has(js, "\"consistent\":false"), "2x=5 inconsistent");
    js = strata::q4lite::causal_solve_text("uint32_t x;\nuint32_t y;\nuint32_t a = x + y;\nuint32_t b = x - y;\nassert(a == 45u);\nassert(b == 75u);\n", err);
    check(err.empty() && has(js, "\"status\":\"CONSTRAINTS_SOLVED\"") && has(js, "\"count\":\"2\"") &&
          has(js, "\"var\":\"a\"") && has(js, "\"value\":\"45\"") &&
          has(js, "\"var\":\"b\"") && has(js, "\"value\":\"75\""), "DIVSPLIT prefix rhs45,75");
    js = strata::q4lite::causal_solve_text("uint8_t x;\nuint8_t y = x ^ 3u;\nassert(y == 1u);\n", err);
    check(err.empty() && has(js, "\"status\":\"ABSTAIN\"") && has(js, "\"injection\":false"), "XOR abstains");
    js = strata::q4lite::causal_solve_text("uint8_t x;\nuint8_t t = x + 1u;\n", err);
    check(err.empty() && has(js, "\"status\":\"NO_CONSTRAINTS\"") && has(js, "\"known\":false"), "unconstrained unknown");
    // suffix independence: first 3 trace steps of prefix and prefix+suffix must be identical
    std::string pref = "uint32_t x;\nuint32_t t = x + x + x;\nassert(t == 45u);\n";
    std::string full = pref + "uint32_t z = x + 7u;\nassert(z == 22u);\n";
    std::string a = strata::q4lite::causal_solve_text(pref, err), b = strata::q4lite::causal_solve_text(full, err);
    // compare first 3 step objects by locating 4th step start (prefix has exactly 3 steps => ends at ']')
    std::string a_body = a;
    size_t pos = b.find("{\"step\":4,");
    std::string b_prefix = pos == std::string::npos ? b : b.substr(0, pos);
    // remove trailing comma before step4
    if (!b_prefix.empty() && b_prefix.back() == ',') b_prefix.pop_back();
    b_prefix += "]";
    check(!a.empty() && a == b_prefix, "suffix independence first 3 steps identical");
    std::printf("SUMMARY failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
