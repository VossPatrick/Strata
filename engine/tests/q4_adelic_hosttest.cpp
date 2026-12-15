// Host test for A0 native adelic bridge integration in strata-q4-lite.
#include "q4_adelic.hpp"
#include <cstdio>
#include <string>

static int g_fail = 0;
static void check(bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++g_fail;
}
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

int main() {
    std::string err, js;
    // DIVSPLIT H=[[1,1],[1,-1]] mod 2^32, rhs [12,4] -> two solutions
    js = strata::q4lite::adelic_solve_text("2 32 2 2\n1 1\n1 -1\n12 4\n", err);
    check(err.empty(), "H32 consistent: no error");
    check(has(js, "\"consistent\":true"), "H32 consistent true");
    check(has(js, "\"count\":\"2\""), "H32 count 2");
    check(has(js, "\"witness\":[\"8\",\"4\"]"), "H32 witness 8,4");
    check(has(js, "\"kernel_generators\":[{\"order\":\"2\",\"vector\":[\"2147483648\",\"2147483648\"]}]"), "H32 kernel generator");
    check(has(js, "\"verified\":true"), "H32 certificate verified");
    // opposite parity -> inconsistent
    js = strata::q4lite::adelic_solve_text("2 32 2 2\n1 1\n1 -1\n12 5\n", err);
    check(err.empty() && has(js, "\"consistent\":false") && has(js, "\"count\":\"0\"") && has(js, "\"witness\":null") && has(js, "\"verified\":true"), "H32 opposite parity inconsistent");
    // H^2 = 2I mod 2^32 -> kernel 4
    js = strata::q4lite::adelic_solve_text("2 32 2 2\n2 0\n0 2\n0 0\n", err);
    check(err.empty() && has(js, "\"consistent\":true") && has(js, "\"count\":\"4\"") && has(js, "\"verified\":true"), "H^2=2I kernel 4");
    // odd p=3,b=2 invertible matrix -> unique solution
    js = strata::q4lite::adelic_solve_text("3 2 2 2\n1 1\n1 2\n5 -1\n", err);
    check(err.empty() && has(js, "\"consistent\":true") && has(js, "\"count\":\"1\"") && has(js, "\"verified\":true"), "p=3 b=2 unique solution");
    // supported big odd modulus p=3^32 identity
    js = strata::q4lite::adelic_solve_text("3 32 2 2\n1 0\n0 1\n12 4\n", err);
    check(err.empty() && has(js, "\"consistent\":true") && has(js, "\"count\":\"1\"") && has(js, "\"witness\":[\"12\",\"4\"]") && has(js, "\"verified\":true"), "p=3^32 big modulus witness");
    // unsupported domain abstains
    js = strata::q4lite::adelic_solve_text("4 2 1 1\n1\n1\n", err);
    check(!err.empty() && js.empty(), "p=4 unsupported abstains");
    err.clear();
    js = strata::q4lite::adelic_solve_text("2 65 1 1\n1\n1\n", err);
    check(!err.empty() && js.empty(), "b=65 unsupported abstains");
    std::printf("SUMMARY failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
