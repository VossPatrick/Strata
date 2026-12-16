// A0 native adelic bridge integrated into strata-q4-lite (q4_adelic.cpp).
// Width-safe arbitrary-precision modular arithmetic for Z/p^b, p<=65521, b<=64,
// matrices up to 16x16. Exact Smith-style elimination with U,V certificates,
// kernel cardinality, particular witness and kernel generators; no hash-only checks.
// Native path: q4_main --adelic-solve FILE; no GPU/model required.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "q4_adelic.hpp"

using u32 = uint32_t;
using u64 = uint64_t;

// ---------------- BigNat: non-negative arbitrary precision, base 2^32 ----------------
struct BigNat {
    std::vector<u32> d;  // little-endian limbs, no trailing zero
    BigNat() {}
    BigNat(u64 v) { while (v) { d.push_back((u32)(v & 0xffffffffULL)); v >>= 32; } }
    void norm() { while (!d.empty() && d.back() == 0) d.pop_back(); }
    bool zero() const { return d.empty(); }
    int cmp(const BigNat& o) const {
        if (d.size() != o.d.size()) return d.size() < o.d.size() ? -1 : 1;
        for (size_t i = d.size(); i-- > 0;) if (d[i] != o.d[i]) return d[i] < o.d[i] ? -1 : 1;
        return 0;
    }
    bool operator==(const BigNat& o) const { return d == o.d; }
    bool operator!=(const BigNat& o) const { return !(*this == o); }
    bool operator<(const BigNat& o) const { return cmp(o) < 0; }
    bool operator<=(const BigNat& o) const { return cmp(o) <= 0; }
    bool operator>(const BigNat& o) const { return cmp(o) > 0; }
    bool operator>=(const BigNat& o) const { return cmp(o) >= 0; }
    static BigNat add(const BigNat& a, const BigNat& b) {
        BigNat r; size_t n = std::max(a.d.size(), b.d.size()); r.d.resize(n);
        u64 carry = 0;
        for (size_t i = 0; i < n; ++i) {
            u64 s = carry + (i < a.d.size() ? a.d[i] : 0) + (i < b.d.size() ? b.d[i] : 0);
            r.d[i] = (u32)(s & 0xffffffffULL); carry = s >> 32;
        }
        if (carry) r.d.push_back((u32)carry);
        return r;
    }
    static BigNat sub(const BigNat& a, const BigNat& b) {  // requires a >= b
        if (a < b) throw std::runtime_error("BigNat::sub negative");
        BigNat r; r.d.resize(a.d.size()); int64_t borrow = 0;
        for (size_t i = 0; i < a.d.size(); ++i) {
            int64_t x = (int64_t)a.d[i] - (i < b.d.size() ? (int64_t)b.d[i] : 0) - borrow;
            if (x < 0) { x += (int64_t)1 << 32; borrow = 1; } else borrow = 0;
            r.d[i] = (u32)x;
        }
        r.norm(); return r;
    }
    static BigNat mul(const BigNat& a, const BigNat& b) {
        if (a.zero() || b.zero()) return BigNat();
        BigNat r; r.d.assign(a.d.size() + b.d.size(), 0);
        for (size_t i = 0; i < a.d.size(); ++i) {
            u64 carry = 0;
            for (size_t j = 0; j < b.d.size(); ++j) {
                u64 prod = (u64)a.d[i] * (u64)b.d[j];
                u64 plo = prod & 0xffffffffULL, phi = prod >> 32;
                u64 sum = plo + (u64)r.d[i + j] + carry;
                r.d[i + j] = (u32)(sum & 0xffffffffULL);
                carry = phi + (sum >> 32);
            }
            size_t k = i + b.d.size();
            while (carry) {
                if (k >= r.d.size()) r.d.push_back(0);
                u64 sum = (u64)r.d[k] + carry;
                r.d[k] = (u32)(sum & 0xffffffffULL); carry = sum >> 32; ++k;
            }
        }
        r.norm(); return r;
    }
    int bitlen() const {
        if (zero()) return 0;
        u32 top = d.back(); int b = 0; while (top) { ++b; top >>= 1; }
        return (int)((d.size() - 1) * 32) + b;
    }
    bool getbit(int i) const { size_t limb = (size_t)i / 32; if (limb >= d.size()) return false; return (d[limb] >> (i % 32)) & 1u; }
    void setbit(int i) { size_t limb = (size_t)i / 32; while (d.size() <= limb) d.push_back(0); d[limb] |= (1u << (i % 32)); }
    void shl1() {
        u32 carry = 0;
        for (size_t i = 0; i < d.size(); ++i) { u32 nc = d[i] >> 31; d[i] = (d[i] << 1) | carry; carry = nc; }
        if (carry) d.push_back(carry);
    }
    static void divmod(const BigNat& a, const BigNat& b, BigNat& q, BigNat& r) {
        if (b.zero()) throw std::runtime_error("division by zero");
        if (a < b) { q = BigNat(); r = a; return; }
        q = BigNat(); r = BigNat();
        for (int i = a.bitlen() - 1; i >= 0; --i) {
            r.shl1(); if (a.getbit(i)) { if (r.d.empty()) r.d.push_back(0); r.d[0] |= 1u; }
            if (r >= b) { r = sub(r, b); q.setbit(i); }
        }
        q.norm(); r.norm();
    }
    BigNat operator%(const BigNat& b) const { BigNat q, r; divmod(*this, b, q, r); return r; }
    BigNat operator/(const BigNat& b) const { BigNat q, r; divmod(*this, b, q, r); return q; }
    u32 mod_small(u32 m) const {
        u64 rem = 0;
        for (size_t i = d.size(); i-- > 0;) rem = ((rem << 32) | d[i]) % m;
        return (u32)rem;
    }
    BigNat div_small(u32 m) const {  // exact floor division by small m
        BigNat q; q.d.assign(d.size(), 0);
        u64 rem = 0;
        for (size_t i = d.size(); i-- > 0;) {
            u64 cur = (rem << 32) | d[i];
            q.d[i] = (u32)(cur / m); rem = cur % m;
        }
        q.norm(); return q;
    }
    std::string str() const {
        if (zero()) return "0";
        BigNat x = *this; std::vector<u32> parts;
        while (!x.zero()) {
            BigNat q = x.div_small(1000000000u);
            // compute remainder via limbs
            u64 r = 0;
            for (size_t i = x.d.size(); i-- > 0;) r = ((r << 32) | x.d[i]) % 1000000000ULL;
            parts.push_back((u32)r); x = q;
        }
        std::ostringstream os; os << parts.back();
        for (size_t i = parts.size() - 1; i-- > 0;) { os << std::string(9 - std::to_string(parts[i]).size(), '0') << parts[i]; }
        return os.str();
    }
};

static BigNat pow_big(u32 p, int b) {
    BigNat r(1);
    for (int i = 0; i < b; ++i) r = BigNat::mul(r, BigNat(p));
    return r;
}

struct BigSigned {
    int s;  // -1, 0, 1
    BigNat m;
    BigSigned() : s(0), m() {}
    BigSigned(int sg, const BigNat& v) : s(sg), m(v) { norm(); }
    void norm() { if (m.zero()) s = 0; }
};

static BigSigned signed_sub(const BigSigned& a, const BigSigned& b) {
    BigSigned nb(-b.s, b.m);
    if (a.s == 0) return nb;
    if (nb.s == 0) return a;
    if (a.s == nb.s) return BigSigned(a.s, BigNat::add(a.m, nb.m));
    if (a.m >= nb.m) return BigSigned(a.s, BigNat::sub(a.m, nb.m));
    return BigSigned(nb.s, BigNat::sub(nb.m, a.m));
}
static BigSigned signed_mul_nat(const BigSigned& a, const BigNat& b) {
    return BigSigned(a.s, BigNat::mul(a.m, b));
}

static BigNat mod_sub_val(const BigNat& a, const BigNat& m) { return a.zero() ? BigNat() : BigNat::sub(m, a % m); }

static BigNat inv_mod(const BigNat& a_in, const BigNat& m) {
    BigNat a = a_in % m;
    BigNat r0 = m, r1 = a;
    BigSigned t0(0, BigNat()), t1(1, BigNat(1));
    while (!r1.zero()) {
        BigNat q, r2; BigNat::divmod(r0, r1, q, r2);
        BigSigned t2 = signed_sub(t0, signed_mul_nat(t1, q));
        r0 = r1; r1 = r2; t0 = t1; t1 = t2;
    }
    if (!(r0 == BigNat(1))) throw std::runtime_error("nonunit");
    BigNat rem = t0.m % m;
    if (t0.s < 0 && !rem.zero()) rem = BigNat::sub(m, rem);
    return rem;
}

static bool is_prime(u32 p) {
    if (p < 2 || p > 65521) return false;
    for (u32 i = 2; (u64)i * i <= p; ++i) if (p % i == 0) return false;
    return true;
}

static int pval(const BigNat& a_in, u32 p, int b) {
    BigNat a = a_in; int e = 0;
    while (e < b && a.mod_small(p) == 0) { a = a.div_small(p); ++e; }
    return e;
}

using Vec = std::vector<BigNat>;
using Mat = std::vector<Vec>;

static Mat identity(int n) { Mat I(n, Vec(n, BigNat())); for (int i = 0; i < n; ++i) I[i][i] = BigNat(1); return I; }

static BigNat mm_entry(const Mat& A, const Mat& B, int i, int j, const BigNat& m) {
    BigNat s;
    for (size_t k = 0; k < A[i].size(); ++k) {
        BigNat p = BigNat::mul(A[i][k], B[k][j]) % m;
        s = BigNat::add(s, p); if (s >= m) s = BigNat::sub(s, m);
    }
    return s;
}
static Mat mm(const Mat& A, const Mat& B, const BigNat& m) {
    int r = (int)A.size(), c = (int)B[0].size();
    Mat C(r, Vec(c, BigNat()));
    for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) C[i][j] = mm_entry(A, B, i, j, m);
    return C;
}
static Vec mv(const Mat& A, const Vec& x, const BigNat& m) {
    Vec y(A.size(), BigNat());
    for (size_t i = 0; i < A.size(); ++i) {
        BigNat s;
        for (size_t k = 0; k < x.size(); ++k) {
            BigNat p = BigNat::mul(A[i][k], x[k]) % m;
            s = BigNat::add(s, p); if (s >= m) s = BigNat::sub(s, m);
        }
        y[i] = s;
    }
    return y;
}

struct Gen { BigNat order; Vec vec; };
struct Cert {
    Mat U, V, D;
    std::vector<int> e;
    bool consistent = false;
    BigNat count;
    BigNat kernelCount;
    bool hasWitness = false;
    Vec witness;
    std::vector<Gen> gens;
};

static int fieldRank(const Mat& A_in, u32 p) {
    int r = (int)A_in.size(), c = (int)A_in[0].size();
    std::vector<std::vector<u32>> M(r, std::vector<u32>(c));
    for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) M[i][j] = A_in[i][j].mod_small(p);
    int k = 0;
    for (int j = 0; j < c && k < r; ++j) {
        int i = k; while (i < r && M[i][j] == 0) ++i;
        if (i == r) continue;
        std::swap(M[k], M[i]);
        u32 inv = inv_mod(BigNat(M[k][j]), BigNat(p)).mod_small(p);
        for (int t = 0; t < c; ++t) M[k][t] = (u32)(((u64)M[k][t] * inv) % p);
        for (int l = k + 1; l < r; ++l) {
            u32 a = M[l][j]; if (!a) continue;
            for (int t = 0; t < c; ++t) {
                u32 sub = (u32)(((u64)a * M[k][t]) % p);
                M[l][t] = (M[l][t] >= sub) ? (M[l][t] - sub) : (u32)((u64)M[l][t] + p - sub);
            }
        }
        ++k;
    }
    return k;
}

static Cert solve(const Mat& A, const Vec& rhs, u32 p, int b) {
    if (!is_prime(p) || b < 1 || b > 64 || A.empty() || A.size() > 16 || A[0].empty() || A[0].size() > 16) throw std::runtime_error("unsupported domain");
    int r = (int)A.size(), c = (int)A[0].size();
    if (rhs.size() != A.size()) throw std::runtime_error("rhs shape");
    for (const auto& row : A) if ((int)row.size() != c) throw std::runtime_error("ragged matrix");
    BigNat m = pow_big(p, b);
    Mat D = A, U = identity(r), V = identity(c);
    for (auto& row : D) for (auto& x : row) x = x % m;
    std::vector<int> e;
    auto swaprow = [&](int i, int j) { if (i != j) { std::swap(D[i], D[j]); std::swap(U[i], U[j]); } };
    auto swapcol = [&](int i, int j) {
        if (i == j) return;
        for (int a = 0; a < r; ++a) std::swap(D[a][i], D[a][j]);
        for (int a = 0; a < c; ++a) std::swap(V[a][i], V[a][j]);
    };
    auto scale = [&](int i, const BigNat& a) {
        for (int j = 0; j < c; ++j) D[i][j] = BigNat::mul(D[i][j], a) % m;
        for (int j = 0; j < r; ++j) U[i][j] = BigNat::mul(U[i][j], a) % m;
    };
    auto addrow = [&](int i, int j, const BigNat& a) {
        for (int k = 0; k < c; ++k) { BigNat t = BigNat::add(D[i][k], BigNat::mul(a, D[j][k]) % m); D[i][k] = t >= m ? BigNat::sub(t, m) : t; }
        for (int k = 0; k < r; ++k) { BigNat t = BigNat::add(U[i][k], BigNat::mul(a, U[j][k]) % m); U[i][k] = t >= m ? BigNat::sub(t, m) : t; }
    };
    auto addcol = [&](int i, int j, const BigNat& a) {
        for (int k = 0; k < r; ++k) { BigNat t = BigNat::add(D[k][i], BigNat::mul(D[k][j], a) % m); D[k][i] = t >= m ? BigNat::sub(t, m) : t; }
        for (int k = 0; k < c; ++k) { BigNat t = BigNat::add(V[k][i], BigNat::mul(V[k][j], a) % m); V[k][i] = t >= m ? BigNat::sub(t, m) : t; }
    };
    int lim = std::min(r, c);
    for (int k = 0; k < lim; ++k) {
        int best = b, ii = k, jj = k;
        for (int i = k; i < r; ++i) for (int j = k; j < c; ++j) {
            int v = pval(D[i][j], p, b);
            if (v < best) { best = v; ii = i; jj = j; }
        }
        if (best == b) break;
        swaprow(k, ii); swapcol(k, jj);
        BigNat d = pow_big(p, best);
        BigNat unit = D[k][k] / d;
        scale(k, inv_mod(unit, m));
        for (int i = k + 1; i < r; ++i) {
            BigNat q = D[i][k] / d;
            addrow(i, k, mod_sub_val(q, m));
        }
        for (int j = k + 1; j < c; ++j) {
            BigNat q = D[k][j] / d;
            addcol(j, k, mod_sub_val(q, m));
        }
        e.push_back(best);
    }
    Cert s; s.U = U; s.V = V; s.D = D; s.e = e;
    Vec t = mv(U, rhs, m);  // note: mv already reduces rhs mod m through multiplication
    // normalize rhs in t: ensure entries are residues
    for (auto& x : t) x = x % m;
    Vec z(c, BigNat());
    bool ok = true; BigNat kernelCount(1);
    for (int j = 0; j < c; ++j) {
        BigNat d = (j < (int)e.size()) ? pow_big(p, e[j]) : m;
        kernelCount = BigNat::mul(kernelCount, d);
        if (j < (int)e.size()) {
            BigNat rem = t[j] % d;
            if (!rem.zero()) ok = false; else z[j] = t[j] / d;
        }
        if (d > BigNat(1)) {
            BigNat factor = m / d;
            Vec gv(c, BigNat());
            for (int a = 0; a < c; ++a) gv[a] = BigNat::mul(V[a][j], factor) % m;
            s.gens.push_back({d, gv});
        }
    }
    for (int i = (int)e.size(); i < r; ++i) if (!t[i].zero()) ok = false;
    s.consistent = ok; s.kernelCount = kernelCount;
    s.count = ok ? kernelCount : BigNat();
    if (ok) { s.hasWitness = true; s.witness = mv(V, z, m); }
    return s;
}

static bool shape_ok(const Mat& M, int r, int c, const BigNat& m) {
    if ((int)M.size() != r) return false;
    for (const auto& row : M) {
        if ((int)row.size() != c) return false;
        for (const auto& x : row) { if (x.zero()) continue; if (x >= m) return false; }
    }
    return true;
}
static bool vec_shape_ok(const Vec& v, int n, const BigNat& m) {
    if ((int)v.size() != n) return false;
    for (const auto& x : v) if (!x.zero() && x >= m) return false;
    return true;
}
static bool verify(const Mat& A, const Vec& rhs, u32 p, int b, const Cert& s) {
    try {
        if (!is_prime(p) || b < 1 || b > 64) return false;
        int r = (int)A.size(), c = (int)A[0].size();
        BigNat m = pow_big(p, b);
        if (!shape_ok(s.U, r, r, m) || !shape_ok(s.V, c, c, m) || !shape_ok(s.D, r, c, m)) return false;
        if ((int)s.e.size() > std::min(r, c)) return false;
        for (size_t i = 0; i < s.e.size(); ++i) {
            if (s.e[i] < 0 || s.e[i] >= b) return false;
            if (i > 0 && s.e[i] < s.e[i - 1]) return false;
        }
        if (fieldRank(s.U, p) != r || fieldRank(s.V, p) != c) return false;
        Mat D = mm(mm(s.U, A, m), s.V, m);
        for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) {
            if (D[i][j] != s.D[i][j]) return false;
            BigNat expected = (i == j && i < (int)s.e.size()) ? pow_big(p, s.e[i]) : BigNat();
            if (D[i][j] != expected) return false;
        }
        Vec t = mv(s.U, rhs, m);
        for (auto& x : t) x = x % m;
        bool ok = true;
        for (int i = 0; i < r; ++i) {
            if (i < (int)s.e.size()) { if (!(t[i] % pow_big(p, s.e[i])).zero()) ok = false; }
            else if (!t[i].zero()) ok = false;
        }
        std::vector<BigNat> d(c);
        BigNat K(1);
        for (int j = 0; j < c; ++j) { d[j] = (j < (int)s.e.size()) ? pow_big(p, s.e[j]) : m; K = BigNat::mul(K, d[j]); }
        if (s.consistent != ok) return false;
        if (s.count != (ok ? K : BigNat())) return false;
        if (s.kernelCount != K) return false;
        if (ok) {
            if (!s.hasWitness || !vec_shape_ok(s.witness, c, m)) return false;
            Vec aw = mv(A, s.witness, m);
            for (int i = 0; i < r; ++i) { BigNat rr = rhs[i] % m; if (aw[i] != rr) return false; }
        } else {
            if (s.hasWitness) return false;
        }
        std::vector<int> cols;
        for (int j = 0; j < c; ++j) if (d[j] > BigNat(1)) cols.push_back(j);
        if ((int)s.gens.size() != (int)cols.size()) return false;
        for (size_t i = 0; i < cols.size(); ++i) {
            int j = cols[i];
            if (s.gens[i].order != d[j]) return false;
            BigNat factor = m / d[j];
            Vec gv(c, BigNat());
            for (int a = 0; a < c; ++a) gv[a] = BigNat::mul(s.V[a][j], factor) % m;
            if ((int)s.gens[i].vec.size() != c) return false;
            for (int a = 0; a < c; ++a) if (s.gens[i].vec[a] != gv[a]) return false;
            Vec ag = mv(A, s.gens[i].vec, m);
            for (int a = 0; a < r; ++a) if (!ag[a].zero()) return false;
        }
        return true;
    } catch (...) { return false; }
}

// ---------------- Strata native CLI integration (A0) ----------------
namespace strata {
namespace q4lite {

static BigNat adel_parse_dec(const std::string& s) {
    if (s.empty()) throw std::runtime_error("empty decimal");
    BigNat x;
    for (char c : s) {
        if (c < '0' || c > '9') throw std::runtime_error("bad decimal");
        x = BigNat::add(BigNat::mul(x, BigNat(10)), BigNat((u64)(c - '0')));
    }
    return x;
}
static BigNat adel_parse_signed(const std::string& s, const BigNat& m) {
    bool neg = false; size_t i = 0;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) { neg = (s[0] == '-'); i = 1; }
    BigNat x = adel_parse_dec(s.substr(i)) % m;
    if (neg && !x.zero()) x = BigNat::sub(m, x);
    return x;
}
static std::string adel_json_vec(const Vec& v) {
    std::ostringstream os; os << "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) os << ","; os << "\"" << v[i].str() << "\""; }
    os << "]"; return os.str();
}
static std::string adel_json_mat(const Mat& M) {
    std::ostringstream os; os << "[";
    for (size_t i = 0; i < M.size(); ++i) { if (i) os << ","; os << adel_json_vec(M[i]); }
    os << "]"; return os.str();
}

std::string adelic_solve_text(const std::string& text, std::string& err) {
    try {
        std::istringstream is(text);
        int p_i = 0, b = 0, r = 0, c = 0;
        if (!(is >> p_i >> b >> r >> c)) throw std::runtime_error("expected: p b r c");
        if (p_i < 2 || p_i > 65521 || b < 1 || b > 64 || r < 1 || r > 16 || c < 1 || c > 16)
            throw std::runtime_error("unsupported domain");
        u32 p = (u32)p_i;
        if (!is_prime(p)) throw std::runtime_error("p not prime");
        BigNat m = pow_big(p, b);
        Mat A(r, Vec(c, BigNat()));
        for (int i = 0; i < r; ++i) for (int j = 0; j < c; ++j) {
            std::string tok; if (!(is >> tok)) throw std::runtime_error("short matrix");
            A[i][j] = adel_parse_signed(tok, m);
        }
        Vec rhs(r, BigNat());
        for (int i = 0; i < r; ++i) {
            std::string tok; if (!(is >> tok)) throw std::runtime_error("short rhs");
            rhs[i] = adel_parse_signed(tok, m);
        }
        Cert s = solve(A, rhs, p, b);
        bool vok = verify(A, rhs, p, b, s);
        std::ostringstream o;
        o << "{\"ok\":true,\"engine\":\"strata-q4-lite/adelic\",\"p\":" << p << ",\"b\":" << b
          << ",\"r\":" << r << ",\"c\":" << c
          << ",\"consistent\":" << (s.consistent ? "true" : "false")
          << ",\"count\":\"" << s.count.str() << "\",\"kernelCount\":\"" << s.kernelCount.str() << "\""
          << ",\"witness\":" << (s.hasWitness ? adel_json_vec(s.witness) : std::string("null"))
          << ",\"kernel_generators\":[";
        for (size_t i = 0; i < s.gens.size(); ++i) {
            if (i) o << ",";
            o << "{\"order\":\"" << s.gens[i].order.str() << "\",\"vector\":" << adel_json_vec(s.gens[i].vec) << "}";
        }
        o << "],\"U\":" << adel_json_mat(s.U) << ",\"V\":" << adel_json_mat(s.V)
          << ",\"D\":" << adel_json_mat(s.D) << ",\"e\":[";
        for (size_t i = 0; i < s.e.size(); ++i) { if (i) o << ","; o << s.e[i]; }
        o << "],\"verified\":" << (vok ? "true" : "false") << "}";
        err.clear();
        return o.str();
    } catch (const std::exception& e) {
        err = e.what();
        return std::string();
    }
}

}  // namespace q4lite
}  // namespace strata

// ---------------- M2/A4 native causal visible-prefix affine parser ----------------
namespace strata {
namespace q4lite {

typedef unsigned long long u64;
static u64 c_mask(int w) { return (w >= 64) ? ~0ULL : ((1ULL << w) - 1ULL); }
static u64 c_trim_val(u64 x, int w) { return x & c_mask(w); }

struct CAff {
    std::map<std::string, u64> co;
    u64 c = 0;
};
struct CVar {
    int width = 32;
    CAff val;
};

static std::string c_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}
static bool c_is_ident_start(char ch) { return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch == '_'; }
static bool c_is_ident_char(char ch) { return c_is_ident_start(ch) || (ch >= '0' && ch <= '9'); }
static std::vector<std::string> c_lex(const std::string& s) {
    std::vector<std::string> out; size_t i = 0;
    while (i < s.size()) {
        char ch = s[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') { ++i; continue; }
        if (i + 1 < s.size() && s[i] == '<' && s[i + 1] == '<') { out.push_back("<<"); i += 2; continue; }
        if (ch == '+' || ch == '-' || ch == '*' || ch == '(' || ch == ')' || ch == ';' || ch == '=') {
            if (ch == '=' && i + 1 < s.size() && s[i + 1] == '=') { out.push_back("=="); i += 2; continue; }
            out.push_back(std::string(1, ch)); ++i; continue;
        }
        if (ch >= '0' && ch <= '9') {
            size_t j = i;
            if (ch == '0' && i + 1 < s.size() && (s[i + 1] == 'x' || s[i + 1] == 'X')) { j = i + 2; while (j < s.size() && ((s[j] >= '0' && s[j] <= '9') || (s[j] >= 'a' && s[j] <= 'f') || (s[j] >= 'A' && s[j] <= 'F'))) ++j; }
            else { while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j; }
            while (j < s.size() && (s[j] == 'u' || s[j] == 'U' || s[j] == 'l' || s[j] == 'L')) ++j;
            out.push_back(s.substr(i, j - i)); i = j; continue;
        }
        if (c_is_ident_start(ch)) {
            size_t j = i + 1; while (j < s.size() && c_is_ident_char(s[j])) ++j;
            out.push_back(s.substr(i, j - i)); i = j; continue;
        }
        throw std::runtime_error("unsupported_token");
    }
    return out;
}
static u64 c_parse_literal(const std::string& tok, int width) {
    size_t n = tok.size();
    while (n > 0 && (tok[n - 1] == 'u' || tok[n - 1] == 'U' || tok[n - 1] == 'l' || tok[n - 1] == 'L')) --n;
    std::string d = tok.substr(0, n);
    if (d.empty()) throw std::runtime_error("bad_literal");
    int base = (d.size() > 2 && d[0] == '0' && (d[1] == 'x' || d[1] == 'X')) ? 16 : 10;
    u64 v = 0;
    try { v = std::stoull(d, nullptr, base); } catch (...) { throw std::runtime_error("literal_overflow"); }
    if (width < 64 && v > c_mask(width)) throw std::runtime_error("literal_out_of_width");
    return c_trim_val(v, width);
}
static CAff c_add(const CAff& a, const CAff& b, int width, int sign) {
    u64 m = c_mask(width); CAff r; r.c = (a.c + (sign > 0 ? b.c : (0ULL - b.c))) & m;
    r.co = a.co;
    for (const auto& kv : b.co) {
        u64 cur = r.co.count(kv.first) ? r.co[kv.first] : 0ULL;
        u64 nv = (sign > 0) ? ((cur + kv.second) & m) : ((cur + (0ULL - kv.second)) & m);
        if (nv) r.co[kv.first] = nv; else r.co.erase(kv.first);
    }
    return r;
}
static CAff c_scale(const CAff& a, u64 k, int width) {
    u64 m = c_mask(width); CAff r; r.c = (a.c * k) & m;
    for (const auto& kv : a.co) { u64 nv = (kv.second * k) & m; if (nv) r.co[kv.first] = nv; }
    return r;
}

struct CExprParser {
    std::vector<std::string> t; size_t i = 0; const std::map<std::string, CVar>& vars; const std::vector<std::string>& unknowns; int width;
    CExprParser(const std::vector<std::string>& toks, const std::map<std::string, CVar>& v, const std::vector<std::string>& u, int w)
        : t(toks), vars(v), unknowns(u), width(w) {}
    std::string peek() const { return i < t.size() ? t[i] : std::string(); }
    std::string take() { if (i >= t.size()) throw std::runtime_error("unexpected_end"); return t[i++]; }
    CAff parse() { CAff e = shift(); if (i != t.size()) throw std::runtime_error("trailing_tokens"); return e; }
    CAff shift() {
        CAff a = add();
        while (peek() == "<<") {
            take(); CAff r = add();
            if (!r.co.empty() || r.c >= (u64)width) throw std::runtime_error("shift_amount_must_be_literal");
            u64 k = r.c; a = c_scale(a, (1ULL << k), width);
        }
        return a;
    }
    CAff add() {
        CAff a = mul();
        while (peek() == "+" || peek() == "-") { std::string op = take(); CAff b = mul(); a = c_add(a, b, width, op == "+" ? 1 : -1); }
        return a;
    }
    CAff mul() {
        CAff a = unary();
        while (peek() == "*") {
            take(); CAff b = unary();
            if (!a.co.empty() && !b.co.empty()) throw std::runtime_error("nonlinear_variable_product");
            if (b.co.empty() && !a.co.empty()) { a = c_scale(a, b.c, width); }
            else if (a.co.empty() && b.co.empty()) { a = CAff(); a.c = (a.c * b.c) & c_mask(width); }
            else { a = c_scale(b, a.c, width); }
        }
        return a;
    }
    CAff unary() {
        std::string tok = peek();
        if (tok == "-") { take(); CAff a = unary(); CAff z; return c_add(z, a, width, -1); }
        if (tok == "(") { take(); CAff e = shift(); if (take() != ")") throw std::runtime_error("expected_rparen"); return e; }
        if (tok.empty()) throw std::runtime_error("unexpected_end");
        take();
        if ((tok[0] >= '0' && tok[0] <= '9')) { CAff r; r.c = c_parse_literal(tok, width); return r; }
        if (!c_is_ident_start(tok[0])) throw std::runtime_error("unsupported_expr_token");
        auto it = vars.find(tok);
        if (it == vars.end()) throw std::runtime_error("undeclared_variable");
        if (it->second.width != width) throw std::runtime_error("width_mismatch");
        return it->second.val;
    }
};

static std::string c_aff_str(const CAff& a) {
    std::ostringstream os; bool first = true;
    for (const auto& kv : a.co) {
        if (!first) { os << " + "; } first = false;
        if (kv.second == 1ULL) os << kv.first; else os << kv.second << "*" << kv.first;
    }
    if (a.c != 0 || first) { if (!first) os << " + "; os << a.c; }
    return os.str();
}

static void c_fnv_update(u64& h, const std::string& s) {
    for (unsigned char ch : s) { h ^= (u64)ch; h *= 1099511628211ULL; }
}
static std::string c_hex64(u64 v) { std::ostringstream os; os << std::hex << std::setw(16) << std::setfill('0') << v; return os.str(); }
static u64 c_bn_to_u64(const BigNat& x) {
    if (x.d.size() > 2) throw std::runtime_error("value_exceeds_64bit");
    u64 v = x.d.empty() ? 0ULL : (u64)x.d[0];
    if (x.d.size() > 1) v |= ((u64)x.d[1]) << 32;
    return v;
}

struct CConstraint { int width; std::map<std::string, u64> coeff; u64 rhs; int source_line; };

std::string causal_solve_text(const std::string& text, std::string& err) {
    try {
        std::vector<std::string> lines; {
            std::istringstream is(text); std::string ln;
            while (std::getline(is, ln)) { if (!ln.empty() && ln.back() == '\r') ln.pop_back(); lines.push_back(ln); }
        }
        std::map<std::string, CVar> vars;
        std::vector<std::string> unknowns;
        std::vector<CConstraint> constraints;
        std::ostringstream trace; trace << "[";
        u64 prefix_hash = 1469598103934665603ULL;
        int stepno = 0; bool first_step = true;
        for (size_t li = 0; li < lines.size(); ++li) {
            std::string line = c_trim(lines[li]);
            c_fnv_update(prefix_hash, lines[li]); c_fnv_update(prefix_hash, "\n");
            if (line.empty() || (line.size() >= 2 && line[0] == '/' && line[1] == '/')) continue;
            ++stepno;
            if (!first_step) { trace << ","; } first_step = false;
            trace << "{\"step\":" << stepno << ",\"visible_line\":\"\"";
            trace << ",\"visible_prefix_fnv1a64\":\"" << c_hex64(prefix_hash) << "\"";
            bool abstained = false; std::string abstain_reason;
            try {
                if (line.rfind("assert(", 0) == 0 && line.size() >= 10 && line.substr(line.size() - 2) == ");") {
                    std::string body = c_trim(line.substr(7, line.size() - 9));
                    size_t eq = body.find("==");
                    if (eq == std::string::npos || body.find("==", eq + 2) != std::string::npos) throw std::runtime_error("assert_needs_one_equality");
                    std::string lhs_s = c_trim(body.substr(0, eq)), rhs_s = c_trim(body.substr(eq + 2));
                    std::vector<std::string> toksL = c_lex(lhs_s), toksR = c_lex(rhs_s);
                    int w = -1;
                    auto collect = [&](const std::vector<std::string>& toks) {
                        for (const auto& tk : toks) if (c_is_ident_start(tk[0]) && vars.count(tk)) {
                            if (w < 0) w = vars[tk].width; else if (vars[tk].width != w) throw std::runtime_error("assert_width_mismatch");
                        }
                    };
                    collect(toksL); collect(toksR);
                    if (w < 0) throw std::runtime_error("assert_without_bounded_variable");
                    CAff lhs = CExprParser(toksL, vars, unknowns, w).parse();
                    CAff rhs = CExprParser(toksR, vars, unknowns, w).parse();
                    CAff diff = c_add(lhs, rhs, w, -1);
                    for (const auto& c : constraints) if (c.width != w) throw std::runtime_error("multi_width_constraints");
                    CConstraint cc; cc.width = w; cc.coeff = diff.co; cc.rhs = (0ULL - diff.c) & c_mask(w); cc.source_line = stepno;
                    constraints.push_back(cc);
                } else {
                    std::string rest = line;
                    if (rest.rfind("const ", 0) == 0) rest = c_trim(rest.substr(6));
                    if (rest.rfind("uint", 0) == 0) {
                        size_t p = 4; size_t q = p; while (q < rest.size() && rest[q] >= '0' && rest[q] <= '9') ++q;
                        if (q == p || rest.substr(q, 2) != "_t") throw std::runtime_error("unsupported_type");
                        int w = std::atoi(rest.substr(p, q - p).c_str());
                        if (w != 8 && w != 16 && w != 32 && w != 64) throw std::runtime_error("unsupported_width");
                        size_t r = q + 2; while (r < rest.size() && (rest[r] == ' ' || rest[r] == '\t')) ++r;
                        size_t a = r; while (r < rest.size() && c_is_ident_char(rest[r])) ++r;
                        if (r == a) throw std::runtime_error("missing_name");
                        std::string name = rest.substr(a, r - a);
                        while (r < rest.size() && (rest[r] == ' ' || rest[r] == '\t')) ++r;
                        if (vars.count(name)) throw std::runtime_error("redeclaration");
                        if (r < rest.size() && rest[r] == ';') {
                            if (c_trim(rest.substr(r + 1)) != "") throw std::runtime_error("trailing_after_decl");
                            CVar v; v.width = w; v.val.co[name] = 1ULL; v.val.c = 0;
                            vars[name] = v; unknowns.push_back(name);
                        } else if (r < rest.size() && rest[r] == '=') {
                            std::string es = c_trim(rest.substr(r + 1));
                            if (es.empty() || es.back() != ';') throw std::runtime_error("missing_semicolon");
                            es.pop_back();
                            if (es.find(';') != std::string::npos) throw std::runtime_error("unsupported_statement");
                            CAff e = CExprParser(c_lex(es), vars, unknowns, w).parse();
                            CVar v; v.width = w; v.val = e; vars[name] = v;
                        } else throw std::runtime_error("unsupported_decl_syntax");
                    } else {
                        // assignment name = expr;
                        size_t eqpos = rest.find('=');
                        if (eqpos == std::string::npos) throw std::runtime_error("unsupported_statement");
                        std::string lhs = c_trim(rest.substr(0, eqpos));
                        if (lhs.empty() || !c_is_ident_start(lhs[0])) throw std::runtime_error("unsupported_statement");
                        for (char ch : lhs) if (!c_is_ident_char(ch)) throw std::runtime_error("unsupported_statement");
                        if (!vars.count(lhs)) throw std::runtime_error("assignment_undeclared");
                        std::string es = c_trim(rest.substr(eqpos + 1));
                        if (es.empty() || es.back() != ';') throw std::runtime_error("missing_semicolon");
                        es.pop_back();
                        int w = vars[lhs].width;
                        CAff e = CExprParser(c_lex(es), vars, unknowns, w).parse();
                        vars[lhs].val = e;
                    }
                }
            } catch (const std::exception& e) {
                abstained = true; abstain_reason = e.what();
            }
            if (abstained) {
                trace << ",\"status\":\"ABSTAIN\",\"abstain_reason\":\"" << abstain_reason << "\",\"facts\":[],\"layer\":null,\"site\":null,\"gate\":null,\"active_rows\":0,\"injection\":false}";
                continue;
            }
            // constraints snapshot + native A0 solve if present
            trace << ",\"constraints\":[";
            for (size_t ci = 0; ci < constraints.size(); ++ci) {
                if (ci) { trace << ","; }
                trace << "{\"width\":" << constraints[ci].width << ",\"rhs\":\"" << constraints[ci].rhs << "\",\"coeffs\":{";
                bool f2 = true;
                for (const auto& kv : constraints[ci].coeff) { if (!f2) { trace << ","; } f2 = false; trace << "\"" << kv.first << "\":\"" << kv.second << "\""; }
                trace << "}}";
            }
            trace << "]";
            bool cert_ok = false; bool consistent = false; std::string count_s = "0", kcount_s = "1";
            std::vector<u64> witness; std::vector<std::vector<u64>> sols; bool have_sols = false;
            std::vector<std::pair<u64, std::vector<u64>>> ngen;
            int cw = constraints.empty() ? 32 : constraints[0].width;
            if (!constraints.empty()) {
                cw = constraints[0].width;
                for (const auto& c : constraints) if (c.width != cw) throw std::runtime_error("multi_width_constraints");
                Mat A(size_t(constraints.size()), Vec(unknowns.size(), BigNat()));
                Vec rhs(unknowns.size(), BigNat());
                rhs.assign(constraints.size(), BigNat());
                for (size_t r = 0; r < constraints.size(); ++r) {
                    for (size_t j = 0; j < unknowns.size(); ++j) {
                        auto it = constraints[r].coeff.find(unknowns[j]);
                        A[r][j] = BigNat(it == constraints[r].coeff.end() ? 0ULL : it->second);
                    }
                    rhs[r] = BigNat(constraints[r].rhs);
                }
                Cert s = solve(A, rhs, 2, cw);
                cert_ok = verify(A, rhs, 2, cw, s);
                if (!cert_ok) throw std::runtime_error("native_a0_certificate_unverified");
                consistent = s.consistent; count_s = s.count.str(); kcount_s = s.kernelCount.str();
                if (s.hasWitness) { for (const auto& b : s.witness) witness.push_back(c_bn_to_u64(b)); }
                for (const auto& g : s.gens) {
                    u64 ord = c_bn_to_u64(g.order); std::vector<u64> gv;
                    for (const auto& b : g.vec) gv.push_back(c_bn_to_u64(b));
                    ngen.push_back(std::make_pair(ord, gv));
                }
                // enumerate small solution fibers <= 64
                bool small = consistent;
                u64 total = 1;
                if (small) {
                    for (const auto& ng : ngen) { if (ng.first == 0 || total > 64 / ng.first) { small = false; break; } total *= ng.first; }
                    if (total > 64) small = false;
                }
                if (small) {
                    have_sols = true;
                    sols.push_back(witness);
                    for (const auto& ng : ngen) {
                        std::vector<std::vector<u64>> next;
                        for (const auto& base : sols) {
                            for (u64 t = 0; t < ng.first; ++t) {
                                std::vector<u64> x = base;
                                for (size_t j = 0; j < x.size(); ++j) x[j] = (x[j] + t * ng.second[j]) & c_mask(cw);
                                next.push_back(x);
                            }
                        }
                        sols.swap(next);
                    }
                }
            }
            // facts JSON
            trace << ",\"facts\":[";
            bool firstf = true;
            for (const auto& kv : vars) {
                const std::string& vn = kv.first; const CVar& cv = kv.second; int vw = cv.width; u64 vm = c_mask(vw);
                bool known = false; bool has_val = false; u64 value = 0; std::vector<u64> fiber;
                if (constraints.empty()) {
                    if (cv.val.co.empty()) { known = true; has_val = true; value = cv.val.c & vm; }
                } else if (!consistent) {
                    known = false;
                } else if (have_sols) {
                    for (const auto& sol : sols) {
                        u64 val = cv.val.c & vm;
                        for (const auto& co : cv.val.co) {
                            size_t idx = 0; while (idx < unknowns.size() && unknowns[idx] != co.first) ++idx;
                            u64 ux = idx < unknowns.size() ? sol[idx] : 0ULL;
                            val = (val + co.second * ux) & vm;
                        }
                        fiber.push_back(val);
                    }
                    std::sort(fiber.begin(), fiber.end()); fiber.erase(std::unique(fiber.begin(), fiber.end()), fiber.end());
                    if (fiber.size() == 1) { known = true; has_val = true; value = fiber[0]; }
                } else {
                    // large fiber: stability via kernel generators
                    bool stable = true;
                    for (const auto& ng : ngen) {
                        if (ng.first <= 1) continue;
                        u64 delta = 0;
                        for (const auto& co : cv.val.co) {
                            size_t idx = 0; while (idx < unknowns.size() && unknowns[idx] != co.first) ++idx;
                            if (idx < unknowns.size()) delta = (delta + co.second * ng.second[idx]) & vm;
                        }
                        if (delta != 0) { stable = false; break; }
                    }
                    if (stable) {
                        u64 val = cv.val.c & vm;
                        for (const auto& co : cv.val.co) {
                            size_t idx = 0; while (idx < unknowns.size() && unknowns[idx] != co.first) ++idx;
                            if (idx < unknowns.size()) val = (val + co.second * witness[idx]) & vm;
                        }
                        known = true; has_val = true; value = val;
                    }
                }
                if (!firstf) { trace << ","; } firstf = false;
                trace << "{\"var\":\"" << vn << "\",\"width\":" << vw << ",\"affine\":\"" << c_aff_str(cv.val) << "\",\"known\":" << (known ? "true" : "false");
                if (has_val) trace << ",\"value\":\"" << value << "\"";
                else trace << ",\"value\":null";
                if (have_sols && !fiber.empty()) {
                    trace << ",\"fiber_values\":["; for (size_t i = 0; i < fiber.size(); ++i) { if (i) { trace << ","; } trace << "\"" << fiber[i] << "\""; } trace << "]";
                    u64 bits = 0;
                    for (int b = 0; b < vw; ++b) {
                        bool same = true; unsigned b0 = (unsigned)((fiber[0] >> b) & 1ULL);
                        for (size_t i = 1; i < fiber.size(); ++i) if ((unsigned)((fiber[i] >> b) & 1ULL) != b0) { same = false; break; }
                        if (same) bits |= (1ULL << b);
                    }
                    trace << ",\"known_bits_mask\":\"" << bits << "\"";
                } else trace << ",\"fiber_values\":null";
                trace << "}";
            }
            trace << "]";
            if (constraints.empty()) trace << ",\"status\":\"NO_CONSTRAINTS\"";
            else {
                trace << ",\"status\":\"" << (consistent ? "CONSTRAINTS_SOLVED" : "CONSTRAINTS_INCONSISTENT") << "\"";
                trace << ",\"native_a0\":{\"called\":true,\"p\":2,\"b\":" << cw << ",\"r\":" << constraints.size() << ",\"c\":" << unknowns.size()
                      << ",\"consistent\":" << (consistent ? "true" : "false") << ",\"count\":\"" << count_s << "\",\"kernelCount\":\"" << kcount_s
                      << "\",\"verified\":" << (cert_ok ? "true" : "false") << ",\"witness\":[";
                for (size_t i = 0; i < witness.size(); ++i) { if (i) { trace << ","; } trace << "\"" << witness[i] << "\""; }
                trace << "],\"kernel_generators\":[";
                for (size_t i = 0; i < ngen.size(); ++i) {
                    if (i) { trace << ","; } trace << "{\"order\":\"" << ngen[i].first << "\",\"vector\":[";
                    for (size_t j = 0; j < ngen[i].second.size(); ++j) { if (j) { trace << ","; } trace << "\"" << ngen[i].second[j] << "\""; }
                    trace << "]}";
                }
                trace << "]}";
            }
            trace << ",\"layer\":null,\"site\":null,\"gate\":null,\"active_rows\":0,\"injection\":false}";
        }
        trace << "]";
        err.clear(); return trace.str();
    } catch (const std::exception& e) {
        err = e.what(); return std::string();
    }
}

bool causal_known_value(const std::string& text, const std::string& var, unsigned long long& value, std::string& err) {
    std::string js = causal_solve_text(text, err);
    if (!err.empty()) return false;
    std::string needle = "\"var\":\"" + var + "\"";
    size_t pos = js.rfind(needle);
    if (pos == std::string::npos) { err = "fact_var_not_found"; return false; }
    size_t ob = js.rfind('{', pos);
    size_t oe = js.find('}', pos);
    if (ob == std::string::npos || oe == std::string::npos) { err = "fact_object_not_found"; return false; }
    std::string obj = js.substr(ob, oe - ob + 1);
    if (obj.find("\"known\":true") == std::string::npos) { err = "fact_not_known"; return false; }
    size_t vp = obj.find("\"value\":\"");
    if (vp == std::string::npos) { err = "fact_value_missing"; return false; }
    size_t v0 = vp + 9, v1 = obj.find('"', v0);
    if (v1 == std::string::npos) { err = "fact_value_malformed"; return false; }
    std::string vs = obj.substr(v0, v1 - v0);
    if (vs.empty()) { err = "fact_value_empty"; return false; }
    for (char ch : vs) if (ch < '0' || ch > '9') { err = "fact_value_nonnumeric"; return false; }
    try { value = std::stoull(vs); } catch (...) { err = "fact_value_overflow"; return false; }
    err.clear();
    return true;
}

bool causal_known_info(const std::string& text, const std::string& var, CausalFactInfo& out, std::string& err) {
    out = CausalFactInfo();
    std::string js = causal_solve_text(text, err);
    if (!err.empty()) return false;
    std::string needle = "\"var\":\"" + var + "\"";
    size_t pos = js.rfind(needle);
    if (pos == std::string::npos) { err = "fact_var_not_found"; return false; }
    size_t ob = js.rfind('{', pos);
    size_t oe = js.find('}', pos);
    if (ob == std::string::npos || oe == std::string::npos) { err = "fact_object_not_found"; return false; }
    std::string obj = js.substr(ob, oe - ob + 1);
    if (obj.find("\"known\":true") == std::string::npos) { err = "fact_not_known"; return false; }
    size_t vp = obj.find("\"value\":\"");
    if (vp == std::string::npos) { err = "fact_value_missing"; return false; }
    size_t v0 = vp + 9, v1 = obj.find('"', v0);
    if (v1 == std::string::npos) { err = "fact_value_malformed"; return false; }
    std::string vs = obj.substr(v0, v1 - v0);
    if (vs.empty()) { err = "fact_value_empty"; return false; }
    for (char ch : vs) if (ch < '0' || ch > '9') { err = "fact_value_nonnumeric"; return false; }
    try { out.value = std::stoull(vs); } catch (...) { err = "fact_value_overflow"; return false; }
    size_t wp = obj.find("\"width\":");
    if (wp != std::string::npos) out.width = std::atoi(obj.c_str() + wp + 8);
    size_t kp = obj.find("\"known_bits_mask\":\"");
    if (kp != std::string::npos) {
        size_t k0 = kp + 19, k1 = obj.find('"', k0);
        if (k1 != std::string::npos && k1 > k0) {
            try { out.known_bits_mask = std::stoull(obj.substr(k0, k1 - k0)); out.has_known_bits_mask = true; } catch (...) {}
        }
    }
    size_t nap = js.rfind("\"native_a0\":{");
    if (nap != std::string::npos) {
        size_t rp = js.find("\"r\":", nap);
        if (rp != std::string::npos && rp < nap + 240) out.n_constraints = std::atoi(js.c_str() + rp + 4);
    }
    err.clear();
    return true;
}

namespace {
struct CausalProofFact {
    uint32_t schema = 0;
    uint32_t key_len = 0;
    uint32_t tokens[8] = {};
    uint64_t value = 0;
    uint64_t mask = 0;
};
struct CausalProofState {
    bool loaded = false;
    uint64_t scope = 0;
    uint32_t width = 0;
    std::vector<CausalProofFact> facts;
};
CausalProofState g_causal_proof;
}

void causal_proof_clear() { g_causal_proof = CausalProofState(); }
bool causal_proof_loaded() { return g_causal_proof.loaded; }

bool causal_proof_load(const std::string& path, std::string& err) {
    causal_proof_clear();
    auto fail = [&](const std::string& msg) { causal_proof_clear(); err = "causal proof-ledger: " + msg + " in " + path; return false; };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    long sz = std::ftell(f);
    if (sz < 56 || sz > (512L << 20)) { std::fclose(f); return fail("bad file size"); }
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("seek failed"); }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return fail("short read"); }
    std::fclose(f);
    if (std::memcmp(buf.data(), "ORBXPROF", 8) != 0) return fail("bad magic");
    const uint8_t* p = buf.data() + 8;
    const uint8_t* end = buf.data() + buf.size();
    auto rd32 = [&](uint32_t& v) -> bool { if (end - p < 4) return false; std::memcpy(&v, p, 4); p += 4; return true; };
    auto rd64 = [&](uint64_t& v) -> bool { if (end - p < 8) return false; std::memcpy(&v, p, 8); p += 8; return true; };
    uint32_t version = 0, header_bytes = 0, width = 0, n_leaves = 0, n_relations = 0, n_facts = 0, res0 = 0, res1 = 0;
    uint64_t scope = 0, payload_hash = 0;
    if (!rd32(version) || !rd32(header_bytes) || !rd32(width) || !rd32(n_leaves) || !rd32(n_relations) ||
        !rd32(n_facts) || !rd32(res0) || !rd32(res1) || !rd64(scope) || !rd64(payload_hash)) return fail("truncated header");
    if (version != 1 || header_bytes != 56 || res0 != 0 || res1 != 0) return fail("bad version/header/reserved");
    if (width < 1 || width > 64 || n_leaves < 1 || n_leaves > 4096 || static_cast<uint64_t>(width) * n_leaves > 64)
        return fail("unsupported leaf layout");
    if (n_relations < 1 || n_relations > 4096 || n_facts < 1 || n_facts > 65536) return fail("bad counts");
    uint64_t fnv = 14695981039346656037ull;
    for (const uint8_t* q = p; q < end; ++q) { fnv ^= *q; fnv *= 1099511628211ull; }
    if (fnv != payload_hash) return fail("payload hash mismatch");
    const uint64_t wmask = (width == 64) ? ~0ull : ((1ull << width) - 1ull);
    std::vector<uint64_t> leaf_known(n_leaves), leaf_val(n_leaves);
    for (uint32_t i = 0; i < n_leaves; ++i) {
        if (!rd64(leaf_known[i]) || !rd64(leaf_val[i])) return fail("truncated leaves");
        if ((leaf_known[i] & ~wmask) || (leaf_val[i] & ~wmask) || (leaf_val[i] & ~leaf_known[i]))
            return fail("invalid leaf known mask/value");
    }
    struct Node { uint32_t kind, a, b; uint64_t imm; };
    struct Relation { std::vector<Node> nodes; };
    std::vector<Relation> rels(n_relations);
    for (uint32_t r = 0; r < n_relations; ++r) {
        uint32_t nn = 0;
        if (!rd32(nn) || nn < 1 || nn > 1024) return fail("bad relation node count");
        rels[r].nodes.resize(nn);
        for (uint32_t j = 0; j < nn; ++j) {
            Node nd{};
            if (!rd32(nd.kind) || !rd32(nd.a) || !rd32(nd.b) || !rd64(nd.imm)) return fail("truncated node");
            if (nd.kind > 7) return fail("unsupported relation node kind");
            if (nd.kind == 2 || nd.kind == 4 || nd.kind == 5 || nd.kind == 6 || nd.kind == 7) {
                if (nd.a >= j) return fail("node child out of order");
            } else if (nd.kind == 3) {
                if (nd.a >= j || nd.b >= j) return fail("binary child out of order");
            } else if (nd.kind == 0) {
                if (nd.a > n_leaves) return fail("input slot out of range");
            } else if (nd.kind == 1) {
                if (nd.imm > wmask) return fail("literal out of width");
            }
            if ((nd.kind == 4 && nd.imm > wmask) || ((nd.kind == 5 || nd.kind == 6 || nd.kind == 7) && (nd.imm >= width)))
                return fail("operator constant out of range");
            rels[r].nodes[j] = nd;
        }
    }
    struct Row { uint64_t mask; uint8_t c; bool unk = false; };
    using Rows = std::vector<Row>;
    uint64_t allowed_mask = 0, packed_vals = 0;
    for (uint32_t i = 0; i < n_leaves; ++i) {
        allowed_mask |= leaf_known[i] << (i * width);
        packed_vals |= leaf_val[i] << (i * width);
    }
    auto parity64 = [](uint64_t x) { x ^= x >> 32; x ^= x >> 16; x ^= x >> 8; x ^= x >> 4; x ^= x >> 2; x ^= x >> 1; return static_cast<uint32_t>(x & 1u); };
    auto eval_rel = [&](uint32_t rid, const Rows& prev, bool has_prev, Rows& out, std::string& why) -> bool {
        const auto& nodes = rels[rid].nodes;
        std::vector<Rows> vals(nodes.size());
        for (size_t j = 0; j < nodes.size(); ++j) {
            const Node& nd = nodes[j];
            Rows cur(width);
            if (nd.kind == 0) {
                if (nd.a == 0) {
                    if (!has_prev) { why = "prev used before first relation"; return false; }
                    cur = prev;
                } else {
                    const uint32_t base = (nd.a - 1) * width;
                    for (uint32_t b = 0; b < width; ++b) cur[b] = Row{1ull << (base + b), 0};
                }
            } else if (nd.kind == 1) {
                for (uint32_t b = 0; b < width; ++b) cur[b] = Row{0, static_cast<uint8_t>((nd.imm >> b) & 1u)};
            } else if (nd.kind == 2) {
                for (uint32_t b = 0; b < width; ++b) { const Row& x = vals[nd.a][b]; cur[b] = Row{x.mask, static_cast<uint8_t>(x.c ^ 1u), x.unk}; }
            } else if (nd.kind == 3) {
                for (uint32_t b = 0; b < width; ++b) { const Row& x = vals[nd.a][b]; const Row& y = vals[nd.b][b]; cur[b] = Row{x.mask ^ y.mask, static_cast<uint8_t>(x.c ^ y.c), x.unk || y.unk}; }
            } else if (nd.kind == 4) {
                for (uint32_t b = 0; b < width; ++b) { const bool keep = ((nd.imm >> b) & 1u) != 0; cur[b] = keep ? vals[nd.a][b] : Row{0, 0, false}; }
            } else if (nd.kind == 5) {
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = (b >= k) ? vals[nd.a][b - k] : Row{0, 0};
            } else if (nd.kind == 6) {
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = (b + k < width) ? vals[nd.a][b + k] : Row{0, 0};
            } else if (nd.kind == 7) {
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = vals[nd.a][(b + width - k) % width];
            } else { why = "bad node"; return false; }
            vals[j] = std::move(cur);
        }
        out = std::move(vals.back());
        return true;
    };
    std::vector<CausalProofFact> facts;
    for (uint32_t fi = 0; fi < n_facts; ++fi) {
        uint32_t n_paths = 0, schema = 0, query_index = 0, key_len = 0, resf = 0;
        uint64_t provenance = 0, claim_mask = 0, claim_value = 0;
        uint32_t toks[8] = {};
        if (!rd32(n_paths) || !rd64(provenance) || !rd32(schema) || !rd32(query_index) || !rd32(key_len) || !rd32(resf))
            return fail("truncated fact");
        for (int k = 0; k < 8; ++k) if (!rd32(toks[k])) return fail("truncated fact key");
        if (!rd64(claim_mask) || !rd64(claim_value)) return fail("truncated fact proof");
        if (resf != 0 || key_len < 1 || key_len > 8 || provenance == 0) return fail("invalid fact header");
        for (int k = static_cast<int>(key_len); k < 8; ++k) if (toks[k] != 0) return fail("non-zero padding token");
        if (n_paths < 1 || n_paths > 64) return fail("bad path count");
        uint64_t rec_mask = 0, rec_value = 0;
        for (uint32_t pi = 0; pi < n_paths; ++pi) {
            uint32_t nr = 0;
            if (!rd32(nr) || nr < 1 || nr > n_relations) return fail("bad path relation count");
            Rows prev; bool has_prev = false;
            for (uint32_t rj = 0; rj < nr; ++rj) {
                uint32_t rid = 0;
                if (!rd32(rid) || rid >= n_relations) return fail("path relation id out of range");
                Rows cur; std::string why;
                if (!eval_rel(rid, prev, has_prev, cur, why)) return fail("relation eval failed: " + why);
                prev = std::move(cur); has_prev = true;
            }
            uint64_t pm = 0, pv = 0;
            for (uint32_t b = 0; b < width; ++b) {
                const Row& row = prev[b];
                if (row.unk || (row.mask & ~allowed_mask) != 0) continue;
                pm |= 1ull << b;
                uint32_t bit = (row.c & 1u) ^ parity64(row.mask & packed_vals);
                if (bit) pv |= 1ull << b;
            }
            const uint64_t overlap = rec_mask & pm;
            if (((rec_value ^ pv) & overlap) != 0) return fail("conflicting proof paths (ambiguous)");
            rec_mask |= pm; rec_value = (rec_value & ~pm) | pv;
        }
        if (claim_mask > wmask || claim_value > wmask || (claim_value & ~claim_mask) != 0) return fail("claimed proof out of range");
        if (rec_mask != claim_mask || rec_value != claim_value) return fail("proof mask/value mismatch");
        CausalProofFact cf; cf.schema = schema; cf.key_len = key_len; cf.value = claim_value; cf.mask = claim_mask;
        for (int k = 0; k < 8; ++k) cf.tokens[k] = toks[k];
        facts.push_back(cf);
    }
    if (p != end) return fail("trailing bytes after facts");
    g_causal_proof.loaded = true; g_causal_proof.scope = scope; g_causal_proof.width = width; g_causal_proof.facts = std::move(facts);
    err.clear();
    return true;
}

bool causal_proof_admit(unsigned long long prompt_fnv, const std::string& var,
                        unsigned long long value, std::string& err) {
    if (!g_causal_proof.loaded) { err = "proof_ledger_not_loaded"; return false; }
    uint32_t fh = 2166136261u;
    for (unsigned char c : var) { fh ^= c; fh *= 16777619u; }
    uint32_t key[3] = { static_cast<uint32_t>(prompt_fnv & 0xffffffffULL),
                        static_cast<uint32_t>((prompt_fnv >> 32) & 0xffffffffULL), fh };
    const uint32_t schema = 0x00CA05A1u;
    for (const auto& f : g_causal_proof.facts) {
        if (f.schema != schema || f.key_len != 3 || f.mask != ~0ull || f.value != value) continue;
        if (std::memcmp(f.tokens, key, sizeof key) == 0) { err.clear(); return true; }
    }
    err = "proof_fact_not_admitted";
    return false;
}

namespace {
struct CausalExpRec {
    uint64_t provenance = 0;
    uint32_t schema = 0, key_len = 0;
    uint32_t tokens[8] = {};
    float confidence = 0.0f, gain = 0.0f;
    uint8_t harm = 0, split = 0, verifier = 0, rflags = 0;
};
struct CausalExpState {
    bool loaded = false;
    uint64_t scope = 0;
    float threshold = 0.0f;
    std::vector<CausalExpRec> recs;
};
CausalExpState g_causal_exp;
}

void causal_exp_clear() { g_causal_exp = CausalExpState(); }
bool causal_exp_loaded() { return g_causal_exp.loaded; }
float causal_exp_threshold() { return g_causal_exp.threshold; }

bool causal_exp_load(const std::string& path, unsigned long long expected_model_hash,
                     unsigned long long expected_ple_hash, unsigned long long expected_tokenizer_hash,
                     std::string& err) {
    causal_exp_clear();
    auto fail = [&](const std::string& msg) { causal_exp_clear(); err = "causal utility-ledger: " + msg + " in " + path; return false; };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    long sz = std::ftell(f);
    if (sz < 100 || sz > (512L << 20)) { std::fclose(f); return fail("bad file size"); }
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("seek failed"); }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return fail("short read"); }
    std::fclose(f);
    if (std::memcmp(buf.data(), "ORBXEXP1", 8) != 0) return fail("bad magic");
    const uint8_t* p = buf.data() + 8;
    const uint8_t* end = buf.data() + buf.size();
    auto rd32 = [&](uint32_t& v) -> bool { if (end - p < 4) return false; std::memcpy(&v, p, 4); p += 4; return true; };
    auto rdf32 = [&](float& v) -> bool { if (end - p < 4) return false; std::memcpy(&v, p, 4); p += 4; return true; };
    auto rd64 = [&](uint64_t& v) -> bool { if (end - p < 8) return false; std::memcpy(&v, p, 8); p += 8; return true; };
    uint32_t version = 0, header_bytes = 0, n_records = 0, flags = 0, res0 = 0, n_sel = 0, res2 = 0;
    float threshold = 0.0f, risk_cap = 0.0f, sel_gain = 0.0f, sel_harm = 0.0f;
    uint64_t scope = 0, mh = 0, ph = 0, th = 0, payload_hash = 0;
    bool ok = rd32(version) && rd32(header_bytes) && rd32(n_records) && rd32(flags) && rd32(res0) &&
              rdf32(threshold) && rdf32(risk_cap) && rdf32(sel_gain) && rdf32(sel_harm) &&
              rd32(n_sel) && rd32(res2) && rd64(scope) && rd64(mh) && rd64(ph) && rd64(th) && rd64(payload_hash);
    if (!ok) return fail("truncated header");
    if (version != 1 || header_bytes != 92 || flags != 0 || res0 != 0 || res2 != 0) return fail("bad version/header/reserved");
    if (scope != 0xCA05A1ULL) return fail("scope mismatch");
    if (expected_model_hash == 0 || expected_ple_hash == 0 || expected_tokenizer_hash == 0)
        return fail("expected identity hashes required (model/PLE/tokenizer)");
    if (mh != expected_model_hash || ph != expected_ple_hash || th != expected_tokenizer_hash)
        return fail("model/PLE/tokenizer identity hash mismatch");
    if (n_records < 1 || n_records > 1000000u) return fail("n_records out of range");
    if (!std::isfinite(threshold) || !std::isfinite(risk_cap) || risk_cap < 0.0f || risk_cap > 1.0f ||
        !std::isfinite(sel_gain) || !std::isfinite(sel_harm)) return fail("bad calibration header values");
    const uint64_t rec_size = 60ull, payload_bytes = rec_size * n_records;
    if (static_cast<uint64_t>(end - p) != payload_bytes) return fail("payload length mismatch");
    uint64_t fnv = 14695981039346656037ull;
    for (const uint8_t* q = p; q < end; ++q) { fnv ^= *q; fnv *= 1099511628211ull; }
    if (fnv != payload_hash) return fail("payload hash mismatch");
    std::vector<CausalExpRec> recs(n_records);
    for (uint32_t i = 0; i < n_records; ++i) {
        CausalExpRec& r = recs[i];
        ok = rd64(r.provenance) && rd32(r.schema) && rd32(r.key_len);
        for (int k = 0; k < 8; ++k) ok = ok && rd32(r.tokens[k]);
        ok = ok && rdf32(r.confidence) && rdf32(r.gain);
        if (!ok || end - p < 4) return fail("truncated record");
        r.harm = *p++; r.split = *p++; r.verifier = *p++; r.rflags = *p++;
        if (r.provenance == 0 || r.key_len < 1 || r.key_len > 8) return fail("invalid record header");
        for (int k = static_cast<int>(r.key_len); k < 8; ++k) if (r.tokens[k] != 0) return fail("non-zero token padding");
        if (!std::isfinite(r.confidence) || !std::isfinite(r.gain) || r.confidence < 0.0f || r.confidence > 1.0f)
            return fail("invalid confidence/gain");
        if (r.harm > 1 || r.split > 2 || r.verifier > 1 || r.rflags != 0) return fail("invalid record enum/flags");
        if (r.verifier != 1) return fail("unverified experience record rejected");
        if (r.split == 2) return fail("test-split/final-test record rejected");
        for (uint32_t j = 0; j < i; ++j) {
            const CausalExpRec& orec = recs[j];
            if (orec.provenance == r.provenance && orec.schema == r.schema && orec.key_len == r.key_len &&
                std::memcmp(orec.tokens, r.tokens, r.key_len * 4) == 0) return fail("duplicate experience record");
        }
    }
    std::vector<float> ths; ths.push_back(0.0f);
    for (const auto& r : recs) if (r.split == 1) ths.push_back(r.confidence);
    std::sort(ths.begin(), ths.end()); ths.erase(std::unique(ths.begin(), ths.end()), ths.end());
    bool have = false; float best_th = 0.0f, best_gain = 0.0f, best_harm = 0.0f; uint32_t best_n = 0;
    for (float thv : ths) {
        double gsum = 0.0; uint32_t cnt = 0, harms = 0;
        for (const auto& r : recs) if (r.split == 1 && r.confidence >= thv) { gsum += r.gain; ++cnt; harms += r.harm; }
        if (cnt == 0) continue;
        const double mg = gsum / cnt, hr = static_cast<double>(harms) / cnt;
        if (mg > 0.0 && hr <= risk_cap) {
            if (!have || thv > best_th + 1e-6f || (std::fabs(thv - best_th) <= 1e-6f && mg > best_gain)) {
                have = true; best_th = thv; best_gain = static_cast<float>(mg); best_n = cnt; best_harm = static_cast<float>(hr);
            }
        }
    }
    if (!have) return fail("no validation-only threshold satisfies risk cap and positive gain");
    if (std::fabs(threshold - best_th) > 1e-5f || std::fabs(sel_gain - best_gain) > 1e-4f ||
        std::fabs(sel_harm - best_harm) > 1e-4f || n_sel != best_n)
        return fail("threshold calibration mismatch against validation-only recomputation");
    g_causal_exp.loaded = true; g_causal_exp.scope = scope; g_causal_exp.threshold = best_th; g_causal_exp.recs = std::move(recs);
    err.clear();
    return true;
}

bool causal_exp_admit(unsigned long long prompt_fnv, const std::string& var,
                      unsigned long long, std::string& err) {
    if (!g_causal_exp.loaded) { err = "utility_ledger_not_loaded"; return false; }
    uint32_t fh = 2166136261u;
    for (unsigned char c : var) { fh ^= c; fh *= 16777619u; }
    uint32_t key[3] = { static_cast<uint32_t>(prompt_fnv & 0xffffffffULL),
                        static_cast<uint32_t>((prompt_fnv >> 32) & 0xffffffffULL), fh };
    const uint32_t schema = 0x00CA05A1u;
    for (const auto& r : g_causal_exp.recs) {
        if (r.schema != schema || r.key_len != 3 || std::memcmp(r.tokens, key, sizeof key) != 0) continue;
        if (r.split != 1) { err = "utility_record_not_validation_split"; return false; }
        if (r.harm != 0) { err = "utility_record_harmful"; return false; }
        if (r.confidence < g_causal_exp.threshold - 1e-6f) { err = "utility_record_below_threshold"; return false; }
        err.clear();
        return true;
    }
    err = "utility_record_not_found";
    return false;
}

}  // namespace q4lite
}  // namespace strata
