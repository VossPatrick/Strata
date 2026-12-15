// A0 native adelic bridge integrated into strata-q4-lite (q4_adelic.cpp).
// Width-safe arbitrary-precision modular arithmetic for Z/p^b, p<=65521, b<=64,
// matrices up to 16x16. Exact Smith-style elimination with U,V certificates,
// kernel cardinality, particular witness and kernel generators; no hash-only checks.
// Native path: q4_main --adelic-solve FILE; no GPU/model required.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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
