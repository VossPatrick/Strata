// src/q4lite/q4_engram.cpp - see q4_engram.hpp
#include "q4_engram.hpp"

#include "strata/kernels/ngram.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace strata::q4lite {

namespace {
constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kFoldSeed = 0x51A7ull;
constexpr uint64_t kMul[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full,
                              0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
// ORBXENG2 schema order must match FEATURE_SCHEMAS in
// archive/orbis-ngram/engram-extension/learn_fusion.py / export_native_bank_v2.py.
constexpr int kSchemaLen[11] = {4, 2, 3, 2, 3, 2, 2, 2, 2, 3, 2};
constexpr int kSchemaIdx[11][4] = {
    {0, 1, 2, 3},  // QUAD_ABCD
    {2, 3, 0, 0},  // CD
    {1, 2, 3, 0},  // BCD
    {1, 2, 0, 0},  // BC
    {0, 1, 2, 0},  // ABC
    {0, 1, 0, 0},  // AB
    {0, 2, 0, 0},  // AC
    {1, 3, 0, 0},  // BD
    {1, 3, 0, 0},  // SKIP_A_C
    {0, 2, 3, 0},  // SKIP_B_D
    {0, 3, 0, 0},  // SKIP_A_D_4
};
constexpr uint32_t kFusionTopK = 8192;  // matches the top-K used to build the fusion features

bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}
bool read_u32(FILE* f, uint32_t& v) { return read_exact(f, &v, 4); }
bool read_u64(FILE* f, uint64_t& v) { return read_exact(f, &v, 8); }
bool read_f32(FILE* f, float& v) { return read_exact(f, &v, 4); }
int parse_mode(const std::string& s) {
    if (s.empty()) return -1;
    if (s == "off" || s == "0" || s == "none") return 0;
    if (s == "embed" || s == "embedding" || s == "1") return 1;
    if (s == "logit" || s == "2") return 2;
    if (s == "hybrid" || s == "all" || s == "both" || s == "3") return 3;
    return -2;
}
// window4(hist4, ids, p): last four tokens ending at ids[p], oldest first.
// hist4 holds the last 4 tokens before ids[0], oldest first.
void window4(const int32_t hist4[4], const int32_t* ids, int p, int32_t eos, int32_t out[4]) {
    for (int k = 0; k < 4; ++k) {
        const int idx = p - 3 + k;
        if (idx >= 0) out[k] = ids[idx];
        else {
            const int h = idx + 4;
            out[k] = (h >= 0 && h < 4) ? hist4[h] : eos;
        }
    }
    // EOS cuts older predecessors (matching the Qwen4 n-gram context rule).
    for (int k = 2; k >= 0; --k) {
        if (out[k] == eos) {
            for (int j = 0; j <= k; ++j) out[j] = eos;
        }
    }
}
}  // namespace

uint64_t EngramExtension::splitmix64(uint64_t x) {
    x += kGolden;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint64_t EngramExtension::fold_key4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const int32_t tok[4] = {a, b, c, d};
    uint64_t acc = 0;
    for (int i = 0; i < 4; ++i) {
        const uint64_t term = static_cast<uint64_t>(static_cast<int64_t>(tok[i])) * kMul[i] + kFoldSeed +
                              static_cast<uint64_t>(i) * kGolden;
        acc ^= splitmix64(term);
    }
    return splitmix64(acc);
}

uint64_t EngramExtension::schema_key(const int32_t* vals, int n) {
    uint64_t acc = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t term = static_cast<uint64_t>(static_cast<int64_t>(vals[i])) * kMul[i] + kFoldSeed +
                              static_cast<uint64_t>(i) * kGolden;
        acc ^= splitmix64(term);
    }
    return splitmix64(acc ^ (static_cast<uint64_t>(n) * kGolden));
}

bool EngramExtension::load(const std::string& path, const std::string& mode_override,
                           float embed_alpha_override, float logit_alpha_override, std::string& err) {
    loaded_ = false;
    version_ = 1;
    table_.clear();
    schemas_.clear();
    coef_.clear();
    schema_entries_ = 0;
    c0_ = 0.0f;
    n_entries_ = table_cap_ = 0;
    path_ = path;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "engram bank: cannot open " + path; return false; }
    char magic[8];
    if (!read_exact(f, magic, 8) || (std::memcmp(magic, "ORBXENG1", 8) != 0 && std::memcmp(magic, "ORBXENG2", 8) != 0)) {
        std::fclose(f); err = "engram bank: bad magic in " + path; return false;
    }
    const bool v2 = std::memcmp(magic, "ORBXENG2", 8) == 0;
    uint32_t version = 0, mode = 0;
    float ea = 0, la = 0;
    if (v2) {
        uint32_t n_features = 0, n_schemas = 0;
        bool ok = read_u32(f, version) && read_u32(f, mode) && read_f32(f, ea) && read_f32(f, la) &&
                  read_u32(f, n_features) && read_f32(f, c0_);
        if (!ok || version != 2 || n_features != 65) {
            std::fclose(f); err = "engram bank v2: bad header or unsupported feature count"; return false;
        }
        coef_.resize(n_features);
        for (uint32_t i = 0; i < n_features; ++i) {
            if (!read_f32(f, coef_[i])) { std::fclose(f); coef_.clear(); err = "engram bank v2: truncated coefficients"; return false; }
        }
        if (!read_u32(f, n_schemas) || n_schemas != 11) {
            std::fclose(f); coef_.clear(); err = "engram bank v2: expected 11 schemas"; return false;
        }
        schemas_.resize(n_schemas);
        for (uint32_t s = 0; s < n_schemas; ++s) {
            uint32_t n = 0;
            if (!read_u32(f, n)) { std::fclose(f); schemas_.clear(); err = "engram bank v2: truncated schema"; return false; }
            std::vector<Entry>& vec = schemas_[s];
            vec.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                Entry e;
                if (!read_u64(f, e.key) || !read_exact(f, &e.token, 4) || !read_u32(f, e.count) || !read_f32(f, e.share)) {
                    std::fclose(f); schemas_.clear(); err = "engram bank v2: truncated entry"; return false;
                }
                if (i > 0 && vec[i - 1].key >= e.key) {
                    std::fclose(f); schemas_.clear(); err = "engram bank v2: schema table is not strictly sorted"; return false;
                }
                vec[i] = e;
            }
            schema_entries_ += n;
        }
        std::fclose(f);
        version_ = 2;
        n_entries_ = static_cast<uint32_t>(std::min<uint64_t>(schema_entries_, 0xffffffffull));
        table_cap_ = 0;
        loaded_ = true;
    } else {
        uint32_t n_entries = 0, cap = 0;
        bool ok = read_u32(f, version) && read_u32(f, mode) && read_f32(f, ea) && read_f32(f, la) &&
                  read_u32(f, n_entries) && read_u32(f, cap);
        if (!ok) { std::fclose(f); err = "engram bank: bad v1 header in " + path; return false; }
        if (version != 1) { std::fclose(f); err = "engram bank: unsupported version " + std::to_string(version); return false; }
        if (cap < 16 || (cap & (cap - 1)) != 0 || cap > (1u << 26) || n_entries > cap) {
            std::fclose(f); err = "engram bank: invalid table capacity"; return false;
        }
        table_.resize(cap);
        for (uint32_t i = 0; i < cap; ++i) {
            Slot s;
            if (!read_u64(f, s.key) || !read_exact(f, &s.token, 4) || !read_f32(f, s.weight) ||
                !read_u32(f, s.count) || !read_u32(f, s.reserved)) {
                std::fclose(f); table_.clear(); err = "engram bank: truncated table"; return false;
            }
            table_[i] = s;
        }
        std::fclose(f);
        version_ = 1;
        n_entries_ = n_entries;
        table_cap_ = cap;
        loaded_ = true;
    }
    const int pm = parse_mode(mode_override);
    if (pm == -2) { loaded_ = false; err = "engram mode must be off|embed|logit|hybrid"; return false; }
    mode_mask_ = static_cast<uint32_t>(pm >= 0 ? pm : static_cast<int>(mode & 3u));
    embed_alpha_ = embed_alpha_override >= 0.0f ? embed_alpha_override : ea;
    logit_alpha_ = logit_alpha_override >= 0.0f ? logit_alpha_override : la;
    reported_ = false;
    c_embed_calls_ = c_embed_positions_ = c_embed_rows_ = 0;
    c_logit_rows_ = c_logit_hits_ = c_logit_misses_ = c_logit_modified_ = c_logit_token_oob_ = 0;
    return true;
}

const EngramExtension::Slot* EngramExtension::find(uint64_t key) const {
    if (table_cap_ == 0 || table_.empty()) return nullptr;
    const uint32_t mask = table_cap_ - 1;
    uint32_t idx = static_cast<uint32_t>(splitmix64(key) & mask);
    for (uint32_t step = 0; step < table_cap_; ++step) {
        const Slot& s = table_[idx];
        if (s.token < 0) return nullptr;
        if (s.key == key) return &s;
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

bool EngramExtension::apply_ple(const PleHash& hash, strata::kernels::PleTable& ple,
                                const int32_t hist4[4], const int32_t* ids, int N, int ple_dim,
                                float* ple_host, std::string& err) {
    if (!embed_active() || N <= 0 || ple_dim <= 0 || !ple_host) return true;
    const size_t nh = static_cast<size_t>(strata::kernels::PLE_N_HEADS);
    if (hash.vocab.size() != nh || hash.offset.size() != nh) {
        err = "engram embed: unexpected PLE head count";
        return false;
    }
    const size_t head_dim = static_cast<size_t>(ple_dim) / nh;
    if (head_dim == 0 || static_cast<size_t>(ple_dim) % nh != 0) {
        err = "engram embed: ple_dim is not a multiple of the 16 PLE heads";
        return false;
    }
    const uint64_t rows = ple.rows();
    std::vector<uint32_t> extra_rows(static_cast<size_t>(N) * nh);
    for (int p = 0; p < N; ++p) {
        int32_t w[4];
        window4(hist4, ids, p, hash.eos, w);
        const uint64_t key = fold_key4(w[0], w[1], w[2], w[3]);
        for (size_t h = 0; h < nh; ++h) {
            uint64_t v = splitmix64(key ^ (kGolden * static_cast<uint64_t>(h + 1)));
            uint64_t row = (v % hash.vocab[h]) + hash.offset[h];
            if (row >= rows) row = 0;  // defensive fallback; never expected for a matching table
            extra_rows[static_cast<size_t>(p) * nh + h] = static_cast<uint32_t>(row);
        }
    }
    std::vector<float> extra_host(static_cast<size_t>(N) * static_cast<size_t>(ple_dim));
    if (!ple.gather_batch(extra_rows.data(), static_cast<size_t>(N), extra_host.data(), err)) {
        err = "engram embed gather: " + err;
        return false;
    }
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(ple_dim);
    for (size_t i = 0; i < total; ++i) ple_host[i] += embed_alpha_ * extra_host[i];
    ++c_embed_calls_;
    c_embed_positions_ += static_cast<uint64_t>(N);
    c_embed_rows_ += static_cast<uint64_t>(extra_rows.size());
    return true;
}

bool EngramExtension::apply_logits(const int32_t hist4[4], const int32_t* ids, int N, int n_logits,
                                   int V, float* logits, int* argmax_out) const {
    if (!logit_active() || n_logits <= 0 || V <= 0 || !logits) return true;
    if (version_ == 2) return apply_logits_v2(hist4, ids, N, n_logits, V, logits, argmax_out);
    for (int j = 0; j < n_logits; ++j) {
        const int p = N - n_logits + j;
        if (p < 0 || p >= N) continue;
        int32_t w[4];
        window4(hist4, ids, p, 248044, w);
        const uint64_t key = fold_key4(w[0], w[1], w[2], w[3]);
        ++c_logit_rows_;
        const Slot* s = find(key);
        if (!s) { ++c_logit_misses_; continue; }
        ++c_logit_hits_;
        if (s->token < 0 || s->token >= V) { ++c_logit_token_oob_; continue; }
        const float bias = logit_alpha_ * s->weight;
        if (bias == 0.0f || !std::isfinite(bias)) continue;
        float* row = logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        row[s->token] += bias;
        ++c_logit_modified_;
        if (argmax_out) {
            int best = 0;
            float bestv = row[0];
            for (int v = 1; v < V; ++v) {
                if (row[v] > bestv) { bestv = row[v]; best = v; }
            }
            argmax_out[j] = best;
        }
    }
    return true;
}

bool EngramExtension::apply_logits_v2(const int32_t hist4[4], const int32_t* ids, int N, int n_logits,
                                      int V, float* logits, int* argmax_out) const {
    if (schemas_.size() != 11 || coef_.size() != 65) return false;
    struct Cand {
        int32_t token = -1;
        uint32_t max_count = 0, sum_count = 0;
        float sum_share = 0.0f;
        uint8_t n_any = 0;
        bool present[11] = {};
        uint32_t counts[11] = {};
        float shares[11] = {};
    };
    std::vector<float> tmp;
    tmp.reserve(static_cast<size_t>(V));
    const bool need_rank = coef_[2] != 0.0f;
    for (int j = 0; j < n_logits; ++j) {
        const int p = N - n_logits + j;
        if (p < 0 || p >= N) continue;
        int32_t w4[4];
        window4(hist4, ids, p, 248044, w4);
        Cand cands[11];
        int nc = 0;
        for (int s = 0; s < 11; ++s) {
            int32_t vals[4];
            const int len = kSchemaLen[s];
            for (int i = 0; i < len; ++i) vals[i] = w4[kSchemaIdx[s][i]];
            const uint64_t key = schema_key(vals, len);
            const std::vector<Entry>& tab = schemas_[s];
            size_t lo = 0, hi = tab.size();
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (tab[mid].key < key) lo = mid + 1;
                else hi = mid;
            }
            if (lo >= tab.size() || tab[lo].key != key) continue;
            const Entry& e = tab[lo];
            int ci = -1;
            for (int k = 0; k < nc; ++k) if (cands[k].token == e.token) { ci = k; break; }
            if (ci < 0) {
                if (nc >= 11) continue;
                ci = nc++;
                cands[ci].token = e.token;
            }
            Cand& c = cands[ci];
            c.present[s] = true;
            c.counts[s] = e.count;
            c.shares[s] = e.share;
            if (e.count > c.max_count) c.max_count = e.count;
            c.sum_count += e.count;
            c.sum_share += e.share;
            ++c.n_any;
        }
        ++c_logit_rows_;
        if (nc == 0) { ++c_logit_misses_; continue; }
        ++c_logit_hits_;
        float* row = logits + static_cast<size_t>(j) * static_cast<size_t>(V);
        int top1_id = 0;
        float top1_logit = row[0];
        for (int v = 1; v < V; ++v) {
            if (row[v] > top1_logit) { top1_logit = row[v]; top1_id = v; }
        }
        float threshold = -1e30f;
        const bool filter_topk = V > static_cast<int>(kFusionTopK);
        if (filter_topk) {
            tmp.assign(row, row + V);
            std::nth_element(tmp.begin(), tmp.begin() + (kFusionTopK - 1), tmp.end(), std::greater<float>());
            threshold = tmp[kFusionTopK - 1];
        }
        struct Pending { int32_t token; float bias; };
        Pending pend[11];
        int n_pending = 0;
        for (int k = 0; k < nc; ++k) {
            const Cand& c = cands[k];
            const int32_t e = c.token;
            if (e < 0 || e >= V) { ++c_logit_token_oob_; continue; }
            const float cand_logit = row[e];
            if (filter_topk && cand_logit < threshold) continue;  // outside the top-K candidate filter used in training
            int rank = 0;
            if (need_rank) {
                rank = 0;
                for (int v = 0; v < V; ++v) {
                    if (row[v] > cand_logit || (row[v] == cand_logit && v < e)) ++rank;
                }
            } else if (e == top1_id) {
                rank = 0;
            }
            double phi[65] = {};
            phi[0] = 1.0;
            phi[1] = 1.0;
            phi[2] = static_cast<double>(rank);
            const double gap = static_cast<double>(top1_logit) - static_cast<double>(cand_logit);
            phi[3] = gap;
            phi[6] = static_cast<double>(c.max_count);
            phi[7] = std::log1p(static_cast<double>(c.max_count));
            phi[8] = static_cast<double>(c.sum_count);
            phi[9] = static_cast<double>(c.sum_share);
            phi[10] = static_cast<double>(c.n_any);
            phi[11] = static_cast<double>(c.n_any);
            phi[17] = gap * phi[7];
            for (int s = 0; s < 11; ++s) {
                if (!c.present[s]) continue;
                const int base = 21 + s * 4;
                phi[base + 0] = 1.0;
                phi[base + 1] = std::log1p(static_cast<double>(c.counts[s]));
                phi[base + 2] = static_cast<double>(c.shares[s]);
                phi[base + 3] = 1.0;
            }
            double bias = static_cast<double>(c0_);
            for (int i = 0; i < 65; ++i) bias += static_cast<double>(coef_[i]) * phi[i];
            bias *= static_cast<double>(logit_alpha_);
            if (bias != 0.0 && std::isfinite(bias)) {
                pend[n_pending].token = e;
                pend[n_pending].bias = static_cast<float>(bias);
                ++n_pending;
            }
        }
        bool modified = false;
        for (int k = 0; k < n_pending; ++k) {
            row[pend[k].token] += pend[k].bias;
            modified = true;
            ++c_logit_modified_;
        }
        if (modified && argmax_out) {
            int best = 0;
            float bestv = row[0];
            for (int v = 1; v < V; ++v) {
                if (row[v] > bestv) { bestv = row[v]; best = v; }
            }
            argmax_out[j] = best;
        }
    }
    return true;
}

void EngramExtension::report() const {
    if (reported_ || !loaded_) return;
    reported_ = true;
    std::fprintf(stderr,
                 "q4lite engram: bank=%s entries=%u cap=%u mode=%d embed_alpha=%g logit_alpha=%g | "
                 "embed calls=%llu positions=%llu rows=%llu | logit rows=%llu hits=%llu misses=%llu modified=%llu oob=%llu\n",
                 path_.c_str(), n_entries_, table_cap_, mode_mask_, static_cast<double>(embed_alpha_),
                 static_cast<double>(logit_alpha_),
                 static_cast<unsigned long long>(c_embed_calls_), static_cast<unsigned long long>(c_embed_positions_),
                 static_cast<unsigned long long>(c_embed_rows_), static_cast<unsigned long long>(c_logit_rows_),
                 static_cast<unsigned long long>(c_logit_hits_), static_cast<unsigned long long>(c_logit_misses_),
                 static_cast<unsigned long long>(c_logit_modified_), static_cast<unsigned long long>(c_logit_token_oob_));
}

}  // namespace strata::q4lite
