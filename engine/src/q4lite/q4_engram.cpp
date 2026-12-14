// src/q4lite/q4_engram.cpp - see q4_engram.hpp
#include "q4_engram.hpp"

#include "strata/kernels/ngram.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::q4lite {

namespace {
constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kFoldSeed = 0x51A7ull;
constexpr uint64_t kMul[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full,
                              0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};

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
void add3(int32_t* raw, int count) {
    int n = count;
    if (n > 4) n = 4;
    for (int i = 0; i < n; ++i) raw[i] = 248044;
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

bool EngramExtension::load(const std::string& path, const std::string& mode_override,
                           float embed_alpha_override, float logit_alpha_override, std::string& err) {
    loaded_ = false;
    table_.clear();
    n_entries_ = table_cap_ = 0;
    path_ = path;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "engram bank: cannot open " + path; return false; }
    char magic[8];
    uint32_t version = 0, mode = 0, n_entries = 0, cap = 0;
    float ea = 0, la = 0;
    bool ok = read_exact(f, magic, 8) && std::memcmp(magic, "ORBXENG1", 8) == 0 &&
              read_u32(f, version) && read_u32(f, mode) && read_f32(f, ea) && read_f32(f, la) &&
              read_u32(f, n_entries) && read_u32(f, cap);
    if (!ok) { std::fclose(f); err = "engram bank: bad header in " + path; return false; }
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
    const int pm = parse_mode(mode_override);
    if (pm == -2) { err = "engram mode must be off|embed|logit|hybrid"; return false; }
    mode_mask_ = static_cast<uint32_t>(pm >= 0 ? pm : static_cast<int>(mode & 3u));
    embed_alpha_ = embed_alpha_override >= 0.0f ? embed_alpha_override : ea;
    logit_alpha_ = logit_alpha_override >= 0.0f ? logit_alpha_override : la;
    n_entries_ = n_entries;
    table_cap_ = cap;
    loaded_ = true;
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
    const size_t nh = static_cast<size_t>(PLE_N_HEADS);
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
