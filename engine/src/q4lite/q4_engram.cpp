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
// ORBXENG2 / ORBXENG3 schema indices are positions in the 8-token context
// window ending at the current input token p (w8[0]=p-7 .. w8[7]=p).
// The target next token E is at p+1, so offset o from target is w8[7+1+o].
constexpr int kSchemaLen11[11] = {4, 2, 3, 2, 3, 2, 2, 2, 2, 3, 2};
constexpr int kSchemaIdx11[11][8] = {
    {4, 5, 6, 7, 0, 0, 0, 0},
    {6, 7, 0, 0, 0, 0, 0, 0},
    {5, 6, 7, 0, 0, 0, 0, 0},
    {5, 6, 0, 0, 0, 0, 0, 0},
    {4, 5, 6, 0, 0, 0, 0, 0},
    {4, 5, 0, 0, 0, 0, 0, 0},
    {4, 6, 0, 0, 0, 0, 0, 0},
    {5, 7, 0, 0, 0, 0, 0, 0},
    {5, 7, 0, 0, 0, 0, 0, 0},  // old SKIP_A_C duplicate in ORBXENG2
    {4, 6, 7, 0, 0, 0, 0, 0},
    {4, 7, 0, 0, 0, 0, 0, 0},
};
constexpr int kSchemaLen15[15] = {4, 2, 3, 2, 3, 2, 2, 2, 3, 3, 2, 5, 6, 7, 8};
constexpr int kSchemaIdx15[15][8] = {
    {4, 5, 6, 7},                  // QUAD_ABCD
    {6, 7, 0, 0, 0, 0, 0, 0},      // CD
    {5, 6, 7, 0, 0, 0, 0, 0},      // BCD
    {5, 6, 0, 0, 0, 0, 0, 0},      // BC
    {4, 5, 6, 0, 0, 0, 0, 0},      // ABC
    {4, 5, 0, 0, 0, 0, 0, 0},      // AB
    {4, 6, 0, 0, 0, 0, 0, 0},      // AC
    {5, 7, 0, 0, 0, 0, 0, 0},      // BD
    {4, 5, 7, 0, 0, 0, 0, 0},      // ABD
    {4, 6, 7, 0, 0, 0, 0, 0},      // ACD
    {4, 7, 0, 0, 0, 0, 0, 0},      // AD
    {3, 4, 5, 6, 7, 0, 0, 0},      // PENTA (5 context tokens)
    {2, 3, 4, 5, 6, 7, 0, 0},      // HEXA (6)
    {1, 2, 3, 4, 5, 6, 7, 0},      // HEPTA (7)
    {0, 1, 2, 3, 4, 5, 6, 7},      // OCTA (8)
};
constexpr uint32_t kFusionTopK = 8192;  // matches the top-K used to build the fusion features

bool read_exact(FILE* f, void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, f) == n;
}
bool read_u32(FILE* f, uint32_t& v) { return read_exact(f, &v, 4); }
bool read_u64(FILE* f, uint64_t& v) { return read_exact(f, &v, 8); }
bool read_f32(FILE* f, float& v) { return read_exact(f, &v, 4); }
bool read_exact_from(const uint8_t*& p, void* dst, size_t n) {
    std::memcpy(dst, p, n);
    p += n;
    return true;
}
int parse_mode(const std::string& s) {
    if (s.empty()) return -1;
    if (s == "off" || s == "0" || s == "none") return 0;
    if (s == "embed" || s == "embedding" || s == "1") return 1;
    if (s == "logit" || s == "2") return 2;
    if (s == "hybrid" || s == "all" || s == "both" || s == "3") return 3;
    return -2;
}
// window8(hist8, ids, p): last up to 8 tokens ending at ids[p], oldest first.
// hist8 holds the last 8 tokens before ids[0], oldest first.
void window8(const int32_t hist8[8], const int32_t* ids, int p, int32_t eos, int32_t out[8]) {
    for (int k = 0; k < 8; ++k) {
        const int idx = p - 7 + k;
        if (idx >= 0) out[k] = ids[idx];
        else {
            const int h = idx + 8;
            out[k] = (h >= 0 && h < 8) ? hist8[h] : eos;
        }
    }
    for (int k = 6; k >= 0; --k) {
        if (out[k] == eos) {
            for (int j = 0; j <= k; ++j) out[j] = eos;
        }
    }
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
        const uint64_t term = static_cast<uint64_t>(static_cast<int64_t>(vals[i])) * kMul[i % 4] + kFoldSeed +
                              static_cast<uint64_t>(i) * kGolden;
        acc ^= splitmix64(term);
    }
    return splitmix64(acc ^ (static_cast<uint64_t>(n) * kGolden));
}

// ORBXENG4 / Phase 4: order-sensitive key chain.  The historical ORBXENG3 formula
// XORs per-position splitmix terms and reuses the four multipliers at i and i+4;
// because kMul[0] == kGolden and XOR commutes, positions can exchange terms
// systematically (e.g. (10,100,200,300,20) and (24,100,200,300,6) collide).
// Here every position has a distinct odd multiplier and terms are chained
// sequentially through splitmix64; verified identical to engram_math.schema_key_v2.
uint64_t EngramExtension::schema_key_v2(const int32_t* vals, int n) {
    static const uint64_t kPosMul[8] = {
        0x23bf392fe8e09f41ull, 0xe31ea437fba23ad3ull, 0xe28b372da70e9933ull, 0xc55a367e72bbe43full,
        0xa7765d1751f79ce3ull, 0x99341b6e58665119ull, 0x1d165ded95d2e05bull, 0xb04dc9588a9826edull,
    };
    const uint64_t kV2Seed = 0x4f42535856320001ull;
    uint64_t acc = splitmix64(kV2Seed ^ (static_cast<uint64_t>(n) * kGolden));
    for (int i = 0; i < n; ++i) {
        const uint64_t term = static_cast<uint64_t>(static_cast<int64_t>(vals[i]) + 1) * kPosMul[i] + kFoldSeed +
                              static_cast<uint64_t>(i + 1) * kGolden;
        acc = splitmix64((acc ^ term) + kPosMul[(i + 3) % 8] + static_cast<uint64_t>(i) * kGolden);
    }
    return splitmix64(acc ^ (static_cast<uint64_t>(n) * kGolden));
}

uint64_t EngramExtension::inj2_hash(uint64_t scope, uint32_t schema, uint32_t key_len, const uint32_t* tokens) {
    uint64_t h = splitmix64(0x4f4258494e4a3201ull ^ (scope * 0x9E3779B97F4A7C15ull) ^
                            (static_cast<uint64_t>(schema) * 0xC2B2AE3D27D4EB4Full));
    for (uint32_t i = 0; i < key_len; ++i) {
        h = splitmix64((h ^ static_cast<uint64_t>(tokens[i])) +
                       static_cast<uint64_t>(i + 1) * 0x9E3779B97F4A7C15ull + 0xC2B2AE3D27D4EB4Full);
    }
    return splitmix64(h ^ (static_cast<uint64_t>(key_len) * 0x165667B19E3779F9ull));
}

bool EngramExtension::load_inject2(const std::string& path, std::string& err) {
    inject2_loaded_ = false;
    inj2_key_len_ = inj2_rank_ = inj2_dim_ = 0;
    inj2_basis_.clear(); inj2_entries_.clear(); inj2_buckets_.clear();
    auto fail = [&](const std::string& msg) { err = "engram inject2: " + msg + " in " + path; return false; };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    char magic[8];
    if (!read_exact(f, magic, 8) || std::memcmp(magic, "ORBXINJ2", 8) != 0) {
        std::fclose(f); return fail("bad magic");
    }
    uint32_t version = 0, header_bytes = 0, key_len = 0, rank = 0, dim = 0, n_entries = 0;
    uint32_t dtype = 0, site_layer = 0, site_slot = 0, flags = 0;
    uint64_t scope = 0, model_hash = 0, ple_hash = 0, tok_hash = 0, payload_hash = 0;
    uint32_t schema = 0, reserved0 = 0;
    bool ok = read_u32(f, version) && read_u32(f, header_bytes) && read_u32(f, key_len) && read_u32(f, rank) &&
              read_u32(f, dim) && read_u32(f, n_entries) && read_u32(f, dtype) && read_u32(f, site_layer) &&
              read_u32(f, site_slot) && read_u32(f, flags) && read_u64(f, scope) && read_u32(f, schema) &&
              read_u32(f, reserved0) && read_u64(f, model_hash) && read_u64(f, ple_hash) && read_u64(f, tok_hash) &&
              read_u64(f, payload_hash);
    if (!ok) { std::fclose(f); return fail("truncated header"); }
    if (version != 2 || header_bytes != 96) { std::fclose(f); return fail("bad version/header size"); }
    if (key_len < 1 || key_len > 8) { std::fclose(f); return fail("key_len must be 1..8"); }
    if (rank < 1 || rank > 64) { std::fclose(f); return fail("rank must be 1..64"); }
    if (dim < 1 || dim > 65536) { std::fclose(f); return fail("dim out of range"); }
    if (n_entries < 1 || n_entries > 1000000u) { std::fclose(f); return fail("n_entries out of range"); }
    if (dtype != 0) { std::fclose(f); return fail("unsupported dtype (only 0=fp32)"); }
    if (site_layer > 255) { std::fclose(f); return fail("site_layer out of range"); }
    if (site_slot != 0) { std::fclose(f); return fail("unsupported site_slot (only 0=post-PLE)"); }
    if (flags != 0 || reserved0 != 0) { std::fclose(f); return fail("non-zero reserved header fields"); }
    const uint64_t per_entry = 36ull + 4ull * key_len + 4ull * rank;
    const uint64_t basis_bytes = 4ull * dim * rank;
    const uint64_t payload_bytes = basis_bytes + per_entry * static_cast<uint64_t>(n_entries);
    if (payload_bytes > (512ull << 20)) { std::fclose(f); return fail("payload exceeds 512 MiB cap"); }
    std::vector<uint8_t> payload(static_cast<size_t>(payload_bytes));
    if (payload_bytes > 0 && std::fread(payload.data(), 1, payload.size(), f) != payload.size()) {
        std::fclose(f); return fail("truncated payload");
    }
    uint8_t extra = 0;
    if (std::fread(&extra, 1, 1, f) != 0) { std::fclose(f); return fail("trailing bytes after payload"); }
    std::fclose(f);
    uint64_t fnv = 14695981039346656037ull;
    for (uint8_t b : payload) { fnv ^= b; fnv *= 1099511628211ull; }
    if (fnv != payload_hash) return fail("payload hash mismatch");
    const uint8_t* p = payload.data();
    inj2_basis_.resize(static_cast<size_t>(rank) * static_cast<size_t>(dim));
    std::memcpy(inj2_basis_.data(), p, static_cast<size_t>(basis_bytes));
    p += basis_bytes;
    for (float v : inj2_basis_) {
        if (!std::isfinite(v)) return fail("non-finite basis value");
    }
    std::vector<Inj2Entry> entries(n_entries);
    for (uint32_t i = 0; i < n_entries; ++i) {
        Inj2Entry e;
        ok = read_exact_from(p, &e.scope, 8) && read_exact_from(p, &e.schema, 4) &&
             read_exact_from(p, &e.flags, 4) && read_exact_from(p, &e.provenance, 8) &&
             read_exact_from(p, &e.gate, 4);
        uint32_t reserved_f = 0;
        ok = ok && read_exact_from(p, &reserved_f, 4) && read_exact_from(p, &e.known_mask, 4);
        for (uint32_t k = 0; k < key_len; ++k) ok = ok && read_exact_from(p, &e.tokens[k], 4);
        e.coeff.resize(rank);
        for (uint32_t r = 0; r < rank; ++r) ok = ok && read_exact_from(p, &e.coeff[r], 4);
        if (!ok) return fail("entry parse overflow");
        if (e.scope != scope || e.schema != schema) return fail("entry scope/schema mismatch");
        if (e.flags != 1u) return fail("entry not admitted (flags != 1)");
        if (reserved_f != 0) return fail("entry reserved field non-zero");
        if (e.known_mask != ((key_len >= 32) ? 0xffffffffu : ((1u << key_len) - 1u))) return fail("entry known_mask not complete");
        if (!std::isfinite(e.gate)) return fail("non-finite entry gate");
        for (uint32_t k = 0; k < key_len; ++k) {
            if (static_cast<int32_t>(e.tokens[k]) < 0) return fail("negative token id");
        }
        for (float c : e.coeff) { if (!std::isfinite(c)) return fail("non-finite coefficient"); }
        e.hash = inj2_hash(scope, schema, key_len, e.tokens);
        entries[i] = std::move(e);
    }
    std::sort(entries.begin(), entries.end(), [&](const Inj2Entry& a, const Inj2Entry& b) {
        for (uint32_t k = 0; k < key_len; ++k) if (a.tokens[k] != b.tokens[k]) return a.tokens[k] < b.tokens[k];
        return false;
    });
    for (size_t i = 1; i < entries.size(); ++i) {
        if (std::memcmp(entries[i - 1].tokens, entries[i].tokens, key_len * sizeof(uint32_t)) == 0)
            return fail("duplicate key conflict");
    }
    uint32_t bucket_count = 64;
    while (bucket_count < 2u * n_entries && bucket_count < (1u << 22)) bucket_count <<= 1;
    inj2_buckets_.assign(bucket_count, {});
    for (size_t i = 0; i < entries.size(); ++i) inj2_buckets_[entries[i].hash & (bucket_count - 1)].push_back(i);
    inj2_entries_ = std::move(entries);
    inj2_key_len_ = key_len; inj2_rank_ = rank; inj2_dim_ = dim;
    inj2_site_layer_ = site_layer; inj2_site_slot_ = site_slot; inj2_dtype_ = dtype;
    inj2_scope_ = scope; inj2_schema_ = schema;
    inj2_model_hash_ = model_hash; inj2_ple_hash_ = ple_hash; inj2_tokenizer_hash_ = tok_hash;
    inj2_payload_hash_ = payload_hash; inj2_bucket_mask_ = bucket_count - 1;
    inj2_hits_ = inj2_misses_ = inj2_active_ = 0;
    inj_dim_ = static_cast<int>(dim);
    inject2_loaded_ = true;
    return true;
}

bool EngramExtension::load_proof_ledger(const std::string& path, std::string& err) {
    proof_ledger_loaded_ = false; proof_admits_.clear(); proof_fact_count_ = proof_admit_count_ = 0;
    auto fail = [&](const std::string& msg) { err = "engram proof-ledger: " + msg + " in " + path; return false; };
    if (!inject2_loaded_) return fail("requires a loaded ORBXINJ2 bank");
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    const long sz = std::ftell(f);
    if (sz < 56 || sz > (512L << 20)) { std::fclose(f); return fail("bad file size"); }
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("seek failed"); }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return fail("short read"); }
    std::fclose(f);
    if (std::memcmp(buf.data(), "ORBXPROF", 8) != 0) return fail("bad magic");
    const uint8_t* p = buf.data() + 8;
    const uint8_t* end = buf.data() + buf.size();
    auto rd32 = [&](uint32_t& v) -> bool {
        if (end - p < 4) return false;
        std::memcpy(&v, p, 4); p += 4; return true;
    };
    auto rd64 = [&](uint64_t& v) -> bool {
        if (end - p < 8) return false;
        std::memcpy(&v, p, 8); p += 8; return true;
    };
    uint32_t version = 0, header_bytes = 0, width = 0, n_leaves = 0, n_relations = 0, n_facts = 0, res0 = 0, res1 = 0;
    uint64_t scope = 0, payload_hash = 0;
    if (!rd32(version) || !rd32(header_bytes) || !rd32(width) || !rd32(n_leaves) || !rd32(n_relations) ||
        !rd32(n_facts) || !rd32(res0) || !rd32(res1) || !rd64(scope) || !rd64(payload_hash)) return fail("truncated header");
    if (version != 1 || header_bytes != 56 || res0 != 0 || res1 != 0) return fail("bad version/header/reserved");
    if (width < 1 || width > 64) return fail("width out of range");
    if (n_leaves < 1 || n_leaves > 4096 || static_cast<uint64_t>(width) * n_leaves > 64)
        return fail("unsupported leaf layout (need width*leaves <= 64)");
    if (n_relations < 1 || n_relations > 4096) return fail("n_relations out of range");
    if (n_facts < 1 || n_facts > 65536) return fail("n_facts out of range");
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
            if (nd.kind != 0 && nd.kind != 1 && nd.kind != 4 && nd.kind != 5 && nd.kind != 6 && nd.kind != 7 && nd.kind != 8 && nd.kind != 9) {
                if (nd.kind != 2 && nd.kind != 3) return fail("unsupported relation node kind");
            }
            if (nd.kind == 2 || nd.kind == 4 || nd.kind == 5 || nd.kind == 6 || nd.kind == 7) {
                if (nd.a >= j) return fail("node child out of order");
            } else if (nd.kind == 3 || nd.kind == 8 || nd.kind == 9) {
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
                const uint32_t slot = nd.a;
                if (slot == 0) {
                    if (!has_prev) { why = "prev used before first relation"; return false; }
                    cur = prev;
                } else {
                    const uint32_t base = (slot - 1) * width;
                    for (uint32_t b = 0; b < width; ++b) cur[b] = Row{1ull << (base + b), 0};
                }
            } else if (nd.kind == 1) {
                for (uint32_t b = 0; b < width; ++b) cur[b] = Row{0, static_cast<uint8_t>((nd.imm >> b) & 1u)};
            } else if (nd.kind == 2) {
                for (uint32_t b = 0; b < width; ++b) {
                    const Row& x = vals[nd.a][b];
                    cur[b] = Row{x.mask, static_cast<uint8_t>(x.c ^ 1u), x.unk};
                }
            } else if (nd.kind == 3) {
                for (uint32_t b = 0; b < width; ++b) {
                    const Row& x = vals[nd.a][b]; const Row& y = vals[nd.b][b];
                    cur[b] = Row{x.mask ^ y.mask, static_cast<uint8_t>(x.c ^ y.c), x.unk || y.unk};
                }
            } else if (nd.kind == 4) {
                for (uint32_t b = 0; b < width; ++b) {
                    const bool keep = ((nd.imm >> b) & 1u) != 0;
                    cur[b] = keep ? vals[nd.a][b] : Row{0, 0, false};
                }
            } else if (nd.kind == 5) {  // shl
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = (b >= k) ? vals[nd.a][b - k] : Row{0, 0};
            } else if (nd.kind == 6) {  // shr
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = (b + k < width) ? vals[nd.a][b + k] : Row{0, 0};
            } else if (nd.kind == 7) {  // rot left
                const uint32_t k = static_cast<uint32_t>(nd.imm);
                for (uint32_t b = 0; b < width; ++b) cur[b] = vals[nd.a][(b + width - k) % width];
            } else if (nd.kind == 8 || nd.kind == 9) {  // carry-DP add (8) / sub (9)
                // Extract known/value bits of both operands from their affine rows (conservative:
                // bits depending on unknown leaf bits are treated as unknown with both 0/1 possible).
                std::vector<int> abits(width, -1), bbits(width, -1);
                for (uint32_t b = 0; b < width; ++b) {
                    const Row& ra = vals[nd.a][b];
                    if (!ra.unk && (ra.mask & ~allowed_mask) == 0) abits[b] = static_cast<int>((ra.c & 1u) ^ parity64(ra.mask & packed_vals));
                    const Row& rb = vals[nd.b][b];
                    if (!rb.unk && (rb.mask & ~allowed_mask) == 0) bbits[b] = static_cast<int>((rb.c & 1u) ^ parity64(rb.mask & packed_vals));
                }
                bool state_possible[2] = {true, false};
                for (uint32_t b = 0; b < width; ++b) {
                    bool out_possible[2] = {false, false};
                    bool next_state[2] = {false, false};
                    for (int st = 0; st < 2; ++st) {
                        if (!state_possible[st]) continue;
                        const int alo = (abits[b] < 0) ? 0 : abits[b], ahi = (abits[b] < 0) ? 1 : abits[b];
                        const int blo = (bbits[b] < 0) ? 0 : bbits[b], bhi = (bbits[b] < 0) ? 1 : bbits[b];
                        for (int av = alo; av <= ahi; ++av) {
                            for (int bv = blo; bv <= bhi; ++bv) {
                                if (nd.kind == 8) {
                                    const int s = av + bv + st;
                                    out_possible[s & 1] = true;
                                    next_state[(s >> 1) & 1] = true;
                                } else {
                                    int d = av - bv - st;
                                    int bo = 0;
                                    if (d < 0) { d += 2; bo = 1; }
                                    out_possible[d & 1] = true;
                                    next_state[bo] = true;
                                }
                            }
                        }
                    }
                    state_possible[0] = next_state[0]; state_possible[1] = next_state[1];
                    if (out_possible[0] && out_possible[1]) {
                        cur[b] = Row{0, 0, true};  // unknown bit: depends on unavailable/unknown information (non-affine)
                    } else {
                        cur[b] = Row{0, static_cast<uint8_t>(out_possible[1] ? 1u : 0u), false};
                    }
                }
            } else { why = "bad node"; return false; }
            vals[j] = std::move(cur);
        }
        out = std::move(vals.back());
        return true;
    };
    std::vector<ProofAdmit> admits;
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
                if (row.unk || (row.mask & ~allowed_mask) != 0) continue;  // depends on unknown leaf bit -> unproven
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
        ProofAdmit ad; ad.scope = scope; ad.provenance = provenance; ad.schema = schema; ad.key_len = key_len;
        for (uint32_t k = 0; k < key_len; ++k) ad.tokens[k] = toks[k];
        for (const auto& old : admits) {
            if (old.scope == ad.scope && old.schema == ad.schema && old.provenance == ad.provenance &&
                old.key_len == ad.key_len && std::memcmp(old.tokens, ad.tokens, ad.key_len * 4) == 0)
                return fail("duplicate admission key");
        }
        admits.push_back(ad);
    }
    if (p != end) return fail("trailing bytes after facts");
    // gate: every ORBXINJ2 entry must match a verified admitted fact on scope/schema/raw key/provenance
    for (const auto& e : inj2_entries_) {
        bool found = false;
        for (const auto& ad : admits) {
            if (ad.scope == e.scope && ad.schema == e.schema && ad.key_len == inj2_key_len_ &&
                ad.provenance == e.provenance && std::memcmp(ad.tokens, e.tokens, inj2_key_len_ * 4) == 0) {
                found = true; break;
            }
        }
        if (!found) return fail("bank entry (scope/schema/raw key/provenance) is not admitted by ledger");
    }
    if (scope != inj2_scope_) return fail("ledger scope does not match bank scope");
    proof_scope_ = scope; proof_fact_count_ = n_facts;
    proof_admit_count_ = static_cast<uint32_t>(admits.size());
    proof_admits_ = std::move(admits);
    proof_ledger_loaded_ = true;
    return true;
}

bool EngramExtension::load_experience_ledger(const std::string& path, std::string& err) {
    experience_loaded_ = false; exp_record_count_ = 0; exp_threshold_ = 0.0f;
    auto fail = [&](const std::string& msg) { err = "engram experience-ledger: " + msg + " in " + path; return false; };
    if (!inject2_loaded_) return fail("requires a loaded ORBXINJ2 bank");
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return fail("seek failed"); }
    const long sz = std::ftell(f);
    if (sz < 92 || sz > (512L << 20)) { std::fclose(f); return fail("bad file size"); }
    if (std::fseek(f, 0, SEEK_SET) != 0) { std::fclose(f); return fail("seek failed"); }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return fail("short read"); }
    std::fclose(f);
    if (std::memcmp(buf.data(), "ORBXEXP1", 8) != 0) return fail("bad magic");
    const uint8_t* p = buf.data() + 8; const uint8_t* end = buf.data() + buf.size();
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
    if (n_records < 1 || n_records > 1000000u) return fail("n_records out of range");
    if (!std::isfinite(threshold) || !std::isfinite(risk_cap) || risk_cap < 0.0f || risk_cap > 1.0f ||
        !std::isfinite(sel_gain) || !std::isfinite(sel_harm)) return fail("bad calibration header values");
    if (scope != inj2_scope_) return fail("scope does not match ORBXINJ2 bank");
    if (mh != inj2_model_hash_ || ph != inj2_ple_hash_ || th != inj2_tokenizer_hash_)
        return fail("model/PLE/tokenizer identity hash mismatch");
    const uint64_t rec_size = 60ull, payload_bytes = rec_size * n_records;
    if (static_cast<uint64_t>(end - p) != payload_bytes) return fail("payload length mismatch");
    uint64_t fnv = 14695981039346656037ull;
    for (const uint8_t* q = p; q < end; ++q) { fnv ^= *q; fnv *= 1099511628211ull; }
    if (fnv != payload_hash) return fail("payload hash mismatch");
    struct Rec { uint64_t provenance; uint32_t schema, key_len; uint32_t tokens[8]; float confidence, gain; uint8_t harm, split, verifier, rflags; };
    std::vector<Rec> recs(n_records);
    for (uint32_t i = 0; i < n_records; ++i) {
        Rec& r = recs[i];
        ok = rd64(r.provenance) && rd32(r.schema) && rd32(r.key_len);
        for (int k = 0; k < 8; ++k) ok = ok && rd32(r.tokens[k]);
        ok = ok && rdf32(r.confidence) && rdf32(r.gain);
        if (!ok || end - p < 4) return fail("truncated record");
        r.harm = *p++; r.split = *p++; r.verifier = *p++; r.rflags = *p++;
        if (r.provenance == 0 || r.key_len < 1 || r.key_len > 8) return fail("invalid record header");
        for (int k = static_cast<int>(r.key_len); k < 8; ++k) if (r.tokens[k] != 0) return fail("non-zero token padding");
        for (uint32_t k = 0; k < r.key_len; ++k) if (static_cast<int32_t>(r.tokens[k]) < 0) return fail("negative token");
        if (!std::isfinite(r.confidence) || !std::isfinite(r.gain) || r.confidence < 0.0f || r.confidence > 1.0f)
            return fail("invalid confidence/gain");
        if (r.harm > 1 || r.split > 2 || r.verifier > 1 || r.rflags != 0) return fail("invalid record enum/flags");
        if (r.verifier != 1) return fail("unverified experience record rejected");
        if (r.split == 2 && (r.rflags & 1u)) return fail("final-test auto-admission forbidden");
        if (r.split == 2) return fail("test-split record in native admission ledger rejected");
        for (uint32_t j = 0; j < i; ++j) {
            const Rec& orec = recs[j];
            if (orec.provenance == r.provenance && orec.schema == r.schema && orec.key_len == r.key_len &&
                std::memcmp(orec.tokens, r.tokens, r.key_len * 4) == 0) return fail("duplicate experience record");
        }
    }
    // Independently recompute the best validation-only threshold under the risk cap.
    std::vector<float> ths; ths.push_back(0.0f);
    for (const auto& r : recs) if (r.split == 1) ths.push_back(r.confidence);
    std::sort(ths.begin(), ths.end()); ths.erase(std::unique(ths.begin(), ths.end()), ths.end());
    bool have = false; float best_th = 0.0f, best_gain = 0.0f; uint32_t best_n = 0; float best_harm = 0.0f;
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
    // Gate every ORBXINJ2 entry: matching verified experience record, confidence >= threshold, harm == 0.
    for (const auto& e : inj2_entries_) {
        const Rec* hit = nullptr;
        for (const auto& r : recs) {
            if (r.provenance == e.provenance && r.schema == e.schema && r.key_len == inj2_key_len_ &&
                std::memcmp(r.tokens, e.tokens, inj2_key_len_ * 4) == 0) { hit = &r; break; }
        }
        if (!hit) return fail("bank entry not present in experience ledger");
        if (hit->split == 2) return fail("test-split entry cannot be admitted");
        if (hit->harm != 0) return fail("harmful experience entry rejected by utility gate");
        if (hit->confidence < best_th - 1e-6f) return fail("entry confidence below calibrated utility threshold");
    }
    exp_record_count_ = n_records; exp_threshold_ = best_th; experience_loaded_ = true;
    return true;
}

bool EngramExtension::compute_hidden_inject2(const int32_t hist8[8], const int32_t* ids, int N, int HD,
                                             std::vector<float>& deltas, std::vector<uint8_t>& active) const {
    if (!inject2_loaded_ || static_cast<uint32_t>(HD) != inj2_dim_ || N <= 0 || !ids) return false;
    deltas.assign(static_cast<size_t>(N) * static_cast<size_t>(HD), 0.0f);
    active.assign(static_cast<size_t>(N), 0);
    uint32_t ctx[8] = {};
    for (uint32_t k = 0; k < inj2_key_len_; ++k) {
        const int32_t v = hist8[8 - inj2_key_len_ + k];
        ctx[k] = static_cast<uint32_t>(v);
    }
    for (int i = 0; i < N; ++i) {
        if (inj2_key_len_ > 1) std::memmove(ctx, ctx + 1, (inj2_key_len_ - 1) * sizeof(uint32_t));
        if (ids[i] < 0) {
            ctx[inj2_key_len_ - 1] = 0xffffffffu;
            ++inj2_misses_;
            continue;
        }
        ctx[inj2_key_len_ - 1] = static_cast<uint32_t>(ids[i]);
        const uint64_t h = inj2_hash(inj2_scope_, static_cast<uint32_t>(inj2_schema_), inj2_key_len_, ctx);
        const Inj2Entry* hit = nullptr;
        for (size_t idx : inj2_buckets_[h & inj2_bucket_mask_]) {
            const Inj2Entry& e = inj2_entries_[idx];
            if (e.hash == h && std::memcmp(e.tokens, ctx, inj2_key_len_ * sizeof(uint32_t)) == 0) {
                hit = &e;
                break;
            }
        }
        if (!hit) { ++inj2_misses_; continue; }
        ++inj2_hits_;
        bool any_c = false;
        for (uint32_t r = 0; r < inj2_rank_; ++r) if (hit->gate * hit->coeff[r] != 0.0f) any_c = true;
        if (!any_c) continue;
        float* dst = deltas.data() + static_cast<size_t>(i) * static_cast<size_t>(HD);
        for (uint32_t r = 0; r < inj2_rank_; ++r) {
            const float c = hit->gate * hit->coeff[r];
            if (c == 0.0f) continue;
            const float* b = inj2_basis_.data() + static_cast<size_t>(r) * static_cast<size_t>(HD);
            for (int d = 0; d < HD; ++d) dst[d] += c * b[d];
        }
        bool nonzero = false;
        for (int d = 0; d < HD; ++d) {
            if (!std::isfinite(dst[d])) return false;
            if (dst[d] != 0.0f) nonzero = true;
        }
        if (nonzero) { active[i] = 1; ++inj2_active_; }
    }
    return true;
}

bool EngramExtension::load_adapter(const std::string& path, std::string& err) {
    adapter_loaded_ = false;
    adp_basis_.clear(); adp_coeff_.clear(); adp_rank_ = adp_dim_ = adp_site_layer_ = adp_dtype_ = 0; adp_gate_ = 0.0f;
    auto fail = [&](const std::string& msg) { err = "engram adapter: " + msg + " in " + path; return false; };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open");
    char magic[8];
    if (!read_exact(f, magic, 8) || std::memcmp(magic, "ORBXADP1", 8) != 0) { std::fclose(f); return fail("bad magic"); }
    uint32_t version = 0, rank = 0, dim = 0, site_layer = 0, dtype = 0, flags = 0, r0 = 0, r1 = 0, rf = 0;
    float gate = 0.0f;
    uint64_t payload_hash = 0;
    bool ok = read_u32(f, version) && read_u32(f, rank) && read_u32(f, dim) && read_u32(f, site_layer) &&
              read_u32(f, dtype) && read_u32(f, flags) && read_u32(f, r0) && read_u32(f, r1) &&
              read_f32(f, gate) && read_u32(f, rf) && read_u64(f, payload_hash);
    if (!ok) { std::fclose(f); return fail("truncated header"); }
    if (version != 1) { std::fclose(f); return fail("bad version"); }
    if (rank < 1 || rank > 64 || dim < 1 || dim > 65536 || site_layer > 255) { std::fclose(f); return fail("field out of range"); }
    if (dtype != 0 || flags != 0 || r0 != 0 || r1 != 0 || rf != 0) { std::fclose(f); return fail("unsupported dtype or non-zero reserved fields"); }
    if (!std::isfinite(gate)) { std::fclose(f); return fail("non-finite gate"); }
    const uint64_t payload_bytes = 4ull * rank * dim + 4ull * rank;
    if (payload_bytes > (512ull << 20)) { std::fclose(f); return fail("payload exceeds 512 MiB cap"); }
    std::vector<uint8_t> payload(static_cast<size_t>(payload_bytes));
    if (std::fread(payload.data(), 1, payload.size(), f) != payload.size()) { std::fclose(f); return fail("truncated payload"); }
    uint8_t extra = 0;
    if (std::fread(&extra, 1, 1, f) != 0) { std::fclose(f); return fail("trailing bytes after payload"); }
    std::fclose(f);
    uint64_t fnv = 14695981039346656037ull;
    for (uint8_t b : payload) { fnv ^= b; fnv *= 1099511628211ull; }
    if (fnv != payload_hash) return fail("payload hash mismatch");
    adp_basis_.resize(static_cast<size_t>(rank) * static_cast<size_t>(dim));
    adp_coeff_.resize(rank);
    std::memcpy(adp_basis_.data(), payload.data(), static_cast<size_t>(4ull * rank * dim));
    std::memcpy(adp_coeff_.data(), payload.data() + 4ull * rank * dim, static_cast<size_t>(4ull * rank));
    for (float v : adp_basis_) if (!std::isfinite(v)) return fail("non-finite basis value");
    for (float v : adp_coeff_) if (!std::isfinite(v)) return fail("non-finite coefficient");
    adp_rank_ = rank; adp_dim_ = dim; adp_site_layer_ = site_layer; adp_dtype_ = dtype; adp_gate_ = gate;
    adapter_loaded_ = true;
    inj_dim_ = static_cast<int>(dim);
    return true;
}

bool EngramExtension::compute_adapter_delta(int N, int HD, std::vector<float>& deltas, std::vector<uint8_t>& active) const {
    if (!adapter_loaded_ || static_cast<uint32_t>(HD) != adp_dim_ || N <= 0) return false;
    std::vector<float> row(static_cast<size_t>(HD), 0.0f);
    bool nonzero = false, any_c = false;
    for (uint32_t r = 0; r < adp_rank_; ++r) {
        const float c = adp_gate_ * adp_coeff_[r];
        if (c != 0.0f) any_c = true;
    }
    if (any_c) {
        for (uint32_t r = 0; r < adp_rank_; ++r) {
            const float c = adp_gate_ * adp_coeff_[r];
            if (c == 0.0f) continue;
            const float* b = adp_basis_.data() + static_cast<size_t>(r) * static_cast<size_t>(HD);
            for (int d = 0; d < HD; ++d) row[d] += c * b[d];
        }
    }
    for (int d = 0; d < HD; ++d) {
        if (!std::isfinite(row[d])) return false;
        if (row[d] != 0.0f) nonzero = true;
    }
    deltas.assign(static_cast<size_t>(N) * static_cast<size_t>(HD), 0.0f);
    active.assign(static_cast<size_t>(N), 0);
    if (!nonzero) return true;
    for (int i = 0; i < N; ++i) {
        std::memcpy(deltas.data() + static_cast<size_t>(i) * static_cast<size_t>(HD), row.data(), static_cast<size_t>(HD) * sizeof(float));
        active[i] = 1;
    }
    return true;
}

bool EngramExtension::compute_hidden_inject2_ids(const int32_t hist8[8], const int32_t* ids, int N,
                                                 std::vector<int32_t>& entry_ids) const {
    if (!inject2_loaded_ || N <= 0 || !ids) return false;
    entry_ids.assign(static_cast<size_t>(N), -1);
    uint32_t ctx[8] = {};
    for (uint32_t k = 0; k < inj2_key_len_; ++k) ctx[k] = static_cast<uint32_t>(hist8[8 - inj2_key_len_ + k]);
    for (int i = 0; i < N; ++i) {
        if (inj2_key_len_ > 1) std::memmove(ctx, ctx + 1, (inj2_key_len_ - 1) * sizeof(uint32_t));
        if (ids[i] < 0) {
            ctx[inj2_key_len_ - 1] = 0xffffffffu;
            ++inj2_misses_;
            continue;
        }
        ctx[inj2_key_len_ - 1] = static_cast<uint32_t>(ids[i]);
        const uint64_t h = inj2_hash(inj2_scope_, static_cast<uint32_t>(inj2_schema_), inj2_key_len_, ctx);
        int32_t found = -1; bool hit_any = false;
        for (size_t idx : inj2_buckets_[h & inj2_bucket_mask_]) {
            const Inj2Entry& e = inj2_entries_[idx];
            if (e.hash == h && std::memcmp(e.tokens, ctx, inj2_key_len_ * sizeof(uint32_t)) == 0) {
                hit_any = true;
                for (uint32_t r = 0; r < inj2_rank_; ++r) if (e.gate * e.coeff[r] != 0.0f) found = static_cast<int32_t>(idx);
                break;
            }
        }
        if (!hit_any) { ++inj2_misses_; continue; }
        ++inj2_hits_;
        if (found < 0) continue;
        entry_ids[static_cast<size_t>(i)] = found;
        ++inj2_active_;
    }
    return true;
}

bool EngramExtension::inject2_export_params(std::vector<float>& basis, std::vector<float>& scaled_coeff,
                                            uint32_t& rank, uint32_t& dim, uint32_t& n_entries) const {
    if (!inject2_loaded_) return false;
    rank = inj2_rank_; dim = inj2_dim_; n_entries = static_cast<uint32_t>(inj2_entries_.size());
    basis = inj2_basis_;
    scaled_coeff.resize(static_cast<size_t>(n_entries) * static_cast<size_t>(rank));
    for (size_t e = 0; e < inj2_entries_.size(); ++e) {
        for (uint32_t r = 0; r < rank; ++r) {
            scaled_coeff[e * rank + r] = inj2_entries_[e].gate * inj2_entries_[e].coeff[r];
        }
    }
    return true;
}

bool EngramExtension::load_inject(const std::string& path, std::string& err) {
    inject_loaded_ = false; inject2_loaded_ = false; inj_buckets_ = 0; inj_dim_ = 0; inj_gate_ = 0.0f; inj_vec_.clear();
    if (path.empty()) return true;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "engram inject: cannot open " + path; return false; }
    char magic[8];
    if (!read_exact(f, magic, 8)) { std::fclose(f); err = "engram inject: short magic in " + path; return false; }
    if (std::memcmp(magic, "ORBXINJ2", 8) == 0) { std::fclose(f); return load_inject2(path, err); }
    if (std::memcmp(magic, "ORBXINJ1", 8) != 0) {
        std::fclose(f); err = "engram inject: bad magic in " + path; return false;
    }
    uint32_t version = 0, buckets = 0, dim = 0;
    float gate = 0.0f;
    if (!read_u32(f, version) || !read_u32(f, buckets) || !read_u32(f, dim) || !read_f32(f, gate) ||
        version != 1 || buckets == 0 || buckets > (1u << 20) || dim == 0 || dim > (1u << 16)) {
        std::fclose(f); err = "engram inject: bad header in " + path; return false;
    }
    inj_vec_.resize(static_cast<size_t>(buckets) * static_cast<size_t>(dim));
    for (size_t i = 0; i < inj_vec_.size(); ++i) {
        if (!read_f32(f, inj_vec_[i])) {
            std::fclose(f); inj_vec_.clear(); err = "engram inject: truncated payload"; return false;
        }
    }
    std::fclose(f);
    inj_buckets_ = static_cast<int>(buckets); inj_dim_ = static_cast<int>(dim); inj_gate_ = gate;
    inject_loaded_ = true;
    return true;
}

bool EngramExtension::compute_hidden_inject(const int32_t hist8[8], const int32_t* ids, int N, int HD,
                                            std::vector<float>& out) const {
    if (!inject_loaded_ || inj_dim_ != HD || N <= 0 || !ids) return false;
    out.resize(static_cast<size_t>(N) * static_cast<size_t>(HD));
    int32_t ctx[8];
    for (int k = 0; k < 8; ++k) ctx[k] = hist8[k];
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < 7; ++k) ctx[k] = ctx[k + 1];
        ctx[7] = ids[i];
        const uint64_t key = schema_key_v2(ctx, 8);
        const int b = static_cast<int>(key % static_cast<uint64_t>(inj_buckets_));
        const float* src = inj_vec_.data() + static_cast<size_t>(b) * static_cast<size_t>(HD);
        float* dst = out.data() + static_cast<size_t>(i) * static_cast<size_t>(HD);
        const float g = inj_gate_;
        for (int d = 0; d < HD; ++d) dst[d] = src[d] * g;
    }
    return true;
}

bool EngramExtension::load(const std::string& path, const std::string& mode_override,
                           float embed_alpha_override, float logit_alpha_override, std::string& err) {
    loaded_ = false;
    version_ = 1;
    key_v2_ = false;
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
    if (!read_exact(f, magic, 8)) { std::fclose(f); err = "engram bank: short magic in " + path; return false; }
    const bool is4 = std::memcmp(magic, "ORBXENG4", 8) == 0;
    const bool is3 = std::memcmp(magic, "ORBXENG3", 8) == 0;
    const bool is2 = std::memcmp(magic, "ORBXENG2", 8) == 0;
    const bool is1 = std::memcmp(magic, "ORBXENG1", 8) == 0;
    if (!is1 && !is2 && !is3 && !is4) { std::fclose(f); err = "engram bank: bad magic in " + path; return false; }
    const bool v2 = is2 || is3 || is4;
    uint32_t version = 0, mode = 0;
    float ea = 0, la = 0;
    if (v2) {
        uint32_t n_features = 0, n_schemas = 0;
        bool ok = read_u32(f, version) && read_u32(f, mode) && read_f32(f, ea) && read_f32(f, la) &&
                  read_u32(f, n_features) && read_f32(f, c0_);
        const uint32_t want_ver = is4 ? 4u : (is3 ? 3u : 2u);
        if (!ok || version != want_ver || (n_features != 65 && n_features != 81)) {
            std::fclose(f); err = "engram bank v2/v3: bad header or unsupported feature count"; return false;
        }
        coef_.resize(n_features);
        n_features_ = static_cast<int>(n_features);
        for (uint32_t i = 0; i < n_features; ++i) {
            if (!read_f32(f, coef_[i])) { std::fclose(f); coef_.clear(); err = "engram bank v2/v3: truncated coefficients"; return false; }
        }
        if (!read_u32(f, n_schemas) || (n_schemas != 11 && n_schemas != 15) || n_features != 21 + 4 * n_schemas) {
            std::fclose(f); coef_.clear(); err = "engram bank v2/v3: expected 11 or 15 schemas"; return false;
        }
        n_schemas_ = static_cast<int>(n_schemas);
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
        version_ = is4 ? 4 : (is3 ? 3 : 2);
        key_v2_ = is4;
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

bool EngramExtension::apply_logits(const int32_t hist8[8], const int32_t* ids, int N, int n_logits,
                                   int V, float* logits, int* argmax_out) const {
    if (!logit_active() || n_logits <= 0 || V <= 0 || !logits) return true;
    if (version_ == 2 || version_ == 3 || version_ == 4) return apply_logits_v2(hist8, ids, N, n_logits, V, logits, argmax_out);
    const int32_t* hist4 = hist8 + 4;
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

bool EngramExtension::apply_logits_v2(const int32_t hist8[8], const int32_t* ids, int N, int n_logits,
                                      int V, float* logits, int* argmax_out) const {
    const int n_schemas = n_schemas_ > 0 ? n_schemas_ : static_cast<int>(schemas_.size());
    const int n_features = n_features_ > 0 ? n_features_ : static_cast<int>(coef_.size());
    if (n_schemas != 11 && n_schemas != 15) return false;
    if (n_features != 21 + 4 * n_schemas || static_cast<int>(coef_.size()) != n_features) return false;
    const int* schema_len = n_schemas == 15 ? kSchemaLen15 : kSchemaLen11;
    const int (*schema_idx)[8] = n_schemas == 15 ? kSchemaIdx15 : kSchemaIdx11;
    struct Cand {
        int32_t token = -1;
        uint32_t max_count = 0, sum_count = 0;
        float sum_share = 0.0f;
        uint8_t n_any = 0;
        bool present[15] = {};
        uint32_t counts[15] = {};
        float shares[15] = {};
    };
    std::vector<float> tmp;
    tmp.reserve(static_cast<size_t>(V));
    const bool need_rank = coef_[2] != 0.0f;
    const bool positive_only = version_ >= 3;
    for (int j = 0; j < n_logits; ++j) {
        const int p = N - n_logits + j;
        if (p < 0 || p >= N) continue;
        int32_t w8[8];
        window8(hist8, ids, p, 248044, w8);
        Cand cands[15];
        int nc = 0;
        for (int s = 0; s < n_schemas; ++s) {
            int32_t vals[8];
            const int len = schema_len[s];
            for (int i = 0; i < len; ++i) vals[i] = w8[schema_idx[s][i]];
            const uint64_t key = key_v2_ ? schema_key_v2(vals, len) : schema_key(vals, len);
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
                if (nc >= 15) continue;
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
        Pending pend[15];
        int n_pending = 0;
        for (int k = 0; k < nc; ++k) {
            const Cand& c = cands[k];
            const int32_t e = c.token;
            if (e < 0 || e >= V) { ++c_logit_token_oob_; continue; }
            if (positive_only && e == top1_id) continue;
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
            double phi[81] = {};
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
            for (int s = 0; s < n_schemas; ++s) {
                if (!c.present[s]) continue;
                const int base = 21 + s * 4;
                phi[base + 0] = 1.0;
                phi[base + 1] = std::log1p(static_cast<double>(c.counts[s]));
                phi[base + 2] = static_cast<double>(c.shares[s]);
                phi[base + 3] = 1.0;
            }
            double bias = static_cast<double>(c0_);
            for (int i = 0; i < n_features; ++i) bias += static_cast<double>(coef_[i]) * phi[i];
            bias *= static_cast<double>(logit_alpha_);
            if (positive_only && bias <= 0.0) continue;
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
    if (reported_) return;
    reported_ = true;
    if (inject2_loaded_) {
        std::fprintf(stderr,
                     "q4lite engram: ORBXINJ2 lookups hits=%llu misses=%llu active_rows=%llu rank=%u key_len=%u site_layer=%u site_slot=%u\n",
                     static_cast<unsigned long long>(inj2_hits_), static_cast<unsigned long long>(inj2_misses_),
                     static_cast<unsigned long long>(inj2_active_), inj2_rank_, inj2_key_len_, inj2_site_layer_,
                     inj2_site_slot_);
    }
    if (!loaded_) return;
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
