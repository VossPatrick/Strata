// src/q4lite/q4_engram.hpp - reconstructed ORBIS Engram extension for strata-q4-lite.
//
// This is an opt-in extension of the Qwen4 PLE/Engram memory, NOT a hot-row cache.
// It implements the two integration levels of the reconstructed ORBIS research:
//
//   1. embedding-fold mode (bit 0): at the native PLE gather call site, an
//      additional 4-token context ABCD is folded (key folding) into row indices
//      of the real Qwen4 PLE table; the gathered rows are folded into the PLE
//      embedding before the native PLE key/value/gate/conv block sees it.
//   2. logit-fusion mode (bit 1): at the native head output, the last-4-token
//      context ABCD looks up a folded VMAX-QUAD bank entry (ABCD -> E) and adds
//      a bias to logit[E].  A bank miss (QUAD-MISS) leaves the logits untouched.
//
// With the extension disabled (default) no code path changes.  All formulas
// are NEW reconstructions because the historical VMAX_FALTUNG/vmax_draft/bank
// files are missing; see archive/orbis-ngram/engram-extension/REPORT.md.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels { class PleTable; }
namespace strata::q4lite { struct PleHash; }

namespace strata::q4lite {

class EngramExtension {
public:
    EngramExtension() = default;
    ~EngramExtension() = default;
    EngramExtension(const EngramExtension&) = delete;
    EngramExtension& operator=(const EngramExtension&) = delete;

    // Load a bank in the ORBXENG1 binary layout.  mode_override/alpha overrides
    // (-1 or empty) leave the file header's values in place.
    bool load(const std::string& path, const std::string& mode_override,
              float embed_alpha_override, float logit_alpha_override, std::string& err);

    bool load_inject(const std::string& path, std::string& err);
    bool inject_loaded() const { return inject_loaded_; }
    int inject_dim() const { return inj_dim_; }
    int inject_buckets() const { return inj_buckets_; }
    float inject_gate() const { return inj_gate_; }
    bool compute_hidden_inject(const int32_t hist8[8], const int32_t* ids, int N, int HD,
                               std::vector<float>& out) const;
    bool enabled() const { return (loaded_ && mode_mask_ != 0) || inject_loaded_; }
    bool embed_active() const { return loaded_ && enabled() && (mode_mask_ & 1u) != 0 && embed_alpha_ != 0.0f; }
    bool logit_active() const { return loaded_ && enabled() && (mode_mask_ & 2u) != 0 && logit_alpha_ != 0.0f; }
    const std::string& path() const { return path_; }
    uint32_t entries() const { return n_entries_; }
    uint32_t table_cap() const { return table_cap_; }
    int mode_mask() const { return mode_mask_; }
    float embed_alpha() const { return embed_alpha_; }
    float logit_alpha() const { return logit_alpha_; }

    struct Slot {
        uint64_t key = 0;
        int32_t token = -1;
        float weight = 0.0f;
        uint32_t count = 0;
        uint32_t reserved = 0;
    };
    struct Entry {
        uint64_t key = 0;
        int32_t token = -1;
        uint32_t count = 0;
        float share = 0.0f;
    };

    // Key folding of A B C D and of a schema subset (identical to engram_math.py).
    static uint64_t fold_key4(int32_t a, int32_t b, int32_t c, int32_t d);
    static uint64_t schema_key(const int32_t* vals, int n);
    static uint64_t schema_key_v2(const int32_t* vals, int n);  // ORBXENG4: order-sensitive chain
    static uint64_t splitmix64(uint64_t x);

    // Look up a folded key in the first-wins open-addressed table.
    const Slot* find(uint64_t key) const;

    // Embedding-fold mode: modify ple_host [N * ple_dim] in place using extra
    // rows of the real PLE table selected by the folded 4-token context.
    bool apply_ple(const PleHash& hash, strata::kernels::PleTable& ple,
                   const int32_t hist4[4], const int32_t* ids, int N, int ple_dim,
                   float* ple_host, std::string& err);

    // Logit-fusion mode: modify host logits [n_logits * V] in place for the
    // rows corresponding to the last n_logits tokens of ids[0..N).  If
    // argmax_out is non-null it is recomputed for modified rows.
    bool apply_logits(const int32_t hist8[8], const int32_t* ids, int N, int n_logits,
                      int V, float* logits, int* argmax_out) const;

    void report() const;

private:
    bool loaded_ = false;
    std::string path_;
    uint32_t mode_mask_ = 0;
    float embed_alpha_ = 0.0f;
    float logit_alpha_ = 0.0f;
    uint32_t n_entries_ = 0;
    uint32_t table_cap_ = 0;
    std::vector<Slot> table_;
    // ORBXENG2: 11 top-1 schema banks + raw linear fusion coefficients
    int version_ = 1;
    bool key_v2_ = false;  // ORBXENG4 banks use the order-sensitive schema_key_v2
    // ORBXENG4 hidden-state injection payload (separate ORBXINJ1 parameter file):
    // per relation-bucket vector in R^HD times a scalar gate, added after the PLE block.
    bool inject_loaded_ = false;
    int inj_buckets_ = 0;
    int inj_dim_ = 0;
    float inj_gate_ = 0.0f;
    std::vector<float> inj_vec_;
    int n_features_ = 0;
    int n_schemas_ = 0;
    std::vector<std::vector<Entry>> schemas_;
    std::vector<float> coef_;
    float c0_ = 0.0f;
    uint64_t schema_entries_ = 0;
    bool apply_logits_v2(const int32_t hist8[8], const int32_t* ids, int N, int n_logits,
                         int V, float* logits, int* argmax_out) const;
    // activation / telemetry counters (no hot-row / cache logic)
    mutable uint64_t c_embed_calls_ = 0, c_embed_positions_ = 0, c_embed_rows_ = 0;
    mutable uint64_t c_logit_rows_ = 0, c_logit_hits_ = 0, c_logit_misses_ = 0, c_logit_modified_ = 0;
    mutable uint64_t c_logit_token_oob_ = 0;
    mutable bool reported_ = false;
};

}  // namespace strata::q4lite
