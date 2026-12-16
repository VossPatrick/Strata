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

#include <cmath>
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
    bool load_inject2(const std::string& path, std::string& err);
    // ORBXPROOF1 native proof-ledger gate for ORBXINJ2 banks. Verifies affine
    // relation proof certificates over GF(2) (width*leaves <= 64 supported bits),
    // rejects forged/conflicting/ambiguous proofs, and requires every ORBXINJ2 entry
    // (scope, schema, raw key, provenance) to match a verified admitted fact.
    bool load_proof_ledger(const std::string& path, std::string& err);
    bool proof_ledger_loaded() const { return proof_ledger_loaded_; }
    uint32_t proof_fact_count() const { return proof_fact_count_; }
    uint32_t proof_admit_count() const { return proof_admit_count_; }
    // Q07 ORBXEXP1 native experience ledger + validation-only utility gate for ORBXINJ2.
    // Verifies identity hashes, independent receipts, recomputes the best validation-only
    // threshold under the risk cap, rejects final-test auto-admission, and requires every
    // ORBXINJ2 entry to have an admitted experience record with confidence >= threshold.
    bool load_experience_ledger(const std::string& path, std::string& err);
    bool experience_loaded() const { return experience_loaded_; }
    uint32_t experience_record_count() const { return exp_record_count_; }
    float experience_threshold() const { return exp_threshold_; }
    // ORBXADP1: ordinary (key-independent) low-rank additive adapter control,
    // same site/rank/parameter budget as ORBXINJ2 but no key lookup.
    bool load_adapter(const std::string& path, std::string& err);
    bool adapter_loaded() const { return adapter_loaded_; }
    bool compute_adapter_delta(int N, int HD, std::vector<float>& deltas, std::vector<uint8_t>& active) const;
    uint32_t adapter_site_layer() const { return adp_site_layer_; }
    uint32_t adapter_rank() const { return adp_rank_; }
    // R29 causal hook: replace only the adapter coefficient vector (basis/gate fixed)
    bool set_adapter_coeff(const std::vector<float>& coeff, std::string& err) {
        if (!adapter_loaded_) { err = "engram adapter not loaded"; return false; }
        if (coeff.size() != adp_rank_) { err = "engram adapter coeff rank mismatch"; return false; }
        for (float c : coeff) if (!std::isfinite(c)) { err = "engram adapter coeff non-finite"; return false; }
        adp_coeff_ = coeff;
        return true;
    }
    bool inject_loaded() const { return inject_loaded_; }
    bool inject2_loaded() const { return inject2_loaded_; }
    int inject_dim() const { return inj_dim_; }
    int inject_buckets() const { return inj_buckets_; }
    float inject_gate() const { return inj_gate_; }
    bool compute_hidden_inject(const int32_t hist8[8], const int32_t* ids, int N, int HD,
                               std::vector<float>& out) const;
    // ORBXINJ2: verified exact-key lookup (full key compare, never hash-only) and
    // factorized low-rank residual delta[i,d] = gate * sum_r coeff[r] * B[r,d].
    // active[i] is 1 only for exact hits with a non-zero delta; all other rows are
    // left untouched by the engine kernel (byte-exact miss/zero parity).
    bool compute_hidden_inject2(const int32_t hist8[8], const int32_t* ids, int N, int HD,
                                std::vector<float>& deltas, std::vector<uint8_t>& active) const;
    // Q10 GPU-resident low-rank path: exact lookup only returns entry ids per row (-1 = miss/inactive).
    // basis [rank*dim] and scaled_coeff [n_entries*rank] (gate*coeff) are exported once for device upload.
    bool compute_hidden_inject2_ids(const int32_t hist8[8], const int32_t* ids, int N,
                                    std::vector<int32_t>& entry_ids) const;
    bool inject2_export_params(std::vector<float>& basis, std::vector<float>& scaled_coeff,
                               uint32_t& rank, uint32_t& dim, uint32_t& n_entries) const;
    bool inject2_any_active() const { return inject2_loaded_; }
    uint64_t inject2_hits() const { return inj2_hits_; }
    uint64_t inject2_misses() const { return inj2_misses_; }
    uint64_t inject2_active_rows() const { return inj2_active_; }
    uint32_t inject2_site_layer() const { return inj2_site_layer_; }
    uint32_t inject2_site_slot() const { return inj2_site_slot_; }
    uint32_t inject2_rank() const { return inj2_rank_; }
    uint32_t inject2_key_len() const { return inj2_key_len_; }
    bool enabled() const { return (loaded_ && mode_mask_ != 0) || inject_loaded_ || inject2_loaded_ || adapter_loaded_; }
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
    bool inject2_loaded_ = false;
    int inj_buckets_ = 0;
    int inj_dim_ = 0;
    float inj_gate_ = 0.0f;
    std::vector<float> inj_vec_;
    // ORBXINJ2: verified exact-key relation lookup + low-rank factorized residual
    struct Inj2Entry {
        uint64_t scope = 0;
        uint32_t schema = 0;
        uint32_t flags = 0;
        uint64_t provenance = 0;
        float gate = 0.0f;
        uint32_t known_mask = 0;
        uint32_t tokens[8] = {};
        std::vector<float> coeff;
        uint64_t hash = 0;
    };
    uint32_t inj2_key_len_ = 0, inj2_rank_ = 0, inj2_dim_ = 0;
    uint32_t inj2_site_layer_ = 0, inj2_site_slot_ = 0, inj2_dtype_ = 0;
    uint64_t inj2_scope_ = 0, inj2_schema_ = 0;
    uint64_t inj2_model_hash_ = 0, inj2_ple_hash_ = 0, inj2_tokenizer_hash_ = 0, inj2_payload_hash_ = 0;
    uint32_t inj2_bucket_mask_ = 0;
    std::vector<float> inj2_basis_;       // [rank * dim], rank-major
    std::vector<Inj2Entry> inj2_entries_;
    std::vector<std::vector<size_t>> inj2_buckets_;
    static uint64_t inj2_hash(uint64_t scope, uint32_t schema, uint32_t key_len, const uint32_t* tokens);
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
    mutable uint64_t inj2_hits_ = 0, inj2_misses_ = 0, inj2_active_ = 0;
    // ORBXPROOF1 verified admission records
    struct ProofAdmit {
        uint64_t scope = 0;
        uint64_t provenance = 0;
        uint32_t schema = 0;
        uint32_t key_len = 0;
        uint32_t tokens[8] = {};
    };
    bool proof_ledger_loaded_ = false;
    uint64_t proof_scope_ = 0;
    uint32_t proof_fact_count_ = 0, proof_admit_count_ = 0;
    std::vector<ProofAdmit> proof_admits_;
    bool experience_loaded_ = false;
    uint32_t exp_record_count_ = 0;
    float exp_threshold_ = 0.0f;
    // ORBXADP1 ordinary adapter control
    bool adapter_loaded_ = false;
    uint32_t adp_rank_ = 0, adp_dim_ = 0, adp_site_layer_ = 0, adp_dtype_ = 0;
    float adp_gate_ = 0.0f;
    std::vector<float> adp_basis_;  // [rank * dim]
    std::vector<float> adp_coeff_;  // [rank]
    mutable bool reported_ = false;
};

}  // namespace strata::q4lite
