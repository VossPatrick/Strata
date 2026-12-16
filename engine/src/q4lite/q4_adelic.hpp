// A0 native adelic bridge integration (Strata q4-lite native path).
#pragma once
#include <string>
namespace strata { namespace q4lite {
// Solves p b r c / A rows / rhs from text over Z/p^b and returns a verified JSON
// certificate string (or empty string with err set on unsupported input).
std::string adelic_solve_text(const std::string& text, std::string& err);
// M2/A4 native causal visible-prefix affine parser -> in-process A0 certificates.
// Input: visible typed prefix lines (unsigned affine subset, assert equalities).
// Output: JSON array of per-step traces (prefix hash, constraints, A0 cert, facts, abstain).
std::string causal_solve_text(const std::string& text, std::string& err);
// Extract the last known value of a named variable from the causal trace (A0 verified).
bool causal_known_value(const std::string& text, const std::string& var, unsigned long long& value, std::string& err);
// R33: richer verified structural fact info for causal feature extraction.
struct CausalFactInfo {
    unsigned long long value = 0;
    int width = 0;
    int n_constraints = 0;
    unsigned long long known_bits_mask = 0;
    bool has_known_bits_mask = false;
};
bool causal_known_info(const std::string& text, const std::string& var, CausalFactInfo& out, std::string& err);
// R33: ORBXPROOF1 causal admission ledger (native verifier over the affine relation
// subset: leaves, node kinds 0..7, path evaluation, claim mask/value equality,
// payload FNV hash). Facts are keyed by (prompt_fnv64 lo/hi, fnv1a32(var), 0).
void causal_proof_clear();
bool causal_proof_load(const std::string& path, std::string& err);
bool causal_proof_loaded();
bool causal_proof_admit(unsigned long long prompt_fnv, const std::string& var,
                        unsigned long long value, std::string& err);
// R34: ORBXEXP1/CRN-style causal utility gate (standalone verifier; recomputes the
// validation-only threshold under risk cap, rejects test-split/harmful/unverified
// records, requires confidence >= threshold and harm == 0 for admission).
void causal_exp_clear();
bool causal_exp_load(const std::string& path, unsigned long long expected_model_hash,
                     unsigned long long expected_ple_hash, unsigned long long expected_tokenizer_hash,
                     std::string& err);
bool causal_exp_loaded();
bool causal_exp_admit(unsigned long long prompt_fnv, const std::string& var,
                      unsigned long long value, std::string& err);
float causal_exp_threshold();
}}
