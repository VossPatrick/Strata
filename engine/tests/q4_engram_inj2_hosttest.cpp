// ORBXINJ2 host test for the native q4_engram.cpp parser/lookup (CPU reference test).
// Build (w64devkit): g++ -std=c++17 -O2 -I engine/src -I engine/include -I engine/src/q4lite \
//   engine/tests/q4_engram_inj2_hosttest.cpp engine/src/q4lite/q4_engram.cpp -o inj2_hosttest.exe
#include "q4lite/q4_engram.hpp"
#include "strata/kernels/ngram.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::q4lite::EngramExtension;

// Link stubs for the legacy PLE embedding path, which this host test does not exercise.
namespace strata::kernels {
uint64_t PleTable::rows() const { return 0; }
bool PleTable::gather_batch(const uint32_t*, size_t, float*, std::string&) { return false; }
}  // namespace strata::kernels

static int g_fail = 0;
static void check(bool cond, const char* name) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++g_fail;
}
static bool load(EngramExtension& e, const char* path, std::string& err) {
    return e.load_inject(path, err);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: inj2_hosttest DIR\n"); return 2; }
    const std::string dir = argv[1];
    std::string err;

    // 1. valid bank: rank 4, dim 16, key_len 3, 2 entries
    {
        EngramExtension e;
        check(load(e, (dir + "/valid.inj2").c_str(), err), "valid load");
        check(e.inject2_loaded() && !e.inject_loaded(), "valid flags");
        check(e.inject2_rank() == 4 && e.inject2_key_len() == 3, "valid rank/key_len");
        // hist8 last 3 = [1,2,3]? generated test sequence: [10,20,30, 11,21,31, 12,22,32]
        const int32_t hist[8] = {0, 0, 0, 0, 0, 7, 8, 9};
        const int32_t ids[6] = {10, 20, 30, 11, 21, 31};
        std::vector<float> d; std::vector<uint8_t> a;
        check(e.compute_hidden_inject2(hist, ids, 6, 16, d, a), "compute valid");
        // entries keys (10,20,30) and (11,21,31) => hits at i=2 and i=5, misses 4
        check(e.inject2_hits() == 2 && e.inject2_misses() == 4, "valid hit/miss counts");
        check(a[2] == 1 && a[5] == 1 && a[0] == 0 && a[1] == 0 && a[3] == 0 && a[4] == 0, "valid active mask");
        check(e.inject2_active_rows() == 2, "valid active counter");
        // verify formula for position 2: gate*sum coeff*basis
        // expected computed by generator and stored alongside? compare with file expected.txt
        FILE* f = std::fopen((dir + "/valid_expected.f32").c_str(), "rb");
        check(f != nullptr, "expected file present");
        if (f) {
            std::vector<float> exp(6 * 16);
            const size_t n = std::fread(exp.data(), 4, exp.size(), f);
            std::fclose(f);
            bool ok = n == exp.size();
            double maxerr = 0;
            for (size_t i = 0; ok && i < exp.size(); ++i) {
                maxerr = std::max(maxerr, std::fabs(static_cast<double>(exp[i]) - d[i]));
            }
            std::printf("info delta max abs err = %.3g\n", maxerr);
            check(ok && maxerr < 1e-5, "valid delta matches formula");
            // miss rows are exactly +0.0f
            bool zero_ok = true;
            for (size_t i = 0; i < 6; ++i) if (a[i] == 0) for (int q = 0; q < 16; ++q) if (d[i * 16 + q] != 0.0f) zero_ok = false;
            check(zero_ok, "miss rows zero delta");
        }
        // near miss / swapped token: ids ending 12,22,31 => miss; and 31,21,31 swapped
        const int32_t ids2[3] = {11, 21, 32};  // last token differs -> miss
        std::vector<float> d2; std::vector<uint8_t> a2;
        uint64_t h0 = e.inject2_hits(), m0 = e.inject2_misses();
        check(e.compute_hidden_inject2(hist, ids2, 3, 16, d2, a2), "compute near miss");
        check(e.inject2_hits() == h0 && e.inject2_misses() == m0 + 3, "near miss counted as miss");
        check(a2[0] == 0 && a2[1] == 0 && a2[2] == 0, "near miss inactive");
    }

    // 2. forced bucket collision bank (2 entries that share hash bucket + 1 decoy in same bucket absent)
    {
        EngramExtension e;
        check(load(e, (dir + "/collision.inj2").c_str(), err), "collision load");
        std::string txt;
        FILE* f = std::fopen((dir + "/collision_vectors.txt").c_str(), "r");
        int a0, a1, a2, b0, b1, b2, c0, c1, c2;
        const bool have = f && std::fscanf(f, "%d %d %d %d %d %d %d %d %d", &a0, &a1, &a2, &b0, &b1, &b2, &c0, &c1, &c2) == 9;
        if (f) std::fclose(f);
        check(have, "collision vectors present");
        if (have) {
            const int32_t hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            // sequence: A hit, B hit, C miss (same bucket, different raw key)
            const int32_t ids[9] = {a0, a1, a2, b0, b1, b2, c0, c1, c2};
            std::vector<float> d; std::vector<uint8_t> a;
            check(e.compute_hidden_inject2(hist, ids, 9, 16, d, a), "collision compute");
            check(e.inject2_hits() == 2 && e.inject2_misses() == 7, "collision hits/misses");
            check(a[2] == 1 && a[5] == 1 && a[8] == 0, "collision decoy rejected by full key compare");
            // swapped A tokens must not hit
            const int32_t sw[3] = {a1, a0, a2};
            std::vector<float> d2; std::vector<uint8_t> a2v;
            uint64_t h0 = e.inject2_hits();
            check(e.compute_hidden_inject2(hist, sw, 3, 16, d2, a2v), "swapped compute");
            check(e.inject2_hits() == h0 && a2v[2] == 0, "swapped tokens rejected");
        }
    }

    // 3. zero gate / zero coeff: hit counted, no active row (zero parity)
    {
        EngramExtension e;
        check(load(e, (dir + "/zero.inj2").c_str(), err), "zero load");
        const int32_t hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t ids[3] = {10, 20, 30};
        std::vector<float> d; std::vector<uint8_t> a;
        check(e.compute_hidden_inject2(hist, ids, 3, 16, d, a), "zero compute");
        check(e.inject2_hits() == 1 && e.inject2_active_rows() == 0, "zero hit but inactive");
        bool z = true; for (float v : d) if (v != 0.0f) z = false;
        check(z && a[2] == 0, "zero delta and inactive mask");
    }

    // 4. malformed / invalid files must be rejected with error messages
    const char* bad[] = {
        "bad_magic.inj2", "bad_version.inj2", "bad_header_bytes.inj2", "truncated.inj2",
        "trailing.inj2", "bad_payload_hash.inj2", "duplicate.inj2", "nonfinite_coeff.inj2",
        "nonfinite_gate.inj2", "nonfinite_basis.inj2", "bad_dtype.inj2", "bad_slot.inj2",
        "bad_flags.inj2", "not_admitted.inj2", "scope_mismatch.inj2", "bad_known_mask.inj2",
        "negative_token.inj2", "zero_entries.inj2", "reserved_field.inj2",
    };
    for (const char* name : bad) {
        EngramExtension e;
        std::string er;
        bool ok = load(e, (dir + "/" + name).c_str(), er);
        check(!ok && !e.inject2_loaded() && !er.empty(), (std::string("reject ") + name).c_str());
    }

    // 5. ORBXINJ1 still loads unchanged (backward compatibility)
    {
        EngramExtension e;
        std::string er;
        check(load(e, (dir + "/legacy_inj1.inj").c_str(), er), "ORBXINJ1 legacy load");
        check(e.inject_loaded() && !e.inject2_loaded(), "ORBXINJ1 legacy flags");
        const int32_t hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t ids[1] = {5};
        std::vector<float> out;
        check(e.compute_hidden_inject(hist, ids, 1, 16, out) && out.size() == 16, "ORBXINJ1 compute");
    }

    // 6. ORBXADP1 ordinary adapter control
    {
        EngramExtension e;
        std::string er;
        check(e.load_adapter((dir + "/valid.adp1").c_str(), er), "adapter valid load");
        check(e.adapter_loaded() && e.adapter_rank() == 2, "adapter flags/rank");
        std::vector<float> d; std::vector<uint8_t> a;
        check(e.compute_adapter_delta(3, 16, d, a), "adapter compute");
        bool active = a.size() == 3 && a[0] == 1 && a[1] == 1 && a[2] == 1;
        FILE* f = std::fopen((dir + "/adapter_expected.f32").c_str(), "rb");
        std::vector<float> exp(48);
        const size_t n = f ? std::fread(exp.data(), 4, exp.size(), f) : 0;
        if (f) std::fclose(f);
        double maxerr = 0;
        for (size_t i = 0; n == exp.size() && i < exp.size(); ++i) maxerr = std::max(maxerr, std::fabs(static_cast<double>(exp[i]) - static_cast<double>(d[i])));
        check(active && n == exp.size() && maxerr < 1e-6, "adapter delta matches formula for all rows");
        const char* bad[] = {"bad_adapter_version.adp1", "bad_adapter_hash.adp1", "truncated_adapter.adp1"};
        for (const char* name : bad) {
            EngramExtension e2; std::string er2;
            check(!e2.load_adapter((dir + "/" + name).c_str(), er2) && !e2.adapter_loaded() && !er2.empty(),
                  (std::string("reject ") + name).c_str());
        }
    }

    // 7. ORBXPROOF1 native proof-ledger gate for ORBXINJ2
    {
        EngramExtension e; std::string er;
        check(e.load_inject((dir + "/valid.inj2").c_str(), er), "proof gate: valid bank loads");
        check(e.load_proof_ledger((dir + "/valid.proof").c_str(), er), "proof gate: valid ledger verifies/admits");
        check(e.proof_ledger_loaded() && e.proof_fact_count() == 2 && e.proof_admit_count() == 2, "proof gate: counts");
        check(e.proof_ledger_loaded() && e.inject2_loaded() && e.load_proof_ledger((dir + "/valid.proof").c_str(), er), "proof gate: repeat load ok");
        const char* badp[] = {"forged_value.proof", "conflict_paths.proof", "tampered_leaf.proof", "duplicate_fact.proof",
                              "bad_magic.proof", "bad_version.proof", "truncated.proof", "trailing.proof"};
        for (const char* name : badp) {
            EngramExtension e2; std::string er2;
            check(e2.load_inject((dir + "/valid.inj2").c_str(), er2), (std::string("proof gate: bank load for ") + name).c_str());
            bool ok = e2.load_proof_ledger((dir + "/" + name).c_str(), er2);
            check(!ok && !e2.proof_ledger_loaded() && !er2.empty(), (std::string("proof gate: reject ") + name).c_str());
        }
        // ring closure: two agreeing paths through identity relation must be accepted
        {
            EngramExtension ering; std::string ering_err;
            check(ering.load_inject((dir + "/valid.inj2").c_str(), ering_err), "proof gate: ring bank loads");
            check(ering.load_proof_ledger((dir + "/ring_agree.proof").c_str(), ering_err),
                  "proof gate: ring closure agreeing parallel paths accepted");
            check(ering.proof_ledger_loaded() && ering.proof_admit_count() == 2, "proof gate: ring counts");
        }
        // native carry-DP certificates: add/sub with full carry/borrow and partial known mask
        {
            EngramExtension ecarry; std::string ecarry_err;
            check(ecarry.load_inject((dir + "/valid.inj2").c_str(), ecarry_err), "proof gate: carry bank loads");
            check(ecarry.load_proof_ledger((dir + "/carry.proof").c_str(), ecarry_err), "proof gate: carry-DP add/sub certificates accepted");
            check(ecarry.proof_ledger_loaded() && ecarry.proof_fact_count() == 3 && ecarry.proof_admit_count() == 3, "proof gate: carry counts");
        }
        for (const char* cname : {"carry_forged.proof", "carry_unknown_bit.proof"}) {
            EngramExtension ec2; std::string ec2_err;
            check(ec2.load_inject((dir + "/valid.inj2").c_str(), ec2_err), (std::string("proof gate: carry bad-case bank load ") + cname).c_str());
            bool ok = ec2.load_proof_ledger((dir + "/" + cname).c_str(), ec2_err);
            check(!ok && !ec2.proof_ledger_loaded() && !ec2_err.empty(), (std::string("proof gate: reject ") + cname).c_str());
        }
        // valid ledger rejects a bank containing an unadmitted entry or wrong provenance/key
        for (const char* bank : {"valid_extra.inj2", "valid_wrongprov.inj2"}) {
            EngramExtension e3; std::string er3;
            check(e3.load_inject((dir + "/" + bank).c_str(), er3), (std::string("proof gate: load ") + bank).c_str());
            bool ok = e3.load_proof_ledger((dir + "/valid.proof").c_str(), er3);
            check(!ok && !e3.proof_ledger_loaded() && !er3.empty(), (std::string("proof gate: ledger rejects ") + bank).c_str());
        }
        // ledger without ORBXINJ2 bank must fail explicitly
        EngramExtension e4; std::string er4;
        check(!e4.load_proof_ledger((dir + "/valid.proof").c_str(), er4) && !er4.empty(), "proof gate: rejects without ORBXINJ2 bank");
    }

    // 8. Q10 GPU-resident path helpers: parameter export and exact lookup entry ids
    {
        EngramExtension e; std::string er;
        check(e.load_inject((dir + "/valid.inj2").c_str(), er), "gpu path: valid bank loads");
        std::vector<float> basis, scaled; uint32_t rk = 0, dm = 0, ne = 0;
        check(e.inject2_export_params(basis, scaled, rk, dm, ne), "gpu path: export params ok");
        check(rk == 4 && dm == 16 && ne == 2 && basis.size() == 64 && scaled.size() == 8, "gpu path: export shapes");
        check(std::fabs(scaled[0] - 0.05f) < 1e-6f && std::fabs(scaled[4] + 0.15f) < 1e-6f, "gpu path: scaled coeff = gate*coeff");
        const int32_t hist[8] = {0, 0, 0, 0, 0, 7, 8, 9};
        const int32_t ids[6] = {10, 20, 30, 11, 21, 31};
        std::vector<int32_t> eids;
        check(e.compute_hidden_inject2_ids(hist, ids, 6, eids), "gpu path: entry id lookup ok");
        check(eids.size() == 6 && eids[0] == -1 && eids[1] == -1 && eids[2] == 0 && eids[3] == -1 && eids[4] == -1 && eids[5] == 1,
              "gpu path: entry ids match exact hits and misses");
        check(e.inject2_hits() == 2 && e.inject2_misses() == 4 && e.inject2_active_rows() == 2, "gpu path: counters");
        EngramExtension ez; std::string erz;
        check(ez.load_inject((dir + "/zero.inj2").c_str(), erz), "gpu path: zero bank loads");
        const int32_t zids[3] = {10, 20, 30};
        std::vector<int32_t> ze;
        check(ez.compute_hidden_inject2_ids(hist, zids, 3, ze) && ze[2] == -1, "gpu path: zero gate hit yields no active id");
        check(ez.inject2_hits() == 1 && ez.inject2_misses() == 2 && ez.inject2_active_rows() == 0, "gpu path: zero gate counters");
    }

    // 9. Q07 ORBXEXP1 native experience/utility gate
    {
        EngramExtension e; std::string er;
        check(e.load_inject((dir + "/valid.inj2").c_str(), er), "experience gate: bank loads");
        check(e.load_experience_ledger((dir + "/valid.exp").c_str(), er), "experience gate: valid validation-only ledger accepted");
        check(e.experience_loaded() && e.experience_record_count() == 3 && std::fabs(e.experience_threshold() - 0.9f) < 1e-6f,
              "experience gate: counts/threshold recomputed");
        const char* badexp[] = {"bad_threshold.exp", "unverified.exp", "final_test.exp", "bad_identity.exp",
                                "bad_magic.exp", "truncated.exp", "trailing.exp", "lowconf.exp"};
        for (const char* name : badexp) {
            EngramExtension e2; std::string er2;
            check(e2.load_inject((dir + "/valid.inj2").c_str(), er2), (std::string("experience gate: bank load for ") + name).c_str());
            bool ok = e2.load_experience_ledger((dir + "/" + name).c_str(), er2);
            check(!ok && !e2.experience_loaded() && !er2.empty(), (std::string("experience gate: reject ") + name).c_str());
        }
        EngramExtension e3; std::string er3;
        check(!e3.load_experience_ledger((dir + "/valid.exp").c_str(), er3) && !er3.empty(), "experience gate: requires ORBXINJ2 bank");
    }

    std::printf("SUMMARY failures=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
