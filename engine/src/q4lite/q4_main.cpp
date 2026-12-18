// src/q4lite/q4_main.cpp - strata-q4-lite: the Qwen4-35B-A3B .strata engine.
//
//   strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf [options] MODE
//
// MODE:
//   --ids 1,2,3 [--gen N]               greedy continuation of the token ids (prints ids)
//   --jobs jobs.jsonl --out DIR         teacher-forced golden run: one {"id","full_ids","cont_offset","rows"} per line; writes DIR/<id>.tf.bin
//                                       (int32 P, int32 K, ids[P,K], logits[P,K], lse[P]), DIR/<id>.R39.f32 (4 x 2048 streams after layer 39, last position)
//                                       and DIR/<id>.gen.json ({"nan": bool})
//   --info                              print the file's tiers / codes and exit
//   --mtp MTP.strata [--spec K] [--mtp-vocab N (draft head over the first N token ids, default 65536, 0 = all)] [--spec-eager]         speculative decoding (K drafts per round, 1..3, default 2) for --ids ... --gen N (greedy: the ids are the plain greedy ones)
//   --prompts FILE --gen N [--mtp ...]  one comma-separated id list per line: plain greedy, then (with --mtp) speculative, compared, with tok/s and the acceptance per step
// Options: --kv fp16|int8|fp8|k8v4|q4_0 (fp16) --max-tokens N (256) --max-ctx N (8192) --device N --top K (256) --capture-dir DIR --version
#include "strata/core/q4_arch_switch.hpp"
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_adelic.hpp"
#include "q4_bw.hpp"
#include "q4_dflash2_bw.hpp"
#include "q4_serve.hpp"
#include "q4_tier.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"
#include "q4_batch.hpp"
#include "q4_serve_batch.hpp"
#include "q4_elastic.hpp"
#include "strata/core/vmm.hpp"
#include "q4_kv_elastic.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "q4_mtp_reserve.hpp"
#include "q4_rdna23.hpp"
#include "q4_moe_cpu_rdna23.hpp"
#include "q4_specmoeoff.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "q4_halo.hpp"

#include <cmath>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifndef Q4LITE_VERSION
#define Q4LITE_VERSION "dev"
#endif

using namespace strata::q4lite;

namespace {
struct Opts {
    std::string model, ple, ids_csv, ids_file, jobs, out, capture_dir, mtp, prompts, mtp_capture_dir, mtp_logits_dir, mtp_autorollout_dir, soft_feedback_dir, mtp_score_dir, mtp_prehead_dir;
int mtp_autorollout_steps = 0;
std::string navigate_gamma_file, navigate_goal = "sum", navigate_out;   // ORBIS-JEPA R51 supplement: causal G_gamma_sum -> pre-head NAVIGATE intervention
int navigate_gen = 32;
float navigate_lambda = 0.5f;
float navigate_energy_min = -1e30f, navigate_energy_max = 1e30f;   // apply candidate correction only if energy in [min,max]; else abstain/raw A0 token
std::string navigate_path_file, navigate_path_out, navigate_path_mode = "min_energy";   // ORBIS-JEPA R53: multi-branch latent-core probe with snapshot/rollback
bool navigate_pass1 = false;   // ORBIS-JEPA R77: run navigate branches with latent-core pass 1 active (pass-1 snapshot/rollback)
float navigate_path_alpha_low = 0.25f, navigate_path_alpha_high = 1.0f;
std::string guarded_file, guarded_out, guarded_mode = "higher";   // ORBIS-JEPA R57: fulfilled multi-token snapshot/restore guarded early-prefix mode
int guarded_gen = 512, guarded_prefix = 256;
int soft_steps = 0, soft_topk = 8;
bool soft_steps_set = false;   // ORBIS-JEPA R47: --soft-steps 0 is a true zero-step control (do not default to 4)
float soft_temp = 1.0f;
    std::string adelic_solve;        // --adelic-solve FILE: A0 native certificate (no model/GPU)
    std::string causal_solve;        // --causal-solve FILE: native M2/A4 causal visible-prefix trace + A0 certificates
    std::string causal_projection;   // --causal-projection FILE: R29/R33 serve feature->adapter-coeff projection (rank features [mode], then features lines)
    std::string causal_proof;        // --causal-proof-ledger FILE: R33 ORBXPROOF1 admission gate for CAUSAL facts
    std::string causal_utility;      // --causal-utility-ledger FILE: R34 ORBXEXP1/CRN utility gate for CAUSAL facts
    std::string causal_model_hash, causal_ple_hash, causal_tok_hash; // R35 identity binding for utility ledger
    std::string draft_kind, dflash2, draft_vocab, draft_tap, draft_fallback, lookup_sizes;
    float draft_conf = -1.0f;           // --draft-conf F (default 0.35 on sm_120 under STRATA_BW_Q4=1, else 0.0)
    int df2_tree_n = -1;                // --tree 0|1 or window width (-1 = auto 16 when bw::tree16_on else 8)
    int suffix_draft = 4;               // --suffix-draft N
    int draft_cap = 16;                 // --draft-cap N
    bool draft_cap_set = false, spec_set = false;
    float temp = 0.0f, top_p = 1.0f; int top_k = 64; uint64_t seed = 0; int mtp_screen = -1;   // -1 = auto when STRATA_Q4_ARCH=1/STRATA_Q4_SCREEN_AUTO=1, 0 = off, 1 = forced on
    int mtp_vocab = 65536;
    int lookup_cons = 0;                // --lookup-cons N: consensus lookup (needs --lookup), a single occurrence needs an N-token match
    float mtp_conf = 0.0f;              // --mtp-conf TAU: windows keep the MTP drafts while the product of the head's top-1 probabilities is >= TAU
    int mtp_tail = 0;                   // --mtp-tail T: drafter refresh of the last T kept rows only
    int lookup = 0, lookup_max_t = 16, num_digit0 = -1;   // --lookup N (suffix lookup min match, 0 = off), --lookup-max-t T, --num-draft DIGIT0 (numeric progression drafter)
    bool lookup_set = false, rdna23_selftest = false, specmoeoff_selftest = false;
    std::string loop_file, loop_coda = "auto";   // the owner's Loop (--loop N --loop-file PATH [--loop-coda auto|universal|compact]); auto: compact on the Compact tier, universal otherwise
    int loop_passes = 0;
    int latent_core_steps = 0, latent_core_start = 12, latent_core_end = 28;   // ORBIS-JEPA R47 frozen same-domain core carry (no LoopAdapter/trained params)
    std::string latent_core_ranges;   // ORBIS-JEPA R48: optional extra-pass ranges like "8-12,20-24" (disjoint, ascending)
std::string intervene_spec;       // ORBIS-JEPA R66 follow-up: TAG:LAYER:MODE:SEED[:PASS] component intervention
    float latent_core_alpha = 1.0f;   // ORBIS-JEPA R49: bounded re-entry x_alpha = x + alpha*(y-x), default 1 = existing carry
    // pictures (q4_vision.hpp): --vision Vision.strata; the weights go to the card at the first picture (a picture that does not fit is read by the CPU encoder)
    std::string vision, vision_device = "auto", encode_image;   // --vision FILE, --vision-device auto|gpu|cpu, --encode-image PICTURE --out FILE (SVE1 record, the reader's own output: the gate against strata-vision)
    long long vision_max_pixels = 0;    // --vision-max-pixels N (the default budget is 1024 picture tokens = 1,048,576 pixels)
    double vision_idle = 0.0;           // --vision-idle S: free the card's copy after S idle seconds (0: keep)
    long long vision_reserve_mib = -1;  // --vision-reserve-mib N: VRAM kept free of experts for the picture reader (-1: its weights + one 1024-token picture)
    bool features = false;              // --features: one line of what this build can do (the Control asks before it passes --vision)
#if defined(STRATA_USE_HIP)
    int gen = 0, max_tokens = 1024, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;   // HIP: 1024-token prompt chunks (R9700 Compact: 4K prefill 4.7 s at 256, 3.6 s at 1024)
#else
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;
#endif
    bool chunk_set = false;   // --chunk / --max-tokens given: the card-size default below does not apply
    bool spec_host = false, spec_eager = false, info = false, version = false, capture = false, nan_check = true, profile = false, qsa_lsa = false;
    // --serve (q4_serve.hpp) and the flags of features that are not built yet (accepted, ignored, noted on stderr)
    bool serve = false;
    bool engram_inject_gpu = false;     // --engram-inject-gpu: device-resident ORBXINJ2 low-rank kernel
    bool engram_inject_graph = false;   // --engram-inject-graph: capture/replay the GPU injection kernel per N
    std::string eos_csv, bench_win;
    int reps = 20;
    std::vector<std::string> ignored;   // "--flag [value]" words that were accepted and ignored
    // the 12 GB fit (q4_tier.hpp)
    double vram_budget_gb = -1.0;       // --vram-budget GB: VRAM for the routed experts (default: what is left on the card minus the reserve)
    double expert_frac = -1.0;          // --expert-frac F: measurement, F of the expert bytes in VRAM
    uint64_t vram_reserve_mb = 640;     // --vram-reserve MB
    bool vram_reserve_set = false;
    int parallel = 1;                   // --parallel N (--batch / --slots): batch slots
    long long prefill_yield_tokens = -1;   // --prefill-yield-tokens N: -1 = not given (STRATA_PREFILL_YIELD_TOKENS decides; unset = off), 0 = off
    bool par_test = false;
    bool mtp_q4_selftest = false;       // --mtp-q4-selftest: the Q4_G64 draft-head GEMV against references (random data, no model)
    int embed_host = -1;                // --embed-host on|off|auto
    std::string expert_order = "strp";  // --expert-order strp|id
    // Q4-ELASTIC (q4_elastic.hpp): experts in a virtual range (the card holds a prefix, the rest is pinned RAM) and KV pools that grow from the coldest experts' chunks
    int elastic = -1;                   // --elastic on|kv|off|auto (default auto: on when the driver has virtual memory; kv: only the KV pools are elastic, chunks from the driver)
    int vram_cap_mib = 0;               // --vram-cap-mib N: tests: an emulated card of N MiB (a ballast holds the rest)
    bool kv_init_set = false;
    int kv_init_cells = 8192;           // --kv-init-cells N: KV cells mapped at start with --elastic
    int ring_slots = 0;                 // --ring-slots N: slots of the SSD tier's pinned ring (default 1024)
    std::string ple_io = "auto";         // --ple-io auto|direct|ram|mmap: the PLE (engram) table. auto: locked in RAM when it fits the RAM left after the experts, else read from the drive; direct: always the drive; ram: always RAM
    std::string engram_bank, engram_inject, engram_adapter, engram_proof_ledger, engram_experience_ledger, engram_mode; // --engram-*
    float engram_embed_alpha = -1.0f, engram_logit_alpha = -1.0f;  // --engram-embed-alpha F --engram-logit-alpha F
    long long test_pin_limit_mib = 0;   // --test-pin-limit-mib N: test hook, a pinned request above N MiB fails (the fail-soft shrink of the RAM tier)
    int usage_swaps = 64;               // --usage-swaps N: swaps per round of the runtime expert usage tracking (0 = off)
    std::string usage_profile = "auto"; // --usage-profile PATH|auto|off: the per-user profile of the experts the runs really used (auto: STRATA_HOME/q4lite-usage/<model file>.bin)
    long long ram_budget_mib = -1;      // --ram-budget-mib N: pinned RAM the expert tier may hold; the coldest experts beyond it are read from the model file (the SSD tier). -1 auto: physical RAM less --ram-reserve-mib (2 GiB); 0: no limit
};

// flags the app / Control pass that this build does not use yet: value = how many arguments follow (Q4-APP's table ENGINE_FILE_FLAGS and the generic server flags)
int ignored_flag_arity(const std::string& a) {
    static const struct { const char* f; int n; } tab[] = {
        {"--loop", 1}, {"--loop-file", 1}, {"--loop-adapter", 1}, {"--loop-passes", 1}, {"--loop-coda", 1}, {"--loop-direct-t1", 0},
        {"--spec-min-p", 1}, {"--conversation-cache-mib", 1}, {"--threads", 1},   // (--ple-io is a real flag since strp; --batch is --parallel's alias)
        {"--draft-mtp-spec", 1}, {"--draft-rule", 1}, {"--draft-mtp-min-p", 1},
        {"--logits-rows", 1}, {"--kv-init", 1}, {"--tail-role-token", 1}, {"--session-save-reclaim", 0}, {"--no-mmap", 0}, {"--ple-ram", 0}};
    for (const auto& t : tab) if (a == t.f) return t.n;
    return -1;
}

// ids separated by commas and / or whitespace
std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || (s[i] >= 9 && s[i] <= 13))) ++i;
        if (i >= s.size()) break;
        char* e = nullptr;
        const long x = std::strtol(s.c_str() + i, &e, 10);
        if (e == s.c_str() + i) break;
        v.push_back(static_cast<int>(x));
        i = static_cast<size_t>(e - s.c_str());
    }
    return v;
}

// The RAM the engine may pin for experts and the PLE table: the physical RAM less what the system keeps.  The owner's rule (12-04) is RAM before the drive: the reserve is 2 GiB, or what the app asks for
// with --ram-reserve-mib (20 % of the RAM when the user picks "leave room for my work"); 0 (no limit) only when the RAM is unknown.
uint64_t g_ram_reserve_mib = 2048;
uint64_t auto_ram_budget(uint64_t phys) {
    if (phys == 0) return 0;
    const uint64_t reserve = g_ram_reserve_mib << 20;
    return phys > reserve + (1ull << 30) ? phys - reserve : (1ull << 30);
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        // ORBIS-JEPA R51 supplement: separate early checks keep the main option chain depth unchanged (MSVC C1061).
        if (a == "--navigate-gamma-file") { o.navigate_gamma_file = next(); continue; }
        if (a == "--navigate-gen") { o.navigate_gen = std::atoi(next()); continue; }
        if (a == "--navigate-lambda") { o.navigate_lambda = static_cast<float>(std::atof(next())); continue; }
        if (a == "--navigate-goal") { o.navigate_goal = next(); continue; }
        if (a == "--navigate-out") { o.navigate_out = next(); continue; }
        if (a == "--navigate-energy-min") { o.navigate_energy_min = static_cast<float>(std::atof(next())); continue; }
        if (a == "--navigate-energy-max") { o.navigate_energy_max = static_cast<float>(std::atof(next())); continue; }
        if (a == "--navigate-path-file") { o.navigate_path_file = next(); continue; }
        if (a == "--navigate-path-out") { o.navigate_path_out = next(); continue; }
        if (a == "--navigate-path-mode") { o.navigate_path_mode = next(); continue; }
        if (a == "--navigate-pass1") { o.navigate_pass1 = true; continue; }
        if (a == "--navigate-path-alpha-low") { o.navigate_path_alpha_low = static_cast<float>(std::atof(next())); continue; }
        if (a == "--navigate-path-alpha-high") { o.navigate_path_alpha_high = static_cast<float>(std::atof(next())); continue; }
        if (a == "--guarded-file") { o.guarded_file = next(); continue; }
        if (a == "--guarded-out") { o.guarded_out = next(); continue; }
        if (a == "--guarded-mode") { o.guarded_mode = next(); continue; }
        if (a == "--guarded-gen") { o.guarded_gen = std::atoi(next()); continue; }
        if (a == "--guarded-prefix") { o.guarded_prefix = std::atoi(next()); continue; }
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--chunk") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-context") o.max_ctx = std::atoi(next());
        else if (a == "--gpu") o.device = std::atoi(next());
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") { o.vram_reserve_mb = static_cast<uint64_t>(std::atoll(next())); o.vram_reserve_set = true; }
        else if (a == "--embed-host") { const std::string v = next(); o.embed_host = v == "on" ? 1 : v == "off" ? 0 : -1; }
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--elastic") { const std::string v = next(); o.elastic = (v == "on" || v == "1") ? 1 : (v == "kv" ? 2 : (v == "off" || v == "0") ? 0 : -1); }
        else if (a == "--vram-cap-mib") o.vram_cap_mib = std::atoi(next());
        else if (a == "--kv-init-cells") { o.kv_init_cells = std::atoi(next()); o.kv_init_set = true; }
        else if (a == "--ram-budget-mib") o.ram_budget_mib = std::atoll(next());
        else if (a == "--ple-io") o.ple_io = next();
        else if (a == "--engram-bank") o.engram_bank = next();
        else if (a == "--engram-inject") o.engram_inject = next();
        else if (a == "--engram-adapter") o.engram_adapter = next();
        else if (a == "--engram-proof-ledger") o.engram_proof_ledger = next();
        else if (a == "--engram-inject-gpu") o.engram_inject_gpu = true;
        else if (a == "--engram-inject-graph") o.engram_inject_graph = true;
        else if (a == "--engram-experience-ledger") o.engram_experience_ledger = next();
        else if (a == "--engram-mode") o.engram_mode = next();
        else if (a == "--engram-embed-alpha") o.engram_embed_alpha = static_cast<float>(std::atof(next()));
        else if (a == "--engram-logit-alpha") o.engram_logit_alpha = static_cast<float>(std::atof(next()));
        else if (a == "--usage-swaps") o.usage_swaps = std::atoi(next());
        else if (a == "--test-pin-limit-mib") o.test_pin_limit_mib = std::atoll(next());
        else if (a == "--usage-profile") o.usage_profile = next();
        else if (a == "--ram-reserve-mib") g_ram_reserve_mib = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next())));
        else if (a == "--ring-slots") o.ring_slots = std::atoi(next());
        else if (a == "--parallel" || a == "--batch" || a == "--slots") o.parallel = std::atoi(next());   // batch slots (continuous batching); 1 = one request at a time
        else if (a == "--prefill-yield-tokens") o.prefill_yield_tokens = std::max<long long>(0, std::atoll(next()));   // --parallel: a prompt pass beside decoding slots reads at most N tokens (prefill_yield.hpp)
        else if (a == "--par-test") o.par_test = true;   // --prompts FILE --gen N --parallel P: the prompts alone, then in batch slots together: per-slot ids compared, aggregate tok/s
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--bench-window") o.bench_win = next();
        else if (a == "--reps") o.reps = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--mtp-capture-dir") o.mtp_capture_dir = next();   // ORBIS-JEPA R41: dump MTP intermediate streams for jobs
        else if (a == "--mtp-logits-dir") o.mtp_logits_dir = next();   // ORBIS-JEPA R42-A: dump target + MTP full-vocab logits for jobs
        else if (a == "--mtp-score-dir") o.mtp_score_dir = next();     // ORBIS-JEPA R44: compact per-row MTP NLL/top-1 scores for selected rows (no full-vocab dump)
        else if (a == "--mtp-prehead-dir") o.mtp_prehead_dir = next(); // ORBIS-JEPA R51: dump MTP pre-head state (D floats after final mixer, before fwht/head)
        else if (a == "--mtp-autorollout-dir") o.mtp_autorollout_dir = next();   // ORBIS-JEPA R42-B/D: autonomous MTP rollout without teacher-forced future tokens
        else if (a == "--mtp-autorollout-steps") o.mtp_autorollout_steps = std::atoi(next());
        else if (a == "--soft-feedback-dir") o.soft_feedback_dir = next();   // ORBIS-JEPA R42-C/R43: fixed untrained soft-token feedback z=E^T p
        else if (a == "--soft-steps") { o.soft_steps = std::atoi(next()); o.soft_steps_set = true; }
        else if (a == "--soft-topk") o.soft_topk = std::atoi(next());
        else if (a == "--soft-temp") o.soft_temp = static_cast<float>(std::atof(next()));
        else if (a == "--draft") o.draft_kind = next();
        else if (a == "--draft-model" || a == "--dflash2") o.dflash2 = next();
        else if (a == "--draft-vocab" || a == "--mtp-draft-vocab") o.draft_vocab = next();
        else if (a == "--draft-fallback") o.draft_fallback = next();
        else if (a == "--draft-tap") o.draft_tap = next();
        else if (a == "--draft-conf") o.draft_conf = static_cast<float>(std::atof(next()));
        else if (a == "--draft-cap" || a == "--mtp-max-t") { o.draft_cap = std::atoi(next()); o.draft_cap_set = true; }
        else if (a == "--tree") { const int v = std::atoi(next()); o.df2_tree_n = (v <= 0) ? 8 : (v == 1 ? 16 : std::min(16, std::max(2, v))); }
        else if (a == "--suffix-draft") o.suffix_draft = std::atoi(next());
        else if (a == "--lookup-sizes") o.lookup_sizes = next();
        else if (a == "--spec") { o.spec = std::atoi(next()); o.spec_set = true; }
        else if (a == "--spec-eager") o.spec_eager = true;
        else if (a == "--spec-host") o.spec_host = true;   // the host-accept (sampling) cycle even for temperature 0: the test of the sampling path
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-tail") o.mtp_tail = std::atoi(next());
        else if (a == "--mtp-conf") o.mtp_conf = static_cast<float>(std::atof(next()));
        else if (a == "--lookup-cons") o.lookup_cons = std::atoi(next());
        else if (a == "--lookup") { o.lookup = std::atoi(next()); o.lookup_set = true; }
        else if (a == "--lookup-max-t") o.lookup_max_t = std::atoi(next());
        else if (a == "--num-draft") o.num_digit0 = std::atoi(next());
        else if (a == "--rdna23-selftest") o.rdna23_selftest = true;
        else if (a == "--specmoeoff-selftest") o.specmoeoff_selftest = true;
        else if (a == "--mtp-screen") o.mtp_screen = 1;
        else if (a == "--no-mtp-screen") o.mtp_screen = 0;
        else if (a == "--temp") o.temp = static_cast<float>(std::atof(next()));
        else if (a == "--top-p") o.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") o.top_k = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-tokens") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--kv") {   // fp16 | int8 | fp8 | k8v4 | q4_0 | seal4 | seal2
            const std::string v = next();
            if (v == "fp16") o.kv_format = 0; else if (v == "int8") o.kv_format = 1; else if (v == "fp8") o.kv_format = 2; else if (v == "k8v4") o.kv_format = 3; else if (v == "q4_0" || v == "q4") o.kv_format = 4;
            else if (v == "seal4") o.kv_format = 5; else if (v == "seal2") o.kv_format = 6;
            else { std::fprintf(stderr, "--kv must be fp16, int8, fp8, k8v4, q4_0, seal4 or seal2\n"); return false; }
        }
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--qsa-lsa") o.qsa_lsa = true;
        else if (a == "--version") o.version = true;
        else if (a == "--features") o.features = true;
        else if (a == "--mtp-q4-selftest") o.mtp_q4_selftest = true;
        else if (a == "--vision") { const char* v = (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ? next() : ""; o.vision = v; if (o.vision.empty()) o.ignored.push_back("--vision (no file)"); }
        else if (a == "--vision-device") o.vision_device = next();
        else if (a == "--vision-max-pixels") o.vision_max_pixels = std::atoll(next());
        else if (a == "--vision-idle") o.vision_idle = std::atof(next());
        else if (a == "--vision-reserve-mib") o.vision_reserve_mib = std::atoll(next());
        else if (a == "--encode-image") o.encode_image = next();
        else if (a == "--adelic-solve") o.adelic_solve = next();
        else if (a == "--causal-solve") o.causal_solve = next();
        else if (a == "--causal-projection") o.causal_projection = next();
        else if (a == "--causal-proof-ledger") o.causal_proof = next();
        else if (a == "--causal-utility-ledger") o.causal_utility = next();
        else if (a == "--causal-model-hash") o.causal_model_hash = next();
        else if (a == "--causal-ple-hash") o.causal_ple_hash = next();
        else if (a == "--causal-tokenizer-hash") o.causal_tok_hash = next();
        else if (a == "--loop" || a == "--loop-passes") o.loop_passes = std::atoi(next());   // (--loop-passes / --loop-adapter: the names the other engines and the app use)
        else if (a == "--loop-file" || a == "--loop-adapter") o.loop_file = next();
        else if (a == "--loop-coda") o.loop_coda = next();
        else if (a == "--latent-core-steps") o.latent_core_steps = std::atoi(next());   // ORBIS-JEPA R47: total frozen core passes (>=2); no loop file
        else if (a == "--latent-core-start") o.latent_core_start = std::atoi(next());
        else if (a == "--latent-core-end") o.latent_core_end = std::atoi(next());
        else if (a == "--latent-core-ranges") o.latent_core_ranges = next();
        else if (a == "--latent-core-alpha") o.latent_core_alpha = static_cast<float>(std::atof(next()));
        else if (a == "--intervene") o.intervene_spec = next();
        else if (const int ar = ignored_flag_arity(a); ar >= 0) {
            std::string w = a;
            if (ar > 0) { w += " "; w += next(); }
            o.ignored.push_back(w);
        }
        else { std::fprintf(stderr, "strata-q4-lite: unknown option %s\n", a.c_str()); return false; }
    }
    return true;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

// top-K (descending) + logsumexp of one logits row
void topk_row(const float* lg, int V, int K, int* ids, float* vals, float& lse) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; ++k) { ids[k] = idx[k]; vals[k] = lg[idx[k]]; }
    const float m = vals[0];
    double s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(lg[i]) - m);
    lse = static_cast<float>(m + std::log(s));
}
// --vision FILE --encode-image PICTURE --out FILE [--vision-device gpu|cpu]: the reader alone (no model, no engine): writes strata-vision's record (int32 'SVE1', n_tokens, nx, ny, n_embd, then
// float32 [n_tokens][n_embd]) so the output can be compared with `strata-vision --mmproj` on the same picture
int encode_image_mode(const Opts& o) {
    if (o.vision.empty() || o.out.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --vision Vision.strata --encode-image PICTURE --out FILE [--vision-device gpu|cpu] [--vision-max-pixels N]\n"); return 2; }
    VisionOpts vo;
    vo.file = o.vision;
    vo.backend = o.vision_device;
    vo.device = o.device;
    vo.max_pixels = o.vision_max_pixels;
    Q4Vision v;
    std::string err;
    if (!v.init(vo, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    int gh = 0, gw = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!v.encode_file(o.encode_image, rows, gh, gw, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int32_t hdr[5] = {0x31455653, gh * gw, gw, gh, v.cfg().out_dim};   // nx = columns, ny = rows
    std::ofstream f(o.out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    f.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    std::printf("encoded %s: %d x %d tokens (%d), %.0f ms (%s; first call includes the weight upload)\n", o.encode_image.c_str(), gw, gh, gh * gw, ms, v.backend().c_str());
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_USE_HIP)
    // CUDA 12 loads a kernel's module on its first launch (lazy loading): the first prompt batches pay ~80 ms for it (4K prompt on a 4090: 0.69 s lazy, 0.61 s eager).  Eager loading moves that to the start.
    // The user's CUDA_MODULE_LOADING wins; STRATA_Q4_LAZY_MODULES=1 keeps CUDA's default.
    if (!std::getenv("CUDA_MODULE_LOADING") && !std::getenv("STRATA_Q4_LAZY_MODULES")) {
#ifdef _WIN32
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
#endif
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.qsa_lsa) strata::kernels::qsa_ward_lsa_set(true);
    if (o.rdna23_selftest || (gpu::rdna23_master_enabled() && std::getenv("STRATA_RDNA23_SELFTEST") && std::getenv("STRATA_RDNA23_SELFTEST")[0] == '1')) {   // the variable only with STRATA_RDNA23=1 (a server with it set must not exit)
        std::string rep;
        const bool ok = cpu::rdna23_cpu_moe_selftest(rep);
        std::printf("%s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    if (o.specmoeoff_selftest) {
        std::string rep;
        const bool ok = specmoeoff::specmoeoff_selftest(o.device, rep);
        std::printf("%s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    // the MTP drafter (203 MiB weights, 254 MiB experts, 147 MiB scratch + KV) and the graphs of its verify window are allocated AFTER the experts took the card: they come out of the reserve.
    // Measured on a 12 GB RTX 3060: 640 MiB ends with "spec: window graph instantiate: out of memory", 900 MiB runs.
    if (!o.mtp.empty() && o.vram_reserve_mb < 1000) o.vram_reserve_mb = 1000;
    // REVIEW-NV M6b: Seal4 / Seal2 is a lossy KV codec of the NVIDIA FAST mode: only with STRATA_NV_Q4=1 (not EXACT) on a card it accepts
    if ((o.kv_format == 5 || o.kv_format == 6) && !bw::sealkv_on(o.device)) {
        std::fprintf(stderr, "--kv seal4 / seal2 needs STRATA_NV_Q4=1 (FAST mode, a build with -DQ4LITE_BW_Q4=ON) on a supported NVIDIA card; use fp16, int8, fp8, k8v4 or q4_0\n");
        return 2;
    }
    // REVIEW-NV M3: the #8211 suffix index (8 ways + the 6-gram table) only with the switch on; otherwise the 0.1.75.1 index
    strata::spec::SuffixDrafter::set_v2_default(bw::enabled(o.device));
    // the CPU side of STRATA_RDNA23 in the shared code (ngram.cpp's row dedup reads strata::core::rdna23_cpu_active) follows this card's guard, as generate.cpp does it for strata
    if (gpu::rdna23_master_enabled() && !gpu::rdna23_check_device(o.device).active) strata::core::rdna23_cpu_gate().store(false, std::memory_order_release);
    if (o.mtp.empty() && !o.vram_reserve_set && gpu::rdna23_check_device(o.device).active) {
        const uint64_t want_mb = (!o.jobs.empty() || o.capture) ? 1200 : (o.max_tokens >= 512 ? 960 : 640);
        if (o.vram_reserve_mb < want_mb) o.vram_reserve_mb = want_mb;
    }
#if defined(STRATA_USE_HIP)
    // HIP: the serve loop's speculative rounds (SpecDecoder) run on the verify-window GRAPHS, which are off by default on HIP (plain decode is faster without them while the shared expert forks a
    // second stream).  Without them window_ok() is false and every request decodes plain although the drafter is loaded (#7882: spec=mtp in INFO, no speed-up, no drafts).  With the drafter on, run
    // the graphs on one stream (the two-stream fork/join breaks hipGraph, 46 vs 129 tok/s greedy MTP on the R9700; one stream + graphs = plain decode speed).  An explicit setting wins.
    // STRATA_RDNA23 uses stream-ordered eager verify windows + concurrent 2-stream + hybrid CPU-GPU MoE, so do not force STRATA_Q4_GRAPH / STRATA_Q4_ONE_STREAM there.
    if (o.serve && !o.mtp.empty() && o.spec > 0 && !gpu::rdna23_mtp_on(o.device)) {
#ifdef _WIN32
        if (!std::getenv("STRATA_Q4_GRAPH")) _putenv_s("STRATA_Q4_GRAPH", "1");
        if (!strata::core::q4_arch_enabled() && !std::getenv("STRATA_Q4_ONE_STREAM")) _putenv_s("STRATA_Q4_ONE_STREAM", "1");
#else
        setenv("STRATA_Q4_GRAPH", "1", 0);
        if (!strata::core::q4_arch_enabled()) setenv("STRATA_Q4_ONE_STREAM", "1", 0);
#endif
    }
#endif
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
#if defined(STRATA_USE_HIP)
    if (o.features) { std::printf("features vision=1 mtp=1 loop=1 parallel=1 serve=1 version=%s\n", Q4LITE_VERSION); return 0; }
#else
    if (o.features) { std::printf("features vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1 version=%s\n", Q4LITE_VERSION); return 0; }
#endif
    if (o.mtp_q4_selftest) { std::string rep; const bool ok = mtp_q4_selftest(o.device, rep); std::printf("%smtp-q4-selftest: %s\n", rep.c_str(), ok ? "PASS" : "FAIL"); return ok ? 0 : 1; }
    if (!o.encode_image.empty()) return encode_image_mode(o);
    if (!o.adelic_solve.empty()) {
        std::ifstream af(o.adelic_solve);
        if (!af) { std::fprintf(stderr, "adelic: cannot open %s\n", o.adelic_solve.c_str()); return 1; }
        std::stringstream ss; ss << af.rdbuf();
        std::string err; std::string js = strata::q4lite::adelic_solve_text(ss.str(), err);
        if (!err.empty()) { std::fprintf(stderr, "adelic: %s\n", err.c_str()); return 1; }
        std::printf("%s\n", js.c_str());
        return js.find("\"verified\":true") != std::string::npos ? 0 : 1;
    }
    if (!o.causal_solve.empty()) {
        std::ifstream cf(o.causal_solve);
        if (!cf) { std::fprintf(stderr, "causal: cannot open %s\n", o.causal_solve.c_str()); return 1; }
        std::stringstream ss; ss << cf.rdbuf();
        std::string err; std::string js = strata::q4lite::causal_solve_text(ss.str(), err);
        if (!err.empty()) { std::fprintf(stderr, "causal: %s\n", err.c_str()); return 1; }
        std::printf("%s\n", js.c_str());
        return 0;
    }
    if (o.model.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --info)\n"); return 2; }
    // STRATA_HALO_Q4=1 (q4_halo.hpp: off by default; only on a real Strix Halo - gfx1151, 40 CUs, integrated - anything else refuses with one line and runs the stock paths).
    // 1 = exact form (greedy ids identical to the switch off), 2 = fast form (STRATA_HALO_Q4_EXACT unset).  Every decision below that reads `halo` is the stock one when it is 0.
    const int halo = halo_q4_mode(o.device);
    const bool halo_pack = halo && halo_q4_env_sub("STRATA_HALO_Q4_PACK", false);   // keep the packed S8_K copies (A/B)
#if defined(STRATA_USE_HIP)
    // halo: every decode step (plain decode too, not only the drafter's windows) on hipGraphs on ONE stream (the two-stream fork / join breaks hipGraph); an explicit setting wins,
    // STRATA_HALO_Q4_GRAPH=0 leaves both alone
    if (halo && halo_q4_env_sub("STRATA_HALO_Q4_GRAPH", true)) {
#ifdef _WIN32
        if (!std::getenv("STRATA_Q4_GRAPH")) _putenv_s("STRATA_Q4_GRAPH", "1");
        if (!std::getenv("STRATA_Q4_ONE_STREAM")) _putenv_s("STRATA_Q4_ONE_STREAM", "1");
#else
        setenv("STRATA_Q4_GRAPH", "1", 0);
        setenv("STRATA_Q4_ONE_STREAM", "1", 0);
#endif
    }
#endif
    if (halo) std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4 on (%s form): one-stream decode graphs, %s, device argmax for greedy requests%s\n", halo == 1 ? "exact" : "fast",
                           halo_pack ? "packed S8_K copies kept" : "no packed S8_K copies (file-form kernels)", halo == 2 ? ", Q8_1 expert activations" : "");
    if (o.serve) {   // only protocol lines on stdout: keep a dup of it for them, point the process's own stdout (reports) at stderr
        std::fflush(stdout);
#ifdef _WIN32
        serve_detail::g_out = _fdopen(_dup(1), "w");
        _dup2(2, 1);
#else
        serve_detail::g_out = fdopen(dup(1), "w");
        dup2(2, 1);
#endif
    }
    if (!o.ids_file.empty()) {   // --ids-file: one argv is capped (128 KB), a 32K-token prompt does not fit --ids
        std::ifstream idf(o.ids_file);
        if (!idf) { std::fprintf(stderr, "cannot read %s\n", o.ids_file.c_str()); return 1; }
        std::stringstream buf;
        buf << idf.rdbuf();
        o.ids_csv = buf.str();
    }
#if !defined(STRATA_USE_HIP)
    if (!o.chunk_set) {
        // CUDA prefill chunk by card size (0.2.27): a bigger chunk is much faster (16K prompt, int8 path: 256 -> 1024 tokens = 4830 -> 6995 tok/s on a 4090, 925 -> 1223 on a 3060) but its buffers come out of the
        // experts' VRAM: on a 12 GB RTX 3060 chunk 1024 keeps 82 % of the experts resident (decode 62.4 -> 53.4 tok/s), 512 keeps 95 %.  So: >= 20 GiB cards 1024, 14..20 GiB 512, smaller cards 256.
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(o.device) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            const double gib = static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0);
            o.max_tokens = gib >= 20.0 ? 1024 : gib >= 14.0 ? 512 : 256;
            // Multi-gen NVIDIA optimal prefill chunk (both EXACT & FAST): larger chunks give 2x-4x higher MoE weight reuse
            // (TN=64 tiles!). Prompts < 1024 tokens (incl. cmp27) remain 100% single-chunk bit-identical!
            if (bw::enabled(o.device) && o.mtp.empty() && o.parallel <= 1) {
                const auto& bwp = bw::device_profile(o.device);
                std::error_code cf_ec;
                const uint64_t mf_b = o.model.empty() ? 0 : static_cast<uint64_t>(std::filesystem::file_size(o.model, cf_ec));
                const bool full_fit_headroom = !cf_ec && mf_b > 0 && (static_cast<uint64_t>(tot) >= mf_b + (3ull << 30));
                if (gib >= 72.0) o.max_tokens = 4096;
                else if (gib >= 44.0) o.max_tokens = 2048;
                else if (gib >= 28.0 && o.max_ctx <= 131072) o.max_tokens = 2048;
                else if (bwp.cc_major >= 12 && gib >= 14.0 && o.max_ctx <= 65536 && o.jobs.empty()) o.max_tokens = 2048;
                else if (gib >= 14.0 && full_fit_headroom && o.max_ctx <= 65536 && o.jobs.empty()) o.max_tokens = 2048;
                else if (gib >= 14.0 && o.max_ctx <= 32768) o.max_tokens = 1024;
            }
        }
    }
#else
    if (halo == 2 && !o.chunk_set && halo_q4_env_sub("STRATA_HALO_Q4_CHUNK4K", true)) o.max_tokens = 4096;
#endif
    constexpr int kMaxChunk = 4096;   // native_qsa_rms_norm_rope fails above this (found on GB10 with --max-tokens 33000): prefill goes in chunks of at most 4096 tokens until ATTN fixes it
    if (o.max_tokens > kMaxChunk) {
        std::fprintf(stderr, "strata-q4-lite: note: the prefill chunk (--max-tokens / --chunk %d) is clamped to %d tokens (attention kernel limit); longer prompts are fed in several chunks\n", o.max_tokens, kMaxChunk);
        o.max_tokens = kMaxChunk;
    }
    for (const std::string& w : o.ignored)
        std::fprintf(stderr, "strata-q4-lite: note: %s is accepted and ignored (that feature is not built into this engine yet)\n", w.c_str());
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    bool want_df2 = !o.dflash2.empty() && (o.draft_kind.empty() || o.draft_kind == "dflash2" || o.draft_kind == "auto");
    if (want_df2 && (!o.loop_file.empty() || o.loop_passes >= 2 || o.latent_core_steps >= 2)) {
        std::fprintf(stderr, "q4lite: --loop: the DFlash2 drafter is off while the Loop runs\n");
        want_df2 = false;
    }
    if (want_df2 && o.parallel > 1) {
        std::fprintf(stderr, "strata-q4-lite: DFlash2 does not run with --parallel %d yet; falling back to %s\n",
                     o.parallel, !o.mtp.empty() ? "MTP" : "batched decode");
        want_df2 = false;
    }
    if (want_df2 && o.draft_fallback == "none" && !o.mtp.empty()) {
        o.mtp.clear();
    }
    if (!o.mtp.empty()) {   // CUDA and HIP
        // The drafter's scratch + KV, its weights and experts, the verify-window graphs and the engine's prefill workspace are allocated AFTER the experts took the card, so they come out of the VRAM reserve,
        // and the reserve of 1000 MiB above (measured with chunk 256 and a short context on a 12 GB RTX 3060) does not cover them once the chunk is 512 / 1024 or the context is 128K ("MTP init: cudaMalloc (MTP
        // scratch + KV): out of memory" on a 24 GB card with Balanced and Ultra, "window graph instantiate: out of memory" on a 12 GB one).
        // The reserve is computed from the settings chosen (q4_mtp_reserve.hpp); when the card cannot hold even that beside the trunk the ladder lowers the slots, then the chunk, then drops the drafter.
        uint64_t tot_b = 0;
        const uint64_t free_b = q4_free_device_bytes(o.device, &tot_b);
        std::error_code fec;
        const std::uintmax_t file_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, fec);
        std::string tier_lc = man.tier;
        for (char& ch : tier_lc) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const Q4MtpPlan plan_m = q4_mtp_plan(free_b >> 20, fec ? 0 : static_cast<uint64_t>(file_b >> 20), o.max_tokens, o.chunk_set, o.max_ctx, std::max(1, o.parallel), o.vram_reserve_mb,
                                             tier_lc.find("ultra") != std::string::npos, halo == 2 ? kHaloLazyPerTokenMib : 0.0);   // halo fast: the lazily allocated workspaces of the 4096-token chunk are part of the plan (REVIEW-STRIX M4)
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "strata-q4-lite: note: %s\n", n.c_str());
        o.max_tokens = plan_m.chunk;
        if (o.parallel > plan_m.slots) o.parallel = plan_m.slots;
        if (plan_m.drop_mtp) o.mtp.clear();
        else {
            uint64_t res = plan_m.reserve_mib;
            if (bw::mtp_q8_on(o.device)) {
                const uint64_t bw_res = q4_mtp_reserve_mib_bw(o.max_tokens, o.max_ctx, std::max(1, o.parallel), true);
                res = std::max<uint64_t>(o.vram_reserve_mb, bw_res);
            }
            o.vram_reserve_mb = res;
        }
    }
    if (want_df2 && !o.info) {
        std::error_code df_ec;
        const std::uintmax_t df_b = std::filesystem::file_size(o.dflash2, df_ec);
        const uint64_t pack_mib = (!df_ec && df_b > 0) ? static_cast<uint64_t>((df_b + (1ull << 20) - 1) >> 20) : kDflash2DefaultPackMib;
        if (o.mtp.empty()) {
            uint64_t tot_b = 0;
            const uint64_t free_b = q4_free_device_bytes(o.device, &tot_b);
            uint64_t plan_free_mib = free_b >> 20;
            if (o.vram_cap_mib > 0 && plan_free_mib > static_cast<uint64_t>(o.vram_cap_mib)) {
                plan_free_mib = static_cast<uint64_t>(o.vram_cap_mib);
            }
            std::error_code fec;
            const std::uintmax_t file_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, fec);
            const Q4Dflash2Plan plan_d = q4_dflash2_plan(plan_free_mib, fec ? 0 : static_cast<uint64_t>(file_b >> 20),
                                                         o.max_tokens, o.chunk_set, o.vram_reserve_mb, pack_mib,
                                                         halo == 2 ? kHaloLazyPerTokenMib : 0.0);
            for (const std::string& n : plan_d.notes) std::fprintf(stderr, "strata-q4-lite: note: %s\n", n.c_str());
            o.max_tokens = plan_d.chunk;
            if (plan_d.drop_df2) want_df2 = false;
            else o.vram_reserve_mb = plan_d.reserve_mib;
        } else {
            const uint64_t extra_mib = q4_dflash2_extra_mib(o.max_tokens, pack_mib);
            o.vram_reserve_mb += extra_mib;
            std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for DFlash2 beside MTP (now %llu MiB)\n",
                         static_cast<unsigned long long>(extra_mib), static_cast<unsigned long long>(o.vram_reserve_mb));
        }
    }
    // STRATA_RDNA23's prefill stage buffer (q4_engine.cu ensure_pf_stage) is taken on the first prompt chunk, after the experts filled the card down to the reserve, so it
    // comes on top of the reserve computed above (the drafter's plan, or the RDNA23 bump).  An explicit --vram-reserve is the person's and is left as given.
    if (!o.vram_reserve_set && gpu::rdna23_pf_stage_on(o.device)) {
        const uint64_t st_mib = q4_rdna23_stage_reserve_mib(gpu::rdna23_pf_stage_mib());
        o.vram_reserve_mb += st_mib;
        std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for the STRATA_RDNA23 prefill stage buffer (now %llu MiB)\n", static_cast<unsigned long long>(st_mib),
                     static_cast<unsigned long long>(o.vram_reserve_mb));
    }
    if (!o.vram_reserve_set && (specmoeoff::specmoeoff_on() || specmoeoff::more_prefetch_on())) {
        const uint64_t sm_mib = 64;   // double-buffered 2x24 MiB staging slab + MoRE/table scratch
        o.vram_reserve_mb += sm_mib;
        std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for SpecMoEOff++ staging (now %llu MiB)\n",
                     static_cast<unsigned long long>(sm_mib), static_cast<unsigned long long>(o.vram_reserve_mb));
    }
    // ---- pictures: the file's header only (a missing / foreign / truncated file = one line, pictures off, the model runs text).  The card keeps the reader's weights + one picture free of experts.
    Q4Vision vision;
    bool vision_on = false;
    if (!o.vision.empty() && !o.info) {
        std::string verr;
        VisionOpts vo;
        vo.file = o.vision; vo.backend = o.vision_device; vo.idle_s = o.vision_idle; vo.device = o.device; vo.max_pixels = o.vision_max_pixels;
        if (!o.serve) std::fprintf(stderr, "[vision] pictures are served by --serve only; outside it --vision only sets the M-RoPE table (the golden and speed runs use it to show that text does not move)\n");
        if (!vision.init(vo, verr)) std::fprintf(stderr, "[vision] pictures are off: %s\n", verr.c_str());
        else {
            vision_on = true;
            const int toks = o.vision_max_pixels > 0 ? static_cast<int>(std::min<long long>(1024, std::max<long long>(1, o.vision_max_pixels / 1024))) : 1024;
            const long long need_mib = o.vision_device == "cpu" ? 0 : (o.vision_reserve_mib >= 0 ? o.vision_reserve_mib : static_cast<long long>((Q4Vision::device_need_bytes(vision.cfg(), toks) + (1ull << 20) - 1) >> 20));
            o.vram_reserve_mb += static_cast<uint64_t>(need_mib);
            std::printf("vision: %s (%d blocks, out %d), %lld MiB of the card kept free for it\n", o.vision.c_str(), vision.cfg().depth, vision.cfg().out_dim, need_mib);
        }
    }
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        std::printf("%s", describe_profile(f).c_str());
        std::printf("prefill chunk limit: %d tokens (--max-tokens above it is clamped; attention kernel limit)\n", kMaxChunk);
        return dok ? 0 : 1;
    }

    // ---- staged load: the trunk, then the engine's own buffers (KV, state, scratch), then the experts into what is left of the card (the hottest ones in a VRAM pool,
    // the rest in pinned host memory read in place by the kernels), then the packed S8 copies if everything still fits (q4_tier.hpp)
    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.load_experts = false;
    uint64_t free0 = 0, total0 = 0;
    cudaSetDevice(o.device);
    bool integrated = false;
    free0 = q4_free_device_bytes(o.device, &total0, &integrated);
    const int el_mode = o.elastic >= 0 ? o.elastic : ((!integrated && strata::core::vmm_available()) ? 1 : 0);   // auto: the elastic tier wherever the driver can map virtual memory
    void* ballast = nullptr;   // --vram-cap-mib: the card looks like N MiB (everything below sees the real free memory)
    if (o.vram_cap_mib > 0 && free0 > (static_cast<uint64_t>(o.vram_cap_mib) << 20)) {
        const uint64_t hold = free0 - (static_cast<uint64_t>(o.vram_cap_mib) << 20);
        if (cudaMalloc(&ballast, static_cast<size_t>(hold)) != cudaSuccess) { std::fprintf(stderr, "vram cap: cannot hold %llu MiB back\n", static_cast<unsigned long long>(hold >> 20)); return 1; }
        total0 = static_cast<uint64_t>(o.vram_cap_mib) << 20;
        std::printf("vram cap: the card is held to %d MiB (ballast %llu MiB)\n", o.vram_cap_mib, static_cast<unsigned long long>(hold >> 20));
    }
    bool auto_embed_host = (total0 < (20ull << 30));
    if (auto_embed_host) {
        // Keep embed_tokens on GPU on 16 GB cards when the entire model fits in VRAM with >= 1.5 GiB headroom
        // (e.g. Compact.strata on 16 GB RTX 4080/4060 Ti/5080). On 12 GB or partial-VRAM runs, embed_tokens stays
        // in pinned host memory (preserving 520 MiB VRAM for hot experts) and Q4Dflash2 reads its rows via UVA.
        std::error_code ef_ec;
        const std::uintmax_t ef_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, ef_ec);
        const uint64_t eff_free0 = (o.vram_cap_mib > 0) ? std::min(free0, total0) : free0;
        if ((want_df2 || bw::enabled(o.device)) && !ef_ec && ef_b > 0 && eff_free0 > static_cast<uint64_t>(ef_b) + (1536ull << 20)) {
            auto_embed_host = false;
        }
    }
    lo.embed_on_host = o.embed_host == 1 || (o.embed_host < 0 && auto_embed_host);   // 12 GB partial-VRAM cards: the 520 MB embedding table stays in pinned host memory (one row copy per token)
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_PLE_SEED", false) && !model.load_ple_hot_seed(f, err)) {
        std::fprintf(stderr, "PLE hot seed: %s (continuing without GPU hot seed)\n", err.c_str());
        err.clear();
    }

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (const char* pm = std::getenv("STRATA_Q4_PLE_IO")) {   // test hook: ram = memory-mapped and locked in RAM, mmap = memory-mapped; default = direct SSD reads
            if (std::string(pm) == "ram") { io.mode = strata::kernels::PleIo::Mmap; io.lock = true; }
            else if (std::string(pm) == "mmap") io.mode = strata::kernels::PleIo::Mmap;
        }
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.capture = o.capture;
    eo.warm_df2_windows = want_df2;
    if (o.serve || (o.jobs.empty() && !o.capture)) eo.logits_rows = 16;   // the serve loop and the generation modes ask for 1 row (a window: <= 16); the teacher-forced jobs keep max_tokens rows (a 256-row logits buffer is 254 MiB of VRAM)
    else if (!o.jobs.empty() && !o.capture && bw::enabled(o.device)) eo.logits_rows = std::min(o.max_tokens, 256);   // teacher-forced jobs use <= 160 rows; cap logits buffer so 2048/4096 chunks don't waste 2-4 GiB VRAM
    // --parallel N: batch slots (one per concurrent sequence); the Loop runs with one slot.  The logits buffer holds one row per slot for a batched decode step.
    int slots_asked = std::max(1, std::min(o.parallel, o.max_tokens));
    if (!o.loop_file.empty() || o.loop_passes >= 2 || o.latent_core_steps >= 2) { if (slots_asked > 1) std::fprintf(stderr, "q4lite: --parallel %d: the Loop runs with one slot\n", slots_asked); slots_asked = 1; }
    eo.slots = slots_asked;
    if (slots_asked > 1 && eo.logits_rows < slots_asked) eo.logits_rows = std::max(16, slots_asked);
    if (bw::wide_win_on(o.device) && total0 < (28ull << 30)) {
        std::error_code wf_ec;
        const std::uintmax_t wf_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, wf_ec);
        eo.allow_wide_win = (slots_asked <= 1) && !wf_ec && (free0 > static_cast<uint64_t>(wf_b) + (1536ull << 20));
    }
    eo.profile = o.profile || std::getenv("STRATA_Q4_PROFILE") != nullptr;
    if (!o.intervene_spec.empty()) {   // ORBIS-JEPA R66 follow-up: comma list of TAG:LAYER:MODE:SEED[:PASS] (up to 4)
        size_t pos = 0;
        while (pos <= o.intervene_spec.size() && eo.inter_n < 16) {
            const size_t comma = o.intervene_spec.find(',', pos);
            const std::string part = o.intervene_spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (part.empty()) break;
            char tag[32] = {0}; int il = -1, pass = -1; unsigned int seed = 0; char mode[32] = {0};
            char spec[160]; std::snprintf(spec, sizeof(spec), "%s", part.c_str());
            int got = std::sscanf(spec, "%31[^:]:%d:%31[^:]:%u:%d", tag, &il, mode, &seed, &pass);
            if (got < 4) { std::fprintf(stderr, "--intervene: bad spec '%s' (TAG:LAYER:MODE:SEED[:PASS])\n", spec); return 2; }
            int tg = 0;
            if (!std::strcmp(tag, "mixer_y")) tg = 1;
            else if (!std::strcmp(tag, "moe_y")) tg = 2;
            else if (!std::strcmp(tag, "h_out")) tg = 3;
            else { std::fprintf(stderr, "--intervene: unknown tag '%s'\n", tag); return 2; }
            int md = 0;
            if (!std::strcmp(mode, "zero")) md = 1;
            else if (!std::strcmp(mode, "rand")) md = 2;
            else if (!std::strcmp(mode, "sign")) md = 3;
            else if (!std::strcmp(mode, "half")) md = 4;
            else if (!std::strncmp(mode, "damp", 4)) {
                const int pct = std::atoi(mode + 4);
                if (pct < 1 || pct > 99) { std::fprintf(stderr, "--intervene: bad damp percent '%s'\n", mode); return 2; }
                md = 100 + pct;
            }
            else { std::fprintf(stderr, "--intervene: unknown mode '%s'\n", mode); return 2; }
            if (il < 0 || il >= 40) { std::fprintf(stderr, "--intervene: layer out of range\n"); return 2; }
            const int k = eo.inter_n++;
            eo.inter_layer[k] = il; eo.inter_tag[k] = tg; eo.inter_mode[k] = md; eo.inter_seed[k] = seed; eo.inter_pass[k] = pass;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    KvElastic kv_el;
    if (el_mode) { eo.kv_elastic = &kv_el; eo.kv_init_cells = (slots_asked > 1 && !o.kv_init_set) ? std::min(o.kv_init_cells, 1024) : o.kv_init_cells; }   // --parallel: 1024 cells per slot at start, the pools grow with each slot's context
    std::vector<std::unique_ptr<KvElastic>> kv_els;   // --parallel with elastic KV: one KvElastic per extra slot (its own virtual pools)
    if (el_mode && slots_asked > 1) for (int k = 1; k < slots_asked; ++k) { kv_els.emplace_back(new KvElastic); eo.kv_elastic_more.push_back(kv_els.back().get()); }
    if (!o.loop_file.empty() && o.loop_passes == 0) o.loop_passes = 2;   // --loop-adapter FILE alone: the default 2 steps
    if (o.latent_core_steps >= 2) {   // ORBIS-JEPA R47: frozen same-domain core carry, no LoopAdapter/trained params
        if (o.loop_passes >= 2 || !o.loop_file.empty()) { std::fprintf(stderr, "--latent-core-steps cannot be combined with --loop/--loop-file\n"); return 2; }
        std::string tier = man.tier;
        for (char& ch : tier) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!o.mtp.empty() && o.navigate_path_file.empty()) { std::fprintf(stderr, "q4lite: --latent-core-steps: the MTP drafter is off while latent core carry runs\n"); o.mtp.clear(); }
        eo.loop_passes = o.latent_core_steps;
        eo.latent_core = true;
        eo.latent_alpha = o.latent_core_alpha;
        eo.loop_core_start = o.latent_core_start;
        eo.loop_core_end = o.latent_core_end;
        eo.loop_file.clear();
        if (!o.latent_core_ranges.empty()) {
            int mn = 1000000, mx = -1, nr = 0;
            size_t pos = 0;
            while (pos < o.latent_core_ranges.size() && nr < 8) {
                size_t comma = o.latent_core_ranges.find(',', pos);
                std::string part = o.latent_core_ranges.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                int a = 0, b = 0;
                if (std::sscanf(part.c_str(), "%d-%d", &a, &b) != 2 || a < 0 || b > 40 || a >= b) {
                    std::fprintf(stderr, "--latent-core-ranges: bad range '%s' (expected L-R within 0..40)\n", part.c_str()); return 2;
                }
                eo.latent_ranges[nr][0] = a; eo.latent_ranges[nr][1] = b;
                if (a < mn) mn = a; if (b > mx) mx = b;
                ++nr;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (nr == 0) { std::fprintf(stderr, "--latent-core-ranges: empty ranges\n"); return 2; }
            eo.latent_ranges_n = nr;
            eo.loop_core_start = mn;
            eo.loop_core_end = mx;
        }
    } else if (o.loop_passes >= 2) {   // the owner's Loop; CUDA graphs and MTP are off while it runs
        if (o.loop_file.empty()) { std::fprintf(stderr, "--loop %d needs --loop-file Qwen4-35B-A3B-Loop.safetensors\n", o.loop_passes); return 2; }
        std::string tier = man.tier;
        for (char& ch : tier) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!o.mtp.empty()) { std::fprintf(stderr, "q4lite: --loop: the MTP drafter is off while the Loop runs\n"); o.mtp.clear(); }
        eo.loop_passes = o.loop_passes;
        eo.loop_file = o.loop_file;
        eo.loop_coda = o.loop_coda == "auto" ? (tier.find("compact") != std::string::npos ? "compact" : "universal") : o.loop_coda;
    }
    eo.engram_bank = o.engram_bank;
    eo.engram_inject = o.engram_inject;
    eo.engram_adapter = o.engram_adapter;
    eo.engram_proof_ledger = o.engram_proof_ledger;
    eo.engram_inject_gpu = o.engram_inject_gpu;
    eo.engram_inject_graph = o.engram_inject_graph;
    eo.engram_experience_ledger = o.engram_experience_ledger;
    eo.engram_mode = o.engram_mode;
    eo.engram_embed_alpha = o.engram_embed_alpha;
    eo.engram_logit_alpha = o.engram_logit_alpha;
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    if (vision_on && !eng.enable_mm(err)) { std::fprintf(stderr, "[vision] pictures are off: %s\n", err.c_str()); vision_on = false; }   // before the first forward: the decode graphs capture the M-RoPE table's address
    std::printf("q4lite: mixers state arena %.1f MiB for %d slot(s)\n", eng.state_bytes() / 1048576.0, eng.slots());
    ElasticExperts el_experts;
    if (el_mode == 1) {
        const uint64_t freeb = q4_free_device_bytes(o.device);
        ElasticOptions eopt;
        eopt.floor_bytes = o.vram_reserve_mb * (1ull << 20);
        eopt.path = o.model;
        eopt.swaps_per_round = std::max(0, o.usage_swaps);
        eopt.test_pin_limit_bytes = o.test_pin_limit_mib > 0 ? static_cast<uint64_t>(o.test_pin_limit_mib) << 20 : 0;
        if (o.usage_profile == "auto") {
            const char* sh = std::getenv("STRATA_HOME");
            const char* hm = std::getenv("HOME");
            if (!hm) hm = std::getenv("USERPROFILE");
            std::string dir = sh && *sh ? std::string(sh) : (hm && *hm ? std::string(hm) + "/.strata" : std::string());
            std::string base = o.model;
            const size_t sl = base.find_last_of("/\\");
            if (sl != std::string::npos) base = base.substr(sl + 1);
            if (!dir.empty()) eopt.usage_path = dir + "/q4lite-usage/" + base + ".bin";
        } else if (o.usage_profile != "off") {
            eopt.usage_path = o.usage_profile;
        }
        eopt.ring_slots = o.ring_slots;
        eopt.kv_reserve_bytes = kv_el.full_bytes_total() > kv_el.mapped_bytes() ? kv_el.full_bytes_total() - kv_el.mapped_bytes() : 0;
        for (auto& k : kv_els) eopt.kv_reserve_bytes += k->full_bytes_total() > k->mapped_bytes() ? k->full_bytes_total() - k->mapped_bytes() : 0;   // every slot can grow to the full context
        if (o.ram_budget_mib >= 0) eopt.ram_budget_bytes = static_cast<uint64_t>(o.ram_budget_mib) << 20;
        else {   // auto: leave 10 GiB of the physical RAM to the system, the PLE table's reads and the rest; fewer than that and nothing is held back
            eopt.ram_budget_bytes = auto_ram_budget(strata::platform::total_physical_memory());
        }
        if (o.vram_budget_gb >= 0.0) eopt.vram_cap_bytes = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, eopt.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!el_experts.init(f, model, eopt, err)) { std::fprintf(stderr, "elastic experts: %s\n", err.c_str()); return 1; }
        kv_el.set_source(&el_experts);
        for (auto& k : kv_els) k->set_source(&el_experts);
        if (model.stager) eng.set_graphs(false);   // the SSD tier syncs the stream at every MoE layer
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB (elastic)\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        std::printf("%s\n%s\n", kv_el.report().c_str(), el_experts.report().c_str());
        const bool allow_host_pack = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        if (!std::getenv("STRATA_Q4_NO_PACK") && !(halo && !halo_pack) && (allow_host_pack || model.experts_host == 0) && !model.build_packed_s8(eopt.floor_bytes, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
        if (!model.build_bw_vhead(eopt.floor_bytes, err)) { std::fprintf(stderr, "bw vhead: %s\n", err.c_str()); return 1; }
        std::printf("%s, packed S8 %s %.2f GiB%s\n", model.report().c_str(), (model.packed_bytes > 0 && !model.head.p) ? "in-place" : "copies", model.packed_bytes / 1073741824.0, model.h_embed ? ", embed_tokens on the host" : "");
    } else {
        const uint64_t freeb = q4_free_device_bytes(o.device);
        const uint64_t reserve = o.vram_reserve_mb * (1ull << 20);   // CUDA graphs, driver workspace, fragmentation (and the desktop on a display card)
        ExpertPlan plan;
        plan.vram_budget = freeb > reserve ? freeb - reserve : 0;
        if (o.vram_budget_gb >= 0.0) plan.vram_budget = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        plan.vram_frac = o.expert_frac;
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, plan.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!model.load_experts(f, plan, err)) { std::fprintf(stderr, "load experts: %s\n", err.c_str()); return 1; }
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        const bool allow_host_pack = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        if (!std::getenv("STRATA_Q4_NO_PACK") && !(halo && !halo_pack) && (allow_host_pack || model.experts_host == 0) && !model.build_packed_s8(reserve, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
        if (!model.build_bw_vhead(reserve, err)) { std::fprintf(stderr, "bw vhead: %s\n", err.c_str()); return 1; }
        std::printf("%s, packed S8 %s %.2f GiB%s\n", model.report().c_str(), (model.packed_bytes > 0 && !model.head.p) ? "in-place" : "copies", model.packed_bytes / 1073741824.0, model.h_embed ? ", embed_tokens on the host" : "");
    }

    // ---- the PLE (engram) table: RAM before the drive.  The experts took their share of the RAM budget first (they are read hundreds of times a token, the table 16 rows); when the table fits what is
    // left it is locked in RAM, otherwise its rows are read from the drive (4 KiB direct reads with a row cache).
    if (!o.ple.empty() && o.ple_io != "direct") {
        const uint64_t phys = strata::platform::total_physical_memory();
        const uint64_t cap = o.ram_budget_mib > 0 ? static_cast<uint64_t>(o.ram_budget_mib) << 20 : auto_ram_budget(phys);
        const uint64_t pinned = el_mode == 1 ? el_experts.pinned_bytes() : model.expert_host_bytes;
        const uint64_t room = cap > pinned ? cap - pinned : 0;
        const uint64_t need = ple.table_bytes();
        const bool halo_mmap_ple = halo != 0 && o.ple_io == "auto" &&
#ifdef _WIN32
                                   phys < (48ull << 30);
#else
                                   false;
#endif
        if (o.ple_io == "ram" || o.ple_io == "mmap" || halo_mmap_ple || (cap > 0 && need + (1ull << 30) <= room)) {
            strata::kernels::PleIoOptions rio;
            rio.mode = strata::kernels::PleIo::Mmap;
            rio.lock = (o.ple_io != "mmap") && !halo_mmap_ple;   // mmap / Strix Halo <48 GiB Windows RAM: unlocked mmap + PrefetchVirtualMemory (no 20 GiB VirtualLock thrash)
            ple.close();
            std::string perr;
            const bool rdna_ple_mmap = gpu::rdna23_check_device(o.device).active && !std::getenv("STRATA_RDNA23_NO_PLE_MMAP");
            if (ple.open(o.ple, perr, rio) && (ple.locked() || o.ple_io == "mmap" || rdna_ple_mmap || halo_mmap_ple)) {
                std::printf("PLE table: %s in RAM (%.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", ple.locked() ? "locked" : "mapped", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
            } else if (bw::enabled(o.device) && o.ple_io != "ram") {
                // On Blackwell containers with RLIMIT_MEMLOCK=0, keep OS page-cached mmap in RAM instead of O_DIRECT SSD reads (-2.7 ms/round!)
                ple.close();
                rio.lock = false;
                if (ple.open(o.ple, perr, rio)) {
                    std::printf("PLE table: mapped in RAM (mlock unavailable; %.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
                } else {
                    std::fprintf(stderr, "PLE table: mmap fallback failed (%s): reading rows from the drive\n", perr.c_str());
                    ple.close();
                    strata::kernels::PleIoOptions dio;
                    if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
                }
            } else {
                std::fprintf(stderr, "PLE table: the lock in RAM failed (%s): reading rows from the drive\n", perr.c_str());
                ple.close();
                strata::kernels::PleIoOptions dio;
                if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
            }
        } else {
            std::printf("PLE table: stays on the drive (%.1f GiB needs more than the %.1f GiB of the RAM budget left after the experts)\n", need / 1073741824.0, room / 1073741824.0);
        }
    }

    const int V = model.cfg.V;
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    if (use_mtp) {
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (!mtp.load(mf, o.device, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        if (!mtp.init(model, eo, eng.stream(), err)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        mtp.set_head_rows(o.mtp_vocab);
        if (o.mtp_tail > 0 && !mtp.set_tail(o.mtp_tail, err)) { std::fprintf(stderr, "MTP tail: %s\n", err.c_str()); return 1; }
        else if (halo && o.mtp_tail == 0 && halo_q4_env_sub("STRATA_HALO_Q4_MTP_TAIL", true) && !mtp.set_tail(4, err)) { std::fprintf(stderr, "MTP tail: %s\n", err.c_str()); return 1; }
        const bool has_screen = f.man().find2("top64k_screen_ids_i32") != nullptr && f.man().find2("dfly_screen_head_s4k") != nullptr;
        const bool no_screen_env = std::getenv("STRATA_Q4_NO_SCREEN") && std::getenv("STRATA_Q4_NO_SCREEN")[0] == '1';
#if defined(STRATA_USE_HIP)
        const bool auto_screen_dflt = false;
#else
        const bool auto_screen_dflt = (model.head.code != 8);
#endif
        const bool auto_screen = (strata::core::q4_arch_env_set("STRATA_Q4_SCREEN_AUTO")
                                     ? strata::core::q4_arch_env_on("STRATA_Q4_SCREEN_AUTO")
                                     : (strata::core::q4_arch_fast() && auto_screen_dflt)) && !no_screen_env;
        const bool want_screen = (o.mtp_screen == 1) || (o.mtp_screen < 0 && has_screen && auto_screen);
        if (want_screen) {
            if (!mtp.load_screen(f, err)) { std::fprintf(stderr, "MTP screen: %s\n", err.c_str()); return 1; }
        } else if (o.mtp_screen != 0 && halo && halo_q4_env_sub("STRATA_HALO_Q4_SCREEN", false)) {
            std::string serr;
            if (!mtp.load_screen(f, serr)) std::fprintf(stderr, "MTP screen: %s (using sub-row file-form head)\n", serr.c_str());
        }
        std::printf("%s\n", mtp.report().c_str());
    }
    Q4Dflash2 df2;
    Q4Dflash2Runner df2_runner;
    bool use_df2 = want_df2;
    int eff_df2_tree_n = (o.df2_tree_n > 0) ? o.df2_tree_n : (bw::tree16_on(o.device) ? 16 : (o.spec_set ? std::max(2, std::min(16, o.spec)) : 8));
    if (o.draft_cap_set && o.draft_cap > 0) eff_df2_tree_n = std::max(2, std::min(eff_df2_tree_n, o.draft_cap));
    const float eff_draft_conf = (o.draft_conf >= 0.0f) ? o.draft_conf : 0.35f;
    if (use_df2) {
        bool df2_ok = df2.load(o.dflash2, o.device, err);
        if (df2_ok && !o.draft_tap.empty()) df2.set_tap_style(o.draft_tap);
        if (df2_ok) df2_ok = df2.init(model, eng.stream(), err);
        if (df2_ok) df2_ok = df2_runner.init(eng, df2, err);
        if (!df2_ok) {
            std::fprintf(stderr, "strata-q4-lite: DFlash2 unavailable (%s); falling back to %s\n",
                         err.c_str(), use_mtp ? "MTP" : "plain decode");
            df2_runner.destroy();
            df2.destroy();
            use_df2 = false;
            err.clear();
        } else {
            std::printf("%s (tree_n=%d, draft_conf=%.2f)\n", df2.report().c_str(), eff_df2_tree_n, eff_draft_conf);
        }
    }
    if (!o.bench_win.empty()) {   // --bench-window N1,N2,..  [--reps R]: the cost of a graph verify window of N tokens (the greedy continuation of the first prompt, all accepted), in ms per window
        std::vector<int> ids = parse_ids(o.ids_csv);
        if (ids.empty() && !o.prompts.empty()) { std::ifstream pf(o.prompts); std::string line; if (std::getline(pf, line)) ids = parse_ids(line); }
        if (ids.empty()) { std::fprintf(stderr, "--bench-window needs --ids or --prompts\n"); return 2; }
        std::vector<int> ns = parse_ids(o.bench_win);
        const int reps = std::max(1, o.reps);
        int maxn = 2;
        for (int n : ns) maxn = std::max(maxn, n);
        const int G = (reps + 3) * maxn + 8;
        auto prefill = [&](int& cur) -> bool {
            eng.reset();
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) return false;
                done += n;
            }
            return true;
        };
        int cur = -1;
        if (!prefill(cur)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
        std::vector<int> g;
        g.push_back(cur);
        for (int i = 1; i < G; ++i) {
            int nxt = -1;
            if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "bench forward: %s\n", err.c_str()); return 1; }
            cur = nxt;
            g.push_back(cur);
        }
        {   // plain decode time of the same tokens, for the ratio
            if (!prefill(cur)) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            int nxt = -1;
            for (int i = 0; i < 64; ++i) { if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) return 1; cur = nxt; }
            std::printf("bench: plain decode step %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0);
        }
        for (int n : ns) {
            if (n < 2 || n > 64 || !eng.window_ok(n)) { std::printf("bench: window N=%d not available\n", n); continue; }
            if (!prefill(cur)) return 1;
            size_t at = 0;   // g[at] is the token the next window starts with
            double tot = 0;
            int timed = 0, full = 0;
            for (int r = 0; r < reps + 2; ++r) {
                if (at + n >= g.size()) break;
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.spec_launch(g.data() + at, n, err)) { std::fprintf(stderr, "bench window: %s\n", err.c_str()); return 1; }
                cudaStreamSynchronize(eng.stream());
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int keep = 0;
                cudaMemcpy(&keep, eng.spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost);
                eng.spec_finish(keep);
                at += static_cast<size_t>(std::max(1, keep));
                if (r >= 2) { tot += ms; ++timed; full += keep == n; }
            }
            std::printf("bench: window N=%d: %.3f ms per window over %d windows (%d fully accepted)\n", n, timed ? tot / timed : 0.0, timed, full);
        }
        return 0;
    }
    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = o.max_ctx;
        if (!o.causal_projection.empty()) {
            std::ifstream pf(o.causal_projection);
            if (!pf) { std::fprintf(stderr, "causal-projection: cannot open %s\n", o.causal_projection.c_str()); return 1; }
            int rank = 0, feats = 0, mode = 0;
            if (!(pf >> rank >> feats) || rank <= 0 || feats <= 0 || rank > 64 || feats > 256) { std::fprintf(stderr, "causal-projection: bad header\n"); return 1; }
            std::string mstr;
            if (pf >> mstr) {
                char* mend = nullptr; long mv = std::strtol(mstr.c_str(), &mend, 10);
                if (!mend || *mend != '\0' || mv < 0 || mv > 1) { std::fprintf(stderr, "causal-projection: bad mode\n"); return 1; }
                mode = static_cast<int>(mv);
            }
            if (mode == 1 && feats != 32) { std::fprintf(stderr, "causal-projection: mode1 requires features=32\n"); return 1; }
            std::vector<float> W(static_cast<size_t>(rank) * static_cast<size_t>(feats));
            for (size_t i = 0; i < W.size(); ++i) if (!(pf >> W[i])) { std::fprintf(stderr, "causal-projection: short matrix\n"); return 1; }
            sc.causal_rank = rank; sc.causal_features = feats; sc.causal_mode = mode; sc.causal_W = std::move(W);
            std::fprintf(stderr, "q4lite serve: causal projection loaded rank=%d features=%d mode=%d (%s)\n", rank, feats, mode, o.causal_projection.c_str());
        }
        if (!o.causal_proof.empty()) {
            std::string perr;
            if (!strata::q4lite::causal_proof_load(o.causal_proof, perr)) { std::fprintf(stderr, "%s\n", perr.c_str()); return 1; }
            sc.causal_proof_required = true;
            std::fprintf(stderr, "q4lite serve: causal proof ledger loaded (%s)\n", o.causal_proof.c_str());
        }
        if (!o.causal_utility.empty()) {
            auto parse_hex = [](const std::string& s, unsigned long long& out) -> bool {
                if (s.empty() || s.size() > 16) return false;
                char* e = nullptr; out = std::strtoull(s.c_str(), &e, 16);
                return e && *e == '\0';
            };
            unsigned long long mh = 0, ph = 0, th = 0;
            if (!parse_hex(o.causal_model_hash, mh) || !parse_hex(o.causal_ple_hash, ph) || !parse_hex(o.causal_tok_hash, th)) {
                std::fprintf(stderr, "causal-utility-ledger: requires valid --causal-model-hash/--causal-ple-hash/--causal-tokenizer-hash hex\n"); return 1;
            }
            std::string uerr;
            if (!strata::q4lite::causal_exp_load(o.causal_utility, mh, ph, th, uerr)) { std::fprintf(stderr, "%s\n", uerr.c_str()); return 1; }
            sc.causal_utility_required = true;
            std::fprintf(stderr, "q4lite serve: causal utility ledger loaded threshold=%.6g (bound model=%016llx ple=%016llx tok=%016llx)\n",
                         static_cast<double>(strata::q4lite::causal_exp_threshold()), mh, ph, th);
        }
        sc.loop_passes = eo.loop_passes;
        sc.chunk = o.max_tokens;
        sc.layers = model.cfg.n_layers;
        sc.vocab = V;
        sc.vram_ranks = model.experts_vram / std::max(1, model.cfg.n_layers);   // per layer on average (Mode A: all 256)
        sc.host_ranks = model.experts_host / std::max(1, model.cfg.n_layers);
        sc.tier = model.experts_host ? "B" : "A";
        {   // expected expert bytes the kernels read from pinned host memory per decoded token: top_k experts x layers x (host share) x mean slab
            const double share = model.expert_bytes ? static_cast<double>(model.expert_host_bytes) / static_cast<double>(model.expert_bytes) : 0.0;
            const double mean_slab = model.expert_bytes ? static_cast<double>(model.expert_bytes) / (static_cast<double>(model.cfg.n_layers) * model.cfg.n_exp) : 0.0;
            sc.h2d_mb_per_tok = share * model.cfg.top_k * model.cfg.n_layers * mean_slab / 1048576.0;
            char xb[160];
            std::snprintf(xb, sizeof xb, " vram_experts=%d host_experts=%d embed_host=%d", model.experts_vram, model.experts_host, model.h_embed ? 1 : 0);
            sc.extra_info = xb;
        }
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.model_base = o.model;
        const size_t sl = sc.model_base.find_last_of("/\\");
        if (sl != std::string::npos) sc.model_base = sc.model_base.substr(sl + 1);
        for (char& ch : sc.model_base) if (ch == ' ') ch = '_';
        if (use_mtp) {
            sc.mtp = &mtp;
            // owner/gpu-rdna23: STRATA_RDNA23 spec-K / lookup overrides (HIP RX 7900 XT / RX 6700 XT only);
            // owner/gpu-rtxpro6000: the NVIDIA spec boost (bw::spec_boost_on). Off by default, each on its own cards.
            int eff_k = o.spec;
            if (gpu::rdna23_mtp_on(o.device)) {
                if (const char* sk = std::getenv("STRATA_RDNA23_SPEC_K"); sk && sk[0]) eff_k = std::atoi(sk);
                else if (eff_k == 2 && model.experts_host > 0) eff_k = 3;
            }
            int eff_spec = std::min(8, std::max(1, eff_k));
            float eff_tau = o.mtp_conf;
            if (bw::spec_boost_on(o.device) && eff_spec >= 2 && eff_spec < 4 && eff_tau <= 0.0f && eng.window_ok(5)) {
                eff_spec = 4;
                eff_tau = 0.25f;
            }
            sc.spec_k = eff_spec;
            sc.lookup.min_match = o.lookup;
            sc.lookup.max_t = o.lookup_max_t;
            if (gpu::rdna23_mtp_on(o.device) && !o.lookup_set) {
                const char* lk = std::getenv("STRATA_RDNA23_LOOKUP");
                if (!(lk && lk[0] == '0')) {
                    sc.lookup.min_match = (lk && lk[0]) ? std::max(1, std::atoi(lk)) : 3;
                    sc.lookup.max_t = std::min(16, std::max(sc.lookup.max_t, 9));
                    sc.lookup.warm = false;
                }
            }
            sc.lookup.digit0 = o.num_digit0;
            sc.lookup.cons_single = o.lookup_cons;
            sc.lookup.mtp_tau = eff_tau;
            if (eff_tau > 0.0f) sc.lookup.max_t = std::max(sc.lookup.max_t, sc.spec_k + 1);
        }
        if (use_df2) {
            sc.dflash2 = &df2;
            sc.df2_runner = &df2_runner;
            sc.df2_tree_n = eff_df2_tree_n;
            sc.draft_conf = eff_draft_conf;
        }
        sc.slots = eng.slots();
        // STRATA_PREFILL_YIELD_TOKENS / --prefill-yield-tokens (opt-in; off = the passes read cfg.chunk tokens, as before)
        sc.prefill_yield_tokens = strata::program::prefill_yield::tokens_setting(o.prefill_yield_tokens, std::getenv("STRATA_PREFILL_YIELD_TOKENS"), std::getenv("STRATA_Q4_ARCH"));
        sc.prefill_yield_exact = strata::program::prefill_yield::exact_setting(std::getenv("STRATA_PREFILL_YIELD_TOKENS_EXACT"));
        if (sc.prefill_yield_tokens > 0 && sc.slots > 1)
            std::fprintf(stderr, "strata-q4-lite: prefill yield: a prompt pass beside decoding slots reads %d tokens (of %d)%s\n",
                         strata::program::prefill_yield::q4_pass_tokens(sc.chunk, sc.prefill_yield_tokens, sc.prefill_yield_exact, true), sc.chunk,
                         sc.prefill_yield_exact ? " (exact: whole chunks)" : "");
        sc.n_embd = model.cfg.D;
        if (vision_on && eng.mm_enabled()) sc.vision = &vision;
        // After an "ERR ..." line the serve loop returns 1, but the reader thread of LineInput is still blocked in getline(std::cin) on the Control's open pipe and holds the stdin lock; the libc exit() that
        // follows a return from main takes that lock and never returns (glibc: the process sits in futex_wait for ever, GPU idle, no exit code).  Leave at once instead; the OS frees the card.
        const int serve_rc = sc.slots > 1 ? q4_serve_batch(eng, sc) : q4_serve(eng, sc);   // --parallel N: continuous batching (q4_serve_batch.hpp)
        if (serve_rc != 0) {
            std::fflush(stdout);
            std::fflush(stderr);
            if (serve_detail::g_out) std::fflush(serve_detail::g_out);
            std::_Exit(serve_rc);
        }
        return serve_rc;
    }
    if (o.par_test && !o.prompts.empty()) {   // --parallel P --par-test --prompts FILE --gen N: lone runs against the batch slots
        std::vector<std::vector<int>> pl;
        std::ifstream pf(o.prompts);
        std::string ln;
        while (std::getline(pf, ln)) { std::vector<int> v = parse_ids(ln); if (!v.empty()) pl.push_back(std::move(v)); }
        return par_selftest(eng, pl, o.gen, o.max_tokens);
    }
    if (!o.guarded_file.empty()) {
        // ORBIS-JEPA R57: full-state snapshot/restore guarded early-prefix mode (requires --elastic off and
        // --latent-core-steps 2). Two arms (A=[8,12) alpha .25, B=[20,24) alpha 1.0) generate a K-token prefix;
        // training-free layer-39 block geometry score per prefix; the winning arm is restored from its full-state
        // snapshot and continued token-by-token (bit-exact). Modes: higher, lower, alwaysA, alwaysB, selfcheck.
        if (!eo.latent_core) { std::fprintf(stderr, "--guarded-file needs --latent-core-steps >= 2\n"); return 2; }
        const int NG = std::max(1, o.guarded_gen);
        const int K = std::min(std::max(1, o.guarded_prefix), NG);
        const int D = eng.cfg_D(), hc = eng.cfg_hc();
        if (D <= 0 || hc <= 0) { std::fprintf(stderr, "guarded: unknown model D/hc\n"); return 1; }
        const size_t HD = static_cast<size_t>(D) * static_cast<size_t>(hc);
        std::vector<std::vector<int>> plist;
        {
            std::ifstream pf(o.guarded_file);
            if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.guarded_file.c_str()); return 1; }
            std::string line;
            while (std::getline(pf, line)) { std::vector<int> v = parse_ids(line); if (!v.empty()) plist.push_back(std::move(v)); }
        }
        std::ofstream rout;
        if (!o.guarded_out.empty()) { rout.open(o.guarded_out, std::ios::trunc); if (!rout) { std::fprintf(stderr, "cannot write %s\n", o.guarded_out.c_str()); return 1; } }
        struct GR { std::vector<int> tokens; std::vector<uint8_t> snap; double score = -1e30; bool finished = false; };
        auto accumulate = [&](const float* base, int rows, std::vector<double>& sum, long long& cnt) {
            for (int r = 0; r < rows; ++r) {
                const float* row = base + static_cast<size_t>(r) * HD;
                for (int d = 0; d < D; ++d) {
                    double s = 0.0;
                    for (int h = 0; h < hc; ++h) s += row[static_cast<size_t>(h) * D + d];
                    sum[d] += s / hc;
                }
            }
            cnt += rows;
        };
        auto geom_score = [&](const std::vector<double>& psum, long long pcnt, const std::vector<double>& fsum, long long fcnt) -> double {
            if (pcnt <= 0 || fcnt <= 0) return -1e30;
            double na = 0.0, nb = 0.0, dot = 0.0;
            for (int d = 0; d < D; ++d) {
                const double p = psum[d] / pcnt, f = fsum[d] / fcnt, df = f - p;
                dot += df * p; na += df * df; nb += p * p;
            }
            return dot / std::max(1e-12, std::sqrt(na * nb));
        };
        auto prefill_prompt = [&](const std::vector<int>& prompt, int rs, int re, float alpha, int& cur) -> bool {
            eng.reset();
            eng.set_latent_active(true);
            eng.set_latent_range(rs, re);
            eng.set_latent_alpha(alpha);
            const int P = static_cast<int>(prompt.size());
            int done = 0;
            while (done < P) {
                const int n = std::min(eo.max_tokens, P - done);
                const bool last = (done + n == P);
                if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "guarded prefill: %s\n", err.c_str()); return false; }
                done += n;
            }
            return true;
        };
        auto run_prefix = [&](int rs, int re, float alpha, const std::vector<int>& prompt, GR& out) -> bool {
            eng.reset();
            eng.set_latent_active(true);
            eng.set_latent_range(rs, re);
            eng.set_latent_alpha(alpha);
            const int P = static_cast<int>(prompt.size());
            std::vector<double> psum(static_cast<size_t>(D), 0.0), fsum(static_cast<size_t>(D), 0.0);
            long long pcnt = 0, fcnt = 0;
            int cur = -1, done = 0;
            while (done < P) {
                const int n = std::min(eo.max_tokens, P - done);
                const bool last = (done + n == P);
                if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "guarded prefill: %s\n", err.c_str()); return false; }
                std::vector<float> st;
                if (!eng.last_streams(st, n, err)) { std::fprintf(stderr, "guarded streams: %s\n", err.c_str()); return false; }
                accumulate(st.data(), n, psum, pcnt);
                if (last) accumulate(st.data() + static_cast<size_t>(n - 1) * HD, 1, fsum, fcnt);
                done += n;
            }
            out.tokens.clear(); out.tokens.push_back(cur);
            bool stop = (cur == 248046 || cur == 248044);
            for (int i = 1; i < K && !stop; ++i) {
                int nxt = -1;
                if (!eng.forward(&out.tokens.back(), 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "guarded step: %s\n", err.c_str()); return false; }
                std::vector<float> st;
                if (!eng.last_streams(st, 1, err)) { std::fprintf(stderr, "guarded streams: %s\n", err.c_str()); return false; }
                const bool is_stop = (nxt == 248046 || nxt == 248044);
                if (!is_stop) accumulate(st.data(), 1, fsum, fcnt);
                out.tokens.push_back(nxt);
                if (is_stop) { stop = true; break; }
            }
            out.finished = stop;
            out.score = geom_score(psum, pcnt, fsum, fcnt);
            if (!stop) {
                if (!eng.snapshot_state(out.snap, err)) { std::fprintf(stderr, "guarded snapshot: %s\n", err.c_str()); return false; }
            }
            return true;
        };
        auto continue_restored = [&](GR& g, int rs, int re, float alpha) -> bool {
            if (g.finished) return true;
            eng.set_latent_active(true);
            eng.set_latent_range(rs, re);
            eng.set_latent_alpha(alpha);
            if (!eng.restore_state(g.snap, err)) { std::fprintf(stderr, "guarded restore: %s\n", err.c_str()); return false; }
            while (static_cast<int>(g.tokens.size()) < NG) {
                int nxt = -1;
                if (!eng.forward(&g.tokens.back(), 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "guarded cont: %s\n", err.c_str()); return false; }
                const bool is_stop = (nxt == 248046 || nxt == 248044);
                g.tokens.push_back(nxt);
                if (is_stop) { g.finished = true; break; }
            }
            return true;
        };
        auto run_full = [&](int rs, int re, float alpha, const std::vector<int>& prompt, std::vector<int>& toks) -> bool {
            int cur = -1;
            if (!prefill_prompt(prompt, rs, re, alpha, cur)) return false;
            toks.clear(); toks.push_back(cur);
            bool stop = (cur == 248046 || cur == 248044);
            while (!stop && static_cast<int>(toks.size()) < NG) {
                int nxt = -1;
                if (!eng.forward(&toks.back(), 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "guarded full step: %s\n", err.c_str()); return false; }
                toks.push_back(nxt);
                if (nxt == 248046 || nxt == 248044) stop = true;
            }
            return true;
        };
        const int rsA = 8, reA = 12; const float alA = 0.25f;
        const int rsB = 20, reB = 24; const float alB = 1.0f;
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& prompt = plist[pi];
            const int P = static_cast<int>(prompt.size());
            if (P < 1) continue;
            if (o.guarded_mode == "selfcheck") {
                GR ga;
                std::vector<int> full;
                if (!run_full(rsA, reA, alA, prompt, full)) return 1;
                if (!run_prefix(rsA, reA, alA, prompt, ga)) return 1;
                const size_t pre_n = ga.tokens.size();
                if (!continue_restored(ga, rsA, reA, alA)) return 1;
                const bool parity = (ga.tokens == full);
                std::ostream& os = rout ? static_cast<std::ostream&>(rout) : std::cout;
                os << "{\"prompt_index\":" << pi << ",\"prompt_tokens\":" << P << ",\"K\":" << K << ",\"mode\":\"selfcheck\",\"prefix_tokens\":" << pre_n
                   << ",\"parity\":" << (parity ? "true" : "false") << ",\"tokens\":[";
                for (size_t i = 0; i < ga.tokens.size(); ++i) os << (i ? "," : "") << ga.tokens[i];
                os << "],\"full_tokens\":[";
                for (size_t i = 0; i < full.size(); ++i) os << (i ? "," : "") << full[i];
                os << "],\"snapshot_bytes\":" << ga.snap.size() << "}\n";
                os.flush();
                continue;
            }
            GR ga, gb;
            if (!run_prefix(rsA, reA, alA, prompt, ga)) return 1;
            if (!run_prefix(rsB, reB, alB, prompt, gb)) return 1;
            int win = 0;
            if (o.guarded_mode == "alwaysA") win = 0;
            else if (o.guarded_mode == "alwaysB") win = 1;
            else if (o.guarded_mode == "lower") win = (gb.score < ga.score) ? 1 : 0;
            else win = (gb.score > ga.score) ? 1 : 0;   // higher / default
            GR& gw = (win == 1) ? gb : ga;
            const size_t pre_n = gw.tokens.size();
            if (!continue_restored(gw, win == 1 ? rsB : rsA, win == 1 ? reB : reA, win == 1 ? alB : alA)) return 1;
            std::ostream& os = rout ? static_cast<std::ostream&>(rout) : std::cout;
            os << "{\"prompt_index\":" << pi << ",\"prompt_tokens\":" << P << ",\"K\":" << K << ",\"mode\":\"" << o.guarded_mode
               << "\",\"scores\":[" << ga.score << "," << gb.score << "],\"winner\":\"" << (win == 1 ? "B" : "A")
               << "\",\"prefix_tokens\":" << pre_n << ",\"tokens\":[";
            for (size_t i = 0; i < gw.tokens.size(); ++i) os << (i ? "," : "") << gw.tokens[i];
            os << "],\"snapshot_bytes\":" << gw.snap.size() << "}\n";
            os.flush();
        }
        return 0;
    }
    if (!o.navigate_path_file.empty()) {
        // ORBIS-JEPA R53: multi-branch causal probe at the residual/attention/MLP re-entry path with REAL
        // state snapshot/rollback (verify-mode checkpoint). Per decode token two internal paths (same layer
        // range, different re-entry alpha) are probed provisionally from the same committed state; the
        // causal ORBIS-PREDICT goal z_hat = 0.5*(z_mtp + z_pre) yields an energy for each branch; the lower
        // energy branch is committed via rollback/commit, the other is discarded (no state averaging).
        if (!use_mtp) { std::fprintf(stderr, "--navigate-path-file needs --mtp MTP.strata\n"); return 2; }
        if (!eo.latent_core) { std::fprintf(stderr, "--navigate-path-file needs --latent-core-steps >= 2\n"); return 2; }
        const int NG = std::max(1, o.navigate_gen);
        const float alo = o.navigate_path_alpha_low, ahi = o.navigate_path_alpha_high;
        const std::string& md = o.navigate_path_mode;
        const bool nav_p1 = o.navigate_pass1;   // R77: keep pass-1 latent-core active in navigate branches
        const bool wrongctx = (md == "wrongctx_min_energy" || md == "wrongctx");
        std::vector<std::vector<int>> plist;
        std::ifstream pf(o.navigate_path_file);
        if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.navigate_path_file.c_str()); return 1; }
        std::string line;
        while (std::getline(pf, line)) { std::vector<int> v = parse_ids(line); if (!v.empty()) plist.push_back(std::move(v)); }
        std::ofstream rout;
        if (!o.navigate_path_out.empty()) { rout.open(o.navigate_path_out, std::ios::trunc); if (!rout) { std::fprintf(stderr, "cannot write %s\n", o.navigate_path_out.c_str()); return 1; } }
        std::vector<float> prev_prompt_zpre;
        if (md.rfind("r70_", 0) == 0 || md.rfind("r74_head_", 0) == 0 || md.rfind("r75_proj_", 0) == 0) {
            // ORBIS-JEPA R70/R71: analytic non-trained generator (R67 causal-graph damping on the extra pass,
            // supplied via --intervene TAG:LAYER:dampP:0:1) + PREDICT -> ENERGY -> NAVIGATE with A0 fallback
            // and snapshot/rollback commit. Branch 0 = A0 stock (latent inactive); branch 1 = generator.
            auto r70_metrics = [](const std::vector<float>& z, const std::vector<float>& g, double& e, double& cs) {
                double dif = 0.0, ng = 0.0, na = 0.0, dot = 0.0;
                for (size_t i = 0; i < g.size(); ++i) {
                    const double d = static_cast<double>(z[i]) - static_cast<double>(g[i]);
                    dif += d * d; ng += static_cast<double>(g[i]) * g[i];
                    na += static_cast<double>(z[i]) * z[i]; dot += static_cast<double>(z[i]) * g[i];
                }
                cs = dot / std::max(1e-12, std::sqrt(na * ng));
                e = (ng > 1e-24) ? std::sqrt(dif) / std::sqrt(ng) : std::sqrt(na);
            };
            auto r70_hash = [](unsigned int x) {
                x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
                return (static_cast<float>(x) / 4294967296.0f) * 2.0f - 1.0f;
            };
            const bool sub_mode = (md.rfind("r70_sub_", 0) == 0);
            const bool head_mode = (md.rfind("r74_head_", 0) == 0);   // ORBIS-JEPA R74: frozen-head projected latent energy
            const bool proj_mode = (md.rfind("r75_proj_", 0) == 0);   // ORBIS-JEPA R75: causal-subspace projection correction
            int basis_rank = 0;
            std::vector<float> prev_zpre_r70;
            for (size_t pi = 0; pi < plist.size(); ++pi) {
                const std::vector<int>& prompt = plist[pi];
                const int P = static_cast<int>(prompt.size());
                if (P < 1) continue;
                eng.reset(); mtp.reset(); eng.clear_prehead_goal();
                // R71: pass-0 mode prefills stock (exact A0 prefill); R77 --navigate-pass1
                // prefills with the latent-core extra pass so the pass-1 mixer slots are valid.
                eng.set_latent_active(nav_p1);
                eng.set_intervene_active(false);
                int cur = -1; int done = 0;
                while (done < P) {
                    const int n = std::min(eo.max_tokens, P - done);
                    const bool last = (done + n == P);
                    if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "r70 prefill: %s\n", err.c_str()); return 1; }
                    std::vector<int> nt(n);
                    for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
                    nt[n - 1] = last ? cur : prompt[done + n];
                    if (!mtp.step(eng.streams_dev(), nt.data(), n, done, nullptr, err)) { std::fprintf(stderr, "r70 mtp prefill: %s\n", err.c_str()); return 1; }
                    done += n;
                }
                std::vector<float> zpre;
                if (!eng.last_prehead(zpre, err)) { std::fprintf(stderr, "r70 prehead pre: %s\n", err.c_str()); return 1; }
                // ORBIS-JEPA R73: per-prompt causal response basis. Snapshot the prompt-end state,
                // measure the pre-head displacement of every single R67 site (mask = 1<<k) with the
                // same one-token probe as the first decision step, restore the exact state, then
                // orthonormalise the response vectors (Gram-Schmidt, no training).
                std::vector<std::vector<float>> basis;
                std::vector<std::vector<double>> site_coords;   // R75: coordinates of each site response in the orthonormal basis
                basis_rank = 0;
                if (sub_mode || proj_mode) {
                    std::vector<uint8_t> snap;
                    if (!eng.snapshot_state(snap, err)) { std::fprintf(stderr, "r70 basis snapshot: %s\n", err.c_str()); return 1; }
                    auto basis_probe = [&](unsigned int mask, std::vector<float>& z) -> bool {
                        if (!eng.restore_state(snap, err)) return false;
                        eng.set_latent_active(nav_p1);
                        eng.set_intervene_active(mask != 0);
                        eng.set_intervene_mask(mask);
                        eng.set_intervene_scale(1.0f);
                        for (int kk = 0; kk < eo.inter_n; ++kk) eng.set_intervene_entry_scale(kk, 1.0f);
                        int junk = -1;
                        if (!eng.forward(&cur, 1, 1, nullptr, err, &junk)) return false;
                        return eng.last_prehead(z, err);
                    };
                    std::vector<float> z00;
                    if (!basis_probe(0u, z00)) { std::fprintf(stderr, "r70 basis probe A0: %s\n", err.c_str()); return 1; }
                    std::vector<std::vector<float>> raw;
                    for (int k = 0; k < eo.inter_n; ++k) {
                        std::vector<float> zk;
                        if (!basis_probe(1u << k, zk)) { std::fprintf(stderr, "r70 basis probe site %d: %s\n", k, err.c_str()); return 1; }
                        std::vector<float> d(zk.size());
                        for (size_t i = 0; i < zk.size(); ++i) d[i] = zk[i] - z00[i];
                        raw.push_back(std::move(d));
                    }
                    if (!eng.restore_state(snap, err)) { std::fprintf(stderr, "r70 basis restore: %s\n", err.c_str()); return 1; }
                    eng.set_intervene_active(false);
                    eng.set_intervene_mask(0xFFFFu);
                    eng.set_intervene_scale(1.0f);
                    for (auto& v : raw) {
                        double n0 = 0.0; for (float x : v) n0 += static_cast<double>(x) * x;
                        const double n0s = std::sqrt(n0);
                        if (n0s < 1e-6) continue;
                        for (const auto& b : basis) {
                            double dot = 0.0; for (size_t i = 0; i < v.size(); ++i) dot += static_cast<double>(v[i]) * b[i];
                            for (size_t i = 0; i < v.size(); ++i) v[i] -= static_cast<float>(dot * b[i]);
                        }
                        double n = 0.0; for (float x : v) n += static_cast<double>(x) * x;
                        const double nn = std::sqrt(n);
                        if (nn < 0.01 * n0s) continue;
                        for (float& x : v) x = static_cast<float>(x / nn);
                        basis.push_back(v);
                    }
                    basis_rank = static_cast<int>(basis.size());
                    if (proj_mode) {
                        site_coords.assign(raw.size(), std::vector<double>(basis.size(), 0.0));
                        for (size_t k = 0; k < raw.size(); ++k)
                            for (size_t j = 0; j < basis.size(); ++j) {
                                double dot = 0.0;
                                for (size_t i = 0; i < raw[k].size(); ++i) dot += static_cast<double>(raw[k][i]) * basis[j][i];
                                site_coords[k][j] = dot;
                            }
                    }
                }
                std::vector<double> prev_dC;
                std::vector<double> prev_rC;   // R75: previous token's subspace residual (shuffled control)
                std::vector<double> prev_dH;
                std::vector<int> tokens; tokens.push_back(cur);
                std::vector<int> chosen, tok0, tok1;
                std::vector<double> e0v, e1v, c0v, c1v, align_v;
                std::vector<float> alpha_v;
                int prev = cur;
                std::vector<float> zprev = zpre;
                std::vector<float> prev_d;   // R72: previous step's causal displacement (shuffled-direction control)
                for (int step = 1; step < NG; ++step) {
                    if (tokens.back() == 248046 || tokens.back() == 248044) break;
                    if (md == "r70_plain") {
                        // off/plain reference: stock 1-pass branch WITHOUT probe/snapshot machinery
                        int tc = -1;
                        eng.set_latent_active(false);
                        eng.set_intervene_active(false);
                        if (!eng.forward(&prev, 1, 1, nullptr, err, &tc)) { std::fprintf(stderr, "r70 plain forward: %s\n", err.c_str()); return 1; }
                        std::vector<float> zc;
                        if (!eng.last_prehead(zc, err)) { std::fprintf(stderr, "r70 plain prehead: %s\n", err.c_str()); return 1; }
                        prev = tc; zprev = zpre; zpre = zc; tokens.push_back(tc);
                        if (tc == 248046 || tc == 248044) break;
                        continue;
                    }
                    std::vector<float> zmtp;
                    if (!mtp.prehead_to_host(mtp.last_n() - 1, zmtp, err)) { std::fprintf(stderr, "r70 mtp prehead: %s\n", err.c_str()); return 1; }
                    std::vector<float> goal(zpre.size());
                    if (md == "r70_min_energy" || md == "r70_always_gen" || md == "r70_always_a0" || md == "r70_offzero" ||
                        md == "r70_dose_avg" || md == "r70_dose_shuffled" || md == "r70_sub_avg" || md == "r70_sub_shuffled" ||
                        md == "r74_head_avg" || md == "r74_head_shuffled" ||
                        md == "r75_proj_avg" || md == "r75_proj_shuffled") {
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + zpre[i]);
                    } else if (md == "r70_persistence" || md == "r70_dose_persistence" || md == "r70_sub_persistence" ||
                               md == "r74_head_persistence" || md == "r75_proj_persistence") {
                        goal = zpre;
                    } else if (md == "r70_extrapolation" || md == "r70_dose_extrapolation" || md == "r70_sub_extrapolation" ||
                               md == "r74_head_extrapolation" || md == "r75_proj_extrapolation") {
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = 2.0f * zpre[i] - zprev[i];
                    } else if (md == "r70_wrongctx") {
                        const std::vector<float>& cw = prev_zpre_r70.empty() ? zpre : prev_zpre_r70;
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + cw[i]);
                    } else if (md == "r70_zero" || md == "r70_dose_zero" || md == "r70_sub_zero" || md == "r74_head_zero" || md == "r75_proj_zero") {
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.0f;
                    } else if (md == "r70_random" || md == "r70_dose_random" || md == "r70_sub_random" || md == "r74_head_random" || md == "r75_proj_random") {
                        double nrm = 0.0;
                        for (float v : zpre) nrm += static_cast<double>(v) * v;
                        nrm = std::sqrt(nrm);
                        const unsigned int s0 = 0x9e3779b9U ^ (static_cast<unsigned int>(pi * 100003 + step) * 0x85ebca6bU);
                        double acc = 0.0;
                        for (size_t i = 0; i < goal.size(); ++i) {
                            const unsigned int b = s0 ^ (static_cast<unsigned int>(i) * 0x9e3779b9U);
                            const float a = r70_hash(b) + r70_hash(b ^ 0x5bd1e995U) + r70_hash(b ^ 0x27d4eb2fU);
                            goal[i] = a; acc += static_cast<double>(a) * a;
                        }
                        const double sc = nrm / std::max(1e-12, std::sqrt(acc));
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = static_cast<float>(goal[i] * sc);
                    } else {
                        for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + zpre[i]);
                    }
                    int t0 = -1, t1 = -1;
                    std::vector<float> z0, z1;
                    if (!eng.probe_begin(err)) { std::fprintf(stderr, "r70 probe begin: %s\n", err.c_str()); return 1; }
                    eng.set_latent_active(nav_p1);
                    eng.set_intervene_active(false);   // branch 0: stock pass-0 (or pass-1 no-generator when --navigate-pass1)
                    if (!eng.probe_run(&prev, 1, &t0, err)) { std::fprintf(stderr, "r70 probe A0: %s\n", err.c_str()); return 1; }
                    if (!eng.last_prehead(z0, err)) { std::fprintf(stderr, "r70 prehead A0: %s\n", err.c_str()); return 1; }
                    eng.set_latent_active(nav_p1);
                    eng.set_intervene_active(true);    // branch 1: GEN = pass-0 (or pass-1) with R67 damping
                    if (!eng.probe_run(&prev, 1, &t1, err)) { std::fprintf(stderr, "r70 probe GEN: %s\n", err.c_str()); return 1; }
                    if (!eng.last_prehead(z1, err)) { std::fprintf(stderr, "r70 prehead GEN: %s\n", err.c_str()); return 1; }
                    double e0 = 0.0, e1 = 0.0, c0 = 0.0, c1 = 0.0;
                    r70_metrics(z0, goal, e0, c0); r70_metrics(z1, goal, e1, c1);
                    std::vector<float> wuse;
                    std::vector<double> rC_cur;
                    double proj_normg = 1.0;
                    int ch = 0;
                    float alpha = 1.0f;
                    double align_cos = 0.0;
                    if (sub_mode) {
                        // ORBIS-JEPA R73: Causal-Subspace Latent Energy. Project the residual g - z0 and
                        // the branch displacement d on the orthonormal per-prompt causal response basis B:
                        //   E_C(z) = ||B(z-g)|| / ||Bg||,  alpha_C = clip((d_C . r_C)/||d_C||^2, 0, 2).
                        const int R = static_cast<int>(basis.size());
                        if (R == 0) { alpha = 0.0f; ch = 0; }
                        else {
                            const size_t D = z0.size();
                            double pg2 = 0.0;
                            for (int j = 0; j < R; ++j) {
                                double bg = 0.0;
                                for (size_t i = 0; i < D; ++i) bg += static_cast<double>(basis[j][i]) * goal[i];
                                pg2 += bg * bg;
                            }
                            std::vector<double> rC(R, 0.0), dC(R, 0.0);
                            double e0s = 0.0, e1s = 0.0;
                            for (int j = 0; j < R; ++j) {
                                double c0j = 0.0, c1j = 0.0, rj = 0.0, dj = 0.0;
                                for (size_t i = 0; i < D; ++i) {
                                    const double b = basis[j][i];
                                    c0j += b * (static_cast<double>(z0[i]) - goal[i]);
                                    c1j += b * (static_cast<double>(z1[i]) - goal[i]);
                                    rj += b * (static_cast<double>(goal[i]) - z0[i]);
                                    dj += b * (static_cast<double>(z1[i]) - z0[i]);
                                }
                                e0s += c0j * c0j; e1s += c1j * c1j; rC[j] = rj; dC[j] = dj;
                            }
                            const double normg = std::sqrt(std::max(1e-24, pg2));
                            e0 = std::sqrt(e0s) / normg; e1 = std::sqrt(e1s) / normg;
                            if (static_cast<int>(prev_dC.size()) != R) prev_dC.assign(R, 0.0);
                            const std::vector<double>& du = (md == "r70_sub_shuffled") ? prev_dC : dC;
                            double dd = 0.0, dr = 0.0, nr = 0.0;
                            for (int j = 0; j < R; ++j) { dd += du[j] * du[j]; dr += du[j] * rC[j]; nr += rC[j] * rC[j]; }
                            align_cos = dr / std::max(1e-12, std::sqrt(dd * nr));
                            if (dd > 1e-12 && dr > 0.0) { double a = dr / dd; if (a > 2.0) a = 2.0; alpha = static_cast<float>(a); }
                            else alpha = 0.0f;
                            ch = (alpha > 0.05f) ? 1 : 0;
                            prev_dC = dC;
                        }
                    }
                    else if (head_mode) {
                        // ORBIS-JEPA R74: frozen-head projected latent energy. l(z) = centered logits W z;
                        //   E_H(z) = ||l(z)-l(g)|| / ||l(g)||,  alpha_H = clip((dH.rH)/||dH||^2, 0, 2).
                        std::vector<float> l0, l1, lg;
                        if (!eng.prehead_logits(z0.data(), l0, err) || !eng.prehead_logits(z1.data(), l1, err) ||
                            !eng.prehead_logits(goal.data(), lg, err)) {
                            std::fprintf(stderr, "r74 head logits: %s\n", err.c_str()); return 1;
                        }
                        const size_t V = l0.size();
                        double m0 = 0.0, m1 = 0.0, mg = 0.0;
                        for (size_t i = 0; i < V; ++i) { m0 += l0[i]; m1 += l1[i]; mg += lg[i]; }
                        m0 /= static_cast<double>(V); m1 /= static_cast<double>(V); mg /= static_cast<double>(V);
                        double e0s = 0.0, e1s = 0.0, gs = 0.0;
                        std::vector<double> dH(V, 0.0), rH(V, 0.0);
                        for (size_t i = 0; i < V; ++i) {
                            const double a0 = static_cast<double>(l0[i]) - m0;
                            const double a1 = static_cast<double>(l1[i]) - m1;
                            const double ag = static_cast<double>(lg[i]) - mg;
                            const double r0 = a0 - ag, r1 = a1 - ag;
                            e0s += r0 * r0; e1s += r1 * r1; gs += ag * ag;
                            dH[i] = a1 - a0;
                            rH[i] = ag - a0;
                        }
                        const double normg = std::sqrt(std::max(1e-24, gs));
                        e0 = std::sqrt(e0s) / normg; e1 = std::sqrt(e1s) / normg;
                        if (prev_dH.size() != V) prev_dH.assign(V, 0.0);
                        const bool use_prev = (md == "r74_head_shuffled");
                        double dd = 0.0, dr = 0.0, nr = 0.0;
                        for (size_t i = 0; i < V; ++i) {
                            const double dv = use_prev ? prev_dH[i] : dH[i];
                            dd += dv * dv; dr += dv * rH[i]; nr += rH[i] * rH[i];
                        }
                        align_cos = dr / std::max(1e-12, std::sqrt(dd * nr));
                        if (dd > 1e-12 && dr > 0.0) { double a = dr / dd; if (a > 2.0) a = 2.0; alpha = static_cast<float>(a); }
                        else alpha = 0.0f;
                        ch = (alpha > 0.05f) ? 1 : 0;
                        prev_dH = dH;
                    }
                    else if (proj_mode) {
                        // ORBIS-JEPA R75: causal-subspace projection correction. Target coordinate vector
                        // rC = B(g - z0) is realised by per-site doses w solving C w = rC, where C holds the
                        // coordinates of each single-site causal response d_k in the orthonormal basis B.
                        const int R = static_cast<int>(basis.size());
                        const int K = static_cast<int>(site_coords.size());
                        if (R == 0 || K == 0) { ch = 0; alpha = 0.0f; e0 = e1 = 0.0; }
                        else {
                            const size_t D = z0.size();
                            double pg2 = 0.0;
                            for (int j = 0; j < R; ++j) {
                                double bg = 0.0;
                                for (size_t i = 0; i < D; ++i) bg += static_cast<double>(basis[j][i]) * goal[i];
                                pg2 += bg * bg;
                            }
                            proj_normg = std::sqrt(std::max(1e-24, pg2));
                            std::vector<double> rC(R, 0.0);
                            for (int j = 0; j < R; ++j)
                                for (size_t i = 0; i < D; ++i)
                                    rC[j] += static_cast<double>(basis[j][i]) * (static_cast<double>(goal[i]) - z0[i]);
                            rC_cur = rC;
                            double e0s = 0.0; for (int j = 0; j < R; ++j) e0s += rC[j] * rC[j];
                            e0 = std::sqrt(e0s) / proj_normg;
                            e1 = e0;
                            if (md == "r75_proj_shuffled" && static_cast<int>(prev_rC.size()) == R) {
                                rC = prev_rC;
                            } else if (md == "r75_proj_shuffled") {
                                std::fill(rC.begin(), rC.end(), 0.0);
                            }
                            // R75 repair: solve the box-constrained ridge objective by cyclic
                            // coordinate descent, not clipping an unconstrained coupled solution.
                            std::vector<double> w(K, 0.0), residual = rC;
                            double trace = 0.0;
                            bool valid = (K == eo.inter_n);
                            for (int k = 0; k < K; ++k)
                                for (int j = 0; j < R; ++j) {
                                    const double v = site_coords[k][j];
                                    valid = valid && std::isfinite(v);
                                    trace += v*v;
                                }
                            for (double v : residual) valid = valid && std::isfinite(v);
                            valid = valid && std::isfinite(trace);
                            const double ridge = 1e-10 * std::max(1.0, trace);
                            bool converged = false;
                            if (valid) for (int sweep = 0; sweep < 512; ++sweep) {
                                for (int k = 0; k < K; ++k) {
                                    double diag = ridge, grad = -ridge*w[k];
                                    for (int j = 0; j < R; ++j) {
                                        const double v = site_coords[k][j];
                                        diag += v*v; grad += v*residual[j];
                                    }
                                    const double next = std::max(-2.0, std::min(2.0, w[k]+grad/diag));
                                    const double delta = next-w[k];
                                    for (int j = 0; j < R; ++j) residual[j] -= site_coords[k][j]*delta;
                                    w[k] = next;
                                }
                                double violation = 0.0;
                                for (int k = 0; k < K; ++k) {
                                    double diag = ridge, grad = -ridge*w[k];
                                    for (int j = 0; j < R; ++j) {
                                        const double v = site_coords[k][j];
                                        diag += v*v; grad += v*residual[j];
                                    }
                                    const double projected = std::max(-2.0, std::min(2.0, w[k]+grad/diag));
                                    violation = std::max(violation, std::fabs(projected-w[k]));
                                }
                                if (violation <= 1e-7) { converged = true; break; }
                            }
                            wuse.assign(eo.inter_n, 0.0f);
                            double maxabs = 0.0;
                            if (valid && converged) for (int k = 0; k < K; ++k) {
                                wuse[k] = static_cast<float>(w[k]);
                                maxabs = std::max(maxabs, std::fabs(w[k]));
                            }
                            alpha = static_cast<float>(maxabs);
                            ch = (alpha > 0.05f) ? 1 : 0;
                        }
                    }
                    else if (md == "r70_always_gen") ch = 1;
                    else if (md == "r70_always_a0") ch = 0;   // forced A0 branch (rollback parity control)
                    else if (md.rfind("r70_dose_", 0) == 0) {
                        // ORBIS-JEPA R72: causal-response-aligned closed-form dose. d = z_GEN - z_A0 is the
                        // causal displacement of the R67 damping direction; r = goal - z_A0 the PREDICT residual.
                        // alpha = clip(d.r / ||d||^2, 0, 2) minimises ||z_A0 + alpha*d - goal||^2 along that line.
                        std::vector<float> dvec(z0.size());
                        for (size_t i = 0; i < z0.size(); ++i) dvec[i] = z1[i] - z0[i];
                        const bool use_prev = (md == "r70_dose_shuffled");
                        double dd = 0.0, dr = 0.0, nd = 0.0, nr = 0.0;
                        for (size_t i = 0; i < z0.size(); ++i) {
                            const double dv = use_prev ? (i < prev_d.size() ? static_cast<double>(prev_d[i]) : 0.0)
                                                       : static_cast<double>(dvec[i]);
                            const double rv = static_cast<double>(goal[i]) - static_cast<double>(z0[i]);
                            dd += dv * dv; dr += dv * rv; nd += dv * dv; nr += rv * rv;
                        }
                        align_cos = dr / std::max(1e-12, std::sqrt(nd * nr));
                        if (dd > 1e-12 && dr > 0.0) { double a = dr / dd; if (a > 2.0) a = 2.0; alpha = static_cast<float>(a); }
                        else alpha = 0.0f;
                        ch = (alpha > 0.05f) ? 1 : 0;   // A0 fallback when the causal step is negligible/unhelpful
                        prev_d = dvec;
                    }
                    else ch = (e1 < e0 - 1e-12) ? 1 : 0;   // min energy, tie -> A0 fallback
                    int tc = -1;
                    std::vector<float> zc;
                    if (ch == 1) {
                        eng.set_latent_active(nav_p1);
                        eng.set_intervene_active(true);
                        if (proj_mode) {
                            eng.set_intervene_scale(1.0f);
                            for (int k = 0; k < eo.inter_n; ++k) eng.set_intervene_entry_scale(k, (k < static_cast<int>(wuse.size())) ? wuse[k] : 1.0f);
                        } else eng.set_intervene_scale(alpha);
                        if (!eng.probe_run(&prev, 1, &tc, err)) { std::fprintf(stderr, "r70 probe chosen GEN: %s\n", err.c_str()); return 1; }
                        if (proj_mode) { for (int k = 0; k < eo.inter_n; ++k) eng.set_intervene_entry_scale(k, 1.0f); }
                        eng.set_intervene_scale(1.0f);
                    } else {
                        eng.set_latent_active(nav_p1);
                        eng.set_intervene_active(false);
                        if (!eng.probe_run(&prev, 1, &tc, err)) { std::fprintf(stderr, "r70 probe chosen A0: %s\n", err.c_str()); return 1; }
                    }
                    if (!eng.last_prehead(zc, err)) { std::fprintf(stderr, "r70 prehead chosen: %s\n", err.c_str()); return 1; }
                    if (proj_mode) {
                        if (ch == 1 && !basis.empty()) {
                            double s2 = 0.0;
                            for (const auto& b : basis) {
                                double dot = 0.0;
                                for (size_t i = 0; i < zc.size(); ++i) dot += static_cast<double>(b[i]) * (static_cast<double>(zc[i]) - goal[i]);
                                s2 += dot * dot;
                            }
                            e1 = std::sqrt(s2) / proj_normg;
                        }
                        // Verify the actual nonlinear candidate before committing it.
                        if (ch == 1 && (!std::isfinite(e0) || !std::isfinite(e1) || !(e1 < e0 - 1e-12))) {
                            eng.set_intervene_active(false);
                            if (!eng.probe_run(&prev, 1, &tc, err)) { std::fprintf(stderr, "r75 rollback A0: %s\n", err.c_str()); return 1; }
                            if (!eng.last_prehead(zc, err)) { std::fprintf(stderr, "r75 rollback prehead: %s\n", err.c_str()); return 1; }
                            ch = 0; alpha = 0.0f; e1 = e0;
                        }
                        align_cos = (e0 - e1) / std::max(1e-12, e0);   // relative subspace energy reduction (positive = improvement)
                        if (!rC_cur.empty()) prev_rC = rC_cur;
                    }
                    if (!eng.probe_commit(1, err)) { std::fprintf(stderr, "r70 probe commit: %s\n", err.c_str()); return 1; }
                    chosen.push_back(ch); tok0.push_back(t0); tok1.push_back(t1);
                    e0v.push_back(e0); e1v.push_back(e1); c0v.push_back(c0); c1v.push_back(c1);
                    alpha_v.push_back(alpha); align_v.push_back(align_cos);
                    prev = tc; zprev = zpre; zpre = zc; tokens.push_back(tc);
                    if (tc == 248046 || tc == 248044) break;
                    if (!mtp.step(eng.streams_dev(), &tc, 1, P + step - 1, nullptr, err)) { std::fprintf(stderr, "r70 mtp step: %s\n", err.c_str()); return 1; }
                }
                prev_zpre_r70 = zpre;
                std::ostream& os = rout ? static_cast<std::ostream&>(rout) : std::cout;
                os << "{\"prompt_index\":" << pi << ",\"prompt_tokens\":" << P << ",\"mode\":\"" << md << "\"";
                os << ",\"basis_rank\":" << basis_rank;
                os << ",\"tokens\":["; for (size_t i = 0; i < tokens.size(); ++i) os << (i ? "," : "") << tokens[i];
                os << "],\"chosen\":["; for (size_t i = 0; i < chosen.size(); ++i) os << (i ? "," : "") << chosen[i];
                os << "],\"tok_a0\":["; for (size_t i = 0; i < tok0.size(); ++i) os << (i ? "," : "") << tok0[i];
                os << "],\"tok_gen\":["; for (size_t i = 0; i < tok0.size() && i < tok1.size(); ++i) os << (i ? "," : "") << tok1[i];
                os << "],\"energies_a0\":["; for (size_t i = 0; i < e0v.size(); ++i) os << (i ? "," : "") << e0v[i];
                os << "],\"energies_gen\":["; for (size_t i = 0; i < e1v.size(); ++i) os << (i ? "," : "") << e1v[i];
                os << "],\"cosines_a0\":["; for (size_t i = 0; i < c0v.size(); ++i) os << (i ? "," : "") << c0v[i];
                os << "],\"cosines_gen\":["; for (size_t i = 0; i < c1v.size(); ++i) os << (i ? "," : "") << c1v[i];
                os << "],\"alpha\":["; for (size_t i = 0; i < alpha_v.size(); ++i) os << (i ? "," : "") << alpha_v[i];
                os << "],\"align\":["; for (size_t i = 0; i < align_v.size(); ++i) os << (i ? "," : "") << align_v[i];
                os << "]}\n";
                os.flush();
            }
            return 0;
        }
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& prompt = plist[pi];
            const int P = static_cast<int>(prompt.size());
            if (P < 1) continue;
            eng.reset(); mtp.reset(); eng.clear_prehead_goal();
            eng.set_latent_active(true); eng.set_latent_alpha(o.latent_core_alpha);
            int cur = -1; int done = 0;
            while (done < P) {
                const int n = std::min(eo.max_tokens, P - done);
                const bool last = (done + n == P);
                if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "path prefill: %s\n", err.c_str()); return 1; }
                std::vector<int> nt(n);
                for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
                nt[n - 1] = last ? cur : prompt[done + n];
                if (!mtp.step(eng.streams_dev(), nt.data(), n, done, nullptr, err)) { std::fprintf(stderr, "path mtp prefill: %s\n", err.c_str()); return 1; }
                done += n;
            }
            std::vector<float> zpre;
            if (!eng.last_prehead(zpre, err)) { std::fprintf(stderr, "path prehead pre: %s\n", err.c_str()); return 1; }
            std::vector<int> tokens; tokens.push_back(cur);
            std::vector<double> e_lo, e_hi, c_lo, c_hi; std::vector<int> chosen, tok_lo, tok_hi;
            int prev = cur;
            auto metrics = [](const std::vector<float>& z, const std::vector<float>& g, double& e, double& cs) {
                double dif = 0.0, ng = 0.0, na = 0.0, dot = 0.0;
                for (size_t i = 0; i < g.size(); ++i) {
                    const double d = static_cast<double>(z[i]) - static_cast<double>(g[i]);
                    dif += d * d; ng += static_cast<double>(g[i]) * g[i];
                    na += static_cast<double>(z[i]) * z[i];
                    dot += static_cast<double>(z[i]) * g[i];
                }
                e = std::sqrt(dif) / std::max(1e-12, std::sqrt(ng));
                cs = dot / std::max(1e-12, std::sqrt(na * ng));
            };
            for (int step = 1; step < NG; ++step) {
                if (tokens.back() == 248046 || tokens.back() == 248044) break;
                std::vector<float> zmtp;
                if (!mtp.prehead_to_host(mtp.last_n() - 1, zmtp, err)) { std::fprintf(stderr, "path mtp prehead: %s\n", err.c_str()); return 1; }
                const std::vector<float>& cw = wrongctx ? (prev_prompt_zpre.empty() ? zpre : prev_prompt_zpre) : zpre;
                std::vector<float> goal(zmtp.size());
                for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + cw[i]);
                int tlo = -1, thi = -1, tc = -1;
                std::vector<float> zlo, zhi, zc;
                if (!eng.probe_begin(err)) { std::fprintf(stderr, "path probe begin: %s\n", err.c_str()); return 1; }
                eng.set_latent_alpha(alo);
                if (!eng.probe_run(&prev, 1, &tlo, err)) { std::fprintf(stderr, "path probe lo: %s\n", err.c_str()); return 1; }
                if (!eng.last_prehead(zlo, err)) { std::fprintf(stderr, "path prehead lo: %s\n", err.c_str()); return 1; }
                eng.set_latent_alpha(ahi);
                if (!eng.probe_run(&prev, 1, &thi, err)) { std::fprintf(stderr, "path probe hi: %s\n", err.c_str()); return 1; }
                if (!eng.last_prehead(zhi, err)) { std::fprintf(stderr, "path prehead hi: %s\n", err.c_str()); return 1; }
                double elo = 0.0, ehi = 0.0, clo = 0.0, chi = 0.0;
                metrics(zlo, goal, elo, clo); metrics(zhi, goal, ehi, chi);
                int ch = 0;
                if (md == "always_high") ch = 1;
                else if (md == "always_low") ch = 0;
                else if (md == "max_energy") ch = (ehi > elo) ? 1 : 0;
                else ch = (ehi < elo) ? 1 : 0;   // min_energy / wrongctx_min_energy
                eng.set_latent_alpha(ch == 1 ? ahi : alo);
                if (!eng.probe_run(&prev, 1, &tc, err)) { std::fprintf(stderr, "path probe chosen: %s\n", err.c_str()); return 1; }
                if (!eng.last_prehead(zc, err)) { std::fprintf(stderr, "path prehead chosen: %s\n", err.c_str()); return 1; }
                if (!eng.probe_commit(1, err)) { std::fprintf(stderr, "path probe commit: %s\n", err.c_str()); return 1; }
                e_lo.push_back(elo); e_hi.push_back(ehi); c_lo.push_back(clo); c_hi.push_back(chi);
                chosen.push_back(ch); tok_lo.push_back(tlo); tok_hi.push_back(thi);
                zpre = zc; tokens.push_back(tc); prev = tc;
                if (tc == 248046 || tc == 248044) break;
                if (!mtp.step(eng.streams_dev(), &tc, 1, P + step - 1, nullptr, err)) { std::fprintf(stderr, "path mtp step: %s\n", err.c_str()); return 1; }
            }
            prev_prompt_zpre = zpre;
            std::ostream& os = rout ? static_cast<std::ostream&>(rout) : std::cout;
            os << "{\"prompt_index\":" << pi << ",\"prompt_tokens\":" << P << ",\"mode\":\"" << md << "\",\"alpha_low\":" << alo << ",\"alpha_high\":" << ahi;
            os << ",\"tokens\":["; for (size_t i = 0; i < tokens.size(); ++i) os << (i ? "," : "") << tokens[i];
            os << "],\"chosen\":["; for (size_t i = 0; i < chosen.size(); ++i) os << (i ? "," : "") << chosen[i];
            os << "],\"tok_low\":["; for (size_t i = 0; i < tok_lo.size(); ++i) os << (i ? "," : "") << tok_lo[i];
            os << "],\"tok_high\":["; for (size_t i = 0; i < tok_hi.size(); ++i) os << (i ? "," : "") << tok_hi[i];
            os << "],\"energies_low\":["; for (size_t i = 0; i < e_lo.size(); ++i) os << (i ? "," : "") << e_lo[i];
            os << "],\"energies_high\":["; for (size_t i = 0; i < e_hi.size(); ++i) os << (i ? "," : "") << e_hi[i];
            os << "],\"cosines_low\":["; for (size_t i = 0; i < c_lo.size(); ++i) os << (i ? "," : "") << c_lo[i];
            os << "],\"cosines_high\":["; for (size_t i = 0; i < c_hi.size(); ++i) os << (i ? "," : "") << c_hi[i];
            os << "]}\n";
            os.flush();
        }
        return 0;
    }
    if (!o.navigate_gamma_file.empty()) {
        // ORBIS-JEPA R51 supplement: causal ORBIS-PREDICT -> ORBIS-ENERGY -> ORBIS-NAVIGATE intervention.
        // G_gamma_sum predicts the next target pre-head state z_hat = 0.5*(z_mtp + z_pre) from causal states
        // and the self-predicted token; before each target output head the raw pre-head state z_actual is
        // blended toward z_hat: z_corr = z_actual + lambda*(z_hat - z_actual); energy = ||z_actual - z_hat||/||z_hat||.
        if (!use_mtp) { std::fprintf(stderr, "--navigate-gamma-file needs --mtp MTP.strata\n"); return 2; }
        const int NG = std::max(1, o.navigate_gen);
        const float lambda = o.navigate_lambda;
        if (lambda < 0.0f || lambda > 1.0f) { std::fprintf(stderr, "--navigate-lambda must be in [0,1]\n"); return 2; }
        std::vector<std::vector<int>> plist;
        std::ifstream pf(o.navigate_gamma_file);
        if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.navigate_gamma_file.c_str()); return 1; }
        std::string line;
        while (std::getline(pf, line)) { std::vector<int> v = parse_ids(line); if (!v.empty()) plist.push_back(std::move(v)); }
        std::ofstream rout;
        if (!o.navigate_out.empty()) { rout.open(o.navigate_out, std::ios::trunc); if (!rout) { std::fprintf(stderr, "cannot write %s\n", o.navigate_out.c_str()); return 1; } }
        std::vector<float> prev_prompt_zpre;
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& prompt = plist[pi];
            const int P = static_cast<int>(prompt.size());
            if (P < 1) continue;
            eng.reset(); mtp.reset(); eng.clear_prehead_goal();
            int cur = -1; int done = 0;
            while (done < P) {
                const int n = std::min(eo.max_tokens, P - done);
                const bool last = (done + n == P);
                if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "navigate prefill: %s\n", err.c_str()); return 1; }
                std::vector<int> nt(n);
                for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
                nt[n - 1] = last ? cur : prompt[done + n];
                if (!mtp.step(eng.streams_dev(), nt.data(), n, done, nullptr, err)) { std::fprintf(stderr, "navigate mtp prefill: %s\n", err.c_str()); return 1; }
                done += n;
            }
            std::vector<float> zpre;
            if (!eng.last_prehead(zpre, err)) { std::fprintf(stderr, "navigate prehead pre: %s\n", err.c_str()); return 1; }
            std::vector<int> tokens; tokens.push_back(cur);
            std::vector<double> energies, cosines, normratios;
            std::vector<int> applied;
            int prev = cur;
            for (int step = 1; step < NG; ++step) {
                if (tokens.back() == 248046 || tokens.back() == 248044) break;
                std::vector<float> zmtp;
                if (!mtp.prehead_to_host(mtp.last_n() - 1, zmtp, err)) { std::fprintf(stderr, "navigate mtp prehead: %s\n", err.c_str()); return 1; }
                std::vector<float> goal(zmtp.size());
                const std::vector<float>& cw = prev_prompt_zpre.empty() ? zpre : prev_prompt_zpre;
                if (o.navigate_goal == "sum" || o.navigate_goal == "gamma_sum") {
                    for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + zpre[i]);
                } else if (o.navigate_goal == "diff" || o.navigate_goal == "gamma_diff") {
                    for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] - zpre[i]);
                } else if (o.navigate_goal == "raw") {
                    goal = zmtp;
                } else if (o.navigate_goal == "wrongctx") {
                    for (size_t i = 0; i < goal.size(); ++i) goal[i] = 0.5f * (zmtp[i] + cw[i]);
                } else if (o.navigate_goal == "zero") {
                    std::fill(goal.begin(), goal.end(), 0.0f);
                } else { std::fprintf(stderr, "unknown --navigate-goal %s\n", o.navigate_goal.c_str()); return 2; }
                // Commit the target forward on prev first with NO state mutation from any candidate: raw A0 head token
                // and raw pre-head state. Candidate correction is then evaluated on this state; abstain keeps nxt_raw.
                int nxt_raw = -1;
                if (!eng.forward(&prev, 1, 1, nullptr, err, &nxt_raw)) { std::fprintf(stderr, "navigate forward: %s\n", err.c_str()); return 1; }
                std::vector<float> zactual;
                if (!eng.last_prehead(zactual, err)) { std::fprintf(stderr, "navigate actual prehead: %s\n", err.c_str()); return 1; }
                double dif = 0.0, ng = 0.0, na = 0.0, dot = 0.0;
                for (size_t i = 0; i < goal.size(); ++i) {
                    const double d = static_cast<double>(zactual[i]) - static_cast<double>(goal[i]);
                    dif += d * d; ng += static_cast<double>(goal[i]) * goal[i];
                    na += static_cast<double>(zactual[i]) * zactual[i];
                    dot += static_cast<double>(zactual[i]) * goal[i];
                }
                const double energy = std::sqrt(dif) / std::max(1e-12, std::sqrt(ng));
                energies.push_back(energy);
                cosines.push_back(dot / std::max(1e-12, std::sqrt(na * ng)));
                normratios.push_back(std::sqrt(na) / std::max(1e-12, std::sqrt(ng)));
                int nxt = nxt_raw;
                const bool apply = (lambda != 0.0f) && (energy >= o.navigate_energy_min) && (energy <= o.navigate_energy_max);
                if (apply) {
                    std::vector<float> zcorr(goal.size());
                    for (size_t i = 0; i < goal.size(); ++i) zcorr[i] = zactual[i] + lambda * (goal[i] - zactual[i]);
                    int tokat = -1;
                    if (!eng.prehead_argmax(zcorr.data(), &tokat, err)) { std::fprintf(stderr, "navigate prehead argmax: %s\n", err.c_str()); return 1; }
                    nxt = tokat;
                    applied.push_back(1);
                } else {
                    applied.push_back(0);
                }
                zpre = zactual;
                tokens.push_back(nxt);
                prev = nxt;
                if (nxt == 248046 || nxt == 248044) break;
                if (!mtp.step(eng.streams_dev(), &nxt, 1, P + step - 1, nullptr, err)) { std::fprintf(stderr, "navigate mtp step: %s\n", err.c_str()); return 1; }
            }
            prev_prompt_zpre = zpre;
            std::ostream& os = rout ? static_cast<std::ostream&>(rout) : std::cout;
            os << "{\"prompt_index\":" << pi << ",\"prompt_tokens\":" << P << ",\"lambda\":" << lambda << ",\"goal\":\"" << o.navigate_goal << "\",\"tokens\":[";
            for (size_t i = 0; i < tokens.size(); ++i) os << (i ? "," : "") << tokens[i];
            os << "],\"energies\":["; for (size_t i = 0; i < energies.size(); ++i) os << (i ? "," : "") << energies[i];
            os << "],\"cosines\":["; for (size_t i = 0; i < cosines.size(); ++i) os << (i ? "," : "") << cosines[i];
            os << "],\"norm_ratios\":["; for (size_t i = 0; i < normratios.size(); ++i) os << (i ? "," : "") << normratios[i];
            os << "],\"applied\":["; for (size_t i = 0; i < applied.size(); ++i) os << (i ? "," : "") << applied[i];
            os << "]}\n";
            os.flush();
        }
        return 0;
    }
    if (!o.soft_feedback_dir.empty()) {
        // ORBIS-JEPA R42-C/R43: continuous soft-token feedback. Each step computes p = top-k softmax(logits / T),
        // z_next = E^T p with the frozen embedding table, and feeds z_next through the existing set_embd_rows hook.
        // The token id passed alongside is only the top-1 token (used by the token-keyed PLE/Engram gather); the main
        // embedding is replaced by z_next. No training, no new weights, no learned projection.
        if (o.ids_csv.empty()) { std::fprintf(stderr, "--soft-feedback-dir needs --ids <prompt ids>\n"); return 2; }
        const std::vector<int> prompt = parse_ids(o.ids_csv);
        const int P = static_cast<int>(prompt.size());
        if (P < 1) { std::fprintf(stderr, "--soft-feedback: empty prompt\n"); return 2; }
        if (P > eo.max_tokens) { std::fprintf(stderr, "--soft-feedback: prompt %d > max_tokens %d\n", P, eo.max_tokens); return 2; }
        const int K = o.soft_steps_set ? o.soft_steps : 4;
        if (K < 0) { std::fprintf(stderr, "--soft-steps must be >= 0\n"); return 2; }
        std::error_code ec;
        std::filesystem::create_directories(o.soft_feedback_dir, ec);
        eng.reset();
        std::vector<float> lg;
        int cur = -1;
        if (!eng.forward(prompt.data(), P, 1, &lg, err, &cur)) { std::fprintf(stderr, "soft prefill: %s\n", err.c_str()); return 1; }
        std::ofstream man(o.soft_feedback_dir + "/manifest.jsonl", std::ios::trunc);
        man << "{\"prompt_tokens\":" << P << ",\"steps\":" << K << ",\"topk\":" << o.soft_topk << ",\"temp\":" << o.soft_temp << "}\n";
        man.flush();
        std::vector<int> gen_tokens;
        for (int stp = 0; stp < K; ++stp) {
            char b[96];
            std::snprintf(b, sizeof b, "/step%02d.input_logits.f32", stp);
            { std::ofstream f(o.soft_feedback_dir + b, std::ios::binary); f.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * sizeof(float))); }
            std::vector<float> z;
            std::vector<int> tids; std::vector<float> tw;
            if (!eng.soft_embed_from_logits(lg.data(), o.soft_temp, o.soft_topk, z, err, &tids, &tw)) { std::fprintf(stderr, "soft embed: %s\n", err.c_str()); return 1; }
            double zn = 0.0; for (float v : z) zn += static_cast<double>(v) * v;
            std::snprintf(b, sizeof b, "/step%02d.soft_embed.f32", stp);
            { std::ofstream f(o.soft_feedback_dir + b, std::ios::binary); f.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(z.size() * sizeof(float))); }
            man << "{\"step\":" << stp << ",\"position\":" << (P + stp - 1) << ",\"logits_argmax\":" << cur << ",\"z_norm\":" << std::sqrt(zn) << ",\"top_ids\":[";
            for (size_t i = 0; i < tids.size(); ++i) man << (i ? "," : "") << tids[i];
            man << "],\"top_weights\":[";
            for (size_t i = 0; i < tw.size(); ++i) man << (i ? "," : "") << tw[i];
            man << "]}\n";
            man.flush();
            gen_tokens.push_back(cur);
            // feed the continuous embedding z at the next position; the id is the top-1 token for the token-keyed PLE gather only.
            int next_tok = -1;
            const float* rows[1] = { z.data() };
            eng.set_embd_rows(rows);
            if (!eng.forward(&cur, 1, 1, &lg, err, &next_tok)) { std::fprintf(stderr, "soft forward step %d: %s\n", stp, err.c_str()); return 1; }
            cur = next_tok;
        }
        // save final logits (after K soft steps) and generated token sequence
        {
            std::ofstream f(o.soft_feedback_dir + "/step_final.logits.f32", std::ios::binary);
            f.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(lg.size() * sizeof(float)));
        }
        gen_tokens.push_back(cur);
        man << "{\"summary\":true,\"generated_tokens\":[";
        for (size_t i = 0; i < gen_tokens.size(); ++i) man << (i ? "," : "") << gen_tokens[i];
        man << "]}\n";
        std::printf("soft_feedback prompt=%d K=%d tok=", P, K);
        for (size_t i = 0; i < gen_tokens.size(); ++i) std::printf("%s%d", i ? "," : "", gen_tokens[i]);
        std::printf("\n");
        return 0;
    }
    if (use_mtp && !o.mtp_autorollout_dir.empty()) {
        // ORBIS-JEPA R42-B/D: autonomous MTP chain. Only the target prompt is given; the first MTP input token is the
        // target's own greedy next token, later inputs are MTP's own predicted tokens (no teacher-forced future tokens).
        if (o.ids_csv.empty()) { std::fprintf(stderr, "--mtp-autorollout-dir needs --ids <prompt ids>\n"); return 2; }
        const std::vector<int> prompt = parse_ids(o.ids_csv);
        if (prompt.empty()) { std::fprintf(stderr, "--mtp-autorollout: empty prompt\n"); return 2; }
        const int P = static_cast<int>(prompt.size());
        const int K = o.mtp_autorollout_steps > 0 ? o.mtp_autorollout_steps : 4;
        if (K < 1 || K > 32) { std::fprintf(stderr, "--mtp-autorollout-steps must be 1..32\n"); return 2; }
        std::error_code ec;
        std::filesystem::create_directories(o.mtp_autorollout_dir, ec);
        if (!o.mtp_prehead_dir.empty()) std::filesystem::create_directories(o.mtp_prehead_dir, ec);
        eng.reset();
        mtp.reset();
        int cur = -1;
        std::vector<int> drafts(K, -1);
        int step = 0;
        auto dump_step = [&](int stp, int pos, int input_tok, int pred_tok) -> bool {
            const int last_n = mtp.last_n();
            if (last_n < 1) { std::fprintf(stderr, "autorollout: no MTP rows at step %d\n", stp); return false; }
            std::vector<float> rm;
            if (!mtp.streams_to_host(rm, last_n, err)) { std::fprintf(stderr, "autorollout rm: %s\n", err.c_str()); return false; }
            const int HD = static_cast<int>(rm.size() / last_n);
            std::vector<float> row_rm(rm.end() - HD, rm.end());
            std::vector<float> row_lg;
            if (!mtp.logits_to_host(last_n - 1, row_lg, err)) { std::fprintf(stderr, "autorollout logits: %s\n", err.c_str()); return false; }
            char b[64];
            std::snprintf(b, sizeof b, "/step%02d.Rm.f32", stp);
            { std::ofstream f(o.mtp_autorollout_dir + b, std::ios::binary); f.write(reinterpret_cast<const char*>(row_rm.data()), static_cast<std::streamsize>(row_rm.size() * sizeof(float))); }
            std::snprintf(b, sizeof b, "/step%02d.logits.f32", stp);
            { std::ofstream f(o.mtp_autorollout_dir + b, std::ios::binary); f.write(reinterpret_cast<const char*>(row_lg.data()), static_cast<std::streamsize>(row_lg.size() * sizeof(float))); }
            if (!o.mtp_prehead_dir.empty()) {
                std::vector<float> ph;
                if (!mtp.prehead_to_host(last_n - 1, ph, err)) { std::fprintf(stderr, "autorollout prehead: %s\n", err.c_str()); return false; }
                std::snprintf(b, sizeof b, "/step%02d.prehead.f32", stp);
                std::ofstream f(o.mtp_prehead_dir + b, std::ios::binary);
                f.write(reinterpret_cast<const char*>(ph.data()), static_cast<std::streamsize>(ph.size() * sizeof(float)));
            }
            std::ofstream man(o.mtp_autorollout_dir + "/manifest.jsonl", std::ios::app);
            man << "{\"step\":" << stp << ",\"position\":" << pos << ",\"input_token\":" << input_tok
                << ",\"predicted_token\":" << pred_tok << ",\"rows\":" << last_n << ",\"rm_width\":" << HD
                << ",\"logits_width\":" << row_lg.size() << ",\"teacher_forced_next_token\":false}\n";
            return true;
        };
        int done = 0;
        while (done < P) {
            const int n = std::min(eo.max_tokens > 0 ? eo.max_tokens : 256, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) {
                std::fprintf(stderr, "autorollout prefill: %s\n", err.c_str()); return 1;
            }
            std::vector<int> nt(n);
            for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
            nt[n - 1] = last ? cur : prompt[done + n];
            if (!mtp.step(eng.streams_dev(), nt.data(), n, done, nullptr, err)) {
                std::fprintf(stderr, "autorollout mtp prefill: %s\n", err.c_str()); return 1;
            }
            done += n;
        }
        // MTP KV is primed for prompt positions 0..P-1; the last row consumed R_{P-1} and the target's greedy token cur.
        // Compute the first draft token from that last row via logits_to_host (logits already include the existing final mixer + lm_head).
        {
            std::vector<float> lg0;
            if (!mtp.logits_to_host(mtp.last_n() - 1, lg0, err)) { std::fprintf(stderr, "autorollout logits0: %s\n", err.c_str()); return 1; }
            drafts[0] = static_cast<int>(std::max_element(lg0.begin(), lg0.end()) - lg0.begin());
            if (!dump_step(0, P - 1, cur, drafts[0])) return 1;
            step = 1;
        }
        const int q = eng.pos() - 1;
        for (int j = 1; j < K; ++j) {
            const int prev = drafts[j - 1];
            if (!mtp.step(mtp.last_stream(), &prev, 1, q + j, &drafts[j], err)) {
                std::fprintf(stderr, "autorollout mtp step %d: %s\n", j, err.c_str()); return 1;
            }
            if (!dump_step(step, q + j, prev, drafts[j])) return 1;
            ++step;
        }
        std::ofstream man(o.mtp_autorollout_dir + "/manifest.jsonl", std::ios::app);
        man << "{\"summary\":true,\"prompt_tokens\":" << P << ",\"target_first_token\":" << cur << ",\"steps\":" << K
            << ",\"tokens\":[";
        for (int j = 0; j < K; ++j) man << (j ? "," : "") << drafts[j];
        man << "]}\n";
        std::printf("autorollout prompt=%d target_first=%d K=%d tokens=", P, cur, K);
        for (int j = 0; j < K; ++j) std::printf("%s%d", j ? "," : "", drafts[j]);
        std::printf("\n");
        return 0;
    }
    if (!o.ids_csv.empty() || !o.prompts.empty()) {
        std::vector<std::vector<int>> plist;
        if (!o.ids_csv.empty()) plist.push_back(parse_ids(o.ids_csv));
        if (!o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
            std::string line;
            while (std::getline(pf, line)) {
                std::vector<int> v = parse_ids(line);
                if (!v.empty()) plist.push_back(std::move(v));
            }
        }
        int n_same = 0, n_run = 0;
        double sum_plain_ms = 0, sum_spec_ms = 0;
        long plain_toks = 0, spec_toks = 0;
        SpecStats tot;
        tot.K = o.spec;
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& ids = plist[pi];
            std::vector<int> out, sout;
            // plain greedy (device argmax, CUDA-graph decode)
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            int cur = -1;
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!last) eng.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done - n)));
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                done += n;
            }
            const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (eo.profile) eng.profile_report(true);
            auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.gen; ++g) {
                out.push_back(cur);
                int nxt = -1;   // not &cur: forward() reads ids[] after it has written argmax_out
                if (g + 1 < o.gen && !eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                cur = nxt;
            }
            const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::printf("prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n", pi, ids.size(), pf, o.gen, dg, (o.gen - 1) / std::max(1e-9, dg));
            if (plist.size() == 1 && !use_mtp && !use_df2) {
                std::printf("ids:");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                if (eo.profile) std::printf("decode profile:\n%s", eng.profile_report(true).c_str());
            }
            if (use_df2) {
                int first_tok = -1;
                double df2_pf_ms = 0.0;
                Q4Dflash2Runner::Stats dst;
                if (eo.profile) eng.profile_report(true);
                if (!df2_runner.prefill(eng, df2, ids.data(), static_cast<int>(ids.size()), first_tok, df2_pf_ms, err)) {
                    std::fprintf(stderr, "dflash2 prefill: %s\n", err.c_str()); return 1;
                }
                const std::vector<int> no_stops;
                if (!df2_runner.decode_greedy(eng, df2, first_tok, o.gen, no_stops, eff_df2_tree_n, eff_draft_conf, sout, dst, err)) {
                    std::fprintf(stderr, "dflash2 decode: %s\n", err.c_str()); return 1;
                }
                size_t first_diff = 0;
                while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
                const bool same = (out == sout);
                const double tps = (dst.tokens - 1) / std::max(1e-9, dst.ms_decode / 1000.0);
                const double tpr = dst.rounds ? (dst.tokens - 1.0) / dst.rounds : 0.0;
                const double ms_rd = dst.rounds ? dst.ms_decode / dst.rounds : 0.0;
                std::printf("  dflash2 N=%d: %d tokens, %d rounds (%.2f tok/round, max_acc=%d), decode %.2f s (%.2f tok/s; %.2f ms/round, cond=%d), prefill+taps %.2f s -> %s",
                            eff_df2_tree_n, dst.tokens, dst.rounds, tpr, dst.max_accept, dst.ms_decode / 1000.0, tps, ms_rd,
                            dst.used_cond_loop ? 1 : 0, df2_pf_ms / 1000.0, same ? "IDENTICAL" : "DIFFERENT");
                if (!same) std::printf(" (first difference at token %zu: plain %d, df2 %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
                std::printf("\n");
                if (eo.profile) std::printf("dflash2 profile:\n%s", eng.profile_report(true).c_str());
                if (plist.size() == 1) {
                    std::printf("ids:");
                    for (int t : sout) std::printf(" %d", t);
                    std::printf("\n");
                }
                ++n_run;
                n_same += same;
                sum_plain_ms += dg * 1000.0;
                plain_toks += o.gen - 1;
                sum_spec_ms += dst.ms_decode;
                spec_toks += dst.tokens - 1;
                tot.rounds += dst.rounds;
                tot.emitted += dst.tokens - 1;
                std::fflush(stdout);
                continue;
            }
            if (!use_mtp) continue;
            SpecStats st;
            if (eo.profile) eng.profile_report(true);
            auto t2 = std::chrono::steady_clock::now();
            const bool sampled = o.temp > 0.0f || o.spec_host;
            if (sampled) {
                SpecSampling sp;
                sp.temperature = o.temp; sp.top_p = o.top_p; sp.top_k = o.top_k; sp.seed = o.seed;
                if (!spec_generate_sampled(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sp, sout, st, err, o.spec_host)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            } else if (!spec_generate_greedy(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sout, st, err, !o.spec_eager)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            const int show_k = st.K > 0 ? st.K : o.spec;
            tot.K = std::max(tot.K, show_k);
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s",
                        show_k, st.emitted, st.rounds, st.rounds ? (st.emitted - 1.0) / st.rounds : 0.0, st.total_ms / 1000.0, (st.emitted - 1) / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, st.rounds ? st.launch_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
            if (!same) std::printf(" (first difference at token %zu: plain %d, spec %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
            std::printf("\n  acceptance per step:");
            for (int j = 0; j < show_k; ++j) std::printf(" step%d %.3f (%ld/%ld)", j + 1, st.tried[j] ? double(st.accepted[j]) / st.tried[j] : 0.0, st.accepted[j], st.tried[j]);
            std::printf("\n");
            if (plist.size() == 1) {
                std::printf("ids:");
                for (int t : sout) std::printf(" %d", t);
                std::printf("\n");
            }
            ++n_run;
            n_same += same;
            sum_plain_ms += dg * 1000.0;
            plain_toks += o.gen - 1;
            sum_spec_ms += st.total_ms;
            spec_toks += st.emitted - 1;
            for (int j = 0; j < 8; ++j) { tot.accepted[j] += st.accepted[j]; tot.tried[j] += st.tried[j]; }
            tot.rounds += st.rounds;
            tot.emitted += st.emitted - 1;
            std::fflush(stdout);
        }
        if (use_df2) {
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, dflash2 N=%d %.2f tok/s (x%.2f); %.2f tokens/round\n",
                        n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        eff_df2_tree_n, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0),
                        (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
        } else if (use_mtp) {
            const int show_k = tot.K > 0 ? tot.K : o.spec;
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step:", n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        show_k, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0), (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
            for (int j = 0; j < show_k; ++j) std::printf(" step%d %.3f", j + 1, tot.tried[j] ? double(tot.accepted[j]) / tot.tried[j] : 0.0);
            std::printf("\n");
        }
        return n_same == n_run ? 0 : 3;
    }

    if (!o.jobs.empty()) {
        std::ifstream jf(o.jobs);
        if (!jf) { std::fprintf(stderr, "cannot read %s\n", o.jobs.c_str()); return 1; }
        if (eng.slots() > 1) {   // --jobs with --parallel N: the same teacher-forced golden through the batch slots (N probes at a time: each probe's continuation is fed one token per batched decode step)
            struct JobB { std::string id; std::vector<int> ids; int co = 0, rows = 160; };
            std::vector<JobB> all;
            std::string ln;
            while (std::getline(jf, ln)) {
                if (ln.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                strata::ling32::json::JVal j = strata::ling32::json::json_parse(ln);
                JobB jb;
                jb.id = j.at("id").str();
                for (const auto& v : j.at("full_ids").a) jb.ids.push_back(static_cast<int>(v.i()));
                jb.co = static_cast<int>(j.at("cont_offset").i());
                jb.rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
                if (jb.co + jb.rows > static_cast<int>(jb.ids.size()) - 1) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", jb.id.c_str()); return 1; }
                all.push_back(std::move(jb));
            }
            const int K = std::min(o.top, V), S = eng.slots();
            int n_jobs = 0;
            for (size_t g0 = 0; g0 < all.size(); g0 += S) {
                const size_t g1 = std::min(all.size(), g0 + static_cast<size_t>(S));
                const int G = static_cast<int>(g1 - g0);
                std::vector<std::vector<int32_t>> tid(G);
                std::vector<std::vector<float>> tlg(G), tlse(G);
                std::vector<char> nan(G, 0);
                int maxrows = 0;
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    tid[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlg[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlse[i].resize(jb.rows);
                    maxrows = std::max(maxrows, jb.rows);
                    eng.select_slot(i);
                    eng.reset();
                    for (int a = 0; a < jb.co;) {   // the prompt: ordinary prefill chunks
                        const int n = std::min(o.max_tokens, jb.co - a);
                        if (!eng.forward(jb.ids.data() + a, n, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                        a += n;
                    }
                }
                eng.select_slot(0);
                std::vector<int> slots_v, toks_v;
                std::vector<float> lgb;
                for (int r = 0; r < maxrows; ++r) {
                    slots_v.clear();
                    toks_v.clear();
                    for (int i = 0; i < G; ++i) if (r < all[g0 + i].rows) { slots_v.push_back(i); toks_v.push_back(all[g0 + i].ids[all[g0 + i].co + r]); }
                    if (!eng.forward_batch(slots_v.data(), toks_v.data(), static_cast<int>(slots_v.size()), &lgb, err)) { std::fprintf(stderr, "forward_batch: %s\n", err.c_str()); return 1; }
                    for (size_t q = 0; q < slots_v.size(); ++q) {
                        const int i = slots_v[q];
                        const float* l = lgb.data() + q * static_cast<size_t>(V);
                        for (int x = 0; x < V && !nan[i]; ++x) if (!std::isfinite(l[x])) nan[i] = 1;
                        topk_row(l, V, K, tid[i].data() + static_cast<size_t>(r) * K, tlg[i].data() + static_cast<size_t>(r) * K, tlse[i][r]);
                    }
                }
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    if (!o.out.empty()) {
                        const std::string base = o.out + "/" + jb.id;
                        std::ofstream b(base + ".tf.bin", std::ios::binary);
                        const int32_t hdr[2] = {jb.rows, K};
                        b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                        b.write(reinterpret_cast<const char*>(tid[i].data()), tid[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlg[i].data()), tlg[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlse[i].data()), tlse[i].size() * 4);
                        std::ofstream gj(base + ".gen.json");
                        gj << "{\"nan\": " << (nan[i] ? "true" : "false") << "}\n";
                    }
                    ++n_jobs;
                }
                std::printf("jobs %zu..%zu done through %d batch slots\n", g0, g1 - 1, S);
                std::fflush(stdout);
            }
            std::printf("%d jobs done (batched)\n", n_jobs);
            return 0;
        }
        std::string line;
        int n_jobs = 0;
        while (std::getline(jf, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            strata::ling32::json::JVal j = strata::ling32::json::json_parse(line);
            const std::string id = j.at("id").str();
            std::vector<int> ids;
            for (const auto& v : j.at("full_ids").a) ids.push_back(static_cast<int>(v.i()));
            const int co = static_cast<int>(j.at("cont_offset").i());
            const int rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
            std::vector<int> job_targets;
            if (const auto* tv = j.get("targets"); tv && tv->t == strata::ling32::json::JVal::Arr) {
                for (const auto& v : tv->a) job_targets.push_back(static_cast<int>(v.i()));
            }
            int mtp_score_start = -1, mtp_score_count = -1;
            if (const auto* sv = j.get("mtp_score_start"); sv && sv->t == strata::ling32::json::JVal::Num) mtp_score_start = static_cast<int>(sv->i());
            if (const auto* cv = j.get("mtp_score_count"); cv && cv->t == strata::ling32::json::JVal::Num) mtp_score_count = static_cast<int>(cv->i());
            std::vector<int> mscore_row, mscore_true, mscore_top1;
            std::vector<float> mscore_nll, mscore_top1p;
            const int P = static_cast<int>(ids.size());
            if (co + rows > P - 1 || rows > eo.max_tokens) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", id.c_str()); return 1; }
            const auto t0 = std::chrono::steady_clock::now();
            double fwd_ms = 0;   // engine time of the prefill chunks (without the host top-k of the logits)
            eng.reset();
            if (use_mtp) mtp.reset();
            int mtp_call = 0;
            if (use_mtp && !o.mtp_capture_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(o.mtp_capture_dir, ec);
            }
            if (use_mtp && !o.mtp_logits_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(o.mtp_logits_dir, ec);
            }
            if (use_mtp && !o.mtp_score_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(o.mtp_score_dir, ec);
            }
            if (use_mtp && !o.mtp_prehead_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(o.mtp_prehead_dir, ec);
            }
            // Optional activation capture dump (--capture-dir DIR): selected layers/tags only.
            const std::string cap_layers_s = [] { const char* e = std::getenv("STRATA_CAPTURE_LAYERS"); return std::string(e ? e : "0"); }();
            const std::string cap_tags_s = [] { const char* e = std::getenv("STRATA_CAPTURE_TAGS"); return std::string(e ? e : "h_in,ple_post_orig,ple_post_inject,h_out,embed"); }();
            int cap_call = 0;
            if (o.capture && !o.capture_dir.empty()) {
                std::error_code ec;
                std::filesystem::create_directories(o.capture_dir, ec);
            }
            auto cap_wanted = [&](int il, const std::string& tag) -> bool {
                const std::string ls = "," + cap_layers_s + ",";
                const std::string ts = "," + cap_tags_s + ",";
                return ls.find("," + std::to_string(il) + ",") != std::string::npos && ts.find("," + tag + ",") != std::string::npos;
            };
            auto dump_caps = [&](int chunk_start, int n_tok, int nl) {
                if (!o.capture || o.capture_dir.empty() || n_tok <= 0) return;
                const auto& caps = eng.captures();
                if (caps.empty()) return;
                std::ofstream man(o.capture_dir + "/manifest.jsonl", std::ios::app);
                for (const auto& kv : caps) {
                    const std::string& key = kv.first;
                    if (key.size() < 4 || key[0] != 'L') continue;
                    const size_t dot = key.find('.');
                    if (dot == std::string::npos) continue;
                    int il = 0;
                    try { il = std::stoi(key.substr(1, dot - 1)); } catch (...) { continue; }
                    std::string tag = key.substr(dot + 1);
                    int cap_pass = 0;
                    if (tag.size() > 3 && tag[0] == 'p' && tag[1] >= '1' && tag[1] <= '9' && tag[2] == '.') {
                        cap_pass = tag[1] - '0';
                        tag = tag.substr(3);
                    }
                    if (!cap_wanted(il, tag)) continue;
                    const auto& data = kv.second;
                    if (data.empty() || data.size() % static_cast<size_t>(n_tok) != 0) continue;
                    const size_t width = data.size() / static_cast<size_t>(n_tok);
                    const std::string fname = id + ".c" + std::to_string(cap_call) + "." + key + ".f32";
                    std::ofstream bf(o.capture_dir + "/" + fname, std::ios::binary);
                    bf.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
                    man << "{\"job\":\"" << id << "\",\"call\":" << cap_call << ",\"chunk_start\":" << chunk_start
                        << ",\"n_tokens\":" << n_tok << ",\"n_logits\":" << nl << ",\"layer\":" << il
                        << ",\"pass\":" << cap_pass
                        << ",\"tag\":\"" << tag << "\",\"rows\":" << n_tok << ",\"width\":" << width
                        << ",\"file\":\"" << fname << "\"}\n";
                }
                ++cap_call;
            };
            const int K = std::min(o.top, V);
            std::vector<int32_t> top_ids(static_cast<size_t>(rows) * K);
            std::vector<float> top_lg(static_cast<size_t>(rows) * K), lse(rows);
            std::vector<float> target_lg(job_targets.empty() ? 0 : rows, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> lg;
            bool nan = false;
            int a = 0;
            while (a < P - 1) {
                const int n = std::min(o.max_tokens, P - 1 - a);
                const int b = a + n;
                // rows needed inside [a, b): positions co .. co+rows-1
                const int lo_p = std::max(a, co), hi_p = std::min(b, co + rows);
                const int nl = hi_p > lo_p ? hi_p - lo_p : 0;
                if (nl && hi_p != b) { std::fprintf(stderr, "job %s: internal chunking error\n", id.c_str()); return 1; }
                if (b < P - 1) eng.hint_next(ids.data() + b, std::min(o.max_tokens, P - 1 - b));
                if (!eng.forward(ids.data() + a, n, nl, nl ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                dump_caps(a, n, nl);
                if (use_mtp && (!o.mtp_capture_dir.empty() || !o.mtp_score_dir.empty() || !o.mtp_prehead_dir.empty())) {
                    // ORBIS-JEPA R41/R44: teacher-forced MTP step over this chunk: row p uses target streams after layer 39 at p and token ids[p+1].
                    const int n_m = std::min(n, P - 1 - a);
                    if (n_m > 0) {
                        std::vector<int> nxt(n_m);
                        for (int i = 0; i < n_m; ++i) nxt[i] = ids[a + i + 1];
                        if (!mtp.step(eng.streams_dev(), nxt.data(), n_m, a, nullptr, err)) { std::fprintf(stderr, "mtp step: %s\n", err.c_str()); return 1; }
                        if (!o.mtp_capture_dir.empty()) {
                            std::vector<float> rm;
                            if (!mtp.streams_to_host(rm, n_m, err)) { std::fprintf(stderr, "mtp streams: %s\n", err.c_str()); return 1; }
                            const int mtp_width = static_cast<int>(rm.size() / n_m);
                            const std::string mf = id + ".mtp.c" + std::to_string(mtp_call) + ".Rm.f32";
                            std::ofstream mb(o.mtp_capture_dir + "/" + mf, std::ios::binary);
                            mb.write(reinterpret_cast<const char*>(rm.data()), static_cast<std::streamsize>(rm.size() * sizeof(float)));
                            std::ofstream mm(o.mtp_capture_dir + "/manifest.jsonl", std::ios::app);
                            mm << "{\"job\":\"" << id << "\",\"call\":" << mtp_call << ",\"chunk_start\":" << a
                               << ",\"rows\":" << n_m << ",\"width\":" << mtp_width << ",\"file\":\"" << mf << "\"}\n";
                            if (!o.mtp_logits_dir.empty()) {
                                // ORBIS-JEPA R42-A: MTP full-vocab logits for each MTP row + target full-vocab logits of this chunk.
                                const int Vv = V;
                                const std::string mlf = id + ".mtp.c" + std::to_string(mtp_call) + ".logits.f32";
                                {
                                    std::ofstream ml(o.mtp_logits_dir + "/" + mlf, std::ios::binary);
                                    for (int i = 0; i < n_m; ++i) {
                                        std::vector<float> row_lg;
                                        if (!mtp.logits_to_host(i, row_lg, err)) { std::fprintf(stderr, "mtp logits: %s\n", err.c_str()); return 1; }
                                        ml.write(reinterpret_cast<const char*>(row_lg.data()), static_cast<std::streamsize>(row_lg.size() * sizeof(float)));
                                    }
                                }
                                std::ofstream lm(o.mtp_logits_dir + "/manifest.jsonl", std::ios::app);
                                lm << "{\"job\":\"" << id << "\",\"kind\":\"mtp\",\"chunk_start\":" << a << ",\"rows\":" << n_m
                                   << ",\"width\":" << Vv << ",\"file\":\"" << mlf << "\"}\n";
                                if (nl > 0) {
                                    const std::string tlf = id + ".target.c" + std::to_string(mtp_call) + ".logits.f32";
                                    std::ofstream tl(o.mtp_logits_dir + "/" + tlf, std::ios::binary);
                                    tl.write(reinterpret_cast<const char*>(lg.data()), static_cast<std::streamsize>(static_cast<size_t>(nl) * Vv * sizeof(float)));
                                    lm << "{\"job\":\"" << id << "\",\"kind\":\"target\",\"chunk_start\":" << a << ",\"rows\":" << nl
                                       << ",\"width\":" << Vv << ",\"file\":\"" << tlf << "\"}\n";
                                }
                            }
                        }
                        if (!o.mtp_prehead_dir.empty()) {
                            // ORBIS-JEPA R51: MTP pre-head states (D floats) after the existing final mixer, before fwht/lm_head.
                            const std::string pf = id + ".mtp.c" + std::to_string(mtp_call) + ".prehead.f32";
                            std::ofstream pb(o.mtp_prehead_dir + "/" + pf, std::ios::binary);
                            for (int i = 0; i < n_m; ++i) {
                                std::vector<float> ph;
                                if (!mtp.prehead_to_host(i, ph, err)) { std::fprintf(stderr, "mtp prehead: %s\n", err.c_str()); return 1; }
                                pb.write(reinterpret_cast<const char*>(ph.data()), static_cast<std::streamsize>(ph.size() * sizeof(float)));
                            }
                            std::ofstream pm(o.mtp_prehead_dir + "/manifest.jsonl", std::ios::app);
                            pm << "{\"job\":\"" << id << "\",\"kind\":\"prehead\",\"chunk_start\":" << a << ",\"rows\":" << n_m
                               << ",\"width\":" << model.cfg.D << ",\"file\":\"" << pf << "\"}\n";
                        }
                        if (!o.mtp_score_dir.empty()) {
                            // ORBIS-JEPA R44: compact MTP NLL/top-1 for rows p in [mtp_score_start, mtp_score_start+mtp_score_count).
                            const int first_p = (mtp_score_start >= 0) ? mtp_score_start : 0;
                            const int end_p = (mtp_score_count >= 0) ? (first_p + mtp_score_count) : P;
                            for (int i = 0; i < n_m; ++i) {
                                const int p = a + i;
                                if (p < first_p || p >= end_p) continue;
                                std::vector<float> row_lg;
                                if (!mtp.logits_to_host(i, row_lg, err)) { std::fprintf(stderr, "mtp score logits: %s\n", err.c_str()); return 1; }
                                const int true_tok = (p + 2 < P) ? ids[p + 2] : -1;
                                double mx = -1e300; int top1 = 0;
                                for (int v = 0; v < V; ++v) { const double val = row_lg[v]; if (val > mx) { mx = val; top1 = v; } }
                                double sum = 0.0;
                                for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(row_lg[v]) - mx);
                                const double lse_v = mx + std::log(sum);
                                mscore_row.push_back(p);
                                mscore_true.push_back(true_tok);
                                mscore_nll.push_back((true_tok >= 0 && true_tok < V) ? static_cast<float>(lse_v - static_cast<double>(row_lg[true_tok])) : 0.0f);
                                mscore_top1.push_back(top1);
                                mscore_top1p.push_back(static_cast<float>(std::exp(static_cast<double>(row_lg[top1]) - lse_v)));
                            }
                        }
                        ++mtp_call;
                    }
                }
                fwd_ms += eng.last_forward_ms;
                for (int r = 0; r < nl; ++r) {
                    const int row = lo_p - co + r;
                    const float* l = lg.data() + static_cast<size_t>(r) * V;
                    for (int i = 0; i < V && !nan; ++i) if (!std::isfinite(l[i])) nan = true;
                    if (!job_targets.empty() && row < static_cast<int>(job_targets.size()) && job_targets[row] >= 0 && job_targets[row] < V) {
                        target_lg[row] = l[job_targets[row]];
                    }
                    topk_row(l, V, K, top_ids.data() + static_cast<size_t>(row) * K, top_lg.data() + static_cast<size_t>(row) * K, lse[row]);
                }
                a = b;
            }
            if (use_mtp && !o.mtp_score_dir.empty() && !mscore_row.empty()) {
                std::ofstream ms(o.mtp_score_dir + "/" + id + ".mtp_score.json");
                ms << "{\"job\":\"" << id << "\",\"rows\":[";
                for (size_t i = 0; i < mscore_row.size(); ++i) ms << (i ? "," : "") << mscore_row[i];
                ms << "],\"true\":[";
                for (size_t i = 0; i < mscore_true.size(); ++i) ms << (i ? "," : "") << mscore_true[i];
                ms << "],\"nll\":[";
                for (size_t i = 0; i < mscore_nll.size(); ++i) ms << (i ? "," : "") << mscore_nll[i];
                ms << "],\"top1\":[";
                for (size_t i = 0; i < mscore_top1.size(); ++i) ms << (i ? "," : "") << mscore_top1[i];
                ms << "],\"top1p\":[";
                for (size_t i = 0; i < mscore_top1p.size(); ++i) ms << (i ? "," : "") << mscore_top1p[i];
                ms << "]}\n";
            }
            // the last position alone (R39 streams)
            if (!eng.forward(ids.data() + (P - 1), 1, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
            dump_caps(P - 1, 1, 0);
            std::vector<float> r39;
            eng.last_streams(r39, 1, err);
            if (!o.out.empty()) {
                const std::string base = o.out + "/" + id;
                std::ofstream b(base + ".tf.bin", std::ios::binary);
                const int32_t hdr[2] = {rows, K};
                b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                b.write(reinterpret_cast<const char*>(top_ids.data()), top_ids.size() * 4);
                b.write(reinterpret_cast<const char*>(top_lg.data()), top_lg.size() * 4);
                b.write(reinterpret_cast<const char*>(lse.data()), lse.size() * 4);
                write_f32(base + ".R39.f32", r39);
                if (!target_lg.empty()) {
                    std::ofstream tb(base + ".tgt.f32", std::ios::binary);
                    tb.write(reinterpret_cast<const char*>(target_lg.data()), static_cast<std::streamsize>(target_lg.size() * sizeof(float)));
                }
                std::ofstream g(base + ".gen.json");
                g << "{\"nan\": " << (nan ? "true" : "false") << "}\n";
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("job %s: %d tokens, %.1f s (%.0f tok/s), engine %.2f s (%.0f tok/s)%s\n", id.c_str(), P, s, P / std::max(1e-9, s), fwd_ms * 1e-3, P / std::max(1e-9, fwd_ms * 1e-3), nan ? " NAN" : "");
            if (eo.profile) std::printf("profile (ms per forward call, %d-token chunks):\n%s", eo.max_tokens, eng.profile_report(true).c_str());
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --ids or --jobs\n");
    return 2;
}
