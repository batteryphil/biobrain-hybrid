#include "echo1_model.h"
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <glob.h>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

struct MmapShard {
    std::string path;
    const uint16_t* data = nullptr;
    size_t n_toks = 0;
    int fd = -1;
};

struct DataPool {
    std::string name;
    std::vector<MmapShard> shards;
    double total_toks = 0.0;

    void add_glob(const std::string& pat, size_t min_toks = 2048) {
        glob_t g{};
        if (glob(pat.c_str(), 0, nullptr, &g) == 0) {
            for (size_t i = 0; i < g.gl_pathc; ++i) {
                std::string fp = g.gl_pathv[i];
                struct stat st{};
                if (stat(fp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
                size_t n = (size_t)st.st_size / 2;
                if (n < min_toks) continue;
                int fd = open(fp.c_str(), O_RDONLY);
                if (fd < 0) continue;
                void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
                if (p == MAP_FAILED) { close(fd); continue; }
                shards.push_back({fp, (const uint16_t*)p, n, fd});
                total_toks += (double)n;
            }
            globfree(&g);
        }
    }

    void sample_seq(std::mt19937_64& rng, uint32_t T, uint32_t* x_out, uint32_t* y_out) const {
        std::uniform_real_distribution<double> u01(0.0, total_toks);
        double r = u01(rng);
        size_t si = 0;
        for (; si + 1 < shards.size(); ++si) {
            if (r < (double)shards[si].n_toks) break;
            r -= (double)shards[si].n_toks;
        }
        const auto& sh = shards[si];
        std::uniform_int_distribution<size_t> ud(0, sh.n_toks - T - 2);
        size_t st = ud(rng);
        for (uint32_t t = 0; t < T; ++t) {
            x_out[t] = (uint32_t)sh.data[st + t];
            y_out[t] = (uint32_t)sh.data[st + t + 1];
        }
    }
};

static bool is_retroarch_running() {
    DIR* d = opendir("/proc");
    if (!d) return false;
    bool found = false;
    struct dirent* e;
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        std::string p = std::string("/proc/") + e->d_name + "/comm";
        std::ifstream f(p);
        std::string comm;
        if (std::getline(f, comm) && comm.find("retroarch") != std::string::npos) {
            found = true; break;
        }
    }
    closedir(d);
    return found;
}

static void eval_shard(Echo1VulkanModel& m, const MmapShard& sh, uint32_t n_batches, uint64_t seed,
                       double& p1_out, double& p2_out, double& ppl_out) {
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> x(m.M), y(m.M);
    double s1 = 0.0, s2 = 0.0;
    std::uniform_int_distribution<size_t> ud(0, sh.n_toks - m.T - 2);
    for (uint32_t bi = 0; bi < n_batches; ++bi) {
        for (uint32_t b = 0; b < m.B; ++b) {
            size_t st = ud(rng);
            for (uint32_t t = 0; t < m.T; ++t) {
                x[b * m.T + t] = (uint32_t)sh.data[st + t];
                y[b * m.T + t] = (uint32_t)sh.data[st + t + 1];
            }
        }
        auto l = m.run_microbatch(x.data(), y.data(), false, 0.0f, 1.0f, 1u, 0.15f, 0.85f);
        s1 += l.p1;
        s2 += l.p2;
    }
    p1_out = s1 / n_batches;
    p2_out = s2 / n_batches;
    ppl_out = exp(std::min(20.0, p2_out));
}

static int run_verify(Echo1VulkanModel& m, const std::string& ref_path) {
    VkBinFile ref;
    if (!ref.load(ref_path)) return 1;
    const auto& x_t = ref.tensors.at("x_ids");
    const auto& y_t = ref.tensors.at("y_ids");
    const float* sc = (const float*)ref.tensors.at("scalars").data.data();
    float ref_p1 = sc[0], ref_p2 = sc[1], ref_tot = sc[2], ref_emb_gn = sc[3];

    m.zero_aux_grads();
    auto l = m.run_microbatch((const uint32_t*)x_t.data.data(), (const uint32_t*)y_t.data.data(),
                              true, 0.0f, 1.0f, 1u, 0.15f, 0.85f);

    printf("\n=== FORWARD LOSS PARITY (BC-250 Vulkan vs PyTorch CPU FP32) ===\n");
    printf("  p1_loss : vk=%.5f  pt=%.5f  diff=%.5f\n", l.p1, ref_p1, fabsf(l.p1 - ref_p1));
    printf("  p2_loss : vk=%.5f  pt=%.5f  diff=%.5f\n", l.p2, ref_p2, fabsf(l.p2 - ref_p2));
    printf("  tot_loss: vk=%.5f  pt=%.5f  diff=%.5f\n", l.total, ref_tot, fabsf(l.total - ref_tot));

    // Check emb grad norm
    std::vector<float> emb_g(m.aux[m.emb_idx].n_elems);
    m.ctx->download(emb_g.data(), m.aux[m.emb_idx].g, (VkDeviceSize)emb_g.size() * 4);
    double emb_sq = 0.0;
    for (float v : emb_g) emb_sq += (double)v * (double)v;
    double vk_emb_gn = sqrt(emb_sq);
    printf("  emb_gnrm: vk=%.5f  pt=%.5f  rel_err=%.4f\n", vk_emb_gn, ref_emb_gn, fabs(vk_emb_gn - ref_emb_gn) / (ref_emb_gn + 1e-8));

    printf("\n=== BACKWARD GRADIENT PARITY (20 Echo 1.0 Checkpoints) ===\n");
    int fails = 0;
    if (fabsf(l.p1 - ref_p1) > 0.01f || fabsf(l.p2 - ref_p2) > 0.01f) fails++;

    for (auto& kv : ref.tensors) {
        if (kv.first.rfind("grad.", 0) != 0) continue;
        std::string pname = kv.first.substr(5);
        const float* pt_g = (const float*)kv.second.data.data();
        size_t n = kv.second.data.size() / 4;
        std::vector<float> vk_g(n, 0.0f);

        if (pname.find("attn_res.") == 0 && (pname.find(".latest_bias") != std::string::npos || pname.find(".mix_gate") != std::string::npos)) {
            size_t dot2 = pname.find('.', 9);
            std::string sc_name = pname.substr(0, dot2) + ".scalars";
            float tmp[2];
            m.ctx->download(tmp, m.aux[m.aux_map.at(sc_name)].g, 8);
            vk_g[0] = (pname.find(".latest_bias") != std::string::npos) ? tmp[0] : tmp[1];
        } else {
            int idx = m.aux_map.at(pname);
            m.ctx->download(vk_g.data(), m.aux[idx].g, (VkDeviceSize)n * 4);
        }

        double dot = 0.0, n_vk = 0.0, n_pt = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += (double)vk_g[i] * (double)pt_g[i];
            n_vk += (double)vk_g[i] * (double)vk_g[i];
            n_pt += (double)pt_g[i] * (double)pt_g[i];
            double ad = fabs((double)vk_g[i] - (double)pt_g[i]);
            if (ad > max_abs) max_abs = ad;
        }
        double nv = sqrt(n_vk), np = sqrt(n_pt);
        double cos_sim = (nv > 1e-12 && np > 1e-12) ? (dot / (nv * np)) : 1.0;
        double rel_l2 = (np > 1e-12) ? (sqrt(std::max(0.0, n_vk + n_pt - 2.0 * dot)) / np) : max_abs;
        bool ok = (cos_sim > 0.99 && rel_l2 < 0.08) || (max_abs < 2e-3);
        if (!ok) fails++;
        printf("  [%s] %-36s | cos=%.5f  rel_l2=%.4f  max_abs=%.5f  (|vk|=%.4f |pt|=%.4f)\n",
               ok ? "PASS" : "FAIL", pname.c_str(), cos_sim, rel_l2, max_abs, nv, np);
    }
    printf("\nVERIFY RESULT: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    std::string spv_dir = "/mnt/bc250_ml/build/spv";
    std::string init_ckpt = "/mnt/bc250_ml/echo1_3b_init.vkbin";
    std::string out_dir = "/mnt/biobrain_run";
    std::string verify_ref = "";
    std::string data_root = "/mnt/biobrain_lm";
    uint32_t B = 4, T = 1024, grad_accum = 6;
    uint64_t target_steps = 244140; // 3B -> 6B (+122,070 steps @ 24,576 tok/step)
    uint64_t bench_steps = 0;
    uint32_t log_every = 50, eval_every = 1000, eval_batches = 24, rebal_every = 250, save_every = 500;
    float lr_max = 5.0e-4f, lr_min = 5.0e-5f;
    float vg_start = 2.8f, vg_end = 0.6f;
    int th_start = 12, th_end = 18;
    float dec_start = 0.90f, dec_end = 0.96f;
    float discrete_wd = 0.02f, loop_gain_exp = 1.0f;
    uint64_t warmup_steps = 500;
    float cooldown_frac = 0.20f;
    uint64_t seed = 20261227ULL;
    bool reset_opt = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--spv-dir") spv_dir = next();
        else if (a == "--init") init_ckpt = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--data-root") data_root = next();
        else if (a == "--verify") verify_ref = next();
        else if (a == "--bench") bench_steps = std::stoull(next());
        else if (a == "--batch-size") B = (uint32_t)std::stoul(next());
        else if (a == "--seq-len") T = (uint32_t)std::stoul(next());
        else if (a == "--grad-accum") grad_accum = (uint32_t)std::stoul(next());
        else if (a == "--target-steps") target_steps = std::stoull(next());
        else if (a == "--lr-max") lr_max = std::stof(next());
        else if (a == "--lr-min") lr_min = std::stof(next());
        else if (a == "--vg-start") vg_start = std::stof(next());
        else if (a == "--vg-end") vg_end = std::stof(next());
        else if (a == "--warmup") warmup_steps = std::stoull(next());
        else if (a == "--log-every") log_every = (uint32_t)std::stoul(next());
        else if (a == "--eval-every") eval_every = (uint32_t)std::stoul(next());
        else if (a == "--save-every") save_every = (uint32_t)std::stoul(next());
        else if (a == "--rebal-every") rebal_every = (uint32_t)std::stoul(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--reset-opt") reset_opt = true;
    }

    VkCtx ctx;
    ctx.init(spv_dir);
    Echo1VulkanModel model;
    model.init(&ctx, B, T);

    std::string resume_path = out_dir + "/latest_primal_q8.vkbin";
    std::string load_path = init_ckpt;
    bool resuming = false;
    if (verify_ref.empty() && bench_steps == 0) {
        struct stat st{};
        if (stat(resume_path.c_str(), &st) == 0 && st.st_size > 1000000) {
            load_path = resume_path;
            resuming = true;
        }
    }

    VkBinFile ck;
    fprintf(stderr, "[Init] Loading %s ...\n", load_path.c_str());
    if (!ck.load(load_path)) return 1;
    model.load_vkbin(ck, !reset_opt);
    uint64_t start_step = ck.step;
    float best_ppl = ck.best_ppl;
    fprintf(stderr, "[Init] Loaded step=%llu best_ppl=%.3f (resuming=%d)\n",
            (unsigned long long)start_step, best_ppl, (int)resuming);

    if (!verify_ref.empty()) {
        return run_verify(model, verify_ref);
    }

    // Load data pools
    DataPool p_fineweb{"fineweb"}, p_cosmo{"cosmopedia"}, p_math{"finemath"}, p_code{"code"}, p_reas{"reasoning"};
    p_fineweb.add_glob(data_root + "/stage3_fresh/*.bin");
    p_fineweb.add_glob(data_root + "/stage2_corpus/fineweb_s2_*.bin");
    p_fineweb.add_glob(data_root + "/data/train_*.bin");
    p_cosmo.add_glob(data_root + "/stage2_corpus/cosmopedia_s2_*.bin");
    p_math.add_glob(data_root + "/stage2_corpus/finemath_s2_*.bin");
    p_math.add_glob(data_root + "/finemath4p_cache/finemath_train.bin");
    p_code.add_glob(data_root + "/dense_stage3_shards/dense_code.bin");
    p_reas.add_glob(data_root + "/dense_stage3_shards/reasoning_cot.bin");

    // Validation shards
    DataPool p_val{"val"}, p_mval{"math_val"};
    p_val.add_glob(data_root + "/data/val.bin");
    p_mval.add_glob(data_root + "/finemath4p_cache/finemath_val.bin");

    std::vector<DataPool*> active_pools;
    std::vector<double> pool_w;
    auto add_p = [&](DataPool& dp, double w) {
        if (!dp.shards.empty() && w > 0.0) { active_pools.push_back(&dp); pool_w.push_back(w); }
    };
    // Balanced high-quality continued-pretraining mix (3B -> 6B+)
    add_p(p_fineweb, 0.45);
    add_p(p_cosmo,   0.15);
    add_p(p_math,    0.20);
    add_p(p_code,    0.10);
    add_p(p_reas,    0.10);
    double wsum = 0.0; for (double w : pool_w) wsum += w;
    for (double& w : pool_w) w /= wsum;

    fprintf(stderr, "[Pools] fineweb=%.1fM cosmo=%.1fM math=%.1fM code=%.1fM reas=%.1fM\n",
            p_fineweb.total_toks/1e6, p_cosmo.total_toks/1e6, p_math.total_toks/1e6,
            p_code.total_toks/1e6, p_reas.total_toks/1e6);

    uint64_t toks_per_step = (uint64_t)B * T * grad_accum;
    std::mt19937_64 rng(seed ^ (start_step * 0x9E3779B97F4A7C15ULL));
    std::discrete_distribution<size_t> pool_dist(pool_w.begin(), pool_w.end());
    std::vector<uint32_t> x_buf(model.M), y_buf(model.M);

    uint64_t base_step = 122070ULL; // 3.0B base anchor for WSD schedule
    uint64_t cycle_steps = (target_steps > base_step) ? (target_steps - base_step) : 122070ULL;

    auto get_sched = [&](uint64_t step, float& lr, float& vg, int& th, float& dec) {
        uint64_t rel = (step >= base_step) ? (step - base_step) : 0ULL;
        if (rel < warmup_steps) {
            float frac = (float)(rel + 1) / (float)std::max<uint64_t>(1, warmup_steps);
            lr = lr_max * frac;
            vg = vg_start * (0.25f + 0.75f * frac);
            th = th_start;
            dec = dec_start;
            return;
        }
        uint64_t cd_steps = std::max<uint64_t>(1, (uint64_t)llround((double)cycle_steps * cooldown_frac));
        uint64_t cd_start = (cycle_steps > cd_steps) ? (cycle_steps - cd_steps) : warmup_steps;
        if (rel < cd_start) {
            lr = lr_max; vg = vg_start; th = th_start; dec = dec_start;
            return;
        }
        double prog = std::min(1.0, (double)(rel - cd_start) / (double)std::max<uint64_t>(1, cycle_steps - cd_start));
        float c = (float)(0.5 * (1.0 + cos(M_PI * prog)));
        lr = lr_min + (lr_max - lr_min) * c;
        vg = vg_end + (vg_start - vg_end) * c;
        th = std::max(1, (int)lroundf((float)th_end - (float)(th_end - th_start) * c));
        dec = dec_end - (dec_end - dec_start) * c;
    };

    if (bench_steps > 0) {
        // Warmup 1 step then measure bench_steps cleanly!
        for (uint64_t s = 0; s <= bench_steps; ++s) {
            if (s == 1) { /* reset timer after warmup */ }
            auto t0 = std::chrono::steady_clock::now();
            model.zero_aux_grads();
            float lr, vg, dec; int th;
            get_sched(start_step + s, lr, vg, th, dec);
            float vg_mb = vg / (float)grad_accum;
            double lp1 = 0, lp2 = 0, ltot = 0;
            for (uint32_t ga = 0; ga < grad_accum; ++ga) {
                for (uint32_t b = 0; b < B; ++b) {
                    active_pools[pool_dist(rng)]->sample_seq(rng, T, &x_buf[b * T], &y_buf[b * T]);
                }
                auto l = model.run_microbatch(x_buf.data(), y_buf.data(), true, vg_mb, loop_gain_exp, grad_accum);
                lp1 += l.p1 / grad_accum; lp2 += l.p2 / grad_accum; ltot += l.total / grad_accum;
            }
            double flip = model.optimizer_step(lr, th, dec, discrete_wd, 1.0f, true);
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            printf("[BENCH %s step %llu] %.2f s/step | %.0f tok/s | ntp=%.4f (p1=%.3f p2=%.3f) | flip=%.3f%% | VRAM=%.0f MB\n",
                   s == 0 ? "WARM" : "MEAS", (unsigned long long)s, dt, (double)toks_per_step / dt,
                   ltot, lp1, lp2, flip, (double)ctx.total_vram_alloc / (1024.0 * 1024.0));
            fflush(stdout);
        }
        return 0;
    }

    // Production continuous training loop
    std::string metrics_path = out_dir + "/metrics.jsonl";
    const std::vector<uint64_t> milestones = {
        3500000000ULL, 4000000000ULL, 4500000000ULL,
        5000000000ULL, 5500000000ULL, 6000000000ULL
    };
    if (!resuming && !p_val.shards.empty()) {
        double vp1 = 0, vp2 = 0, vppl = 999, mp1 = 0, mp2 = 0, mppl = 999;
        eval_shard(model, p_val.shards[0], eval_batches, 12345ULL, vp1, vp2, vppl);
        if (!p_mval.shards.empty()) eval_shard(model, p_mval.shards[0], eval_batches, 54321ULL, mp1, mp2, mppl);
        printf("  [INIT EVAL @%6llu | %.3fB] val_p2=%.2f (p1=%.4f p2=%.4f Δ=%+.4f) | math_p2=%.2f (Δ=%+.4f)\n",
               (unsigned long long)start_step, (double)(start_step * toks_per_step) / 1e9,
               vppl, vp1, vp2, vp1 - vp2, mppl, mp1 - mp2);
        fflush(stdout);
        std::ofstream mf(metrics_path, std::ios::app);
        if (mf) {
            char line[512];
            snprintf(line, sizeof(line),
                "{\"step\":%llu,\"tokens\":%llu,\"ntp_train\":0.0,\"flip_pct\":0.0,"
                "\"val_p1_loss\":%.4f,\"val_p2_loss\":%.4f,\"val_p2_ppl\":%.3f,\"val_loop_gain\":%.4f,"
                "\"math_p1_loss\":%.4f,\"math_p2_loss\":%.4f,\"math_p2_ppl\":%.3f,\"math_loop_gain\":%.4f}\n",
                (unsigned long long)start_step, (unsigned long long)(start_step * toks_per_step),
                vp1, vp2, vppl, vp1 - vp2, mp1, mp2, mppl, mp1 - mp2);
            mf << line;
        }
    }
    auto t_win = std::chrono::steady_clock::now();
    uint64_t toks_win = 0;
    double last_flip = 0.0;

    for (uint64_t step = start_step; step < target_steps && !g_stop; ++step) {
        if (is_retroarch_running()) {
            fprintf(stderr, "[Yield] RetroArch detected on BC-250! Saving checkpoint & pausing until RetroArch exits...\n");
            VkBinFile sv;
            model.save_vkbin(sv, step, best_ppl);
            sv.save(resume_path);
            while (is_retroarch_running() && !g_stop) sleep(5);
            if (g_stop) break;
            fprintf(stderr, "[Yield] RetroArch exited — resuming Echo 1.0 PRIMAL training at step %llu!\n", (unsigned long long)step);
            t_win = std::chrono::steady_clock::now();
            toks_win = 0;
        }

        float lr, vg, dec; int th;
        get_sched(step, lr, vg, th, dec);
        float vg_mb = vg / (float)grad_accum;

        model.zero_aux_grads();
        double lp1 = 0.0, lp2 = 0.0, ltot = 0.0;
        for (uint32_t ga = 0; ga < grad_accum; ++ga) {
            for (uint32_t b = 0; b < B; ++b) {
                active_pools[pool_dist(rng)]->sample_seq(rng, T, &x_buf[b * T], &y_buf[b * T]);
            }
            auto l = model.run_microbatch(x_buf.data(), y_buf.data(), true, vg_mb, loop_gain_exp, grad_accum);
            lp1 += l.p1 / grad_accum;
            lp2 += l.p2 / grad_accum;
            ltot += l.total / grad_accum;
        }

        uint64_t cur = step + 1;
        bool want_log = (cur == start_step + 1) || (cur % log_every == 0) || (cur == target_steps);
        double flip = model.optimizer_step(lr, th, dec, discrete_wd, 1.0f, want_log);
        if (want_log) last_flip = flip;

        if (rebal_every > 0 && cur % rebal_every == 0) {
            uint32_t rb = model.rebalance_scales(122, 1.15f, th, 0.50f);
            if (rb > 0) printf("  [Rails] step=%llu rebalanced=%u\n", (unsigned long long)cur, rb);
        }

        toks_win += toks_per_step;
        if (want_log) {
            double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_win).count());
            double tps = (double)toks_win / dt;
            double eta_h = ((double)(target_steps - cur) * (double)toks_per_step / std::max(1.0, tps)) / 3600.0;
            printf("step %6llu/%llu (%7.1fM) | ntp=%.4f (p1=%.3f p2=%.3f) | lr=%.2e vg=%.2f th=%d flip=%.3f%% | %.0f tok/s | ETA=%.1fh\n",
                   (unsigned long long)cur, (unsigned long long)target_steps,
                   (double)(cur * toks_per_step) / 1e6,
                   ltot, lp1, lp2, lr, vg, th, last_flip, tps, eta_h);
            fflush(stdout);
            t_win = std::chrono::steady_clock::now();
            toks_win = 0;
        }

        if ((cur % eval_every == 0) || (cur == target_steps)) {
            double vp1 = 0, vp2 = 0, vppl = 999, mp1 = 0, mp2 = 0, mppl = 999;
            if (!p_val.shards.empty()) eval_shard(model, p_val.shards[0], eval_batches, 12345ULL, vp1, vp2, vppl);
            if (!p_mval.shards.empty()) eval_shard(model, p_mval.shards[0], eval_batches, 54321ULL, mp1, mp2, mppl);
            printf("  [EVAL @%6llu | %.3fB] val_p2=%.2f (p1=%.4f p2=%.4f Δ=%+.4f) | math_p2=%.2f (Δ=%+.4f)\n",
                   (unsigned long long)cur, (double)(cur * toks_per_step) / 1e9,
                   vppl, vp1, vp2, vp1 - vp2, mppl, mp1 - mp2);
            fflush(stdout);
            std::ofstream mf(metrics_path, std::ios::app);
            if (mf) {
                char line[512];
                snprintf(line, sizeof(line),
                    "{\"step\":%llu,\"tokens\":%llu,\"ntp_train\":%.4f,\"flip_pct\":%.4f,"
                    "\"val_p1_loss\":%.4f,\"val_p2_loss\":%.4f,\"val_p2_ppl\":%.3f,\"val_loop_gain\":%.4f,"
                    "\"math_p1_loss\":%.4f,\"math_p2_loss\":%.4f,\"math_p2_ppl\":%.3f,\"math_loop_gain\":%.4f}\n",
                    (unsigned long long)cur, (unsigned long long)(cur * toks_per_step), ltot, last_flip,
                    vp1, vp2, vppl, vp1 - vp2, mp1, mp2, mppl, mp1 - mp2);
                mf << line;
            }
            if (vppl < best_ppl) {
                best_ppl = (float)vppl;
                VkBinFile bsv;
                model.save_vkbin(bsv, cur, best_ppl);
                bsv.save(out_dir + "/best_primal_q8.vkbin");
            }
            t_win = std::chrono::steady_clock::now();
            toks_win = 0;
        }

        uint64_t prev_toks = step * toks_per_step;
        uint64_t cur_toks = cur * toks_per_step;
        for (uint64_t ms : milestones) {
            if (prev_toks < ms && cur_toks >= ms) {
                char ms_name[128];
                snprintf(ms_name, sizeof(ms_name), "%s/milestone_%.1fB.vkbin", out_dir.c_str(), (double)ms / 1e9);
                VkBinFile msv;
                model.save_vkbin(msv, cur, best_ppl);
                msv.save(ms_name);
                printf("  [MILESTONE] Saved %s (step=%llu, %.3fB tok)\n", ms_name,
                       (unsigned long long)cur, (double)cur_toks / 1e9);
                fflush(stdout);
                t_win = std::chrono::steady_clock::now();
                toks_win = 0;
            }
        }

        if ((cur % save_every == 0) || (cur == target_steps) || g_stop) {
            VkBinFile sv;
            model.save_vkbin(sv, cur, best_ppl);
            sv.save(resume_path);
            printf("  [Saved] %s (step=%llu, %.3fB tok)\n", resume_path.c_str(),
                   (unsigned long long)cur, (double)(cur * toks_per_step) / 1e9);
            fflush(stdout);
            t_win = std::chrono::steady_clock::now();
            toks_win = 0;
        }
    }
    return 0;
}
