#pragma once
#include "vk_ctx.h"
#include "vkbin_io.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct AuxParam {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t n_elems = 0;
    float wd = 0.0f;
    VkBuf w{}, g{}, m{}, v{};
    VkBuf w_f16{}; // optional FP16 cast for linear weights (emb, kan_bridge)
    bool need_f16 = false;
};

struct PrimalQ8Layer {
    std::string name;
    uint32_t out_f = 0, in_f = 0;
    bool is_loop_layer = false;
    uint32_t loop_passes = 1;
    uint32_t rng_step = 29;
    uint32_t cmt_step = 131;
    VkBuf q{};        // int8 [out_f, in_f]
    VkBuf d{};        // f16  [out_f, in_f / 32]
    VkBuf vote_buf{}; // int8 [out_f, in_f]
    VkBuf w_f16{};    // f16  [out_f, in_f] cached dequant
    VkBuf stats{};    // uint[2]: [0]=d_rms, [1]=u_sq_sum
};

struct BlockMods {
    bool is_ca3 = false;
    // CA3
    int attn_norm = -1;
    int attn_qkv = -1;
    int attn_out = -1;
    // BioRecurrent STP
    int stp_norm = -1;
    int stp_wq = -1, stp_wk = -1, stp_wv = -1, stp_wdepl = -1, stp_wout = -1;
    int stp_depl_bias = -1;
    int stp_decay_logit = -1;
    // Shared Scan + DualTimescaleSwiGLU MLP
    int norm_s = -1;
    int logit_fast = -1, logit_slow = -1;
    int norm_a = -1, norm_b = -1;
    int w_gate = -1, w_up = -1, w_down = -1;
};

struct AttnResMod {
    int query = -1;
    int norm_w = -1;
    int scalars = -1; // [0]=latest_bias, [1]=mix_gate
};

struct PassActs {
    bool is_ca3 = false;
    int phys_layer = 0;
    VkBuf x_in{};  // [M, D]
    // STP
    VkBuf stp_qr{}, stp_kr{}, stp_vr{}, stp_dr{};
    VkBuf stp_qn{}, stp_kn{}, stp_ve{}, stp_y{};
    // CA3
    VkBuf ca3_q{}, ca3_k{}, ca3_v{}, ca3_o{}, ca3_lse{};
    // Post-mixer residual & Scan + MLP
    VkBuf x_mid{}; // [M, D]
    VkBuf hf{}, hs{}; // [M, D]
    VkBuf mlp_g{}, mlp_u{}; // [M, FFN]
};

struct Echo1VulkanModel {
    static constexpr uint32_t VOCAB = 49152;
    static constexpr uint32_t D = 768;
    static constexpr uint32_t N_LAYERS = 16;
    static constexpr uint32_t LOOP_START = 4;
    static constexpr uint32_t LOOP_END = 12;
    static constexpr uint32_t LOOP_PASSES = 2;
    static constexpr uint32_t N_LOGICAL = 24;
    static constexpr uint32_t HQ = 12;
    static constexpr uint32_t HKV = 4;
    static constexpr uint32_t HD = 64;
    static constexpr uint32_t QKV_DIM = 1280;
    static constexpr uint32_t STP_H = 16;
    static constexpr uint32_t STP_K = 32;
    static constexpr uint32_t STP_INNER = 512;
    static constexpr uint32_t FFN = 2304;
    static constexpr uint32_t BR_R = 192;
    static constexpr uint32_t BR_G = 8;
    static constexpr uint32_t AUX_STRIDE = 8;
    static constexpr uint32_t CE_CHUNK = 2048;
    static constexpr float SOFTCAP = 30.0f;
    static constexpr float EPS = 1e-6f;
    static constexpr float LOSS_SCALE = 1024.0f;

    VkCtx* ctx = nullptr;
    uint32_t B = 4, T = 1024, M = 4096;

    std::vector<AuxParam> aux;
    std::vector<PrimalQ8Layer> primal;
    std::unordered_map<std::string, int> aux_map;
    std::unordered_map<std::string, int> primal_map;

    int emb_idx = -1, norm_f_idx = -1;
    BlockMods blocks[N_LAYERS];
    // FastKAN bridge
    int kan_norm = -1, kan_down = -1, kan_pe = -1, kan_base = -1, kan_spline = -1, kan_up = -1, kan_alpha = -1;
    AttnResMod attn_res[6];

    // Forward/Backward activation buffers
    PassActs acts[N_LOGICAL];
    VkBuf bs_buf{};         // [6, M, D] f16
    VkBuf d_bs_buf{};       // [6, M, D] f16
    VkBuf ar_cur_in[6]{};   // [M, D] f16 saved pre-attn_res cur (1..5 used)
    // KAN bridge activations
    VkBuf kan_h_in{}, kan_hn{}, kan_zraw{}, kan_z{}, kan_zsilu{}, kan_rbf{}, kan_zkan{}, kan_d{};
    // Final & Pass1 aux
    VkBuf h_final{};        // [M, D] f16
    VkBuf p1_sub_in{};      // [M/8, D] f16
    VkBuf p1_sub_n{};       // [M/8, D] f16
    // Scratch buffers
    VkBuf x_ids_buf{}, y_ids_buf{}, y_sub_buf{};
    VkBuf logits_buf{};     // [CE_CHUNK, VOCAB] f16
    VkBuf loss_rows_buf{};  // [CE_CHUNK] f32
    VkBuf dx_a{}, dx_b{}, dx_c{}; // [M, D] f16
    VkBuf tmp_d1{}, tmp_d2{}, tmp_d3{}; // [M, D] f16
    VkBuf tmp_ffn1{}, tmp_ffn2{}, tmp_ffn3{}; // [M, FFN] f16
    VkBuf tmp_qkv{};        // [M, QKV_DIM] f16
    VkBuf tmp_ca3_dq{}, tmp_ca3_dk{}, tmp_ca3_dv{}, tmp_ca3_drow{};
    VkBuf tmp_stp1{}, tmp_stp2{}, tmp_stp3{}, tmp_stp4{}, tmp_stp_dr{};
    VkBuf tmp_kan_r1{}, tmp_kan_r2{}, tmp_kan_rbf{};
    VkBuf grad_w_buf{};     // [FFN, D] f32 (largest PRIMAL weight = 2304*768*4 = 7.08 MB)
    VkBuf partial1{}, partial2{}, partial3{}; // [65536] f32 lock-free reduction buffers
    VkBuf norm_sq_buf{};    // float[1]
    VkBuf flips_buf{};      // uint[1]
    VkBuf rebal_cnt_buf{};  // uint[1]
    VkBuf dummy_buf{};      // 64 bytes

    uint64_t opt_step_count = 0;

    static inline uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

    int add_aux(const std::string& name, std::vector<uint64_t> shape, float wd, bool need_f16 = false) {
        AuxParam p;
        p.name = name;
        p.shape = std::move(shape);
        uint32_t n = 1;
        for (auto s : p.shape) n *= (uint32_t)s;
        p.n_elems = n;
        p.wd = wd;
        p.need_f16 = need_f16;
        p.w = ctx->alloc_buf((VkDeviceSize)n * 4);
        p.g = ctx->alloc_buf((VkDeviceSize)n * 4);
        p.m = ctx->alloc_buf((VkDeviceSize)n * 4);
        p.v = ctx->alloc_buf((VkDeviceSize)n * 4);
        ctx->zero_buf(p.g);
        ctx->zero_buf(p.m);
        ctx->zero_buf(p.v);
        if (need_f16) p.w_f16 = ctx->alloc_buf((VkDeviceSize)n * 2);
        int id = (int)aux.size();
        aux.push_back(p);
        aux_map[name] = id;
        return id;
    }

    int add_primal(const std::string& name, uint32_t out_f, uint32_t in_f, int blk_idx) {
        PrimalQ8Layer l;
        l.name = name;
        l.out_f = out_f;
        l.in_f = in_f;
        if (blk_idx >= (int)LOOP_START && blk_idx < (int)LOOP_END) {
            l.is_loop_layer = true;
            l.loop_passes = LOOP_PASSES;
        }
        uint64_t n = (uint64_t)out_f * in_f;
        l.q = ctx->alloc_buf(n);
        l.d = ctx->alloc_buf((n / 32ULL) * 2ULL);
        l.vote_buf = ctx->alloc_buf(n);
        l.w_f16 = ctx->alloc_buf(n * 2ULL);
        l.stats = ctx->alloc_buf(16);
        int id = (int)primal.size();
        primal.push_back(l);
        primal_map[name] = id;
        return id;
    }

    void init(VkCtx* c, uint32_t batch_size, uint32_t seq_len) {
        ctx = c;
        B = batch_size;
        T = seq_len;
        M = B * T;

        emb_idx = add_aux("emb.weight", {VOCAB, D}, 0.05f, true);
        norm_f_idx = add_aux("norm_f.weight", {D}, 0.0f);

        for (uint32_t li = 0; li < N_LAYERS; ++li) {
            auto& b = blocks[li];
            b.is_ca3 = (li == 3 || li == 7 || li == 11 || li == 15);
            std::string pfx = "blocks." + std::to_string(li) + ".";
            if (b.is_ca3) {
                b.attn_norm = add_aux(pfx + "attn.norm.weight", {D}, 0.0f);
                b.attn_qkv = add_primal(pfx + "attn.qkv", QKV_DIM, D, (int)li);
                b.attn_out = add_primal(pfx + "attn.out", D, D, (int)li);
            } else {
                b.stp_norm = add_aux(pfx + "stp.norm.weight", {D}, 0.0f);
                b.stp_wq = add_primal(pfx + "stp.w_q", STP_INNER, D, (int)li);
                b.stp_wk = add_primal(pfx + "stp.w_k", STP_INNER, D, (int)li);
                b.stp_wv = add_primal(pfx + "stp.w_v", STP_INNER, D, (int)li);
                b.stp_wdepl = add_primal(pfx + "stp.w_depl", STP_H, D, (int)li);
                b.stp_depl_bias = add_aux(pfx + "stp.w_depl.bias", {STP_H}, 0.0f);
                b.stp_decay_logit = add_aux(pfx + "stp.decay_logit", {STP_H}, 0.0f);
                b.stp_wout = add_primal(pfx + "stp.w_out", D, STP_INNER, (int)li);
            }
            b.norm_s = add_aux(pfx + "norm_s.weight", {D}, 0.0f);
            b.logit_fast = add_aux(pfx + "scan.logit_fast", {D}, 0.0f);
            b.logit_slow = add_aux(pfx + "scan.logit_slow", {D}, 0.0f);
            b.norm_a = add_aux(pfx + "mlp.norm_a.weight", {D}, 0.0f);
            b.norm_b = add_aux(pfx + "mlp.norm_b.weight", {D}, 0.0f);
            b.w_gate = add_primal(pfx + "mlp.w_gate", FFN, D, (int)li);
            b.w_up = add_primal(pfx + "mlp.w_up", FFN, D, (int)li);
            b.w_down = add_primal(pfx + "mlp.w_down", D, FFN, (int)li);
        }

        kan_norm   = add_aux("kan_bridge.norm.weight", {D}, 0.0f);
        kan_down   = add_aux("kan_bridge.down_proj.weight", {BR_R, D}, 0.05f, true);
        kan_pe     = add_aux("kan_bridge.pass_embedding.weight", {2, BR_R}, 0.05f);
        kan_base   = add_aux("kan_bridge.kan.base_weight", {BR_R, BR_R}, 0.05f, true);
        kan_spline = add_aux("kan_bridge.kan.spline_weight", {BR_R, BR_R * BR_G}, 0.05f, true);
        kan_up     = add_aux("kan_bridge.up_proj.weight", {D, BR_R}, 0.05f, true);
        kan_alpha  = add_aux("kan_bridge.alpha", {1}, 0.0f);

        for (int i = 0; i < 6; ++i) {
            std::string pfx = "attn_res." + std::to_string(i) + ".";
            attn_res[i].query = add_aux(pfx + "query", {D}, 0.0f);
            attn_res[i].norm_w = add_aux(pfx + "norm_w", {D}, 0.0f);
            attn_res[i].scalars = add_aux(pfx + "scalars", {2}, 0.0f);
        }

        // Logical pass mapping: 0..3 -> 0..3, 4..11 -> 4..11, 12..19 -> 4..11, 20..23 -> 12..15
        for (uint32_t lp = 0; lp < N_LOGICAL; ++lp) {
            int pl = (lp < 4) ? (int)lp : (lp < 12) ? (int)lp : (lp < 20) ? (int)(lp - 8) : (int)(lp - 8);
            auto& a = acts[lp];
            a.phys_layer = pl;
            a.is_ca3 = blocks[pl].is_ca3;
            a.x_in = ctx->alloc_buf((VkDeviceSize)M * D * 2);
            if (a.is_ca3) {
                a.ca3_q = ctx->alloc_buf((VkDeviceSize)B * HQ * T * HD * 2);
                a.ca3_k = ctx->alloc_buf((VkDeviceSize)B * HKV * T * HD * 2);
                a.ca3_v = ctx->alloc_buf((VkDeviceSize)B * HKV * T * HD * 2);
                a.ca3_o = ctx->alloc_buf((VkDeviceSize)M * D * 2);
                a.ca3_lse = ctx->alloc_buf((VkDeviceSize)B * HQ * T * 4);
            } else {
                a.stp_qr = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_kr = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_vr = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_dr = ctx->alloc_buf((VkDeviceSize)M * STP_H * 2);
                a.stp_qn = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_kn = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_ve = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
                a.stp_y  = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
            }
            a.x_mid = ctx->alloc_buf((VkDeviceSize)M * D * 2);
            a.hf    = ctx->alloc_buf((VkDeviceSize)M * D * 2);
            a.hs    = ctx->alloc_buf((VkDeviceSize)M * D * 2);
            a.mlp_g = ctx->alloc_buf((VkDeviceSize)M * FFN * 2);
            a.mlp_u = ctx->alloc_buf((VkDeviceSize)M * FFN * 2);
        }

        bs_buf   = ctx->alloc_buf((VkDeviceSize)6 * M * D * 2);
        d_bs_buf = ctx->alloc_buf((VkDeviceSize)6 * M * D * 2);
        for (int i = 1; i < 6; ++i) ar_cur_in[i] = ctx->alloc_buf((VkDeviceSize)M * D * 2);

        kan_h_in  = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        kan_hn    = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        kan_zraw  = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        kan_z     = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        kan_zsilu = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        kan_rbf   = ctx->alloc_buf((VkDeviceSize)M * BR_R * BR_G * 2);
        kan_zkan  = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        kan_d     = ctx->alloc_buf((VkDeviceSize)M * D * 2);

        h_final   = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        p1_sub_in = ctx->alloc_buf((VkDeviceSize)(M / AUX_STRIDE) * D * 2);
        p1_sub_n  = ctx->alloc_buf((VkDeviceSize)(M / AUX_STRIDE) * D * 2);

        x_ids_buf     = ctx->alloc_buf((VkDeviceSize)M * 4);
        y_ids_buf     = ctx->alloc_buf((VkDeviceSize)M * 4);
        y_sub_buf     = ctx->alloc_buf((VkDeviceSize)(M / AUX_STRIDE) * 4);
        logits_buf    = ctx->alloc_buf((VkDeviceSize)CE_CHUNK * VOCAB * 2);
        loss_rows_buf = ctx->alloc_buf((VkDeviceSize)CE_CHUNK * 4);
        dx_a = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        dx_b = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        dx_c = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        tmp_d1 = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        tmp_d2 = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        tmp_d3 = ctx->alloc_buf((VkDeviceSize)M * D * 2);
        tmp_ffn1 = ctx->alloc_buf((VkDeviceSize)M * FFN * 2);
        tmp_ffn2 = ctx->alloc_buf((VkDeviceSize)M * FFN * 2);
        tmp_ffn3 = ctx->alloc_buf((VkDeviceSize)M * FFN * 2);
        tmp_qkv  = ctx->alloc_buf((VkDeviceSize)M * QKV_DIM * 2);
        tmp_ca3_dq   = ctx->alloc_buf((VkDeviceSize)B * HQ * T * HD * 2);
        tmp_ca3_dk   = ctx->alloc_buf((VkDeviceSize)B * HKV * T * HD * 2);
        tmp_ca3_dv   = ctx->alloc_buf((VkDeviceSize)B * HKV * T * HD * 2);
        tmp_ca3_drow = ctx->alloc_buf((VkDeviceSize)B * HQ * T * 4);
        tmp_stp1   = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
        tmp_stp2   = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
        tmp_stp3   = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
        tmp_stp4   = ctx->alloc_buf((VkDeviceSize)M * STP_INNER * 2);
        tmp_stp_dr = ctx->alloc_buf((VkDeviceSize)M * STP_H * 2);
        tmp_kan_r1  = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        tmp_kan_r2  = ctx->alloc_buf((VkDeviceSize)M * BR_R * 2);
        tmp_kan_rbf = ctx->alloc_buf((VkDeviceSize)M * BR_R * BR_G * 2);
        grad_w_buf  = ctx->alloc_buf((VkDeviceSize)FFN * D * 4);
        partial1    = ctx->alloc_buf((VkDeviceSize)65536 * 4);
        partial2    = ctx->alloc_buf((VkDeviceSize)65536 * 4);
        partial3    = ctx->alloc_buf((VkDeviceSize)65536 * 4);
        norm_sq_buf = ctx->alloc_buf(16);
        flips_buf   = ctx->alloc_buf(16);
        rebal_cnt_buf = ctx->alloc_buf(16);
        dummy_buf   = ctx->alloc_buf(64);
        ctx->submit_and_wait();

        fprintf(stderr, "[Echo1Model] Initialized B=%u T=%u | %zu PRIMAL layers, %zu Aux params | VRAM=%.1f MB\n",
                B, T, primal.size(), aux.size(), (double)ctx->total_vram_alloc / (1024.0 * 1024.0));
    }

    // ---- Load & Save .vkbin ----
    void load_vkbin(const VkBinFile& bf, bool load_opt = true) {
        opt_step_count = bf.step;
        for (auto& l : primal) {
            auto iq = bf.tensors.at(l.name + ".q");
            auto id = bf.tensors.at(l.name + ".d");
            auto iv = bf.tensors.at(l.name + ".vote_buf");
            ctx->upload(l.q, iq.data.data(), iq.data.size());
            ctx->upload(l.d, id.data.data(), id.data.size());
            ctx->upload(l.vote_buf, iv.data.data(), iv.data.size());
        }
        for (auto& p : aux) {
            if (p.name.size() > 8 && p.name.substr(p.name.size() - 8) == ".scalars") {
                std::string pfx = p.name.substr(0, p.name.size() - 7); // "attn_res.i."
                float sc[2] = {0.0f, 0.0f};
                memcpy(&sc[0], bf.tensors.at(pfx + "latest_bias").data.data(), 4);
                memcpy(&sc[1], bf.tensors.at(pfx + "mix_gate").data.data(), 4);
                ctx->upload(p.w, sc, 8);
                if (load_opt && bf.tensors.count("opt_m." + pfx + "latest_bias")) {
                    float sm[2], sv[2];
                    memcpy(&sm[0], bf.tensors.at("opt_m." + pfx + "latest_bias").data.data(), 4);
                    memcpy(&sm[1], bf.tensors.at("opt_m." + pfx + "mix_gate").data.data(), 4);
                    memcpy(&sv[0], bf.tensors.at("opt_v." + pfx + "latest_bias").data.data(), 4);
                    memcpy(&sv[1], bf.tensors.at("opt_v." + pfx + "mix_gate").data.data(), 4);
                    ctx->upload(p.m, sm, 8);
                    ctx->upload(p.v, sv, 8);
                }
            } else {
                auto& tw = bf.tensors.at(p.name);
                ctx->upload(p.w, tw.data.data(), tw.data.size());
                if (load_opt && bf.tensors.count("opt_m." + p.name)) {
                    ctx->upload(p.m, bf.tensors.at("opt_m." + p.name).data.data(), (VkDeviceSize)p.n_elems * 4);
                    ctx->upload(p.v, bf.tensors.at("opt_v." + p.name).data.data(), (VkDeviceSize)p.n_elems * 4);
                }
            }
        }
        sync_weights_f16();
        ctx->submit_and_wait();
    }

    void save_vkbin(VkBinFile& bf, uint64_t step, float best_ppl) {
        ctx->submit_and_wait();
        bf.step = step;
        bf.best_ppl = best_ppl;
        bf.tensors.clear();
        for (auto& l : primal) {
            auto put = [&](const std::string& nm, uint32_t code, std::vector<uint64_t> sh, const VkBuf& b, size_t nbytes) {
                VkBinTensor t; t.name = nm; t.dtype_code = code; t.shape = std::move(sh); t.data.resize(nbytes);
                ctx->download(t.data.data(), b, nbytes);
                bf.tensors[nm] = std::move(t);
            };
            put(l.name + ".q", 2, {l.out_f, l.in_f}, l.q, (size_t)l.out_f * l.in_f);
            put(l.name + ".d", 1, {l.out_f, l.in_f / 32u}, l.d, (size_t)l.out_f * (l.in_f / 32u) * 2);
            put(l.name + ".vote_buf", 2, {l.out_f, l.in_f}, l.vote_buf, (size_t)l.out_f * l.in_f);
        }
        for (auto& p : aux) {
            if (p.name.size() > 8 && p.name.substr(p.name.size() - 8) == ".scalars") {
                std::string pfx = p.name.substr(0, p.name.size() - 7);
                float sw[2], sm[2], sv[2];
                ctx->download(sw, p.w, 8); ctx->download(sm, p.m, 8); ctx->download(sv, p.v, 8);
                auto put1 = [&](const std::string& nm, float val) {
                    VkBinTensor t; t.name = nm; t.dtype_code = 0; t.shape = {1}; t.data.resize(4);
                    memcpy(t.data.data(), &val, 4); bf.tensors[nm] = std::move(t);
                };
                put1(pfx + "latest_bias", sw[0]); put1(pfx + "mix_gate", sw[1]);
                put1("opt_m." + pfx + "latest_bias", sm[0]); put1("opt_m." + pfx + "mix_gate", sm[1]);
                put1("opt_v." + pfx + "latest_bias", sv[0]); put1("opt_v." + pfx + "mix_gate", sv[1]);
            } else {
                auto putf = [&](const std::string& nm, const VkBuf& b) {
                    VkBinTensor t; t.name = nm; t.dtype_code = 0; t.shape = p.shape; t.data.resize((size_t)p.n_elems * 4);
                    ctx->download(t.data.data(), b, t.data.size());
                    bf.tensors[nm] = std::move(t);
                };
                putf(p.name, p.w);
                putf("opt_m." + p.name, p.m);
                putf("opt_v." + p.name, p.v);
            }
        }
    }

    // ---- Low-level Op Dispatchers ----
    void gemm_nt(const VkCtx::Slice& A, const VkCtx::Slice& Bmat, const VkCtx::Slice& C,
                 uint32_t m, uint32_t n, uint32_t k, bool accum = false) {
        if ((m % 128u == 0) && (n % 128u == 0) && (k % 32u == 0)) {
            uint32_t pc[4] = {m, n, k, accum ? 1u : 0u};
            ctx->dispatch("gemm_nt_128", {A, Bmat, C}, pc, sizeof(pc), n / 128u, m / 128u, 1);
        } else {
            struct { uint32_t m, n, k, mode, acc; float sc; } pc{m, n, k, 0u, accum ? 1u : 0u, 1.0f};
            ctx->dispatch("gemm_small", {A, Bmat, C, dummy_buf}, &pc, sizeof(pc), cdiv(n, 16u), cdiv(m, 16u), 1);
        }
    }

    void gemm_nn(const VkCtx::Slice& A, const VkCtx::Slice& Bmat, const VkCtx::Slice& C,
                 uint32_t m, uint32_t n, uint32_t k, bool accum = false) {
        if ((m % 128u == 0) && (n % 128u == 0) && (k % 32u == 0)) {
            uint32_t pc[4] = {m, n, k, accum ? 1u : 0u};
            ctx->dispatch("gemm_nn_128", {A, Bmat, C}, pc, sizeof(pc), n / 128u, m / 128u, 1);
        } else {
            struct { uint32_t m, n, k, mode, acc; float sc; } pc{m, n, k, 1u, accum ? 1u : 0u, 1.0f};
            ctx->dispatch("gemm_small", {A, Bmat, C, dummy_buf}, &pc, sizeof(pc), cdiv(n, 16u), cdiv(m, 16u), 1);
        }
    }

    void gemm_tn_f32(const VkCtx::Slice& A, const VkCtx::Slice& Bmat, const VkCtx::Slice& C32,
                     uint32_t m, uint32_t n, uint32_t k, bool accum = false, float scale = 1.0f) {
        if ((m % 128u == 0) && (n % 128u == 0) && (k % 32u == 0)) {
            struct { uint32_t m, n, k, acc; float sc; } pc{m, n, k, accum ? 1u : 0u, scale};
            ctx->dispatch("gemm_tn_128", {A, Bmat, C32}, &pc, sizeof(pc), n / 128u, m / 128u, 1);
        } else {
            struct { uint32_t m, n, k, mode, acc; float sc; } pc{m, n, k, 2u, accum ? 1u : 0u, scale};
            ctx->dispatch("gemm_small", {A, Bmat, dummy_buf, C32}, &pc, sizeof(pc), cdiv(n, 16u), cdiv(m, 16u), 1);
        }
    }

    void add_f16(const VkCtx::Slice& A, const VkCtx::Slice& Bmat, const VkCtx::Slice& C, uint32_t n) {
        struct { uint32_t op, n, d, st; float al; } pc{0u, n, 0u, 0u, 0.0f};
        ctx->dispatch("elemwise", {A, Bmat, C, dummy_buf}, &pc, sizeof(pc), cdiv(n, 256u));
    }

    void cast_f32_to_f16(const VkBuf& src32, const VkBuf& dst16, uint32_t n) {
        struct { uint32_t op, n, d, st; float al; } pc{1u, n, 0u, 0u, 0.0f};
        ctx->dispatch("elemwise", {dummy_buf, dummy_buf, dst16, src32}, &pc, sizeof(pc), cdiv(n, 256u));
    }

    void rmsnorm_fwd(const VkCtx::Slice& X, int w_aux, const VkCtx::Slice& Y, uint32_t rows, uint32_t dim = D) {
        struct { uint32_t m, d; float eps; } pc{rows, dim, EPS};
        ctx->dispatch("rmsnorm_fwd", {X, aux[w_aux].w, Y}, &pc, sizeof(pc), rows);
    }

    void reduce_rows_add(const VkBuf& partial, const VkBuf& out, uint32_t R, uint32_t N,
                         uint32_t mode = 0, uint32_t out_idx = 0, bool accum = true, float scale = 1.0f) {
        struct { uint32_t R, N, mode, oidx, acc; float sc; } pc{R, N, mode, out_idx, accum ? 1u : 0u, scale};
        uint32_t gx = (mode == 0u) ? cdiv(N, 256u) : 1u;
        ctx->dispatch("reduce_rows_add", {partial, out}, &pc, sizeof(pc), gx);
    }

    void rmsnorm_bwd(const VkCtx::Slice& X, const VkCtx::Slice& DY, int w_aux, const VkCtx::Slice& DX,
                     uint32_t rows, float inv_scale, bool accum_dx = false, uint32_t dim = D) {
        struct { uint32_t m, d, acc; float eps, inv_s; } pc{rows, dim, accum_dx ? 1u : 0u, EPS, inv_scale};
        ctx->dispatch("rmsnorm_bwd", {X, DY, aux[w_aux].w, DX, partial1}, &pc, sizeof(pc), 64u);
        reduce_rows_add(partial1, aux[w_aux].g, 64u, dim, 0u, 0u, true, 1.0f);
    }

    void sync_weights_f16() {
        for (auto& l : primal) {
            uint32_t n_blk = (l.out_f * l.in_f) / 32u;
            uint32_t pc[1] = {n_blk};
            ctx->dispatch("primal_dequant", {l.q, l.d, l.w_f16}, pc, sizeof(pc), cdiv(n_blk * 8u, 256u), 1, 1, false);
        }
        for (auto& p : aux) {
            if (p.need_f16) cast_f32_to_f16(p.w, p.w_f16, p.n_elems);
        }
        ctx->barrier();
    }

    void primal_accumulate_votes(int pidx, const VkCtx::Slice& dY, const VkCtx::Slice& X,
                                 uint32_t rows, float vote_gain, float vote_clip = 16.0f) {
        if (vote_gain <= 0.0f) return;
        auto& l = primal[pidx];
        // grad_w[out_f, in_f] = dY[rows, out_f]^T @ X[rows, in_f] (scale-invariant in PRIMAL!)
        gemm_tn_f32(dY, X, grad_w_buf, l.out_f, l.in_f, rows, false, 1.0f);
        uint32_t n_blk = (l.out_f * l.in_f) / 32u;
        uint32_t n_el = l.out_f * l.in_f;
        ctx->dispatch("primal_d_rms", {l.d, l.stats}, &n_blk, 4, 1);
        uint32_t nwg = std::min(512u, cdiv(n_el, 256u));
        struct { uint32_t n, sa; } pc1{n_el, 1u};
        ctx->dispatch("primal_vote_rms", {grad_w_buf, l.d, l.stats, partial1}, &pc1, sizeof(pc1), nwg);
        reduce_rows_add(partial1, l.stats, nwg, 1u, 1u, 1u, false, 1.0f);
        l.rng_step = (l.rng_step + 1u) & 0x7FFFFFFFu;
        struct { uint32_t n, sa; float vg, vc; uint32_t seed; } pc2{n_el, 1u, vote_gain, vote_clip, l.rng_step + 7u};
        ctx->dispatch("primal_vote_acc", {grad_w_buf, l.d, l.stats, l.vote_buf}, &pc2, sizeof(pc2), cdiv(n_el, 256u));
    }

    void primal_linear_bwd(int pidx, const VkCtx::Slice& dY, const VkCtx::Slice& X, const VkCtx::Slice& dX,
                           uint32_t rows, float vote_gain, bool accum_dx = false) {
        auto& l = primal[pidx];
        gemm_nn(dY, l.w_f16, dX, rows, l.in_f, l.out_f, accum_dx);
        primal_accumulate_votes(pidx, dY, X, rows, vote_gain);
    }

    // ---- Block Forward & Backward ----
    void block_fwd(uint32_t lp, const VkBuf& x_cur, const VkBuf& x_out) {
        auto& a = acts[lp];
        auto& b = blocks[a.phys_layer];
        ctx->copy_buf(x_cur, a.x_in, (VkDeviceSize)M * D * 2);

        if (b.is_ca3) {
            rmsnorm_fwd(a.x_in, b.attn_norm, tmp_d1, M);
            gemm_nt(tmp_d1, primal[b.attn_qkv].w_f16, tmp_qkv, M, QKV_DIM, D);
            uint32_t pc_sp[5] = {B, T, HQ, HKV, HD};
            uint32_t tot_pairs = B * T * (HQ + 2u * HKV) * (HD / 2u);
            ctx->dispatch("ca3_qkv_split_rope", {tmp_qkv, a.ca3_q, a.ca3_k, a.ca3_v}, pc_sp, sizeof(pc_sp), cdiv(tot_pairs, 256u));
            uint32_t pc_fa[4] = {B, T, HQ, HKV};
            ctx->dispatch("ca3_flash_fwd", {a.ca3_q, a.ca3_k, a.ca3_v, a.ca3_o, a.ca3_lse}, pc_fa, sizeof(pc_fa), cdiv(T, 16u), B * HQ);
            gemm_nt(a.ca3_o, primal[b.attn_out].w_f16, tmp_d1, M, D, D);
            add_f16(a.x_in, tmp_d1, a.x_mid, M * D);
        } else {
            rmsnorm_fwd(a.x_in, b.stp_norm, tmp_d1, M);
            gemm_nt(tmp_d1, primal[b.stp_wq].w_f16, a.stp_qr, M, STP_INNER, D);
            gemm_nt(tmp_d1, primal[b.stp_wk].w_f16, a.stp_kr, M, STP_INNER, D);
            gemm_nt(tmp_d1, primal[b.stp_wv].w_f16, a.stp_vr, M, STP_INNER, D);
            gemm_nt(tmp_d1, primal[b.stp_wdepl].w_f16, a.stp_dr, M, STP_H, D);
            uint32_t pc_pr[3] = {M, STP_H, STP_K};
            ctx->dispatch("stp_prep_fwd", {a.stp_qr, a.stp_kr, a.stp_vr, a.stp_dr,
                aux[b.stp_depl_bias].w, aux[b.stp_decay_logit].w, a.stp_qn, a.stp_kn, a.stp_ve},
                pc_pr, sizeof(pc_pr), cdiv(M * STP_H, 256u));
            uint32_t pc_rec[3] = {B, T, STP_H};
            ctx->dispatch("stp_rec_fwd", {a.stp_qn, a.stp_kn, a.stp_ve, aux[b.stp_decay_logit].w, a.stp_y},
                pc_rec, sizeof(pc_rec), B * STP_H);
            gemm_nt(a.stp_y, primal[b.stp_wout].w_f16, tmp_d1, M, D, STP_INNER);
            add_f16(a.x_in, tmp_d1, a.x_mid, M * D);
        }

        // Scan + DualTimescaleSwiGLU MLP
        rmsnorm_fwd(a.x_mid, b.norm_s, tmp_d1, M);
        uint32_t pc_sc[3] = {B, T, D};
        ctx->dispatch("dual_exp_scan_fwd", {tmp_d1, aux[b.logit_fast].w, aux[b.logit_slow].w, a.hf, a.hs},
            pc_sc, sizeof(pc_sc), cdiv(B * D, 256u));

        // g = w_gate(norm_a(h_slow)), u = w_up(norm_b(h_fast))
        rmsnorm_fwd(a.hs, b.norm_a, tmp_d1, M);
        gemm_nt(tmp_d1, primal[b.w_gate].w_f16, a.mlp_g, M, FFN, D);
        rmsnorm_fwd(a.hf, b.norm_b, tmp_d2, M);
        gemm_nt(tmp_d2, primal[b.w_up].w_f16, a.mlp_u, M, FFN, D);
        uint32_t n_ffn = M * FFN;
        ctx->dispatch("swiglu_fwd", {a.mlp_g, a.mlp_u, tmp_ffn1}, &n_ffn, 4, cdiv(n_ffn, 256u));
        gemm_nt(tmp_ffn1, primal[b.w_down].w_f16, tmp_d1, M, D, FFN);
        add_f16(a.x_mid, tmp_d1, x_out, M * D);
    }

    void block_bwd(uint32_t lp, const VkBuf& d_out, const VkBuf& d_in,
                   float vote_gain_base, float loop_gain_exp, float inv_scale) {
        auto& a = acts[lp];
        auto& b = blocks[a.phys_layer];
        float vg = vote_gain_base;
        if (primal[b.w_down].is_loop_layer) {
            vg = vote_gain_base / powf((float)LOOP_PASSES, loop_gain_exp);
        }

        // 1. SwiGLU MLP backward: d_out enters x_mid residual AND w_down
        uint32_t n_ffn = M * FFN;
        ctx->dispatch("swiglu_fwd", {a.mlp_g, a.mlp_u, tmp_ffn1}, &n_ffn, 4, cdiv(n_ffn, 256u)); // recompute swiglu_out
        primal_linear_bwd(b.w_down, d_out, tmp_ffn1, tmp_ffn2, M, vg, false); // tmp_ffn2 = d_swiglu
        ctx->dispatch("swiglu_bwd", {a.mlp_g, a.mlp_u, tmp_ffn2, tmp_ffn1, tmp_ffn3}, &n_ffn, 4, cdiv(n_ffn, 256u));
        // tmp_ffn1 = d_g (for w_gate / norm_a / h_slow), tmp_ffn3 = d_u (for w_up / norm_b / h_fast)
        rmsnorm_fwd(a.hs, b.norm_a, tmp_d1, M);
        primal_linear_bwd(b.w_gate, tmp_ffn1, tmp_d1, tmp_d2, M, vg, false);
        rmsnorm_bwd(a.hs, tmp_d2, b.norm_a, tmp_d3, M, inv_scale, false); // tmp_d3 = d_hs

        rmsnorm_fwd(a.hf, b.norm_b, tmp_d1, M);
        primal_linear_bwd(b.w_up, tmp_ffn3, tmp_d1, tmp_d2, M, vg, false);
        rmsnorm_bwd(a.hf, tmp_d2, b.norm_b, dx_c, M, inv_scale, false);   // dx_c = d_hf

        // 2. DualExpScan + norm_s backward
        rmsnorm_fwd(a.x_mid, b.norm_s, tmp_d1, M); // recompute norm_s(x_mid)
        struct { uint32_t B, T, D; float inv_s; } pc_scb{B, T, D, inv_scale};
        ctx->dispatch("dual_exp_scan_bwd", {tmp_d1, a.hf, a.hs, dx_c, tmp_d3,
            aux[b.logit_fast].w, aux[b.logit_slow].w, tmp_d2, partial1, partial2},
            &pc_scb, sizeof(pc_scb), cdiv(B * D, 256u));
        reduce_rows_add(partial1, aux[b.logit_fast].g, B, D, 0u, 0u, true, 1.0f);
        reduce_rows_add(partial2, aux[b.logit_slow].g, B, D, 0u, 0u, true, 1.0f);
        // d_x_mid = d_out + rmsnorm_bwd(norm_s, tmp_d2)
        ctx->copy_buf(d_out, dx_c, (VkDeviceSize)M * D * 2);
        rmsnorm_bwd(a.x_mid, tmp_d2, b.norm_s, dx_c, M, inv_scale, true); // dx_c = d_x_mid

        // 3. Mixer backward: d_in = d_x_mid + mixer_bwd(d_x_mid)
        ctx->copy_buf(dx_c, d_in, (VkDeviceSize)M * D * 2);
        if (b.is_ca3) {
            primal_linear_bwd(b.attn_out, dx_c, a.ca3_o, tmp_d1, M, vg, false); // tmp_d1 = dO
            uint32_t pc_fa[4] = {B, T, HQ, HKV};
            ctx->dispatch("ca3_flash_bwd_dq", {a.ca3_q, a.ca3_k, a.ca3_v, a.ca3_o, tmp_d1, a.ca3_lse, tmp_ca3_dq, tmp_ca3_drow},
                pc_fa, sizeof(pc_fa), cdiv(T, 16u), B * HQ);
            ctx->dispatch("ca3_flash_bwd_dkv", {a.ca3_q, a.ca3_k, a.ca3_v, tmp_d1, a.ca3_lse, tmp_ca3_drow, tmp_ca3_dk, tmp_ca3_dv},
                pc_fa, sizeof(pc_fa), cdiv(T, 16u), B * HKV);
            uint32_t pc_mg[5] = {B, T, HQ, HKV, HD};
            uint32_t tot_pairs = B * T * (HQ + 2u * HKV) * (HD / 2u);
            ctx->dispatch("ca3_qkv_merge_rope_bwd", {tmp_ca3_dq, tmp_ca3_dk, tmp_ca3_dv, tmp_qkv},
                pc_mg, sizeof(pc_mg), cdiv(tot_pairs, 256u));
            rmsnorm_fwd(a.x_in, b.attn_norm, tmp_d1, M);
            primal_linear_bwd(b.attn_qkv, tmp_qkv, tmp_d1, tmp_d2, M, vg, false);
            rmsnorm_bwd(a.x_in, tmp_d2, b.attn_norm, d_in, M, inv_scale, true);
        } else {
            primal_linear_bwd(b.stp_wout, dx_c, a.stp_y, tmp_stp1, M, vg, false); // tmp_stp1 = d_stp_y
            struct { uint32_t B, T, H; float inv_s; } pc_rq{B, T, STP_H, inv_scale};
            ctx->dispatch("stp_rec_bwd_q_a", {a.stp_qn, a.stp_kn, a.stp_ve, tmp_stp1,
                aux[b.stp_decay_logit].w, tmp_stp2, partial1},
                &pc_rq, sizeof(pc_rq), B * STP_H); // tmp_stp2 = d_qn
            reduce_rows_add(partial1, aux[b.stp_decay_logit].g, B, STP_H, 0u, 0u, true, 1.0f);
            uint32_t pc_rkv[3] = {B, T, STP_H};
            ctx->dispatch("stp_rec_bwd_k_v", {a.stp_qn, a.stp_kn, a.stp_ve, tmp_stp1,
                aux[b.stp_decay_logit].w, tmp_stp3, tmp_stp4},
                pc_rkv, sizeof(pc_rkv), B * STP_H); // tmp_stp3 = d_kn, tmp_stp4 = d_ve
            // STP prep backward -> lock-free partial1/partial2 reductions!
            uint32_t nwg_pb = cdiv(M * STP_H, 256u);
            struct { uint32_t M, H, K; float inv_s; } pc_pb{M, STP_H, STP_K, inv_scale};
            ctx->dispatch("stp_prep_bwd", {a.stp_qr, a.stp_kr, a.stp_vr, a.stp_dr,
                aux[b.stp_depl_bias].w, aux[b.stp_decay_logit].w,
                tmp_stp2, tmp_stp3, tmp_stp4,
                tmp_ffn1, tmp_ffn2, tmp_ffn3, tmp_stp_dr,
                partial1, partial2},
                &pc_pb, sizeof(pc_pb), nwg_pb);
            reduce_rows_add(partial1, aux[b.stp_depl_bias].g, nwg_pb, STP_H, 0u, 0u, true, 1.0f);
            reduce_rows_add(partial2, aux[b.stp_decay_logit].g, nwg_pb, STP_H, 0u, 0u, true, 1.0f);

            rmsnorm_fwd(a.x_in, b.stp_norm, tmp_d1, M);
            primal_linear_bwd(b.stp_wq, tmp_ffn1, tmp_d1, tmp_d2, M, vg, false);
            primal_linear_bwd(b.stp_wk, tmp_ffn2, tmp_d1, tmp_d2, M, vg, true);
            primal_linear_bwd(b.stp_wv, tmp_ffn3, tmp_d1, tmp_d2, M, vg, true);
            primal_linear_bwd(b.stp_wdepl, tmp_stp_dr, tmp_d1, tmp_d2, M, vg, true);
            rmsnorm_bwd(a.x_in, tmp_d2, b.stp_norm, d_in, M, inv_scale, true);
        }
    }

    // ---- AttnRes & KAN Bridge helpers ----
    void run_attn_res_fwd(uint32_t ar_i, const VkBuf& cur_in, const VkBuf& out) {
        VkDeviceSize md2 = (VkDeviceSize)M * D * 2;
        if (ar_i == 0) {
            ctx->copy_buf(cur_in, out, md2);
            ctx->copy_buf(out, bs_buf, md2, 0, 0);
            return;
        }
        ctx->copy_buf(cur_in, ar_cur_in[ar_i], md2);
        auto& ar = attn_res[ar_i];
        struct { uint32_t M, D, K; float eps; } pc{M, D, ar_i + 1u, EPS};
        ctx->dispatch("attn_res_fwd", {bs_buf, ar_cur_in[ar_i], aux[ar.query].w, aux[ar.norm_w].w, aux[ar.scalars].w, out},
            &pc, sizeof(pc), M);
        ctx->copy_buf(out, bs_buf, md2, 0, ar_i * md2);
    }

    void run_attn_res_bwd(uint32_t ar_i, const VkBuf& d_out, const VkBuf& d_cur, float inv_scale) {
        if (ar_i == 0) {
            ctx->copy_buf(d_out, d_cur, (VkDeviceSize)M * D * 2);
            return;
        }
        auto& ar = attn_res[ar_i];
        struct { uint32_t M, D, K; float eps, inv_s; } pc{M, D, ar_i + 1u, EPS, inv_scale};
        ctx->dispatch("attn_res_bwd", {bs_buf, ar_cur_in[ar_i], d_out,
            aux[ar.query].w, aux[ar.norm_w].w, aux[ar.scalars].w,
            d_cur, d_bs_buf, partial1, partial2, partial3},
            &pc, sizeof(pc), 64u);
        reduce_rows_add(partial1, aux[ar.query].g, 64u, D, 0u, 0u, true, 1.0f);
        reduce_rows_add(partial2, aux[ar.norm_w].g, 64u, D, 0u, 0u, true, 1.0f);
        reduce_rows_add(partial3, aux[ar.scalars].g, 64u, 2u, 0u, 0u, true, 1.0f);
    }

    void add_dbs_to(uint32_t bs_i, const VkBuf& d_x) {
        VkDeviceSize md2 = (VkDeviceSize)M * D * 2;
        VkCtx::Slice sl(d_bs_buf, bs_i * md2, md2);
        add_f16(d_x, sl, d_x, M * D);
    }

    void kan_bridge_fwd(const VkBuf& h_in, const VkBuf& h_out) {
        ctx->copy_buf(h_in, kan_h_in, (VkDeviceSize)M * D * 2);
        rmsnorm_fwd(kan_h_in, kan_norm, kan_hn, M);
        gemm_nt(kan_hn, aux[kan_down].w_f16, kan_zraw, M, BR_R, D);
        uint32_t pc_kp[4] = {M, BR_R, BR_G, 0u}; // pass_idx = 0 for pass 1
        ctx->dispatch("kan_prep_fwd", {kan_zraw, aux[kan_pe].w, kan_z, kan_zsilu, kan_rbf},
            pc_kp, sizeof(pc_kp), cdiv(M * BR_R, 256u));
        gemm_nt(kan_zsilu, aux[kan_base].w_f16, kan_zkan, M, BR_R, BR_R, false);
        gemm_nt(kan_rbf, aux[kan_spline].w_f16, kan_zkan, M, BR_R, BR_R * BR_G, true);
        gemm_nt(kan_zkan, aux[kan_up].w_f16, kan_d, M, D, BR_R, false);
        struct { uint32_t n, mode; float inv_s; } pc_ko{M * D, 0u, 0.0f};
        ctx->dispatch("kan_out_fwd_bwd", {kan_h_in, kan_d, aux[kan_alpha].w, h_out, aux[kan_alpha].g},
            &pc_ko, sizeof(pc_ko), cdiv(M * D, 256u));
    }

    void kan_bridge_bwd(const VkBuf& d_out, const VkBuf& d_in, float inv_scale) {
        ctx->copy_buf(d_out, d_in, (VkDeviceSize)M * D * 2); // residual branch
        uint32_t nwg_ko = cdiv(M * D, 256u);
        struct { uint32_t n, mode; float inv_s; } pc_ko{M * D, 1u, inv_scale};
        ctx->dispatch("kan_out_fwd_bwd", {d_out, kan_d, aux[kan_alpha].w, tmp_d1, partial1},
            &pc_ko, sizeof(pc_ko), nwg_ko); // tmp_d1 = d_d
        reduce_rows_add(partial1, aux[kan_alpha].g, nwg_ko, 1u, 1u, 0u, true, 1.0f);
        // up_proj: d = z_kan @ up^T
        gemm_nn(tmp_d1, aux[kan_up].w_f16, tmp_kan_r1, M, BR_R, D, false); // tmp_kan_r1 = d_zkan
        gemm_tn_f32(tmp_d1, kan_zkan, aux[kan_up].g, D, BR_R, M, true, inv_scale);
        // base_weight & spline_weight
        gemm_nn(tmp_kan_r1, aux[kan_base].w_f16, tmp_kan_r2, M, BR_R, BR_R, false); // d_zsilu
        gemm_tn_f32(tmp_kan_r1, kan_zsilu, aux[kan_base].g, BR_R, BR_R, M, true, inv_scale);
        gemm_nn(tmp_kan_r1, aux[kan_spline].w_f16, tmp_kan_rbf, M, BR_R * BR_G, BR_R, false); // d_rbf
        gemm_tn_f32(tmp_kan_r1, kan_rbf, aux[kan_spline].g, BR_R, BR_R * BR_G, M, true, inv_scale);
        // kan_prep_bwd -> tmp_kan_r1 = d_zraw (mode 0) + DPE column sum (mode 1)
        struct { uint32_t M, R, G, pidx, mode; float inv_s; } pc_kb0{M, BR_R, BR_G, 0u, 0u, inv_scale};
        ctx->dispatch("kan_prep_bwd", {kan_z, tmp_kan_r2, tmp_kan_rbf, tmp_kan_r1, aux[kan_pe].g},
            &pc_kb0, sizeof(pc_kb0), cdiv(M * BR_R, 256u));
        struct { uint32_t M, R, G, pidx, mode; float inv_s; } pc_kb1{M, BR_R, BR_G, 0u, 1u, inv_scale};
        ctx->dispatch("kan_prep_bwd", {kan_z, tmp_kan_r2, tmp_kan_rbf, tmp_kan_r1, aux[kan_pe].g},
            &pc_kb1, sizeof(pc_kb1), 1u);
        // down_proj: zraw = hn @ down^T
        gemm_nn(tmp_kan_r1, aux[kan_down].w_f16, tmp_d2, M, D, BR_R, false);
        gemm_tn_f32(tmp_kan_r1, kan_hn, aux[kan_down].g, BR_R, D, M, true, inv_scale);
        rmsnorm_bwd(kan_h_in, tmp_d2, kan_norm, d_in, M, inv_scale, true);
    }

    // ---- Chunked Softcapped Cross-Entropy (Forward + Optional Backward) ----
    float chunked_ce(const VkBuf& h_buf, const VkBuf& y_buf, const VkBuf& d_h_buf,
                     uint32_t n_toks, bool do_bwd, float pass_w, float inv_scale) {
        double loss_sum = 0.0;
        std::vector<float> host_losses(CE_CHUNK);
        float grad_scale = LOSS_SCALE * pass_w / (float)n_toks;

        for (uint32_t s = 0; s < n_toks; s += CE_CHUNK) {
            uint32_t c = std::min(CE_CHUNK, n_toks - s);
            VkCtx::Slice h_sl(h_buf, (VkDeviceSize)s * D * 2, (VkDeviceSize)c * D * 2);
            VkCtx::Slice y_sl(y_buf, (VkDeviceSize)s * 4, (VkDeviceSize)c * 4);
            VkCtx::Slice lg_sl(logits_buf, 0, (VkDeviceSize)c * VOCAB * 2);
            VkCtx::Slice ls_sl(loss_rows_buf, 0, (VkDeviceSize)c * 4);

            gemm_nt(h_sl, aux[emb_idx].w_f16, lg_sl, c, VOCAB, D, false);
            struct { uint32_t C, V, db; float sc, gs; } pc{c, VOCAB, do_bwd ? 1u : 0u, SOFTCAP, grad_scale};
            ctx->dispatch("ce_softcap_fwd_bwd", {lg_sl, y_sl, ls_sl}, &pc, sizeof(pc), c);

            if (do_bwd) {
                VkCtx::Slice dh_sl(d_h_buf, (VkDeviceSize)s * D * 2, (VkDeviceSize)c * D * 2);
                gemm_nn(lg_sl, aux[emb_idx].w_f16, dh_sl, c, D, VOCAB, false);
                gemm_tn_f32(lg_sl, h_sl, aux[emb_idx].g, VOCAB, D, c, true, inv_scale);
            }
            ctx->download(host_losses.data(), loss_rows_buf, (VkDeviceSize)c * 4);
            for (uint32_t i = 0; i < c; ++i) loss_sum += (double)host_losses[i];
        }
        return (float)(loss_sum / (double)n_toks);
    }

    // ---- Full Forward + Optional Backward Microbatch ----
    struct StepLosses { float p1 = 0.0f, p2 = 0.0f, total = 0.0f; };

    StepLosses run_microbatch(const uint32_t* x_ids, const uint32_t* y_ids,
                              bool do_bwd, float vote_gain_base, float loop_gain_exp,
                              uint32_t grad_accum, float pass1_w = 0.15f, float pass2_w = 0.85f) {
        ctx->upload(x_ids_buf, x_ids, (VkDeviceSize)M * 4);
        ctx->upload(y_ids_buf, y_ids, (VkDeviceSize)M * 4);
        uint32_t m_sub = M / AUX_STRIDE;
        std::vector<uint32_t> y_sub(m_sub);
        for (uint32_t i = 0; i < m_sub; ++i) y_sub[i] = y_ids[i * AUX_STRIDE];
        ctx->upload(y_sub_buf, y_sub.data(), (VkDeviceSize)m_sub * 4);

        const bool tr = (getenv("ECHO1_TRACE") != nullptr);
        auto trace = [&](const char* msg) {
            if (tr) { ctx->submit_and_wait(); fprintf(stderr, "[TRACE] %s\n", msg); fflush(stderr); }
        };

        // Embedding lookup -> dx_a
        uint32_t pc_em[2] = {M, D};
        ctx->dispatch("emb_fwd", {x_ids_buf, aux[emb_idx].w, dx_a}, pc_em, sizeof(pc_em), cdiv(M * D, 256u));
        trace("emb_fwd ok");

        // Prelude (logical 0..3) + attn_res[0]
        for (uint32_t lp = 0; lp < 4; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); if (tr) { ctx->submit_and_wait(); fprintf(stderr, "[TRACE] blk_fwd %u ok\n", lp); fflush(stderr); } }
        run_attn_res_fwd(0, dx_a, dx_b); std::swap(dx_a, dx_b);
        trace("prelude ok");

        // Loop Pass 0 (logical 4..11) + attn_res[1] after 7, attn_res[2] after 11
        for (uint32_t lp = 4; lp < 8; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); }
        run_attn_res_fwd(1, dx_a, dx_b); std::swap(dx_a, dx_b);
        trace("pass0_a ok");
        for (uint32_t lp = 8; lp < 12; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); }
        run_attn_res_fwd(2, dx_a, dx_b); std::swap(dx_a, dx_b); // bs[2] == pass_hiddens[0]!
        trace("pass0_b ok");

        // Pass 1 -> Pass 2 FastKAN Bridge
        kan_bridge_fwd(dx_a, dx_b); std::swap(dx_a, dx_b);
        trace("kan_fwd ok");

        // Loop Pass 1 (logical 12..19) + attn_res[3] after 15, attn_res[4] after 19
        for (uint32_t lp = 12; lp < 16; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); }
        run_attn_res_fwd(3, dx_a, dx_b); std::swap(dx_a, dx_b);
        for (uint32_t lp = 16; lp < 20; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); }
        run_attn_res_fwd(4, dx_a, dx_b); std::swap(dx_a, dx_b);
        trace("pass1 ok");

        // Coda (logical 20..23) + attn_res[5]
        for (uint32_t lp = 20; lp < 24; ++lp) { block_fwd(lp, dx_a, dx_b); std::swap(dx_a, dx_b); }
        run_attn_res_fwd(5, dx_a, dx_b); std::swap(dx_a, dx_b); // bs[5] == pre-norm_f!
        trace("coda ok");

        // Final norm_f -> h_final
        rmsnorm_fwd(dx_a, norm_f_idx, h_final, M);

        // Pass 1 auxiliary subsample gather + norm_f
        VkDeviceSize md2 = (VkDeviceSize)M * D * 2;
        VkCtx::Slice bs2_sl(bs_buf, 2 * md2, md2);
        {
            struct { uint32_t op, n, d, st; float al; } pc{2u, m_sub * D, D, AUX_STRIDE, 0.0f};
            ctx->dispatch("elemwise", {bs2_sl, dummy_buf, p1_sub_in, dummy_buf}, &pc, sizeof(pc), cdiv(m_sub * D, 256u));
        }
        rmsnorm_fwd(p1_sub_in, norm_f_idx, p1_sub_n, m_sub);
        trace("norm_f ok");

        float inv_scale = 1.0f / (LOSS_SCALE * (float)grad_accum);
        StepLosses out{};
        out.p2 = chunked_ce(h_final, y_ids_buf, tmp_d1, M, do_bwd, pass2_w, inv_scale);
        trace("ce_p2 ok");
        out.p1 = chunked_ce(p1_sub_n, y_sub_buf, tmp_d2, m_sub, do_bwd && pass1_w > 0.0f, pass1_w, inv_scale);
        trace("ce_p1 ok");
        out.total = pass2_w * out.p2 + pass1_w * out.p1;

        if (!do_bwd) return out;

        // Backward!
        ctx->zero_buf(d_bs_buf);
        if (pass1_w > 0.0f) {
            rmsnorm_bwd(p1_sub_in, tmp_d2, norm_f_idx, tmp_d3, m_sub, inv_scale, false);
            VkCtx::Slice dbs2_sl(d_bs_buf, 2 * md2, md2);
            struct { uint32_t op, n, d, st; float al; } pc{3u, m_sub * D, D, AUX_STRIDE, 0.0f};
            ctx->dispatch("elemwise", {tmp_d3, dbs2_sl, dummy_buf, dummy_buf}, &pc, sizeof(pc), cdiv(m_sub * D, 256u));
        }
        trace("bwd_p1_norm ok");

        VkCtx::Slice bs5_sl(bs_buf, 5 * md2, md2);
        rmsnorm_bwd(bs5_sl, tmp_d1, norm_f_idx, dx_a, M, inv_scale, false);
        trace("bwd_norm_f ok");

        run_attn_res_bwd(5, dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        trace("bwd_ar5 ok");
        for (int lp = 23; lp >= 20; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); if (tr) { ctx->submit_and_wait(); fprintf(stderr, "[TRACE] blk_bwd %d ok\n", lp); fflush(stderr); } }

        add_dbs_to(4, dx_a);
        run_attn_res_bwd(4, dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        for (int lp = 19; lp >= 16; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); }
        add_dbs_to(3, dx_a);
        run_attn_res_bwd(3, dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        for (int lp = 15; lp >= 12; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); }
        trace("bwd_pass1 ok");

        kan_bridge_bwd(dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        trace("bwd_kan ok");

        add_dbs_to(2, dx_a);
        run_attn_res_bwd(2, dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        for (int lp = 11; lp >= 8; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); }
        add_dbs_to(1, dx_a);
        run_attn_res_bwd(1, dx_a, dx_b, inv_scale); std::swap(dx_a, dx_b);
        for (int lp = 7; lp >= 4; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); }
        trace("bwd_pass0 ok");

        add_dbs_to(0, dx_a);
        for (int lp = 3; lp >= 0; --lp) { block_bwd((uint32_t)lp, dx_a, dx_b, vote_gain_base, loop_gain_exp, inv_scale); std::swap(dx_a, dx_b); }
        trace("bwd_prelude ok");

        struct { uint32_t M, D; float inv_s; } pc_eb{M, D, inv_scale};
        ctx->dispatch("emb_bwd", {x_ids_buf, dx_a, aux[emb_idx].g}, &pc_eb, sizeof(pc_eb), cdiv(D, 256u));
        trace("emb_bwd ok");

        ctx->submit_and_wait();
        return out;
    }

    // ---- Optimizer Step (Aux FP32 AdamW + PRIMAL V3_Q8_0 Vote Commit) ----
    double optimizer_step(float lr, int threshold, float decay, float discrete_wd,
                          float max_norm = 1.0f, bool return_flip_pct = false) {
        opt_step_count++;
        float bc1 = 1.0f - powf(0.9f, (float)opt_step_count);
        float bc2 = 1.0f - powf(0.95f, (float)opt_step_count);

        // 1. Lock-free global L2 grad norm across all Aux params
        ctx->zero_buf(norm_sq_buf);
        for (auto& p : aux) {
            uint32_t nwg = std::min(512u, cdiv(p.n_elems, 256u));
            struct { uint32_t n, mode; float lr, b1, b2, eps, wd, bc1, bc2, mn; } pc{
                p.n_elems, 0u, lr, 0.9f, 0.95f, 1e-8f, p.wd, bc1, bc2, max_norm};
            ctx->dispatch("adamw_aux", {p.w, p.g, p.m, p.v, partial1}, &pc, sizeof(pc), nwg);
            reduce_rows_add(partial1, norm_sq_buf, nwg, 1u, 1u, 0u, true, 1.0f);
        }

        // 2. Aux AdamW update + zero grad
        for (auto& p : aux) {
            struct { uint32_t n, mode; float lr, b1, b2, eps, wd, bc1, bc2, mn; } pc{
                p.n_elems, 1u, lr, 0.9f, 0.95f, 1e-8f, p.wd, bc1, bc2, max_norm};
            ctx->dispatch("adamw_aux", {p.w, p.g, p.m, p.v, norm_sq_buf}, &pc, sizeof(pc), cdiv(p.n_elems, 256u), 1, 1, false);
        }

        // 3. PRIMAL V3_Q8_0 commit votes
        ctx->zero_buf(flips_buf);
        uint64_t total_elems = 0;
        for (auto& l : primal) {
            uint32_t n_el = l.out_f * l.in_f;
            total_elems += n_el;
            l.cmt_step = (l.cmt_step + 1u) & 0x7FFFFFFFu;
            struct { uint32_t n; int th, ms; float dec, wd; uint32_t seed, ef; } pc{
                n_el, threshold, 1, decay, discrete_wd, l.cmt_step, 1u};
            ctx->dispatch("primal_commit", {l.q, l.vote_buf, flips_buf}, &pc, sizeof(pc), cdiv(n_el, 256u), 1, 1, false);
        }
        ctx->barrier();

        // 4. Refresh cached FP16 weights for next step!
        sync_weights_f16();
        ctx->submit_and_wait();

        if (return_flip_pct && total_elems > 0) {
            uint32_t flips = 0;
            ctx->download(&flips, flips_buf, 4);
            return 100.0 * (double)flips / (double)total_elems;
        }
        return 0.0;
    }

    uint32_t rebalance_scales(int rail_trigger = 122, float grow_factor = 1.15f, int threshold = 12, float max_d = 0.50f) {
        ctx->zero_buf(rebal_cnt_buf);
        for (auto& l : primal) {
            uint32_t n_blk = (l.out_f * l.in_f) / 32u;
            struct { uint32_t nb; int rt; float gf; int th; float md; uint32_t ef; } pc{
                n_blk, rail_trigger, grow_factor, threshold, max_d, 1u};
            ctx->dispatch("primal_rebalance", {l.q, l.d, l.vote_buf, rebal_cnt_buf}, &pc, sizeof(pc), cdiv(n_blk, 256u), 1, 1, false);
        }
        ctx->barrier();
        sync_weights_f16();
        ctx->submit_and_wait();
        uint32_t cnt = 0;
        ctx->download(&cnt, rebal_cnt_buf, 4);
        return cnt;
    }

    void zero_aux_grads() {
        for (auto& p : aux) ctx->zero_buf(p.g);
    }
};
