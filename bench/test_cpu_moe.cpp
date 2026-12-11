#include "../src/gguf.hpp"
#include "../src/cpu_kernels.hpp"
#include <cstdio>
#include <cmath>
#include <chrono>
#include <vector>
#include <random>

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    rq::GGUFFile gguf;
    const char* path = "/home/yank/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!gguf.load(path)) return 1;
    printf("Loaded GGUF: %zu tensors, %zu KV\n", gguf.tensors().size(), gguf.kv().size());

    // Test Q4_K (blk.0.ffn_gate_exps), Q5_K (blk.0.ffn_down_exps), Q6_K (blk.24.ffn_down_exps)
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    auto test_dot = [&](const char* tname, int k) {
        const auto& t = gguf.require_tensor(tname);
        std::vector<float> x(k), w_f32(k);
        for (int i = 0; i < k; ++i) x[i] = dist(rng);
        std::vector<rq::block_q8_K> xq(k / rq::QK_K);
        rq::quantize_row_q8_k(x.data(), xq.data(), k);

        double max_rel = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        const size_t rb = rq::ggml_row_bytes(t.type, k);
        for (int r = 0; r < 256; ++r) {
            const uint8_t* rp = t.data + (size_t)r * rb;
            float fast = 0.f;
            if (t.type == rq::GGMLType::Q4_K) {
                rq::dequant_row_q4_k((const rq::block_q4_K*)rp, w_f32.data(), k);
                fast = rq::vec_dot_q4_k_q8_k(k, (const rq::block_q4_K*)rp, xq.data());
            } else if (t.type == rq::GGMLType::Q5_K) {
                rq::dequant_row_q5_k((const rq::block_q5_K*)rp, w_f32.data(), k);
                fast = rq::vec_dot_q5_k_q8_k(k, (const rq::block_q5_K*)rp, xq.data());
            } else if (t.type == rq::GGMLType::Q6_K) {
                rq::dequant_row_q6_k((const rq::block_q6_K*)rp, w_f32.data(), k);
                fast = rq::vec_dot_q6_k_q8_k(k, (const rq::block_q6_K*)rp, xq.data());
            }
            double ref = 0.0;
            for (int i = 0; i < k; ++i) ref += (double)w_f32[i] * x[i];
            double err = std::abs(fast - ref);
            sum_sq_err += err * err;
            sum_sq_ref += ref * ref;
            if (std::abs(ref) > 1e-2) max_rel = std::max(max_rel, err / std::abs(ref));
        }
        double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref + 1e-12));
        printf("  %-30s (%s, k=%4d): rel_L2=%.5f  max_rel=%.5f\n",
               tname, rq::ggml_type_name(t.type), k, rel_l2, max_rel);
    };

    printf("Accuracy check (AVX-512 VNNI vs FP32 dequant):\n");
    test_dot("blk.0.ffn_gate_exps.weight", 2048);
    test_dot("blk.0.ffn_down_exps.weight", 512);
    test_dot("blk.24.ffn_gate_exps.weight", 2048);
    test_dot("blk.24.ffn_down_exps.weight", 512);

    // Benchmark CpuPool::run_moe_single on 8 experts from blk.0 (Q4_K/Q5_K) and blk.24 (Q5_K/Q6_K)
    rq::CpuPool pool(8);
    std::vector<float> x(2048), out(2048);
    for (int i = 0; i < 2048; ++i) x[i] = dist(rng);

    auto bench_layer = [&](int il, int n_exps) {
        char gn[64], un[64], dn[64];
        snprintf(gn, sizeof(gn), "blk.%d.ffn_gate_exps.weight", il);
        snprintf(un, sizeof(un), "blk.%d.ffn_up_exps.weight", il);
        snprintf(dn, sizeof(dn), "blk.%d.ffn_down_exps.weight", il);
        const auto& tg = gguf.require_tensor(gn);
        const auto& tu = gguf.require_tensor(un);
        const auto& td = gguf.require_tensor(dn);
        size_t exp_gu_bytes = rq::ggml_row_bytes(tg.type, 2048) * 512;
        size_t exp_dn_bytes = rq::ggml_row_bytes(td.type, 512) * 2048;
        size_t bytes_per_exp = exp_gu_bytes * 2 + exp_dn_bytes;

        // Copy 64 experts into RAM so we don't hit page faults or L3 cache
        std::vector<uint8_t> g_ram(exp_gu_bytes * 64), u_ram(exp_gu_bytes * 64), d_ram(exp_dn_bytes * 64);
        std::memcpy(g_ram.data(), tg.data, g_ram.size());
        std::memcpy(u_ram.data(), tu.data, u_ram.size());
        std::memcpy(d_ram.data(), td.data, d_ram.size());

        std::vector<rq::CpuExpertTask> tasks(n_exps);
        // Warmup
        for (int it = 0; it < 20; ++it) {
            for (int e = 0; e < n_exps; ++e) {
                int ei = (it * n_exps + e) % 64;
                tasks[e] = {g_ram.data() + ei * exp_gu_bytes, u_ram.data() + ei * exp_gu_bytes,
                            d_ram.data() + ei * exp_dn_bytes, tg.type, td.type, 0.125f, 0};
            }
            pool.run_moe_single(x.data(), out.data(), tasks.data(), n_exps, 2048, 512);
        }
        int iters = 200;
        double t0 = now_sec();
        for (int it = 0; it < iters; ++it) {
            for (int e = 0; e < n_exps; ++e) {
                int ei = (it * n_exps + e) % 64;
                tasks[e] = {g_ram.data() + ei * exp_gu_bytes, u_ram.data() + ei * exp_gu_bytes,
                            d_ram.data() + ei * exp_dn_bytes, tg.type, td.type, 0.125f, 0};
            }
            pool.run_moe_single(x.data(), out.data(), tasks.data(), n_exps, 2048, 512);
        }
        double dt = now_sec() - t0;
        double us = dt * 1e6 / iters;
        double bw = (double)bytes_per_exp * n_exps * iters / dt / 1e9;
        printf("  CPU MoE L%02d (%s/%s, %d exps = %.2f MiB): %6.1f us/layer  (%.1f GB/s effective)\n",
               il, rq::ggml_type_name(tg.type), rq::ggml_type_name(td.type),
               n_exps, bytes_per_exp * n_exps / 1048576.0, us, bw);
    };

    printf("\nCPU AVX-512 VNNI MoE Benchmark (8 physical cores):\n");
    bench_layer(0, 2);
    bench_layer(0, 4);
    bench_layer(0, 8);
    bench_layer(24, 2);
    bench_layer(24, 4);
    bench_layer(24, 8);
    return 0;
}
