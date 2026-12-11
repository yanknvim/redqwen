# RedQwen 推論高速化 TODO

最終更新: 2026-12-11 / 対象: RX 9070 XT (gfx1201, 16 GiB) + Ryzen 7 9700X, NixOS, ROCm 7.2.4

---

## 1. 実測ベースライン（このマシン、2026-12-11）

page cache warm、`share=0.65`、`ctx=131072`、IQ3_XXS + in-file MTP。

| 指標 | 実測値 | 備考 |
|---|---:|---|
| Prefill 512 tok | **1053 tok/s** (0.486 s) | warm |
| Prefill 2560 tok | **1247 tok/s** (2.05 s) | warm, QSA sparse |
| Decode no-MTP (warm) | **78–80 tok/s** (12.5 ms/tok) | VRAM hit 99.8% |
| Decode MTP draft=2 | 97.1 tok/s (accept 52.4%) | |
| Decode MTP draft=3 | **105.9 tok/s** (accept 55.1%) | 現状最良 |
| Decode MTP draft=4 | 91.8 tok/s (accept 42.7%) | |
| Decode MTP draft=5 | 81.2 tok/s (accept 35.7%) | |
| Decode temp=0.0 vs 0.7 | **80.5 vs 70.0 tok/s** | ホスト側サンプリングで −13% |
| Prefill 実効演算 | 3.4 TFLOP / 0.486 s = **7 TFLOPS** | f16 dequant + rocBLAS 経路 |

ハードウェア（`bench/hw_bench`）:

```
VRAM read 480 GB/s | PCIe H2D 23.0 GB/s | Zero-Copy 23.5 GB/s
CPU AVX-512 read 45.2 GB/s (8t) | 同時 CPU+GPU_ZC = 55 GB/s（加算されない）
kernel launch latency ~10 us
```

> **注意**: 初回測定時は page cache cold + swap で prefill 323 tok/s / decode **3.65 tok/s** だった。
> モデル 27 GB > RAM 30 GB なので cache 状態で最大 20 倍ブレる。ベンチ結果は必ず cache 状態と併記すること。

## 2. 計測ハーネス

- `bench/hw_bench` : VRAM/PCIe/Zero-Copy/CPU 帯域、launch latency
- `bench/gemv_probe.cpp` : 実形状の dense GEMV スループット（**新規追加**）
  ビルド方法は下記「付録」参照。型・形状・B ごとの GB/s を出す。
- `bench/gemv_type_probe.cpp` : 同形状で quant 型だけ変えて比較（**新規追加**）
- `./run-redqwen.sh --bench [--draft-max N] [--spec-min-p P]`
- `REDQWEN_PROFILE=1 ./run-redqwen.sh --bench` は内訳を出すが、層ごとに
  `hipStreamSynchronize` を 320 回入れるため total が 40 ms（実測 12.5 ms の 3 倍）に膨らむ。**内訳比も信用しない**。

## 3. ボトルネック分析（結論）

- トークン1個の重み読み: **dense 1.78 GiB + active experts 374 MiB = 2.15 GiB**
  → 480 GB/s なら **4.8 ms** が床。実測 12.5 ms = **実効 185 GB/s（38%）**。
  single-stream の上限は **208 tok/s**。演算は余っている（0.5 TFLOPS 程度）。
- 同形状 GEMV（12288×2048, B=1）の型別実測:

  | 型 | B=1 | B=4 |
  |---|---:|---:|
  | Q8_0 | 505 GB/s | 318 |
  | Q6_K | 485 | 223 |
  | IQ4_XS | 320 | 161 |
  | Q5_K | 265 | 150 |
  | Q4_K | **212** | 121 |
  | output head (Q6_K, 248k 行) | 522 | 269 |

  → **Q4_K/Q5_K の super-block デコード（6bit scale/min 展開）が律速**（同 M で 2.4 倍差）。
  → **B=4 で 1.6〜2.1 倍かかる**＝重み1回読みなのに 2 倍。これが投機デコードが 1.3 倍で止まる原因。
- 小行列（1〜13 MB）は 190〜385 GB/s。1 発 20 µs の床があり、1 層あたり dense GEMV が 10 発前後 → 発行/テール律速。
- Prefill は expert ごとに `dequant → rocBLAS` を回し、**~30,000 launch/512 tok チャンク**（256 experts × 3 mat × 40 層）。RAM expert の一部を CPU に回す経路も残っている。
- 投機 1 step（B=4 検証 + draft 3）は **~40 ms**、no-MTP の 12.8 ms に対して 3.1 倍。検証本体以外のオーバーヘッドが大きい。
- サーバは `server.cpp:808` の `gen_mu_` で生成が直列化（連続バッチングなし）。

---

## 4. TODO（優先度順）

### P0: 効く順・低リスク

- [x] **GPU 側サンプリング（top-k 64 のみ D2H）**
  - 根拠: temp 0.7 で 80.5 → 70.0 tok/s。step あたり ~5 ms = 248k logits × 7 行の D2H + ホスト softmax。
  - 対象: `src/generator.cpp` の MTP draft ループ（~L420）と検証ループ（~L447）。`src/sampler.cpp`。
  - 内容: GPU 上で penalty 適用（`hip_apply_penalties`）+ 2 段階 exact top-64 抽出（`hip_topk64`）を行い、候補 64 個（id+logit = 512 B/row）のみ D2H。HIP Graph 内へ統合し、`Sampler::build_dist_from_topk` で temp/top-k/min-p/top-p/rejection sampling を実行。
  - 完了条件: temp=0.7 の `--bench` 相当で **≥ 78 tok/s**（greedy 同等に接近）。draft accept 率が悪化しないこと。
  - 結果（2026-12-11, warm cache）: 単体実装時点で warm NO-MTP t=0.7 **79.84 tok/s**（greedy 79.33 と同等以上）、MTP t=0.7 **107.43 tok/s**（accept 58.0%）。CLI cold t=0.7 は NO-MTP 45.80 → 68.71 tok/s (+50%)、MTP 51.68 → 90.62 tok/s (+75%, accept 70.1%)。`hip_topk64` / `hip_apply_penalties` 5 ケース bit-for-bit テスト通過。

- [x] **router を F32 → Q8_0**
  - 根拠: `ffn_gate_inp` は 256×2048 F32 = 2 MB/層 × 40 = **80 MB/token**（dense の 4.5%）。
  - 対象: ロード時変換（`src/model.cpp` の dense / MTP upload 部、`src/quant.hpp` に `fp32_to_fp16` / `quantize_f32_to_q8_0` 追加）。Q8_0 なら 21.3 MiB/token。
  - 完了条件: decode tok/s +1〜2%、logits/精度の劣化が greedy 出力一致で確認できること。
  - 結果（2026-12-11, warm cache）: dense VRAM 1.78 → 1.73 GiB（+70 experts を VRAM 配置）。warm NO-MTP 78.43 → **79.66 tok/s** (+1.6%)、NO-MTP t=0.7 **81.79 tok/s**、MTP **113.26 tok/s** (accept 68.1%)。greedy 出力整合を確認。

- [x] **HC テンソルの融合／量子化**
  - 根拠: `hc_*_up` / `hc_*_down_inject` で **340 MB/token**（dense の 16%）。層あたり 4 発の GEMV。
  - 対象: `src/hip_kernels.hip`（`k_hc_combine_and_norm_q8_1` / `k_hc_down_up_1launch_q6k` / `k_hc_up_pre_gated_lds`）、`src/model.cpp`（`upload_hc_tensor_q6k` / `run_hc_mix`）、`src/quant.hpp`（`quantize_q8_0_to_q6_K`）。
  - 内容:
    - ロード時に `hc_*_down_inject` / `hc_*_up` を Q8_0 → Q6_K 化（-23% バイト削減、dense VRAM 1.73 → 1.65 GiB、VRAM expert 84.8% → 88.2%）し、`hc_*_up` を `[n_embd, hc, 1 block_q6_K]` にインターリーブ配置。
    - `hip_hc_combine` に次ブロックの `hc_norm` + Q8_1 量子化を融合（78/80 発の `k_hc_norm` を削減）。
    - `down_inject` + agent-scope coherent barrier + LDS 量子化 `up_pre_gated` を 260-block 1 発カーネル（`k_hc_down_up_1launch_q6k`）に融合（80 回あたり 5 発×80=400 発 → 1 発×80=80 発）。
  - 完了条件: `gemv_probe` 相当で 340 MB 分が ≥ 400 GB/s、end-to-end で +3〜5%。
  - 結果（2026-12-11, warm cache）: 80× HC mix microbench で 3.451 ms → **1.236 ms**（2.79× 高速化、カーネル実効帯域勾配 ~443 GB/s、launch floor 込み等価 290.7 GB/s）。end-to-end warm NO-MTP **91.50 tok/s**（ベースライン 78.43 から **+16.7%**）、NO-MTP t=0.7 **90.19–92.57 tok/s**、MTP **108.68–114.15 tok/s**（t=0.7 で **117.87–121.39 tok/s**, accept 64.9–67.6%）。20 連続 HIP Graph ステップの coherency 検証（B=4 max_err=1.19e-7）および greedy 出力整合を確認。

### P1: decode 本体の帯域改善（効果最大）

- [ ] **dense GEMV の grouped 化（1 層 1 発）**
  - 根拠: 小行列は 190〜385 GB/s、head 級の大行列は 505〜522 GB/s 出ている。発行・テールが損失。
  - 対象: `launch_gemv_dispatch`（hip_kernels.hip:1089）、`hip_linear`（同 1154）。呼び出し側 `run_hc_mix` / `run_layer_ssm` / `hip_shexp_fused`。
  - 内容: 行列記述子リスト（W, type, M, K, dst, offset）を渡し、1 grid で複数行列を処理（x の q8_1 量子化も 1 回）。
  - 完了条件: 1 層の dense 部が ≥ 400 GB/s、decode **78 → 100 tok/s 以上**。
  - 工数: 1〜2 日。

- [ ] **K-quant repack（ロード時に scale/min を fp16 展開した kernel-friendly レイアウト）**
  - 根拠: Q4_K 212 GB/s vs IQ4_XS 320 / Q6_K 485。dense のうち Q4_K+Q5_K が ~520 MB。
  - 対象: `src/gguf.cpp`（ロード）、`k_gemv_q4k_sudot4` / `q5k` / `q6k`。
  - 内容: 6bit scale を前展開し、4 行インターリーブで 128 bit ロード可能な配置に。起動 +1〜2 s 容認。
  - 完了条件: Q4_K/Q5_K が **≥ 400 GB/s**（`gemv_type_probe`）、decode +10% 以上。
  - 工数: 2 日。

- [ ] **GEMV の ILP 改善（128 bit ロード + 独立アキュムレータ 4 本）**
  - 根拠: B=4 で 1.6〜2.1 倍に伸びる＝重み共有が効いていない（issue/レイテンシ律速）。int8 演算は 1% も使っていない。
  - 対象: `k_gemv_q8_sudot4`(746) / `_splitk`(792) / `k_gemv_q4k_sudot4`(910) / MoE 系 `d_moe_*_q8_loop`(~2718)。
  - 内容: `buffer_load_dwordx4` か `global_load_lds` で LDS ステージング、アキュムレータ分割。
  - 完了条件: B=1 で ≥ 400 GB/s、**B=4 で B=1 の 1.3 倍以内**（投機の伸びに直結）。
  - 工数: 2〜3 日。

- [ ] **投機 step のオーバーヘッド削減（40 ms → 30 ms 目標）**
  - 根拠: no-MTP 12.8 ms/token に対し B=4 検証 step が ~40 ms（3.1 倍）。
  - 内容:
    - draft 位置の `all_logits` を廃止（必要行のみ）
    - SSM/conv/PLE スナップショット（30 層 × 2 MB × 4）の D2D コピー削減・遅延化
    - MTP `blk.40` の頭（head）を共有し、draft では logits を作らない（argmax のみ GPU 側で）
  - 完了条件: draft=3 で **≥ 120 tok/s**。
  - 工数: 1〜2 日。

### P2: Prefill

- [ ] **W4A8 grouped GEMM（prefill）**
  - 根拠: 7 TFLOPS（ピークの 1 割前後）。expert ごとに dequant 4 MB + GEMM launch、~30k launch/チャンク。
  - 対象: `hip_moe_prefill_gemm_expert`（hip_kernels.hip:3588）、`run_layer_moe` の prefill 分岐（model.cpp:1097〜1290）、scratch 64 MiB（model.cpp:537）。
  - 内容: 量子化重みのまま `wmma_i32_16x16x16_iu8` 系で expert 横断の grouped GEMM。x を q8_1 に 1 回だけ量子化。
  - 完了条件: Prefill 512 tok で **≥ 2500 tok/s**、2560 tok で数値一致（greedy 出力が現状と一致）。
  - 工数: 3〜5 日。

- [ ] **prefill の CPU expert 経路を無効化／チャンク 512 → 1024**
  - 根拠: RAM expert の 12.5% を CPU に回している（`cpu_pair_budget = total_ram_pairs / 8`）。重み再読の削減。
  - 完了条件: prefill +10〜20%、`REDQWEN_PROFILE_PREFILL=1` の cpu_ms が 0 近傍。
  - 工数: 0.5 日（計測含む）。

### P3: メモリ配置・起動

- [ ] **KV cache Q8_0 → Q4_0/Q5_0（ctx 131k で 2.0 GB → ~1.1 GB）**
  - 対象: `src/model.hpp` LayerState の `k_cache/v_cache`、`k_qsa_flash_*`、`k_qsa_qkv_prep`。
  - 効果: VRAM 常駐 expert +1〜2%、長文 attention の read 半減。品質は要 eval（llama.cpp と同程度の劣化想定）。
  - 工数: 1〜2 日。

- [ ] **cold expert の非同期 H2D プリフェッチ + ダブルバッファ**
  - 根拠: RAM expert は zero-copy 23.5 GB/s を計算中にブロッキング読み。H2D も 23 GB/s なので隠蔽可能。
  - 対象: `k_moe_route_and_dispatch` の GPU/CPU 振り分け、`hip_moe_gpu_exec`。
  - 完了条件: cold decode が 73 → 90 tok/s 以上、昇格前でも体感が落ちない。
  - 工数: 2〜3 日。

- [ ] **token_embd（970 MB BF16）を Q8_0 化 / 起動の並列 pread（io_uring 4–8 本）**
  - 根拠: cold 起動 19.5 s = 580 MB/s（逐次 read）。RAM 30 GB 制約下で cache に乗りにくい。
  - 完了条件: cold 起動 ≤ 8 s、RAM 使用 −500 MB。
  - 工数: 1 日。

### P4: 投機デコードの質（伸びしろ大・工数大）

- [ ] **suffix automaton / n-gram index による lookup 強化**
  - 根拠: 現状 `prompt_lookup_draft`（generator.cpp:~80）は末尾一致の線形探索・min_match=3・16384 token 制限。
  - 効果: コード/JSON/長文 RAG で draft がほぼ無料で当たる。accept 率改善。
  - 工数: 1 日。

- [ ] **draft_max は 3 を維持**（実測: 4→91.8, 5→81.2 tok/s）。K を上げるのは P1 の B スケーリング改善後。

- [ ] **MTP ヘッドの fine-tune / 2 層化、または小型 drafter（EAGLE 風）**
  - 根拠: draft 位置 2 以降の accept が急落（K=5 で 35%）。チェーン長ではなく質の問題。
  - 注意: **tree/parallel 検証は不可**（40 層中 30 層が再帰 SSM/GDN で分岐ごとに state が必要 → 枝数分 B が増えて利得が消える）。chain 投機 + draft 品質が正解。
  - 工数: 大（学習基盤）。

### P5: サービング

- [ ] **continuous batching（2〜4 並列）**
  - 根拠: `server.cpp:808` の `gen_mu_` で直列化。B≤8 の検証は重み読みを共有するため集約 2〜3 倍が見込める。
  - 内容: slot ごとの KV/SSM/PLE state、graph のバリエーション（B と pool bucket）、スケジューラ。
  - 工数: 大（1 週間規模）。

### P6: 計測基盤

- [ ] `profile_single_token`（model.cpp:1873）を HIP event ベースに置換（層ごとの sync を廃止）
- [ ] `--bench` に per-kernel 内訳（rocprofiler か event 集計）と cache/swap 状態の出力を追加
- [ ] CI 的に「warm cache で prefill ≥ 1000 tok/s, decode no-MTP ≥ 78, MTP ≥ 105」を回帰判定に使う

---

## 5. やらない（実測/構造的に無効）

- `draft_max > 3` に伸ばす → accept 低下で逆効果（実測）
- Jacobi / lookahead decoding → 帯域律速のパスを増やすだけ
- tree / parallel 投機 → SSM 層の分岐 state で不利
- CPU と GPU の同時実行で帯域を足す → 実測 SUM 55 GB/s（加算されない）
- 出力ヘッドの候補 shortlist による削減は品質 eval 前提（P1 完了後に再検討）

## 6. 付録: プローブのビルド

```bash
cd ~/sandbox/redqwen
export LD_LIBRARY_PATH=$(dirname "$(gcc -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}
ROCM_TC="$(ls -d /nix/store/*-rocm-toolchain | grep -v drv | head -1)"
REQ="$(nix-store -q --requisites "$(ls -d /nix/store/*-hipblas-7.2.* | grep -v drv | head -1)")"
CLR="$(echo "$REQ" | grep -E '/nix/store/[^/]+-clr-7\.2\.[0-9]+$' | head -1)"
DEV="$(echo "$REQ" | grep -E '/nix/store/[^/]+-rocm-device-libs-[0-9]' | head -1)"
RB="$(echo "$REQ" | grep -E '/nix/store/[^/]+-rocblas-7\.2\.[0-9]+$' | head -1)"

P=gemv_probe   # or gemv_type_probe
"$ROCM_TC/bin/clang++" -x hip -O3 -march=native --offload-arch=gfx1201 \
  --rocm-path="$CLR" --rocm-device-lib-path="$DEV/amdgcn/bitcode" \
  -I"$CLR/include" -I"$RB/include" -c bench/$P.cpp -o bench/$P.o
"$ROCM_TC/bin/clang++" -O3 --hip-link --offload-arch=gfx1201 --rocm-path="$CLR" \
  bench/$P.o build/hip_kernels.o -L"$CLR/lib" -L"$RB/lib" \
  -lamdhip64 -lrocblas -lpthread -Wl,-rpath,"$CLR/lib:$RB/lib" -o bench/$P
./bench/$P
```

（`-x hip` を .o に掛けないこと。掛けると "source file is not valid UTF-8" で落ちる。）
