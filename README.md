# RedQwen

**RedQwen** は、`Qwen4-35B-A3B` (`qwen4exp` アーキテクチャ、GGUF `GSQ-RCO-IQ3_XXS` / `UD-Q4_K_XL` + インファイル MTP `blk.40`) を **AMD Radeon RX 9070 XT (`gfx1201`, RDNA4 16 GiB VRAM) + AMD Ryzen 7 9700X (Zen 5 AVX-512 VNNI)** 環境で最速動作させるためにゼロから設計・実装した専用 C++/HIP 推論エンジンです。

## 主な特徴

- **GGUF 直接ロード（IQ / K-quant 全対応）**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`（`IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `BF16`）および `UD-Q4_K_XL`（`Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_NL`）を無変換・無劣化で直接読み込み。インファイル MTP (`blk.40`) を自動検出し、シーケンシャル `pread` + `POSIX_FADV_DONTNEED` + pinned H2D ステージングにより `IQ3_XXS` (`ctx=131072`) を **約 5.5 秒** で起動。
- **RDNA4 `sudot4` (`__builtin_amdgcn_sudot4`) + L1/L2 キャッシュ共有 Q8_1 MoE カーネル**:
  - トークン入力を単一カーネルで `block_q8_1` へ事前量子化し、0-byte LDS・高 Occupancy の RDNA4 `sudot4` MoE / Dense GEMV カーネルで直接積和（`IQ1_M`〜`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` に対応）。
  - RAM 上エキスパートは `hipHostRegister` Zero-Copy (PCIe 5.0) と Zen 5 8-core AVX-512 VNNI (`_mm512_dpbusd_epi32`) で **Coherent Mapped Mailbox (RTT 6.5 µs)** により同時並列実行。
  - `GSQ-RCO-IQ3_XXS` では `ctx=131072` で **84.8%**（8,686/10,240）、`ctx=32768` で **95.9%**（9,821/10,240）のエキスパートが 16 GiB VRAM に常駐し、連続 EMA ホットエキスパート昇格により実効 VRAM ヒット率は **98.9%〜100.0%** に到達。
- **Strata 着想の推論・投機デコード最適化**:
  - **全層一括 HIP Graph キャプチャ**: トランク 40 層 (`B=1..6`) に加え、MTP `blk.40` ドラフトステップも HIP Graph 化。
  - **信頼度しきい値早期打ち切り (`--spec-min-p 0.5`)**: MTP ドラフトの softmax 最大確率がしきい値を下回った時点でドラフトを打ち切り、無駄な検証計算を削減。
  - **KV+Indexer 専用 MTP 同期高速パス**: `blk.40` への受容トークン同期時に不要な Q 射影・アテンション・MoE を省略しビット完全一致のまま高速化。
  - **ゼロコスト Prompt-Lookup ドラフト**: Greedy 生成時に入力履歴の n-gram 一致からドラフト候補を即座に生成（`--no-prompt-lookup` で無効化可）。
  - **2D タイル化 QSA Indexer スコアリング (`QSA_ROWS`)**: `B=2..4` 検証時に KV ブロックをレジスタ共有して長文スパースアテンションを高速化。
- **単一リード FP16 Tensor-Core Prefill MoE**: プロンプト処理時は高トークン数エキスパートを 1 回だけ逆量子化して `rocblas_gemm_ex` (`ROCBLAS_USE_HIPBLASLT=1`) で実行し、軽量エキスパートを CPU AVX-512 と並列実行。
- **長文対応 (`ctx >= 131072`)**: Q8_0 量子化 KV キャッシュ、1024-token リングバッファによる省メモリ QSA Indexer、2048 トークン超の Top-512 スパースアテンションに対応。
- **連続 EMA ホットエキスパート VRAM 昇格**: pinned ステージング転送による低遅延スワップと EMA 減衰で、ワークロード変化に追従してホットエキスパートを VRAM へ自動昇格。
- **ゼロ依存 OpenAI 互換 HTTP サーバー**: `/health`, `/v1/models`, `/v1/chat/completions`（SSE ストリーミング・`<think>` / `reasoning_content` 分離・マルチターン Prefix KV/SSM キャッシュ再利用対応）, `/v1/completions`。

## ベンチマーク比較 (RX 9070 XT 16 GiB + Ryzen 7 9700X)

| 指標 | `llama.cpp b12966` (`UD-Q4_K_XL`, 131K) | RedQwen `UD-Q4_K_XL` (131K, 最適化前) | **RedQwen `GSQ-RCO-IQ3_XXS` (131K)** | **RedQwen `GSQ-RCO-IQ3_XXS` (32K)** |
|---|---:|---:|---:|---:|
| 起動時間 (MTP ON) | — | 15.2 s | **5.46 s** | **5.20 s** |
| VRAM 常駐 MoE 比率 | — | 45.0% | **84.8%** (warm hit **98.9%**) | **95.9%** (warm hit **100.0%**) |
| Prefill (512 toks, MTP ON) | 1,027 tok/s | 1,104 tok/s | **1,063 tok/s** | **1,053 tok/s** |
| Prefill (2,560 toks, Sparse QSA) | — | 1,230 tok/s | **1,244 tok/s** | **1,198 tok/s** |
| Decode NO-MTP (cold → warm) | 43.3 tok/s | 54.1 → 60.4 tok/s | **73.9 → 79.0 tok/s** | **75.3 → 81.0 tok/s** |
| Decode MTP (`draft_max=3`, cold → warm) | 48.0 tok/s | 57.7 → 66.0 tok/s | **107.9 → 112.7 tok/s** | **101.0 → 108.4 tok/s** |
| VRAM 使用量 (MTP ON) | 14,901 MiB | 15,555 MiB | **14.92 / 15.92 GiB** (`--vram-margin 1024`) | **14.92 / 15.92 GiB** |

## ビルド & 実行方法

### Nix Flake (`nix build` / `nix run` / `nix develop`)

```bash
# パッケージビルド (ROCm + Zen 5 AVX-512, 結果は ./result/bin/redqwen)
nix build

# そのままサーバー起動 / CLI 実行 (ROCBLAS_USE_HIPBLASLT=1 自動設定済み)
nix run -- --host 0.0.0.0 --port 8080
nix run -- --chat "日本の首都と人口を簡潔に教えてください。" --temp 0.7 --max-tokens 256
nix run -- --bench

# 開発シェルに入る（ROCm ツールチェーン環境変数を自動エクスポート）
nix develop
```

### スクリプト実行 (`build.sh` / `run-redqwen.sh`)

```bash
# ビルド（NixOS ROCm 7.2.x パスを自動解決、約 3 秒）
./build.sh

# OpenAI 互換 HTTP サーバー起動（デフォルト 127.0.0.1:8080, ctx=131072, MTP ON）
./run-redqwen.sh

# 環境変数でカスタマイズ（run-qwen4-35b-a3b.sh 互換スタイル）
HOST=0.0.0.0 PORT=8080 CTX=131072 SPEC=mtp ./run-redqwen.sh

# CLI チャット実行
./run-redqwen.sh --chat "日本の首都と人口を簡潔に教えてください。" --temp 0.7 --max-tokens 256

# CLI Raw 補完実行
./run-redqwen.sh --prompt "def fibonacci(n):\n" --temp 0 --max-tokens 64

# 内蔵ベンチマーク実行
./run-redqwen.sh --bench
```
