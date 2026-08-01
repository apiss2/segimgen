# usimgen

セグメンテーションマスク条件の mask-to-image 生成手法を、共通設定・共通評価で比較するための実験基盤

## 対応手法

| 手法 | 学習 | 推論 |
| --- | --- | --- |
| SDM | 対応 | 対応 |
| SCDM | 対応 | 対応 |
| ControlNet | 対応 | 対応 |
| SCP-Diff | 非対応 | 対応 |
| SemFlow | 対応 | 対応 |
| SymmFlow | 対応 | 対応 |
| SymmFlow Lite | 対応 | 対応 |

ControlNetの学習と推論には、`method.base_unet_pretrained_model_name_or_path`で指定する
事前学習済み基底UNetが必要です。固定テキスト条件をStable Diffusionから作る場合は、
対応するtokenizerとtext encoderも必要です。

SCP-Diffは学習済みControlNetへ事前計算済みの潜在事前分布を適用する推論専用手法です。
SCP-Diff固有のモデル、学習パラメーター、損失はなく、SCP-Diffとして再学習は行いません。
`usimgen-train`へSCP-Diff設定を渡すと、データ読込やモデル構築の前にエラーになります。

## セットアップ

### 前提
- Python 3.12+
- `uv`

### 依存関係のインストール

```bash
uv sync --group dev
```

## クイックスタート

### 1) サンプルデータ作成

```bash
uv run python scripts/create_example_dataset.py --root-dir datasets/example
```

### 2) 学習

```bash
uv run usimgen-train --config configs/example/example_sdm.yaml
```

学習時の監視・可視化はデフォルトでONになっています。
また、preview 画像は以下の4面で保存されます
- 入力マスク
- 生成結果
- 生成結果にマスク境界線を直接書き込んだ画像
- リファレンス画像

### 3) 推論

```bash
uv run usimgen-infer --config configs/example/example_sdm.yaml
```

SCP-Diffでは`infer.checkpoint_path`へ学習済みControlNetのチェックポイントを指定します。
`method.prior_type`が`spatial`、`categorical`、`spatial_class_joint`の場合は、
`usimgen-prepare-scp-prior`で作成した統計を`method.prior_stats_path`へ指定してください。
`normal`は通常のControlNet推論と同じ標準正規分布を使用し、統計ファイルを必要としません。

潜在事前分布は、SCP-Diff設定の`scp_prior`に出力先と集計条件を記載して作成します。

```bash
uv run usimgen-prepare-scp-prior --config configs/example/example_scp_diff.yaml
```

### 4) 評価（FID / LPIPS / CLIP similarity）

```bash
uv run usimgen-eval --config configs/example/example_sdm.yaml
```

推論は`infer.output_dir/manifest.jsonl`へ、生成画像、対応する参照画像とマスク、
乱数種、手法、チェックポイント、サンプラーを1標本1行で記録します。評価はこの
マニフェストに列挙された対応ペアだけを使用し、出力フォルダー内の余分な画像は無視します。
マニフェスト件数は`infer.num_samples`と一致する必要があり、参照先の欠落、標本IDや生成先の
重複、マニフェスト内での手法・チェックポイントの不一致はエラーになります。

### 5) 複数実験ベンチマーク

```bash
uv run usimgen-benchmark --experiments \
  configs/example/example_sdm.yaml \
  configs/example/example_scdm.yaml \
  configs/example/example_controlnet.yaml
```

出力:
- `outputs/benchmark/summary.json`
- `outputs/benchmark/leaderboard.csv`

## データセット形式

### standard_pairs（推奨）

```text
<root_dir>/
  images/
    train/*.png
    val/*.png
  masks/
    train/*.png
    val/*.png
```

ルール:
- 画像とマスクは相対パス + ファイル名で 1:1 対応
- `image`: `float32`, `CxHxW`, `[-1, 1]`
- `mask_index`: `int64`, `HxW`
- `semantic_map`: `float32`, `num_classes x H x W` one-hot

### cityscapes

`data.dataset=cityscapes` を指定すると Cityscapes 形式ローダーを使用します。

## 設定

実験設定は YAML で管理します


CLI 上書き例:

```bash
uv run usimgen-train --config configs/example/example_sdm.yaml \
  --set method.model_channels=32 train.max_steps=100 data.batch_size=2
```

学習再開例:

```bash
uv run usimgen-train --config configs/example/example_sdm.yaml \
  --set train.resume_checkpoint_path=outputs/example/sdm/latest.pt
```

`train.resume_checkpoint_path` は途中学習の完全再開用です。モデルと必要なEMAに加え、オプティマイザー、学習率制御、混合精度、`micro_step` / `optimizer_step` / `samples_seen`、Python / NumPy / PyTorch CPU / CUDA / 手法用Generatorの乱数状態、学習サンプラーのエポック・順列・次位置を復元します。再開後の最初のバッチは、中断しなかった場合の次のバッチと一致します。チェックポイントは勾配累積が完了したオプティマイザー更新境界でだけ保存します。

`train.max_steps`はデータローダーの反復数ではなく、勾配累積後のオプティマイザー更新回数です。

完全再開を保証する条件は、同じ実験設定、同じデータセット内容と件数、同じバッチサイズと`drop_last`、同じCUDAデバイス数を使用することです。ランダムなデータ拡張を使う場合は、ワーカープロセス内の先読み済み乱数状態を保存しないため、`data.num_workers: 0`も必要です。これらの条件と同じソフトウェア・ハードウェア環境では、データ順序、乱数列、更新回数、最終重みが連続実行と一致します。

非決定的な実装しかない演算を含む場合や、GPU種類・ドライバー・PyTorch/CUDA版などが異なる環境間では、ビット単位の一致を保証しません。`train.deterministic: true`はcuDNNの決定的設定を有効にしますが、利用する全演算の決定性を保証するものではありません。

チェックポイントには形式の版とモデル構成ハッシュを含み、手法名、クラス数、画像チャンネル数、VAEおよび固定外部基底モデルの識別情報を読み込み時に検証します。不足項目や互換性のない形式は既定値で補わず、エラーにします。固定外部基底モデル本体は重複保存しません。推論時はモデル重みと必要なEMAだけを復元し、学習状態を要求しません。

`train.mixed_precision`は`no`、`fp16`、`bf16`に対応します。`fp16`はCUDA専用です。
`bf16`はCUDAデバイスがbf16対応の場合、またはCPUがAVX512-BF16対応の場合だけ使用できます。
学習と推論は同じ設定値を使用し、未対応デバイスではフォールバックせずエラーになります。

`train.checkpoint_policy` は checkpoint の保存世代を制御します。既定値の `all` は `step_XXXXXXXX.pt` と `latest.pt` を併用し、`latest_only` は `latest.pt` だけを更新し、`latest+best` は `latest.pt` に加えて validation 改善時に `best.pt` も更新します。各ファイルは同じディレクトリの一時ファイルへ書き終えてから原子的に置換するため、保存途中の内容を`latest.pt`として扱いません。

`train.best_checkpoint_metric` は `latest+best` で採用する validation 指標です。既定値は `loss` で、`fid`, `lpips`, `clip_similarity` も選べます。`train.best_checkpoint_mode` は比較方向で、`auto` を選ぶと `loss/fid/lpips` は最小化、`clip_similarity` は最大化として扱います。

手法ごとの対応 sampler:

- SDM / SCDM / ControlNet / SCP-Diff: `ddpm`, `ddim`, `euler_discrete`, `heun_discrete`, `dpmpp_2m`
- SemFlow / SymmFlow / SymmFlow Lite: `euler`, `heun`

## 開発

```bash
uv run ruff format .
uv run ruff check --fix .
uv run pytest tests
```
