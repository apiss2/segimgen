# usimgen

セグメンテーションマスク条件の mask-to-image 生成手法を、共通設定・共通評価で比較するための実験基盤

## 対応手法

- SDM
- SCDM
- ControlNet
- SCP-Diff
- SemFlow
- SymmFlow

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
uv run usimgen-train --config configs/experiments/example_sdm.yaml
```

学習時の監視・可視化はデフォルトでONになっています。
また、preview 画像は以下の4面で保存されます
- 入力マスク
- 生成結果
- 生成結果にマスク境界線を直接書き込んだ画像
- リファレンス画像

### 3) 推論

```bash
uv run usimgen-infer --config configs/experiments/example_sdm.yaml
```

SCP-Diffでは`infer.checkpoint_path`へ学習済みControlNetのチェックポイントを指定します。
`prior_type`が`spatial`、`categorical`、`spatial_class_joint`の場合は、
`usimgen-prepare-scp-prior`で作成した統計を`infer.prior_stats_path`へ指定してください。
`normal`は通常のControlNet推論と同じ標準正規分布を使用し、統計ファイルを必要としません。

### 4) 評価（FID / LPIPS）

```bash
uv run usimgen-eval --config configs/experiments/example_sdm.yaml
```

### 5) 複数実験ベンチマーク

```bash
uv run usimgen-benchmark --experiments \
  configs/experiments/example_sdm.yaml \
  configs/experiments/example_scdm.yaml \
  configs/experiments/example_controlnet.yaml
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
uv run usimgen-train --config configs/experiments/example_sdm.yaml \
  --set train.max_steps=100 data.batch_size=2
```

学習再開例:

```bash
uv run usimgen-train --config configs/experiments/example_sdm.yaml \
  --set train.resume_checkpoint_path=outputs/sdm/latest.pt
```

`train.resume_checkpoint_path` は途中学習の完全再開用です。`model`, `optimizer`, `optimization`, `ema`, `global_step` を復元し、保存周期や preview の step も再開後の step を引き継ぎます。

`train.checkpoint_policy` は checkpoint の保存世代を制御します。既定値の `all` は `step_XXXXXXXX.pt` と `latest.pt` を併用し、`latest_only` は `latest.pt` だけを更新し、`latest+best` は `latest.pt` に加えて validation 改善時に `best.pt` も更新します。

`train.best_checkpoint_metric` は `latest+best` で採用する validation 指標です。既定値は `loss` で、`fid`, `lpips`, `clip_similarity` も選べます。`train.best_checkpoint_mode` は比較方向で、`auto` を選ぶと `loss/fid/lpips` は最小化、`clip_similarity` は最大化として扱います。

手法ごとの対応 sampler:

- SDM / SCDM / ControlNet / SCP-Diff: `ddpm`, `ddim`, `euler_discrete`, `heun_discrete`, `dpmpp_2m`
- SemFlow / SymmFlow / SymmFlow Lite: `euler`, `heun`

## 開発

```bash
uv run ruff format .
uv run ruff check --fix .
uv run pytest
```
