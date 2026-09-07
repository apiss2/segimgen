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

## CardiacUDAを使った静止画・連続フレーム事前検証

この実験は、公開心エコー動画でデータ変換から静止画学習、連続フレーム推論、比較動画、評価までのコード経路を確認するためのものです。CardiacUDAは心エコーであり、社内の腹部超音波とは対象、画質、動きの性質が異なります。この結果は腹部超音波への性能保証ではありません。

CardiacUDA本体、展開した中間データ、生成画像、MP4、チェックポイントはリポジトリへコミットしないでください。`datasets/`と`outputs/`は追跡対象外です。

### 実データの配置と確認済み構造

現在の配置では、`datasets/cardiacUDC/archive.zip`は外側ZIPの中に`cardiacUDC_dataset.change2zip`と`.z01`から`.z06`が入った分割アーカイブです。CLIは7-Zipで一時展開してから、次の実ファイルを読みます。

```text
cardiacUDC_dataset/
  Site_G_100/*_image.nii.gz, *_label.nii.gz
  Site_G_20/*_image.nii.gz, *_label.nii.gz
  Site_G_29/*_image.nii.gz, *_label.nii.gz
  Site_R_126/*_image.nii.gz, *_label.nii.gz
  Site_R_52/*_image.nii.gz, *_label.nii.gz
  Site_R_73/*_image.nii.gz
  label_all_frame/*_image.nii.gz, *_label.nii.gz
```

実データのNIfTIは`(画像軸0, 画像軸1, フレーム軸)`の3次元で、画像とラベルのshapeは一致します。変換時は最後の軸を`frame_index`として読み、画像にはbilinear、マスクにはnearestの同一resizeを適用します。フレームごとのmin-max輝度正規化や、欠損マスクの補間は行いません。

アーカイブには`train/val/test`という公式分割ファイルがありません。したがって、設定ファイルの`cardiacudc.group_splits`で分割を明示しています。既定値は、疎なラベルを持つ5グループを`train`、全フレームラベルの`label_all_frame`を`val`、ラベルのない`Site_R_73`を`exclude`とする、注釈密度に基づく事前検証用の分割です。これは公式splitの復元ではありません。`dataset_info.json`にこの制限と件数を保存します。

今回の実データでは、クラス値`0..6`を確認したため、`data.num_classes: 7`を使用します。また、`Site_R_126/patient-73-4_image.nii.gz`はgzip終端不足で読み込めず、変換時に`cardiacudc.skip_invalid: true`を指定して除外し、`dataset_info.json`へ記録しました。`skip_invalid: false`なら推測や黙った除外をせず停止します。

### 中間形式の作成と目視確認

```bash
uv run usimgen-cardiacudc prepare \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set cardiacudc.skip_invalid=true \
  --overwrite

uv run usimgen-cardiacudc inspect \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --split val --max-videos 3 \
  --output outputs/cardiacudc/inspection_val.png
```

出力された画像では、複数動画の時間順フレームを横に並べ、マスクを重ねて確認します。NIfTIを`datasets/cardiacUDC`へ展開した後、変換後の`datasets/cardiacUDC_prepared_256/metadata.jsonl`は各フレームについて`patient_id`、`video_id`、`frame_index`、`image_path`、`mask_path`、`split`、`view_type`、`has_mask`、元ファイル位置を保持します。正式な静止画学習はマスク付きのtrain 1,702枚、検証はval 548枚を使用し、既存の`datasets/cardiacUDC_prepared`は使用しません。

### ControlNetとSymmFlowの静止画学習

過学習試験は行わず、全学習データを使った通常学習だけを実行します。画像サイズは256px、潜在空間は32px、学習可能パラメータはFP32、計算はFP16です。ControlNetとSymmFlowのbatch sizeは4です。SymmFlowはFP32学習状態をVRAM内に収めるためAdafactorを使用します。

```bash
uv run usimgen-train \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set method.base_unet_pretrained_model_name_or_path=.cache/weights/stable-diffusion-v1-5 \
        method.base_unet_fixed_context_source=artifact \
        method.base_unet_fixed_context_path=.cache/weights/sd15_empty_context.pt \
        method.vae_pretrained_model_name_or_path=.cache/weights/sd-vae-ft-mse \
        method.vae_subfolder=null \
        train.output_dir=outputs/cardiacudc/controlnet

uv run usimgen-infer \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set method.base_unet_pretrained_model_name_or_path=.cache/weights/stable-diffusion-v1-5 \
        method.base_unet_fixed_context_source=artifact \
        method.base_unet_fixed_context_path=.cache/weights/sd15_empty_context.pt \
        method.vae_pretrained_model_name_or_path=.cache/weights/sd-vae-ft-mse \
        method.vae_subfolder=null \
        infer.checkpoint_path=outputs/cardiacudc/controlnet/latest.pt \
        infer.output_dir=outputs/cardiacudc/controlnet/infer

uv run usimgen-train \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set train.resume_checkpoint_path=outputs/cardiacudc/controlnet/latest.pt

uv run usimgen-train \
  --config configs/cardiacudc/cardiacudc_symmflow.yaml \
  --set method.vae_pretrained_model_name_or_path=.cache/weights/sd-vae-ft-mse \
        method.vae_subfolder=null \
        train.output_dir=outputs/cardiacudc/symmflow

uv run usimgen-infer \
  --config configs/cardiacudc/cardiacudc_symmflow.yaml \
  --set method.vae_pretrained_model_name_or_path=.cache/weights/sd-vae-ft-mse \
        method.vae_subfolder=null \
        infer.checkpoint_path=outputs/cardiacudc/symmflow/latest.pt \
        infer.output_dir=outputs/cardiacudc/symmflow/infer

uv run usimgen-eval \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set method.base_unet_pretrained_model_name_or_path=.cache/weights/stable-diffusion-v1-5 \
        method.base_unet_fixed_context_source=artifact \
        method.base_unet_fixed_context_path=.cache/weights/sd15_empty_context.pt \
        method.vae_pretrained_model_name_or_path=.cache/weights/sd-vae-ft-mse \
        method.vae_subfolder=null \
        infer.checkpoint_path=outputs/cardiacudc/controlnet/latest.pt \
        infer.output_dir=outputs/cardiacudc/controlnet/infer \
        eval.output_dir=outputs/cardiacudc/controlnet/eval
```

ControlNetとSymmFlowは同じ`datasets/cardiacUDC_prepared_256`のPNGペア、split、256px resize、マスククラス表現を使います。ControlNetの文章条件はフレームごとに変えず、固定条件を使います。`latest.pt`を`usimgen-infer`で読み込むことが、チェックポイント保存・再読込み後の推論確認になります。`eval.metrics`はFID、LPIPS、CLIP similarityを指定しています。実行には設定した外部VAE/基底モデルの取得が必要です。

### ControlNetの独立ノイズ・共通ノイズ連続生成

```bash
uv run usimgen-cardiacudc generate \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set cardiacudc.sequence_length=3 \
        cardiacudc.sequence_output_dir=outputs/cardiacudc/controlnet/sequence_smoke \
        infer.checkpoint_path=outputs/cardiacudc/controlnet/latest.pt \
  --max-sequences 2 --overwrite

uv run usimgen-cardiacudc evaluate \
  --config configs/cardiacudc/cardiacudc_controlnet.yaml \
  --set cardiacudc.sequence_output_dir=outputs/cardiacudc/controlnet/sequence_smoke
```

連続データセットは同一動画内で`frame_index`が`frame_stride`間隔で存在し、すべてのフレームに実在マスクがある窓だけを返します。独立ノイズは区間seed・動画ID・フレーム番号からフレームごとに生成し、共通ノイズは区間で一度だけ生成して全フレームへ同じテンソルを渡します。`comparison_frames/`は、左からマスク、正解画像、独立ノイズ、共通ノイズを横方向に並べたフレーム列です。MP4作成に失敗してもこのPNG列と`video_error.txt`は残ります。

生成結果の各区間には`settings.json`、`frames.jsonl`、seed、患者ID、動画ID、フレーム番号、チェックポイントが保存されます。評価は各区間の`metrics.csv`と全区間の`temporal_metrics_summary.csv`へ、平均輝度、隣接フレーム差、SSIM、LPIPS、正解との差分誤差、静止画PSNR/SSIM/LPIPSを保存します。LPIPSの重みを取得できない場合は、基本指標を保存したうえで`evaluation_errors.json`にエラーを残します。
