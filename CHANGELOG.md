# 変更履歴

[トップ（README）](README.md) · [ユーザーガイド](docs/REFERENCE.md) · [実測データ](docs/VALIDATION.md) · [ComfyUIとの比較](docs/COMFY.md)

## v1.0.0

### 配布パッケージとライセンス整備

- 画像生成用のビルド済み`Anima-Muse.zip`、依存ライブラリの対応ソースをまとめた`Dependency-sources.zip`、および両ZIP検証用の`SHA256SUMS`によるリリース構成を整備しました（本体のソースはGitHub自動生成の「Source code」から取得可能）。
- 本体と依存ライブラリの対応ソース手順（[`docs/SOURCES.md`](docs/SOURCES.md)）、第三者ライセンス一覧（[`THIRD_PARTY.md`](THIRD_PARTY.md)）、および対象C++コードと未改変oneMKL 2026.2.0（Linux x86-64）のリンクに関するGPLv3第7条の追加許諾（[`EXCEPTION.md`](EXCEPTION.md)）を整理しました。

### 画像生成エンジン・CLI・Skill

- Linux x86-64向けのスタンドアロンC++推論エンジン（AVX-512 BF16 / AVX2＋FMA自動選択）、Rustトークナイザー、CLI、およびエージェント向けSkill（`SKILL.md` / `MUSE.md`）を収録しました。
- 公式Turbo 3モデル（v1.1 / v1.2 / v1.2b）の比較作例と共通設定（[`examples/snowfox.json`](examples/snowfox.json)）を追加しました。手持ちのAnima互換BF16モデルや複数の標準LoRAも`.safetensors`ファイル名でそのまま指定できます。
- 5種類のサンプラー、6種類のスケジューラー、解像度、ステップ数、CFG、Shift、seedをCLIとJSONで指定でき、生成したPNGのメタデータから条件確認（`--show-metadata`）や再生成（`--from-png`）を行えます。
- `save`と`draw`によるプリセット運用、`save-parts`による衣装・背景などのパーツ分割管理、`queue`（`--dry-run` / `--status` / `--resume`）による複数枚バッチ生成と安全な中断・再開に対応しました。[ユーザーガイド](docs/REFERENCE.md)
- 初回準備と生成をまとめて行う`start.sh`に加え、既存重みの有無に応じた`setup.sh`（`--shared-only` / `--tokenizer-only` / `--runtime-only`）と`download.sh`を整備しました。

### 数値再現性とComfyUI照合

- 2スレッド実行時の出力基準を維持したまま、AVX2のVAE 1×1畳み込み分岐とAVX-512のQwen FP32行列積端数処理を統一し、1〜5スレッド間の画素差を解消しました。[検証データ](docs/VALIDATION.md#thread-parity)
- サンプラーの更新順、CFGの`x0`合成、`σ`列、追加ノイズを純正ComfyUIのCPU処理と照合し、全30組の一致を確認しました。また、CPU機種によるoneMKLの丸め差を防ぐため、平方根テーブルと`dlmopen`互換分離を導入しました。[ComfyUIとの比較レポート](docs/COMFY.md)
- 出力PNGとキュー記録に`sampling_revision`および`inference_revision`（いずれも`2`）を記録するようにしました。開発中のバージョンで生成したPNGも読み込めますが、現行方式で再計算するため出力が変わる場合があります。[キュー再開時の注意](docs/REFERENCE.md#queue)
