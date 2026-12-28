# Anima-Muse v1.0.0

**Linux（x86-64）のCPUだけでAnimaモデルの画像を生成するCLIツールおよびエージェント用Skillです。** 実行環境のCPUに合わせてAVX-512 BF16またはAVX2＋FMAを自動選択します。ビルド済みの配布ZIPを使えば、GPU・Python・PyTorch（LibTorch）の導入は不要です。

**[Anima-Muse.zipをダウンロード](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)**　画像生成にはこのZIPだけで十分です。

[最初の1枚を生成する](#quickstart) · [配布ファイルとチェックサム（Releases）](https://github.com/k4t4r1/Anima-Muse/releases/latest)

[ユーザーガイド（詳細・設定・トラブル対処）](docs/REFERENCE.md) · [実測データ・再現性検証](docs/VALIDATION.md) · [ComfyUIとの比較](docs/COMFY.md) · [Muse・自動化連携](MUSE.md) · [ビルド手順](docs/BUILD.md) · [開発・不具合報告](CONTRIBUTING.md) · [ライセンス](THIRD_PARTY.md)

## Anima-Museでできること

- **CPUだけで省メモリ生成**　必要な重みを工程ごとに順次読み込むため、512×896（8ステップ・`exact`）の生成でもプロセスのピークRSSは約175〜243MiBに収まります。既定の`exact`モードはBF16の重みに追加の量子化を行いません。
- **互換モデルと複数LoRAをファイル名で指定**　公式Turbo（v1.1 / v1.2 / v1.2b）のほか、手持ちのAnima互換BF16モデルや複数の標準LoRAを`.safetensors`ファイル名でそのまま切り替えて使えます。
- **衣装・場面の差し替えとバッチ再開**　キャラクター・構図・衣装・背景をパーツ分けして組み合わせたり、複数枚のキュー実行を中断箇所から再開（`--status` / `--resume`）したりできます。生成後のPNGから設定を復元して再生成することも可能です。

| Turbo v1.1 | Turbo v1.2 | Turbo v1.2b（既定） |
|:---:|:---:|:---:|
| [![Turbo v1.1で生成した赤いマフラーの狐耳の女の子](docs/images/snowfox-v1.1.png)](docs/images/snowfox-v1.1.png) | [![Turbo v1.2で生成した赤いマフラーの狐耳の女の子](docs/images/snowfox-v1.2.png)](docs/images/snowfox-v1.2.png) | [![Turbo v1.2bで生成した赤いマフラーの狐耳の女の子](docs/images/snowfox-v1.2b.png)](docs/images/snowfox-v1.2b.png) |

同じプロンプトとseed（512×896、`euler`＋`simple`、8ステップ、CFG 1、Shift 2.5、seed `1247266312`）で公式Turboモデル3種だけを切り替えた作例です。画像をクリックすると原寸のPNGを開けます。[共通の設定ファイル](examples/snowfox.json) · [3モデルを比較する手順](#compare-models)

<a id="requirements"></a>
## 導入前に確認すること

**Linux x86-64（AVX2＋FMA以上、またはAVX-512 BF16対応CPU）が対象です。** CLI本体、推論エンジン、CPU別カーネル、Rustトークナイザーは`Anima-Muse.zip`にビルド済みで同梱されています。

> Anima-MuseはAMD環境を基準に開発・検証しています。**Intel環境でのbit一致は、`exact`モードでも保証しません。**[検証条件とIntel環境で確認した差異](docs/VALIDATION.md#cpu-reproducibility)

初回セットアップではIntel oneMKLなどの計算ライブラリとモデル重みを配布元から取得します。導入前に[計算ライブラリの利用条件](THIRD_PARTY.md#runtime-libraries)も確認してください。

| 項目 | 要件・目安 |
|---|---|
| [動作を確認した環境](docs/REFERENCE.md#setup) | Linux x86-64（Debian 13で検証）、論理CPU1本以上、AVX2＋FMAまたはAVX-512 BF16 |
| システムライブラリ | `glibc 2.38`以降、`GLIBCXX_3.4.32`対応の`libstdc++`、`libgcc`、`libgomp`、OpenSSL 3の`libcrypto`、`zlib`、`libzstd` |
| 初回セットアップ用ツール | `bash`、GNU `coreutils`、`curl`、`unzip`、`jq`、`dpkg-deb`、`sha256sum`、`ldd`（管理者権限や`pip`は不要） |
| メモリ（ピークRSS） | 512×896・8ステップ・`exact`の実測で、生成プロセスのピークRSSは**約175〜243MiB**です。別プロセスのトークナイザーやOSのページキャッシュ、解像度・CFG・LoRAによる増分は別に余裕を確保してください。 |

**必要なディスク容量**　初回セットアップで取得する計算ライブラリが展開後約550MiB、標準の重み3点（Turbo v1.2b・Qwen・VAE）と辞書データが約5.3GiBです。公式Turbo 3種をすべて揃える場合は約13.0GiB（追加モデル1つあたり約3.9GiB）とダウンロード用の一時領域を用意してください。初期設定の完了後はオフラインで生成できます。

<a id="quickstart"></a>
## 最初の1枚を生成する

### 1. ZIPを展開して生成を実行する

`Anima-Muse.zip`を展開し、`anima-muse/`に入って`start.sh`を実行します。すでに`run.sh`と同じディレクトリにいる場合は2行目だけで構いません。

```bash
cd anima-muse
bash start.sh "a white fox in the snow" --seed 2026
```

初回のみ計算ライブラリ、トークナイザー用辞書4ファイル、標準の重み3点を取得してSHA-256を照合します。完了すると`output/`にPNGが保存され、標準出力のJSONに保存先パス（`output`）、実際の`seed`、生成秒数（`seconds`）、ピークRSS（`peak_rss_mib`）が出力されます。

**出力PNGにはプロンプトと生成設定がメタデータとして記録されます。** 公開用にメタデータを省きたい場合は`--no-metadata`を付けて生成してください。

<details>
<summary>すでにモデル重みを持っている場合・別モデルから始める場合</summary>

手元に重みファイルがある場合は、先に`models/`へ配置またはシンボリックリンクを作成してから`setup.sh`を実行します。既存ファイルはサイズとSHA-256を検査し、一致すれば再取得を省略します（不一致の場合は上書きせず停止します）。

| 手元の状況 | 初回に実行するコマンド |
|---|---|
| 標準の重み（Turbo v1.2b・Qwen・VAE）の一部または全部がある | `models/`に配置またはリンクして`bash setup.sh` |
| 手持ちの別モデルを使い、Turbo v1.2b本体は取得しない | `bash setup.sh --shared-only`を実行し、本体を`models/`に置く |
| 本体・Qwen・VAEの3点があり、辞書データ4ファイルが未確認 | `bash setup.sh --tokenizer-only`（計算ライブラリと辞書のみ準備） |
| 重み3点と辞書データ4ファイルがすべて検証済み | `bash setup.sh --runtime-only`（計算ライブラリのみ準備） |
| 別の公式モデル（例: v1.2）で始める | `bash setup.sh --model anima-turbo-v1.2.safetensors` |

詳しいリンク手順や旧環境からの引き継ぎは[ユーザーガイドの初回セットアップ](docs/REFERENCE.md#setup)を参照してください。

</details>

<a id="compare-models"></a>
### 2. 公式モデルを比較・PNGから再生成する

冒頭に掲載した狐耳の女の子の3モデル比較は、[`examples/snowfox.json`](examples/snowfox.json)にプロンプトと設定を収録しています。初回セットアップ後、既定のTurbo v1.2bで同じ構図を試すには次を実行します。

```bash
bash run.sh --config examples/snowfox.json --threads 2 --json
```

公式Turbo 3種類すべてを取得して順に生成する場合は、`--all-models`で重みを揃えてから実行します（`--threads auto`は利用可能な全論理CPUを使います。2スレッド上限の環境では`--threads 2`に変更してください）。

```bash
bash setup.sh --all-models
for version in 1.1 1.2 1.2b; do
  bash run.sh --config examples/snowfox.json \
    --model "anima-turbo-v${version}.safetensors" --threads auto \
    -o "output/snowfox-v${version}.png" --json
done
```

同梱作例はAVX-512 BF16・5スレッド・`exact`・LoRAなしで生成したものです。AVX2環境でも同じコマンドで生成できますが、バックエンドが異なると同一seedでも画素値に差が出ます。設定が記録されたPNGからは、メタデータの確認や同一設定での再生成も行えます。

```bash
bash run.sh --show-metadata docs/images/snowfox-v1.2b.png
bash run.sh --from-png docs/images/snowfox-v1.2b.png --backend auto --threads 2 --json
```

## プリセット・パーツ差し替え・キューの使い方

標準プリセットの[`muse.json`](muse.json)は、Turbo v1.2b、512×896、`euler`＋`simple`、8ステップ、CFG 1、Shift 3、ランダムseed、`exact`、最大2スレッドに設定されています。

### 設定をプリセットとして保存する

`save`でプロンプト以外の生成条件をJSONに保存し、`check`で重みや設定を事前検査してから`draw`で生成します。**既定のCFG 1ではネガティブプロンプトが計算されないため、`-n`を効かせたい場合は`--cfg 1.5`のように1より大きい値を指定します。**

```bash
bash run.sh save forest.json --config muse.json --cfg 1.5 -n "blurry, text"
bash run.sh check forest.json --json
bash run.sh draw forest.json "a cabin in a pine forest" --json
```

2回目以降は最後の`draw`行でプロンプトを変えるだけで生成できます。

### キャラクターや衣装をパーツ分けして組み合わせる

プロンプトを**`BASE`（キャラクター・画風）→`COMPOSITION`（構図・場面）→`OUTFIT`（衣装）→`BACKGROUND`（背景）**の4区分に分けて管理できます。固定したい要素を登録しておけば、生成時は場面の文章だけを渡せます。

```bash
bash run.sh save portrait.json --config muse.json \
  --sampler euler --scheduler sgm_uniform --steps 4 --cfg 1 \
  --base "adult woman, short black hair, expressionless, watercolor" \
  --outfit "red scarf, wool coat"
bash run.sh check portrait.json --json
bash run.sh draw portrait.json "reading a book by the window" --json
```

今回だけ表情を差し替えたり、衣装パーツだけを日本語名で別ファイルに保存（`save-parts`）して重ねたりすることもできます。[設定例](examples/parts.json) · [パーツ分割の詳細ルール](docs/REFERENCE.md#presets)

```bash
bash run.sh save-parts "presets/部屋着.json" --outfit "navy pajamas"
bash run.sh save-parts "presets/基本衣装・室内.json" --outfit "white dress, barefoot"
bash run.sh draw portrait.json "upper body, waving" \
  --parts "presets/部屋着.json" \
  --replace-base "expressionless=gentle slight smile" --background "bedroom" --json
```

### 複数枚をキューで順番に生成・再開する

複数枚のバッチ生成はJSONキューで管理します。同梱の[`examples/queue.json`](examples/queue.json)には、衣装や場面を変えた11枚分のジョブ（`delivery`5枚、`stock`5枚、サンプラー試作1枚）を収録しています。

```bash
bash run.sh queue examples/queue.json --dry-run --json
bash run.sh queue examples/queue.json --json
```

途中で中断した場合は、同じJSONに`--status`を付けて進捗を確認し、`--resume`で未完了のジョブだけを再開できます。完了済みのPNGは上書きされません。[キューの書き方と再開仕様](docs/REFERENCE.md#queue)

### サンプラーとスケジューラーを選ぶ

既定は`euler`＋`simple`（8ステップ）です。ステップ数は1〜1000の範囲で指定できます。

| オプション | 指定できる値 |
|---|---|
| `--sampler` | `euler`、`euler_ancestral`、`heun`（`2N−1`回評価）、`dpmpp_2m`、`dpmpp_2m_sde` |
| `--scheduler` | `simple`、`normal`、`sgm_uniform`、`karras`、`exponential`、`beta` |

```bash
bash run.sh draw muse.json "a white fox in the snow" \
  --sampler dpmpp_2m --scheduler karras --steps 12 --seed 2026 --json
```

`heun`は最終ステップ以外でモデルを2回ずつ評価するため所要時間が長くなります。`beta`は重複する時刻を1回にまとめるため、実際の更新回数は出力JSONの`effective_steps`で確認してください。[各手法の計算仕様](docs/REFERENCE.md#samplers) · [ComfyUI全30組との比較](docs/COMFY.md)

<a id="benchmarks"></a>
## 実測データと出力の一致検証

<a id="muse-timing"></a>
### Muse（Meta Muse）での生成時間とピークRSS

Meta Muse環境で個人モデルを使い、同一プロンプト・同一seedでステップ数だけを4ステップと8ステップに変えた実測例です。

| 4ステップ | 8ステップ（既定） |
|:---:|:---:|
| [![Museの4ステップ作例](docs/images/muse-4steps.png)](docs/images/muse-4steps.png) | [![Museの8ステップ作例](docs/images/muse-8steps.png)](docs/images/muse-8steps.png) |
| **5分00秒**（300秒） | **9分12秒**（552秒） |
| ピークRSS 174.6MiB | ピークRSS 175MiB |

8ステップから4ステップに減らすと生成時間は4分12秒（約46%）短縮され、ピークRSSの差は0.4MiBでした。

- **共通条件:** 個人モデル、512×896、`euler`＋`sgm_uniform`、CFG 1、Shift 3、seed `2095113068`、トークン数はQwen 244・T5 259、`exact`、AVX-512・2スレッド。
- 上の2枚はプロンプト非公開のためメタデータを除いたPNGで掲載しています。PNGからの設定復元を試す場合は、冒頭の公式Turbo作例（`docs/images/snowfox-v1.2b.png`など）を使用してください。

### 検証用VMでのスレッド再現性とバックエンド比較

以下の一致結果は[検証したAMD環境と生成条件](docs/VALIDATION.md#cpu-reproducibility)に限ります。AMD EPYC 9V74搭載のLinux VM（5論理CPU・CPU時間4コア相当、Debian 13）で計測した結果です。同一バックエンド内の`exact`モードでは、**AVX2・AVX-512とも7条件×1〜5スレッドの全70枚で2スレッド基準画像と展開RGBが全画素一致**しました。

| 条件（512×896・8ステップ・Turbo v1.2b・seed 2026） | バックエンド・スレッド | 生成時間 | ピークRSS |
|---|---|---:|---:|
| `Euler`＋`simple`（単独計測） | AVX2・2スレッド | 10分39.4秒（639.4秒） | 232.2MiB |
| `Euler`＋`simple`（単独計測） | AVX2・5スレッド | 5分12.7秒（312.7秒） | 242.7MiB |
| `Euler`＋`simple`（単独計測） | AVX-512 BF16・2スレッド | 3分52.4秒（232.4秒） | 199.5MiB |
| `Euler`＋`simple`（単独計測） | AVX-512 BF16・5スレッド | 2分07.9秒（127.9秒） | 202.4MiB |
| `DPM++ 2M SDE`＋`karras`（`fox.png`再生成・並行試験中） | AVX-512 BF16・1スレッド | 8分56.1秒（536.1秒） | 196.5MiB |
| `DPM++ 2M SDE`＋`karras`（`fox.png`再生成・並行試験中） | AVX-512 BF16・5スレッド | 5分45.7秒（345.7秒） | 204.0MiB |

同じバックエンド内ではスレッド数を変えても展開RGBのSHA-256が完全一致しました。ピークRSSは生成プロセス（`bin/anima`）の最大常駐メモリであり、別プロセスのトークナイザーやOSのページキャッシュは含みません。[全測定条件とRGBハッシュ](docs/VALIDATION.md)

<details>
<summary>バックエンド間の差と純正ComfyUIとの一致範囲</summary>

- **AVX2とAVX-512の差**　`exact`でもAVX2はFP32のFMA、AVX-512はBF16内積命令を使い、畳み込み経路も異なるため、バックエンドを切り替えると同一seedでも画素値に差が出ます。同じ画像を再現したいときは、`--backend`を含めて条件を揃えてください。
- **ComfyUIとの比較（5サンプラー×6スケジューラー＝全30組）**　純正ComfyUI（0.50.0 / PyTorch 2.16.0+cpu）のモデル予測を入力した場合、C++サンプラーは全30組で純正と同じ潜在値・RGBを出力しました。また、ComfyUI側の各モデルを直接BF16で実行してRGB丸めを揃えた比較でも30/30組が全画素一致しました（512×896・8ステップの実寸比較でも全`1,376,256`バイトが一致）。
- **純正ComfyUI標準CPU経路との違い**　標準のComfyUI CPU経路はBF16重みを読み込んでも内部演算をFP32で行い、画像保存時の整数丸めも異なるため、Anima-Museの出力とは画素値に差が残ります（0/30組）。[切り分け検証の詳細](docs/COMFY.md)

</details>

## 困ったときは

- **ネガティブプロンプトが反映されない**　CFG 1では通常側のみを計算するためネガティブプロンプトは無効になります（`check`や生成時に標準エラーへ警告が出ます）。`--cfg 1.5 -n "blurry, text"`のようにCFGを1より大きくしてください。
- **`Missing tokenizer files`と出て止まる**　`setup.sh --runtime-only`を使った場合、Qwen/T5用の辞書データ4ファイルは取得されません。`bash download.sh --tokenizer-only`を実行して辞書を補ってから再度`check`を実行してください。
- **ファイルがすでにあると出て保存・生成できない**　既存のPNGやプリセットを保護するため、同名ファイルの上書きは行いません。`-o`で新しい出力パスを指定するか、プリセットを別名で保存してください。キュー再開時の`conflict`も同様に元ファイルを保護して停止します。
- **同じseedなのに以前と画像が変わる**　AVX2とAVX-512の間では演算命令の違いにより画素差が出ます。また、開発中のバージョンで生成したPNGは現行の計算方式（`sampling_revision: 2` / `inference_revision: 2`）で再生成されるため、元の画像と画素が異なる場合があります。
- **メモリが厳しい**　複数プロセスの同時実行を避け、解像度・文章長・LoRA本数を見直してください。AVX-512の`exact`でCFGを1より大きくしている場合は`--no-shared-cfg`でメモリ使用量を抑えられます。

[症状別のトラブルシューティング一覧](docs/REFERENCE.md#troubleshooting)

## 関連ドキュメント

| 読みたい内容 | 参照先 |
|---|---|
| 初回セットアップ、モデル・LoRA指定、パーツ分割、キュー再開、全CLI/JSON設定、トラブル対処 | [**ユーザーガイド・設定リファレンス (`docs/REFERENCE.md`)**](docs/REFERENCE.md) |
| スレッド数別の画素一致（全70枚）、AVX2 / AVX-512の速度とピークRSS、作例RGBハッシュ | [**実測データ・再現性検証総覧 (`docs/VALIDATION.md`)**](docs/VALIDATION.md) |
| 純正ComfyUIとの全30組サンプラー比較、BF16 / FP32経路の違い、CPU間の丸め統一 | [**ComfyUIとの比較検証レポート (`docs/COMFY.md`)**](docs/COMFY.md) |
| Meta Museや外部スクリプトからの自動呼び出し、標準入力渡し、進捗・JSON出力の扱い | [**Muse・外部連携ガイド (`MUSE.md`)**](MUSE.md) · [**エージェント用Skill定義 (`SKILL.md`)**](SKILL.md) |
| ソースからのビルド、単体・実画像テストの実行、リリースZIPの作成 | [**ビルドとテスト (`docs/BUILD.md`)**](docs/BUILD.md) · [**配布ファイルと対応ソース (`docs/SOURCES.md`)**](docs/SOURCES.md) |
| 不具合報告テンプレート、開発ルール、変更履歴 | [**開発・不具合報告 (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**変更履歴 (`CHANGELOG.md`)**](CHANGELOG.md) |
| ライセンス適用範囲（GPL-3.0-or-later / oneMKLリンク例外 / 第三者帰属表示） | [**第三者ライセンス (`THIRD_PARTY.md`)**](THIRD_PARTY.md) · [**oneMKL追加許諾 (`EXCEPTION.md`)**](EXCEPTION.md) · [**GPL本文 (`LICENSE`)**](LICENSE) |

## ライセンス

Anima-Museの独自コードは[GNU GPL v3.0以降（`GPL-3.0-or-later`）](LICENSE)で提供します。明示的な記載があるC++ファイルには、未改変のLinux x86-64向けIntel oneMKL 2026.2.0とのリンクおよび結合物の配布を認める[GPLv3第7条の追加許諾](EXCEPTION.md)が付与されています（Rustトークナイザー等には適用されません）。

本プロジェクトはComfyUIのAnima実装およびトークン処理を参考に独自実装しています。モデル、LoRA、計算ライブラリ、第三者の実装・データには各配布元の利用条件が適用されます。[参照元と第三者ライセンス](THIRD_PARTY.md) · [配布ファイルと対応ソース](docs/SOURCES.md)
