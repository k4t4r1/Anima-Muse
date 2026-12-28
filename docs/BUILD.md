# ソースからのビルド・テスト・パッケージ作成

[トップ（README）](../README.md) · [ユーザーガイド](REFERENCE.md) · [実測データ](VALIDATION.md) · [ComfyUIとの比較](COMFY.md) · [配布ファイルと対応ソース](SOURCES.md) · [開発・不具合報告](../CONTRIBUTING.md)

通常の画像生成だけならビルド済みの[`Anima-Muse.zip`](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)をそのまま使えます。ソースコードから自分でビルドする場合は、[GitHub Releases](https://github.com/k4t4r1/Anima-Muse/releases/latest)の「Source code (zip / tar.gz)」またはGitリポジトリを取得し、リポジトリのルートディレクトリで作業します（ビルドに必要な外部ファイルは自動取得・ハッシュ検証されるため、通常のビルドに`Dependency-sources.zip`は不要です）。

## 1. ビルド依存パッケージの導入

Linux x86-64のDebian 13、GCC 14、Rust 1.92.0で検証しています。Rustツールチェーン（`rustc` / `cargo`）を用意したうえで、Debian系環境では以下のパッケージを導入します。

```bash
sudo apt-get install build-essential libssl-dev zlib1g-dev libdnnl-dev \
  ca-certificates curl unzip jq dpkg-dev zip git
```

- `libdnnl-dev`はoneDNN 3.7.2のヘッダーを参照します。
- Rustトークナイザーの依存クレートは`tokenizer/Cargo.lock`でバージョンを固定しています。

---

<a id="build-and-test"></a>
## 2. ビルドとテストの実行

### モデル重み不要のビルド・数値テスト・スモークテスト

```bash
bash scripts/build.sh
bash tests/smoke.sh

g++ -std=c++20 -O2 -ffp-contract=off tests/sampling.cpp -ldl -lz -o build/test-sampling
LD_LIBRARY_PATH="$PWD/build" build/test-sampling
MKL_CBWR=COMPATIBLE LD_LIBRARY_PATH="$PWD/build" build/test-sampling
MKL_CBWR=AVX2 LD_LIBRARY_PATH="$PWD/build" build/test-sampling
```

- **`scripts/build.sh`:** 計算ライブラリ（oneMKL / oneDNN / SLEEF）と`nlohmann/json`ヘッダーを取得してSHA-256を検査し、Rustトークナイザー、C++ CLI、推論エンジン、CPU別カーネルをビルドして`bin/SHA256SUMS`を更新します（モデルの重みは取得しません）。
- **`tests/smoke.sh`:** モデル重みを使わずにシェルスクリプト構文、ライセンス表記、CLIオプション、30通りのサンプラー設定保存、区分パーツ結合、キューの`--dry-run`や`conflict`保護、同梱PNGメタデータの整合性を一括検査します。
- **`tests/sampling.cpp`:** モデルなしで配布用エンジンを読み込み、`σ`列、評価回数、終端処理、および4ステップ全30組における純正ComfyUIの`σ`列・最終潜在値CRC32を照合します（`MKL_CBWR`を切り替えて[CPU間のoneMKL丸め統一](COMFY.md#cpu-rounding)も検査します）。

### 標準モデルを使った実画像テスト

標準モデルをセットアップできる環境では、以下の実画像テストを実行できます（RGB比較を行うスクリプトではImageMagickの`convert`を使用します。テスト画像は`output/`配下の新しい一時ディレクトリに出力されます）。

```bash
bash setup.sh
bash tests/inference.sh   # 小画像の生成とPNGからの再生成テスト
bash tests/samplers.sh    # 代表6組のサンプラー保存・生成・PNG復元・RGB比較
bash tests/parts.sh       # 区分別プリセット・結合全文・PNG再生成の3経路RGB比較
bash tests/queue.sh       # 11件の短時間キュー実行、2枚完了後の中断・再開・破損/変更検知
```

<a id="thread-tests"></a>
### スレッド数を変えた再現性テスト

- **実画像でのスレッド間RGB比較（`tests/threads.sh`）:** 標準モデルとImageMagick（`convert`）、論理CPU2本以上が必要です。各条件でまず2スレッド（2T）を実行し、指定した各スレッド数の出力RGBと全バイトを比較します。

```bash
bash tests/threads.sh auto R
bash tests/threads.sh avx2 all 1 3 4 5
ANIMA_CHECK_GOLDEN=1 bash tests/threads.sh avx512 all
```

第1引数はバックエンド、第2引数は[`tests/thread-cases.json`](../tests/thread-cases.json)の条件名または`all`、第3引数以降は比較するスレッド数（省略時は1T〜最大5T）です。`ANIMA_CHECK_GOLDEN=1`を付けると検証VMでの基準RGBハッシュとも照合します（別機種で同一マシン内のスレッド間一致だけを調べる場合は省略してください）。

- **モデル不要の合成カーネル検査（`tests/thread-kernels.sh`）:** ビルド後に重みなしでQwenのFP32行列積とVAEの1×1畳み込みのスレッド間一致を検査します。第2引数に最大ワーカー数を指定します（例: `bash tests/thread-kernels.sh avx2 5`、`bash tests/thread-kernels.sh avx512 16`。物理コア数を超える指定も可能ですが、実画像の実機計測とは区別してください）。

---

## 3. ソースコードの構成

| パス | 役割 |
|---|---|
| `native/cli.cpp`, `native/settings.h`, `native/prompt_parts.h` | CLIエントリ、設定JSON解決、区分パーツ結合、PNGメタデータ復元、CPUアフィニティ選択 |
| `native/queue.h` | バッチキューの事前検査、1枚ごとの子プロセス実行、`.anima-queue/`完了記録のSHA-256照合 |
| `native/engine.cpp`, `native/dnn.cpp` | テキストエンコーダー、DiT、サンプラー呼び出し、VAEデコードの統合推論パイプライン |
| `native/schedule.h`, `native/solvers.h`, `native/sampler.h` | サンプラー／スケジューラー名の正規化、各手法の更新式、CFG分岐を含む反復制御 |
| `native/flow_schedule.h`, `native/flow_noise.h`, `native/flow_math.h`, `native/flow_api.h` | `σ`列生成、SDE/ancestral用乱数、CPU非依存の平方根・対数指数ラッパー、外部検証用Cインターフェース |
| `src/avx2/`, `src/avx512/` | AVX2＋FMAおよびAVX-512 BF16/VNNI向けの行列積（GEMM）・Attention・正規化・量子化カーネル |
| `tokenizer/` | 標準入力からプロンプトを受け取りQwen/T5トークンIDをJSON出力するRustトークナイザー |
| `native/runtime.sh`, `native/runtime.sha256` | ビルド時と初回セットアップ時で共用する計算ライブラリの取得・SHA-256検証スクリプト |

> **演算精度に関する注意:** プロジェクト全体への`-ffast-math`適用やFMAの自動融合変更は浮動小数点の丸め結果を変えます。カーネルや数値処理を変更した場合は、必ず同一バックエンドでRGB出力を比較してください。

---

## 4. 配布パッケージの作成

変更をすべてコミットしたクリーンなGit作業ツリーで、ビルドとテストを通過させたあとに実行します（GitHub Releases向けの全アセット作成手順は[配布ファイルと対応ソース](SOURCES.md#release-packaging)を参照してください）。

```bash
bash scripts/package.sh
cd dist
sha256sum -c Anima-Muse.zip.sha256
```

`dist/Anima-Muse.zip`には`native/package-files.txt`で指定された追跡ファイルとビルド済みバイナリ（`bin/`）だけが格納され、作業ディレクトリ内のモデル重み・個人プリセット・生成画像は混入しません。

### 個人利用向けのオフライン持ち運び用ZIP（`--offline`）

通常の`setup.sh`を済ませたあと、インターネット接続のない同一構成のLinuxマシンへ持ち運びたい場合は、`bash scripts/package.sh --offline`で`dist/offline/Anima-Muse.zip`を作成できます。計算ライブラリ、ライセンス表示ファイル、トークナイザー用辞書4ファイルが同梱されます（モデル重みは含みません）。移動先で`models/`に重み3点を配置すれば、`bash run.sh check muse.json --json`からすぐに利用できます。

この`--offline`パッケージは手元での個人利用キャッシュ向けです。公開リリースの配布物に混ぜず、第三者へバイナリを再配布する際は必ず[第三者ライセンス](../THIRD_PARTY.md)の条件を確認してください。
