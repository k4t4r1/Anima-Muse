# 配布ファイルと対応ソース

通常の画像生成には、GitHub Releasesで配布している**[`Anima-Muse.zip`](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)**だけを展開して使います。ビルド済みのCLI、Skill、Rustトークナイザー、C++推論エンジン、CPU別カーネル、およびドキュメント一式が収録されています。

[GitHub Releases](https://github.com/k4t4r1/Anima-Muse/releases)で同じバージョンの「Assets」を開くと、本体のソースコード、依存ライブラリの対応ソース（`Dependency-sources.zip`）、およびチェックサム一覧（`SHA256SUMS`）を取得できます。

<a id="verify-downloads"></a>
## 1. ダウンロードファイルのチェックサム検証

検証したいZIPファイルと`SHA256SUMS`を同じディレクトリに置き、その中で実行します。

- **画像生成用の`Anima-Muse.zip`だけを検証する場合:**

```bash
grep '  Anima-Muse[.]zip$' SHA256SUMS | sha256sum -c -
```

- **`Anima-Muse.zip`と`Dependency-sources.zip`の両方を検証する場合:**

```bash
sha256sum -c SHA256SUMS
```

両方のZIPに含まれる`REVISION`ファイルには、リリースタグが指すGitコミットIDが記録されています（GitHubがタグから自動生成する「Source code (zip / tar.gz)」アーカイブはこの`SHA256SUMS`の対象外です）。

## 2. 本体のソースとビルド方法

Releasesの「Source code (zip)」または「Source code (tar.gz)」を展開すると、Anima-Muse本体の全ソース、ビルドスクリプト、テストスイート、ライセンス文書、GitHub Actions定義が揃います。本体の`docs/BUILD.md`に記載されたパッケージを導入し、リポジトリのルートで`bash scripts/build.sh`を実行してください。

- **CLI・推論エンジン:** `native/cli.cpp`（CLI）および`native/engine.cpp`・`native/dnn.cpp`（推論エンジン）を`native/rebuild.sh`でビルドします。
- **CPU別カーネル:** `src/avx2/`および`src/avx512/`配下を`native/kernels.sh`でビルドします。
- **トークナイザー:** `tokenizer/src/main.rs`を`tokenizer/Cargo.lock`の固定依存に基づいてビルドします。

## 3. `Dependency-sources.zip`の収録内容と検証

開発者向けの`Dependency-sources.zip`を展開し、`dependency-sources/`ディレクトリ内で`sha256sum -c SHA256SUMS`を実行すると、同梱されたすべての依存ソースアーカイブの整合性を検査できます。

| パス | 収録内容と展開方法 |
|---|---|
| `cpp/json.hpp`, `cpp/LICENSE.txt` | `nlohmann/json` 3.11.3の単一ヘッダーとMITライセンス表示。本体側の`build/json.hpp`に配置するとビルド時にそのまま再利用されます。 |
| `crates/*.crate`, `crates/Cargo.lock`, `crates/Rust.txt` | Linux x86-64向けトークナイザーのビルドで使用される`crates.io`配布のソースアーカイブ79個（`tar -xzf`で個別展開可能）とロックファイル、第三者ライセンス集です。当該ターゲットで選択されない依存クレートは含みません。 |
| `debian/onednn_*`, `debian/sleef_*`, `debian/*-Debian.txt` | Debian配布の[oneDNN](https://deb.debian.org/debian/pool/main/o/onednn/)（`3.7.2+ds-2`）および[SLEEF](https://deb.debian.org/debian/pool/main/s/sleef/)（`3.6.1-3`）の上流ソース、パッチ、パッケージ定義、著作権表示です。`dpkg-source -x debian/onednn_3.7.2+ds-2.dsc`および`dpkg-source -x debian/sleef_3.6.1-3.dsc`で展開できます。 |

- モデル重み、LoRA、トークナイザー用辞書データは各配布元から取得します。
- 未改変のLinux x86-64向けIntel oneMKL 2026.2.0とのリンクについては、本体の`EXCEPTION.md`に記載したGPLv3第7条の追加許諾が適用されます。Intelのバイナリおよび非公開ソースはどちらのZIPにも同梱していません。外部ライブラリの取得元と利用条件は本体の`THIRD_PARTY.md`を参照してください。

<a id="release-packaging"></a>
## 4. リリースアセット一式の作成手順

### GitHub Actionsで配布する

`v1.0.0`のように`v`とドット区切りの3つの数値からなるタグをpushすると、[Releaseワークフロー](https://github.com/k4t4r1/Anima-Muse/actions/workflows/release.yml)が起動します。通常のブランチへのpushではビルドとテストだけを実行します。

- **新しいバージョン**　対象コミットにタグを付けてpushします。Releaseが存在しない場合は下書きを作り、添付ファイルの検証後にそのリポジトリ内で公開します。
- **同じタグで再実行**　GitHubの「Actions」→「Release」→「Run workflow」で、タグと同じコミットを指すブランチまたはタグを選び、入力欄にもタグ名を指定します。タグが存在しない場合やコミットが異なる場合、添付先は更新されません。
- **既存のRelease**　本文と公開状態を維持して下記3点を差し替えます。既存の下書きは下書きのままです。変更不可のReleaseは更新できません。

ビルド、数値比較、スモークテストを通過したバイナリからZIPを作ります。展開後の検査と両ZIPの`REVISION`の照合を行い、配布ジョブでGitHub側のSHA-256を確認します。テストに失敗した場合、配布ジョブは実行されません。

配布ジョブだけが組み込みの`GITHUB_TOKEN`でReleaseに書き込みます。作業ブランチの作成やタグの移動、リポジトリの公開範囲の変更は行いません。

### 手元で作成する

Gitで対象コミットをチェックアウトし、クリーンな作業ツリーでビルドとテスト（`scripts/build.sh`・`tests/smoke.sh`等）を完了させてから実行します（Cargo標準のローカルレジストリキャッシュを参照します）。

```bash
bash scripts/package.sh
bash scripts/package-sources.sh
cd dist
sha256sum Anima-Muse.zip Dependency-sources.zip > SHA256SUMS
sha256sum -c SHA256SUMS
```

同一コミットにリリースタグを付与し、`Anima-Muse.zip`、`Dependency-sources.zip`、`SHA256SUMS`の3点をGitHub Releasesに添付します（本体の「Source code」はGitHubにより自動追加されます）。

依存ライブラリやクレートを更新した際は、`native/dependency-sources.sha256`および関連するライセンス表示もあわせて更新し、バイナリ公開時には対応ソースを追加費用なしで同じ配布場所から入手できる状態を維持してください。
