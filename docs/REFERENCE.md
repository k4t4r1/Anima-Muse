# ユーザーガイド：導入・設定・トラブル対処

[トップ（README）へ戻る](../README.md) · [実測データ・再現性検証](VALIDATION.md) · [ComfyUIとの比較](COMFY.md) · [Muse・自動化連携](../MUSE.md) · [ビルド手順](BUILD.md)

## 目次（知りたいことから探す）

1. [動作環境と初回セットアップ・既存環境の引き継ぎ](#setup) — 対応OS/CPU、手持ちの重みに合わせた`setup.sh`の選び方、シンボリックリンク共有、以前のバージョンからの移行
2. [モデルとLoRAの配置・取得・互換性](#models) — 配置ディレクトリ、複数LoRA指定、`download.sh`での公式ファイル取得、対応`.safetensors`とLoRA形式
3. [コマンド体系とプリセット・パーツ分割（区分）](#presets) — `run.sh`サブコマンド一覧、設定の優先順、`save`／`draw`、`BASE→COMPOSITION→OUTFIT→BACKGROUND`の結合と`save-parts`
4. [複数枚のキュー生成と中断・再開](#queue) — キューJSONの書き方、`--dry-run`／`--status`／`--resume`、`.anima-queue/`の照合仕様と結果JSON
5. [サンプラー・CLI全オプション・CPU選択・PNG復元](#options) — 5サンプラー×6スケジューラーの計算仕様、全CLI/JSON設定表、実行モードとCPU選択、PNGメタデータからの復元
6. [症状別トラブルシューティング](#troubleshooting) — エラーや警告の原因と解決手順、出力PNG公開時の注意

---

<a id="setup"></a>
## 1. 動作環境と初回セットアップ・既存環境の引き継ぎ

### 対応プラットフォームと必要な環境

Anima-Museは**Linux x86-64専用**です。ビルド済みの[`Anima-Muse.zip`](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)にはC++製のCLI・推論エンジン・AVX2/AVX-512カーネルとRust製トークナイザーが含まれており、Python、PyTorch、LibTorch、Rust、g++の導入や管理者権限（`sudo` / `pip`）は不要です。

GitHubの「Source code」アーカイブから始める場合は、先に[ソースからのビルド手順](BUILD.md)を実行してバイナリを生成してください。すべての相対パスは`run.sh`があるディレクトリ（展開直後の`anima-muse/`）を基準にします。

| 項目 | 要件・確認済み構成 | 補足 |
|---|---|---|
| **OS / CPU** | Linux x86-64、AVX2＋FMA以上（またはAVX-512 BF16）、論理CPU1本以上 | Debian 13（AMD EPYC 9V74）で動作確認 |
| **共有ライブラリ** | `glibc 2.38`以降、`libstdc++`（`GLIBCXX_3.4.32`対応）、`libgcc`、`libgomp`、OpenSSL 3の`libcrypto`、`zlib`、`libzstd` | 実行ホスト側に導入されていること |
| **コマンド類** | `bash`、GNU `coreutils`、`curl`、`unzip`、`jq`、`dpkg-deb`、`sha256sum`、`ldd` | 初回セットアップと重み取得で使用 |
| **ディスク容量** | 計算ライブラリ約550MiB＋標準の重み3点・辞書約5.3GiB（公式3モデル全部で約13.0GiB） | 展開・ダウンロード用の一時領域を別途確保 |

`setup.sh`は同梱バイナリのSHA-256を検証したうえで、配布元からIntel oneMKL 2026.2.0（wheelから共有ライブラリを直接抽出）、oneDNN 3.7.2+ds-2、SLEEF 3.6.1-3を`build/`へ展開してSHA-256を照合します。初期設定が完了すればオフライン環境で画像生成を行えます。

### 初回セットアップと手持ちファイルに合わせた準備

標準構成（Turbo v1.2b＋Qwen＋VAE）をそのまま使う場合は、`setup.sh`のあと`check`で検査し、`draw`で生成します（`bash start.sh "プロンプト"`なら未セットアップ時の自動準備と生成を1行で行えます）。

```bash
bash setup.sh
bash run.sh check muse.json --json
bash run.sh draw muse.json "a white fox in the snow" --json
```

**すでに標準の重みが手元にある場合も、先に`models/`へ置くかシンボリックリンクを張ってから通常の`bash setup.sh`を実行できます。** 既存ファイルはサイズとSHA-256を検査し、一致すれば再ダウンロードを飛ばします（不一致の場合はファイルを保護するため上書きせず停止します）。

| 手元のファイル状況 | 初回に実行するコマンド | 動作内容 |
|---|---|---|
| 初回、または標準3ファイル（Turbo v1.2b・Qwen・VAE）の一部／全部がある | `bash setup.sh` | 計算ライブラリ・辞書4ファイル・標準重み3点のうち未配置分を取得し全件を検証 |
| 手持ちの別モデルを使うため、標準のTurbo v1.2b本体は取得しない | `bash setup.sh --shared-only` | 計算ライブラリ・辞書4ファイル・共通重み（Qwen・VAE）のみ準備。本体は`models/`へ手動配置 |
| 本体・Qwen・VAEの3点を持ち込み済みで、辞書4ファイルが未確認 | `bash setup.sh --tokenizer-only` | 重みは取得せず、計算ライブラリとトークナイザー用辞書4ファイルのみ準備 |
| 重み3点に加え、トークナイザー用辞書4ファイルも配置・検証済み | `bash setup.sh --runtime-only` | 計算ライブラリのみ準備（辞書が欠けていても警告のみで完了するため注意） |
| 別の公式モデル（v1.1またはv1.2）を取得して始める | `bash setup.sh --model anima-turbo-v1.2.safetensors` | 計算ライブラリ・共通データと指定した公式モデルを準備（設定JSONは書き換えない） |
| 公式Turbo 3種類（v1.1 / v1.2 / v1.2b）をまとめて揃える | `bash setup.sh --all-models` | 計算ライブラリ・共通データと公式Turbo 3モデルすべてを準備（約13.0GiB） |

> **トークナイザー用辞書4ファイルについて:** 同梱の`bin/anima-tokens`はトークナイザーの実行バイナリです。実行時には`ComfyUI-master/comfy/text_encoders/`配下の`qwen25_tokenizer/{tokenizer_config.json,vocab.json,merges.txt}`および`t5_tokenizer/tokenizer.json`の計4ファイルが必要です（ComfyUI本体は不要）。`--runtime-only`を実行したあとに`Missing tokenizer files`が出た場合は、次の手順で辞書データだけを補えます。

```bash
bash download.sh --tokenizer-only
bash download.sh --check --tokenizer-only
bash run.sh check muse.json --json
```

### 別の場所にある重みや旧環境のディレクトリをリンクする

別のディレクトリに保存している標準の重み3点をシンボリックリンクで共有する例です（未配置のファイルだけリンクしてください）。

```bash
weights=/absolute/path/to/models
mkdir -p models
ln -s "$weights/anima-turbo-v1.2b.safetensors" models/
ln -s "$weights/qwen_3_06b_base.safetensors" models/
ln -s "$weights/qwen_image_vae.safetensors" models/
bash setup.sh
bash run.sh check muse.json --json
```

同一マシン上に以前のバージョンのAnima環境（`models/`、`loras/`、`ComfyUI-master/`）がある場合は、一括でリンクして`--runtime-only`で計算ライブラリだけを準備できます。

```bash
old=/absolute/path/to/Anima
mkdir -p models loras
ln -s "$old"/models/*.safetensors models/
if compgen -G "$old/loras/*.safetensors" >/dev/null; then
  ln -s "$old"/loras/*.safetensors loras/
fi
ln -sT "$old/ComfyUI-master" ComfyUI-master
bash setup.sh --runtime-only
bash run.sh models
bash run.sh check muse.json
```

<a id="migration"></a>
### 旧設定ファイルからの移行

以前のバージョンの設定JSONで`model`、`text_encoder`、`vae`、`loras[].file`に略称や拡張子なしの名前を使っていた場合は、`bash run.sh models`で実ファイル名を確認し、`.safetensors`まで含めた正確なファイル名に書き換えて`bash run.sh check my.json`で確認してください（LoRAの強度はそのまま使えます）。すでに`.safetensors`付きで保存しているプリセットは変更不要です。

---

<a id="models"></a>
## 2. モデルとLoRAの配置・取得・互換性

### 配置場所と指定ルール

**モデル本体、テキストエンコーダー、VAE、LoRAはいずれも拡張子`.safetensors`まで含めたファイル名で指定します。** 手持ちの互換ファイルはリネームや`models.json`への追記なしでそのまま配置できます（`models.json`は公式配布ファイルの取得・ハッシュ照合用の定義です）。

| 種類 | 標準の配置先 | CLIでの指定例 | JSONプリセットのキー |
|---|---|---|---|
| **Anima互換のBF16モデル本体（1つ）** | `models/` | `--model my-mix.safetensors` | `"model": "my-mix.safetensors"` |
| **テキストエンコーダー（通常固定）** | `models/` | `--text-encoder qwen_3_06b_base.safetensors` | `"text_encoder"` |
| **画像VAE（通常固定）** | `models/` | `--vae qwen_image_vae.safetensors` | `"vae"` |
| **標準LoRA（0本以上・複数可）** | `loras/` | `--lora ink.safetensors:0.7` | `"loras": [{"file": "...", "strength": 0.7}]` |

```text
anima-muse/
├── models/
│   ├── anima-turbo-v1.2b.safetensors
│   ├── qwen_3_06b_base.safetensors
│   └── qwen_image_vae.safetensors
└── loras/
    ├── anima-highres-aesthetic-boost.safetensors
    └── anima-rl-v0.1.safetensors
```

- **利用可能なファイルの確認**　`bash run.sh models`（機械可読なら`--json`）で`models/`と`loras/`直下の`.safetensors`を一覧表示できます。LoRAは候補として列挙されるため、実際の互換性は生成前に`check --model ... --lora ...`で検査してください。
- **サブディレクトリや外部パスの指定**　値にスラッシュ（`/`）を含む場合は、標準フォルダではなくそのパスを直接参照します。サブフォルダなら`run.sh`からの相対パス（例: `--model models/custom/mix.safetensors`、`--lora loras/style/ink.safetensors:0.6`）、外部ストレージなら絶対パス（例: `--model /data/mix.safetensors`）で指定します。空白を含むパスは引用符で囲みます。

### コマンドとJSONプリセットでのLoRA指定

LoRAは`ファイル名:強度`で指定します（強度省略時は`1.0`、負の値や`0`も指定可能）。複数使う場合は`--lora`を適用したい順番に繰り返します。それぞれの強度は独立した倍率であり、合計を1.0にする必要はありません。

```bash
bash run.sh check muse.json \
  --model anima-turbo-v1.2b.safetensors \
  --lora anima-highres-aesthetic-boost.safetensors:0.7 \
  --lora anima-rl-v0.1.safetensors:0.3 --json

bash run.sh draw muse.json "a white fox" \
  --model anima-turbo-v1.2b.safetensors \
  --lora anima-highres-aesthetic-boost.safetensors:0.7 \
  --lora anima-rl-v0.1.safetensors:0.3 --json
```

よく使う組み合わせはプリセットJSONに保存できます（同梱の[`examples/loras.json`](../examples/loras.json)も参照してください。JSON内では`["ink.safetensors:0.7"]`の短縮表記も読み込み可能です）。

```json
{
  "model": "anima-turbo-v1.2b.safetensors",
  "loras": [
    {"file": "anima-highres-aesthetic-boost.safetensors", "strength": 0.7},
    {"file": "anima-rl-v0.1.safetensors", "strength": 0.3}
  ]
}
```

- **上書きと解除の注意**　CLIで`--lora`を1回でも指定すると、プリセットに保存されているLoRA一覧全体を今回の指定で置き換えます（併用したいLoRAをすべて列挙してください）。プリセットのLoRAを今回だけすべて外す場合は`--no-lora`を指定します。

### 公式モデル・公式LoRAの追加取得（`download.sh`）

セットアップ完了後に別の公式Turboモデルや公式LoRAを追加取得する場合は`download.sh`を使います。取得可能な公式ファイル名の一覧は`bash download.sh --help`で確認できます。

```bash
bash download.sh --model anima-turbo-v1.2.safetensors
bash download.sh --lora anima-highres-aesthetic-boost.safetensors \
  --lora anima-rl-v0.1.safetensors
bash download.sh --check
```

`download.sh`は設定JSONを書き換えないため、標準以外のモデルや取得したLoRAを使う際は`check`や`draw`、`save`で明示的に指定してください。

<a id="compatibility"></a>
### 対応モデル・LoRAの技術仕様と制限

- **対応モデル本体**　Animaと同一構造を持つ**BF16形式の`.safetensors`**に対応します。DiTの全テンソルキーは接頭辞なし、`diffusion_model.`、`model.diffusion_model.`のいずれかに統一されている必要があります（保存順は任意。読み込み前にテンソル名・形状・型・バイト数・領域重複・欠損を検査します）。**SDXL等の別アーキテクチャ、GGUF、FP8、チェックポイント一体型ファイルには対応しません。**
- **対応LoRA形式**　DiT、内部の`llm_adapter`、およびQwenの各層に対する**2次元線形層の標準的な低ランク差分**に対応します（公式の`diffusion_model.blocks.…`、`lora_unet_…`、`lora_te_…`等のキーマッピングを認識します。定義は`native/files.h`を参照）。
  - 対応ペア名: `lora_A.weight` / `lora_B.weight`、`lora_down.weight` / `lora_up.weight`、`lora_A.default.weight` / `lora_B.default.weight`、`lora.down.weight` / `lora.up.weight`
  - 対応データ型・ランク: BF16 / FP16 / FP32、rank `1〜1024`、任意のスカラー`.alpha`（省略時は`alpha = rank`）
  - **非対応形式:** DoRA、LoHa、LoKr、畳み込み層向けLoRA、未対応のキーや形状を含むファイルは安全のためエラーで停止します。
- **オンザフライ合成**　各層の推論時に`W + Σ(strength × alpha / rank × B @ A)`を行単位のFP32で計算し、最後にBF16へ丸めます。元の重みファイルを書き換えたり、マージ済みモデル全体をメモリやディスク上に保持したりしません。

---

<a id="presets"></a>
## 3. コマンド体系とプリセット・パーツ分割（区分）

### コマンド早見表

すべての出力PNGと保存プリセットは**新規ファイルの作成のみ**を行い、既存ファイルを上書きしません。各サブコマンドに`--help`を付けるとヘルプを表示します。

| やりたいこと | 実行コマンド |
|---|---|
| 配置済みモデル・LoRA候補の一覧表示 | `bash run.sh models --json` |
| CPU・バイナリ・辞書・重み構造の事前検査 | `bash run.sh check muse.json --json` |
| 画像を生成せず解決後の最終設定を確認 | `bash run.sh draw muse.json "a white fox" --dry-run` |
| 生成条件をプリセットとして新規保存 | `bash run.sh save my.json --config muse.json --cfg 1.5 -n "blurry"` |
| 衣装や背景などのパーツ区分だけを保存 | `bash run.sh save-parts "presets/部屋着.json" --outfit "navy pajamas"` |
| プリセットとプロンプトを指定して生成 | `bash run.sh draw my.json "a red fox" --json` |
| 長文プロンプトをテキストファイルから渡す | `bash run.sh draw my.json --prompt-file examples/winter.txt --json` |
| 複数枚のキューを検査・実行・再開 | `bash run.sh queue examples/queue.json --dry-run --json` |
| プロンプト込みの設定JSONで直接生成 | `bash run.sh`（既定の`config.json`）または`bash run.sh --config examples/fox.json` |
| 生成済みPNGの埋め込み設定を表示 | `bash run.sh --show-metadata output/example.png` |
| 生成済みPNGの設定を使って再生成 | `bash run.sh --from-png output/example.png --json` |

### 設定の読み込みと優先順位

1. **サブコマンド別の読み込み対象**
   - 引数なしの通常実行（`bash run.sh`）は`config.json`を読み込みます（`--config PATH`で変更、`--no-config`で省略可。`--from-png`とは併用不可）。
   - `check`と`draw`は先頭に置いたプリセット名（`draw muse.json "snow"`）または`--config muse.json`のどちらかで対象を指定します（両方は同時に書きません）。`draw`はプリセット内の自由文`prompt`と`output`を無視します。
   - `save`は第1引数が**新しい保存先**、`--config`（または`--from-png`）が**引き継ぎ元**です。自由文の`prompt`と`output`は保存せず、明示した`prompt_parts`は保存します（`save`と`save-parts`では`--json`は使いません）。
2. **値の優先順位**
   - 生成時は **CLI引数 ＞ 環境変数（`MUSE_MODE`・`MUSE_THREADS`・`MUSE_CPUS`） ＞ 読み込んだJSON/PNG設定 ＞ 内蔵既定値** の順に優先されます。
   - `save`では実行マシンの環境変数を取り込まず、`random`、`auto`、CPU自動選択をそのまま維持します。
3. **`--dry-run`と`check`の違い**
   - `--dry-run`はプロンプト結合を含む設定解決の確認のみを行い、重みファイルの存在確認は行いません。モデルやLoRAの存在・構造まで事前に検証するときは必ず`check`を実行してください。

### プロンプトのパーツ分割（区分別プリセット）

キャラクター造形や画風、衣装、背景を4つの区分（`prompt_parts`）に分けて管理できます。生成時は空でない区分を次の順序で半角カンマ＋空白（`, `）で連結します（各区分の前後の空白と末尾カンマは自動で整形されます。区分機能を使わない通常の自由文プロンプトはこの整形を行いません）。

| 連結順 | CLIオプション | ファイル入力オプション | JSON（`prompt_parts`内） | 主な用途 |
|---:|---|---|---|---|
| **1** | `--base` | `--base-file` | `"base"` | キャラクター特徴、画風、固定小物 |
| **2** | `--composition` | `--composition-file` | `"composition"` | 構図、ポーズ、その場のアクション（`draw`の自由文に対応） |
| **3** | `--outfit` | `--outfit-file` | `"outfit"` | 服装、靴、装飾品 |
| **4** | `--background` | `--background-file` | `"background"` | 場所、背景、時間帯・照明 |

#### 衣装・背景パーツの単体保存（`save-parts`）と重ね合わせ（`--parts`）

`save`がモデルやステップ数を含む生成設定全体を保存するのに対し、`save-parts`は指定したプロンプト区分だけを持つ軽量なJSONを作成します。ファイル名には日本語や「・」も使え、親ディレクトリがなければ自動作成されます。

```bash
bash run.sh save-parts "presets/ベース.json" --base "adult woman, short black hair, expressionless, watercolor"
bash run.sh save-parts "presets/基本衣装.json" --outfit "white dress, black shoes"
bash run.sh save-parts "presets/部屋着.json" --outfit "navy pajamas"
bash run.sh save-parts "presets/基本衣装・室内.json" --outfit "white dress, barefoot"
bash run.sh save-parts "presets/リビング.json" --background "sunny living room"
```

作成される`presets/部屋着.json`の中身は`{"prompt_parts":{"outfit":"navy pajamas"}}`だけのシンプルなJSONです。生成時は`--parts`を左から順に重ね、同じ区分があれば右側に指定したファイルで上書きします（`--parts`は`prompt_parts`のみを読み取り、モデルやステップ数は変更しません）。

```bash
bash run.sh draw muse.json "reading a book by the window" \
  --parts "presets/ベース.json" --parts "presets/基本衣装・室内.json" \
  --parts "presets/リビング.json" --replace-base "expressionless=gentle slight smile" \
  -o output/selfie_20261228_morning.png --json
```

上の例では、`adult woman, short black hair, gentle slight smile, watercolor, reading a book by the window, white dress, barefoot, sunny living room`というプロンプトに結合されて生成されます（`--dry-run`で生成前に確認できます）。

#### パーツ操作の細則

- **上書き順序:** ベースとなる`--config`（プリセット）の区分 → `--parts FILE`（指定順） → CLIの直接指定（`--outfit`など） → `--replace-base`の順に適用されます。`save`で`--parts`を併用した場合は、結合後の区分が新しいJSONに直接書き込まれるため、以後元のパーツファイルは不要になります。
- **場面の指定:** 区分使用時に`draw`へ渡す自由文（または`-p` / `--prompt-file`）は2番目の`COMPOSITION`に入ります（そのため`--composition`との同時指定はできません）。固定区分だけで完結する場合は自由文なしでも生成でき、`save`で構図まで固定したいときは`--composition`を使います。
- **特定区分の消去と全解除:** 登録済みの区分を今回だけ外すには`--background ""`のように空文字を渡し、すべての区分を無視して自由文だけで生成するには`--no-parts`を指定します（`save --no-parts`なら生成条件だけを取り出して保存できます）。
- **`--replace-base "変更前=変更後"`:** 最後に`BASE`内の文字列をリテラル置換します（大文字・小文字を区別し、最初の`=`で分割、正規表現は不使用）。一致箇所が0件または2件以上の場合は誤置換を防ぐためエラーで停止します。複数指定した場合は左から順に適用されます。
- **PNGメタデータとの関係:** 生成したPNGには結合後の最終文と適用後の各区分が両方記録されます。`--from-png`に`-p "新しい場面"`を足せば場面だけを差し替えて再生成でき、`save --from-png`では`COMPOSITION`を除いた`BASE`・`OUTFIT`・`BACKGROUND`が次回用プリセットとして保存されます。

---

<a id="queue"></a>
## 4. 複数枚のキュー生成と中断・再開

### キューJSONの構成と実行手順

複数枚の画像を順番に生成したいときは、1つのキューJSONに共通設定とジョブ配列（`jobs`）を記述します。前節のパーツを使った2枚分のキュー（`morning.json`）の例です。

```json
{
  "preset": "muse.json",
  "parts": ["presets/ベース.json", "presets/リビング.json"],
  "jobs": [
    {
      "output": "output/daily/selfie_20261228_morning.png",
      "parts": ["presets/部屋着.json"],
      "prompt": "reading a book by the window"
    },
    {
      "output": "output/daily/selfie_20261228_noon.png",
      "parts": ["presets/基本衣装・室内.json"],
      "prompt": "watering a plant",
      "replace_base": ["expressionless=gentle slight smile"]
    }
  ]
}
```

実行前にプリセットを`check`し、`queue --dry-run`で全ジョブの出力先と結合済みプロンプトを確認してから本実行します。

```bash
bash run.sh check muse.json --json
bash run.sh queue morning.json --dry-run --json | jq '.results[] | [.output, .settings.prompt]'
bash run.sh queue morning.json --json
```

同梱の[`examples/queue.json`](../examples/queue.json)には11枚分のジョブと参照パーツ（`examples/parts/*.json`）が揃っており、`bash run.sh queue examples/queue.json --dry-run --json`ですぐに構造を確認できます。日付だけを変えて別日のキューJSONを作る場合は次のように書けます（中断中のキューを再開するときは書き換えず元のJSONを使ってください）。

```bash
day=20261229
( set -C; jq --arg day "$day" '.jobs[].output |= sub("20261228"; $day)' \
  examples/queue.json > "morning_$day.json" )
```

### キューJSONの指定キー一覧

相対パスはすべて`run.sh`のあるディレクトリ基準です。モデル、LoRA、バックエンド、スレッド数、メタデータ記録の有無は`preset`側で管理します。

| 階層 | キー | 必須 | 内容 |
|---|---|---|---|
| **ルート** | `preset` | 任意 | 共通の生成条件JSON（省略時は`muse.json`） |
| **ルート** | `parts` | 任意 | 全ジョブに共通で適用するパーツJSONパスの配列 |
| **ルート** | `jobs` | **必須** | 1件以上のジョブ配列。先頭から順番に1枚ずつ生成 |
| **`jobs[]`** | `output` | **必須** | 重複しない新規の`.png`出力パス |
| **`jobs[]`** | `preset` | 任意 | このジョブだけ別の生成条件JSONを使用 |
| **`jobs[]`** | `parts` | 任意 | ルートの`parts`の後に重ねるパーツJSONパスの配列 |
| **`jobs[]`** | `prompt_parts` | 任意 | 区分名と文字列のオブジェクト（ファイル指定の`parts`より優先） |
| **`jobs[]`** | `prompt` / `prompt_file` | 条件付 | 自由文またはUTF-8ファイルパス（標準入力`-`は不可。区分がある場合は`COMPOSITION`に入り、区分がない場合は必須） |
| **`jobs[]`** | `replace_base` | 任意 | `BASE`に対する`"変更前=変更後"`文字列の配列（配列順に適用） |
| **`jobs[]`** | `negative_prompt`, `size`, `seed`, `sampler`, `scheduler`, `steps`, `cfg`, `shift` | 任意 | このジョブだけ個別に上書きする生成パラメーター |

### 中断からの状況確認（`--status`）と再開（`--resume`）

```bash
bash run.sh queue morning.json --status --json
bash run.sh queue morning.json --resume --json
```

- **`--status`（状況確認）:** 画像を生成せず、各ジョブの状態（`done` / `pending` / `conflict`）を集計して返します。生成途中の画像はPNG保存が完了するまで未完了として扱われます。
- **`--resume`（再開）:** 完了記録と一致したPNGをスキップし、未完了のジョブだけを実行します。拡散ステップの途中状態は保存しないため、中断時に処理中だった1枚は最初から生成し直します（`seed: "random"`の場合は新しいseedが抽選されます）。同一キューの二重起動はロックにより防止されます。
- **`conflict`による上書き保護:** 通常のキュー実行時に出力先ファイルがすでに存在する場合や、`--resume`時に「別のキューで作られたPNG」「設定条件や計算リビジョンが異なるPNG」「後から書き換え・破損したPNG」が見つかった場合は、`conflict`として停止し既存ファイルを保護します。元の設定に戻すか、変更したジョブに新しい`output`パスを割り当ててください。

#### 完了記録（`.anima-queue/`）の仕組みと注意点

出力先PNGと同じ階層にある隠しディレクトリ`.anima-queue/`に1枚ごとの完了記録を保存し、**キューJSONの絶対パス・解決後の設定・サンプリング／推論リビジョン・出力PNG全体のSHA-256**で照合します。

- 再開が完了するまでは、`.anima-queue/`ディレクトリ、キューJSONのファイル名と場所、出力PNGを移動・削除しないでください。
- 自動選択された論理CPU番号が変わっても、バックエンドとスレッド数が同じなら再開できます（なお、`inference_revision`導入直前の2スレッド完了記録は同じ2スレッド設定に限り照合可能ですが、それ以外の以前のバージョンの記録は`conflict`となるため新しい出力先を指定してください）。
- モデルやLoRAは設定上のパス名で識別します。同じファイル名のまま中身を別モデルに差し替えた場合は、新しいキューと出力先を使ってください。
- 完了記録にはプロンプト本文を保存せず、PNGメタデータとも独立しているため、`metadata: false`（`--no-metadata`）の設定でも再開可能です。出力先にはハードリンクを作成できるLinuxファイルシステムを使用してください。

#### キュー結果JSONの主なキー

| キー | 意味 |
|---|---|
| `ok` | コマンドの成否（`--status`では未完了ジョブが残っていても`conflict`等がなければ`true`） |
| `total`, `completed`, `remaining` | 全ジョブ数、過去の実行分を含む完了数、残りジョブ数 |
| `generated` | 今回の実行で新たに生成した枚数 |
| `results` | ジョブ順の結果配列。`status`は`done`・`pending`・`failed`・`conflict`。完了分には`output`・`seed`・`seconds`・`peak_rss_mib`・`backend`・`threads`・`sha256`などを含む（`seconds`と`peak_rss_mib`はその画像を生成した子プロセス単体の値） |

---

<a id="options"></a>
## 5. サンプラー・CLI全オプション・CPU選択・PNG復元

<a id="samplers"></a>
### サンプラーとスケジューラーの仕様

通常実行、`draw`、`check`、`save`、`--from-png`のすべてで共通の指定を使います。未指定の旧プリセットは`euler`＋`simple`として扱われます。CLIやJSONでは大文字・小文字や空白・ハイフンが正規化されるため、`euler_a`や`"DPM++ 2M SDE"`の表記も使用できます。

| サンプラー（`--sampler`） | 更新アルゴリズム | 実効Nステップあたりのモデル評価回数 |
|---|---|---:|
| `euler`（既定） | 予測した`x0`からFP32で傾きを求めて更新するEuler法 | `N` |
| `euler_ancestral` | フロー用Euler ancestral。減衰させたノイズの一部を`seed + 1`系列の乱数で補う | `N` |
| `heun` | Euler予測点と現在位置の傾きの平均で2次補正（最終ステップのみEuler） | `2N − 1` |
| `dpmpp_2m` | `−log σ`の間隔と直前ステップの予測値を使う2次マルチステップ法（DPM-Solver++ 2M） | `N` |
| `dpmpp_2m_sde` | フロー用の対数信号雑音比・midpoint・`η = 1`・区間別ブラウン運動増分を使う確率的DPM++ 2M | `N` |

> **評価回数とCFG分岐:** CFGが`0`と`1`以外の場合は正負2分岐の`x0`をそれぞれ求めてから合成しますが、上表ではこれを1ステップ分の評価として数えています。追加ノイズを使う手法でも次の`σ`が`0`になる最終ステップではノイズを加算しません。

| スケジューラー（`--scheduler`） | ノイズ量（`σ`列）の決め方 |
|---|---|
| `simple`（既定） | 1000段階の時刻表から上端基準で刻み幅`1000 / N`をステップ番号に掛けて切り捨て、Shiftを適用 |
| `normal` | 上端から下端（時刻`0.001`変換値）を含む等間隔の時刻列にShiftを適用 |
| `sgm_uniform` | 等間隔に分割した時刻列のうち下端を除いてShiftを適用 |
| `karras` | `σ`の7乗根（`ρ = 7`）を等間隔に配置（下端は時刻`0.001`変換値） |
| `exponential` | `log σ`を等間隔に配置（下端は時刻`0.001`変換値） |
| `beta` | `Beta(0.6, 0.6)`分布の分位点を1000段階に丸めてShiftを適用。同一段階が続く重複時刻は1回に集約 |

- **`effective_steps`（実効ステップ数）:** `beta`では重複する時刻段階が1回にまとめられるため、指定した`steps`より実際の更新回数（`effective_steps`）が少なくなる場合があります（例: 1000ステップ指定時は847回）。生成前に`check --json`を実行すると、`effective_steps`、初期ノイズ倍率`initial_sigma`、長さ`effective_steps + 1`の`sigmas`配列を確認できます。
- **Shift変換と境界処理:** 時刻`t`は`shift × t / (1 + (shift − 1) × t)`で変換され、通常は末尾に`0`を追加します（`normal`で下端の再変換値が`0.00001`以下の場合はその値を末尾に使用。`dpmpp_2m_sde`で先頭`σ >= 1`となる場合は対数発散を避けるため時刻`0.9999`の変換値から開始します。極端なShift値でFP32の`σ`が降順にならない場合はエラーで停止します）。

### 全CLIオプション・JSONキー一覧

表の既定値はプログラム内蔵値です。引数なしの`bash run.sh`は`config.json`（固定プロンプト・`seed: 314159`）を、`draw muse.json`は`muse.json`（`"seed": "random"`）を読み込みます。

| CLIオプション | JSONキー | 指定値と既定の動作 |
|---|---|---|
| `--prompt` / `-p` | `prompt` | 空白のみでないプロンプト文字列（区分使用時は`COMPOSITION`に入る） |
| `--prompt-file FILE` | — | UTF-8テキストからプロンプトを読み込む（末尾改行は除去、`--prompt`と併用不可、`-`で標準入力） |
| `--negative-prompt` / `--negative` / `-n` | `negative_prompt` | 避けたい要素（既定は`""`。効かせるには通常`cfg > 1`が必要） |
| `--negative-prompt-file FILE` | — | UTF-8テキストからネガティブプロンプトを読み込む（`-n`と併用不可、`-`で標準入力） |
| `--parts FILE` | — | 指定JSONから`prompt_parts`のみを読み込んで重ねる（複数指定可・後勝ち） |
| `--base`, `--composition`, `--outfit`, `--background` | `prompt_parts.*` | 各パーツ区分の文字列（それぞれ`--<区分名>-file FILE`も使用可、`""`で該当区分を消去） |
| `--replace-base "OLD=NEW"` | — | `BASE`内の文字列をリテラル置換（一意一致のみ・複数指定時は順適用） |
| `--no-parts` | — | すべての区分を無視して自由文のみで生成（`save`時は区分を除外して保存） |
| `--model FILE` | `model` | Anima本体のファイル名またはパス（既定: `anima-turbo-v1.2b.safetensors`） |
| `--text-encoder FILE` | `text_encoder` | テキストエンコーダー（既定: `qwen_3_06b_base.safetensors`） |
| `--vae FILE` | `vae` | 画像VAE（既定: `qwen_image_vae.safetensors`） |
| `--lora FILE[:STRENGTH]` / `--no-lora` | `loras` | 追加LoRAと強度（既定: `[]`。CLI指定時は保存済み一覧を全置換） |
| `--size WIDTHxHEIGHT` | `size` | 出力解像度（各辺16以上。既定: `"512x896"`） |
| `--sampler NAME` | `sampler` | サンプラー名（既定: `"euler"`） |
| `--scheduler NAME` | `scheduler` | スケジューラー名（既定: `"simple"`） |
| `--steps N` | `steps` | ステップ数（`1〜1000`の整数。既定: `8`） |
| `--cfg N` | `cfg` | CFGスケール（`0`以上の数値。既定: `1.0`。`1`は通常側のみ、`0`は負側のみ計算） |
| `--shift N` | `shift` | 時刻シフト値（`0`より大きい数値。既定: `3.0`） |
| `--seed N` / `--seed random` | `seed` | `0〜18446744073709551615`の整数または`"random"`（内蔵既定: `314159`、`muse.json`は`"random"`） |
| `--mode MODE` | `mode` | `exact`（既定）、`fast-safe`、`fast-turbo` |
| `--backend NAME` | `backend` | `auto`（既定）、`avx2`、`avx512` |
| `--threads N` / `--threads auto` | `threads` | 計算並列度（正の整数、全許可CPUを使う`"auto"`、既定最大2本の`null`） |
| `--cpus ID[,ID...]` | `cpus` | 使用する論理CPU番号の固定（JSONでは`[1, 3]`配列、`--threads`と同一指定元での併用不可） |
| `--shared-cfg` / `--no-shared-cfg` | `shared_cfg` | 条件を満たす場合にCFG正負分岐の重み読み込みを共有（既定: `true`） |
| `--metadata` / `--no-metadata` | `metadata` | 出力PNGに生成設定メタデータを埋め込むか（既定: `true`） |
| `--output` / `-o FILE.png` | `output` | 新規の出力PNGパス（`null`または未指定時は`output/日時.png`） |
| `--config FILE` / `--no-config` | — | 設定JSONの明示指定、またはJSON読み込みの省略 |
| `--show-metadata FILE` | — | PNG内の`anima`メタデータJSONを表示して終了 |
| `--from-png FILE` | — | PNGに埋め込まれた設定を読み込んで再生成または`save`（`--config`と併用不可） |
| `--dry-run` | — | 画像を生成せず解決後の設定を表示して終了 |
| `--json` | — | 結果を1行JSONで標準出力へ出力（`save`と`save-parts`を除く） |
| `--help` / `-h` | — | CLIヘルプを表示 |

> **標準入力と長文プロンプト:** `--prompt-file -`、`--negative-prompt-file -`、`--<区分名>-file -`のうち、1回の実行で標準入力（`-`）を使えるのは1項目だけです。長文プロンプトはT5の512トークンを超えても末尾まで分割・処理されます。

<a id="execution-modes"></a>
### 実行モード・CPU選択・メモリ計測の仕様

- **実行モード（`--mode`）:**
  - `exact`（既定）: BF16の重みに追加の量子化を行いません。
  - `fast-safe`: DiTブロック2〜25のMLPを量子化して計算します（AVX2ではW8A7、AVX-512 VNNIではW8A8）。
  - `fast-turbo`: ブロック2〜25のMLPに加え、同範囲のAttention投影も量子化します。
- **命令セット自動選択（`--backend auto`）:** CPUがAVX-512の`F`・`BW`・`VL`・`DQ`・`BF16`（`fast-safe` / `fast-turbo`ではさらに`VNNI`）をすべて備えていれば`avx512`を、それ以外は`avx2`（AVX2＋FMA）を選択します。
- **CPU並列度とアフィニティ（`--threads` / `--cpus`）:**
  - 両方未指定（`null`）の場合は、LinuxのCPU affinity範囲内からできるだけL2キャッシュを共有しない論理CPUを最大2本自動選択します（`--threads auto`はaffinity内の全論理CPUを使用。cgroupのCPU時間クォータ自体は推定しません）。
  - `threads`はoneDNN・oneMKL・OpenMPの計算並列度であり、プロセス全体を選択した論理CPUにバインドします。`exact`では同一バックエンド内の2スレッドを基準にQwen行列積とVAE畳み込みの丸めを調整しています。開発・検証の基準はAMD環境です。Intel環境ではスレッド数によって結果が変わる場合があり、bit一致は保証しません。[検証範囲](VALIDATION.md#cpu-reproducibility)
- **解像度の端数処理とCFG重み共有:**
  - 各辺16以上の任意のサイズを指定でき、内部では16の倍数に切り上げて描画してから中央を指定サイズに切り出します（画像トークン数は`切り上げ幅/16 × 切り上げ高さ/16`）。
  - AVX-512の`exact`かつ画像トークン数が`1,792`（512×896など）でCFGが`0`・`1`以外の場合は、通常側と負側で重み読み込みを自動共有します。ピークメモリを抑えたい場合は`--no-shared-cfg`を指定すると正負を順番に処理します。
- **`seconds`と`peak_rss_mib`の範囲:** `seconds`はトークン化・重み読み込み・LoRA適用・DiT・VAE・PNG保存の合計秒数です（事前`check`は含みません）。`peak_rss_mib`は生成プロセス`bin/anima`単体の最大常駐メモリであり、推論前に終了する別プロセスの`bin/anima-tokens`やOSのページキャッシュは加算されません。

<a id="png-restore"></a>
### PNGメタデータからの確認と再生成

```bash
bash run.sh --show-metadata output/example.png
bash run.sh check --from-png output/example.png --json
bash run.sh --from-png output/example.png --json
bash run.sh save reusable.json --from-png output/example.png --seed random --backend auto
```

出力PNGのiTXtチャンク`anima`には、プロンプト、実際のseed、サンプラー、`sigmas`、重みファイル名、LoRAの順序と強度、トークン数、`inference_revision`（現行`2`）、`sampling_revision`（現行`2`）などが記録されます（`manifest_sha256`は公式マニフェスト上の期待値であり、実行時の全重み再ハッシュ値ではありません）。

- `--from-png`は元の端末固有の`output`パスと論理CPU番号（`cpus`）を再利用せず、スレッド本数（`threads`）のみを引き継ぎます。コア数が少ない環境で再生成する場合は`--threads 2`などで上書きしてください。
- 標準フォルダ外（サブフォルダや絶対パス）のモデル・LoRAはプライバシー保護のためフルパスをPNGに埋め込みません。再生成時は`--model`や全`--lora`（元の順序）を引数で再指定してください。
- 旧バージョンで生成したPNGも読み込めますが、現行の計算方式（リビジョン2）で再計算するため、特に旧1スレッド生成画像などは以前と画素が変わる場合があります。`--no-metadata`で出力したPNGからは設定を復元できません。

---

<a id="troubleshooting"></a>
## 6. 症状別トラブルシューティング

| 症状・メッセージ | 主な原因 | 確認・対処手順 |
|---|---|---|
| **ネガティブプロンプトが効かない／標準エラーにCFG警告が出る** | `cfg`が既定の`1.0`のままになっている | CFG 1では通常側のみを計算します。ネガティブプロンプトを反映させるには`--cfg 1.5 -n "blurry, low quality"`のようにCFGを1より大きくして`check`・`draw`・`save`に渡してください。 |
| **`Missing tokenizer files`と表示される** | `setup.sh --runtime-only`等によりQwen/T5用辞書4ファイルが未取得 | `bash download.sh --tokenizer-only`を実行して辞書データを取得し、再度`check`を実行します（QwenやVAEも未取得なら`bash setup.sh --shared-only`）。 |
| **モデルやLoRAが見つからない／形式エラーで停止する** | 拡張子`.safetensors`の省略、パス基準の違い、非対応形式（FP8/GGUF/DoRA等） | 1. `bash run.sh models`で実ファイル名を確認し、`.safetensors`まで正確に指定<br>2. サブフォルダは`run.sh`からの相対パスで指定<br>3. [対応形式](#compatibility)（BF16のAnima本体・2次元線形層の標準LoRA）を確認 |
| **ダウンロードが途中で切れた／`Wrong size`やSHA-256不一致が出る** | 通信中断、または不完全・別バージョンの同名ファイルが既に置かれている | 途中終了（`.part`）は同じ`setup.sh`または`download.sh`の再実行で再開できます。既存ファイルのサイズ・ハッシュ不一致で止まる場合は、該当ファイルを別名で退避してから再取得してください。 |
| **出力先やプリセットが既に存在すると出て停止する** | 上書き防止仕様（既存PNGやJSONは保護される） | `-o output/new_name.png`で新しい出力名を指定するか、プリセットを別名で`save`してください。 |
| **キュー再開（`--resume`）で`conflict`になる** | 出力先に別条件・別キュー・旧リビジョン・改変済みのPNGが存在する | 既存のPNGは削除せず、元のキュー設定に戻すか、設定を変えたジョブの`output`を新しいファイル名に変更してください。 |
| **利用できないCPU本数・番号でエラーになる** | PNGやプリセットの`threads` / `cpus`が現在のVMの許可CPU数を超えている | `check`と生成時に`--threads 2`（論理CPU1本なら`--threads 1`）または`--threads auto`を指定して上書きしてください。 |
| **メモリ不足（OOM）が発生する** | 複数生成の同時実行、高解像度、長文、CFG>1での重み共有 | 同時実行を避け、解像度・文章長・LoRA本数を見直します。AVX-512の`exact`でCFG>1の場合は`--no-shared-cfg`を付けるとピークメモリを抑えられます。 |
| **配布済み重みの整合性をまとめて確認したい** | ファイル破損や配置漏れの切り分け | `bash download.sh --check`を実行します（`--shared-only`や`--model anima-turbo-v1.2.safetensors`等で対象を絞ることも可能）。 |

### 出力ファイル公開時のご注意

既定の設定（`metadata: true`）で生成したPNGファイルには、入力したプロンプト、ネガティブプロンプト、使用モデル・LoRAのファイル名、生成条件がiTXtメタデータとして埋め込まれます。SNSや外部へ公開する際は、`bash run.sh --show-metadata FILE.png`で内容を確認するか、生成時に`--no-metadata`を指定してください。
