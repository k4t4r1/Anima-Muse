# Muse・外部プログラム連携ガイド

[トップ（README）](README.md) · [エージェント用Skill定義](SKILL.md) · [ユーザーガイド・全オプション](docs/REFERENCE.md) · [実測データ・再現性検証](docs/VALIDATION.md)

Meta Museや外部スクリプトからAnima-Museを安全に自動呼び出しするための運用手順です。各パラメーターの詳細仕様やサンプラーの数式は[ユーザーガイド（`docs/REFERENCE.md`）](docs/REFERENCE.md)を参照してください。

## 1. 配布物の準備と初回セットアップの判定

画像生成には[GitHub Releases](https://github.com/k4t4r1/Anima-Muse/releases/latest)の**[`Anima-Muse.zip`](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)**だけを展開します（展開済みなら再取得は不要です。`Dependency-sources.zip`は開発者向けであり、「Source code」から始める場合は先に[ビルド](docs/BUILD.md)が必要です）。

作業ディレクトリは`run.sh`のある`anima-muse/`です。ビルド済みZIPではコンパイラやPythonは不要です。

- **標準モデルを使う（手元に重みがある場合も含む）:** 重みがあれば先に`models/`へ配置またはリンクしてから、通常の`bash setup.sh`を実行します。既存ファイルのサイズとSHA-256を検査し、不足分だけを取得します。
- **手持ちの別モデルを使い、標準のTurbo v1.2b本体を取得しない:** `bash setup.sh --shared-only`で計算ライブラリ・辞書4ファイル・Qwen・VAEだけを準備し、本体を`models/`に置きます。
- **本体・Qwen・VAEの3点があり、辞書4ファイルが未確認:** `bash setup.sh --tokenizer-only`で計算ライブラリと辞書4ファイルを準備します。
- **重み3点と辞書4ファイルがすべて揃っている:** `bash download.sh --check --tokenizer-only`が成功することを確認したうえで、`bash setup.sh --runtime-only`を実行します（`bin/anima-tokens`だけでは辞書は揃いません）。
- **検査時の不足エラー対処:** `check`で`Missing tokenizer files`が出たら`bash download.sh --tokenizer-only`を実行し、QwenやVAEも不足していれば`bash setup.sh --shared-only`を実行してから同じ`check`を再試行します。`Invalid or unreadable`やハッシュ不一致が出た場合は権限とパスを確認し、**ユーザーの既存ファイルを勝手に削除しないでください。**

---

## 2. 依頼内容に合う実行フローの選び方

| 依頼の種類 | 最初に行うこと | 完了・返却の基準 |
|---|---|---|
| **プロンプトから1枚生成** | 指定プリセット（未指定なら`muse.json`）を選択 | `check`通過後に`draw`で生成し、`output`のPNGパスと`seed`を返す |
| **衣装・背景パーツの作り置き** | `save-parts "presets/名前.json"`で指定区分のみ登録 | 保存したファイル名と登録区分を返して終了（画像は生成しない） |
| **生成条件の新規登録のみ** | `save`で新しいプリセットJSONを作成 | 新しいJSONを`check`し、保存先と検査結果を返して終了 |
| **条件を登録してすぐ生成** | `save`で新JSONを作成して選択 | その新JSONを`check`と`draw`の両方に渡して生成 |
| **今回だけ設定を変えて生成** | 元のプリセットを選択 | 再登録はせず、`check`と`draw`の両方に同じ上書き引数を渡す |
| **複数枚のまとめて生成** | [キューJSON](#queue-automation)を作成して`--dry-run`で確認 | 全件のプリセット検査後に実行し、完了数・残り件数・出力先を返す |
| **過去の生成PNGを再利用** | [`--from-png`](#png-automation)で検査または設定保存 | 同一条件で再生成するか、`save --from-png`でプリセット化する |

---

## 3. 単発生成の安全な呼び出し手順

### 標準入力からのプロンプト受け渡し

ユーザーのプロンプト文字列はシェルの引数に直接埋め込まず、`--prompt-file -`を使ってUTF-8で標準入力へ渡してからストリームを閉じます。`check`と`draw`には必ず同じプリセットと同じ追加オプション（`opts`）を揃えて渡してください。

```bash
set -euo pipefail
preset=muse.json
prompt='a snow-covered village at sunrise'
opts=()

bash run.sh check "$preset" "${opts[@]}" --json | jq -e '.ok == true' >/dev/null
result=$(printf '%s' "$prompt" | bash run.sh draw "$preset" --prompt-file - "${opts[@]}" --json)
file=$(jq -er '.output' <<< "$result")
test -s "$file"
printf '%s\n' "$result"
```

- **引数の書き方:** `check muse.json` / `draw muse.json`のほか、`check --config muse.json` / `draw --config muse.json`も使えます。引数なしで`bash run.sh`を起動すると`config.json`の固定プロンプトが使われるため、依頼プロンプトの生成には必ず`draw`を使います。単発生成で出力ファイル名の指定がある場合は`-o output/selfie_20261228_morning.png`を追加します。
- **ネガティブプロンプトとCFG 1の注意:** `muse.json`の既定値はCFG 1（Turbo v1.2b、512×896、`euler`＋`simple`、8ステップ、Shift 3、ランダムseed、`exact`、最大2スレッド）です。**CFG 1ではネガティブプロンプトが無効になります。** 空でない`-n`を指定すると`check`が標準エラーに警告を出しますが、終了コード自体は0になります。ネガティブを効かせる依頼では`opts=(--cfg 1.5 -n "blurry, low quality")`のようにCFGも1より大きく設定してください（ユーザーがCFG値を明示している場合は勝手に変更しないでください）。
- **サンプラー変更時:** 依頼された項目だけを`opts=(--sampler dpmpp_2m --scheduler karras --steps 12)`のように指定します。`heun`は8ステップで15回モデルを評価するため進捗表示の間隔が長くなり、`beta`では重複時刻の集約により`effective_steps`が`steps`より少なくなる場合があります。[全選択肢の仕様](docs/REFERENCE.md#samplers)

### 進捗監視と結果JSONの読み取り

[Museでの実測例](README.md#muse-timing)（個人モデル、512×896、`exact`、AVX-512・2スレッド）では、4ステップで5分00秒（ピークRSS 174.6MiB）、8ステップで9分12秒（175MiB）でした。CPU負荷や文章長、CFGによっては10分以上かかるため、**短い無出力時間だけでハングアップと判断して再実行しないでください。**

| 出力先 | 内容と扱い方 |
|---|---|
| **標準エラー（`stderr`）** | `Encoding prompt`（トークン化・テキスト処理） → `Step 1/8`〜`Step 8/8`（各拡散ステップ開始） → `Decoding PNG`（VAE復号・保存完了まで待機）の順に進捗と警告が出ます。パイプ接続時は詰まらないよう待機中も読み取るかログへ流してください。 |
| **標準出力（`stdout`）** | `--json`指定時は完了後に1行のJSONだけが出力されます。標準エラーを混ぜないでください。 |

終了コード`0`を確認したら、ディレクトリ内の更新日時順ではなく、**標準出力JSONの`output`キーが指す絶対パスのPNGファイル**が存在することを確認して返却します。

| 主な返却キー | 内容 |
|---|---|
| `output`, `seed` | 生成されたPNGの絶対パス、実際に使われたseed |
| `sampler`, `scheduler`, `steps`, `effective_steps` | 指定したサンプリング条件と実際の更新回数 |
| `model`, `loras`, `size` | 使用したモデル名、各LoRAのファイル名・強度・適用対象数（`targets`）、出力解像度 |
| `backend`, `mode`, `threads`, `cpus` | 実際に選択された命令セット、実行モード、並列スレッド数、論理CPU番号 |
| `seconds`, `peak_rss_mib` | トークン化からPNG保存までの秒数、生成プロセス単体のピークRSS（MiB） |

---

## 4. プリセット登録・パーツ分割・LoRA引き継ぎ

### 生成条件の新規登録とLoRA設定

登録前に`bash run.sh models --json`を実行し、`role`が`"model"`または`"lora"`の項目から正確な`file`名（`.safetensors`付き）を確認します。`save`実行時は`--json`を付けず、既存ファイルと同名の場合は別名を選びます。

```bash
bash run.sh models --json
bash run.sh save my.json --config muse.json \
  --model anima-turbo-v1.2b.safetensors \
  --size 512x896 --steps 8 --cfg 1.5 --shift 3 \
  --seed random --mode exact -n "blurry, low quality"
bash run.sh check my.json --json
```

既存プリセットにLoRAを追加・変更して別名保存する場合は、`--lora`が一覧全体を置き換える点に注意し、残したいLoRAも順番どおりすべて列挙します（全解除は`--no-lora`）。

```bash
bash run.sh save my-lora.json --config my.json \
  --lora anima-highres-aesthetic-boost.safetensors:0.7 \
  --lora anima-rl-v0.1.safetensors:0.3
bash run.sh check my-lora.json --json
```

### キャラクター固定と名前付きパーツ（`save-parts`）

キャラクターや衣装を固定する場合は、`BASE → COMPOSITION（場面） → OUTFIT → BACKGROUND`のパーツ分割を使います。登録済みの`BASE`や`OUTFIT`の文言を場面プロンプト側に重複して書かないでください。

```bash
# 衣装・背景パーツだけを日本語名で登録する場合
bash run.sh save-parts "presets/部屋着.json" --outfit "navy pajamas"
bash run.sh save-parts "presets/寝室.json" --background "bedroom"

# 固定プリセット＋今回だけの表情置換・パーツ重ね合わせで生成する場合
scene='upper body, waving'
opts=(--parts "presets/部屋着.json" --replace-base 'expressionless=gentle slight smile' --background 'snowy forest')
bash run.sh check portrait.json "${opts[@]}" --json
printf '%s' "$scene" | bash run.sh draw portrait.json "${opts[@]}" --prompt-file - --json
```

すべての区分を外して自由文全体を渡すときだけ`opts=(--no-parts)`を使います。[パーツ結合と置換の仕様](docs/REFERENCE.md#presets)

---

<a id="queue-automation"></a>
## 5. 複数枚のキュー生成と中断再開

1. [`examples/queue.json`](examples/queue.json)を参考に、依頼ごとの新しいキューJSONを作成します。共通の`preset`や`parts`をルートに置き、各`jobs[]`に一意の`output`パス、場面の`prompt`、個別の`parts`等を設定します（ユーザー入力文字列は必ずJSONとして適切にエスケープしてください）。
2. 使用するプリセットを`check`し、`queue --dry-run --json`で全件の件数・結合プロンプト・スレッド数・出力パスを検査してから本実行します。
3. セッション再接続時や中断後は、再実行する前に同じJSONで`--status --json`を確認します。実行中なら完了を待ち、停止していれば`--resume --json`で未完了分だけを再開します。

```bash
bash run.sh queue morning.json --dry-run --json
bash run.sh queue morning.json --json

# 中断後の確認と再開
bash run.sh queue morning.json --status --json
bash run.sh queue morning.json --resume --json
```

終了コード`0`・`ok == true`・`remaining == 0`で全件完了を確認します（`generated`が今回生成した枚数、`completed`が過去完了分を含む累計です）。出力先の`.anima-queue/`は削除しないでください。`conflict`が出た場合は既存PNGを保護するための停止なので、**既存PNGを削除せず**条件または新規出力パスを確認します。[キューJSONの全キー仕様](docs/REFERENCE.md#queue)

---

<a id="png-automation"></a>
## 6. CPU上限・再現性・PNGからの復元

- **CPUスレッド上限の遵守:** 2スレッド上限がある環境では、`muse.json`の既定（最大2本）がそのまま使えます。環境変数や既存プリセット、復元元のPNGが上限を超える場合は、`check`と生成の両方に`--threads 2`（論理CPU1本なら`--threads 1`）を明示します。全論理CPUを使う指示があるときだけ`--threads auto`を使います。
- **再現性の条件:** 同一画像を再現するにはモデル、LoRAの順序と強度、seed、サンプラー、スケジューラー、ステップ数、CFG、Shift、実行モード、CPUバックエンドを揃えます。現行v1.0.0（`inference_revision: 2` / `sampling_revision: 2`）の`exact`は同一バックエンド内の2スレッドを基準としており、検証したAMD環境では1〜5スレッドで画素一致を確認しています。AVX2とAVX-512の間や以前のバージョンで生成したPNGとの比較では画素差が出る場合があります。
- **Intel環境でのbit一致は保証しません。** 開発・検証の基準はAMD環境です。[CPUごとの検証範囲](docs/VALIDATION.md#cpu-reproducibility)
- **PNGからの復元手順:**

```bash
# 同じ設定・同じプロンプトで再生成する
bash run.sh --show-metadata output/example.png
bash run.sh check --from-png output/example.png --threads 2 --json
bash run.sh --from-png output/example.png --threads 2 --json

# 別のプロンプトで使い回すためにプリセットJSONとして保存する
bash run.sh save from-png.json --from-png output/example.png --seed random --backend auto --threads 2
bash run.sh check from-png.json --json
```

標準フォルダ外のモデルや外部LoRAを使っていたPNGではパスが省略されているため、元の順序で`--model`や`--lora`を再指定します。`--no-metadata`で生成されたPNGからは復元できません。

---

## 7. エラー発生時の行動原則

| 状況 | 取るべき対応 |
|---|---|
| 保存先JSONや出力先PNGがすでに存在する | 既存ファイルを削除・上書きせず、再利用なら`check`へ進み、新規保存なら別名を指定する |
| 指定されたモデルやLoRAが見つからない | `models --json`の結果と照合して不足ファイル名をユーザーへ伝える。**勝手に別モデルへ切り替えたりLoRAを外したりしない** |
| モードやスレッド数が想定と異なる | CLI ＞ 環境変数（`MUSE_*`） ＞ プリセット ＞ 内蔵値の優先順を確認する（`save`は環境変数を取り込まない） |
| 元のCPUバックエンドを実行機で使えない | 完全一致が必要な依頼なら実行不可である旨を伝え、互換優先で別バックエンドを使う場合は画素差が出ることを事前に明示する |
| `check`や生成がエラーで停止した | 同じ条件での闇雲なリトライは行わず、終了コードと標準エラーの要点を伝える。[トラブルシューティング表](docs/REFERENCE.md#troubleshooting)も参照 |
