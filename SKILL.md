---
name: anima-muse
description: "Anima-MuseでCPU画像生成、モデルとLoRAの選択、区分別プリセット、複数枚のキューと再開、PNGからの再生成を行う。Animaのプリセットとプロンプトを使う依頼にも対応する。"
---

# Anima-Muse

画像生成にはビルド済みの[`Anima-Muse.zip`](https://github.com/k4t4r1/Anima-Muse/releases/latest/download/Anima-Muse.zip)を使う。展開済みなら再取得せず、このファイルと同じディレクトリで`bash run.sh`を実行する。初回は`setup.sh`で[計算ライブラリ](THIRD_PARTY.md#runtime-libraries)と必要なデータを準備する（ソースチェックアウトの場合は先に[ビルド手順](docs/BUILD.md)を実行する）。初回準備が済んでいれば`check`から始める。

## 初回の準備

- **標準の重み（`anima-turbo-v1.2b.safetensors`、`qwen_3_06b_base.safetensors`、`qwen_image_vae.safetensors`）が手元にある場合も、`models/`に配置またはリンクして通常の`bash setup.sh`を実行する。** 既存ファイルはサイズとSHA-256を検査し、不足分だけを取得する（不一致時は上書きせず停止する）。
- 手持ちの別モデルを使い標準のTurbo v1.2b本体を取得しない場合は`bash setup.sh --shared-only`。本体・Qwen・VAEの3点があり辞書4ファイルが未確認なら`bash setup.sh --tokenizer-only`を実行する。
- **`--runtime-only`は重み3点に加えてQwen/T5用の辞書データ4ファイルも揃っているときだけ使う。** 同梱の`bin/anima-tokens`は実行バイナリであり、辞書の有無は`bash download.sh --check --tokenizer-only`で確認する。`Missing tokenizer files`が出たら`bash download.sh --tokenizer-only`を実行してから元の`check`を再実行する。不一致の既存ファイルは自動削除しない。[詳細](docs/REFERENCE.md#setup)

## 生成前に確認すること

- サンプラー、スケジューラー、ステップ数の既定値は`euler`＋`simple`、8ステップ。変更依頼がある項目だけを`--sampler dpmpp_2m --scheduler karras --steps 12`のように上書きし、`save`・`check`・`draw`で揃える。`beta`で`effective_steps`が`steps`より少ない場合は両方を伝える。[仕様一覧](docs/REFERENCE.md#samplers)
- **既定のCFG 1ではネガティブプロンプトは無効。** 効かせるには`--cfg 1.5 -n "blurry, low quality"`のようにCFGを1より大きくして`check`と`draw`の両方に渡す。ユーザーが明示したCFG値は勝手に変更しない。
- [Museでの実測例](README.md#muse-timing)（個人モデル、512×896、`exact`、AVX-512・2スレッド）は4ステップで5分00秒（ピークRSS 174.6MiB）、8ステップで9分12秒（175MiB）。環境や文章長で変動するため固定タイムアウト値には使わない。

## 依頼に合う操作を選ぶ

- **単発生成:** 指定されたプリセット（未指定なら`muse.json`）を使う。毎回の`save`登録は不要。
- **パーツ区分だけの登録:** `bash run.sh save-parts "presets/部屋着.json" --outfit "navy pajamas"`を実行する（ファイル名がプリセット名）。生成時は`--parts`で重ねられ、同じ区分は後に指定したファイルを優先する。
- **生成条件の登録のみ:** `bash run.sh save my.json --config muse.json`に変更引数を付けて保存し、`check`の結果と保存先を返して終了する（`save`と`save-parts`には`--json`を付けない。自由文の`prompt`と`output`は保存されず、既存ファイルと同名なら別名にする）。
- **モデルとLoRAの指定:** `bash run.sh models --json`の`role`と`file`を照合し、`.safetensors`まで含めた実ファイル名で指定する。`--lora`は保存済み一覧を全置換するため併用分をすべて列挙する。指定されたモデルやLoRAを勝手に変更・除外しない。[対応形式](docs/REFERENCE.md#models)
- **キャラクター・衣装の固定:** `BASE → COMPOSITION → OUTFIT → BACKGROUND`の区分分割を使う。`--base`や`--outfit`を登録しておき、生成時は場面だけを標準入力で渡す。一時的な表情変更は`--replace-base "expressionless=gentle slight smile"`（一意一致のみ）、全区分の無効化は`--no-parts`を使う。[詳細](MUSE.md)

## 検査して生成する

`check`と`draw`には同じプリセットと同じ追加オプションを渡す（`--config muse.json`形式も可）。

```bash
bash run.sh check muse.json --json
```

終了コード`0`と`ok == true`、およびCPU上限に対する`threads`と`cpus`を確認する（既定は最大2本。2スレッド上限がある環境では復元時も含め必要に応じて`--threads 2`を指定し、全論理CPU使用の指示時は`--threads auto`を使う）。

```bash
bash run.sh draw muse.json --prompt-file - --json
```

プロンプトはシェル引数に埋め込まず、UTF-8で標準入力に渡して閉じる（単発の出力パス指定は`-o output/selfie_20261228_morning.png`）。進捗は標準エラーの`Encoding prompt` → `Step 1/8`〜`Step 8/8` → `Decoding PNG`で追い、標準エラーをJSON出力に混ぜない。完了後は標準出力JSONの`output`が指すPNGの存在を確認して提示する（計測依頼には`seed`、`seconds`、`peak_rss_mib`、`backend`、`threads`を添える）。

## 複数枚のキュー生成と再開

- [`examples/queue.json`](examples/queue.json)を参考に専用JSONを作成し、プリセットの`check`と`bash run.sh queue morning.json --dry-run --json`で全ジョブを確認してから`bash run.sh queue morning.json --json`で順番に生成する。
- 中断時は同じJSONで`--status --json`を確認し、停止済みなら`--resume --json`で未完了分を再開する。`.anima-queue/`を保持し、`conflict`発生時も既存のPNGは削除しない。[キュー仕様](docs/REFERENCE.md#queue)

## PNGからの再利用

- 再生成は`bash run.sh check --from-png output/example.png --json`で検査し、同条件で`bash run.sh --from-png output/example.png --json`を実行する（以前のバージョンで生成したPNGは現行計算方式で再生成されるため元の画像と画素差が出る場合がある）。
- 画素一致が目的ならモデル、LoRAの順序と強度、seed、サンプラー、スケジューラー、ステップ数、Shift、CFG、モード、バックエンドを揃える。現行`exact`は各バックエンド内の2スレッドを基準とし`--threads`を変更できるが、AVX2とAVX-512の間では画素差が出る。開発・検証の基準はAMD環境のため、Intel環境では`exact`でもbit一致を保証しない。[検証結果](docs/VALIDATION.md#cpu-reproducibility)
