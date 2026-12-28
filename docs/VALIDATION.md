# 実測データ・スレッド再現性検証総覧

[トップ（README）](../README.md) · [ユーザーガイド](REFERENCE.md) · [ComfyUIとの比較検証](COMFY.md) · [ビルドとテスト手順](BUILD.md)

Anima-Muse v1.0.0における[1〜5スレッド間の画素一致検証（全70枚＋実寸再生成）](#thread-parity)、[AVX2とAVX-512の生成時間・ピークRSS比較](#backend-speed)、[公式Turbo 3モデル作例のRGBハッシュ](#gallery-hashes)、[サンプラー・区分プリセット・キュー再開・トークナイザーの検証](#features-validation)、および[旧実装（Python / LibTorch）や修正前ビルドとの比較記録](#legacy-comparison)をまとめています。

> **主な計測環境**　Linux x86-64（Debian 13）、AMD EPYC 9V74（許可論理CPU 5本・CPU時間4コア相当）、`anima-turbo-v1.2b.safetensors`＋`qwen_3_06b_base.safetensors`＋`qwen_image_vae.safetensors`、LoRAなし、`exact`モード（AVX2は同一VM上で`--backend avx2`を明示指定）。

<a id="cpu-reproducibility"></a>
### CPUによるbit一致の検証範囲

Anima-MuseはAMD環境を基準に開発・検証しています。**Intel環境でのbit一致は、`exact`モードでも保証しません。**以下の画素一致の結果は、記載したCPUと生成条件で確認したものです。

Intel Xeon 6973P-Cで[スレッド数の比較テスト](../tests/thread-kernels.cpp)を実行したところ、AVX2でQwenの行列積（`M=49, N=1024, K=1024`）の出力が1スレッドと2スレッドで一致しませんでした。このテストは合成入力を使って中間値を比較しています。この条件で最終画像のRGBに差が出るかは未確認です。

### 共通の計測ルールと指標の見方

- **画素一致の判定方法:** PNGの圧縮率やスレッド数等の埋め込みメタデータ差を除き、展開した8bit RGB生データ（512×896なら全`1,376,256`バイト）の全バイト比較およびSHA-256で判定しています。
- **生成時間（`seconds`）:** トークン化、重みの読み込み、LoRA反映、テキストエンコーダー、DiT、VAE、PNG保存までの合計秒数です。CLI起動や事前の`check`は含みません。各数値は記載条件での1回の観測値であり、並行処理の有無やCPU負荷、プロンプト長によって変動します。
- **メモリ（`peak_rss_mib`）:** 生成プロセス（`bin/anima`）単体の最大常駐メモリ（Peak RSS）です。推論前に終了する別プロセスのトークナイザー（`bin/anima-tokens`）のRSSやOSのページキャッシュは加算されません。VM全体で必要な物理RAM容量や、512MiB上限環境での動作保証を意味する値ではありません。

---

<a id="thread-parity"></a>
## 1. スレッド数を変えたときの画素一致（1T〜5T）

**AVX2とAVX-512のそれぞれで、1〜5スレッド（1T〜5T）の全70枚が、同一バックエンドの2スレッド（2T）基準画像と展開RGBで全画素一致しました。**

推論方式の更新直前ビルド（`sampling_revision: 2`・`inference_revision`未記録）の2Tで基準画像を生成し、現行v1.0.0（`inference_revision: 2`）の1T〜5T出力と8bit RGB全バイトを照合した結果です。

| バックエンド | 修正前の1T | 現行v1.0.0の1T | 2T | 3T | 4T | 5T |
|---|---:|---:|---:|---:|---:|---:|
| **AVX2** | 1/6 | **7/7** | **7/7** | **7/7** | **7/7** | **7/7** |
| **AVX-512 BF16** | 3/6 | **7/7** | **7/7** | **7/7** | **7/7** | **7/7** |

- **テスト条件（[`tests/thread-cases.json`](../tests/thread-cases.json)）:** 条件`R`および`A〜E`の6条件に、Qwenが19トークンになる長めの入力`F`を加えた計7条件です（解像度80〜144px、2〜5ステップ、全5サンプラー・全6スケジューラー、CFG 1.5のネガティブ分岐、32bit超のseedを網羅）。小画像の一部と512×896の1Tは長文端数処理の追加前ビルドで計測していますが、いずれも12トークン以下で該当分岐を通らない条件であり、`F`は最終ビルドで計測しています。
- **実寸（512×896・8ステップ）での再現:** 同梱の白い狐（[`docs/images/fox.png`](images/fox.png)と同条件、`DPM++ 2M SDE`＋`karras`、8ステップ、CFG 1、Shift 3、seed `2026`）をAVX-512の1Tと5TでPNGから再生成し、どちらも2T基準画像の全`1,376,256`バイトと完全一致しました。

| 512×896の実寸再生成（並行試験中の各1回計測） | 生成時間 | ピークRSS | 展開RGBのSHA-256 |
|---|---:|---:|---|
| AVX-512 BF16・1T | 8分56.1秒 | 196.5MiB | `88b6347178213ce5a3a834da4e2feb33d2c40a4161cfdf5afb4b0e3a30dfa346` |
| AVX-512 BF16・5T | 5分45.7秒 | 204.0MiB | `88b6347178213ce5a3a834da4e2feb33d2c40a4161cfdf5afb4b0e3a30dfa346` |

### 修正内容と照合範囲

- **実装上の修正点:** 2Tの計算結果は一切変えず、AVX2では1T時のみVAEの1×1畳み込みで別実装に分岐していた箇所を統一し、AVX-512ではQwenのFP32行列積で入力行数に応じた末尾端数行の分割処理を揃えました。
- **合成カーネル単体検査:** 重みを使わない合成入力でQwenの5形状×61通りの入力長とVAEの11形状を1〜16ワーカーで検査し、2ワーカー基準に対してAVX2・AVX-512それぞれ**4,740/4,740件**すべてで全バイト一致を確認しました（6〜16ワーカーは5論理CPU上でのオーバーサブスクライブ検査です。[実行手順](BUILD.md#thread-tests)）。
- **ComfyUI直接BF16実行との照合:** 条件`R`と`A〜E`の6条件×1T〜5T（各30枚）を、[ComfyUIの各モデルを直接BF16で実行した2T出力](COMFY.md)と照合したところ、**AVX-512は30/30件一致、AVX2は0/30件一致**でした。スレッド再現性は各バックエンドの2Tを基準としているため、AVX2とAVX-512の間では画素差が生じます。また、異なるCPU型番・ライブラリ・別モデル・`fast-safe` / `fast-turbo`での一致は保証対象外です。

---

<a id="backend-speed"></a>
## 2. バックエンド・スレッド数別の生成時間とピークRSS

同一VM上で他テストを動かさず、各条件を1回ずつ順番に単独計測した結果です。2Tは論理CPU `0, 2`、5T（`--threads auto`）は許可された全5論理CPU（CPU時間クォータは4コア相当）を使用しました。

- **共通条件:** Turbo v1.2b（LoRAなし）、プロンプト`"a white fox in the snow"`（ネガティブ空）、512×896、`Euler`＋`simple`、8ステップ、CFG 1、Shift 3、seed `2026`、`exact`。

| バックエンド | スレッド | 生成時間 | ピークRSS | 同一バックエンド2T比 | 2T・5T共通の展開RGB SHA-256 |
|---|---:|---:|---:|---:|---|
| **AVX2** | 2T | 639.373秒 | 232.2MiB | 1.00倍 | `9c8c2908c026f6307b14ed8b45b16235ebfbabd9ee8b73618732219b8f3c695d` |
| **AVX2** | 5T | 312.727秒 | 242.7MiB | 2.04倍 | `9c8c2908c026f6307b14ed8b45b16235ebfbabd9ee8b73618732219b8f3c695d` |
| **AVX-512 BF16** | 2T | 232.363秒 | 199.5MiB | 1.00倍 | `26a70335e253388942b9be86d25af381d63f47f3d2b35030dd17aa0e63279cd3` |
| **AVX-512 BF16** | 5T | 127.895秒 | 202.4MiB | 1.82倍 | `26a70335e253388942b9be86d25af381d63f47f3d2b35030dd17aa0e63279cd3` |

4枚から作られる全6ペアを比較したところ、**同一バックエンド内の2ペア（AVX2の2T対5T、AVX-512の2T対5T）は差分0バイト**でした。一方、**バックエンドが異なる4ペア**はいずれも全458,752画素のうち406,758画素（全`1,376,256`バイト中`1,025,730`バイト）で1チャンネル以上の差があり、RGB値（0〜255）の平均絶対差は`2.00`、最大差は`217`でした。`exact`でもAVX2はFP32のFMA、AVX-512はBF16内積命令を使い畳み込み実装も異なるため、丸めと演算順の差が最終画像に現れます。

### 手元の環境で同じ比較を実行する手順

AVX-512 BF16対応機で両バックエンドの生成時間とRGBハッシュを確認するスクリプトです（2T上限の環境では内側のループを`for threads in 2; do`に変更してください。末尾のRGB抽出のみImageMagickの`convert`を使用します）。

```bash
set -euo pipefail
out=$(mktemp -d output/verify-XXXXXXXX)
for backend in avx512 avx2; do
  for threads in 2 auto; do
    file="$out/$backend-$threads.png"
    bash run.sh draw muse.json 'a white fox in the snow' \
      --backend "$backend" --threads "$threads" --mode exact \
      --size 512x896 --steps 8 --cfg 1 --shift 3 --seed 2026 --json -o "$file"
    printf '%s  ' "$file"
    convert "$file" -depth 8 rgb:- | sha256sum
  done
done
```

---

<a id="gallery-hashes"></a>
## 3. 公式Turbo 3モデル比較作例とMuse実測例

### 公式Turbo 3モデル作例（`examples/snowfox.json`）

[共通設定ファイル](../examples/snowfox.json)（512×896、`Euler`＋`simple`、8ステップ、CFG 1、Shift 2.5、seed `1247266312`、LoRAなし）でモデル本体のみを切り替え、AVX-512 BF16・5T・`exact`で生成した同梱PNGの展開RGBハッシュです。既定のTurbo v1.2bでは、2T指定でも5Tと同一のRGBになることを確認しています。

| モデル | 同梱画像 | 展開したRGBのSHA-256 |
|---|---|---|
| **Turbo v1.1** | [`docs/images/snowfox-v1.1.png`](images/snowfox-v1.1.png) | `3edf081c2c2e2861078e17d02f0372096112de239e214935161882be805101b6` |
| **Turbo v1.2** | [`docs/images/snowfox-v1.2.png`](images/snowfox-v1.2.png) | `48167461b9885f45b6a2c1334ed188860097d50707f633617ec016ab39bccdde` |
| **Turbo v1.2b** | [`docs/images/snowfox-v1.2b.png`](images/snowfox-v1.2b.png) | `dae260f7359fead96fc0efec6a6386df83beed3bd8445afeed10371d8bce1b4d` |

### Meta Museでのステップ数別実測例

Meta Muse上で個人モデル（512×896、`euler`＋`sgm_uniform`、CFG 1、Shift 3、seed `2095113068`、Qwen 244・T5 259トークン、`exact`、AVX-512・2T）を実行した実測では、**4ステップが5分00秒（ピークRSS 174.6MiB）**、**8ステップが9分12秒（ピークRSS 175MiB）**でした。[作例画像と条件表](../README.md#muse-timing)

---

<a id="features-validation"></a>
## 4. サンプラー・区分別プリセット・キュー・トークナイザーの検証

- **サンプラー・PNG再生成・CFG重み共有の一致確認:**
  - モデルを使わない数値テストおよび`tests/smoke.sh`で、5サンプラー×6スケジューラーの全30通り（ステップ数`1, 2, 8, 128, 1000`およびプリセット保存・復元）を検査しています。純正ComfyUIとの全30組照合は[ComfyUIとの比較検証レポート](COMFY.md)を参照してください。
  - 96×128・4ステップ・CFG 1・Shift 3・seed `2026`（AVX-512・2T・`exact`）で、`DPM++ 2M SDE`＋`beta`および`DPM++ 2M SDE`＋`karras`の出力PNGから`--from-png`で再生成したRGBが全画素一致しました（96×128・3ステップの代表6組でも同様にプリセット生成とPNG再生成の一致を確認）。
  - `Heun`＋`beta`（96×128、3ステップ、CFG 1.5、ネガティブ`"fog"`、Shift 3、seed `2026`、AVX-512・2T・`exact`）で、`--shared-cfg`と`--no-shared-cfg`の出力RGBが全画素一致しました。
- **区分別プリセット（`examples/parts.json`）:**
  - Turbo v1.2b、`Euler`＋`sgm_uniform`、4ステップ、CFG 1、Shift 3、seed `2026`、AVX-512・2T・`exact`で`--replace-base "expressionless=gentle slight smile"`と場面追加を行い、96×128にて「区分別指定」「結合済み単一プロンプト」「PNGからの再生成」の3通りすべてでRGBが一致しました（`bash tests/parts.sh`で再現可能）。なお、同条件の512×896（並行試験中の1回計測）は169.5秒・ピークRSS 198.3MiBでした。
- **キューの中断と再開（`examples/queue.json`）:**
  - 11件のキューを64×64・1ステップに変えて2枚保存後に停止し、`--status`で完了2枚・残り9枚を確認後、`--resume`で残り9枚のみが生成されることを確認しました。完了済み2枚はファイル全体のSHA-256が維持され、全件完了後の再`--resume`では新規生成`0`枚でした。二重起動ロック、衣装変更時の`conflict`検知、完了PNG破損時の検知も確認済みです（`bash tests/queue.sh`で再現可能）。
- **トークナイザー・LoRA・外部依存ゼロの実行追跡:**
  - QwenおよびT5のトークンIDを日本語・絵文字・結合文字・特殊トークン・空文字・長文を含む130ケースで検証し、全件一致を確認しました。Qwen 556トークン・T5 926トークンの長文かつ端数解像度（99×131、内部112×144からの切り出し、1ステップ）でも一貫性を確認しています。
  - 128×128・1ステップで公式LoRA 2本（Highres `0.7`＋RL `0.3`）の同時適用と復元を確認しました。
  - 512×896生成時のプロセス追跡では`bash`、`dirname`、`bin/anima`、`bin/anima-tokens`のみが起動し、Python・コンパイラの起動やLibTorch・`libpython`の読み込みが発生しないことを確認しました。

---

<a id="legacy-comparison"></a>
## 5. 参考：旧実装（Python / LibTorch）および修正前ビルドの記録

<details>
<summary>スタンドアロンC++化前後の速度・RSS比較と旧リビジョン記録を表示</summary>

以下は現行のサンプリング計算（`sampling_revision: 2`）およびスレッド再現性修正（`inference_revision: 2`）より前の開発過程における比較記録です。現行v1.0.0でも以前のバージョンで生成したPNGの設定読み込み自体は可能ですが、推論は常に現行の方式で実行されます。

### Python・LibTorch実装からの移植時比較（同じ2T・`exact`条件）

| モデル | 解像度 | ステップ | CFG | 検証内容 | LibTorchを使った実装とのRGB差分 |
|---|---|---:|---:|---|---:|
| Turbo v1.1 | 155×139 | 3 | 1 | AVX2、日本語プロンプト | 0バイト |
| Turbo v1.2 | 320×192 | 4 | 1.75 | AVX-512、ネガティブプロンプト | 0バイト |
| Turbo v1.2b | 224×224 | 8 | 1 | AVX-512、公式LoRA 2本 | 0バイト |

白い狐のプロンプト（512×896、8ステップ、AVX-512・2T、各1回・VM負荷が異なる別実行）でのピークRSS推移は次のとおりで、出力RGBはいずれも一致しました。

| 実装段階 | 生成時間 | 生成プロセスのピークRSS |
|---|---:|---:|
| Python実装 | 253.507秒 | 408.617MiB |
| C++実装（LibTorch使用） | 230.961秒 | 283.219MiB |
| C++実装（スタンドアロン移植直後） | 207.897秒 | 190.563MiB |
| C++実装（ビルド済みカーネル・プロセス追跡並行時） | 235.575秒 | 190.840MiB |

### スレッド修正前ビルド（96×128・3ステップ）の当時記録

移植直後（`inference_revision: 2`導入前）に白い狐・seed `2026`・Turbo v1.2b・`Euler`＋`simple`・CFG 1・Shift 3・`exact`で記録した96×128・3ステップのRGBハッシュです。当時はAVX2の1Tと2Tでハッシュが異なっていましたが、現行v1.0.0では[第1節](#thread-parity)のとおり1T〜5Tで2T基準と一致します。

| バックエンド | スレッド | 当時（修正前）のRGB SHA-256 |
|---|---|---|
| AVX2 | 1T | `e7bf8ebd9395b1ef8cbe63e77c056e9432f0858d6b9ddcc911f0df82ba30f01a` |
| AVX2 | 2T | `7b877a5c3d68ddcd08eeda50354967bd728a2919a2131e85bcfe03094aa01d81` |
| AVX-512 | 2T | `37b038eee6521aebe70053e9fa6f627b97f1027eaf05e80d424dff2f5eca20fa` |

</details>
