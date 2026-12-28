# ライセンス・参照元と第三者帰属表示

[トップ（README）](README.md) · [GPL-3.0本文](LICENSE) · [oneMKLリンク例外](EXCEPTION.md) · [配布ファイルと対応ソース](docs/SOURCES.md)

Anima-Museの独自コードはGNU General Public License version 3、またはそれ以降の任意のバージョン（[`GPL-3.0-or-later`](LICENSE)）で提供します。明示的な参照記載があるC++ファイルに限り、[Intel oneMKL 2026.2.0とのリンク例外（`EXCEPTION.md`）](EXCEPTION.md)を適用します。第三者のコード、計算ライブラリ、モデル重みにはそれぞれの配布元の利用条件が適用されます。

---

## コンポーネント別ライセンス一覧

| コンポーネント / パス | ライセンス・適用条件 | 配布ZIPへの同梱 |
|---|---|---|
| **C++ CLI・推論エンジン・CPUカーネル**（`native/*`、`src/*`、`avx_mathfun.h`を除く） | [**GPL-3.0-or-later**](LICENSE) ＋ [**oneMKLリンク例外**](EXCEPTION.md) | 同梱（`Anima-Muse.zip`にはビルド済み`bin/`も収録） |
| **Rustトークナイザー・シェルスクリプト・ドキュメント**（`tokenizer/`、`*.sh`、`docs/`） | [**GPL-3.0-or-later**](LICENSE)（oneMKLリンク例外は非適用） | 同梱 |
| **ベクトル数学関数ヘッダー**（[`native/avx_mathfun.h`](native/avx_mathfun.h)） | **zlib License**（改変済みソースと原表記をヘッダー内に保持） | 同梱 |
| **JSONパーサー・Rust依存クレート**（`nlohmann/json` 3.11.3、`Cargo.lock`固定クレート） | **MIT**（[`licenses/nlohmann-json.txt`](licenses/nlohmann-json.txt)）および各クレート条件（[`licenses/Rust.txt`](licenses/Rust.txt)） | ビルド時に使用・[`Dependency-sources.zip`](docs/SOURCES.md)に対応ソース収録 |
| **計算ライブラリ**（Intel oneMKL 2026.2.0、oneDNN 3.7.2+ds-2、SLEEF 3.6.1-3） | Intel Simplified Software License、Apache-2.0、BSL-1.0ほか | **標準ZIP非同梱**（初回`setup.sh`で取得・SHA-256検証） |
| **モデル重み・公式/外部LoRA・トークナイザー辞書4ファイル** | 各モデル配布元規約・ComfyUI（GPL-3.0） | **標準ZIP非同梱**（初回`setup.sh` / `download.sh`または手動で配置） |

---

## 1. 実装の参照元と同梱・ビルド時依存資料

| プロジェクト | 参照・使用箇所とライセンス表示 |
|---|---|
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI/tree/42fcf290e59d10fc02f0ffeda9a2be8232402b88) | Animaのモデル構造およびQwen・T5のトークン処理、フロー用サンプラー／スケジューラー名を参照し、C++とRustでCPU向けに独自実装。上流の[GPLv3本文](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/LICENSE)と各ファイルの表示を参照 |
| [PyTorch](https://github.com/pytorch/pytorch) | CPU演算の丸めや集約順の互換性に関する実装を参照。[`licenses/PyTorch.txt`](licenses/PyTorch.txt) |
| [ggml](https://github.com/ggml-org/ggml) | 内積演算に関する実装を参照。MIT（[`licenses/ggml.txt`](licenses/ggml.txt)） |
| `avx_mathfun` | ベクトル数学関数。改変済みソースとzlibライセンス表示を[`native/avx_mathfun.h`](native/avx_mathfun.h)に保持 |
| [nlohmann/json](https://github.com/nlohmann/json/tree/v3.11.3) | CLIでのJSON処理。ビルド時に単一ヘッダーを取得。MIT（[`licenses/nlohmann-json.txt`](licenses/nlohmann-json.txt)） |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers)ほか | Rustトークナイザーで利用。依存関係は[`tokenizer/Cargo.lock`](tokenizer/Cargo.lock)で固定。第三者ライセンス集は[`licenses/Rust.txt`](licenses/Rust.txt) |

---

## 2. サンプリング・トークナイザー・VAEの参考資料

### サンプリング手法と乱数生成

- 更新式とノイズスケジュールの基礎文献は[DPM-Solver++](https://arxiv.org/abs/2211.01095)、[Karrasらの論文](https://arxiv.org/abs/2206.00364)、[Beta Sampling](https://arxiv.org/abs/2407.12173)です。フロー用のノイズ量と手法名はComfyUIの[`sampling.py`](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/comfy/k_diffusion/sampling.py)および[`samplers.py`](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/comfy/samplers.py)を参照し、数値計算はすべてC++で実装しています（仕様は[ユーザーガイドのサンプラー節](docs/REFERENCE.md#samplers)を参照）。
- `dpmpp_2m_sde`のブラウン運動乱数は、[torchsdeの`BrownianInterval`](https://github.com/google-research/torchsde/blob/master/torchsde/_brownian/brownian_interval.py)における時刻丸め・区間分割方式と、[NumPyの`SeedSequence`](https://numpy.org/doc/stable/reference/random/parallel.html)のシード展開を参考に、必要区間を再計算するC++実装を用いています（Pythonライブラリ自体は同梱していません。`tests/comfy_cpu.py`は利用者が直接比較テストを行う場合にのみ利用者側のComfyUI環境を呼び出します）。

### トークナイザーとVAE定数の互換性

- `tokenizer/src/main.rs`のQwen用事前分割正規表現は、[TransformersのQwen2実装（v4.48.0）](https://github.com/huggingface/transformers/blob/v4.48.0/src/transformers/models/qwen2/tokenization_qwen2.py)の`PRETOKENIZE_REGEX`と同一の表現をRust文字列として使用し、トークンID列をJSONで出力します。
- T5用のUnigramモデルおよび前処理・終端記号の設定は、[TransformersのT5実装（v5.0.0）](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/t5/tokenization_t5.py)と共通する構成を持ち、正規化テーブルをモデル用JSONから読み込んで[ComfyUIのトークナイザー](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/comfy/text_encoders/tokenizer.py)との互換性を検証しています。
- `native/decode.h`の潜在表現スケーリング定数（平均・標準偏差）は、[Wan2.1のVAE](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py)と同じ値を使用しています。

上記のTransformersおよびWan2.1の参照ファイルは[Apache License 2.0](licenses/Apache-2.0.txt)で公開されています。原典の著作権表示は以下のとおりです。

- Qwen2 — Copyright 2024 The Qwen team, Alibaba Group and The HuggingFace Inc. team. All rights reserved.
- T5 — Copyright 2018 T5 Authors and HuggingFace Inc. team.
- Wan2.1 — Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

---

## 3. 実行時に取得・使用する外部ファイル

### モデル重み・LoRA・トークナイザー辞書

- [Anima](https://huggingface.co/circlestone-labs/Anima)および[公式LoRA](https://huggingface.co/circlestone-labs/Anima-Official-LoRAs)の重みファイルには各配布元の利用条件が適用されます。手持ちのマージモデルや外部LoRAを使用する場合も、各配布元の規約を個別に確認してください。
- 同梱の[3モデル比較作例](README.md#compare-models)（`docs/images/snowfox-v*.png`）は公式Turbo v1.1 / v1.2 / v1.2b（LoRAなし）で生成した出力例であり、[`docs/images/fox.png`](docs/images/fox.png)はTurbo v1.2bで生成した再生成テスト用サンプルです。
- トークナイザー用の辞書データは[ComfyUIの`text_encoders`](https://github.com/Comfy-Org/ComfyUI/tree/42fcf290e59d10fc02f0ffeda9a2be8232402b88/comfy/text_encoders)から必要な4ファイルのみを取得します（ComfyUI本体の導入・起動は不要です）。取得先URL、固定リビジョン、SHA-256ハッシュは[`models.json`](models.json)に記載しています。

<a id="runtime-libraries"></a>
### 計算ライブラリ（初回セットアップで取得）

標準のビルド済み`Anima-Muse.zip`には以下の共有ライブラリ本体を同梱していません。初回実行時に`setup.sh`が[`native/runtime.sh`](native/runtime.sh)経由で固定バージョンを配布元から取得し、アーカイブおよび[展開後の共有ライブラリ](native/runtime.sha256)をSHA-256で検証します。取得後のライセンス表示は`build/notices/`にも保存されます。

| ライブラリ | 取得元とライセンス条件 | 同梱・取得後の表示ファイル |
|---|---|---|
| **Intel oneMKL 2026.2.0** | [PyPI（Linux x86-64 wheel）](https://pypi.org/project/mkl/2026.2.0/) · [Intel Simplified Software License（2022年10月）](licenses/Intel-Simplified-Software-License.txt) | `build/notices/LICENSE.txt`、`third-party-programs*.txt` |
| **oneDNN 3.7.2+ds-2** | [Debian trixie（`libdnnl3.6`）](https://packages.debian.org/trixie/libdnnl3.6) · Apache-2.0ほか | [`licenses/oneDNN-Debian.txt`](licenses/oneDNN-Debian.txt)（`build/notices/runtime.txt`） |
| **SLEEF 3.6.1-3** | [Debian trixie（`libsleef3`）](https://packages.debian.org/trixie/libsleef3) · Boost Software License 1.0ほか | [`licenses/SLEEF-Debian.txt`](licenses/SLEEF-Debian.txt)（`build/notices/sleef.txt`） |

---

## 4. 再配布時の注意事項

- `bin/engine.so`および`bin/avx512/attention.so`は実行時にIntel oneMKLへ動的リンクします。[GPLv3第7条の追加許諾（`EXCEPTION.md`）](EXCEPTION.md)は指定された未改変のoneMKL 2026.2.0（Linux x86-64向け）との結合・配布を対象とするものであり、oneMKL自体の改変や再配布条件はIntelのライセンスに従います。oneMKLのバイナリを再配布する場合は、著作権表示とライセンス本文の保持、推奨・宣伝目的での名称使用制限、逆コンパイルや改変の禁止などの条件を確認してください。
- Anima-MuseのGPL対象部分をバイナリで配布する場合は、対応するソースコードとビルドスクリプトを提供し、第三者の著作権表示を保持してください（手順は[配布ファイルと対応ソース](docs/SOURCES.md)を参照）。将来別のバージョンのoneMKLへ更新する場合は、追加許諾の対象バージョンと配布元ライセンスを改めて確認する必要があります。
