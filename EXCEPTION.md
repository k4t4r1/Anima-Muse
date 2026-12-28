# Anima-Muse oneMKL linking exception

## Additional permission under GNU GPL version 3 section 7

For the Anima-Muse code in files that expressly reference this permission,
the copyright holders granting this permission allow you to link or combine
that code, or a covered work based on it, with the unmodified Intel oneAPI
Math Kernel Library (oneMKL) 2026.2.0 binaries for Linux x86-64 distributed
under the Intel Simplified Software License (Version October 2022), and
to convey the resulting work.

The Corresponding Source for the resulting work need not include the source
code of those unmodified oneMKL binaries. All other requirements of the
GNU General Public License continue to apply. This permission grants no
rights in oneMKL itself or in third-party material for which the grantors
lack authority to give this permission.

When modifying a covered file, you may extend this permission to your
modifications where you have authority to do so, but you are not required
to do so. You may remove this additional permission as provided in section 7.

## 適用範囲

上の英文が追加許諾の正式な本文です。[GPLv3第7条](https://www.gnu.org/licenses/gpl-3.0.html#section7)に基づき、このファイル（`EXCEPTION.md`）を明示的に参照しているC++ソースおよびヘッダーのうち、許諾権限のあるAnima-Muse独自コード（CLI、推論エンジン、CPUカーネル）に適用されます。

リンク対象となるoneMKLは、[PyPIで配布されているLinux x86-64向けバージョン2026.2.0](https://pypi.org/project/mkl/2026.2.0/)に含まれる未改変のバイナリに限ります。取得元URLとSHA-256ハッシュは[`native/runtime.sh`](native/runtime.sh)および[`native/runtime.sha256`](native/runtime.sha256)で固定しています。

Rustトークナイザー（`tokenizer/`）、シェルスクリプト、第三者由来のコード（[`native/avx_mathfun.h`](native/avx_mathfun.h)等）、およびモデル重みにはこの追加許諾を適用しません。再配布時は[GPLv3本文（`LICENSE`）](LICENSE)と[第三者ライセンス一覧（`THIRD_PARTY.md`）](THIRD_PARTY.md)もあわせて確認してください。
