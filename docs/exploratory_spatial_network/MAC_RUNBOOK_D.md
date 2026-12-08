# 条件D(2次元N=1000、M2・M2-low)の照合つきプローブ:Macで実行

対象ブランチ: `claude/k-model-markov-probe`
対象スクリプト: `scripts/exploratory_spatial_network/run_and_probe_scent.py`

B・Cと同じ形:同じseed・パラメータで世代0から5000まで決定論的に再シミュレー
ションし、既存の`individual_log.csv.gz`の最後の記録世代(通常4900)で
K_self・K_out・memory_depthを照合、**一致したseedだけ**世代5000の最終個体群
をプローブする(不一致のseedはプローブせず、不一致の内容を表示する)。

M2(`--label scent`)とM2-low(`--label scent_low --consider-move-prob 0.1`)の
2本を、1つのコマンドで続けて実行する。

出力先: `scripts/output/exploratory_spatial_network/{scent,scent_low}_n1000/`
(新規・gitignore済み)。既存の`scripts/output/scent_spatial_sweep_n1000/`は
読むだけで、書き換えない。

**2026-12-04の修正(重要)**: 最初のM2本走(seed 0〜9)が全てMISMATCHした
原因は、スクリプトが`tau`(匂いの減衰)の既定値`1.0`を使っていたため
——実際の本番データは`--tau 0.033333`という明示的な上書きで生成されて
いた(`run_scent_spatial_sweep_n1000.py`のusage参照)。原因調査の詳細は
`docs/exploratory_spatial_network/D_MISMATCH_INVESTIGATION.md`。
**`--tau`の既定値を`0.033333`に修正済み(push済み)**——以下のコマンドは
その修正を反映している。コード側の他のバグ・変更はなかった(調査文書の
4点を参照)。

**注記(クラウド側からの補足)**: B・Cでは、既存individual_logがこのリポジトリ
にコミットされていたため、Claude側(クラウド)で先にseed 0・1の再現性を
確認できた。条件Dは個体数1000・グリッド41×41でB・Cの環モデル(個体数100)
より重く、クラウド側での事前確認は行っていない。**このMacでの実行が、
条件Dの再現性を確認する最初の機会になる。** 最初の数seedの結果
(`seed=N OK`か`MISMATCH`か)を、本走の完了を待たずに一度確認してもらえると
安心です。

---

## 0. 前提

```bash
cd EvoPersonality_ABM
git checkout claude/k-model-markov-probe
git pull
venv/bin/python -m pytest -q
```

全件passedになることを確認(1件でもfailしたら、1節に進まずまず報告して)。

### コア数の確認

```bash
sysctl -n hw.ncpu
```

その値から1引いた数を`--workers`に使う(以下の例では`--workers 5`と書くが、
実際のコア数に応じて読み替えること)。

---

## 1. まずseed 0・1だけで再現性を再確認(本走の前に必ず)

前回の全滅(tau取り違え)を踏まえ、本走(30 seed)の前に、まずseed 0・1だけ
で一致を確認する。`--tau`は既定値が`0.033333`に修正済みなので、明示的に
指定しなくても正しい値が使われるが、以下では確認のため明示している。

```bash
venv/bin/python scripts/exploratory_spatial_network/run_and_probe_scent.py \
  --label scent --tau 0.033333 --seeds 0,1 --workers 2
```

`seed=0 OK`・`seed=1 OK`が出ることを確認してから、2節に進む。
**`MISMATCH`が出たら、2節に進まず、ログをそのまま報告して。**

---

## 2. 本走(M2→M2-low、1本のコマンド)

```bash
mkdir -p logs
nohup caffeinate -dimsu bash -c '
venv/bin/python scripts/exploratory_spatial_network/run_and_probe_scent.py \
  --label scent --tau 0.033333 --seeds 0-29 --workers 5 &&
venv/bin/python scripts/exploratory_spatial_network/run_and_probe_scent.py \
  --label scent_low --tau 0.033333 --consider-move-prob 0.1 --seeds 0-29 --workers 5
' > logs/spatial_network_d_full.log 2>&1 &
disown
```

(1節で確認済みのseed 0・1は`already-probed`としてスキップされるので、
やり直しにはならない。)

(M2が終わってから自動でM2-lowに進む。`caffeinate -dimsu`でディスプレイ・
システムスリープを防止——電源アダプタ接続時は蓋を閉じてもスリープしない
設定にしておくとより安全[システム設定→ロック画面、または省エネルギー]。
`disown`で、ターミナルを閉じてもプロセスは生き続ける。)

### 見積もり

条件Dは個体数1000・グリッド41×41で、B・Cの環モデル(個体数100)より
かなり重い。1 seedあたりの時間は実測していないが、個体数が10倍・移動の
処理が加わる分、環モデルの1 seedあたり約8分よりかなり長くなる見込み
(目安として数十分〜1時間程度/seedを想定。最初の数seedが終わった時点の
ログの時刻差で、実際の目安を掴んでください)。30 seed×2条件を
`--workers 5`で回すので、半日〜1日程度かかる可能性がある。

---

## 3. 進み具合の確認

```bash
ps aux | grep run_and_probe_scent | grep -v grep
tail -40 logs/spatial_network_d_full.log
```

`seed=N OK (verified + probed), elapsed=...`の行が増えていくのを確認する。
**`MISMATCH`が出たら、その時点でログを報告して**(他のseedの処理は止まらず
続くが、MISMATCHが出たこと自体は要報告)。

完了済みseed数:

```bash
ls scripts/output/exploratory_spatial_network/scent_n1000/*_census.csv.gz | wc -l
ls scripts/output/exploratory_spatial_network/scent_low_n1000/*_census.csv.gz | wc -l
```

(それぞれ30になれば完了。)

---

## 4. 途中で止まった場合の再開

**2節のコマンドを、全く同じ内容でもう一度打つだけ。** 完了済みのseed
(`..._census.csv.gz`が存在するもの)は自動でスキップされる。止まった時点で
処理中だったseedは、チャンク保存(中間チェックポイント)がないため、
そのseedは最初からやり直しになる(B・Cと同じ設計判断——
`docs/exploratory_spatial_network/MAC_RUNBOOK_BC.md`5節参照)。

M2が完了済みで、M2-lowだけ再開したい場合は、M2-lowのコマンドだけを
単独で実行しても構わない(M2側は`already-probed`としてスキップされるので、
2節のコマンドをそのまま再実行しても問題ない)。

---

## 5. 結果

このMac上のファイル(`scripts/output/exploratory_spatial_network/
{scent,scent_low}_n1000/`配下のcensus・moves・recovery)は、commit・pushの
必要なし(gitignore対象、Mac local)。両条件(M2・M2-low)、30 seedずつ完了
したら、教えてください。**P4(M2/M2-lowがB/Cのどちらに近いか)の判定は、
先行するP1・P2の結果が出てから行う**ので、この時点ではまだ判定は行わない。
