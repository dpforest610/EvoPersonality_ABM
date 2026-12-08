# P2・P3のブートストラップ:n_bootが2000に届かない理由と対応

安念からの指摘(2026-12-04)を受けての記録。P2・P3の判定そのもの(当たり/
一部当たり/判定できない)は、この対応を待たずに事前登録どおりに確定・記録
済み(`docs/SPATIAL_NETWORK_RESULTS.md`)。ここに書くのは、j*のブートストラップ
の内部処理についての、結果を見た後の追加調査と修正の記録。

## 1. なぜn_bootが2000に届かないのか

`scripts/exploratory_spatial_network/p2_p3_network_jstar.py`の
`one_bootstrap_draw_j_star`は、各ブートストラップ回で作った網について
`markov_recovery.widest_path_threshold(edges, "底底底", "和和和")`を呼び、
`None`が返ってきた回を**捨てて**いた(`diffs`に加えない)。結果として
`n_boot`(実際に使えた回数)が、指定した`--n-bootstrap-seed`(既定2000)より
少なくなっていた——push済みの結果でTFT・RANはほぼ2000に近い(1900台後半〜
2000)一方、GRA(全頻度64通りの語彙を使う相手)で630〜1100と大きく減っていた
のは、まさにこの脱落。

`widest_path_threshold`が`None`を返す場合は実は2つあり、これまでのコードは
区別していなかった:

1. **「底底底」「和和和」の両方がこの回の網に現れているが、どの閾値でも
   つながらない**(本当に「一度も回復しない」網)。
2. **「底底底」または「和和和」のどちらかが、そもそもこの回のサンプル
   (系統間抽出で選ばれた46〜56人)の中に一度も現れなかった**(ネットワークの
   性質というより、小さいサンプルがたまたまその状態を踏んでいなかった、
   という欠落)。

GRA相手で脱落が多いのは、GRAの語彙が64通り全部(TFTは16通りに制限)のため、
46〜56人という小さい抽出1回では「底底底」「和和和」という特定の3手の状態に
誰も当たらないことが、TFT・RANより起こりやすいから(ケース2が主な原因と
考えられる)。

## 2. j*=0として扱うべきか

安念の提案どおり、**ケース1(両方の状態が現れているが、どの閾値でも
つながらない)はj*=0として扱うべきと判断した**。j*はJaccardの閾値
([0,1])なので、「どの強さの閾値でもつながらない」は定義上0未満ということは
なく、0が自然な下限になる。

**ケース2(状態そのものが一度も現れない)は、j*=0に置き換えなかった**。
状態が出現しなかったのは「回復できない網である」という網の性質ではなく、
46〜56人という小さい抽出1回がたまたまその3手を踏まなかった、というサンプル
不足の問題であり、これをj*=0と断定すると、むしろ真の値を過小評価する方向に
バイアスがかかる恐れがある(既存の`evopersonality_abm.markov_apply`の
`bootstrap_aggregate`も、同じ判断で「undefinedの回の割合」を別途記録し、
0への置き換えは行っていない——このプロジェクトの既存の規約に合わせた)。

この区別を実装したのが`widest_path_or_zero`(`p2_p3_network_jstar.py`)。
あわせて、各組み合わせ(型の分け方×相手×grouping)の出力CSVに
`undefined_rate`列(ケース2で捨てた回の割合)を追加した。ケース1がj*=0に
変わったことで、n_bootは2000(または同等の指定値)にかなり近づく見込みだが、
ケース2の分だけ(GRAで数%〜十数%程度)は依然として指定値より少なくなる
——その残りの欠落率が`undefined_rate`列で見える。

## 3. 感度分析(事前登録からの逸脱):各ブートストラップ回で20抽出の平均

安念の指摘どおり、**事前登録の手順(各ブートストラップ回につき系統間抽出を
1回だけ行い、そこから直接j*を計算する)は、「抽出そのもののばらつき」と
「seedのばらつき」を混ぜてCIを広げている可能性がある**。点推定(100回抽出
平均)と同じように、各ブートストラップ回の中でも複数回抽出して平均すれば、
抽出のばらつきの寄与を減らせる。

これは事前登録の手順を変えるものなので、**主たる判定(P1〜P3、1節の冒頭に
記載)はこの感度分析では変更しない**。`--draws-per-bootstrap 20`で、各
ブートストラップ回につき20回の系統間抽出を平均してから網を作る版を、
別ファイル(`*_sensitivity20.csv`)に出力する。CIが事前登録版より狭くなる
かどうかを確認する目的の、結果を見た後の追加分析。

## 4. 実行コマンド

`docs/exploratory_spatial_network/MAC_RUNBOOK_ANALYSIS.md`の追補として、
以下をMacで実行する(条件Dの本走と並行するため`--workers 2`)。既存の
`p2_j_star_bc.csv`・`p3_j_star_b_vs_a.csv`(1節で確定済みの判定の根拠)は
上書きしない——別ファイル名(`_v2`・`_sensitivity20`)に出力する。

```bash
cd EvoPersonality_ABM
git pull
venv/bin/python -m pytest -q
```

```bash
mkdir -p logs
nohup caffeinate -dimsu bash -c '
venv/bin/python scripts/exploratory_spatial_network/p2_p3_network_jstar.py \
  --local-dir scripts/output/exploratory_spatial_network/local_k8 \
  --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \
  --production-dir scripts/output/coupling_markov_production \
  --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \
  --workers 2 --out-dir docs/exploratory_spatial_network --out-suffix _v2 &&
venv/bin/python scripts/exploratory_spatial_network/p2_p3_network_jstar.py \
  --local-dir scripts/output/exploratory_spatial_network/local_k8 \
  --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \
  --production-dir scripts/output/coupling_markov_production \
  --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \
  --workers 2 --out-dir docs/exploratory_spatial_network --out-suffix _sensitivity20 --draws-per-bootstrap 20
' > logs/spatial_network_p2_p3_followup.log 2>&1 &
disown
```

- 1本目(`_v2`サフィックス):j*=0の修正を反映した、事前登録どおりの手順
  (各ブートストラップ回1抽出)の再計算。`undefined_rate`列が新たに入る。
- 2本目(`_sensitivity20`サフィックス):各ブートストラップ回20抽出平均の
  感度分析。1本目が終わってから自動で始まる。

2本目は1本目より計算量が約20倍(各回の網の構築が20回になる)なので、
`--n-bootstrap-seed`の既定2000のままだと時間がかかる見込み。進み具合は

```bash
tail -40 logs/spatial_network_p2_p3_followup.log
```

で確認し、長すぎる場合は知らせてください(`--n-bootstrap-seed`を減らす
調整も可能)。終わったら、`docs/exploratory_spatial_network/`配下の
新しいCSV・JSON(`*_v2.csv`・`*_v2.json`・`*_sensitivity20.csv`・
`*_sensitivity20.json`)をcommit・pushしてください
(`scripts/output/`配下は相変わらずadd不要)。
