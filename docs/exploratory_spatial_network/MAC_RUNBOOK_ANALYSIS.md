# ステップ2解析(B・C、P1〜P3の判定):Macで実行

対象ブランチ: `claude/k-model-markov-probe`
対象スクリプト:
- `scripts/exploratory_spatial_network/p1_alt_retaliation.py`(P1:交代・報復)
- `scripts/exploratory_spatial_network/p2_p3_network_jstar.py`(P2・P3:3手の網のj*)

**クラウドからはMacのファイル(B・Cの本走出力、条件Aの生データ)が読めないため、
この解析は必ずMacで実行する。** 出力は集計値のCSV・JSONのみ(個体ごとの
census・movesは含まない)なので、その集計結果だけをこちらでcommit・pushして
もらえれば、Claude側でそれを読んで`docs/SPATIAL_NETWORK_RESULTS.md`を書く。

---

## 0. 前提

- B・Cの本走(各50 seed)が完了していること(`docs/exploratory_spatial_network/
  MAC_RUNBOOK_BC.md`)。出力先:
  `scripts/output/exploratory_spatial_network/{local,shuffle}_k8/`
- 条件Aの生データ(`scripts/output/coupling_markov_production/`、70 seed)が
  既存のまま残っていること(この解析のP3で読む——削除していないはず)。
- `scripts/output/coupling_markov_production/analysis/type_thresholds.json`
  が存在すること(コミット済みのはずだが、念のため)。

```bash
cd EvoPersonality_ABM
git checkout claude/k-model-markov-probe
git pull
venv/bin/python -m pytest -q
```

全件passedになることを確認(1件でもfailしたら、1節に進まずまず報告して)。

---

## 1. P1(交代・報復)— 数分で終わる

```bash
venv/bin/python scripts/exploratory_spatial_network/p1_alt_retaliation.py \
  --local-dir scripts/output/exploratory_spatial_network/local_k8 \
  --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \
  --out-dir docs/exploratory_spatial_network
```

出力:
- `docs/exploratory_spatial_network/p1_alt_retaliation.csv`
- `docs/exploratory_spatial_network/p1_judgment.json`

最後に`P1 overall judgment: ...`という行が出る(参考値。最終的な文章化は
Claude側で行う)。

---

## 2. P2・P3(3手の網のj*)— 時間がかかる(見積もり下記)

```bash
sysctl -n hw.ncpu
```

その値から1引いた数を`--workers`に使う。

```bash
mkdir -p logs
nohup caffeinate -dimsu venv/bin/python scripts/exploratory_spatial_network/p2_p3_network_jstar.py \
  --local-dir scripts/output/exploratory_spatial_network/local_k8 \
  --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \
  --production-dir scripts/output/coupling_markov_production \
  --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \
  --workers 5 \
  --out-dir docs/exploratory_spatial_network \
  > logs/spatial_network_p2_p3.log 2>&1 &
disown
```

出力:
- `docs/exploratory_spatial_network/p2_j_star_bc.csv`(P2:C−Bの差とCI)
- `docs/exploratory_spatial_network/p3_j_star_b_vs_a.csv`(P3:B−Aの差とCI)
- `docs/exploratory_spatial_network/p2_judgment.json`・`p3_judgment.json`
- `docs/exploratory_spatial_network/type_composition_absolute.csv`
  ((b)条件Aのしきい値で分けた、B・Cそれぞれの4型構成比)

### 見積もり

(grouping:全体/K-安定)×(型の分け方:(a)/(b))×(相手:TFT/GRA/RAN)=12通りを
P2・P3それぞれ計算する。各通りについて、点推定(100回抽出平均)1回+
seedブートストラップ2000回(既定。各回は系統間抽出1回+網の構築1回で、
100回抽出するわけではない——スクリプト冒頭のコメント参照)。`--workers`を
使って通り単位で並列化される。1通りあたり数十秒〜数分程度を想定(実測して
いないので、目安)。`--workers 5`なら、P2・P3合わせて30分程度を想定。

### 進み具合の確認

```bash
ps aux | grep p2_p3_network_jstar | grep -v grep
tail -40 logs/spatial_network_p2_p3.log
```

### 止まった場合

ブートストラップの再計算は(まだ)チェックポイント保存に対応していないので、
途中で止まった場合は同じコマンドをもう一度実行して最初から計算し直すことに
なる(1回あたりの時間が数十分程度なので、許容範囲と判断)。

---

## 3. 結果のcommit・push

```bash
git add docs/exploratory_spatial_network/*.csv docs/exploratory_spatial_network/*.json
git status  # 個体ごとの census・moves が入っていないことを確認
git commit -m "Add step-2 analysis results for conditions B/C (P1-P3)"
git push
```

**`scripts/output/`配下のファイルは一切addしないこと**(個体ごとの生データ、
gitignore対象)。commit前に`git status`で、`docs/exploratory_spatial_network/`
配下のCSV・JSONだけが入っていることを確認してください。

push後、教えてください。Claude側でその結果を読んで、P1〜P3の判定と
`docs/SPATIAL_NETWORK_RESULTS.md`を書きます。
