# 条件ごとの網(ビューア用データ):Macで実行

対象スクリプト: `scripts/exploratory_spatial_network/export_viewer_by_condition.py`

`scripts/exploratory_hbes2026/k_depth_viewer_all.py`と同じ手順(系統間抽出・
頻度重みつきリザーバ抽出・Jaccardの網をn_draws=100回の抽出平均)だが、
記憶の深さでは分けず(全深度をまとめる)、代わりに「条件」(A/B/C/D-scent/
D-scent-low)を軸にする。型の分け方は(b)条件Aのしきい値のみ。相手(8種)・
群の大きさ(TARGET)はk_depth_viewer_all.pyと同じ値。いずれも世代5000のみ
(窓ではなく単一時点)。

対象の5条件とその生データの場所:

| 条件 | 内容 | データの場所 | seed数 |
|---|---|---|---|
| A | 総当たり | `scripts/output/coupling_markov_production` | 70 |
| B | 環シャッフル | `scripts/output/exploratory_spatial_network/shuffle_k8` | 50 |
| C | 環局所配置 | `scripts/output/exploratory_spatial_network/local_k8` | 50 |
| D_scent | M2 | `scripts/output/exploratory_spatial_network/scent_n1000` | 30 |
| D_scent_low | M2-low | `scripts/output/exploratory_spatial_network/scent_low_n1000` | 30 |

**すべてMac上にある必要がある**(Aはこれまでの本番データ、B・C・Dは
これまでの本走で作成済みのもの)。

---

## 0. 前提

```bash
cd EvoPersonality_ABM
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

## 1. 実行

```bash
mkdir -p logs
nohup caffeinate -dimsu venv/bin/python scripts/exploratory_spatial_network/export_viewer_by_condition.py \
  --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \
  --out-dir docs/exploratory_spatial_network/viewer --workers 5 \
  > logs/spatial_network_viewer.log 2>&1 < /dev/null &
disown
```

(`< /dev/null`:標準入力を切っておく——バックグラウンドの`nohup`プロセスが
端末の入力待ちで止まるのを防ぐ。)

### 見積もり

重い部分は各条件・各seedの生データ読み込み(とくにA=70 seed、D=population
1000×2条件×30 seed)。网の構築自体(8相手×5grouping×5条件=200通り×
n_draws=100の抽出平均)は、ブートストラップを伴わない単純な平均なので、
これまでのP2・P3・P4のブートストラップ計算よりずっと軽い。データ読み込み
を含めて、全体で数十分程度を想定(実測していないので目安)。

---

## 2. 進み具合の確認

```bash
tail -40 logs/spatial_network_viewer.log
```

`N/M seed files loaded`の行が増えていくのを確認する。その後`built TFT`
`built AllC`...のように相手ごとの網の構築が進む。

---

## 3. 結果の確認とpush

```bash
git add docs/exploratory_spatial_network/viewer/condition_network_edges.json \
        docs/exploratory_spatial_network/viewer/condition_network_nodes.json \
        docs/exploratory_spatial_network/viewer/condition_network_group_size.csv
git status  # 個体ごとの census・moves が入っていないことを確認
git commit -m "Add condition-axis network viewer data (A/B/C/D)"
git push
```

**`scripts/output/`配下のファイルは一切addしないこと**(個体ごとの生データ、
gitignore対象)。push後、教えてください。
