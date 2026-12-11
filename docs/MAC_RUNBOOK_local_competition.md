# 局所競争条件の本番実行(Taylorの打ち消しテスト):Macで実行

設計: `docs/DECISION_local_competition.md`(確定・コミット済み)。
対象スクリプト: `scripts/run_local_placement_sweep.py`
(`--competition local`、新規オプション、既定値`global`では既存の動作を
一切変えない)。

出力先: `scripts/output/local_placement_sweep_local_competition/k8/`
(新規・既存の`local_placement_sweep/`・`local_placement_sweep_shuffle_replay/`
は読まず・書き換えない)。

---

## 0. 前提

```bash
cd EvoPersonality_ABM
git fetch origin
git checkout claude/local-competition-taylor-test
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

## 1. 本走(k=8、50 seed、5000世代)

```bash
mkdir -p logs
nohup caffeinate -dimsu venv/bin/python scripts/run_local_placement_sweep.py \
  --placement local --competition local --k-values 8 --workers 5 \
  > logs/local_competition_k8.log 2>&1 < /dev/null &
disown
```

(`--k-values 8`を指定しないと既定の`8,4,16,32`全部が走ってしまうので
必ず指定すること。`--n-seeds`[既定50]・`--generations`[既定5000]は
既定値のままでよい——設計どおりの規模。)

### 見積もり

既存の局所配置m=8(全体競争)と同規模(選択部分はむしろ軽い)。既存の
局所配置m=8が1 seedあたり約8分だったことから、同程度かそれより短いと
見込む。50 seed・`--workers 5`なら、50÷5×約8分 ≈ 80分程度を想定。

---

## 2. 進み具合の確認

```bash
ps aux | grep run_local_placement_sweep | grep -v grep
tail -40 logs/local_competition_k8.log
```

---

## 3. 途中で止まった場合の再開

**1節のコマンドを、全く同じ内容でもう一度打つだけ。** 完了済みの(k, seed)は
自動でスキップされ、チェックポイントから再開する(既存の局所配置・シャッフル
と同じ、チャンク単位のチェックポイント機構——今回変更していない)。

---

## 4. 結果の確認とpush

```bash
ls scripts/output/local_placement_sweep_local_competition/k8/*_timeseries.csv | wc -l
ls scripts/output/local_placement_sweep_local_competition/k8/*_individual_log.csv | wc -l
```

(それぞれ50になれば完了。)

このMac上の生データ(`scripts/output/local_placement_sweep_local_competition/`
配下)は、既存の局所配置・シャッフルと同じ扱い——**生データ自体のpushは
不要**(集計はClaude側で行う)。完了したら教えてください。
`docs/LOCAL_COMPETITION_RESULTS.md`に集計・判定をまとめます。
