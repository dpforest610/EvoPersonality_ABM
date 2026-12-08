# 条件D(M2・M2-low)の解析:Macで実行

対象スクリプト: `scripts/exploratory_spatial_network/analyze_d.py`

M2・M2-lowそれぞれについて、TFT・GRA・RAN相手のalt_count・retaliation
(`p1_alt_retaliation.py`と同じ定義)と、j*(全体[Mix相当]・K-安定型、型の
分け方(a)(b)、`p2_p3_network_jstar.py`と同じ手順)を、B・Cとの差ではなく
**各条件単独の**点推定値として出す(P4の判定基準は点推定値どうしの絶対差
なので、統計的な有意差検定は不要——ブートストラップCIは参考情報として
出す)。あわせて(b)条件Aのしきい値での4型構成比・K_self/K_out平均も出す。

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

## 1. 実行(主判定→感度分析、1本のコマンド)

```bash
mkdir -p logs
nohup caffeinate -dimsu bash -c '
venv/bin/python scripts/exploratory_spatial_network/analyze_d.py \
  --workers 5 --out-dir docs/exploratory_spatial_network --out-suffix _v2 &&
venv/bin/python scripts/exploratory_spatial_network/analyze_d.py \
  --workers 5 --out-dir docs/exploratory_spatial_network \
  --out-suffix _sensitivity20 --draws-per-bootstrap 20 --skip-type-composition
' > logs/spatial_network_p4.log 2>&1 &
disown
```

(`--scent-dir`・`--scent-low-dir`・`--thresholds-json-a`は既定値のままで
前回までと同じ場所を指す。2本目は`--skip-type-composition`で構成比・
K平均の重複出力を省く——draws-per-bootstrapに関わらず値は同じなので。)

### 見積もり

`p2_p3_network_jstar.py`のP2・P3(各12通り×2条件のdiff計算)と同規模の
計算量(今回は24通り×条件単独なので、計算量としてはP2・P3の約半分程度の
見込み)。P2・P3の実測(`docs/exploratory_spatial_network/
P2_P3_N_BOOT_NOTE.md`)を参考にすると、1本目(主判定)は数十分、2本目
(20抽出平均の感度分析)はその20倍近い計算量になるため、`--n-bootstrap-seed`
の既定2000のままだと長くなる見込み。進み具合を見て、長すぎる場合は
知らせてください。

---

## 2. 進み具合の確認

```bash
tail -40 logs/spatial_network_p4.log
```

---

## 3. 結果の確認とpush

```bash
git add docs/exploratory_spatial_network/p4_alt_retaliation_d_v2.csv \
        docs/exploratory_spatial_network/p4_j_star_d_v2.csv \
        docs/exploratory_spatial_network/p4_alt_retaliation_d_sensitivity20.csv \
        docs/exploratory_spatial_network/p4_j_star_d_sensitivity20.csv \
        docs/exploratory_spatial_network/p4_type_composition_and_k_means.csv
git status  # 個体ごとの census・moves が入っていないことを確認
git commit -m "Add P4 analysis results for condition D (M2/M2-low)"
git push
```

**`scripts/output/`配下のファイルは一切addしないこと**(個体ごとの生データ、
gitignore対象)。push後、教えてください。Claude側でP4の判定を
`docs/SPATIAL_NETWORK_PREDICTIONS.md`の確定基準どおりに行い、
`docs/SPATIAL_NETWORK_RESULTS.md`に追記します。
