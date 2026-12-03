# 空間モデル条件B・C:再現性確認つき本走(Macで実行)

対象ブランチ: `claude/k-model-markov-probe`
対象リポジトリ: `dpforest610/EvoPersonality_ABM`
対象スクリプト: `scripts/exploratory_spatial_network/run_and_probe_ring.py`

このスクリプトは、条件B(環 k=8 シャッフル)・条件C(環 k=8 局所配置)それぞれの
seedについて、以下を1本のコマンドでまとめて行う:

1. 同じseed・k・placementで、世代0から5000まで決定論的に再シミュレーションする
   (`scripts/run_local_placement_sweep.py`と全く同じパラメータ・同じ乱数系列)。
2. その再シミュレーションの、既存の`individual_log.csv`に記録されている
   最後の世代(通常は4900)での各個体のK_self・K_out・memory_depthを、
   既存のCSVと照合する。
3. **一致した場合のみ**、世代5000時点(=5000回の世代交代後の最終個体群)を
   TFT・AllC・AllD・Random・Gradual・WSLS・SELF・POPと対戦させてプローブし、
   Lindgren表を含む全個体のcensus・moves・recoveryを書き出す(条件Aの本番と
   同じパラメータ:probe_repeats=30, probe_rounds=100, free_rounds=20,
   probe_noise_std=0.05)。
4. **一致しなかった場合は、そのseedをプローブせず、不一致の内容を表示して
   止まる。**

出力先は`scripts/output/exploratory_spatial_network/{local,shuffle}_k8/`
(新規・gitignore済み)。既存の`scripts/output/local_placement_sweep/`・
`scripts/output/local_placement_sweep_shuffle_replay/`は読むだけで、
書き換えない。

---

## 0. クラウド側で先に確認した再現性(参考)

このリポジトリには、条件B・Cの既存`individual_log.csv`(k=8,
seed 0〜49、世代4900時点までの全個体のK_self・K_out・memory_depth)が
**すでにコミットされている**。そのため、Claude(クラウド環境)側でも
seed 0・1について同じ照合を先に実行済み。結果は別途報告する。
Mac側でも同じ照合をもう一度行うのは、Mac自身の環境(Pythonのバージョン等)
でも同じ結果になることを確かめるための、念のための手順。

---

## 1. 準備

```bash
cd EvoPersonality_ABM
git checkout claude/k-model-markov-probe
git pull
venv/bin/python -m pytest -q
```

全件passedになることを確認(1件でもfailしたら、2節に進まずまず報告して)。

### 1-1. コア数の確認

```bash
sysctl -n hw.ncpu
```

その値から1引いた数を`--workers`に使う(例:6コアなら`--workers 5`。
1コアはOS・他作業用に残す)。以下の例では`--workers 5`と書くが、
実際のコア数に応じて読み替えること。

---

## 2. 最初の2 seedで再現性を確認(必ず先に)

条件C(局所配置)→条件B(シャッフル)の順。1 seedあたり目安
約8分(k=8)なので、2 seed×2条件で合計30分程度。

```bash
mkdir -p logs
venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \
  --placement local --k 8 --seeds 0,1 --workers 2 \
  2>&1 | tee logs/spatial_network_C_check.log

venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \
  --placement shuffle --k 8 --seeds 0,1 --workers 2 \
  2>&1 | tee logs/spatial_network_B_check.log
```

### 結果の見方

- 各seedについて `seed=N OK (verified + probed), elapsed=...` と出れば、
  その seed は一致・プローブ完了。
- `seed=N MISMATCH -- NOT probed:` と出た場合、不一致の個体・項目が
  続けて表示され、最後に

  ```
  N seed(s) FAILED reproducibility verification: [...]
  STOPPING -- do not proceed to the full run until this is resolved.
  ```

  と出て、終了コードが1になる。**この場合は3節(本走)に進まず、
  このログ全文をそのまま報告して。**

両方(B・C)が一致を確認できたら、3節に進む。

---

## 3. 本走(残り48 seed、B・C両方)

```bash
nohup caffeinate -dimsu venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \
  --placement local --k 8 --seeds 0-49 --workers 5 \
  > logs/spatial_network_C_full.log 2>&1 &
disown

nohup caffeinate -dimsu venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \
  --placement shuffle --k 8 --seeds 0-49 --workers 5 \
  > logs/spatial_network_B_full.log 2>&1 &
disown
```

(`--seeds 0-49`と指定しても、2節で済んだseed 0・1は
`already-probed seed(s)`としてスキップされ、やり直しにはならない。
2つを同時に起動すると合計で`--workers`×2のプロセスが並行するので、
コア数に余裕がない場合は片方が終わってからもう片方を起動してもよい
——その場合は合計の時間が延びるだけで、結果は変わらない。
`caffeinate -dimsu`でディスプレイ・システムスリープを防止——電源アダプタ
接続時は蓋を閉じてもスリープしない設定にしておくとより安全
[システム設定→ロック画面、または省エネルギー]。`disown`で、ターミナルを
閉じてもプロセスは生き続ける。)

### 見積もり

k=8でのクラウド環境の実測から外挿すると、1 seedあたり約8分
(局所配置・シャッフルともに大差ない)。50 seed÷`--workers 5`で、
1条件あたり概ね1.5〜2時間程度(実際のMacのコア数・クロックにより変わる)。

---

## 4. 進み具合の確認

```bash
ps aux | grep run_and_probe_ring | grep -v grep
tail -40 logs/spatial_network_C_full.log
tail -40 logs/spatial_network_B_full.log
```

`seed=N OK ...`の行が増えていくのを確認する。`MISMATCH`が1件でも出たら、
その時点でログを報告して(他のseedの処理は止まらず続くが、
MISMATCHが出たこと自体は要報告)。

完了済みseed数は、出力ディレクトリのファイル数でも確認できる:

```bash
ls scripts/output/exploratory_spatial_network/local_k8/*_census.csv.gz | wc -l
ls scripts/output/exploratory_spatial_network/shuffle_k8/*_census.csv.gz | wc -l
```

(それぞれ50になれば完了。)

---

## 5. 途中で止まった場合の再開

**3節のコマンドを、全く同じ内容でもう一度打つだけ。**

- 完了済みのseed(`..._census.csv.gz`が存在するもの)は自動でスキップされる。
- 止まった時点で処理中だったseedは、このスクリプトにはチャンク保存
  (中間チェックポイント)がないため、**そのseedは最初からやり直しになる**
  (1 seedあたり約8分の損失で済む——条件Aの本番ラン用スクリプトのような
  詳細なレジューム機能は、このスクリプトの実行時間の規模では不要と判断した)。
- Macがスリープして止まっていた場合は、`caffeinate`を付け忘れていないか
  確認した上で、同じコマンドをもう一度打てばよい。

---

## 6. 結果の回収

**リポジトリに入れるもの**: このあとClaude(クラウド)側が作る
`docs/exploratory_spatial_network/`配下の集計CSV・JSONと
`docs/SPATIAL_NETWORK_RESULTS.md`のみ。

**Macに残すもの(gitignore済み、pushしない)**:
`scripts/output/exploratory_spatial_network/{local,shuffle}_k8/`配下の
`seed_N_probe_age_5000_census.csv.gz`(Lindgren表を含む全個体)・
`..._moves.csv.gz`・`..._recovery.csv.gz`。

両条件(B・C)、50 seedずつ完了したら、そのまま教えてください
(ファイルをpush・コミットする必要はなし)。次のステップ(解析)は
Claude側でこのMac上のファイルパスを前提に進めるので、完了後に
`scripts/output/exploratory_spatial_network/`を他のマシンに移す予定が
あれば、その旨も教えてください。

---

## 7. トラブル時

| 症状 | 対応 |
|---|---|
| 2節でMISMATCHが出た | 3節に進まず、ログ全文を報告する |
| Macがスリープして止まっていた | `caffeinate`を付け忘れていないか確認。5節の手順で再開すればよい |
| 蓋を閉じたら止まっていた | システム設定で「電源アダプタ接続時は蓋を閉じてもスリープしない」を有効にする。再開は5節と同じ |
| ディスク容量が心配 | 1 seedのcensus/moves/recoveryはk=8規模なら数十MB程度。50 seed×2条件でも数GB以内のはず |
