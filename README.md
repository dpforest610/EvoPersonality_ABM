# EvoPersonality_ABM

進化的パーソナリティABM(エージェントベースモデル) ― Lindgren(1991)の記憶進化に、
結合強度K(自己アンカーK_self・自動同調K_out)の個体差を進化変数として重ね、
愛着スタイル(安定・拒絶・とらわれ・恐れ)に対応する4つの力学署名が集団中にどう
分布するかを、Markov構造(手の遷移ネットワーク)を指標にシミュレーションで調べる
プロジェクトです。

人間行動進化学会2026(HBES2026)での発表、およびプレプリント・投稿論文の基盤となる
シミュレーションコードと分析スクリプトを収めています。モデル設計の経緯・核となる
主張は `HBES2026_ABM骨子_二成分K.md` を参照してください。

## 人間の被験者データについて

**このリポジトリに人間の被験者ごとの記録(手の系列、質問紙の得点、ID等)は含まれて
いません。** 比較対象として使う `docs/human_network_weights.csv` は、愛着スタイル
群ごとに集計したMarkov遷移のJaccard類似度(列: `opponent,group,n,from,to,jaccard`。
`n`は各群のサンプルサイズ)のみで、個人を特定できる値・識別子は含みません。公開前の
全履歴監査の結果は `docs/PUBLIC_RELEASE_AUDIT.md` を参照してください。

## 論文・事前登録

- 論文(プレプリント): Annen, Y. (2026). Do the Four Quadrants of Attachment
  Emerge from Evolution? A Two-Component Coupling Model of the Iterated
  Prisoner's Dilemma with Spatial Structure [Preprint]. Zenodo.
  [https://doi.org/10.5281/zenodo.25591114](https://doi.org/10.5281/zenodo.25591114)
  (全版を指すDOI・版が上がっても最新に解決される。v1固有のDOI:
  [10.5281/zenodo.25591115](https://doi.org/10.5281/zenodo.25591115))
- 事前登録(Kモデル・Markov構造の確証的分析): `docs/PREREGISTRATION_k_model_markov.md`
  (Zenodo DOI: [10.5281/zenodo.24271141](https://doi.org/10.5281/zenodo.24271141))
- データ・コードのアーカイブ(Zenodo DOI、全版を指すDOI・版が上がっても
  最新に解決される): [10.5281/zenodo.25004265](https://doi.org/10.5281/zenodo.25004265)
  (v1.0.1固有のDOI: [10.5281/zenodo.25004266](https://doi.org/10.5281/zenodo.25004266))

## 発表資料

- 学会発表スライド(HBES-J 2026、O-08): [`docs/HBES-J2026_slides.pdf`](docs/HBES-J2026_slides.pdf)
- Markov構造のインタラクティブ・ビューア(Jaccard閾値・世代のスライダーで、
  網が時点ごとに変化する様子を見られる): [k_model_network_viewer.html](https://htmlpreview.github.io/?https://github.com/dpforest610/EvoPersonality_ABM/blob/main/scripts/output/figures/k_model_network_viewer.html)
  <!-- このリンクはリポジトリがPublicになってから有効になります(htmlpreview.github.ioはPublicリポジトリのみ表示可能)。 -->

## 空間モデル(第二章・第三章)と3手の網での比較

結合強度Kの進化が空間構造(誰と対戦するか)にどう依存するかを、総当たり
(第一章)・環構造(第二章、シャッフル/局所配置)・2次元の匂い場での移動
(第三章、N=1000、M2/M2-low)の4条件で比較した追加分析です。指標は
HBES2026後半の発表で使った「3手の網」(和・惨・搾・底の3手遷移から作る
Jaccard網)と、交代・報復・回復の強さ(j*、底底底→和和和のwidest path)。

- 事前登録・逸脱の記録:
  - `docs/PREREGISTRATION_local_placement.md`(環構造、第二章)
  - `docs/PREREGISTRATION_scent_model.md`・`docs/PREREGISTRATION_scent_model_N1000.md`
    (匂い場での移動、第三章)
  - `docs/DEVIATION_isolated_agents.md`・`docs/DEVIATION_k_model_group_size.md`
  - `docs/SPATIAL_NETWORK_PREDICTIONS.md`(3手の網での比較に特化した予測・
    判定基準、結果を見る前の確定版)
- 結果: `docs/SPATIAL_NETWORK_RESULTS.md`(P1〜P4の判定と、結果を見た後の
  注記)
- 解析スクリプト・テスト: `scripts/exploratory_spatial_network/`
- 条件ごとの網データ(ビューア用、記憶の深さをまとめ条件を軸にしたもの):
  `docs/exploratory_spatial_network/viewer/`
- 事前登録・決定記録のアーカイブ(Zenodo DOI、空間モデル・8文書):
  [10.5281/zenodo.24994733](https://doi.org/10.5281/zenodo.24994733)
  (非空間版の事前登録[10.5281/zenodo.24271141](https://doi.org/10.5281/zenodo.24271141)
  の続き)

## 再現方法

### 必要環境

- Python 3.11系を推奨(3.10以上で動作する見込み)
- git

### セットアップ

```bash
git clone https://github.com/dpforest610/EvoPersonality_ABM.git
cd EvoPersonality_ABM
python3.11 -m venv venv
source venv/bin/activate   # Windowsは venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

### テスト

```bash
pytest
```

### 主な実行順序

本番のシミュレーション結果(seedごとの生データ: census/moves/recoveryのCSV、
per-age pickleキャッシュ)はサイズが大きいため、このリポジトリには集計済みの
CSV/JSON/PNGのみを収めています。生データから再現する場合は、おおむね以下の順に
実行します(具体的な引数・所要時間の見積もりは各手順書を参照):

1. **本番ラン**: Kモデルのseedごとのシミュレーションを実行するスクリプト
   (`scripts/run_coupling_seed_sweep_50.py` など)。
2. **しきい値の計算**: `scripts/compute_k_model_type_thresholds.py` で、
   K_self・K_outの中央値分割しきい値を計算する。
3. **確証的な分析**: `scripts/run_k_model_confirmatory_analysis.py` で、
   事前登録(`docs/PREREGISTRATION_k_model_markov.md`)に従った仮説検定
   (seedブートストラップ・置換検定)を実行する。
4. **図の生成**: `scripts/plot_k_model_*.py` 系のスクリプトで、論文・学会発表用の
   図を生成する。

Macでの詳しい実行手順(コピペ可能なコマンド付き)は
`docs/K_MODEL_MARKOV_MAC_RUNBOOK.md` を参照してください。

## ライセンス

- **コード**(`evopersonality_abm/`、`scripts/`、`tests/`): MITライセンス
  (`LICENSE`参照)。
- **文書・データ**(`docs/`以下の文書、集計済みCSV/JSON、図): CC BY 4.0
  (`LICENSE-DOCS`参照)。

## 引用

このコード・データを利用する場合は `CITATION.cff` を参照して引用してください。
