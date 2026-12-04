# 条件D(M2)のMISMATCH原因調査(2026-12-04)

M2のseed 0〜9すべてでMISMATCHした件(`logs/spatial_network_d_full.log`)の
原因調査。安念の4つの手がかりへの回答。

## 結論:原因は`tau`(匂いの減衰)パラメータの取り違え。コードのバグではない

`scripts/exploratory_spatial_network/run_and_probe_scent.py`が、M2・M2-low
の再現実行で`run_scent_spatial_sweep_n1000.PARAMS`の**既定値**
(`tau=1.0`)をそのまま使っていたが、実際にcommit済みのデータを生成した
本番実行は`--tau 0.033333`という**明示的なCLI上書き**を使っていた
(`run_scent_spatial_sweep_n1000.py`冒頭のusageの"production"の行、および
`scripts/output/scent_spatial_sweep_n1000/{scent,scent_low}/
doeRyanoMacBook-Neo.local/run_metadata.json`の`model_params.tau`が
いずれも`0.033333`)。

tauは匂い場の減衰定数で、移動の判断(各フェーズのsoftmaxの温度に相当)に
直接効くため、1.0と0.033333(30倍の差)では、世代0の最初の移動から軌道が
まったく別物になる。これは数値誤差ではなく「まったく別の値」になる、と
いう安念の所見と整合する。

私(Claude)側の実装の見落としで、`run_scent_spatial_sweep_n1000.py`自体や
`evopersonality_abm/scent_spatial.py`にバグや変更はない(下記4点で確認済み)。

## 4つの手がかりへの回答

### 1. 孤立個体の修正など、乱数消費を変える変更がなかったか

`evopersonality_abm/scent_spatial.py`を、本番データのrun_metadata.jsonが
指すコミット(`4d3f0a66`、2026-10-12)の内容と現在のHEADの内容で直接比較
(`git show 4d3f0a66:evopersonality_abm/scent_spatial.py`との`diff`)した
ところ、**1バイトも差分がない(完全に同一)**。コード変更は原因ではない。

(補足:`4d3f0a66`はこの`claude/k-model-markov-probe`ブランチの祖先では
ない——別の作業の履歴にあるコミットだが、ファイル内容そのものを直接
比較できるので、ブランチの祖先関係とは無関係に確認できた。)

### 2. individual_log.csv.gzだけ日付が違う(別の走りのものではないか)

このクラウド環境ではgit checkoutの時刻がすべてのファイルの日付になって
しまうため、Mac上で見えている実際のファイル日付そのものはここでは確認
できない。代わりに、**内容の整合性**を確認した: `seed_0_individual_log.
csv.gz`の世代4900時点の全1000個体のK_out・K_self・memory_depthの平均を
計算し、同じseedの`seed_0_timeseries.csv`が記録する世代4900時点の
`mean_k_out`・`mean_k_self`・`mean_depth`と比較したところ、**小数6桁まで
完全に一致**(0.548510 / 0.718157 / 5.41)。individual_log.csv.gzと
timeseries.csvは同じ1回の実行から生成されたものとして整合しており、
別の走りのデータが混在している形跡はない。

(Mac上で見えているファイル日付の違いについては、おそらくスクリプトが
individual_log.csv.gz→timeseries.csv→summary.csvの順に書き出す際の、
同じ実行内での書き出しタイミングの差ではないかと思われるが、これは
推測であり、上記の内容整合性の確認の方が確実な根拠。)

### 3. consider_move_prob等の移動パラメータが一致しているか

M2(movement="scent", p_move=None, consider_move_prob=None)は
run_metadata.jsonと一致していた(これは元から確認済み)。**tau**は
上記の通り不一致だった——これが今回見つかった取り違え。grid_width/height・
radius・n_phasesは、本番実行のusage例(`--tau 0.033333`以外のオプション
上書きなし)から、`PARAMS`の既定値(41・41・1・5)がそのまま使われており、
これは私のスクリプトの既定値とも一致している。

### 4. 個体の並び順(移動で入れ替わる)を比べていないか

`run_coupled_evolution_scent`の内部では、`genomes`リストの並び順(=
`agent_index`)は移動の影響を受けない——移動は`positions`/`cells`(個体が
グリッド上のどこにいるか)だけを更新し、genomes配列自体の順序や個体の
対応関係は変えない(`individual_rows`の各行は`(generation, agent_index,
k_out, k_self, ..., pos_x, pos_y)`という形で、`agent_index`はpos_x/pos_yと
同じ添字iに対応する——「iという個体が今どこにいるか」がpos_x/pos_yであり、
iそのものの意味は移動で変わらない)。したがって`agent_index`どうしの比較は
妥当であり、今回のMISMATCHの原因ではない。

## 直し方と所要時間

`scripts/exploratory_spatial_network/run_and_probe_scent.py`に`--tau`
オプションを追加し、既定値を本番実行と同じ`0.033333`にした(commit
済み)。再現性を確かめる新しいテストも追加(誤ったtau[1.0]ではMISMATCHに
なり、正しいtau[0.033333相当]では一致することを確認するテスト)。

**所要時間**: コードの修正自体は既に完了(push済み)。Mac側で改めてseed
0〜1で再現性を確認するところからやり直すだけで、追加の調査や開発は不要。
1 seedあたりの時間は未計測だが、環モデル(個体数100)の約8分/seedより
個体数10倍・移動処理ありでかなり長い見込み(前回のrunbookに記載の通り、
目安として数十分/seed)。seed 0・1の確認で数十分〜1時間程度を想定。
