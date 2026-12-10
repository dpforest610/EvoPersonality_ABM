# 親戚どうしの競争による打ち消し(Taylor 1992)についての確認

論文の考察で「このモデルではTaylorの打ち消しが起きにくい」と書けるかどうかを
判断するための、コードの実装の確認。**コードは変更していない。** 確認対象は
環モデル(`evopersonality_abm/spatial.py`の`run_coupled_evolution_opponent_count`、
局所配置・シャッフル、m=4,8,16,32)と、2次元の匂いモデル
(`evopersonality_abm/scent_spatial.py`の`run_coupled_evolution_scent`、
N=100・N=1000共通、M0/M1/M2とlow条件)。

## 環モデル(局所配置・シャッフル)

### 1. 淘汰の範囲

**集団全体(population_size人全員)から、ルーレット選択(fitness-proportional、
復元抽出)で次世代の親を選んでいる。近傍に限定されていない。**

```python
parent_indices = list(rng.choices(range(population_size), weights=payoffs, k=population_size))
```
(`evopersonality_abm/spatial.py:723`)

- `rng.choices(range(population_size), ...)`の`range(population_size)`が
  抽出母集団で、集団全体を指す(近傍だけに絞った別のリストではない)。
- 重み`payoffs`はこの世代の対戦(近傍k体との対戦)から計算した、1ラウンドあたりの
  平均payoff(`spatial.py:690`、`payoffs = [total_payoff[i] / rounds_played[i]
  ...]`。関数定義は`spatial.py:560`)。
- ルーレット選択の相対適応度の基準は、`rng.choices`の`weights`引数の正規化
  (全重みの合計に対する比率)によって決まるので、**「集団全体の合計payoffに対する
  比率」が基準になる**。近傍平均に対する比率ではない。
- 選び方自体は単純なルーレット選択(トーナメントや順位法ではない)。

同じロジックは2次元モデル側にも使われている(下記5節)。両方とも
`evopersonality_abm/population.py:63-72`の`select_and_reproduce`
(「Fitness-proportional (roulette-wheel) selection with replacement」)と
**同じ重みづけ**だが、親の添字(lineage追跡・配置に必要)も同時に得るために、
`select_and_reproduce`を呼ぶのではなく同じロジックをその場で書き直している
(`spatial.py:16`のモジュールdocstring、`scent_spatial.py:40`のモジュール
docstringがそれぞれ明記)。

### 2. 世代の重なり

**非重複。世代ごとに集団全体が入れ替わる。**

```python
for gen in range(start_generation, generations):
    ...(対戦・集計)...
    parent_indices = list(rng.choices(...))
    selected_genomes = [genomes[idx] for idx in parent_indices]
    mutated_genomes = [mutate_genome(g, ...) for g in selected_genomes]
    ...
    genomes = [mutated_genomes[slot] for slot in order]
```
(ループは`spatial.py:670`、選択は`spatial.py:723`、`genomes`の置き換えは
`spatial.py:742`)

`genomes`は1世代ごとにまるごと新しい配列に置き換わる(population_size人の
offspringが`population_size`人の旧世代と**丸ごと**入れ替わる)。「一部だけが
死んで置き換わる」重複世代の仕組みはない。誰が死ぬかという問いは
「全員が死に、全員の子が新世代になる」という答えになる——個々の個体が
「生き残る/死ぬ」を選ばれるのではなく、各世代が完全に作り直される。

### 3. 子の置き場所

**局所配置(`placement="local"`)**: `local_placement_order`
(`spatial.py:507-521`)が決める。

```python
def local_placement_order(parent_indices, population_size):
    by_parent = defaultdict(list)
    for selection_slot, parent_idx in enumerate(parent_indices):
        by_parent[parent_idx].append(selection_slot)
    order = []
    for old_ring_pos in range(population_size):
        order.extend(by_parent.get(old_ring_pos, []))
    return order
```

- 同じ親の子は、選ばれた順のまま一つの「ブロック」としてまとまる(連続した
  リング位置に並ぶ)。
- ブロックの並び順は、親の**旧世代でのリング位置**の順(0から population_size-1)。
- 子を持たない親は単にブロックを残さない(「席が空く」ことはない——
  後述のとおり、子の総数は常にpopulation_sizeちょうどなので、席の不足・
  重なりという事態自体が起こらない)。
- 席が足りない/重なる場合の処理は書かれていない。**理由**: 選択
  (`rng.choices(..., k=population_size)`)が必ずちょうどpopulation_size人の
  offspringを生み出し、リングの席もちょうどpopulation_size席なので、
  この`order`の構築自体が「population_size個のselection_slotを、
  population_size個のリング位置に、重複も欠落もなく振り分ける」操作に
  なっている(`by_parent`の全値を合計すればpopulation_size個になる)。

**シャッフル(`placement="shuffle"`)**: 配置という概念自体がない。

```python
order = list(range(population_size)) if placement == "shuffle" else local_placement_order(...)
```
(`spatial.py:739`)

shuffleでは`order`は単に`0, 1, ..., population_size-1`——offspringは選ばれた
順にそのまま配列に入るだけで、系統に基づく位置の持続はない。どのみち次の
世代の対戦相手は`ring_duel_edges`(`spatial.py:526`)が**毎世代新しく
シャッフルしたリング**から決まるので、配列上の位置自体に意味がない。

### 4. 「相互作用する範囲」と「次世代の席を争う範囲」は同じか

**違う。相互作用する範囲は近傍m(対戦相手)だが、次世代の席を争う範囲は
常に集団全体であり、「局所的な席の奪い合い」という仕組み自体が存在しない。**

- 相互作用する範囲(対戦相手): `ring_duel_edges`(shuffle、`spatial.py:526`)・
  `fixed_ring_duel_edges`(local、`spatial.py:482`)がm個の最近傍を決める
  ——これは明確に局所的。
- 次世代の席を争う範囲(誰が親になるか): 1節で確認した通り、集団全体から
  ルーレット選択。近傍内の個体どうしで「席」を奪い合う仕組みはどこにもない
  ——各個体の期待子数は、自分自身のpayoffが**集団全体のpayoff合計に対して
  どれだけの比率か**だけで決まり、近傍の個体が高いpayoffを持っていても
  それによって自分の子数の「枠」が直接減らされるわけではない(近傍の個体が
  高payoffなら、その個体自身が多くの子を持つ確率は上がるが、それは
  「集団全体のパイの取り分」の話であって、「局所的な定員の奪い合い」では
  ない)。
- 局所配置が作るのは、**次の世代でどこに座るか**(3節)という、相互作用の
  範囲の持続性(系統的な近さ)だけであり、**今の世代で誰が子を持てるか**
  という繁殖の機会そのものには、局所性がまったく関わっていない。

Taylorの打ち消しの前提(「相互作用する範囲」=「次世代の席を争う範囲」である
ことで、利他行動が近くの親戚の繁殖機会を直接圧迫する)が成り立つには、
**局所的に限られた数の「席」をめぐる競争**が必要だが、このモデルの繁殖は
集団全体での単一のルーレット抽選であり、そのような局所的な定員は存在しない。

## 2次元の匂いモデル(N=100・N=1000、M0/M1/M2・low)

N=100とN=1000は同じ`evopersonality_abm/scent_spatial.py`の
`run_coupled_evolution_scent`(`scent_spatial.py:393`)を population_size・
grid_width/height等のパラメータだけ変えて使っている(N=1000用の別モジュールは
ない)。移動条件(movement="none"/"random"/"scent"、低頻度版は
`consider_move_prob`)は対戦相手の決まり方(フェーズ内の移動)だけに影響し、
以下の淘汰・世代・配置の仕組みはすべての移動条件で共通。

### 5. 淘汰の範囲・世代の重なり・子の置き場所(+ 移動後の位置の決まり方)

**淘汰の範囲・世代の重なりは環モデルと全く同じ**(集団全体からのルーレット
選択、非重複):

```python
parent_indices = list(rng.choices(range(population_size), weights=payoffs, k=population_size))
genomes = [mutate_genome(genomes[parent_idx], ...) for parent_idx in parent_indices]
```
(ループは`scent_spatial.py:491`、選択は`scent_spatial.py:544`)

`payoffs`は`_run_generation`(`scent_spatial.py:218`)が、この世代のn_phases
フェーズすべてでの実際の対戦(移動によってフェーズごとに変わりうる)から計算する
(対戦相手が1人もいなかった個体には、暫定的に相互裏切りの payoff Pを与える
——`isolated_fraction`として別途記録)。この生成の仕組み自体は、
淘汰の集団全体性には影響しない。

**子の置き場所**(移動の有無に関わらず共通): `assign_offspring_cells`
(`scent_spatial.py:128`)。

```python
def assign_offspring_cells(parent_indices, old_cell_of_agent, grid_width, grid_height, rng):
    # 各親の最初の子 -> 親の(この世代終了時点での)旧い格子位置そのもの
    # 2人目以降の子 -> その親の旧位置に最も近い空き格子
    #   (親どうしのラウンドロビン順で割り当て、特定の親の子が
    #    他の親の子より先に近い空き地を取れないようにする)
```
(`scent_spatial.py:128-174`、呼び出しは`scent_spatial.py:558`)

- 最初の子は親の**移動後の最終位置**(`final_cells`、その世代の対戦・移動が
  終わった時点の位置)を引き継ぐ。
- 2人目以降は、`nearest_empty_cell`(`scent_spatial.py:104`)がトーラス上の
  Chebyshev距離で近い順に空き格子を探す——**探索範囲は近傍mではなく、
  グリッド全体**(`max_d = max(width, height)`まで輪状に広げて探す、
  `scent_spatial.py:115`)。人口密度が1未満(`population_size` <
  `grid_width * grid_height`)なので、近くに空きがなくても見つかるまで
  探索範囲を広げるだけで、「席が見つからない」という事態は構造的に起こらない
  (`nearest_empty_cell`のdocstringも「shouldn't happen given this module's
  population/grid-size invariant」と明記)。
- 環モデルの局所配置と同様、ここでも「席の奪い合い」は起きない——
  子の総数は常にpopulation_sizeちょうどで、配置は単に「どこに座るか」を
  決めるだけ。

**環モデルと同じ結論が成り立つ**: 相互作用する範囲(対戦相手)は近傍
(移動ありの場合は世代内で変わる)だが、次世代の席を争う範囲は常に集団全体で、
局所的な繁殖の定員という仕組みは存在しない。

## 判断のまとめ

**Taylorの打ち消しは、このモデルでは起きにくいと判断できる。** 理由:
Taylor(1992)の打ち消しが成立するには、近くの個体どうしが**局所的に限られた
数の繁殖機会(次世代の席)**を奪い合う必要があり、それによって利他行動が
自分の系統の局所的な繁殖機会を直接圧迫することが前提になる。しかし本モデルの
繁殖は、環モデル(局所配置・シャッフルいずれも)・2次元の匂いモデル(N=100・
N=1000、M0/M1/M2・low いずれも)のすべてで、**集団全体を母集団とする単一の
ルーレット選択**(`spatial.py:723`、`scent_spatial.py:544`)であり、
各個体の期待子数は集団全体のpayoff合計に対する比率だけで決まる。局所配置・
匂いによる移動が作るのは、対戦相手(相互作用する範囲)の局所性と、子の
**配置先**(次に誰の隣に座るか)の局所性だけで、「今この瞬間、誰が子を持てる
か」という繁殖の機会そのものには、局所的な定員制約がどこにも存在しない。
この構造上の前提(相互作用する範囲=次世代の席を争う範囲)が成り立たないため、
環の局所配置で観察されたβ_ctx(K_out)が負である効果は、Taylorの打ち消しに
よって弱められていないと考えられる。

ただし、**完全には判断できない点がある**: 本確認はTaylorの機構が要求する
「局所的な繁殖定員」というメカニズムの有無をコードから直接確認したもので、
より間接的な経路(例えば、近傍の個体数の分布`var_opponent_count`や
`isolated_fraction`が、対戦ラウンド数の正規化を通じてpayoffに与える影響が、
局所的な混み具合と相関し、それが間接的に何らかの打ち消しに似た効果を生んで
いないか)までは確認していない。この間接的な経路の有無は、コードを読むだけ
では判断できない(シミュレーションでの確認が必要)。

## 追加シミュレーションの案(実行していない)

Taylorの前提(相互作用する範囲=次世代の席を争う範囲)を直接再現する条件を
作り、β_ctx(K_out)が変化するか(0に近づく、または符号が変わるか)を見る。

**案**: 環モデルの局所配置に、「次世代の親選択を、集団全体ではなく
各リング位置の近傍m人に限定したルーレット選択」に変更する条件を追加する
(現状の`run_coupled_evolution_opponent_count`の`parent_indices`の抽出
[`spatial.py:723`]を、`range(population_size)`から「空く席の周辺m人」に
制限する変更が必要——ただしこれはコード変更であり、本確認の範囲外なので
設計のみ)。既存の局所配置(m=8)と同じ対戦相手数mで、親の抽出範囲だけを
対戦の近傍と一致させる。

**おおよその計算量**: 1世代あたりの対戦コストは既存の局所配置と同じ
(O(population_size×m))で、選択部分の計算量はむしろ軽くなる(全体
`population_size`人からではなくm人からの抽出)。既存の局所配置
(population_size=100、k=8、5000世代)が1 seedあたり約8分だったことから、
同程度かそれより短いと見込まれる。まず様子を見るための探索的な実行として、
k=8のみ・seed 10本・5000世代なら、Macで6コアなら(--workers 5)
10 seed÷5並列×約8分/seed ≈ 15〜20分程度で結果が得られる見込み。本格的に
m=4,8,16,32の4値で確認するなら、その4倍(seed数を50本に増やすなら
さらに5倍)の計算量になる。
