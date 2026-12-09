# Dendro — 為「譜系／樹／分枝」數學設計的 39 形式 DSL

> 第一輪 12 + 第二輪 6 + 第四輪 15 + 第五輪 6 = 39 個形式（見 §12–§16）。

> 語言實作：`dendro/core.py`（lexer + Pratt parser）、`dendro/interp.py`（求值器 + 內建庫）、
> `dendro/num.py`（數值核心）、`dendro/power.py`（功效能）、`dendro/dynsys.py` + `dendro/dyngen.py`
> （動力系統／高階邏輯／樹與族群／超圖）、`dendro/compat.py`（Python 3.15 語法層）。
> 程式：`dendro/programs/*.dendro`（第二輪 10 個）、`dendro/programs3/*.dendro`（第三輪 14 個）。
> 執行：`python3 -m dendro.run_dsl`（第二輪）、`python3 -m dendro.run_dsl3`（第三輪）；
> 測試：`python3 -m pytest tests -q`。

Dendro 不是通用語言，而是「把數學結構直接寫成語法」的專用語言：**每一個形式都對應一類數學物件**
（命題、全稱、最小不動點、**二階邏輯、有界 LTL**、硬體排程、**功效能帳本、記憶體分塊**、
樹、樹走訪、模式比對、物種母函數、管線、軌道、不確定集、一致性圖、**族群演化、超圖譜**）。
主題 16–25（第二輪）與 8/20/21/22/25/28/31/35/39/41/46/50/51/68（第三輪）就是
「用這些形式把定理寫下來，再讓電腦算出數字並三軌互檢」。

---

## 0. 詞法與表達式

| 類別 | 語法 |
|---|---|
| 數 | `1`、`2.5`、`1e-9`、`1.5e3`；`i` 為虛數單位（`1j` 寫作 `1 * i`） |
| 字串 | `"text"` |
| 串列／矩陣 | `[1, 2, 3]`、`[[1,0],[0,1]]`（矩陣就是串列的串列） |
| 運算 | `+ - * / % ^ **`、比較 `== != < <= > >=`、邏輯 `&& || !` |
| 其他 | 索引 `A[0][1]`、屬性 `o.watch`、呼叫 `f(x, y)`、λ `\x, y -> x*y`、條件 `if c then a else b` |
| 註解 | `#` 到行尾 |
| 綁定 | `let 名稱 = 表達式`（名稱可以是 `eps`、`max`、`watch` 等保留字） |

λ 與高階函數（`map / filter / reduce / zip / take / rev / sort`）讓「算子作用在集合上」可以直接寫。

---

## 1. 三個高階複雜邏輯形式（L1–L3）

### L1 — `claim`：帶假設的命題

```
claim 名稱 := 命題 [given 前提]
```

求值後得到 `{name, holds, value, given}`。`holds = bool(命題) and bool(前提)`。
**用途**：把「定理」寫成程式裡可被機器檢查的斷言。

```
claim defect_bound := delta <= bound
claim henderson_identity := normfro(sub(A, recon)) < 1e-12
```

### L2 — `forall`：有限全稱，帶反例見證

```
forall x in 集合 { 主體 }        # 主體最後一個值為真/假
forall x in 集合 where 條件       # 單一表達式版本
```

回傳 `{holds, n, n_true, witness}`；`witness` 是第一個反例（若全真則 `None`）。
**用途**：格的代數定律、參數族的均勻性質、對所有節點成立的結構歸納。

```
forall a in [0,1,2,3] { forall b in [0,1,2,3] { join(a,b) >= a && join(a,b) >= b } }
forall e in [0.001, 0.004, 0.016] { consistent(net(4, edges, [I2, conj(e), F, I2])).max_residual < 0.05 }
```

### L3 — `lfp`：最小不動點 + 收縮率憑證

```
lfp \x -> 表達式 from 初值 [eps 容差] [max 步數]
let 名稱 = lfp \x -> ... from ... eps ... max ...
```

回傳 `{x, iters, contraction, last_step, a_posteriori_bound, orbit}`。
`contraction = d_{k+1}/d_k`（實測收縮率），`a_posteriori_bound = ρ/(1-ρ)·d_last`
是 Banach 不動點定理的後驗誤差界。載體可以是**實數、向量或矩陣**。

```
let Tm = lfp \X -> add(eye(5), matmul(P, X)) from zeros(5) eps 0.0 max 40
let Gs = lfp \X -> add(eye(3), scale(matmul(A, X), 0.5)) from zeros(3) eps 1e-13 max 300
```

> 主題 21 的 Henderson 分解、主題 19 的分枝預解式、主題 18 的 Kleene 迭代都是同一個 L3。

---

## 2. 硬體協作 + 效能／效率形式（H1）

### H1 — `kernel`：排程、運算量與能量模型

```
kernel threads=N lanes=N dtype=f32|f64 { 主體 }
```

同一段主體以兩種排程各跑一次：

* `naive`：純量迴圈（每 lane 一次乘加）；
* `lanes`：`lanes` 路徑分塊，用多個累加器打斷相依鏈。

回傳 `{naive:{value,ops,seconds}, lanes_run:{...}, speedup, agree, energy_estimate_nJ, energy_model}`。
`energy_model = 3.7 pJ/FP64-FMA（f32 為 1.5）+ 0.9 pJ/byte DRAM`（Horowitz, ISSCC 2014），
能量是以**運算量**（`ops`）與搬移量（`ops×8 byte`）估的，因此可跨機器比較。

```
kernel threads=4 lanes=8 dtype=f32 { dot([1,2,3,4,5,6,7,8], [8,7,6,5,4,3,2,1]) }
```

---

## 3. 六個結構形式（D1–D6）

### D1 — `tree`：樹字面量

```
tree T = {1 | {2 | 3}}          # {…|…|…} 是分支；裸值是葉
tree T = {{1 | 1} | {1 | {1 | 1}}}
```

葉的標籤可以是任意表達式（`{… | 40 + eps | …}`），因此可對同一形狀取有限差分。

### D2 — `walk`：樹走訪／摺疊

```
walk postorder|preorder|level 樹 as V { 主體 }
```

`V` 提供 `label`（葉的標籤；分支為 `None`）、`kids`（子節點**主體的回傳值**）、
`arity`、`depth`、`sub`（子樹本身）。後序走訪讓「遞歸編碼、子樹大小、型別 join」
一行寫完；前序可用來做帶深度的標記。

```
let enc = walk postorder T as V { if V.arity == 0 then [V.label, 0]
                                  else matmul(W, reduce(add, V.kids, [0, 0])) }
```

### D3 — `match`：結構分派

```
match 樹 { leaf(x) => 表達式 ; branch(xs) => 表達式 ; _ => 表達式 }
```

`xs` 是子樹串列。配合 D1 可對「葉／枝」分別給出語意。

### D4 — `species`：物種母函數（精確有理數）

```
species 名稱 = 表達式 order N
```

可用 `X`（單點）、`1`、`+`、`*`、`SEQ(·)`、`SET(·)` 與自我引用 `名稱`。
求解是以 `Fraction` 在截斷幂級數環中做不動點迭代，因此係數是**精確的**。

```
species S = X * SEQ(S) order 12            # 平面樹 = Catalan
species M = 1 + X * M + X * X * M * M      # Motzkin
species Y = X * SET(Y) order 10            # n! [x^n]Y = n^(n-1)（Cayley）
```

`名稱[k]` 取係數；`名稱.coeffs` 取前 13 項。

### D5 — `|>`：管線（算子串接）

```
A |> rho                                    # 譜半徑
eye(2) |> trace |> abs
```

左結合，`x |> f` 等價 `f(x)`，`x |> f(a)` 等價 `f(x, a)`——把「先取矩陣再取譜半徑」
寫成資料流。

### D6 — `orbit`：迭代軌道

```
orbit 變數' = 步進式 from 初值 steps N watch 觀測式
let o = orbit x' = x*x - 0.5 from 0.1 steps 20 watch abs(x)
```

回傳 `{orbit, watch, final, rate, limit, steps}`；`rate` 是 `watch` 序列（正項）的對數成長率，
即軌道的**指數率**。狀態可以是向量：`v' = [0.5*v[0], 1.4*v[1]]`，於是可直接觀察
穩定／不穩定流形的角度收縮。

---

## 4. 兩個「集合論」形式（D7–D8）

### D7 — `uncertain`：不確定集與魯棒譜

```
uncertain radius R around A { 主體 }
```

回傳 `{rho, abscissa, normal, certified_bound = rho+R, stability_radius, eigenvalues,
uncertainty_radius}`，並在主體中綁定 `DeltaMax = R`。

> 這正是 Bauer–Fike 圓盤界的「語法化」：`spec(A+Δ)` 落在半徑 `R·κ` 的圓盤裡；
> 對正規矩陣 `κ = 1`，界是銳的。

### D8 — `consistent`：分枝圖的一致性憑證

```
consistent( net(節點數, [[u,v], ...], [每個節點的算子, ...]) )
```

沿所有根到節點路徑計算路徑乘積，回傳 `{max_residual, consistent, detail, n_nodes}`；
`max_residual` 是所有菱形上「兩條路徑算子差」的最大 Frobenius 範數——即圖的**上同調缺陷**。

```
consistent(net(4, [[0,1],[0,2],[1,3],[2,3]], [I2, F, F, I2])).max_residual < 1e-12
```

---

## 5. 內建庫（第二輪 104 個；第三輪擴充到 133 個，新增清單見 §10）

* **線性代數**：`eye zeros diag trace transpose mm mv dot matmul matpow inv det2
  normfro norminf norm1 norm2 specnorm cond charpoly eig rho abscissa jacobi companion
  randmat blocktri rank1 unit add sub scale symm nnz`
* **譜系／樹**：`leaf branch size depth leaves render pathprod netsum arborescences
  tabular parentM mendel`
* **譜／魯棒**：`kappa（=1/|yᵀx|） dist_inst（到不穩定的距離）`
* **統計／序列**：`sum prod mean sd var fit_rate linspace range map filter reduce zip
  take rev sort head last cat len comb`
* **常數**：`pi e i inf true false`；`print/show` 供示範。

---

## 6. 形式 ↔ 主題對照

| 形式 | T16 | T17 | T18 | T19 | T20 | T21 | T22 | T23 | T24 | T25 |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 claim | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| L2 forall | ✓ | | ✓ | | ✓ | | ✓ | ✓ | ✓ | |
| L3 lfp | | | ✓ | ✓ | | ✓ | | | | |
| H1 kernel | | | | ✓ | | | | | | ✓ |
| D1 tree | | ✓ | ✓ | | | | | ✓ | ✓ | |
| D2 walk | | ✓ | ✓ | | | | | ✓ | | |
| D3 match | | ✓ | ✓ | | | | | | ✓ | |
| D4 species | | | ✓ | | | | ✓ | | ✓ | |
| D5 pipe | | | | | | | ✓ | | | |
| D6 orbit | | | | ✓ | | | | | ✓ | ✓（×5） |
| D7 uncertain | | | | | ✓ | | | | | |
| D8 consistent | ✓ | | | | | | | | | |

十個程式共 **60 條 claim、8 條 forall**，全部成立；與 Python 軌的 **21 項交叉驗證**全部吻合
（`report2/dsl_results.json`）。

---

## 7. 為什麼是這 12 個形式（設計理由）

1. **高階複雜邏輯（L1–L3）**：定理需要「命題—全稱—不動點」三種量詞結構。最小不動點是
   譜系代數（Henderson 分解）、型別推導（Kleene）、分枝預解式（Gelfand）的共同核心，
   所以必須是**一等語法**，而且回報收縮率當作收斂憑證。
2. **硬體協作（H1）**：把「排程（threads/lanes/dtype）」寫進語法，同一段數學在兩種排程下
   各跑一次並比較運算量與能量——效能／效率因此是**語言的一等公民**，不是事後 benchmark。
3. **結構形式（D1–D5）**：樹、走訪、分派、物種母函數、管線分別對應「物件、摺疊、
   模式、生成函數、算子串接」——這是 16–25 的全部數學語彙。
4. **對偶形式（D6–D8）**：軌道（動態）、不確定集（魯棒）、一致性（圖）分別捕捉
   「時間演化、參數擾動、拓撲一致性」三種動態性。

---

## 8. 第三輪新增的六個形式（L4、L5、H2、H3、D9、D10）

### L4 — `logic`：有界**二階（高階）邏輯**，量化「關係」

```
logic 名稱 := forall R/2 [S/1 …] size N base {all|refl|sym|irrefl|total|eq|succ} { 公式 }
logic 名稱 := exists R/2 … size N base … { 公式 }
```

* 變數 `R/2` 的值域是「論域 U（|U| = N）上所有 2 元關係」＝ 𝒫(U²)，因此這是**二階量化**：
  量化的對象不是元素，而是整個關係。
* 求值＝對 base 指定的關係族**窮舉**（bounded model finding）：
  * `forall`：族中每個關係組合都使 φ 真 → `holds`；否則回傳第一個**反例模型** `countermodel`。
  * `exists`：存在一組關係使 φ 真 → `holds` 並回傳**見證模型** `witness`。
* `base` 可限定族：`all`（全部 k 元關係）、`reflexive`、`symmetric`、`irreflexive`、`total`、
  `eq`（僅等於關係）、`succ`（循環後繼）。族的大小回報在 `total`，已檢查數在 `checked`。
* **公式文法**：`all x : φ`、`some x : φ`、`R(x,y)`、`x = y`、`x != y`、`φ -> ψ`、`φ && ψ`、
  `φ || ψ`、`!φ`、`( φ )`。公式中的自由變數會自動以 `all` 封閉。
* 論域上限 5（`2^{N^k}` 的窮舉代價）。

```
logic tarski := forall R/2 size 3 base refl { all x : R(x, x) }          # 64/64 成立
logic sat    := exists R/2 size 3 base all { some x : all y : R(x, y) } # 見證 R = {(0,0),(0,1),(0,2)}
logic order  := forall R/2 size 4 base total { all x : all y : x = y || R(x, y) || R(y, x) }
```

> 用途：把「某個結構性質對**所有**關係成立／**存在**某個關係成立」寫成機器可檢查的語句；
> 第三輪用它在 T68 驗證連通性與全序性。

### L5 — `temporal`：有界 **LTL** 模型檢查

```
temporal 名稱 := steps N from X0 by STEP check always     PRED
temporal 名稱 := steps N from X0 by STEP check eventually PRED
temporal 名稱 := steps N from X0 by STEP check until P then Q
```

* 在 `x_{k+1} = STEP(x_k)` 產生的 N+1 點軌道上求值 `□P`、`◇P`、`P U Q`。
* 回傳 `{holds, violated_at | first_true | witness, trace_length, trace, expansion_ok}`。
* `expansion_ok` 逐點驗證展開律 `P U Q ≡ Q ∨ (P ∧ X(P U Q))`——**語義與實作互檢**。
* 狀態可為向量（`[1.0, 0.0]`）或純量（自動升為 1 維）。

```
temporal conv := steps 20 from [1.0] by (\s -> [0.5 * s[0]]) check eventually (\s -> s[0] < 1e-3)
temporal absb := steps 60 from 0.5 by (\x -> [0.5 + (x[0] - 0.5) * 0.9]) check eventually (\s -> s[0] < 0.99)
```

### H2 — `energy`：功效能帳本（低階硬體協作）

```
energy 名稱 [cap=焦耳] [freq=Hz] [volt=V] [tech=nm] [alpha=切換活性] [leak=µA] [cap_ff=fF] { 區塊 }
```

* 執行區塊時計數：builtin 呼叫數（`calls`）、觸及的純量數（`bytes = 8·觸及數`）、
  `kernel` 內的 FMA 數（`ops`）。
* 能量模型：`E_dyn = α·C·V²·N_switch`、`E_static = V·I_leak·t`（`t = cycles/f`）；
  常數沿用 Horowitz ISSCC 2014（FP64 FMA 3.7 pJ、FP32 1.5 pJ、DRAM 0.9 pJ/byte）。
* 回報 `{ops, calls, bytes, energy_j, e_dyn_j, e_static_j, seconds, power_w,
  ops_per_joule, landauer_j, eta, cap_ok}`。
* `eta = kT ln2·bits / E`（T=300 K）就是**熱力學效率**；`cap_ok` 檢查是否在預算內。

```
energy budget cap=1e-6 freq=2.5e9 volt=0.8 { let x = dot([1,2,3],[4,5,6]) }
```

### H3 — `tile`：記憶體階層／分塊成本模型

```
tile 名稱 n=N block=B model=matmul|update|sweep cache=BYTES [elem=8] { 區塊 }
```

* `matmul`：Θ(n³) → Θ(n³/B + n²)（工作集 `3B²·elem` 需放進快取，否則 `fits_cache = false`）。
* `update`：Θ(n) → Θ(log n)（增量維護的記憶體足跡）。
* `sweep`：線性掃描，分塊無法改善（誠實回報 1×）。
* 回傳 `{dram_bytes_untiled, dram_bytes_tiled, traffic_gain, intensity_*, working_set_bytes,
  fits_cache, energy_untiled_j, energy_tiled_j, best_block}`。

```
tile t n=512 block=32 model=matmul cache=32768 { }     # 增益 30.1×，強度 0.2 → 6.02
tile u n=1024 block=1 model=update cache=32768 { }     # 增益 51.2×
```

### D9 — `evolve`：子樹交叉／突變的族群演化

```
evolve 名稱 pop=N gens=M seed=S rate=R elite=K
       select=tournament|truncation|roulette|rank
       mutate=subtree|point|grow|shrink
       cross=subtree|swap|none {
  fitness = \t -> 表達式
  init = 7
}
```

* `fitness` 是作用在樹節點字典上的函式（可用 `size(t)`、`depth(t)`、`leaves(t)`、`render(t)`）。
* 回傳 `{best, best_fitness, mean_fitness, trajectory, diversity_entropy, mean_size,
  unique_fraction, generations, population, operators}`。
* 選擇以錦標賽／截斷／輪盤／排名實作；突變含子樹、單點、生長、縮減；交叉含子樹、交換、關閉。

### D10 — `hyper`：超圖／超樹拉普拉斯譜

```
hyper 名稱 order=K nodes=N edges=[[0,1,2], …] { 區塊 }
```

* 建關聯矩陣 `H`、團展開 `L = D − H W Hᵀ`、正規化 `L_sym = I − D^{-1/2}(HWHᵀ)D^{-1/2}`
  （D 取**加權度數**，才能與 Cheeger 不等式對應）。
* 可存取：`G.H G.L G.Ln G.spectrum G.spectrum_norm G.lambda2 G.components
  G.zero_eigenvalues G.cheeger G.is_hypertree G.ranks`。
* 判定：零特徵值重數 = 連通分量數；`λ₂/2 ≤ h ≤ √(2λ₂)`；GYO 超樹條件。

---

## 9. 第三輪：形式 ↔ 主題對照

| 形式 | T08 | T20 | T21 | T22 | T25 | T28 | T31 | T35 | T39 | T41 | T46 | T50 | T51 | T68 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 claim | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| L2 forall | | | | | | | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| L3 lfp | | | | | | | ✓ | | | | | | | |
| L4 logic | | | | | | | | | | | | | | ✓ |
| L5 temporal | ✓ | ✓ | | | | ✓ | ✓ | | ✓ | | ✓ | | | |
| H1 kernel | | | | | | | | | | | | | | |
| H2 energy | ✓ | ✓ | | | | | | ✓ | | | | ✓ | ✓ | |
| H3 tile | | ✓ | | | | | | ✓ | | | | | ✓ | |
| D1 tree | | | ✓ | ✓ | ✓ | | ✓ | | | ✓ | | | ✓ | |
| D2 walk | | | ✓ | | ✓ | | ✓ | | | ✓ | | | | |
| D3 match | | | | ✓ | | | | | | | | | | |
| D4 species | | | | | ✓ | | | | | | | | | |
| D5 pipe | | | | | | | | | | | | | | |
| D6 orbit | | | | | | ✓ | | | ✓ | | | | | |
| D7 uncertain | | | | | | | | | | | | | | |
| D8 consistent | | | | | | | | | | | | | | |
| D9 evolve | | | ✓ | ✓ | ✓ | | | | | ✓ | ✓ | ✓ | | |
| D10 hyper | | | | | | | | | | | | | | ✓ |

14 個程式共 **91 條 claim、7 條 forall**，全部成立；與 Python 軌的 **37 項交叉驗證**全數吻合
（`report3/dsl_results.json`）。

---

## 10. 新增內建（第三輪 +29，合計 133）

* **高階邏輯／時態**：`logic/temporal` 為形式；輔助 `entropy`（權重或標籤自動判別）。
* **功效能**：`landauer(bits)`、`dvfs()`、`opsj(ops, E)`、`cache(n, block, model, bytes)`。
* **超圖／譜**：`spec(A)`、`lap(n, edges)`、`nlap(n, edges)`、`incid(n, edges)`、`hyptree(n, edges)`、
  `comps(n, edges)`、`cheeger(n, edges)`、`lambda2(n, edges)`。
* **動態結構／搜尋**：`merges(n)`（二進位計數器實測）、`segheight(n)`、`qnodes(n)`、
  `ucb(q, n_i, N, c)`、`regret(means, budget, seed)`、`price(w, z, z_c)`、`wf(pop)`、`gap(T)`、`chainvar(T, t)`。
* **演化／樹**：`cross(a, b, seed)`、`mutate(a, seed, rate)`、`randtree(n, seed)`、`canon(n)`、`pathlen(t)`、
  `newton(F, x0, mode, steps)`、`secant_res(B, s, y)`。

---

## 11. 為什麼再加上這 6 個形式（設計理由）

1. **二階邏輯（L4）**：第一輪的 L1–L3 只能量化「元素」與「不動點」；但 T68（超圖譜）、T31（展開）
   的定理本質上是「對所有關係／所有代換都成立」。要讓機器檢查這種語句，量詞必須能跨到
   **關係層**——這正是高階邏輯的最小可行切片。
2. **有界 LTL（L5）**：13 個主題裡有 6 個是「動態系統最終會怎樣」（收斂、吸收、鎖定、停止）。
   `□/◇/U` 是這些陳述的最短語法，且可在有限軌道上判定。
3. **功效能（H2）＋記憶體（H3）**：第二輪的 H1 只比較兩種排程的快慢；若要談「效率」，
   必須有能量與記憶體流量的**帳本**。H2/H3 讓「省多少焦耳、少搬多少 byte」變成語言的輸出，
   而不是報告裡的估計（T35 的 25.6×／51.2× 就是這樣算出來的）。
4. **族群演化（D9）**：T21/T22/T41/T46/T50 共用「變異—選擇—遺傳」骨架，
   與其為每題寫一次樣板，不如把算子（select/mutate/cross）變成語法參數。
5. **超圖（D10）**：T68 的物件不是圖而是**高階邊**；`L = D − H W Hᵀ` 需要 `H`、秩、連通性
   等一組一致的欄位，做成形式才不會每題各自重算。

---

# 第四輪：高階複雜邏輯 12 + 硬體協作 3（形式總數 18 → 33）

> 讀法聲明：第四輪要求「12 個語法形式用於高階複雜邏輯，另 3 個用於低階硬體協作與功效能」，
> 本專案採用 **12 + 3 = 15 個新形式**（總計 33）。12 個邏輯形式與 12 個主題**一一對應**，
> 故「形式 ↔ 主題」是雙射。

## 12. 十五個新形式的語法

所有新形式共用同一形狀：`<form> NAME := key=值 key=值 …`。值的詞法有三種：

| 詞法 | 例子 | 說明 |
|---|---|---|
| 數值表達式 | `n 512`、`density 0.25`、`steps k+1` | 以現有表達式文法求值 |
| 識別字（word） | `term plus` | 先查環境，找不到再當字面字串 |
| 高階公式 | `goal A -> B`、`given [A, B]` | 沿用 §3 的 `logic` 公式文法，經 `hol_to_sequent` 轉為相繼式 |
| 數值列表 | `blocks [2, 2]`、`incidence [[2, 2]]` | 可嵌套 |

### L6 `orbitgen` — 軌道泛化連續迭代（主題 1）
```
orbitgen O := steps 40 eps 0.05
```
輸出 `spectral_radius / rate_measured / rate_residual / generic_rate / perturbation_norm /
lipschitz_ok / ladder / orbit`。定理：收斂率 = ρ(A)（定理 1.1）；ρ(A+E) 對 E 是 1-Lipschitz（定理 1.2）。

### L7 `cegar` — 反例引導抽象精化（主題 2）
```
cegar C := bits 4 bad 13 maxiter 24 guard 1
```
輸出 `iterations / predicates / block_sizes / abstract_states / abstract_safe /
concrete_reachable / nested / history`。隨機系統：$n$ 位元計數器，**進入 bad 的邊被守衛封鎖**。
定理 2.1：至多 $n+1$ 次迭代即證安全；定理 2.2：bad 的塊大小 $2^n\to\cdots\to1$ 單調收縮。

### L8 `depend` — 依賴型別證明項 + LJ（主題 3）
```
depend D := term plus n 2 m 1
depend S := term id goal A && B given [A, B]
```
`term` ∈ {`id`,`succ`,`two`,`plus`,`iter`}（λΠ 標準項庫）。輸出型別、正規形、步數、
`subject_reduction_ok`、`iteration_spectrum`（斜率恰 3）與（若有 `goal`）`sequent`。
定理 3.1：主體歸約保型；定理 3.2：`plus k m` 的歸約步數 $=3k+3$。

### L9 `tensor` — 鍵維度截斷 RG（主題 4）
```
tensor T := chimax 4 steps 6
```
輸出 `eigs / trunc_err / trunc_err_residual / one_step_fixed_point_gap / rel_error`。
定理 4.1：$\|T-P_\chi TP_\chi\|_2=|\lambda_{\chi+1}|$；定理 4.2：RG 一步到固定點；
定理 4.3：平方放大下相對誤差飽和。

### L10 `prism` — Frobenius 迭代濾子（主題 5）
```
prism P := p 2 n 4 depth 6
```
輸出 `filtration_dims / gr_dims / slopes / frobenius_is_ring_hom / FV_eq_VF_eq_p /
witt_phi_identity / teichmuller_roots`。定理 5.1：$\dim\mathrm{im}(\varphi^k)=p^{n-k}$；
定理 5.2：$F\circ V=V\circ F=p$。

### L11 `spectral` — 亞黎曼幾何與次傅立葉擴散（主題 6）
```
spectral H := nwalk 40
```
輸出 `geo / geo_exponent / volumes / Q_measured / return_probs / diffusion_exponent`。
定理 6.1：$L=\sqrt{2\pi z}$（指數 ½）；定理 6.2：$p_n\sim n^{-Q/2}=n^{-2}$。

### L12 `milstein` — SDE 高階迭代（主題 7）
```
milstein M := levels 6 trials 200
```
輸出 `sizes / euler_err / milstein_err / euler_order / milstein_order / ratio_at_n`。
定理 7.1：Euler 強階 ½、Milstein 強階 1。

### L13 `teich` — 跨宇宙對數（主題 8）
```
teich X := p 3 prec 4 twists 5
```
輸出 `complex_side / log_residual / teichmuller_lifts / orbit_spectrum / p_adic_log_ok /
p_adic_log_additive`。定理 8.1：$\log|q|=-2\pi\operatorname{Im}\tau$ 且
$\log_p(a^p)=p\log_p(a)$——兩宇宙共用「把乘法化為加法」。

### L14 `mirror` — 同調鏡像對稱（主題 9）
```
mirror K := order 10
```
輸出 `period_ode / ode_residual_max / lambda_series / jacobi_theta_identity /
fm_square / fm_is_minus_I / fm_orthogonal / s_involution`。
本形式**推導**Picard–Fuchs 算子（精確線性代數），並以 $\theta$ 函數與
Fourier–Mukai（$\mathrm{FM}^2=-I$）交叉驗證。

### L15 `floer` — Floer 同調與偽全純曲線（主題 10）
```
floer F := k 1 steps 4000
```
輸出 `n_crit / d2_zero / hf_ranks / area_residual_max / critical_points / areas`。
定理 10.1：$HF_*(L_0,L_1)\cong H_*(S^1)$ 且與 $H$ 無關；定理 10.2：條帶面積 $=\Delta H$。

### L16 `cstar` — C*-代數與 K-理論（主題 11）
```
cstar A := blocks [2, 2] incidence [[2, 2]]
```
輸出 `k0_rank / k1 / order_unit / trace_dim / trace_invariance_ok / snf_invariants /
relative_k0`。定理 11.1：$K_0=\mathbb Z^r$、$K_1=0$；定理 11.2：相對 $K_0$ 的攪撓由
Smith 不變因子決定（$M=(2,2)$ ⇒ $\mathbb Z/2$）。

### L17 `dendroid` — 樹範疇與嫁接（主題 12）
```
dendroid D := size 4
```
輸出 `graft_checks / graft_failures / associativity_ok / catalan / fuss3 / n_dendrices`。
定理 12.1：嫁接結合律（大小 ≤ size 上窮舉）；定理 12.2：Fuss–Catalan 計數。

### H4 `pipeline` — 管線協作
```
pipeline P := stages 5 ops 40 dep 1
```
輸出 `cycles_closed_form / cycles_simulated / agree / speedup_at_n / speedup_asymptote /
throughput`。定理 H4.1：$n+k-1$ 週期；定理 H4.2：相依延遲 $L$ ⇒ 吞吐上限 $1/\max(1,L)$。

### H5 `dvfs` — 功效能最優點
```
dvfs V := vdd 1.0 vth 0.3 alpha 1.3 cap 0.02 leak 1.0
```
輸出 `v_opt_grid / v_opt_golden / v_opt_leak_limit / energy_saving / delay_at_opt /
euler_residual / pareto`。歐拉條件 $2C(V-V_{th})^{\alpha+1}+\frac{\lambda}{k}V[3(V-V_{th})-\alpha V]=0$；
漏電主導極限 $V^\*=3V_{th}/(3-\alpha)$。

### H6 `sparsity` — 結構化稀疏的功效能
```
sparsity S := n 512 density 0.25 overhead 1.6
```
輸出 `ops_dense / ops_sparse / energy_dense_pJ / energy_sparse_pJ / energy_ratio /
speedup_roofline / memory_bound_sparse / beneficial`。定理 H6.1：加速比
$=\min(1/d,\text{頻寬上限})$；定理 H6.2：淨能量增益 $=1/(d\cdot\text{overhead})$。

---

## 13. 第四輪：形式 ↔ 主題對照

| 形式 | 主題 | 程式 | 三軌錨點 |
|---|---|---|---|
| `orbitgen` | T1 軌道泛化譜 | `t01_orbitgen` | ρ = 閉式特徵值 |
| `cegar` | T2 CEGAR 閉環 | `t02_cegar` | $n+1$、$2^{n-k}$ |
| `depend` | T3 依賴證明項 + LJ | `t03_depend`、`t03_sequent` | 步數斜率 3、可證性陰陽對照 |
| `tensor` | T4 鍵維度截斷 RG | `t04_tensor` | $\varepsilon(\chi)=\lvert\lambda_{\chi+1}\rvert$ |
| `prism` | T5 Frobenius 濾子 | `t05_prism` | $p^{n-k}$、$FV=VF=p$ |
| `spectral` | T6 次傅立葉擴散 | `t06_spectral` | 指數 ½、$Q=4$、$n^{-2}$ |
| `milstein` | T7 Milstein 迭代 | `t07_milstein` | 強階 ½ / 1 |
| `teich` | T8 跨宇宙對數 | `t08_teich` | $\log\lvert q\rvert$、$p-1$ 提升 |
| `mirror` | T9 同調鏡像對稱 | `t09_mirror` | ODE 殘差 0、$\mathrm{FM}^2=-I$ |
| `floer` | T10 Floer 同調 | `t10_floer` | $HF=(1,1)$、面積=Δ作用量 |
| `cstar` | T11 C*-K 理論 | `t11_cstar` | $\mathbb Z/2$ 攪撓 |
| `dendroid` | T12 樹範疇嫁接 | `t12_dendroid` | Fuss–Catalan、13563 次窮舉 |
| `pipeline` | H4 管線 | `h04_pipeline` | $n+k-1$ 週期 |
| `dvfs` | H5 功效能 | `h05_dvfs` | 歐拉條件 |
| `sparsity` | H6 稀疏 | `h06_sparsity` | roofline 上限 |

## 14. 為什麼是這 15 個形式（設計理由）

1. **一個主題一個形式**：第三輪的 6 個形式是「跨主題共用」（logic/temporal 服務 6 個主題）；
   第四輪的 12 個主題彼此數學結構差異太大（張量網路 vs C*-代數 vs 樹範疇），
   共用語法只會退化成「一個形式 + 12 個模式旗標」，所以一主題一形式。
2. **形式即憑證**：每個形式的輸出都攜帶殘差（`*_residual`、`*_gap`、`agrees` 等），
   讓「宣稱」與「計算」在同一份資料裡，而不是報告另外算一次。
3. **內部引擎可重用**：`cegar` 內含 Kripke + μ-演算；`depend` 內含 λΠ + LJ。
   這兩個引擎是**函式庫**（`logic3.modal_check/mucalc_check/prove/infer`），
   形式只是它們的語法糖——避免為形式再造一套求值器。
4. **硬體三分法**：管線（時間）、DVFS（能量×時間）、稀疏（資料移動）恰是功效能的三個正交軸，
   任何「低階協作」問題都可歸到其中之一。


# 第五輪：樹狀／譜／演化 6 個形式（形式總數 33 → 39）

> 1 個高階樹譜邏輯（`treespec`）+ 1 個硬體功效能（`hwpower`）+ 4 個支援形式
> （`evotree`、`mergetree`、`dynspec`、`cospec`）。每個形式以 `mode=` 分派到多個主題。

## 15. 六個新形式的語法

### L6 — `treespec`：高階樹譜邏輯

```
treespec A := mode subtree tree path nodes 6 quant forall attr rho op le value 2
treespec B := mode modal   tree star nodes 6 attr size value 2
treespec C := mode cospec  tree path nodes 6 tree2 star
```

* `mode=subtree`：對**所有連通子集**量化，`attr ∈ {rho, lam2, size, depth, deg, edges}`，
  `quant ∈ {forall, exists}`、`op ∈ {le, ge, eq}`；輸出 `holds`、`witness`／`counterexample`、
  `enumerated`、`satisfied`、`attr_min/attr_max`。
* `mode=modal`：求值 $\mu X.(\mathrm{pred}\lor\Diamond_cX)$ 或 $\nu X.(\mathrm{true}\lor\Diamond_cX)$
  （`attr`／`value` 決定謂詞），輸出 `satisfied`（節點集）與 `n_satisfied`。
* `mode=cospec`：以 **`Fraction` 特徵多項式**判定兩棵樹是否共譜（另附 `isomorphic`）。
* `tree=path|star|y|chain` 或 `edges=[[0,1],[1,2]]` 直接給邊。

### H7 — `hwpower`：硬體配合與功效能

```
hwpower HP := n 1048576 arity 16 cx 3 payload 8 header 25
```

縮減樹靜態能量 $E(a)=(n-1)[c_{op}+(c_xa^2+c_{msg})/(a-1)]$；
輸出 `closed_form_arity`（$=1+\sqrt{1+c_{msg}/c_x}$）、`golden_section`、`integer_best`、
`integer_offset`、`saving_ratio`、`depth_at_best`、`dvfs_v_star` 與逐 arity 能量表。

### E1 — `evotree`：演化／基因／家族

```
evotree EV := mode evolution steps 400 dt 0.01
evotree GF := mode genes p 0.33 d 0
evotree FM := mode family gens 12
```

* `evolution`：Price 殘差、Fisher 比值、Felsenstein 剪枝 vs 全枚舉。
* `genes`：親緣係數（遞迴 vs 路徑公式）、近交係數、$V_A=2pq\alpha^2$、育種者方程殘差。
* `family`：血統折半、$\log_2$ 斜率、代際算子特徵值、祖先數。

### M1 — `mergetree`：動態遞迴結合／裂解

```
mergetree JT := mode joint
mergetree FR := mode frag precursor 136 peaks [136, 118, 100, 90, 72, 44, 28]
```

* `joint`：平均連結凝聚，輸出 `merges`、`ultrametric`、`monotone`、`lw_residual`、`dynamic_consistent`。
* `frag`：質譜裂解樹 DP，輸出 `dp_score`、`brute_score`、`score_residual`、`explained`、`mass_balance_ok`。

### S1 — `dynspec`：譜工具（六個模式）

```
dynspec DS := mode dynamic n 7
dynspec MO := mode molecular n 6
dynspec CL := mode cluster clique 5
dynspec QG := mode graph lengths [1.0, 2.0, 1.5] kmax 20
dynspec TS := mode tensor cut 1
dynspec HY := mode hyper
```

`dynamic`（交錯／單調）、`molecular`（Hückel 譜）、`cluster`（Fiedler＋Cheeger）、
`graph`（量子圖譜）、`tensor`（多線性截斷）、`hyper`（超圖 Laplacian）。

### C1 — `cospec`：共譜

```
cospec CS := mode search nmax 10 graft 1
cospec CP := mode pair tree path nodes 6 tree2 star
```

`search` 回報首個共譜對（$n$、精確特徵多項式、`walks_equal`、`subtree_spectra_differ`、
嫁接實驗統計）；`pair` 直接判兩棵樹。

## 16. 第五輪：形式 ↔ 主題對照

| 形式 | 模式 | 主題 | 程式 | 關鍵結果 |
|---|---|---|---|---|
| `evotree` | evolution | T1 進化論-演變 | `t01_evotree` | Price 殘差 0、剪枝＝全枚舉 |
| `mergetree` | joint | T2 動態遞迴結合樹 | `t02_mergetree` | LW 殘差 0、超度量 |
| `dynspec` | hyper | T3 超譜樹 | `t03_dynspec_hyper` | nullity＝分量數、二分⇔$\lambda_{\max}=2$ |
| `dynspec` | graph | T4 量子圖譜重構樹 | `t04_dynspec_graph` | 一般／解耦分支、$k^2=\pi^2$ |
| `dynspec` | molecular | T5 分子譜分解樹 | `t05_dynspec_molecular` | $2\cos$ 閉式、加鍵單調 |
| `dynspec` | tensor | T6 張量譜樹 | `t06_dynspec_tensor` | 截斷誤差恆等式 |
| `mergetree` | frag | T7 質譜裂解樹 | `t07_mergetree_frag` | DP＝暴力、質量平衡 |
| `dynspec` | cluster | T8 譜聚類樹 | `t08_dynspec_cluster` | Cheeger 界、5+5 |
| `dynspec` | dynamic | T9 動態譜樹 | `t09_dynspec_dynamic` | 交錯違反量 0 |
| `cospec`／`treespec` | search／cospec | T10 動態共譜樹 | `t10_cospec` | 首對在 $n=8$、走道相同 |
| `evotree` | genes | T11 基因因子 | `t11_evotree_genes` | $F=1/16$、育種者方程 |
| `evotree` | family | T12 家族因子-込代 | `t12_evotree_family` | $\{1,1/2\}$、斜率 $-1$ |
| `hwpower` | — | H7 功效能 | `h07_hwpower` | $a^\*=4.425$、節能 36.5% |
| `treespec` | subtree／modal／cospec | H8 高階樹譜邏輯 | `h08_treespec_logic` | 子樹量化、μ 不動點 |

## 17. 為什麼是這 6 個形式（設計理由）

1. **兩個「本體」+ 四個「通道」**：`treespec` 是語言層（子樹量化／μ-演算／共譜判定），
   `hwpower` 是硬體層（能量最小化）；其餘四個形式是**通道**——把十二個主題的計算結果
   以可 claim 的結構化資料送進語言。避免「一個主題一個形式」導致 12 個幾乎相同的語法。
2. **`mode=` 而非新關鍵字**：第五輪的主題共享同一批數學物件（樹、譜、系譜），
   差別在「求值器」，所以用模式分派，格式與第四輪的 `treespec` 風格一致。
3. **殘差即憑證**：每個模式輸出都帶 `*_residual`／`*_gap`／`holds`，
   讓 `claim` 直接引用，不需要報告另行計算。

---

# 第六輪：規範形式／反演槓桿／元算子（6 個新形式，總數 45）

第六輪的形式都繞著同一個問題：**怎麼把「一條陳述」寫成機器可判定的東西**。
於是六個形式分成三層：`nf`（形式本體）、`lever`（範疇化的旗艦形式）、
`metaop` / `metaindex` / `slaving` / `coverage`（四個主題通道）。

## 18. `nf`：規範形式記錄與判定

```
nf NAME mode=build topic=T1
nf NAME mode=hash topic=T4
nf NAME mode=equal topic=T1 other=L2
nf NAME mode=dedupe
nf NAME mode=decide case=poly_expand
```

| 模式 | 回傳 | 說明 |
|---|---|---|
| `build` | 完整 NF 記錄（`hyp/obj/stmt/decide/algo/cert/nf_hash`） | 30 條記錄（14 主題 + 16 舊定理） |
| `hash` | `hash` | FNV-1a 64，與 Python 版本無關 |
| `equal` | `equal`、`hash_equal` | 忽略 `id`／`cert`，只比形式內容 |
| `dedupe` | `numbers`、`distinct`、`alias_groups` | 舊編號去重（22 → 16） |
| `decide` | `holds` + 憑證 | 驅動六個判定程序之一 |

`case=` 可取：`poly_expand`（多項式恆等）、`rat_telescope`（有理恆等）、
`sum_odd`（精確列舉）、`rooted_trees`（整數計數）、`harmonic_order`（階數／Selberg–Dixon）、
`path_laplacian`（譜判定）。

## 19. `lever`：反演槓桿的範疇化

```
lever L mode=lever phi=exp order 10      # 係數槓桿 ≡ 冪級數反解 ≡ 逆物種
lever CL mode=lever phi=catalan order 9  # 平面樹：1,1,2,5,14
lever IN mode=inverse phi=exp order 9    # 逆物種 ψ = t/φ
lever SP mode=species order 8            # φ = e^t ⇒ y_n = n^{n−1}/n!
lever PB mode=prufer n 6                 # Cayley 雙射見證（n^{n−2}）
lever OT mode=otter order 12             # Otter 公式 ⇒ A000055
```

`phi ∈ {catalan, one_plus, exp, fuss, composite}`。`mode=lever` 一次回報三件事：
`A_eq_B`（兩條獨立演算法逐係數相等）、`equation_residual_zero`（解真的滿足 `Y = xφ(Y)`）、
`inverse_residual_zero`（`ψ(Y(x)) = x`）。

## 20. `metaop`：元算子層

```
metaop M mode=operator     # T1：ad_A 是李代數同態、spec(ad_A) = 差集
metaop H mode=isomorphism  # T5：SᵀJS = J 精確檢驗、辛 vs 顯式能量漂移
metaop G mode=group        # T9：Noether 殘差 0、軌道平均梯度 ≡ 梯度
metaop F mode=functor      # T14：保核 ⇒ α 協變（殘差 0）
metaop J mode=jet depth 5 order 6   # T12：Faà di Bruno vs 符號展開
```

## 21. `metaindex`：元索引層

```
metaindex I mode=bridge bits 6 k 5     # T2：同構橋 recall 1.0、有損橋、兩層索引
metaindex X mode=compress n 48 blocks 4 # T11：4 倍參數壓縮下的容量
metaindex V mode=projection             # T13：跨系統不變量守恆
```

## 22. `slaving`：奴役／脈衝／蒸餾

```
slaving S mode=slaving   # T3：叉式分岔 x*=√(λγ)、奴役誤差 ×γ → 1/2
slaving P mode=pulse n 512 steps 200   # T8：NLS 孤子（質量守恆、振幅持續）
slaving D mode=distill   # T10：在線／離線迭代數比 ≤ 2
```

## 23. `coverage`：覆蓋／版本空間／因果

```
coverage C mode=env d 2 eps 25   # T4：ε=0.25 的 L∞ ε-網（eps 以百分數給）
coverage R mode=program p 11     # T6：版本空間 11 → 1、留出準確率 1
coverage K mode=learn            # T7：CPDAG + do-演算（精確 Fraction）
```

## 24. 十七個程式

| 形式 | 模式 | 主題 | 程式 | 主要 claim |
|---|---|---|---|---|
| `metaop` | operator | T1 元算子 | `t01_metaop` | 同態殘差 0、譜＝差集 |
| `metaindex` | bridge | T2 元索引 | `t02_metaindex` | 同構橋 recall 1、工作量 0.51 |
| `slaving` | slaving | T3 奴役迴圈 | `t03_slaving` | $x^\*$ 誤差 $<10^{-5}$、誤差×γ≈1/2 |
| `coverage` | env | T4 環境覆蓋 | `t04_coverage` | 16 點覆蓋 0 漏、半徑 0.125 |
| `metaop` | isomorphism | T5 辛結構 | `t05_hamgeom` | 辛判定、漂移比 0.004 |
| `coverage` | program | T6 規則學習 | `t06_rulelearn` | $\lvert VS\rvert$ 11→1、準確率 1 |
| `coverage` | learn | T7 因果正規形 | `t07_causnf` | do 殘差 0、CPDAG 相符 |
| `slaving` | pulse | T8 脈衝態 | `t08_pulse` | 質量漂移 $<10^{-10}$、持續活性 |
| `metaop` | group | T9 算子群 | `t09_opgroup` | Noether 0、並行≡串行 |
| `slaving` | distill | T10 蒸餾 | `t10_distill` | 迭代比 ≤ 2（同速） |
| `metaindex` | compress | T11 記憶 4× | `t11_mem4x` | 壓縮比 4、增益 4.57 |
| `metaop` | jet | T12 噴式遞歸 | `t12_lattice` | 殘差 0、次數 32 |
| `metaindex` | projection | T13 不變量 | `t13_invariant` | 生成樹 72、擾動被偵測 |
| `metaop` | functor | T14 域擴展 | `t14_functor` | 等距殘差 0、非等距 0.94 |
| `lever` | lever | 定理 L | `t15_lever` | A≡B、Catalan／Fuss 係數 |
| `lever` | prufer／otter／species | 範疇化見證 | `t16_species` | 雙射 1296、A000055 |
| `nf` | dedupe／decide | 規範形式引擎 | `t17_nf` | 22→16、六個判定程序 |

## 25. 為什麼是這 6 個形式（第六輪的設計理由）

1. **一層本體 + 一層旗艦 + 四層通道**：`nf` 是「陳述的本體」（可雜湊、可判等、可去重），
   `lever` 是本輪的數學旗艦（範疇化的可執行版本），其餘四個是把 14 個主題
   按「算子／索引／時間尺度／覆蓋」歸類的通道——而不是 14 個幾乎相同的語法。
2. **每個形式都可「殘差即憑證」**：`*_residual`、`holds`、`*_drift` 直接供 `claim` 引用。
3. **`nf` 讓去重變成可執行**：`nf_equal` 判定的不是字串，而是「假設排序後的正規代數式 +
   判定程序 + 演算法」，故 `2.1≡2.2`、`12.1≡12.2≡12.3` 這種編號冗餘會被機器發現。

---

# 第七輪：定理 ↔ 演算法（2 個新形式，總數 47）

第七輪把「定理」與「演算法」拆成**兩個形式**，而不是一個形式帶 `mode`。
差別是實質的：一條定理可以導出多個演算法，同一個演算法也可能由多條定理支撐；
語法上分開，才能把「往復」寫成程式而不是註解。

## 26. `theorem`：定理側

```
theorem S  := mode sweep                 # 六條新定理的總檢（flags + all_hold）
theorem T  := mode stmt  id=A1           # 陳述、演算法描述、判定程序、nf 雜湊
theorem T1 := mode cert  id=A1           # 完整憑證（積分／窮舉／精確矩陣）
theorem W  := mode chain chain=C         # 整條鏈：現象→定理→算法→定理→算法
```

| 模式 | 回傳欄位 | 用途 |
|---|---|---|
| `sweep` | `ids`、`flags`、`all_hold` | 一次驗完六條定理 |
| `stmt` | `stmt`、`title`、`algo`、`decide`、`hash` | 讀定理（含它導出的演算法描述） |
| `cert` | `cert`（全部數值／精確值）、`nf_hash` | 取憑證，供 `claim` 引用 |
| `chain` | `steps`、`n_steps`、`n_theorems`、`n_algorithms` | 把「往復」本身當資料 |

## 27. `algo`：演算法側

```
algo G1 := mode apply id=A1        # 免積分預測：sup_times_gamma、located_at、theory_location
algo G2 := mode apply id=A2        # 一維替代二維：improvement、x_end
algo G3 := mode apply id=B1        # 間隙下界：epsilon、recall_lower_bound、gap_min
algo G4 := mode apply id=B2        # 反解維度：curve、min_s_for_full_recall、certified_*
algo G5 := mode apply id=C1        # Horner：horner_eq_lever、expY_first_terms
algo G6 := mode apply id=C2        # 有限等比級數：psi_terms、three_agree、nilpotency_index
```

（本輪刻意**不做數值四捨五入**：`algo` 回傳的是原始浮點／精確分數，
三軌比對要求 DSL 與 Python 相對差 $<10^{-9}$。）

## 28. 八個程式

| 鏈 | 程式 | 形式 | 主要 claim |
|---|---|---|---|
| A1 | `r701_derive_a1` | `theorem`＋`algo` | 上確界×γ∈(0.48,0.55)、位置≈√(λγ/2)、殘差 $O(\gamma^{-2})$ |
| A2 | `r702_evolve_a2` | `theorem`＋`algo` | 改良倍數>γ、不動點 √(λγ)、倍數隨 γ 成長 |
| B1 | `r703_derive_b1` | `theorem`＋`algo` | soundness、slack<0.01、$\varepsilon<0.01$、$g_k>0.09$ |
| B2 | `r704_evolve_b2` | `theorem`＋`algo` | 封閉解、保證區上區間、最小維度 2、曲線 0.5→1.0 |
| C1 | `r705_derive_c1` | `theorem`＋`algo` | unipotent、det=1、環同態、Horner≡槓桿 |
| C2 | `r706_evolve_c2` | `theorem`＋`algo` | 冪零指數≤n、三軌一致、$\psi_k$ 逐項 |
| — | `r707_chain` | `theorem` | 三條鏈各 5 步、2 定理 2 算法 |
| — | `r708_sweep` | `theorem`＋`nf` | 六條全綠、雜湊互異、舊編號仍 16 |

## 29. 為什麼要第 47 個形式（第七輪的設計理由）

1. **兩個形式 = 兩種承諾**：`theorem` 承諾「這是可判定的陳述」（有 `decide` 與 `nf_hash`），
   `algo` 承諾「這是可執行的建構」（有輸入、輸出與誤差階）。混在一個形式裡，
   就會出現「陳述通過但演算法沒跑」的假綠。
2. **`chain` 模式把「往復」變成可檢驗的資料**：`n_theorems == n_algorithms == 2`
   是使用者要求「至少兩輪」的機器可讀版本。
3. **`algo` 不做四捨五入**：三軌驗證要求 DSL 與 Python 逐位一致，
   否則「定理→演算法」的對應會被浮點顯示掩蓋。
