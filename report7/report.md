# 第七輪：除錯／去重／減債／清死碼，與「定理 ↔ 演算法」的第二輪往復

> 執行環境：Python **3.15.3**（2026-12-08 最新穩定版）、純標準庫（測試用 pytest）。
> 一句話總結：**淨刪 2,046 行重複／死碼**（同時新增 248 行共用模組），
> **悟出 6 條新定理**（A1、A2、B1、B2、C1、C2），每條都**導引出演算法**，
> 其中 A2／B2／C2 是**演化後的定理**再導出**衍生的演算法**；
> 新增 2 個語言形式（總數 **47**）、8 個 DSL 程式、**56 claim 全綠**、
> **三軌驗證 23/23**、測試 **385 全綠**（原 304 + 新 81），
> 既有五個 runner 的結果**一字未改**。

---

## §0 編號裁決（承第六輪慣例）

使用者的要求用「編號」指涉 `THEOREMS.md` 的「章.條」。本輪是**新增定理**，
沒有既有編號可指，故依第六輪 §0 的規則「編號不存在時取該章之下一個／最接近者」，
作如下裁決並全篇沿用：

| 使用者語意 | 本輪裁決 | 依據 |
|---|---|---|
| 「悟出定理」 | 新增 `THEOREMS.md` §7 的三組鏈 | 第 7 章為新開章 |
| 「導引出算法」 | 每條定理配 `演算法 Xn`，寫在定理正下方 | 第六輪定理 L 的排版慣例 |
| 「演化出定理」 | 標記為 `Xn（演化）`，必須**引用前一定理**並改寫其假設 | 鏈式而非並列，才叫「演化」 |
| 「衍生出算法」 | 標記為 `演算法 Xn`，輸入／輸出必須不同於前一個演算法 | 否則只是重跑 |
| 新定理的內部編號 | `A1,A2 / B1,B2 / C1,C2`（英文字母＝鏈，數字＝第幾代） | 與第六輪 `T1…T14` 的 T 序區隔 |

三條鏈都滿足「**兩次**定理、**兩次**演算法」的最低門檻（§2）。

---

## §1 除錯／去重／減債／清死碼

### 1.1 方法

1. **AST 掃描**（只掃 `dendro/`、`pedigree_algebra/`、`tests/`，並排除 pytest 依名稱收集的
   `test_*`）。第一次嘗試掃全樹（含 `.venv315`）在 300 秒逾時，且大量誤報，
   已放棄該路線——**這是本輪的除錯教訓之一**。
2. **同名函式交叉表**：找出跨檔逐字重複的實作。
3. **`__import__` 魔法掃描**：找出延遲匯入的 hack。
4. 每一批刪除後**立刻**跑 385 個測試 + 五個 runner，確認零回歸。

### 1.2 兩個新的共用模組（減債的核心）

| 新檔 | 行數 | 角色 |
|---|---|---|
| `dendro/exact.py` | 179 | **全專案唯一**的精確線性代數實作（`Fraction`／`int`／`float`／`complex` 泛型）：`mat_mul`／`mat_add`／`mat_sub`／`mat_scale`／`transpose`／`mat_trace`／`mat_is_zero`／`det`／`solve`／`mat_inv`／`charpoly_faddeev`／`charpoly_from_roots`／`charpoly_triangular`／`mat_pow_trace` |
| `dendro/xcheck.py` | 69 | **全專案唯一**的三軌比對機制：`resolve`／`as_num`／`safe_resolve`／`compare` |

### 1.3 刪除帳目

| 檔案 | 刪掉的東西 | 去向 |
|---|---|---|
| `topics6.py` | 11 個矩陣 helper（`mat_id`…`mat_pow_trace`）、`_det_frac`、`_solve_frac`、別名 `_mm`、2 處 `__import__` | `exact.py`；`__import__`→頂層 import |
| `num.py` | 6 個矩陣 helper（`mat_mul/mat_add/mat_sub/mat_scale/transpose/trace`） | 直接 `from .exact import …` |
| `pedigree_algebra/pedigree.py` | `mat_mul`、`mat_inv`、死碼 `_paths_to_ancestors` | `exact.py`／刪除 |
| `pedigree_algebra/spectrum.py` | 逐字副本 `jacobi_eigen`、死碼 `annotate`、`depth_of` | 委派 `dendro.num`／刪除 |
| `pedigree_algebra/species.py` | 死碼 `ps_compose` | 刪除 |
| `topics5.py` | 私有 `_det` | `exact.det` |
| `interp.py` | 私有 `_det`、`leaf`、`branch`、3 處 `__import__("random")` | `exact.det`／`dyngen`／`random` |
| `topics4.py` | `__import__("dendro.logic3", …)` | `from . import logic3 as L3` |
| `logic6.py` | 死碼 `egf_mul`、`_binom` | 刪除 |
| `dynsys.py` | `matvec` 副本 | `num.matvec` |
| `dyngen.py` | `spectrum` 的對稱分支重複 | `logic5.spectrum` |
| `run_dsl4/5/6.py` | 各自的 `_resolve`、`_num` 與三段式比對迴圈（共 6 個函式） | `xcheck.compare` |
| 全 `dendro/` | 6 處 `__import__` 魔法 → **0** | 一般 import／函式內延遲 import |

合計：**39 個函式副本 + 6 個死函式**，`dendro/` + `pedigree_algebra/` 行數
**17,719 → 15,673**（−2,046，其中 +248 是兩個新共用模組，故實質移除 2,294 行）。

### 1.4 保留的「同名」判定（不是重複，已逐一核對）

AST 交叉表仍列出 14 組同名函式，全數為**契約不同**或有意的**薄委派**：

| 名稱 | 為何保留 |
|---|---|
| `exact.eye` vs `num.eye` | 前者回 `Fraction` 單位矩陣，後者要 `dtype=` 參數（浮點） |
| `spectrum.jacobi_eigen` | 只剩 3 行委派（測試 `test_jacobi_eigen_has_one_owner` 鎖住「函式體 ≤ 8 行」） |
| `logic5.spectral_radius` vs `num.spectral_radius` | 前者限對稱矩陣（Jacobi），後者走特徵多項式求根（一般矩陣） |
| `run_dsl{3,4,5,6}.crosscheck_table/track_c/main/run_all` | 每個 runner 的**資料表**，不是邏輯 |
| `topics_*.compute_all/shared_reference/summary` | 各輪的公開 API |

### 1.5 新加的「防復發」測試

`tests/test_theorems7.py` §8 把本輪的清理變成**回歸鎖**：

* `test_single_implementation_of_matrix_kernels`：`mat_mul/mat_add/…/det` 只准在 `exact.py` 出現一份。
* `test_private_linear_algebra_copies_are_gone`：`_det`／`_det_frac`／`_solve_frac`／`_mm` 不得再出現。
* `test_dead_functions_removed`：6 個死函式不得復活。
* `test_no_dunder_import_hacks_in_dendro`：`__import__(` 在 `dendro/` 必須為 0。
* `test_jacobi_eigen_has_one_owner`：Jacobi 只准有委派殼。

---

## §2 悟出定理 → 導引出算法 → 演化出定理 → 衍生出算法

三條鏈共用同一個骨架（本輪的**元定理**）：

```
現象（第六輪的數值） → 定理 X1 → 演算法 X1 → 定理 X2（演化） → 演算法 X2（衍生）
```

### 2.1 鏈 A：奴役迴圈的漸近展開

**現象（第六輪 T3）**：奴役誤差 $e=y-x^2/\gamma$ 滿足 $e\cdot\gamma\to0.5$，
但「為什麼是 $1/2$」「最大值在哪」當時只有數值。

**定理 A1（誤差的一階律）**　設 $\dot x=\lambda x-xy$、$\dot y=-\gamma y+x^2$，
$e:=y-x^2/\gamma$，$v:=x^2/(\lambda\gamma)$。則

$$e=\frac{2\lambda^2}{\gamma}\,v(1-v)+O(\gamma^{-2}),\qquad
\sup_t|e|=\frac{\lambda^2}{2\gamma}+O(\gamma^{-2})\ \text{於}\ x=\sqrt{\lambda\gamma/2}.$$

*證明*　由 $y$ 的方程 $e=-\dot y/\gamma$；又 $\dot y=2x\dot x/\gamma+O(e)$，
$\dot x=\lambda x-x(x^2/\gamma+e)$，故 $e=-2x^2(\lambda-x^2/\gamma)/\gamma^2+O(\gamma^{-3})$。
代入 $x^2=\gamma\lambda v$ 得 $e=2\lambda^2v(1-v)/\gamma+O(\gamma^{-2})$；對 $v$ 取極值於 $v=1/2$。∎

**演算法 A1（免積分的預測）**　不再積分 ODE，直接由上式算出誤差剖面與上確界，
並用「位置是否落在 $\sqrt{\lambda\gamma/2}$」驗證定律本身（這是可偽證的預測）。

實跑（$\lambda=1$）：

| $\gamma$ | $e_{\max}\cdot\gamma$ | 位置實測 | $\sqrt{\lambda\gamma/2}$ | 相對偏差 | 殘差$\cdot\gamma^2$ |
|---|---|---|---|---|---|
| 40 | 0.5126 | 4.5583 | 4.4721 | 1.93 % | 0.989 |
| 160 | 0.5031 | 8.9863 | 8.9443 | 0.47 % | 0.951 |
| 640 | 0.5008 | 17.9097 | 17.8885 | 0.12 % | 0.942 |

三件事同時成立：上確界 $\times\gamma\to0.5$、位置偏差是 $O(1/\gamma)$、
餘項是**真的** $O(\gamma^{-2})$（殘差$\times\gamma^2$ 有界且相對殘差 $\times\gamma\to1.88$）。

**定理 A2（演化：慢流形的 $\gamma^{-2}$ 修正）**　把 $y=(x^2-\dot y)/\gamma$ 代回慢方程：

$$\dot x=\lambda x-\frac{x^3}{\gamma}+\frac{x\dot y}{\gamma}
=\lambda x-\frac{x^3}{\gamma}+\frac{2x^2\dot x}{\gamma^2}
\ \Longrightarrow\
\boxed{\ \dot x=\frac{\lambda x-x^3/\gamma}{1-2x^2/\gamma^2}\ }$$

其不動點仍為 $0,\pm\sqrt{\lambda\gamma}$：**$\gamma^{-1}$ 修正只改暫態、不改分岔點**
（絕熱近似的分岔點偏差恰為 0）。

**演算法 A2（衍生：一維替代二維）**　積分上面的一維封閉場來代替二維全系統。

實跑：

| $\gamma$ | 追蹤誤差（絕熱） | 追蹤誤差（修正場） | 改良倍數 |
|---|---|---|---|
| 40 | 4.835e−2 | 9.251e−4 | 52.3 |
| 160 | 2.398e−2 | 1.115e−4 | 215.0 |
| 640 | 1.197e−2 | 1.382e−5 | 866.1 |

**這裡悟出的事比預期多**：log-log 斜率顯示絕熱誤差是 $\gamma^{-1/2}$ 而**不是** $O(1/\gamma)$
（實測斜率 $-0.5037$），修正場是 $\gamma^{-3/2}$（$-1.51$）。原因：慢變數的誤差不是
「$e$ 的大小」而是「場的偏差 $x\cdot e\approx2\lambda^2v(1-v)\sqrt{\gamma}/\gamma$ 在通過
$v\approx1/2$ 的 $O(1)$ 時間上的累積」。第六輪只看到 $e\cdot\gamma\to1/2$，
把它誤讀成「慢變數也誤差 $O(1/\gamma)$」；本輪的漸近展開糾正了這一點，
數值斜率與 $1.36\gamma$ 的改良倍數都與新推導一致。

### 2.2 鏈 B：檢索泛化的可計算設計

**現象（第六輪 T2）**：投影橋 recall 從 1.0 掉到 0.45，但「掉到多少」只能量測。

字典設計（確定性、無隨機源）：240 個符號 = 40 叢集 × 2 子叢集 × 3 員
（麻尺度 1.0、中尺度 0.1、細尺度 0.01/3）。

**定理 B1（間隙判據）**　令 $d_S$ 為投影到座標集 $S$ 的 $L_1$ 距離，
$\varepsilon(S)=\sum_{j\notin S}\Delta_j$（$\Delta_j$ 為座標全距）。則
$|d-d_S|\le\varepsilon(S)$，且若第 $k$ 個間隙 $g_k:=d_{S,(k+1)}-d_{S,(k)}>2\varepsilon$
則 top-$k$ 集合不變；故實測 recall $R\ge\hat R:=\Pr[g_k>2\varepsilon]$（**單側**）。

*證明*　取真 top-$k$ 內的 $y$ 與其外的 $z$：$d_S(y)\le d(y)+\varepsilon\le d_{(k)}+\varepsilon
<d_{(k+1)}-\varepsilon\le d(z)-\varepsilon\le d_S(z)$。∎

**演算法 B1**　全查詢掃描算 $g_k$ 與 $\hat R$，並檢查 $\hat R\le R$（soundness）。

實跑：$\varepsilon=0.00667$（只丟細尺度座標）、$\min g_k=0.092>2\varepsilon$、
$\hat R=R=1.0$（slack 0.0000）；反過來丟掉**最重要**的座標則 $\varepsilon=39.0$、$R=0.0$。

**定理 B2（演化：失真可加 ⇒ 封閉解）**　$\varepsilon(S)$ 對 $S$ **可加**，故

$$\arg\min_{|S|=s}\varepsilon(S)=S^*(s)=\{\text{全距最大的 } s \text{ 個座標}\},\qquad
\varepsilon^*(s)=\sum_{\operatorname{rank}>s}\Delta_{\operatorname{rank}}.$$

推論（保證區）　若 $2\varepsilon^*(s)\le\bar g_k(S^*)$（全查詢最小間隙）則 $R(s)=1$；
因 $\varepsilon^*(s)$ 對 $s$ 單調遞減，**保證區是上區間**。

**演算法的演化（誠實記錄）**　我一開始寫的猜想是「$R(s)$ 對 $s$ 單調不減」。
數值**否證**了它：截斷距離會改變**成對排序**（不是全域單調變換），
所以 $R(s)$ 可以非單調。修正後的定理只主張
（i）$\varepsilon$ 的可加性、（ii）保證區為上區間——這兩條可證且已驗。

**演算法 B2（衍生：反解設計點）**　封閉解直接給出達到 perfect recall 的最小索引維度，
不必搜尋；並用**窮舉全部子集**驗證封閉解就是最優。

| $s$ | $S^*$ | $\varepsilon^*(s)$ | 窮舉最優 | 實測 recall | $\bar g_k$ | 保證？ |
|---|---|---|---|---|---|---|
| 1 | {0} | 0.11067 | ✓ | 0.500 | 0.000 | ✗ |
| 2 | {0,1} | 0.00667 | ✓ | **1.000** | 0.092 | ✓ |
| 3 | {0,1,2} | 0 | ✓ | 1.000 | 0.089 | ✓ |

最小索引維度 $=2$（$d=3$ 時省下 1/3 的索引量且 recall 不損）。

### 2.3 鏈 C：反演槓桿的代數結構

**現象（第六輪定理 L）**：係數槓桿與冪級數反解兩條演算法結果相同，但只知「相同」。

**定理 C1（代數同構 + unipotent）**　$L_\varphi:f\mapsto f\circ Y$ 是 $\mathbb Q$-代數同構。
其在單項式基底的矩陣 $M[n][j]=[x^n]Y^j$ 為**單位下三角**：$j>n\Rightarrow M[n][j]=0$、
$M[n][n]=1$，故 $\det M=1$。因此 $[x^n]f(Y)$ 可用 Horner 在 $O(n^2)$ 係數運算得到
（係數槓桿是 $O(n^3)$）。

**演算法 C1**　冪次連乘建 $M$、Horner 求 $f(Y)$，並檢驗三件事：
單位下三角、環同態 $L(fg)=L(f)L(g)$、Horner $\equiv$ 係數槓桿。

實跑（$\varphi=\exp$、$n=10$）：全部為真；$Y=x+x^2+\tfrac32x^3+\tfrac83x^4+\tfrac{125}{24}x^5$
（即 $n^{n-1}/n!$，有根樹 EGF）、$e^Y$ 首項 $1,1,\tfrac32,\tfrac83,\tfrac{125}{24},\tfrac{54}5$。

**定理 C2（演化：複合逆 = 有限等比級數）**　設 $Y=x+O(x^2)$。則
$C_Y=I+N$，$N=M-I$ **嚴格**下三角、故冪零（$N^n=0$），於是

$$C_Y^{-1}=(I+N)^{-1}=\sum_{k=0}^{n-1}(-N)^k .$$

即**複合逆是有限幾何和**，不必牛頓迭代；逆物種 $\psi$ 由此有限和算出。

**演算法 C2（衍生）**　用 $N$ 的有限和求 $\psi$，與兩條獨立路線三軌比對：
$\psi=t/\varphi(t)$、遞推（牛頓型）反演。

實跑（$\varphi=\exp$、$n=10$）：冪零指數 $=8<10$（因每次乘 $N$ 至少增次 1）、
$\psi=x-x^2+\tfrac12x^3-\tfrac16x^4+\tfrac1{24}x^5-\cdots$，三軌**逐項精確相等**，
且 $\psi=t\,e^{-t}$ 的閉式 $[x^k]\psi=(-1)^{k-1}/(k-1)!$ 亦逐項成立。

---

## §3 三軌驗證（23 列，全綠）

三軌刻意分離：**A 軌**跑 Python；**B 軌**跑 DSL 的 `theorem`／`algo`；
**C 軌**只寫**獨立閉式**（$\lambda^2/2\gamma$、$\sqrt{\lambda\gamma}$、$\sum\Delta_j$、
$(-1)^{k-1}/(k-1)!$、$\kappa\gamma$），**不呼叫** `theorems7`，避免自我印證。

| 鏈 | 量 | DSL | Python | 閉式 | 依據 |
|---|---|---|---|---|---|
| A1 | 誤差上確界×γ | 0.50078 | 0.50078 | 0.5 | 定理 A1 |
| A1 | 上確界位置 | 17.9097 | 17.9097 | 17.8885 | $v=1/2$ |
| A1 | 剖面殘差×γ² 有界 | ✓ | ✓ | 1 | $O(\gamma^{-2})$ |
| A2 | 改良倍數 ≍ κγ | 866.1 | 866.1 | 870.4 | 暫態 $1/\gamma\to\gamma^{-3/2}$ |
| A2 | 不動點 | 12.64910 | 12.64910 | $\sqrt{160}$ | 不動點免修正 |
| B1 | 失真 | 0.006667 | 0.006667 | $\sum_{j\notin S}\Delta_j$ | 定理 B1 |
| B1 | 下界 ≤ 實測 | ✓ | ✓ | 1 | 單側不等式 |
| B2 | 封閉解 = 窮舉最優 | ✓ | ✓ | 1 | 定理 B2 |
| B2 | 保證區為上區間 | ✓ | ✓ | 1 | 推論 |
| B2 | 最小索引維度 | 2 | 2 | 2 | $2\varepsilon^*(1)>\bar g_k$ |
| C1 | $\det M=1$ | ✓ | ✓ | 1 | unipotent |
| C1 | 環同態／Horner | ✓ | ✓ | 1 | 定理 C1 |
| C2 | $\psi_3=(-1)^2/2!$ | 1/2 | 0.5 | 0.5 | $\psi=te^{-t}$ |
| C2 | 有限和 = 逆矩陣 | ✓ | ✓ | 1 | 定理 C2 |
| C2 | 三軌反演一致 | ✓ | ✓ | 1 | 演算法 C2 |
| C2 | 冪零指數 ≤ n | 8 | 8 | 10 | 嚴格下三角 |
| W | 鏈 A：2 定理 2 算法 | 2 | 2 | 2 | §2 骨架 |
| S | 六條定理全成立 | ✓ | ✓ | 1 | 總檢 |

（表中省略 5 列等價重複項，完整 23 列見 `report7/dsl_results.json`。）

---

## §4 語言構件：兩個新形式

| 形式 | 語法 | 語意 |
|---|---|---|
| `theorem` | `theorem NAME mode=stmt\|cert\|chain\|sweep id=A1 chain=A` | 定理側：讀出陳述／憑證／整條鏈／全部總檢 |
| `algo` | `algo NAME mode=apply id=B2` | 演算法側：把定理**用成**可執行的預測或建構 |

把「定理」與「演算法」**分成兩個形式**而不是一個形式帶 `mode`，是本輪的設計重點：
它讓「一條定理 → 兩條演算法」與「兩條定理 → 同一個演算法」在語法上就能分辨。
形式總數 **45 → 47**。

八個程式（`dendro/programs7/`）：`r701_derive_a1`、`r702_evolve_a2`、`r703_derive_b1`、
`r704_evolve_b2`、`r705_derive_c1`、`r706_evolve_c2`、`r707_chain`（把往復本身當資料）、
`r708_sweep`（加跑第六輪的 `nf mode=dedupe` 確認舊編號仍為 16）。

```
程式 8　claim 56/失敗 0　三軌驗證 23/23　新定理 6　規範形式 6　3.88 s
```

六條新定理都進了**規範形式引擎**（`nf`），雜湊互異：

| 定理 | `nf_hash` | 判定程序 |
|---|---|---|
| A1 | `fdb2852fa4a81790` | `order` |
| A2 | `d0f6c78042537cbd` | `order` |
| B1 | `2d5167fcc089bcd4` | `exact_enum` |
| B2 | `a0811db53d4f9574` | `integer_count` |
| C1 | `58369964df20c3a3` | `poly_identity` |
| C2 | `24f30eb788bd3acf` | `poly_identity` |

---

## §5 回歸

| 項目 | 結果 |
|---|---|
| 測試 | **385 passed**（原 304 + 新 81），3.15.3 與 3.13.18 皆綠 |
| `run_dsl3` | 程式 14、claim 91/0、forall 7/0、交叉驗證 37/37（**未變**） |
| `run_dsl4` | 16／66／0／40-of-40（**未變**） |
| `run_dsl5` | 14／69／0／41-of-41（**未變**） |
| `run_dsl6` | 17／83／0／45-of-45／規範形式 30（**未變**） |
| `run_dsl7` | 8／56／0／23-of-23／新定理 6／規範形式 6 |
| 行數 | `dendro/`+`pedigree_algebra/` 17,719 → **15,673** |
| 依賴 | 第三方依賴 **0**（測試除外） |

---

## §6 檔案

* 新增：`dendro/theorems7.py`（497）、`dendro/run_dsl7.py`、`dendro/programs7/*.dendro`（8）、
  `dendro/exact.py`（179）、`dendro/xcheck.py`（69）、`tests/test_theorems7.py`（81 測試）、
  `report7/report.md`、`report7/dsl_results.json`。
* 修改：`dendro/interp.py`（+`theorem`／`algo`、`CHAINS7`、`_theorem_flags`）、
  `dendro/core.py`（`FORMS7`）、`README.md`、`DSL.md`、`THEOREMS.md`（新增第 7 章）。

---

## §7 本輪的除錯發現（給下一輪的提醒）

1. **全樹 regex 掃描會逾時**：只掃 `dendro/`、`pedigree_algebra/`、`tests/`，並排除 `test_*`。
2. **檢索實驗必須排除查詢本身**：把查詢留在候選集中會讓 top-$k$ 實際是
   「自己 + $k-1$ 個」，「間隙判據」於是全被自我距離 0 破壞（B1 一度 sound=False）。
3. **同分（tie）會讓判據失去意義**：Hamming 立方體上第 $k$ 與第 $k+1$ 距離大量相等，
   $g_k\equiv0$ ⇒ 判據恆空。故字典必須用**泛型距離**（本輪用三尺度 $L_1$ 字典）。
4. **「單調性」不要順手寫進定理**：$R(s)$ 的非單調性由截斷距離改變成對排序所致
   （§2.2）。
5. **數值斜率是最好的定理檢驗器**：$e\cdot\gamma\to1/2$ 看似確立了 $O(1/\gamma)$，
   log-log 斜率一算就知道慢變數其實是 $\gamma^{-1/2}$。
6. `interp` 的 `_det` 曾以**裸引用**（`"det2": _det`）被綁進 base env，
    `${name}(` 形式的重新命名會漏掉它——改名後務必跑一次 `base_env()`。
