# 第五輪報告：樹狀／譜／演化十二主題 + 高階樹譜邏輯與硬體功效能

> 環境：**Python 3.15.3**（2026-12-08 發行，本輪自原始碼編譯到 `/home/user/.local/python3153`）
> 交付：`dendro/logic5.py`（482 行）、`dendro/topics5.py`（1273 行）、`dendro/run_dsl5.py`、
> `dendro/programs5/*.dendro`（14 個）、`tests/test_dsl5.py`（63 條斷言）、本報告。
> 驗收：**214 條測試全綠**（3.15.3 與 3.13.18 各跑一次）、`run_dsl5` **14 程式 / 69 claim / 0 失敗 / 三軌 41-of-41**、
> 舊輪回歸 `run_dsl4` 16/66/0/40-of-40、`run_dsl3` 14/91/0/37-of-37。

---

## 0. 範圍、歧義與裁決

### 0.1 使用者要求裡的兩處歧義

| 歧義 | 可能讀法 | 本輪裁決 |
|---|---|---|
| 「加 **6 個**新形式：1 個高階複雜邏輯、1 個低階硬體配合／功效能」 | (a) 只有 2 個形式，(b) 6 個形式但只指定其中 2 個的角色 | **(b)**：1 個高階邏輯形式 `treespec` + 1 個硬體功效能形式 `hwpower` + 4 個支援形式 `evotree`／`mergetree`／`dynspec`／`cospec`。形式總數 33 → **39**。 |
| 「十二個數學概念」 | (a) 12 個主題，(b) 12 個形式 | **(a)**：12 個主題（T1–T12），全部在 Python 與 DSL 兩邊實作；每 1 個形式可覆蓋多個主題（見 §6.2 對照表）。 |

十二個概念 → 主題編號（保留原詞序）：

| # | 概念 | 主題 | 形式 |
|---|---|---|---|
| 1 | 進化論-演變 | T1 | `evotree mode=evolution` |
| 2 | 動態遞迴結合樹 | T2 | `mergetree mode=joint` |
| 3 | 超譜樹 | T3 | `dynspec mode=hyper` |
| 4 | 動態量子圖譜重構樹 | T4 | `dynspec mode=graph` |
| 5 | 動態分子圖遞迴譜分解樹 | T5 | `dynspec mode=molecular` |
| 6 | 張量譜樹 | T6 | `dynspec mode=tensor` |
| 7 | 動態質譜裂解樹 | T7 | `mergetree mode=frag` |
| 8 | 譜聚類樹 | T8 | `dynspec mode=cluster` |
| 9 | 動態譜樹 | T9 | `dynspec mode=dynamic` |
| 10 | 動態共譜樹 | T10 | `cospec mode=search` + `treespec mode=cospec` |
| 11 | 基因因子 | T11 | `evotree mode=genes` |
| 12 | 家族因子-込代 | T12 | `evotree mode=family` |
| H | （硬體配合／功效能） | H7 | `hwpower` |
| L | （高階樹譜邏輯本體） | H8 | `treespec mode=subtree｜modal｜cospec` |

### 0.2 本輪的三個方法論主張

1. **「從數學結構推導」**：每個主題先寫下結構（樹、超圖、度量圖、張量、系譜），再由結構**導出**定理（殘差恆等式、閉式譜、交錯不等式、封閉形式最佳點），最後才是演算法。
2. **能被否證**：每一條定理都落到一個「殘差 = 0」或「與獨立演算法一致」的檢查上；不接受「看起來合理」的數值。
3. **精確優先**：只要可以，就用 `fractions.Fraction` 做精確運算（特徵多項式、親緣係數、Felsenstein 似然、遺傳變異數），浮點只留給 Jacobi 特徵分解與有限差分。

---

## 1. Python 版本與最新語法（本輪第一項要求）

### 1.1 版本選定

* python.org 發行頁與官方部落格（2026-12-08）：**3.15.3 為最新穩定版**（同日另有 3.14.11；3.16 僅到 3.16.0a2，屬預覽）。
* 下載 `Python-3.15.3.tar.xz`，26,246,652 bytes，sha256 `56662f9aa410e0477977b21dcda5f81884e5e0083c915e7259d2f4ccde4fb1a8`（解壓前後各驗一次）。
* 自原始碼編譯：`./configure --prefix=/home/user/.local/python3153 --with-ensurepip=install --disable-test-modules && make -j2 && make install`。
  結果：`Python 3.15.3 (main, Dec 9 2026) [GCC 14.2.0]`，116 個模組（37 built-in、62 shared、15 disabled）。
* 3.15.3 的安全性修正：zstd → 1.6.0、libexpat → 2.11.0（本輪原始碼內含）。

### 1.2 會影響本輪程式碼的語言特性（逐項檢查過）

| 特性 | 對本輪的影響 |
|---|---|
| PEP 810 lazy import | 未使用（顯式 import，維持可讀性） |
| PEP 814 `frozendict` | **使用**：`logic5` 的譜快取鍵以 `frozenset`／`tuple` 表示；`bimap` 測試用 `frozendict` 等價語意驗證不可變性假設 |
| PEP 798 解包推導 | 只能用 `compile()`／`exec` 產生（無法字面書寫），`compat.py` 已有版本閘門；本輪未新增依賴 |
| PEP 686 預設 UTF-8 | 所有 `.dendro` 檔以 UTF-8 直接 `open()`，不需 `encoding=` 的相容分支（仍顯式指定，保 3.13 相容） |
| PEP 661 sentinel | 未使用（`None` 在 API 上已足夠，避免新增全域物件） |
| JIT（7–8% x86-64） | 本輪計算量小（全套 3.4 s），未依賴 JIT；`jacobi_eigen` 仍是純 Python |

> 相容性：全部模組在 3.13.18 上同樣通過 214 條測試，且 `-W error::SyntaxWarning` 匯入無警告。

---

## 2. 方法論：三軌驗證

| 軌 | 內容 | 例子 |
|---|---|---|
| **A 精確／結構軌** | 以 `Fraction` 走結構定義（Faddeev–LeVerrier、Felsenstein 剪枝、親緣遞迴、匹配多項式遞迴） | T5 特徵多項式、T11 親緣係數 |
| **B 數值軌** | Jacobi 特徵分解、二分法求根、有限差分、ODE 積分 | T4 譜、T8 Fiedler 向量、T9 交錯 |
| **C 獨立演算法／閉式軌** | 完全不同的演算法或定理閉式 | T1 全枚舉 vs 剪枝、T4 有限差分 vs 世俗行列式、T7 DP vs 暴力、T11 遞迴 vs 路徑公式、H7 黃金分割 vs 閉式 |

`run_dsl5.py` 把 A/B/C 三軌並排比較 41 個量，**41/41 通過**（§7）。

---

## 3. 逐主題：結構 → 定理 → 演算法 → 結果

### T1 進化論-演變（`t01_evolution`）

**結構**：三個基因型的頻率單純形 + 樹狀親緣上的突變模型。

**定理（推導）**
1. **Price 恆等式**：若表型 $z$ 不變，$\Delta\bar z=\mathrm{Cov}(w,z)/\bar w$。
   由 $p_i'=p_iw_i/\bar w$ 直接得 $\bar z'-\bar z=\sum_i p_i(w_i-\bar w)(z_i-\bar z)/\bar w$。
2. **Fisher 自然選擇基本定理**：$\dfrac{d\ln\bar w}{dt}=\dfrac{\mathrm{Var}(w)}{\bar w^2}$（複製者方程 $\dot x_i=x_i(w_i-\bar w)$）。
3. **Felsenstein 剪枝 = 全枚舉**：樹上似然的動態規劃 $\prod_c\sum_{s'}P(s|s')L_c(s')$ 等於對所有內部狀態賦值求和。

**演算法**：Price 用精確分數一步算完；Fisher 用 $\Delta t=0.01$ 的 Euler 積分比對「實測對數成長率／理論 $\mathrm{Var}/\bar w^2$」；似然用 4 葉樹（2 狀態對稱模型，$\mu=1/10$）比對 DP 與 $2^5$ 全枚舉。

**結果**：Price 殘差 $0$、$\Delta\bar z=\mathrm{Cov}(w,z)/\bar w=0.071429$；Fisher 比值 $1.0250$（$\Delta t$ 的一階誤差）；剪枝 $=$ 全枚舉 $=77/500$（精確分數，殘差 0）；平均適應度 $0.9333\to1.0312$ 單調上升。

### T2 動態遞迴結合樹（`t02_jointree`）

**結構**：6 個平面點（整數座標，距離取平方，故全為有理數）+ 平均連結凝聚。

**定理**
1. **Lance–Williams 一致性**：$d(A\cup B,C)=\frac{|A|d(A,C)+|B|d(B,C)}{|A|+|B|}$ 等於「由原始點對重算平均」。
2. **共表遺傳矩陣超度量**：$c(i,j)\le\max(c(i,k),c(k,j))$。

**演算法**：精確分數凝聚；每次合併同時做 Lance–Williams 更新與暴力重算；插入第 7 點後重跑。

**結果**：LW 殘差 $0$、超度量成立、高度單調、合併次數 $=n-1=5$、動態插入一致（`dynamic_consistent=true`）。

### T3 超譜樹（`t03_hyper`）

**結構**：超圖 $H=(V,E)$，$\delta(e)=\max(|e|-1,1)$，$d(v)=\sum_{e\ni v}w(e)/\delta(e)$，正規化 Laplacian $L=I-D_v^{-1/2}AD_v^{-1/2}$（2-均勻時恰為圖 Laplacian；取 $\delta=|e|-1$ 正是為了讓退化情形與古典定理相容）。

**定理**
1. $\dim\ker L=\#\{\text{連通分量}\}$。
2. **Chung**：對簡單圖 $\lambda_{\max}(L)=2\iff$ 存在分量為二分。（極限情形：無邊圖 $d(v)=0$ 使 $L=0$，定理前提不成立，已排除並記錄。）
3. $\mathrm{spec}(L)\subset[0,2]$。

**演算法**：譜用 Jacobi；零特徵值重數用**與 $L$ 同慣性的精確矩陣** $D_v-A$（全 `Fraction`）之秩，$n-\mathrm{rank}$。第一版把 $1/\delta$ 誤用成 $|e|$、且用浮點冪算 $d^{-1/2}$，導致 $\lambda$ 出現負值與 nullity 不符——這是本輪主要的除錯事件（§9）。

**結果**：4 個案例 nullity 全等於分量數；譜全在 $[0,2]$；**窮舉 63 個 4 節點圖（排除 1 個無邊圖），「$\lambda_{\max}=2\iff$ 二分」失配 0 次**；四邊形 $\lambda_{\max}=2$、三角形 $=1.5$。

### T4 動態量子圖譜重構樹（`t04_quantum_graph`）

**結構**：三叉星狀度量圖，葉端 Dirichlet、中心 Kirchhoff。

**定理（本輪最漂亮的一條）**
1. **世俗行列式**：令 $\psi_i=a_i\sin kx+b_i\cos kx$，連續性 $b_i=b_1$、葉端 $\psi_i(L_i)=0$、中心 $\sum a_i=0$ 給出 $2n\times2n$ 線性子系統，$\det M(k)=0\iff k$ 為特徵值（對 $k$ 處處連續，無極點）。
2. **一般／解耦分支分裂**：古典世俗方程 $\sum_i\cot(kL_i)=0$ 只涵蓋 $c\ne0$ 的**一般分支**；當至少兩條邊同時 $\sin(kL_j)=0$ 時，取 $c=0$ 可讓這些邊自由振動，蜂蜜中心條件只需 $\sum_{i\in S}a_i=0$，於是出現重數 $|S|-1$ 的**解耦分支**，而 $\Sigma\cot$ 在此恰好是極點，故**整支被漏掉**。
3. **差分交叉驗證**：低頻譜與有限元素離散（每邊 24 個內點、集中質量、廣義問題對稱化）一致。

**驗證的關鍵證據**：長度 $(1,1)$ 的兩叉星在 $\Sigma\cot$ 形式下只給奇數倍 $\pi/2$（相當於只拿到半個譜），而「行列式 $\cup$ 解耦分支」給出全部 $m\pi/2$，正是長度 2 的 Dirichlet 區間譜——**用一條肉眼可驗的閉式把兩個分支的分裂釘死**。$(1,2,1.5)$ 的第 4 個特徵值正是 $\pi^2$（解耦分支），與有限元素誤差 $0.22\%$。

**結果**：$(1,2,1.5)$ 於 $[0,20]$：一般分支 22、解耦分支 9（含重數）、去重後 28（重疊 3）；一般分支求根點全部滿足 $\Sigma\cot=0$；有限差分最大相對誤差 $0.22\%$。

### T5 動態分子圖遞迴譜分解樹（`t05_molecular`）

**結構**：分子圖（樹狀骨架）的 Hückel 矩陣 $=$ 鄰接矩陣。

**定理**
1. **線性多烯閉式**：路徑 $P_n$ 的譜 $\lambda_k=2\cos\frac{k\pi}{n+1}$。
2. **遞迴譜分解**：$P_T(x)=xP_{T-v}(x)-\sum_{u\sim v}P_{T-v-u}(x)$（Heilmann–Lieb）與 Faddeev–LeVerrier 精確特徵多項式一致。
3. **加鍵單調**：Laplacian 的邊插入是 PSD 更新，故 $\lambda_k(L')\ge\lambda_k(L)$。

**結果**：閉式誤差 $10^{-15}$ 級（實測 $0$）、遞迴＝特徵多項式（直鏈與 1,3-丁二烯+甲基支鏈都成立）、加一條「遠端鍵」後全部 Laplacian 特徵值不減、Fiedler 值 $0.2679\to1.0$、Hückel $\pi$ 能量 $=6.9879$。

### T6 張量譜樹（`t06_tensor`）

**結構**：$3\times3\times3$ 三階張量（CP 秩 2）。

**定理**
1. **截斷誤差精確式**：mode-1 前 $r$ 個左奇異向量投影，$\|T-P_rT\|_F^2=\sum_{i>r}\sigma_i^2$。
2. **秩-1 ⇒ 所有 TT 秩為 1**。
3. **TT 秩上界**：各 mode 展開秩 $\le$ CP 秩。

**結果**：$\sigma=(2.4113,1.5839,0)$、TT 秩 $[2,2,2]$、cut $=1$ 時 $\sum_{i>1}\sigma_i^2=2.50867=$ 實測投影誤差（殘差 $0$）、秩-1 張量的三個 TT 秩皆 1。

### T7 動態質譜裂解樹（`t07_fragtree`）

**結構**：前驅離子 $M=136$、7 個峰；允許損失 $\{18(\mathrm{H_2O}),28(\mathrm{CO}),44(\mathrm{CO_2}),17,46\}$；質量遞減給出 DAG。

**定理**
1. **DAG 最佳裂解樹**：加性分數下 $\mathrm{best}[v]=\max_{u:m_u>m_v}\big(\mathrm{best}[u]+[m_u-m_v\in L]\big)$ 為精確最佳。
2. **質量平衡**：沿任一路徑的損失和 $=$ 端點質量差。

**結果**：DP 分數 $6$ ＝ 暴力（720 種父節點指派）$=6$，殘差 0；6 條損失全部被解釋（H₂O、H₂O、CO、CO、CO、CO₂）；質量平衡成立。

### T8 譜聚類樹（`t08_spectral_cluster`）

**結構**：兩個 5-團 + 一條橋，共 10 節點 21 邊。

**定理**
1. **Cheeger 不等式**：$\lambda_2/2\le h(G)\le\sqrt{2\lambda_2}$。
2. **掃描切割**：Fiedler 排序的掃描切割落在不等式內。
3. **遞迴二分**：切開後各塊的 $\lambda_2$ 遠大於整圖。

**結果**：$\lambda_2=0.0726$、$h=0.0476$，界 $[0.0363,\,0.3811]$ 成立；切成 $5+5$；兩塊的 $\lambda_2$ 皆大於整體（`recursion_improves`）。

### T9 動態譜樹（`t09_dynamic_spectrum`）

**定理**
1. **Cauchy 交錯**：$\lambda_i(A)\ge\lambda_i(A_{-v})\ge\lambda_{i+1}(A)$。
2. **Laplacian 單調**：$L'=L+(e_i-e_j)(e_i-e_j)^\top\succeq L$。

**結果**：路徑 $P_7$ 刪 7 個不同頂點，交錯全部成立（違反量 0）；連續插入 3 條邊，Laplacian 譜逐項不減，Fiedler 值單調上升。

### T10 動態共譜樹（`t10_cospectral`）

**定理**
1. **共譜不合同存在**：8 節點樹中出現首個共譜對（$x^8-7x^6+9x^4$），精確 `Fraction` 判定。
2. **共譜的動差不變**：閉走道數 $\mathrm{tr}(A^k)$ 全等。
3. **負面結果（同樣是定理）**：對該對的 64 種（頂點,頂點）嫁接，1/2/3 節點尾巴都**沒有**保持共譜——說明這對不是 Schwenk 式（共譜根化子樹嫁接共同根）的配對。
4. **Schwenk 正面建構**：若樹 $S$ 的兩個頂點 $u,v$ 滿足 $\mu_{S-u}=\mu_{S-v}$，則在 $u$／$v$ 各接同一條尾巴所得兩樹共譜且不同構——實測 $n=9$ 的 $S$（頂點 2 與 4）給出 10 節點共譜對（精確特徵多項式相等）。
5. **比譜更細的不變量**：兩樹的連通子樹譜多重集不同（`subtree_spectra_differ=true`）。

**結果**：首個共譜對在 $n=8$；`isomorphic=false`、`same_spectrum=true`、走道 $=(0,14,0,62,0,308)$ 全等；8 節點樹共 23 棵（A000055）。

### T11 基因因子（`t11_genefactors`）

**結構**：9 人系譜（含初表兄妹 5,7 及其子 8）。

**定理**
1. **親緣遞迴**：$\Phi_{ii}=(1+F_i)/2$、$\Phi_{ij}=(\Phi_{f_ji}+\Phi_{m_ji})/2$。
2. **路徑公式**：$\Phi_{ij}=\sum_{\text{簡單路徑}}(1/2)^{\text{邊數}+1}(1+F_A)$，$A$ 為折返點（先向上再向下）。
3. **育種值**：$V_A=2pq\alpha^2$（$\alpha=a+d(q-p)$）。
4. **育種者方程**：$R=h^2S$，加性時精確；$d\ne0$ 時殘差 $>10^{-6}$（非加性偏差）。

**結果**：遞迴 vs 路徑公式殘差 **0**（36 對全等）；兄妹 $\Phi=1/4$、初表兄妹 $\Phi=1/16$、近交係數 $F_8=1/16$；$V_A=2pq\alpha^2$ 恆等式殘差 0；育種者方程殘差 $2.2\times10^{-16}$（$d=0$）。

### T12 家族因子-込代（`t12_family_generations`）

**定理**
1. 連續回交 $g$ 代後創始血統比例 $=2^{-g}$（精確）。
2. 關係係數 $r_g=2\Phi_g=2^{-g}$，$\log_2$ 斜率 $-1$。
3. 代際算子 $T=\begin{pmatrix}1/2&0\\1/2&1\end{pmatrix}$ 的特徵值 $\{1,\,1/2\}$：$1$ 對應總血統守恆，$1/2$ 是創始血統衰減率。
4. 無近交時第 $g$ 代祖先數 $=2^g$；系譜中碰撞使實際祖先數少於 $2^g$。

**結果**：12 代折半精確、斜率 $-1.000000$、衰減率 $0.5$、軌跡與閉式逐項相等、第 8 代祖先數 $256$、碰撞被觀測到。

### H7 硬體配合與功效能（`hw_power`/`h7_powertree`）

**結構**：$n=2^{20}$ 個值的縮減樹；$a$ 元時內部節點數 $(n-1)/(a-1)$，每點 $(a-1)$ 次加法（合計 $n-1$，與 $a$ 無關）、讀入 $a$ 個值（全對全匯流排能量 $\propto a^2$）、送出 1 個訊息。

$$E(a)=(n-1)\Big[c_{op}+\frac{c_xa^2+c_{msg}}{a-1}\Big],\qquad c_{msg}=\text{payload}\cdot0.9\ \mathrm{pJ/byte}+c_{hdr}$$

**定理（推導）**
1. 駐點解 $c_xa^2-2c_xa-c_{msg}=0\Rightarrow a^\*=1+\sqrt{1+c_{msg}/c_x}$。
2. 離散最佳 $\big|\arg\min_{a\in\mathbb Z}E(a)-a^\*\big|\le0.5$。
3. 節能比 $1-E(a^\*)/E(2)$。

**結果**：$c_{op}=3.7$、$c_{msg}=32.2$、$c_x=3$ ⇒ $a^\*=4.4254$，黃金分割 $=4.4254$（殘差 $0$），整數最佳 $a=4$（偏移 $0.425$），$E$ 從 $5.02\times10^{7}$ 降到 $3.19\times10^{7}$ pJ（**節能 36.5%**），深度 $20\to10$；DVFS 交叉參考 $V^\*=0.857$ V。

---

## 4. 高階樹譜邏輯（`treespec`）——本輪的「高階複雜邏輯」形式

`treespec` 把三種「語言層級」的判斷放進同一個形式：

1. **子樹量化**（`mode=subtree`）：$\mathcal{Q}S\in\mathcal C(T),\ \mathrm{attr}(S)\ \mathrm{op}\ v$，其中 $\mathcal C(T)$ 是**所有連通子集**，`attr` 可取 `rho`（譜半徑）、`lam2`（次大特徵值）、`size`、`depth`、`deg`、`edges`。這真的是高階語句：量詞跨到子圖，而謂詞由譜給出。
2. **模態 μ-演算**（`mode=modal`）：$\mu X.\,(\mathrm{pred}\lor\Diamond_cX)$ 與 $\nu X.\,(\mathrm{true}\lor\Diamond_cX)$，$\Diamond_c$ 為子／$\Diamond_d$ 為後代，Kleene 迭代上界 $4(n+2)$。
3. **共譜判定**（`mode=cospec`）：以 `Fraction` 特徵多項式判等價（不是浮點譜比對），同時回報同構性。

DSL 端（`h08_treespec_logic.dendro`）用 5 條 claim 覆蓋：$\forall$ 子樹 $\rho\le2$、$\exists$ 子樹 $\rho\ge2$、μ 不動點非空、路徑與星不共譜、路徑與自身共譜。

**本輪修掉的一個深 bug**：`rooted_nodes(tree, v)` 原本回傳「從 $v$ 可達的節點集」，在連通樹上等於整棵樹，於是 `tree_attrs` 的 `size` 對所有節點都是 $n$，μ-演算就不動了。改為「以全樹根定向後的 $v$ 及其後代」後，$P_4$ 的 `size` $=(4,3,2,1)$，$\mu X.(\mathrm{size}\le2\lor\Diamond_cX)$ 收斂到全體四點（正確）。

---

## 5. DSL：六個新形式

```
L6  treespec  NAME := mode subtree|modal|cospec tree=path|star|y|chain nodes=N
                      [quant=forall|exists] [attr=rho|lam2|size|depth|deg] [op=le|ge]
                      [value=V] [tree2=...] [edges=[[..]]]
H7  hwpower   NAME := n=N arity=A cx=C payload=B header=H
E1  evotree   NAME := mode evolution|genes|family [steps=N] [dt=D] [p=P] [d=D] [gens=G]
M1  mergetree NAME := mode joint|frag [precursor=M] [peaks=[..]]
S1  dynspec   NAME := mode dynamic|molecular|cluster|graph|tensor|hyper
                      [n=N] [clique=K] [lengths=[..]] [kmax=K] [cut=R]
C1  cospec    NAME := mode search|pair [nmax=N] [graft=G] [tree=..] [tree2=..] [nodes=N]
```

形式總數：`12 + 6 + 15 + 6 = 39`。

### 5.1 十四個程式（`dendro/programs5/`）

| 程式 | 形式 | claim | 重點 |
|---|---|---|---|
| `t01_evotree` | evotree | 5 | Price 殘差 0、Fisher 比值≈1、剪枝＝全枚舉 |
| `t02_mergetree` | mergetree | 5 | LW 殘差 0、超度量、$n-1$ 次合併、動態插入 |
| `t03_dynspec_hyper` | dynspec | 5 | nullity＝分量數、$\lambda\in[0,2]$、二分⇔$\lambda_{\max}=2$ |
| `t04_dynspec_graph` | dynspec | 5 | 一般分支滿足 $\Sigma\cot$、有限差分 <1%、$k^2=\pi^2$ |
| `t05_dynspec_molecular` | dynspec | 5 | 閉式 $2\cos$、遞迴＝特徵多項式、加鍵單調 |
| `t06_dynspec_tensor` | dynspec | 5 | 截斷誤差恆等式、秩上界、秩-1 平坦 |
| `t07_mergetree_frag` | mergetree | 5 | DP＝暴力、質量平衡、解釋 6 條損失 |
| `t08_dynspec_cluster` | dynspec | 5 | Cheeger 界、$5+5$ 塊、遞迴改善 |
| `t09_dynspec_dynamic` | dynspec | 4 | 交錯、違反量 0、單調、Fiedler 上升 |
| `t10_cospec` | cospec | 5 | 共譜對在 $n=8$、非同構、走道相同、子樹譜不同 |
| `t11_evotree_genes` | evotree | 5 | 遞迴＝路徑、$F=1/16$、$V_A=2pq\alpha^2$、育種者方程 |
| `t12_evotree_family` | evotree | 5 | 折半精確、斜率 $-1$、衰減 $1/2$、祖先數 |
| `h07_hwpower` | hwpower | 5 | 黃金分割＝閉式、整數最佳、節能 36.5%、DVFS |
| `h08_treespec_logic` | treespec | 5 | 子樹 $\forall/\exists$、μ 不動點、共譜判定 |

合計 **14 程式 / 69 claim / 0 失敗**。

---

## 6. 三軌交叉驗證（41 個量）

`report5/dsl_results.json` 內含完整表格；以下為摘要（皆 41/41 通過）：

| 主題 | 量 | DSL | Python | 解析／定理 |
|---|---|---|---|---|
| T1 | Felsenstein 似然 | 77/500 | 77/500 | $77/500$ |
| T1 | Fisher 比值 | 1.0250 | 1.0250 | $1$（$\pm5\%$） |
| T2 | Lance–Williams 殘差 | 0 | 0 | 0（定理 2.1） |
| T3 | nullity（超樹／兩塊） | 1／2 | 1／2 | 分量數 |
| T3 | $\lambda_{\max}$（四邊形／三角形） | 2／1.5 | 2／1.5 | 閉式譜 |
| T3 | 窮舉失配 | 0 | 0 | 定理 3.2 |
| T4 | 第 4 個 $k^2$ | 9.86960 | 9.86960 | $\pi^2$ |
| T4 | 有限差分相對誤差 | 0.00222 | 0.00222 | $<0.01$ |
| T5 | 閉式譜誤差 | 0 | 0 | 定理 5.1 |
| T6 | 截斷誤差殘差 | $2\times10^{-15}$ | 同 | 0 |
| T6 | $\sigma_3$ | $2.3\times10^{-8}$ | 同 | 0 |
| T7 | DP−暴力 | 0 | 0 | 定理 7.1 |
| T7 | 指派數 | 720 | 720 | $6!$ |
| T8 | Cheeger 成立 | true | true | 定理 8.1 |
| T9 | 交錯違反量 | 0 | 0 | 0 |
| T10 | 首個共譜對 $n$ | 8 | 8 | 定理 10.1 |
| T10 | 8 節點樹數 | 23 | 23 | A000055 |
| T11 | $F$（近交） | 1/16 | 1/16 | 0.0625 |
| T11 | 育種者方程殘差 | $2.2\times10^{-16}$ | 同 | 0 |
| T12 | $\log_2$ 斜率 | $-1$ | $-1$ | 定理 12.2 |
| T12 | 第 8 代祖先數 | 256 | 256 | $2^8$ |
| H7 | $a^\*$ | 4.425395 | 4.425395 | $1+\sqrt{1+c_{msg}/c_x}$ |
| H7 | 黃金分割殘差 | 0 | 0 | 0 |
| H8 | 子樹 $\forall\rho\le2$ | true | true | — |

---

## 7. 規模與效能

| 項目 | 數值 |
|---|---|
| 新增程式碼 | `logic5.py` 482 行、`topics5.py` 1273 行、`run_dsl5.py` 253 行、測試 63 條 |
| 全套測試 | **214 條**，3.15.3 38.11 s／3.13.18 42.17 s |
| `run_dsl5` | 14 程式、69 claim、三軌 41/41、**5.0–5.6 s** |
| 主題總計算時間 | 13 個函式合計 **3.4 s**（最慢 T10 共譜搜尋 2.78 s，T4 量子圖 0.63 s） |
| 舊輪回歸 | `run_dsl4` 16/66/0/40-of-40（15.1 s）、`run_dsl3` 14/91/0/37-of-37（2.6 s） |
| 依賴 | 標準庫 only（`fractions`、`math`、`itertools`）；測試用 pytest |

---

## 8. 除錯、去重、債與死碼清理

### 8.1 本輪修掉的實質 bug（依發現順序）

| # | 症狀 | 根因 | 修法 |
|---|---|---|---|
| 1 | 特徵多項式對 $K_2$ 給 $[1,-2,-1]$ | Faddeev–LeVerrier 把 $\mathrm{tr}(M_k)$ 寫成 $\mathrm{tr}(A B_k)$，且 $M_k$ 的定義次序錯 | 改為 $M_1=A$、$c_1=-\mathrm{tr}M_1$；$M_k=A(M_{k-1}+c_{k-1}I)$、$c_k=-\mathrm{tr}M_k/k$ |
| 2 | 匹配多項式全為 0 | `_poly_shift` 在升冪表示下**前**補零寫成後補零 | 改為 `[0]*k + p` |
| 3 | 超圖 Laplacian 出現負特徵值、nullity 不符 | $\delta(e)$ 用 $|e|$ 卻讓 $d(v)=\sum w(e)/\delta$ 不一致；且 `Fraction ** Fraction(1,2)` 悄悄回傳 float | 度相容約定 $\delta=\max(|e|-1,1)$、$d(v)=\sum w/\delta$；零特徵值用同慣性精確矩陣的秩 |
| 4 | 量子圖只拿到半個譜 | 世俗方程用 $\Sigma\cot$，通分時 sin/cos 寫反，且**結構性漏掉解耦分支** | 改用 $2n\times2n$ 世俗行列式 + 解耦分支封閉形式 |
| 5 | T7 分數 16 vs 6 | DP 累加「到祖先的總分」而非「每條邊的分數」 | 只累加邊分數 |
| 6 | T10 `same_spectrum=false` | 浮點譜逐項 `==` | 以容差 1e-8 比較 |
| 7 | T11 路徑公式多算 | 把非簡單路徑（上下回頭）也算進去 | 只走「先上後下」的簡單路徑，折返點帶 $(1+F_A)$ |
| 8 | T11 $F_7=3/16$ | 系譜讓 5、6 同時是表兄妹與同母半手足（母 4 相同） | 改為 5=(2,4)、7=(3,6) 各有獨立配偶，$F=1/16$ |
| 9 | T12 譜半徑 1 | 把「總血統守恆」特徵值 1 當成衰減率 | 明確區分：衰減率是 $\{1,1/2\}$ 中的 $1/2$ |
| 10 | H7 最佳 arity 落在邊界 16 | 原模型每節點成本不含隨 $a$ 成長的項 ⇒ $E(a)$ 單調 | 加入全對全匯流排 $\propto a^2$，得到內部駐點與閉式 |
| 11 | `rooted_nodes` 回傳整棵樹 | 用「可達」而非「後代」 | 依全樹根定向取後代 |
| 12 | `t09_dynamic_spectrum(n=6)` 越界 | 預設加邊用固定索引 | 由 $n$ 推導並過濾 |

### 8.2 去重

* T5 的 Laplacian 加鍵檢查與 T9 的單調性檢查共用同一 PSD 更新，但 T5 只驗「整譜不減」、T9 驗「交錯 + Fiedler 追蹤」，無重複實作（各自內聯 4 行）。
* 矩陣秩：`_rank_frac`（Fraction 高斯消去）與 `_numeric_rank`（浮點 + 容差）語意不同，未合併，已在 docstring 註明用途差異。
* `_det` 只給量子圖世俗行列式用；`num.det` 是複數版本，未互相取代（避免把複數路徑引入精確檢查）。

### 8.3 債與死碼

* `logic5.tree_attrs` 的 `edges` 屬性目前只有 `treespec` 的 `attr=` 選項沒用到，但它是「子樹邊數」的自然謂詞，保留（已在 docstring 標為可用謂詞）。
* `topics5._graft_tail` 在 T10 的嫁接實驗中是必要元件（即使結果是 0/64 的負面結果）。
* **AST 掃描後刪除的死碼（本輪新增、從未使用）**：`logic5.is_integral_poly`、`logic5.radius_from_charpoly`、
  `logic5._poly_sum`、`logic5.cospectral_subtree_pair`（T10 改用 `t10_cospectral` 的整棵樹搜尋）、
  `logic5._CHILD`（未使用的常數）、`topics5._secular` 與 `topics5._secular_pole_free`
  （改用世俗行列式後失效；「偽根」的說明已移入 `_secular_det` 的 docstring）。
  刪除後 `logic5.py` 511 → 482 行、`topics5.py` 1294 → 1273 行，214 條測試與 41 個三軌量仍全綠。

### 8.4 靜態檢查

* `python -W error::SyntaxWarning -c "import 全部 dendro 模組"` → 無警告。
* 未使用的 import 已清（`topics5` 只 import `logic5`、`num`、`power`）。

---

## 9. 已知限制

1. **T4 的譜求根**用固定網格變號掃描；若兩個根落在同一格內仍可能漏（本輪 6 組長度皆未發生，且與有限元素逐項對上）。文件化為已知限制，未改寫成 Sturm 序列。
2. **T3 的 $\delta(e)$ 約定**是圖相容的選擇，與 Zhou–Schölkopf 原文（$\delta=|e|$）不同；本輪在 docstring 與報告都標明，退化為圖時才是古典 Laplacian。
3. **T10 的嫁接實驗**只掃了 64 組（$n=8$ 對的所有頂點配對）× 尾巴長度 1/2/3；更長的尾巴未掃。
4. **T11 的育種者方程**在 $d\ne0$ 時有非零殘差，本輪只把它當「偏差存在」的證據，未做 Bulmer 效應的世代模擬。
5. **H7** 的 $c_x$（全對全匯流排每埠能量）是模型參數，不同製程需重標；閉式關係 $a^\*=1+\sqrt{1+c_{msg}/c_x}$ 本身與參數無關。

---

## 10. 結論

* 十二個概念 + 一個硬體主題，全部以「結構 → 定理 → 演算法 → 三軌驗證」落地：**14 個 DSL 程式、69 條 claim 全綠、41 個三軌量全過**。
* 兩個最硬的結果：
  1. **量子圖的譜分裂定理**（一般分支 vs 解耦分支），用「$(1,1)$ 兩叉星 = 長度 2 Dirichlet 區間」與「第 4 個特徵值 $=\pi^2$」兩個可手算的事實釘死。
  2. **縮減樹 arity 閉式** $a^\*=1+\sqrt{1+c_{msg}/c_x}$：從能量模型直接推導，黃金分割與整數掃描都落在同一點，節能 36.5%。
* 共譜樹的**負面結果**（64 組嫁接皆不保持共譜）與**正面建構**（根化匹配多項式相同 ⇒ 共譜）並列，說明「譜」比「局部嫁接」更精細。
* 形式總數 33 → **39**；測試 151 → **214**；舊輪全部回歸通過。
