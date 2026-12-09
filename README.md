# pedigree_algebra — 譜系樹代數：定理、算法、計算

[![CI](https://github.com/vv0101v01/dendro/actions/workflows/ci.yml/badge.svg)](https://github.com/vv0101v01/dendro/actions/workflows/ci.yml)
[![tests](https://img.shields.io/badge/tests-385%20passed-brightgreen)](https://github.com/vv0101v01/dendro/actions/workflows/ci.yml)
[![deps](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-blue)](ci/check_stdlib_only.py)

把 15 個譜系樹結構（交配譜系、母函數、分支大小、條件非滅絕極限、重組鏈接、多基因分層、
突變起源、金曼溯祖、漂變分支、多合併、Yule 訓練根譜、分類譜系、網狀演化、線性化特徵譜、跨代記憶）
放進同一套 **母函數 → 隨機過程 → 線性算子 → 標度極限** 的抽象階梯，
每一條定理都用 **閉式公式 = 遞迴/DP = 蒙地卡羅** 三軌獨立計算驗證。

* 手冊（定理 + 證明要點 + 算法 + 驗證數字）：**[`THEOREMS.md`](THEOREMS.md)**
* 第三輪（18 形式 DSL + 主題 8/20/21/22/25/28/31/35/39/41/46/50/51/68）：**[`report3/report.md`](report3/report.md)**
* 第四輪（**33 形式 DSL**：高階邏輯 12 + 硬體 3 + 主題 1–12）：**[`report4/report.md`](report4/report.md)**
* 第五輪（**39 形式 DSL**：樹狀／譜／演化 12 主題 + 高階樹譜邏輯 + 硬體功效能）：**[`report5/report.md`](report5/report.md)**
* 第六輪（**45 形式 DSL**：規範形式引擎 + 反演槓桿範疇化 + 14 主題）：**[`report6/report.md`](report6/report.md)**
* 第七輪（**47 形式 DSL**：定理 ↔ 演算法往復 + 除錯去重減債）：**[`report7/report.md`](report7/report.md)**
* 計算報告（圖表 + 全表格）：**[`report/report.html`](report/report.html)** ／ `report/report.md`
* 原始數據：`report/results.json`

---

## 快速開始

```bash
python3 -m pytest tests -q               # 385 個斷言（86 + 65 + 63 + 90 + 81），~75 秒
python3 -m dendro.run_dsl7               # 第七輪：8 程式 / 56 claim / 三軌 23/23 / 6 定理
python3 -m dendro.run_dsl6               # 第六輪：17 程式 / 83 claim / 三軌 45/45
python3 -m dendro.run_dsl5               # 第五輪：14 程式 / 69 claim / 三軌 41/41
python3 -m dendro.run_dsl4               # 第四輪：16 程式 / 66 claim / 三軌 40/40
python3 run_all.py                       # 全量計算 ~55 秒 → report/
```

零第三方依賴（只用標準庫 `fractions`、`math`、`random`），Python 3.11+ 均可；
已在 **Python 3.13.18** 與 **Python 3.15.3**（最新穩定版，2026-12-08 自原始碼建置）上實測通過。

## Python 最新穩定版

| 項目 | 值 |
|---|---|
| 版本 | **3.15.3**（2026-12-08；同日亦發布 3.14.11；下一版 3.15.4 預計 2027-02-02） |
| 原始碼 | `downloads/Python-3.15.3.tar.xz`（26,246,652 bytes） |
| sha256 | `56662f9aa410e0477977b21dcda5f81884e5e0083c915e7259d2f4ccde4fb1a8` |
| 安裝 | `uv` 尚無 3.15.3 的預編譯包 ⇒ 自原始碼 `./configure --prefix=… --with-ensurepip=install && make -j2 install`（`.local/python3153/bin/python3.15`） |
| 3.15.3 內容 | 約 423 項修正、169 位貢獻者；內建 zstd → 1.6.0、libexpat → 2.11.0（CVE-2026-124851 / 124317 / 128241 / 134703） |
| 3.15 新語法 | `lazy import`（PEP 810）、`frozendict`（PEP 814）、`sentinel`（PEP 661）、UTF-8 預設編碼（PEP 686）、**comprehension 內 `*` 展開**（PEP 798）、`profiling.tachyon` 取樣分析器（PEP 799） |

```python
# 3.15 語法示範（本機 3.15.2 實測）
from builtins import frozendict, sentinel
MISSING = sentinel("MISSING")
cfg = frozendict(model="kingman", n=12)          # 可雜湊、不可變
rows = [[*a, *b] for a, b in [((1, 2), (3,))]]    # PEP 798 展開
lazy import json                                  # 只在首次使用時載入
```

## 檔案結構

```
pedigree_algebra/
  species.py         平面/有根樹母函數、Lagrange–Bürmann、Catalan/Motzkin/Cayley、交配物種
  branching.py       Galton–Watson：Borel–Tanner、尺寸偏倚分支律、Yaglom、脊分解、CRT
  coalescent.py      金曼溯祖、Yule 純生樹、SFS、Wright–Fisher 漂變、Λ-溯祖（多合併）
  pedigree.py        A 矩陣、Henderson 定理、Neumann 級數、路徑法近親、祖先過程、記憶變異
  recomb_network.py  有向矩陣樹定理（=2^r 棵顯示樹）、四配子檢定、LD 幾何衰減
  spectrum.py        Brownian 共變異數譜、Kirchhoff、PIC、分層多基因變異、突變年齡
  plot.py            零依賴 SVG 繪圖（inline，可在沙箱預覽）
run_all.py           總跑並產生報告
tests/test_all.py    24 個定理斷言
THEOREMS.md          定理手冊（15 節 + 算法總表）
setup_python.sh      下載並安裝最新穩定版 Python
downloads/           原始碼 tarball + 下載清單
report/              report.html / report.md / results.json
```

## 三軌驗證長什麼樣（節錄）

| 定理 | 閉式 | 獨立計算 | 蒙地卡羅 |
|---|---|---|---|
| 金曼 E[T_MRCA] | 2(1−1/n) = 1.8333 | 遞迴 Σ2/(k(k−1)) | 1.8100 |
| E[L_i] = 2/i | 2.000, 1.000, 0.667 | — | 1.989, 0.998, 0.644 |
| Yule E[Sackin] = 2n(H_n−1) | 8.6667 (n=4) | 窮舉 18 個 ranked history | — |
| Λ-溯祖 λ_{b,k} | B(k−α,b−k+α)/B(2−α,α) | Simpson 積分（去奇異點）| 10 位吻合 |
| Henderson A⁻¹ | (I−P)ᵀG⁻¹(I−P) | 精確有理數求逆 | 完全相等 |
| 矩陣樹定理 | det(L_root-minor) = 2^r | 枚舉 2^r 種來源 | 完全相等 |
| 四配子檢定 | ≤3 配子 ⇔ 可樹化 | 窮舉 15 棵 4 葉樹 | 完全一致 |
| Yaglom 極限 | (1−m)m^{k−1} | 精確 DP | sup 距離 2.8e−10 |
| PIC 對比 | Var = σ² | Jacobi 對角化 | 1.028 |

---

# 第二輪：Dendro DSL（12 形式）+ 主題 16–25

> 把主題 16–25 的數學**寫成一門語言**：12 個語法形式，10 個程式，60 條可執行命題。

* 語言規格：**[`DSL.md`](DSL.md)**
* 主題報告（三軌對照 + 定理推導）：**[`report2/report.md`](report2/report.md)**
* 原始數據：`report2/dsl_results.json`

```bash
python3 -m dendro.run_dsl            # 10 個 DSL 程式 + 三軌交叉驗證（5.9 秒）
python3 -m dendro.topics16_25        # 只跑 Python 軌
python3 -m pytest tests/test_dsl.py  # 34 個斷言（10 秒）
```

## 12 個語法形式

| 層 | 形式 | 語法 | 對應數學物件 |
|---|---|---|---|
| 高階邏輯 | L1 | `claim 名 := 命題 given 前提` | 帶假設的命題 |
| 高階邏輯 | L2 | `forall x in 集合 { … }` | 有限全稱（回報反例見證） |
| 高階邏輯 | L3 | `lfp \x -> … from x0 eps … max N` | 最小不動點 + 收縮率憑證 |
| 硬體協作 | H1 | `kernel threads=N lanes=N dtype=f32 { … }` | 排程／運算量／能量模型 |
| 結構 | D1 | `tree T = {1 \| {2 \| 3}}` | 樹物件 |
| 結構 | D2 | `walk postorder T as V { … }` | 樹摺疊 |
| 結構 | D3 | `match T { leaf(x) => … ; branch(xs) => … }` | 結構分派 |
| 結構 | D4 | `species S = X * SEQ(S) order 12` | 物種母函數（精確有理數） |
| 結構 | D5 | `A \|> rho` | 算子管線 |
| 對偶 | D6 | `orbit x' = f(x) from x0 steps N watch g(x)` | 迭代軌道 |
| 對偶 | D7 | `uncertain radius R around A { … }` | 不確定集／魯棒譜 |
| 對偶 | D8 | `consistent(net(n, edges, mats))` | 分枝圖一致性憑證 |

## 主題 16–25 的十條定理（全部以程式檢查）

| # | 定理 | 關鍵數字（解析 / Python / DSL） |
|---|---|---|
| 16 | 分枝圖缺陷界 $\delta\le\lVert R\rVert\lVert F-G\rVert\lVert R'\rVert$，一階於擾動 | 比值 sup 0.9116 ≤ 1（400 組）／斜率 0.9928 |
| 17 | $h(root)=\sum_v(\prod W)a_v$，$\partial h/\partial a_{\text{leaf}}=W^{d}$ | 誤差 9.1e−16 / 3.9e−10 |
| 18 | Kleene 型別迭代次數 = AST 高度；靜態 100% vs 動態 79.4% | 比值 1.000 / 344 of 433 |
| 19 | Gelfand $\rho=\lim\lVert A^k\rVert^{1/k}$；分枝增益 $\to b\rho$；預解式 $\iff b\rho<1$ | 1.3 / 1.3257（帶 $C^{1/k}$ 修正誤差 0.0017）／$b\rho=0.3407$ |
| 20 | Bauer–Fike 圓盤界（正規時銳）；$r^\star=\lvert\mathrm{Re}\lambda\rvert\lvert y^{T}x\rvert$ | 0.8297 ≤ 1／$r^\star$=0.048427（誤差 0.2%→一階收斂） |
| 21 | Henderson $A=TDT^{T}$，$T=(I-P)^{-1}$ 為最小不動點 | 殘差 **0.0**（精確）／$\mathrm{nnz}$ 59 vs 33 |
| 22 | Lagrange–Puiseux：$\rho=1/4$（反函數臨界點），$a_n\sim n^{-3/2}\rho^{-n}/\sqrt\pi$ | $C$ 誤差 0.56%／$\rho$=0.25 精確 |
| 23 | Yule 枝條律 $\mathbb{E}[N_k]=2n/(k(k+1))$，母函數在 $z=1$ 有對數奇異點 | 偏差 3.34%／尾指數 −1.939 |
| 24 | Yaglom：$Z_n/n\,\vert\,\text{survival}\to\mathrm{Exp}(2/\sigma^2)$；極限樹 = Yule | $n\mathbb{P}(\text{alive})\to3$：2.83／Sackin 誤差 0.20% |
| 25 | 五類軌道率：$\log(1-r)$、$\lvert\lambda\rvert^2=1-r$、$\log2/\log(1+\lambda)$、$\lambda_s/\lambda_u$、Lyapunov 不變 | 誤差 5.6e−17 / 1.1e−16 / 2.3147 / 5.0e−4 / 3.0e−5 |

## 檔案地圖（第二輪）

```
dendro/
  num.py          數值核心（Faddeev–LeVerrier 特徵多項式、Durand–Kerner 求根、Jacobi、伴隨矩陣）
  core.py         lexer + Pratt parser（12 形式 + if/then/else、λ、索引、屬性、管線）
  interp.py       求值器：Environments、物種級數（Fraction）、樹摺疊、軌道、一致性、魯棒譜、kernel 排程
  topics16_25.py  主題 16–25 的 Python 軌（含 shared_reference 三軌基準）
  run_dsl.py      跑 10 個 DSL 程式 + 21 項交叉驗證 → report2/dsl_results.json
  programs/       t16…t25 十個 .dendro 程式（193 行）
DSL.md            語言規格（12 形式、內建庫、形式↔主題對照）
report2/          report.md（主題報告）、dsl_results.json
tests/test_dsl.py 34 個斷言（形式解析 + 求值語義 + 十條定理 + 三軌一致）
```

---

# 第三輪：Dendro 18 形式 + 14 個動態主題（8, 20, 21, 22, 25, 28, 31, 35, 39, 41, 46, 50, 51, 68）

> 第二輪把主題寫成語言（12 形式）；第三輪把語言**擴充到高階邏輯與低階硬體**（+6 形式），
> 再用它寫下 14 個動態樹／族群／超圖主題的定理與算法。

* 語言規格（18 形式）：**[`DSL.md`](DSL.md)**
* 主題報告（14 主題 × 計算中／推論出／參透出 + 三軌對照）：**[`report3/report.md`](report3/report.md)**
* 原始數據：`report3/dsl_results.json`

```bash
python3 -m dendro.run_dsl3           # 14 程式 / 91 claim / 7 forall / 37 交叉驗證（4.0 秒）
python3 -m pytest tests/test_dsl3.py # 28 個新斷言
.venv315/bin/python -m dendro.run_dsl3   # 在 Python 3.15.2 上跑（走 PEP 798 等新語法路徑）
```

## 六個新形式

| 層 | 形式 | 語法 | 對應數學物件 |
|---|---|---|---|
| 高階邏輯 | **L4** | `logic 名 := forall R/2 size 3 base refl { … }` | **二階邏輯**：量化的對象是「關係」（𝒫(Uᵏ)），窮舉求值並回報反例／見證 |
| 高階邏輯 | **L5** | `temporal 名 := steps 20 from x0 by f check eventually P` | **有界 LTL**：`□/◇/U`，並自檢展開律 |
| 硬體／功效能 | **H2** | `energy 名 cap=1e-6 freq=2.5e9 volt=0.8 { … }` | 動態＋漏電能量、ops/J、**Landauer 效率**、DVFS 最佳點 |
| 硬體／功效能 | **H3** | `tile 名 n=512 block=32 model=matmul cache=32768 { … }` | 分塊／快取成本模型（DRAM 流量降 Θ(B)） |
| 動態結構 | **D9** | `evolve 名 pop=16 gens=12 { fitness = \t -> … }` | 子樹交叉／突變／選擇的族群演化 |
| 動態結構 | **D10** | `hyper 名 order=3 nodes=6 edges=[[0,1,2], …] { … }` | 超圖團展開／正規化拉普拉斯譜、GYO 超樹 |

## 14 個主題的定理（全部三軌驗證）

| # | 主題 | 定理（推論出） | 關鍵數字 |
|---|---|---|---|
| 8 | 動態線性化迭代雅可比近似 | Newton q-二次；chord 以 ρ=‖I−B₀⁻¹J*‖ q-線性；Broyden 保割線方程、q-超線性 | 1.848 / 1.004（ρ 0.4410 vs 實測 0.4442）/ 割線殘差 1.1e−16 |
| 20 | 動態基因共適應複合體 | Perron–Frobenius：`ρ(A+B) ≥ max(ρ_A,ρ_B)`；Bauer–Fike 圓盤 | ρ 1.0275, 0.8854 → 1.439；時間尺度比 10.35 |
| 21 | 動態子樹交叉 | 尺寸律 `|T'| = |T₁| − |T₁|ₚ| + |T₂|_q|`（精確） | 100 % 成立；交叉冗餘 37.0 % |
| 22 | 動態子樹突變 | 根不變率 `1−1/n`、g 代 `Π(1−1/n_k)`；`E[Δ|T|]` 只依「新−舊」期望差 | 0.8475 vs 0.8454 |
| 25 | 動態系統發生演化樹 | `E[S(t)]=e^{(λ−μ)t}`、生存率 `(λ−μ)/λ`、Gernhard 重建 ⇒ Colless Θ(n log n) | z ≤ 2.3；Sackin/(2n ln n)=0.847（理論 0.859） |
| 28 | 動態遺傳漂變 | 鞅性、`Var=pq(1−(1−1/2N)^t)`、固定機率 `p₀`、譜隙 `1/(2N)` | 誤差 0.0 / 0.0；譜隙 0.062502 vs 0.0625 |
| 31 | 動態迭代展開樹 | `|T_k|=1ᵀM^k u₀`、`→ρ(M)`、封閉式 `2^{k+1}−1`、Banach 收縮 | 尺寸 gap **0**；比值 → 2.00098 |
| 35 | 動態增量式樹更新 | 翻轉 `2n−popcount(n)`、合併 `n−popcount(n)`、攤還 ≤ 2 | 2047 / 1023（gap 0）；能量 25.6×、DRAM 51.2× |
| 39 | 動態蒙地卡羅迭代樹 | Auer 後悔界 `8Σln N/Δ + (1+π²/3)ΣΔ`；UCT 收斂到 minimax | 後悔 95.2 ≪ 1117.4；斜率 25.2 ≤ 146.7 |
| 41 | 動態族群多樣性熵 | Jensen：`E[H(p_{t+1})] ≤ H(p_t)`；有效型別數 `e^H` 不增 | 3.1161 → 0.3182；96.7 % 世代 ΔH ≤ 0 |
| 46 | 動態適應度景觀 | `ρ₁(K)` 單調降；**K=0 精確 `ρ₁=1−2/L`**；`ℓ=−1/ln ρ₁`；漫步 Θ(L) vs O(1) | 0.848（精確 0.8333）；漫步 6 vs 4 |
| 50 | 動態可演化性 | Price 恆等式；可演化性對 μ 單峰、`μ* ~ 1/√L` | 殘差 0.0；μ*=0.2（μ*√L=0.69） |
| 51 | 動態線段樹 | 區間分解 ≤ `2⌈log₂n⌉` 節點；更新一條路徑 | 4/6/8/10 ≤ 4/8/10/12；能量 25.6× |
| 68 | 動態高階超圖／超樹譜 | 零特徵值=分量數；`λ₂/2≤h≤√(2λ₂)`；Weyl `|Δλ|≤‖ΔA‖`；GYO 超樹 | 1=1；h=0.2609∈[0.25,1]；1.819 ≤ 4.243 |

## 功效能（H2/H3）一覽

| 情境 | 節省 |
|---|---|
| 分塊矩陣乘（n=512, B=32） | DRAM 流量 **30.1×**，算術強度 0.2 → 6.02 op/byte |
| 增量樹更新（n=1024） | 能量 **25.6×**、DRAM **51.2×** |
| chord vs Newton（n=64） | 能量 **−56.6 %** |
| Broyden vs Newton（n=64） | 能量 **−44.3 %** |
| DVFS 最佳點 | V* = 0.857 V（比 0.31 V 省 24×） |

## 第三輪檔案地圖

```
dendro/
  compat.py      Python 3.15 語法層（sentinel / frozendict / PEP 798 / lazy import 偵測）
  power.py       功效能：CMOS 動態＋靜態能量、DVFS 最佳點、Landauer、分塊模型
  dynsys.py      牛頓／割線／Broyden、WF/Moran 鏈、展開、UCB、線段樹、有界 LTL、二階邏輯求值
  dyngen.py      樹操作、子樹交叉／突變、GA、NK 景觀、超圖拉普拉斯
  topics_a.py    主題 8, 20, 21, 22, 25, 28, 31（Python 軌 + theorem/algorithm/insight）
  topics_b.py    主題 35, 39, 41, 46, 50, 51, 68
  programs3/     14 個 .dendro 程式（463 行，中文註解）
  run_dsl3.py    三軌交叉驗證 runner → report3/dsl_results.json
tests/test_dsl3.py  28 個新斷言（六形式、14 主題定理、三軌一致、3.15 語法）
report3/          report.md、dsl_results.json
```

## 第四輪檔案地圖

```
dendro/
  logic3.py      高階邏輯核心：Kripke/μ-演算、CEGAR、λΠ（de Bruijn + natrec）、LJ 相繼式、
                 三階函數量化、自由範疇與泛性質
  topics4.py     12 個主題 + 3 個硬體主題的 Python 實作（每題：結構 → 定理 → 演算法 → 殘差）
  forms4 相關     core.py 的 FORMS4 解析、interp.py 的 15 個形式處理器
  programs4/     16 個 .dendro 程式（15 個新形式，中文註解）
  run_dsl4.py    三軌驗證 runner（Python / DSL / 解析或獨立演算法）→ report4/dsl_results.json
tests/test_dsl4.py  65 個新斷言（形式解析、claim、模態與 μ-演算、CEGAR、λΠ/LJ、12 主題恆等式、H4–H6 閉式）
report4/           report.md、dsl_results.json
```

## 第五輪檔案地圖

```
dendro/
  logic5.py      精確譜工具箱：Faddeev–LeVerrier 特徵多項式（Fraction）、Jacobi 譜、
                 匹配多項式、樹碼／同構、連通子集、張量屬性、模態 μ-演算、子樹量化
  topics5.py     12 個主題 + H7 硬體功效能的 Python 實作（結構 → 定理 → 演算法 → 殘差）
  forms5 相關     core.py 的 FORMS5 解析、interp.py 的 6 個形式處理器（含 mode 分派）
  programs5/     14 個 .dendro 程式（6 個新形式，中文註解）
  run_dsl5.py    三軌驗證 runner（Python / DSL / 解析或定理值）→ report5/dsl_results.json
tests/test_dsl5.py  63 個新斷言（6 形式解析、14 程式 claim、12 主題恆等式、H7 閉式）
report5/           report.md、dsl_results.json
```

## 第五輪一覽

| 主題 | 形式 | 關鍵結果 |
|---|---|---|
| T1 進化論-演變 | `evotree` | Price 殘差 0、Fisher 比值 1.025、剪枝＝全枚舉 $=77/500$ |
| T2 動態遞迴結合樹 | `mergetree` | Lance–Williams 殘差 0、超度量、$n-1$ 次合併 |
| T3 超譜樹 | `dynspec` | nullity＝分量數；窮舉 63 圖「$\lambda_{\max}=2\iff$二分」失配 0 |
| T4 量子圖譜重構 | `dynspec` | 一般／解耦分支分裂；$k^2=\pi^2$；有限差分 0.22% |
| T5 分子譜分解 | `dynspec` | $2\cos(k\pi/(n+1))$ 閉式；遞迴＝特徵多項式；加鍵單調 |
| T6 張量譜樹 | `dynspec` | $\|T-P_rT\|^2=\sum_{i>r}\sigma_i^2$（殘差 0）；TT 秩 $[2,2,2]$ |
| T7 質譜裂解樹 | `mergetree` | DP＝暴力（720 指派）；質量平衡 |
| T8 譜聚類樹 | `dynspec` | Cheeger $0.0363\le0.0476\le0.3811$；切成 5+5 |
| T9 動態譜樹 | `dynspec` | 交錯違反量 0；Laplacian 加邊單調 |
| T10 動態共譜樹 | `cospec` | 首個共譜對在 $n=8$；嫁接 0/64（負面）＋ Schwenk 正面建構 |
| T11 基因因子 | `evotree` | 遞迴＝路徑公式（殘差 0）；$F=1/16$；育種者方程殘差 $2\times10^{-16}$ |
| T12 家族因子-込代 | `evotree` | 血統折半精確；$\log_2$ 斜率 $-1$；代際算子 $\{1,1/2\}$ |
| H7 功效能縮減樹 | `hwpower` | $a^\*=1+\sqrt{1+c_{msg}/c_x}=4.425$；節能 36.5% |
| H8 高階樹譜邏輯 | `treespec` | 子樹量化、μ 不動點、共譜判定（精確特徵多項式） |

## 第四輪一覽

| 主題 | 形式 | 關鍵結果 |
|---|---|---|
| T1 軌道泛化譜 | `orbitgen` | 收斂率 = ρ = 0.773205（殘差 1e−12）；Lipschitz 界成立 |
| T2 CEGAR | `cegar` | 5 次迭代（$n+1$）、bad 塊 16→1、抽象安全 |
| T3 依賴證明項 | `depend` | `plus : Nat→Nat→Nat`、步數斜率恰 3、排中律不可證 |
| T4 鍵維度截斷 RG | `tensor` | 截斷誤差 = ｜λ₂｜、一步固定點、相對誤差飽和 |
| T5 Frobenius 濾子 | `prism` | 維度階梯 16,8,4,2,1；$FV=VF=p$ |
| T6 次傅立葉擴散 | `spectral` | 測地線指數 ½、$Q=4$、返回機率 $n^{-2}$ |
| T7 Milstein | `milstein` | 強階 0.5056 / 0.9908 |
| T8 跨宇宙對數 | `teich` | $\log\lvert q\rvert=-2\pi\mathrm{Im}\,\tau$ 殘差 0；$p-1$ 個 Teichmüller 提升 |
| T9 鏡像對稱 | `mirror` | 推導出 PF 算子（殘差 0）、$\lambda=\theta_2^4/\theta_3^4$、$\mathrm{FM}^2=-I$ |
| T10 Floer | `floer` | $HF=(1,1)$、面積=Δ作用量（1.7e−3） |
| T11 C*-K 理論 | `cstar` | $K_0=\mathbb Z^2$、相對攪撓 $\mathbb Z/2$ |
| T12 樹範疇 | `dendroid` | 13,563 次嫁接窮舉 0 失敗、Fuss–Catalan |
| H4 管線 | `pipeline` | 44 週期（閉式=模擬）、加速比 4.545 |
| H5 DVFS | `dvfs` | $V^\*=0.528$（歐拉條件）、節能 37.2% |
| H6 稀疏 | `sparsity` | 運算量 1/4、能量比 0.414、roofline 2.08× |

## 第五輪一覽

| 主題 | 形式 | 關鍵結果 |
|---|---|---|
| T1–T12 | `evotree`／`mergetree`／`dynspec`／`cospec` | 14 程式 / 69 claim / 三軌 41-of-41；Price 殘差 0、$k^2=\pi^2$、$F=1/16$、首個共譜對 $n=8$ |
| H7／H8 | `hwpower`／`treespec` | $a^\*=4.425395$、節能 36.46%；$P_6$ 的 15 個連通子集 |

## 第六輪一覽（規範形式 + 可判定性 + 反演槓桿範疇化）

新增 6 個形式（總數 **45**）、14 個主題、22 個舊編號 → 16 條規範形式、
定理 L 與其 3 個演算法；**83 claim / 0 失敗、三軌 45-of-45、304 tests**。

| 主題 | 形式 | 關鍵結果（皆為實跑） |
|---|---|---|
| T1 元算子／元流形 | `metaop` | `ad` 是同態（殘差矩陣 0）、`spec(ad_A)=spec(A)−spec(A)`、`dim 25` |
| T2 元符號／元索引 | `metaindex` | 同構橋 recall 1.0、有損橋 0.45、兩層索引 63→32 次距離計算且結果全同 |
| T3 奴役迴圈 | `slaving` | $x^\*=\pm\sqrt{\lambda\gamma}$、奴役誤差 $\times\gamma\to1/2$、尺度比 $\gamma/2$ |
| T4 環境多樣性覆蓋 | `coverage` | $\lceil1/\varepsilon\rceil^d$ 網格、未覆蓋 0、貪心 9 > 下界 4 |
| T5 哈密頓類結構 | `metaop` | $S^\top JS=J$ 精確、`det=1/2` 被拒、辛漂移/顯式漂移 = 0.0041 |
| T6 規則學習／程序通用化 | `coverage` | 版本空間 $11\to1$、121 目標全可辨識、留出準確率 1.0 |
| T7 因果正規範形 | `coverage` | CPDAG 與真值相符、$v_2\perp v_3\mid v_1$（殘差 0）、do 殘差 0 |
| T8 量子連續場脈衝態 | `slaving` | 質量漂移 $4.1\times10^{-14}$、振幅誤差 $8.7\times10^{-4}$、寬度 2.578 vs 2.634 |
| T9 算子群並行訓練 | `metaop` | Noether 殘差 0、軌道平均後仍是 0、$\lVert\bar g\rVert/\lVert g\rVert=1$（並行≡串行） |
| T10 在線/離線蒸餾 | `slaving` | 迭代數比 1.23–1.25（同速）、每步 $O(d)$ |
| T11 記憶 4 倍增 | `metaindex` | 參數 2304→576（4×）、容量/參數增益 4.571、塊結構直接驗證 |
| T12 晶格跨疊噴式遞歸 | `metaop` | Faà di Bruno ≡ 符號展開（殘差 0）、次數 $2^5=32$、計算量 5 vs 32 |
| T13 知識投映不變量 | `metaindex` | 同構：特徵多項式／生成樹 72／圈秩全守恆；擾動：72→64 |
| T14 域擴展函子核 | `metaop` | 核矩陣與 $\alpha$ 全同、等距殘差 0、非等距殘差 0.9412 |
| 定理 L | `lever` | 5 個 $\varphi$ 家族「係數槓桿 ≡ 冪級數反解」、逆物種殘差 0、Prüfer 雙射 $6^4=1296$ |
| 範疇化見證 | `lever` | A000081／A000055 由 Euler 變換與 Otter 公式**算出**、標號不對稱恆等式 |
| 舊編號 | `nf` | 22 個編號 → 16 條規範形式（5 組同構去重）、六個判定程序全綠 |

詳細：`report6/report.md`、`report6/dsl_results.json`。

---

## 第七輪：除錯／去重／減債／清死碼 ＋ 定理 ↔ 演算法的第二次往復

**清理**：淨刪 **2,046 行**（`dendro/`＋`pedigree_algebra/` 17,719 → 15,673）。
新增兩個共用模組讓「同一件事只有一份實作」變成機器可檢驗：

* `dendro/exact.py`（179 行）——全專案唯一的精確線性代數（`det`／`solve`／`mat_inv`／
  `charpoly_*`／`mat_mul` 等，泛型支援 `Fraction`／`int`／`float`／`complex`）；
* `dendro/xcheck.py`（69 行）——全專案唯一的三軌比對（`resolve`／`as_num`／`compare`）。

刪掉 **39 個函式副本 + 6 個死函式**、**6 處 `__import__` 魔法 → 0**：
`topics6` 的 11 個矩陣 helper、`num` 的 6 個、`pedigree` 的 2 個、三份 `_det`、
兩份 `jacobi_eigen`、六份 `_resolve`／`_num`、`leaf`／`branch`／`matvec` 各一份，
以及死碼 `egf_mul`／`_binom`／`ps_compose`／`annotate`／`depth_of`／`_paths_to_ancestors`。
`tests/test_theorems7.py` §8 用 AST 把以上全部鎖成**回歸測試**。

**定理**：新增 6 條，分三條鏈，每條都是「現象 → 定理 → 演算法 → 定理（演化）→ 演算法（衍生）」：

| 鏈 | 定理 | 一句話 | 演算法 |
|---|---|---|---|
| A | A1 | 奴役誤差 $e=\frac{2\lambda^2}{\gamma}v(1-v)+O(\gamma^{-2})$，上確界 $\lambda^2/2\gamma$ 於 $x=\sqrt{\lambda\gamma/2}$ | 免積分預測誤差剖面 |
| A | A2（演化） | 約化場 $\dot x=(\lambda x-x^3/\gamma)/(1-2x^2/\gamma^2)$，**不動點免修正** | 一維替代二維，改善 $\approx1.35\gamma$ 倍 |
| B | B1 | $\varepsilon(S)=\sum_{j\notin S}\Delta_j$；$g_k>2\varepsilon\Rightarrow$ top-$k$ 不變，$R\ge\hat R$ | 用間隙分布算出 recall 下界 |
| B | B2（演化） | $\varepsilon$ 可加 ⇒ 最優座標集 = 全距最大的 $s$ 個；保證區為上區間 | 封閉解反解最小索引維度（$d=3$ 時 $s=2$） |
| C | C1 | $L_\varphi$ 是 $\mathbb Q$-代數同構，$M$ 單位下三角、$\det=1$、Horner $O(n^2)$ | Horner ＋ 三角性／環同態檢驗 |
| C | C2（演化） | $C_Y=I+N$（冪零）$\Rightarrow C_Y^{-1}=\sum_{k<n}(-N)^k$ | 有限等比級數算逆物種，三軌一致 |

**本輪最重要的兩個發現**（都寫進 `report7/report.md` §7）：

1. 慢變數的**追蹤誤差**不是 $O(1/\gamma)$ 而是 $O(\gamma^{-1/2})$——誤差是「場的偏差」
   在通過 $v\approx1/2$ 的 $O(1)$ 時間上的累積；修正場把它推到 $\gamma^{-3/2}$。
   數值 log-log 斜率 $-0.504$／$-1.51$ 與推導一致。
2. 「recall 對索引維度單調」**是錯的**（截斷距離會改變成對排序）；可證的是
   失真的可加性與「保證區為上區間」。

**驗證**：8 個新程式、**56 claim / 0 失敗**、三軌 **23/23**（C 軌只寫獨立閉式，不呼叫
`theorems7`）、6 條定理全數進入規範形式引擎、測試 **385 全綠**，
既有 `run_dsl3/4/5/6` 結果**一字未改**。
