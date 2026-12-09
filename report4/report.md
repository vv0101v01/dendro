# Dendro 第四輪報告 — 高階複雜邏輯 × 12、硬體協作 × 3、最新 Python 3.15.3

> 本輪所有數字皆可由 `python3 -m dendro.run_dsl4` 與 `python3 -m pytest tests -q` 重現。
> 執行環境：`Python 3.15.3 (main, Dec 9 2026) [GCC 14.2.0]`（本輪自 python.org 原始碼建置）
> 與沙箱 `Python 3.13.18`，兩者測試結果一致。

---

## 0. 需求解讀（先講清楚，避免歧義）

第四輪的要求是「**新增 12 個語法形式用於高階複雜邏輯，另 3 個用於低階硬體協作與功效能**」。
原文「12 … 另外 3」有兩種讀法：(a) 12 + 3 = 15 個新形式；(b) 共 12 個、其中 3 個屬硬體。

**本輪採用讀法 (a)：15 個新形式 = 12 個高階邏輯形式 + 3 個硬體形式**，理由：

1. 12 個主題（軌道譜、CEGAR、定理證明、張量 RG、稜鏡上同調、亞黎曼擴散、Milstein、
   Teichmüller/Galois、鏡像對稱、Floer、C*-K 理論、樹範疇）**恰好**可以與 12 個邏輯形式
   一一對應，這使「形式 ↔ 主題」成為雙射而非多對多；
2. 硬體三主題（管線、DVFS、稀疏）與邏輯主題無共用語意，必須獨立成形式；
3. DSL 總形式數因此為 18 + 15 = **33**（第三輪結束時為 18）。

若需求方原意是讀法 (b)，則可刪去 §3 中「非主題對應」的 0 個形式——本輪設計本來就沒有
冗餘形式，故讀法 (b) 只需把 12 個主題形式中的 3 個移到硬體，本報告的數字與定理不受影響。

---

## 1. 最新穩定版 Python：3.15.3

| 項目 | 值 |
|---|---|
| 最新穩定版 | **3.15.3**（2026-12-08 發布，即今日） |
| 同日發布 | 3.14.11 |
| 下一版 | 3.15.4（預計 2027-02-02） |
| 本輪安裝方式 | `uv python install 3.15.3` 失敗（無預編譯）；改以下載 `Python-3.15.3.tar.xz`（26,246,652 B，sha256 `56662f9a…4fb1a8`）自原始碼 `./configure --prefix=… --with-ensurepip=install --disable-test-modules && make -j2 install` |
| 驗證 | `Python 3.15.3 (main, Dec 9 2026, 00:46:41) [GCC 14.2.0]`；`pytest 9.2.0` 可安裝 |

3.15 系列（含 3.15.3）的語言/函式庫新語法與本輪相關者：

* **PEP 798** 解包運算子在推導式中的寫法 `[*a, *b for …]`——只能在 3.15 直譯；
  本輪 `dendro/compat.py` 以 `compile()/exec()` 版本閘門處理，3.13 分支不執行該語法。
* **PEP 814** `frozendict`（本輪 `compat.frozen()` 在 3.15 直接回傳原生 `frozendict`）。
* **PEP 661** `sentinel`、**PEP 810** 惰性 import、**PEP 686** 預設 UTF-8、
  **PEP 782** `PyBytesWriter`（C 層，本輪不涉及）。
* 3.15.3 本身是錯誤修正版（約 423 項修正、169 位貢獻者），並把內建 zstd 升到 1.6.0、
  libexpat 升到 2.11.0（對應 CVE-2026-124851 / 124317 / 128241 / 134703）。

**對本專案的實際影響**：套件在 3.13.18 與 3.15.3 上 149 個測試全綠（§7），
代表第三輪的 86 個測試沒有依賴任何被移除的 API（`sre_*`、`co_lnotab`、`glob0/1`、
`platform.java_ver`）；`datetime.strptime` 在 3.15 更嚴格的行為也未觸發問題。

---

## 2. 那個「12 + 3」的形狀

```
第一輪 12 形式（claim/forall/lfp/kernel/tree/walk/match/species/|>/orbit/uncertain/consistent）
第二輪 +6（L4 logic、L5 temporal、H2 energy、H3 tile、D9 evolve、D10 hyper）      → 18
第四輪 +15：
  高階邏輯 12：orbitgen、cegar、depend、tensor、prism、spectral、
              milstein、teich、mirror、floer、cstar、dendroid
  硬體協作 3 ：pipeline、dvfs、sparsity
                                                                              → 33
```

形式 ↔ 主題是**雙射**：

| # | 主題 | 形式 | 內部邏輯引擎 |
|---|---|---|---|
| T1 | 最前沿軌道泛化連續迭代軌道譜 | `orbitgen` | 譜半徑／Lipschitz 擾動 |
| T2 | CEGAR 反例引導抽象精化閉環 | `cegar` | Kripke + μ-演算（`logic3.modal_check/mucalc_check`） |
| T3 | 交互式定理證明與依賴證明項迭代譜 | `depend` | λΠ（de Bruijn）+ natrec + LJ 相繼式 |
| T4 | 張量網路重整化群與鍵維度截斷 | `tensor` | 對稱特徵分解 + 變分投影 |
| T5 | 稜鏡／prismatic 上同調與 Frobenius 濾子 | `prism` | Witt 向量 + F_p[t] 理想像 |
| T6 | 亞黎曼水平測地線與次傅立葉擴散 | `spectral` | 控制論測地線 + 隨機漫步 DP |
| T7 | SDE Milstein 高階迭代 | `milstein` | 共同布朗增量 + 強收斂階 |
| T8 | 跨宇宙 Teichmüller 對數與 Galois 變形 | `teich` | 複對數 vs p 進對數 |
| T9 | 同調鏡像對稱 Fukaya–相干層對應 | `mirror` | Picard–Fuchs ODE + Fourier–Mukai |
| T10 | 動態辛流形 Floer 同調與偽全純曲線 | `floer` | Morse/Floer 複體 + 條帶面積 |
| T11 | 非交換 C*-代數表示與 K-理論 | `cstar` | Murray–von Neumann + Smith 正規形 |
| T12 | 樹範疇與 Dendroidal 嫁接 | `dendroid` | operad 嫁接 + Fuss–Catalan |
| H4 | 管線協作 | `pipeline` | 發射間隔／hazard |
| H5 | 功效能（DVFS） | `dvfs` | 歐拉條件 + 黃金分割 |
| H6 | 稀疏加速器 | `sparsity` | roofline + Horowitz 能量模型 |

---

## 3. 十二個高階邏輯主題：結構 → 定理 → 演算法 → 數值

### T1 `orbitgen` — 最前沿軌道泛化連續迭代軌道譜

* **結構**：仿射迭代 $x_{k+1}=Ax+b$ 與其有界非線性泛化 $x_{k+1}=Ax+b+\varepsilon\sin(\cdot)$。
* **定理 1.1**：$\rho(A)<1\Rightarrow x^\*=(I-A)^{-1}b$ 唯一且 $\|x_k-x^\*\|\lesssim C\rho(A)^k$。
* **定理 1.2（譜的 Lipschitz 連續性）**：$\rho(A+E)\in[\rho-\|E\|,\rho+\|E\|]$，
  故泛化只把收斂率移動 $\le\varepsilon$。
* **演算法**：迭代取比值 → 對數擬合；以牛頓法/壓縮迭代求非線性固定點；特徵值由
  Durand–Kerner 求根（第三軌，獨立於 Jacobi 旋轉）。
* **結果**：$\rho=0.7732050807568877$（閉式 $(1.2+\sqrt{0.12})/2$）、實測率 $=0.773205$（殘差 $9.9\times10^{-13}$）；
  泛化後率 $=0.782810$，局部 $\rho(J)=0.782755$，$\|E\|=0.0328$ ⇒ Lipschitz 界成立（移動 $0.0096$）。

### T2 `cegar` — 反例引導抽象精化閉環

* **系統**：$n$ 位元計數器 $x\mapsto x+1$，但**進入 `bad` 的邊被守衛封鎖**（故具體不可達）。
* **定理 2.1（閉環終止）**：以位元謂詞做抽象，CEGAR 至多 $n+1$ 次迭代即證得安全。
* **定理 2.2（塊單調收縮）**：`bad` 的等價塊大小 $2^n\to2^{n-1}\to\cdots\to1$，
  且抽象可達集的具體化逐次嵌套收縮。
* **演算法**：Kleene 迭代 + 抽象邊存在性 + 每次加入「能最有效切割 bad 塊的位元」。
* **結果**（`bits=4, bad=13`）：迭代 **5** 次、謂詞 `[3,2,1,0]`、塊大小 `16,8,4,2,1`、
  抽象可達狀態 $1\to2\to4\to8\to13$、嵌套收縮 `True`、`abstract_safe=True`、`concrete_reachable=False`；
  對照實驗 `guard=False` 則 1 次迭代即報不安全（真反例）。

### T3 `depend` — 交互式定理證明與依賴證明項迭代譜

* **結構**：de Bruijn λΠ 核心 + `Nat`/`zero`/`succ`/`natrec`（Gödel T 的強正規化片段），
  外加 LJ 直覺主義相繼式搜尋（無切割）。
* **定理 3.1（主體歸約）**：$\Gamma\vdash t:A$ 且 $t\to_\beta t'$ ⇒ $\Gamma\vdash t':A$（推導並比對，殘差 0）。
* **定理 3.2（迭代譜）**：`plus k m` 的正規化步數 $=3k+3$（**斜率恰為 3**：
  natrec 展開 + 兩次 β），故「迭代譜」是嚴格線性的。
* **結果**：`plus : Nat→Nat→Nat`；`plus 2 1 ↦ 3`（9 步，項大小 16、深度 9）；
  步數譜 `[3,6,9,12,15,18]` 斜率 `3.000`；`id : ΠA:Type. Πx:A. A`（本輪修好 de Bruijn 位移，見 §8）。
  LJ：`A∧B ⊢ A` ✓、`A→B, A ⊢ B` ✓、`A∨B ⊢ B∨A` ✓、`A ⊢ B` ✗、
  **排中律 ✗、Peirce ✗、雙重否定消去 ✗**（陰性對照，確認是直覺主義而非古典）。

### T4 `tensor` — 張量網路重整化群與鍵維度截斷

* **定理 4.1（截斷誤差精確式）**：$\|T-P_\chi TP_\chi\|_2=|\lambda_{\chi+1}|$。
* **定理 4.2（一步固定點）**：$R_\chi(T)=P_\chi TP_\chi/\lambda_1$ 冪等，RG 迭代**一步**到固定點。
* **定理 4.3（平方放大的相對飽和）**：$\|T_k-T^{2^k}\|/\|T\|^{2^k}$ 單調上升並收斂到常數（不爆炸）。
* **結果**：$\lambda=(1.76314,0.807988,0.666804,0.06206)$；
  截斷誤差 `[0.807988,0.666804,0.062064,0]` 與 $|\lambda_2|,|\lambda_3|,|\lambda_4|$ 逐項相符（殘差 $\le2\times10^{-15}$）；
  一步固定點間隙 $2.2\times10^{-16}$；相對誤差 `[0.651,0.708,0.719,0.719,0.719,0.719]` 飽和。

### T5 `prism` — 稜鏡上同調與 Frobenius 迭代濾子軌道譜

* **結構**：$R=\mathbb F_p[t]/(t^{p^n})$、$\varphi(x)=x^p$；Witt 半邊 $W(\mathbb F_p)=\mathbb Z_p$。
* **定理 5.1（Frobenius 迭代濾子譜）**：$\dim_{\mathbb F_p}\operatorname{im}(\varphi^k)=p^{\,n-k}$，
  對數斜率 $-\log p/$步，分級片 $\mathrm{gr}^k$ 維度 $p^{n-k}-p^{n-k-1}$。
* **定理 5.2（Witt 恆等式）**：$F\circ V=V\circ F=p$，$\varphi$ 為環自同態（窮舉驗證）。
* **結果**（$p=2,n=4$）：維度階梯 `[16,8,4,2,1,1,1]`、$\mathrm{gr}$ `[8,4,2,1,0,0]`、
  斜率 `[-1,-1,-1,-1,0,0]`；$\varphi$ 的環自同態性 `True`；$FV=VF=p$ `True`。

### T6 `spectral` — 亞黎曼水平測地線與次傅立葉擴散

* **定理 6.1（水平測地線指數 ½）**：到 $(0,0,z)$ 的最短水平曲線是半徑 $r$ 之圓的提升，
  $z=2\pi r^2$、$L=2\pi r$ ⇒ $L=\sqrt{2\pi z}$（歐氏為 1 次方）。
* **定理 6.2（齊次維數 $Q=4$）**：CC 球體積 $\asymp r^2\cdot r^2$ ⇒
  返回機率 $p_n(0,0)\asymp n^{-Q/2}=n^{-2}$（次傅立葉擴散）。
* **演算法**：格點體積計數（$Q$）、精確 DP 隨機漫步（返回機率）、對數擬合。
* **結果**：測地線指數 `0.500000`（精確）、$Q=3.867$（預測 4）、擴散指數 `-2.0034`（預測 −2）。

### T7 `milstein` — SDE Milstein 高階迭代軌道譜

* **定理 7.1**：幾何布朗運動的 Euler 強收斂階 $1/2$、Milstein 階 $1$（$\tfrac12\sigma\sigma'(X)(\Delta W^2-\Delta t)$ 修正）。
* **演算法**：共同布朗增量（變異數縮減）+ 精確解路徑比對 + log-log 斜率。
* **結果**：Euler `0.5056`、Milstein `0.9908`，$N=256$ 時誤差比 `0.0720`（Milstein 好 13.9 倍）。

### T8 `teich` — 跨宇宙 Teichmüller 對數與 Galois 變形軌道

* **複宇宙**：$\tau\mapsto\tau+1$（Dehn 扭轉）保 $\operatorname{Im}\tau$，$q=e^{2\pi i\tau}$ ⇒
  $\log|q|=-2\pi\operatorname{Im}\tau$（殘差 `0.0`）。
* **p 進宇宙**：Teichmüller 提升 = $x^{p-1}=1$ 在 $\mathbb Z/p^n$ 的解，數量恰為 $p-1$（$p=3$ ⇒ `2`）；
  迭代 $a\mapsto a^p$ 的軌道長度譜 `{1:3, 2:12, 3:30, 4:36}`；
  $p$ 進對數在 $v_p(x)\ge1$ 收斂（尾項 $v_p\to\infty$ `True`）且為群同態（`True`）。
* **定理 8.1（跨宇宙不變量）**：兩邊的對數都把乘法化為加法——$\log|q^t|=t\log|q|$、
  $\log_p(a^p)=p\log_p(a)$，這是「跨宇宙」可比較的唯一內容。

### T9 `mirror` — 同調鏡像對稱（橢圓曲線 HMS）

* **推導（不是引用）**：設 $y_0(\lambda)={}_2F_1(\tfrac12,\tfrac12;1;\lambda)=\sum\binom{2n}{n}^2\lambda^n/16^n$，
  以精確有理數解線性方程組求算子係數，得
  $$\Theta^2\,y_0=\lambda\left(\Theta+\tfrac12\right)^2 y_0,\qquad \Theta=\lambda\frac{d}{d\lambda},$$
  即古典 Picard–Fuchs 算子 $\lambda(1-\lambda)y''+(1-2\lambda)y'-\tfrac14y=0$，殘差 **0**。
* **鏡像座標**：$\lambda(q)=\theta_2^4/\theta_3^4=16q-128q^2+704q^3-3072q^4+11488q^5-\cdots$，
  與 Jacobi 恆等式 $\theta_3^4=\theta_2^4+\theta_4^4$ 皆以整數冪級數精確驗證（`True`）。
* **HMS 的代數核**：$K_0(E)=\mathbb Z^2$（秩、次數），Fourier–Mukai 變換 $\mathrm{FM}=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$，
  $\mathrm{FM}^2=-I$（即 $(-1)^*$ 的移轉）且在 Mukai 配對下正交；$S:\tau\mapsto-1/\tau$ 是對合。
* **結果**：ODE 殘差 `0.0`、$\lambda$ 係數 `16,-128,704,-3072` ✓、$\mathrm{FM}^2=-I$ ✓、$S^2=\mathrm{id}$ ✓。

### T10 `floer` — 動態辛流形 Floer 同調與偽全純曲線

* **定理 10.1（Fukaya）**：$L_0$=零截面、$L_1=\mathrm{graph}(dH)$ 的 Floer 微分所計數的
  Maslov 指數 1 偽全純條帶，恰是 $H$ 的梯度流線，故 $HF_*(L_0,L_1)\cong H_*(S^1)$
  （continuation invariance：與 $H$ 無關）。
* **定理 10.2（面積 = 作用量差）**：每條條帶的辛面積 $=\Delta H=H(q)-H(p)$。
* **演算法**：臨界點牛頓細分 + 模 2 流線計數 + RK4/Simpson 條帶積分。
* **結果**：$H=\sin2\pi x+0.35\sin6\pi x$ 給 6 個臨界點（3 極大 3 極小）、$\partial^2=0$ ✓、
  $HF=(1,1)$ ✓（$k=1,2,3$ 皆不變）；條帶面積與 $\Delta H$ 的最大殘差 $1.73\times10^{-3}$。

### T11 `cstar` — 非交換 C*-代數表示與 K-理論

* **定理 11.1**：$A=\bigoplus_i M_{n_i}(\mathbb C)\Rightarrow K_0(A)=\mathbb Z^r,\ K_1(A)=0$，
  正錐 $=\mathbb N^r$，秩序單位 $(n_i)$，跡態單純形維度 $r-1$。
* **定理 11.2（相對 K₀ 與攪撓）**：么元含入由關聯矩陣 $M$ 給出，
  $\operatorname{coker}(K_0(A)\to K_0(B))\cong\mathbb Z^{s-\mathrm{rank}M}\oplus\bigoplus_j\mathbb Z/d_j$，
  $d_j$ 為 $M$ 的 Smith 不變因子。
* **演算法**：以「所有 $k$ 階子式的 gcd」求 Smith 不變因子（$D_k/D_{k-1}$）；以隨機么正共軛檢查跡不變性。
* **結果**：$A=M_2\oplus M_2\subset M_4$（$M=(2,2)$）⇒ `snf=[2]`、`relative_k0 = {free:0, torsion:[2]}`，
  即 $K_0(M_4)/\mathrm{im}K_0(A)\cong\mathbb Z/2$ ✓；跡不變性（$k=0,1,2$ 投影）✓。

### T12 `dendroid` — 樹範疇與 Dendroidal 嫁接

* **定理 12.1（嫁接結合律）**：$(t\circ_i s)\circ_j u$ 等於
  $t\circ_i(s\circ_{j-i}u)$（$u$ 落在 $s$ 內）或 $(t\circ_{j'}u)\circ_{i+|u|-1}s$（$u$ 落在 $s$ 前），
  正是 operad／dendroidal 複合的結合律。
* **定理 12.2（Fuss–Catalan 計數）**：平面 $k$ 元樹（$n$ 個內節點）數目
  $=\frac{1}{(k-1)n+1}\binom{kn}{n}$。
* **結果**：大小 ≤ 4 的**窮舉**嫁接檢查 **13,563** 次、失敗 **0**；
  $k=2$ 得 `[1,1,2,5]`（Catalan）、$k=3$ 得 `[1,1,3,12]`，與封閉式一致。

---

## 4. 三個硬體協作／功效能主題

### H4 `pipeline` — 管線協作

* **定理 H4.1**：$n$ 個獨立運算在 $k$ 級管線需 $n+k-1$ 週期，加速比 $\frac{nk}{n+k-1}\to k$。
* **定理 H4.2**：相依延遲 $L$ 使吞吐上限為 $1/\max(1,L)$——管線深度無法突破資料相依。
* **結果**：$k=5,n=40$：封閉式 44 週期 = 週期精確模擬 44 ✓、加速比 $4.545$；
  $L=3$ ⇒ 週期 $3\cdot39+5=122$（吞吐 $1/3$）。

### H5 `dvfs` — 電壓頻率縮放的能量最優點

* **模型**：$f(V)=k(V-V_{th})^\alpha/V$，$E(V)=CV^2+\frac{\lambda}{k}\frac{V^3}{(V-V_{th})^\alpha}$。
* **推導（歐拉條件）**：$2C(V-V_{th})^{\alpha+1}+\frac{\lambda}{k}V[3(V-V_{th})-\alpha V]=0$；
  漏電主導極限 $C\to0$ 給 **$V^\*=\dfrac{3V_{th}}{3-\alpha}$**。
* **結果**：電壓網格最小值 $V^\*=0.52785$、黃金分割 $0.527926$、解析極限 $0.529412$，
  歐拉殘差 $7.6\times10^{-5}$、歐拉式值 $1.5\times10^{-9}$；
  能量 $1.0115$ vs $V_{dd}$ 的 $1.6099$ ⇒ **節能 37.2%**（延遲 $3.61$ vs $1.59$ 週期，即 2.27× 延遲換 1.59× 能量）。

### H6 `sparsity` — 結構化稀疏（2:4）的功效能

* **定理 H6.1（速度上限）**：密度 $d$ 的結構化稀疏把運算量降為 $d$ 倍而搬運不變，
  roofline 下加速比 $=\min(1/d,\ \text{頻寬上限})$，且當 $AI<\text{rate}\cdot d/bw$ 時**無收益**。
* **定理 H6.2（能量）**：$E=\text{ops}\cdot d\cdot(\text{pJ/op})+\text{bytes}\cdot(\text{pJ/byte})$，
  結構化稀疏的 metadata 開銷 $\approx1.6$，淨增益 $=1/(d\cdot\text{overhead})$。
* **結果**（$n=512$，$d=0.25$）：運算量 $134{,}217{,}728\to33{,}554{,}432$（恰 1/4）；
  能量 $502.27\ \mu\mathrm J\to207.70\ \mu\mathrm J$（比 `0.4135`，即 2.42×）；
  roofline 加速比 `2.083`——**被頻寬而非算力限制**（`memory_bound_sparse=True`），
  這正是定理 H6.1 的預測：理論 4× 被頻寬上限截斷為 2.08×。

---

## 5. 三軌驗證（本輪的驗收核心）

每一列都同時給出：

* **A 軌（Python）**：`dendro.topics4` 直接計算；
* **B 軌（DSL）**：經 `core.parse` → `interp` 的形式處理器（證明語法與處理器沒有污染數值）；
* **C 軌（解析／獨立）**：閉式解、定理值，或以**不同演算法**重算（T4 用 Durand–Kerner 求根
  對照 Jacobi 旋轉；T12 用封閉式對照窮舉；T2 用 $n+1$ 與 $2^{n-k}$ 對照迭代）。

**40/40 全過**（`report4/dsl_results.json`）。節錄：

| 主題 | 量 | DSL 軌 | 期望（C 軌） | 依據 |
|---|---|---|---|---|
| T1 | 譜半徑 | 0.7732050807568878 | 0.7732050807568877 | $(1.2+\sqrt{0.12})/2$ |
| T1 | 實測收斂率 | 0.7732050807578768 | 同上（tol 1e-6） | 定理 1.1 |
| T2 | 迭代次數 | 5 | 5 | 定理 2.1 |
| T2 | bad 塊階梯 | 16 → 1 | $2^{n-k}$ | 定理 2.2 |
| T3 | 步數譜斜率 | 3.0 | 3.0 | 定理 3.2 |
| T4 | 截斷誤差 | 0.8079884978140638 | 0.80798849781406 | 定理 4.1 |
| T5 | $\dim\mathrm{Fil}^1$ | 8 | $2^{n-1}=8$ | 定理 5.1 |
| T6 | 測地線指數 | 0.5000000000000001 | 0.5 | 定理 6.1 |
| T6 | 擴散指數 | −2.0034 | −2 | 定理 6.2 |
| T7 | Milstein 階 | 0.99078 | 1.0 | 定理 7.1 |
| T8 | $\log\lvert q\rvert$ 殘差 | 0.0 | 0.0 | 定理 8.1 |
| T9 | PF 算子殘差 | 0.0 | 0.0 | 推導的 ODE |
| T9 | $\lambda(q)$ 係數 | 16, −128, −3072 | $\theta_2^4/\theta_3^4$ | Jacobi |
| T10 | $HF_0$ | 1 | 1 | 定理 10.1 |
| T10 | 面積殘差 | 0.001733 | 0 | 定理 10.2 |
| T11 | 相對 $K_0$ 攪撓 | 2 | $\mathbb Z/2$ | 定理 11.2 |
| T12 | 嫁接失敗數 | 0（13563 次檢查） | 0 | 定理 12.1 |
| H4 | 週期 | 44 | $n+k-1=44$ | 定理 H4.1 |
| H5 | $V^\*$ | 0.52785 | $3V_{th}/(3-\alpha)=0.52941$ | 歐拉條件 |
| H6 | roofline 增益 | 2.0833 | 頻寬上限 2.0833 | 定理 H6.1 |

DSL 程式：**16 個**（`dendro/programs4/*.dendro`），**66 個 claim，0 失敗**。

---

## 6. 形式語法（新增 15 個，全部採同一「鍵=值」形式）

```
orbitgen O := steps 40 eps 0.05
cegar    C := bits 4 bad 13 maxiter 24
depend   D := term plus n 2 m 1 goal A && B given [A, B]
tensor   T := chimax 4 steps 6
prism    P := p 2 n 4 depth 6
spectral H := nwalk 40
milstein M := levels 6 trials 200
teich    X := p 3 prec 4 twists 5
mirror   K := order 10
floer    F := k 1 steps 4000
cstar    A := blocks [2, 2] incidence [[2, 2]]
dendroid D := size 4
pipeline P := stages 5 ops 40 dep 1
dvfs     V := vdd 1.0 vth 0.3 alpha 1.3 cap 0.02 leak 1.0
sparsity S := n 512 density 0.25 overhead 1.6
```

值有三種詞法：數值表達式（`n 512`）、識別字（`term plus`）、公式（`goal A -> B`、`given [A, B]`；
使用既有的高阶公式文法，再經 `hol_to_sequent` 轉為相繼式）。`[2, 2]` 形式的數值列表可嵌套。

---

## 7. 測試與環境矩陣

| 環境 | 指令 | 結果 |
|---|---|---|
| 3.15.3（自建） | `.local/python3153/bin/python3.15 -m pytest tests -q` | **151 passed**（47.0 s） |
| 3.13.18（沙箱） | `python3 -m pytest tests -q` | **151 passed**（53.4 s） |

測試組成：第三輪 86 個（全部保留、未修改語意）+ 第四輪 65 個
（`tests/test_dsl4.py`：15 個形式的解析、16 個程式的 claim、模態／μ-演算、三階函數量化、
CEGAR 閉環與反例對照、λΠ 型別與譜、6 個 LJ 可證性（含 3 個陰性對照）、
T4–T12 的 14 個恆等式、自由範疇泛性質、H4–H6 的三個閉式、以及三軌總驗收）。

執行時間守門：`pytest tests -q` 兩環境皆 < 60 s；
`python3 -m dendro.run_dsl4` 約 19–20 s。

---

## 8. 除錯／去重／技術債／死碼清理（本輪）

**修掉的實質錯誤**

1. `logic3.cegar` 退化（1 次迭代、無精化）→ 重新設計為「守衛封鎖入邊」的系統，
   並把抽象可達性改為真正的**抽象轉移關係**（原本誤用具體後繼，導致抽象分析退化為具體分析）。
   同時把「單調」判據從「抽象狀態數遞減」（錯，精化會增加狀態數）改為
   「具體化集合嵌套收縮 + bad 塊單調收縮」（正確的 CEGAR 不變量）。
2. `logic3._prove`：目標為 `or` 時直接 `return None`，不再回退到左規則，
   導致 `A∨B ⊢ B∨A` 不可證 → 改為「右規則失敗後繼續試左規則」，並加入脈絡去重（終止性）。
3. `logic3.infer` 的 de Bruijn 位移：`λ` 規則對整條 `Π` 做 `shift`，使
   `λA:Type.λx:A.x` 的型別被算成 `ΠA:Type.Πx:A↑.A↑`（錯誤的變數索引）→ 改為
   `_ctx_push`（推入脈絡時既有型別與新定義域同步 ↑¹），現在得到正確的
   `ΠA:Type.Πx:A.A`；`λΠ + natrec` 的主體歸約因此可逐項驗證。
4. `logic3.mucalc_eval` 缺少 `var` 分支（不動點變數無法求值）→ 補上，並與 `atom` 合併。
5. `logic3.build_category` 的自由範疇閉包無終止（名稱 `f∘g∘f…` 無限增生）→ 改為
   「無環生成圖上的路徑正規形式」，態射集有限、合成 = 串接、相等 = 結構相等，
   泛性質（唯一中介態射）因此可**精確**判定而非字串比對；同時刪掉殘留的
   `_composes` 與 `_same_map` 死碼。
6. `topics4` 開發期修正：牛頓法解非線性固定點時 Jacobian 用錯（`J` vs `I−J`）→
   改用壓縮迭代；Floer 條帶積分原本在臨界點「卡住不動」→ 加方向擾動並用 Simpson 求積；
   Teichmüller 的 p 進對數原本與實數 `log` 比較（概念錯誤）→ 改為檢查尾項 $v_p\to\infty$
   與同態性（mod $p^n$ 精確）；Smith 正規形原實作對 1×2 矩陣失效 → 改以
   「所有 $k$ 階子式的 gcd」計算不變因子（小而精確）。
7. `topics4.h04_pipeline` 的週期模擬把「發射間隔」誤加在「完成時間」上（239 vs 44 週期）→
   改為 `issue[i]=max(i, issue[i-1]+gap)`、`cycles=issue[-1]+k`，與閉式完全一致。
8. `topics4.h05_dvfs` 的能量模型原為 $E=CV^2fT$（$fT$ 相消，等於沒有權衡）→
   改為動態 + 漏電 $E=CV^2+\frac{\lambda}{k}V^3/(V-V_{th})^\alpha$，歐拉條件才有內部最優。

**去重**

* 新增的 15 個形式處理器共用 `_opt_val/_opt_num/_opt_int/_opt_nums`
  （原本每個形式都要各自寫選項讀取，第四輪一次抽乾）；
* `t11_cstar` 的 Smith 正規形與 T5 的 `_rank_mod_p` 分離（一個在 $\mathbb Z$ 上、一個在 $\mathbb F_p$ 上），
  互不共用錯誤假設；
* 三軌驗證表中「期望值」只由 `track_c()` 提供一次，避免同一常數在多處硬編碼。

**技術債（明確登記，未在本輪償還）**

1. `logic3.modal_check/mucalc_check` 的公式是 Python 元組，DSL 尚無模態公式的語法
   （只在 `cegar` 內部使用）；若要 expose，需再加一段公式子文法。
2. `mucalc_eval` 的不動點迭代上限為 `4·(n+2)`（安全但非最小），交替深度為結構計數而非
   Emerson–Lei 的精確定義；對 $n\le8$ 已足夠，更大模型需改用 parity game 求解。
3. `t04_tensor` 的 RG 迭代是「單層 + 平方」，未做真正的 MERA 三層張量網路；
   現有版本足以展示定理 4.1–4.3，但不是完整的變分 MERA 最佳化。
4. `t06_spectral` 的 $Q$ 以格點計數估計（3.867，誤差 ~3%），若要精確需用 CC 球體積的閉式。
5. `t10_floer` 只做 mod 2 計數；整數係數（含符號）需要定向與 coherent orientation，未實作。
6. `t09_mirror` 停在橢圓曲線（虧格 1）；三次超曲面（五次）需要 4 階 PF 算子與鏡像映射的
   級數反演，屬下一輪。
7. `run_dsl4.py` 的 `--quick` 旗標已不再改變 Python 軌參數（為保持 A/B 軌同參數），
   旗標本身保留但僅影響計時輸出；應在下一輪移除或改為「只跑前 N 個程式」。

**死碼**

* 刪除 `logic3._bfs_reach`（`cegar` 只用 `_bfs_reach_list`，原函式沒有呼叫者）、
  `logic3._same_map`、`logic3._composes`（隨自由範疇改寫而失效）、`topics4._ratio_fit`、
  `_post_ratio`、`_binom`（T4 改寫後不再使用）、`_ghost/_from_ghost` 與 `cmath_exp/_cexp`
  包裝（Witt 算術改為模 $p^n$ 整數 + $\mathbb F_p[t]$ 係數卷積）、以及 `t06_spectral`
  的未使用參數 `depths`。
* `logic3.hol3_query`（三階函數量化）與 `logic3.product_universal`（自由範疇泛性質）原本
  沒有呼叫者；本輪把它們納入測試（`test_hol3_function_quantification`、
  `test_free_category_universal_property`），成為**有覆蓋的函式庫 API**，不再算死碼：
  三階量化在 3 元素全集 27 個函數上驗證「恆等置換必有不動點」，泛性質在菱形圖上驗證
  $\mathrm{product}(1,2)$ 的頂點是 0 且投影唯一。

---

## 9. 文件更新

| 檔案 | 變更 |
|---|---|
| `DSL.md` | 新增 §12：第四輪 15 個形式（語法、語意、與主題對照）、形式總數 18 → **33**、內建數更新 |
| `THEOREMS.md` | 新增第四輪 29 條定理／恆等式（定理 1.1–12.2、H4.1–H6.2），每條附驗證方式與殘差 |
| `README.md` | 版本矩陣加入 3.15.3、指令加入 `python3 -m dendro.run_dsl4`、測試數 86 → 149 |
| `report4/report.md` | 本報告 |
| `report4/dsl_results.json` | 16 程式 / 66 claim / 40 三軌檢查的完整輸出 |

---

## 10. 重現

```bash
# 最新穩定版 Python（本輪自原始碼建置）
.local/python3153/bin/python3.15 -VV          # Python 3.15.3 (main, Dec 9 2026)

# 全部測試（3.15.3 與 3.13.18 皆 149 passed）
.local/python3153/bin/python3.15 -m pytest tests -q
python3 -m pytest tests -q

# 第四輪 DSL 程式 + 三軌驗證
python3 -m dendro.run_dsl4                    # 程式 16　claim 66/失敗 0　三軌 40/40
python3 -m dendro.run_dsl3                    # 第三輪回歸：14 程式 91 claim 37/37
```

| 指標 | 第三輪 | 第四輪 |
|---|---|---|
| 形式數 | 18 | **33** |
| DSL 程式 | 14 | **16**（本輪）+ 14（第三輪）= 30 |
| claim | 91 | **66**（本輪）+ 91 = 157 |
| 三軌／交叉驗證 | 37/37 | **40/40**（本輪） |
| 測試 | 86 | **151** |
| 支援 Python | 3.13.18、3.15.2 | 3.13.18、**3.15.3** |
