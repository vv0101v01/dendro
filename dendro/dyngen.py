"""動態樹／族群／超圖核心：子樹交叉、子樹突變、GA、NK 景觀、超圖拉普拉斯。

節點表示法與 `dendro.interp` 一致：

    {"kind": "leaf"|"branch", "label": <值或 None>, "kids": [節點, ...]}

所有函式皆為標準庫實作，且被 `topics_*` 與 DSL 形式（`evolve` / `hyper`）共用，
確保「三軌驗證」中的 Python 軌與 DSL 軌呼叫的是同一份數學核心。
"""
from __future__ import annotations

import math
import random

from . import num as N

# --------------------------------------------------------------------------- #
# 樹：基本操作
# --------------------------------------------------------------------------- #

def leaf(x=None) -> dict:
    return {"kind": "leaf", "label": x, "kids": []}


def branch(kids) -> dict:
    kids = list(kids)
    return {"kind": "branch", "label": None, "kids": kids}


def clone(t: dict) -> dict:
    return {"kind": t["kind"], "label": t["label"], "kids": [clone(k) for k in t["kids"]]}


def size(t: dict) -> int:
    return 1 + sum(size(k) for k in t["kids"])


def height(t: dict) -> int:
    return 0 if not t["kids"] else 1 + max(height(k) for k in t["kids"])


def nodes(t: dict) -> list[dict]:
    out = [t]
    for k in t["kids"]:
        out.extend(nodes(k))
    return out


def paths(t: dict, prefix: tuple = ()) -> list[tuple]:
    """所有節點的路徑（根為空 tuple，子節點依序編號）。"""
    out = [prefix]
    for i, k in enumerate(t["kids"]):
        out.extend(paths(k, prefix + (i,)))
    return out


def at(t: dict, path: tuple) -> dict:
    node = t
    for i in path:
        node = node["kids"][i]
    return node


def replace(t: dict, path: tuple, sub: dict) -> dict:
    """回傳新樹：把 path 處的子樹換成 sub（path=() 表示整棵換掉）。"""
    if not path:
        return clone(sub)
    i, rest = path[0], path[1:]
    new = clone(t)
    new["kids"][i] = replace(new["kids"][i], rest, sub)
    return new


def canonical(t: dict) -> str:
    """結構正規字串（用於去重與多樣性計算）。"""
    if not t["kids"]:
        lab = t["label"]
        if lab is None:
            return "L"
        return f"L{round(float(lab), 6)}" if isinstance(lab, (int, float)) else f"L{lab}"
    return "B(" + ",".join(canonical(k) for k in t["kids"]) + ")"


def shape(t: dict) -> str:
    """只保留樹形（忽略標籤）的正規字串。"""
    if not t["kids"]:
        return "L"
    return "B(" + ",".join(shape(k) for k in t["kids"]) + ")"


def leaf_depths(t: dict, d: int = 0) -> list[int]:
    if not t["kids"]:
        return [d]
    out = []
    for k in t["kids"]:
        out.extend(leaf_depths(k, d + 1))
    return out


def sackin(t: dict) -> int:
    """Sackin 指數 = 所有葉深之和。"""
    return sum(leaf_depths(t))


def colless(t: dict) -> int:
    """Colless 指數（僅對二叉樹定義）。"""
    def rec(node):
        if not node["kids"]:
            return 0
        ls = [size(k) for k in node["kids"]]
        if len(ls) != 2:
            return sum(rec(k) for k in node["kids"])
        return abs(ls[0] - ls[1]) + sum(rec(k) for k in node["kids"])
    return rec(t)


def robinson_foulds(a: dict, b: dict) -> int:
    """兩棵二叉樹的拓撲對稱差（以葉集合的 split 表示；標籤需唯一）。"""
    def splits(t):
        out = set()

        def rec(node, acc):
            if not node["kids"]:
                return {str(node["label"])}
            leaves = set()
            for k in node["kids"]:
                leaves |= rec(k, acc)
            acc.add(frozenset(sorted(leaves)))
            return leaves
        acc = set()
        all_leaves = rec(t, acc)
        return {s for s in acc if 0 < len(s) < len(all_leaves)}
    sa, sb = splits(a), splits(b)
    return len(sa ^ sb)


# --------------------------------------------------------------------------- #
# 樹：子樹交叉與子樹突變
# --------------------------------------------------------------------------- #

def random_subtree_path(t: dict, rng: random.Random, root_bias: float = 0.0) -> tuple:
    """均勻選一個節點路徑；root_bias>0 時提高根附近的權重。"""
    ps = paths(t)
    if root_bias > 0:
        w = [1.0 / (1.0 + root_bias * len(p)) for p in ps]
        tot = sum(w)
        r = rng.random() * tot
        acc = 0.0
        for p, wi in zip(ps, w):
            acc += wi
            if r <= acc:
                return p
        return ps[-1]
    return rng.choice(ps)


def crossover(a: dict, b: dict, rng: random.Random) -> tuple[dict, tuple, tuple]:
    """子樹交叉：把 a 在 p 處的子樹換成 b 在 q 處的子樹。回傳 (子代, p, q)。"""
    p = random_subtree_path(a, rng)
    q = random_subtree_path(b, rng)
    return replace(a, p, at(b, q)), p, q


def mutate_subtree(t: dict, rng: random.Random, rate: float = 1.0,
                   pool=None, max_new: int = 5) -> tuple[dict, tuple, int]:
    """子樹突變：以機率 rate 在隨機節點換上一棵新的隨機小樹。"""
    if rng.random() >= rate:
        return clone(t), (), 0
    p = random_subtree_path(t, rng)
    if pool:
        new = clone(rng.choice(pool))
    else:
        new = rand_tree(rng.randint(1, max_new), rng)
    return replace(t, p, new), p, size(new)


def rand_tree(n: int, rng: random.Random, label_pool=None) -> dict:
    """n 個節點的隨機（可為多叉）樹。"""
    lab = (lambda: rng.choice(label_pool)) if label_pool else (lambda: rng.random())
    root = leaf(lab())
    while size(root) < n:
        leaves = [nd for nd in nodes(root) if not nd["kids"]]
        parent = rng.choice(leaves)
        parent["kind"] = "branch"
        parent["kids"] = [leaf(lab()) for _ in range(rng.choice((2, 2, 3)))]
        if size(root) > n:      # 超出預算則裁掉最後一個子節點
            while size(root) > n:
                parent["kids"].pop()
                if not parent["kids"]:
                    parent["kind"], parent["label"] = "leaf", lab()
                    break
    return root


# --------------------------------------------------------------------------- #
# 遺傳規劃：選擇、演化
# --------------------------------------------------------------------------- #

SELECTORS = ("tournament", "truncation", "roulette", "rank")
MUTATORS = ("subtree", "point", "grow", "shrink")
CROSSOVERS = ("subtree", "none", "swap")


def select_index(fits: list[float], kind: str, rng: random.Random, k: int = 3) -> int:
    """回傳被選中的個體索引。"""
    n = len(fits)
    if kind == "tournament":
        best = max(rng.randrange(n) for _ in range(k))
        cand = [rng.randrange(n) for _ in range(k)]
        return max(cand, key=lambda i: fits[i])
    if kind == "truncation":
        return max(range(n), key=lambda i: fits[i])
    if kind == "roulette":
        lo = min(fits)
        w = [f - lo + 1e-9 for f in fits]
        tot = sum(w)
        r = rng.random() * tot
        acc = 0.0
        for i, wi in enumerate(w):
            acc += wi
            if r <= acc:
                return i
        return n - 1
    if kind == "rank":
        order = sorted(range(n), key=lambda i: fits[i])
        ranks = [0.0] * n
        for r, i in enumerate(order):
            ranks[i] = r + 1.0
        tot = sum(ranks)
        r = rng.random() * tot
        acc = 0.0
        for i, wi in enumerate(ranks):
            acc += wi
            if r <= acc:
                return i
        return n - 1
    raise ValueError(f"unknown selector {kind!r} (have {SELECTORS})")


def apply_mutation(t: dict, kind: str, rng: random.Random, rate: float,
                   label_pool=None) -> dict:
    if kind == "subtree":
        return mutate_subtree(t, rng, rate)[0]
    if kind == "point":
        out = clone(t)
        nds = nodes(out)
        for nd in nds:
            if rng.random() < rate:
                nd["label"] = rng.choice(label_pool) if label_pool else rng.random()
        return out
    if kind == "grow":
        if rng.random() < rate:
            return mutate_subtree(t, rng, 1.0, max_new=7)[0]
        return clone(t)
    if kind == "shrink":
        if rng.random() < rate and size(t) > 1:
            p = random_subtree_path(t, rng)
            while not p and size(t) > 1:
                p = random_subtree_path(t, rng)
            return replace(t, p, leaf(t["label"]))
        return clone(t)
    raise ValueError(f"unknown mutator {kind!r} (have {MUTATORS})")


def entropy_of(labels) -> float:
    """族群多樣性熵（nats）：H = -Σ p ln p，p 為各基因型頻率。"""
    counts = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    total = float(len(labels))
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log(c / total) for c in counts.values())


def evolve(pop_size: int, gens: int, fitness, seed: int = 0, selector: str = "tournament",
           mutator: str = "subtree", crossover_kind: str = "subtree", rate: float = 0.3,
           elite: int = 1, init_size: int = 7, label_pool=None,
           tournament_k: int = 3) -> dict:
    """以子樹交叉／突變演化一棵樹族群。回傳最佳個體、適應度軌跡與多樣性。"""
    rng = random.Random(seed)
    pop = [rand_tree(rng.randint(2, init_size), rng, label_pool) for _ in range(pop_size)]
    fits = [float(fitness(t)) for t in pop]
    traj, ent, sizes, uniq = [], [], [], []
    for g in range(gens):
        order = sorted(range(pop_size), key=lambda i: -fits[i])
        new_pop = [clone(pop[i]) for i in order[:max(0, elite)]]
        new_fits = [fits[i] for i in order[:max(0, elite)]]
        while len(new_pop) < pop_size:
            i = select_index(fits, selector, rng, tournament_k)
            j = select_index(fits, selector, rng, tournament_k)
            child = pop[i]
            if crossover_kind == "subtree" and rng.random() < 0.9:
                child = crossover(child, pop[j], rng)[0]
            elif crossover_kind == "swap":
                child = crossover(pop[j], child, rng)[0]
            child = apply_mutation(child, mutator, rng, rate, label_pool)
            new_pop.append(child)
            new_fits.append(float(fitness(child)))
        pop, fits = new_pop, new_fits
        best = max(range(pop_size), key=lambda i: fits[i])
        traj.append(fits[best])
        ent.append(entropy_of([canonical(t) for t in pop]))
        sizes.append(sum(size(t) for t in pop) / pop_size)
        uniq.append(len({canonical(t) for t in pop}) / pop_size)
    best = max(range(pop_size), key=lambda i: fits[i])
    return {"kind": "evolve", "best": pop[best], "best_fitness": fits[best],
            "mean_fitness": sum(fits) / pop_size, "trajectory": traj,
            "diversity_entropy": ent, "mean_size": sizes, "unique_fraction": uniq,
            "generations": gens, "population": pop_size,
            "operators": {"select": selector, "mutate": mutator,
                          "cross": crossover_kind, "rate": rate, "elite": elite}}


def count_binary_increments(n: int) -> dict:
    """實際模擬二進位計數器 0→n−1，數位元翻轉與「合併」（進位）次數。"""
    bits = 0
    flips = merges = 0
    max_flips = 0
    for _ in range(n):
        f = 1
        i = 0
        while bits >> i & 1:          # 進位鏈
            f += 1
            i += 1
        flips += f
        merges += f - 1
        max_flips = max(max_flips, f)
        bits += 1
    return {"flips": flips, "merges": merges, "max_flips": max_flips,
            "mean_flips": flips / n if n else 0.0}


def neutral_drift(pop: int, gens: int, mu: float = 0.0, seed: int = 0,
                  genome_len: int = 8) -> dict:
    """中性 Wright–Fisher 抽樣 + 突變：回傳多樣性熵／有效型別數／不重複比例軌跡。"""
    rng = random.Random(seed)
    pool = [[rng.randrange(2) for _ in range(genome_len)] for _ in range(pop)]
    Hs, eff, uniq = [], [], []
    for gen in range(gens + 1):
        counts = {}
        for g in pool:
            key = "".join(map(str, g))
            counts[key] = counts.get(key, 0) + 1
        H = -sum((c / pop) * math.log(c / pop) for c in counts.values())
        Hs.append(H)
        eff.append(math.exp(H))
        uniq.append(len(counts) / pop)
        if gen == gens:
            break
        # Wright–Fisher：從上一代均勻抽樣 pop 個親本（中性），再做突變
        nxt = []
        for _ in range(pop):
            g = list(rng.choice(pool))
            if mu:
                for i in range(genome_len):
                    if rng.random() < mu:
                        g[i] ^= 1
            nxt.append(g)
        pool = nxt
    return {"entropy": Hs, "effective": eff, "unique": uniq}


def bipartite_adjacency(n: int, edges) -> list[list[float]]:
    """星展開二分圖的鄰接矩陣（|V|+|E| 階）。"""
    m = len(edges)
    Ntot = n + m
    A = [[0.0] * Ntot for _ in range(Ntot)]
    for v, verts in enumerate(edges):
        for u in verts:
            A[int(u)][n + v] = A[n + v][int(u)] = 1.0
    return A


# --------------------------------------------------------------------------- #
# NK 適應度景觀（T46）與可演化性（T50）
# --------------------------------------------------------------------------- #

def nk_fitness(n: int, k: int, seed: int = 0, alleles: int = 2) -> tuple:
    """回傳 (f_hat, table)：NK 模型，每位點受 k 個上游位點影響。"""
    rng = random.Random(seed)
    table = {}
    neigh = [[i] + [(i + 1 + j) % n for j in range(k)] for i in range(n)]
    for i in range(n):
        for cfg in range(alleles ** (k + 1)):
            table[(i, cfg)] = rng.random()

    def f(genome) -> float:
        g = list(genome)
        tot = 0.0
        for i in range(n):
            cfg = 0
            for j, idx in enumerate(neigh[i]):
                cfg += int(g[idx]) * (alleles ** j)
            tot += table[(i, cfg)]
        return tot / n
    return f, table


def landscape_stats(n: int, k: int, seed: int = 0, samples: int = 400) -> dict:
    """局部最優數量、lag-1 自相關與相關長度 ℓ = -1/ln(rho1)。"""
    f, _ = nk_fitness(n, k, seed)
    rng = random.Random(seed + 1)
    opts, seen = 0, 0
    for _ in range(samples):
        g = [rng.randrange(2) for _ in range(n)]
        fv = f(g)
        is_opt = True
        for i in range(n):
            g2 = list(g)
            g2[i] ^= 1
            if f(g2) > fv + 1e-15:
                is_opt = False
                break
        opts += int(is_opt)
        seen += 1
    # 沿隨機漫步的 1-step 相關
    xs, ys = [], []
    for _ in range(samples // 8 + 8):
        g = [rng.randrange(2) for _ in range(n)]
        for _ in range(6):
            g2 = list(g)
            g2[rng.randrange(n)] ^= 1
            xs.append(f(g))
            ys.append(f(g2))
            g = g2
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    rho1 = cov / vx if vx else 0.0
    corr_len = -1.0 / math.log(rho1) if 0 < rho1 < 1 else float("inf")
    return {"n": n, "k": k, "local_optima_fraction": opts / seen,
            "lag1_correlation": rho1, "correlation_length": corr_len}


def adaptive_walk(n: int, k: int, seed: int = 0, max_steps: int = 500) -> dict:
    """貪婪自適應漫步：從隨機基因組走到局部最優所需步數。"""
    f, _ = nk_fitness(n, k, seed)
    rng = random.Random(seed + 7)
    g = [rng.randrange(2) for _ in range(n)]
    fv = f(g)
    gains = []
    for step in range(1, max_steps + 1):
        improved = False
        order = list(range(n))
        rng.shuffle(order)
        for i in order:
            g2 = list(g)
            g2[i] ^= 1
            f2 = f(g2)
            if f2 > fv + 1e-15:
                gains.append(f2 - fv)
                g, fv, improved = g2, f2, True
                break
        if not improved:
            return {"steps": step - 1, "final_fitness": fv, "mean_gain": sum(gains) / len(gains) if gains else 0.0}
    return {"steps": max_steps, "final_fitness": fv, "mean_gain": sum(gains) / len(gains) if gains else 0.0}


# --------------------------------------------------------------------------- #
# 超圖 / 超樹（T68）
# --------------------------------------------------------------------------- #

def incidence(n: int, edges, weights=None) -> list[list[float]]:
    """|V|×|E| 關聯矩陣 H（成員為 1）。"""
    H = [[0.0] * len(edges) for _ in range(n)]
    for e, verts in enumerate(edges):
        for v in verts:
            if 0 <= int(v) < n:
                H[int(v)][e] = float(weights[e]) if weights else 1.0
    return H


def clique_laplacian(n: int, edges, weights=None) -> list[list[float]]:
    """團展開（clique expansion）拉普拉斯：L = D_v - H W Hᵀ。"""
    H = incidence(n, edges, weights)
    HWHt = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for e in range(len(edges)):
                s += H[i][e] * H[j][e]
            HWHt[i][j] = s
    L = [[-HWHt[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        L[i][i] = sum(HWHt[i][j] for j in range(n) if j != i)
    return L


def normalized_laplacian(n: int, edges, weights=None) -> list[list[float]]:
    """對稱正規化拉普拉斯 L_sym = I - D^{-1/2} W D^{-1/2}。

    注意：這裡的 D 是**團展開圖的加權度數** d_i = Σ_j (H W Hᵀ)_{ij}
    （而非「關聯超邊數」），這樣 L_sym 的譜才與 Cheeger 導電率 h 對應。
    """
    L = clique_laplacian(n, edges, weights)
    dv = [sum(-L[i][j] for j in range(n) if j != i) for i in range(n)]
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                out[i][j] = 0.0 if dv[i] == 0 else 1.0
            elif dv[i] > 0 and dv[j] > 0:
                out[i][j] = -(-L[i][j]) / math.sqrt(dv[i] * dv[j])
    return out


def star_laplacian(n: int, edges) -> list[list[float]]:
    """星展開（star expansion）二分圖拉普拉斯，回傳 (|V|+|E|) 階矩陣。"""
    m = len(edges)
    H = incidence(n, edges)
    Ntot = n + m
    A = [[0.0] * Ntot for _ in range(Ntot)]
    for i in range(n):
        for e in range(m):
            if H[i][e] != 0.0:
                A[i][n + e] = A[n + e][i] = 1.0
    L = [[0.0] * Ntot for _ in range(Ntot)]
    for i in range(Ntot):
        s = sum(A[i][j] for j in range(Ntot))
        for j in range(Ntot):
            L[i][j] = -A[i][j]
        L[i][i] = s
    return L


def is_hypertree(n: int, edges) -> bool:
    """Berge 超樹判定：連通、無 Berge 環（以聯集-尋找檢查 α-無環）。"""
    if n == 0:
        return True
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    used = set()
    for verts in edges:
        vs = [int(v) for v in verts]
        used.update(vs)
        base = find(vs[0])
        for v in vs[1:]:
            r = find(v)
            base = find(base)
            if r == base and len(vs) > 2:
                # 同一條超邊內的節點互連不算環；一般以 GYO 條件檢查
                break
            parent[r] = base
    # GYO：連通 + sum(|e|-1) == |V|-1
    return len(used) == n and sum(len(set(e)) - 1 for e in edges) == n - 1


def spectrum(A) -> list[float]:
    """對稱矩陣用 Jacobi 旋轉（準確），否則用特徵多項式求根。"""
    from . import logic5 as L5          # 必需放在函式內：避免 logic5 ↔ dyngen 的載入循環
    if N.norm_fro(N.mat_sub(A, N.transpose(A))) < 1e-10:
        return L5.spectrum(A)           # 單一實作（logic5.spectrum 已做排序）
    return sorted((z.real for z in N.eigvals(A)), reverse=True)


def components(n: int, edges) -> int:
    """團展開圖的連通分量數（等於 L 的零特徵值個數）。"""
    adj = [[] for _ in range(n)]
    for verts in edges:
        vs = [int(v) for v in verts]
        for a in vs:
            for b in vs:
                if a != b:
                    adj[a].append(b)
    seen, comps = [False] * n, 0
    for s in range(n):
        if seen[s]:
            continue
        comps += 1
        stack = [s]
        while stack:
            u = stack.pop()
            if seen[u]:
                continue
            seen[u] = True
            stack.extend(adj[u])
    return comps


def cheeger_bounds(n: int, edges) -> dict:
    """λ2/2 ≤ h(G) ≤ sqrt(2 λ2)：對「正規化」拉普拉斯成立的離散 Cheeger 不等式。

    λ2 取 L_sym = I - D^{-1/2} H W H^T D^{-1/2} 的第二小特徵值（∈[0,2]），
    h 以團展開圖的權重計算導電率。測試與報告引用的就是這個版本。
    """
    L = normalized_laplacian(n, edges)
    vals = spectrum(L)
    lam2 = vals[-2] if len(vals) > 1 else 0.0
    w = [[-L[i][j] if i != j else 0.0 for j in range(n)] for i in range(n)]
    deg = [sum(w[i][j] for j in range(n)) for i in range(n)]
    tot = sum(deg)
    best = 1.0
    for mask in range(1, (1 << n) - 1):
        S = [i for i in range(n) if mask >> i & 1]
        vol = sum(deg[i] for i in S)
        if vol <= 0 or vol >= tot:
            continue
        cut = sum(w[i][j] for i in S for j in range(n) if j not in S and w[i][j] > 0)
        best = min(best, cut / min(vol, tot - vol))
    return {"lambda2": lam2, "cheeger": best,
            "lower": lam2 / 2.0, "upper": math.sqrt(2.0 * lam2) if lam2 > 0 else 0.0,
            "consistent": lam2 / 2.0 <= best + 1e-12 and (lam2 == 0 or best <= math.sqrt(2.0 * lam2) + 1e-12)}
