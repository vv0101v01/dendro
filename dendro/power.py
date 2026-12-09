"""功效能（功率／能量）模型：低階硬體成本、DVFS 最佳點、Landauer 效率。

全部為標準庫實作，數值常數取自公開文獻並在 `docs` 字串中標明來源：

* Horowitz, *Computing's Energy Problem*, ISSCC 2014 —— 每次 FP64 FMA 3.7 pJ，
  FP32 FMA 1.5 pJ，DRAM 每 byte 0.9 pJ（45 nm 量級），本模組沿用。
* Landauer 極限 —— 每抹除一 bit 至少 kT ln2 焦耳（k = 1.380649e-23 J/K）。
* Alpha-power law —— f = k (V - Vth)^alpha / V，漏電功率 ∝ V · I_leak。
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------- #
# 常數
# --------------------------------------------------------------------------- #

PJ_FP64_FMA = 3.7          # pJ / FP64 FMA（含暫存器檔案與匯流排）
PJ_FP32_FMA = 1.5
PJ_PER_BYTE_DRAM = 0.9     # pJ / byte 由 DRAM 移動
PJ_PER_BYTE_SRAM = 0.02    # pJ / byte 由 L1/SRAM 存取

K_B = 1.380649e-23         # J / K
T_ROOM = 300.0             # K
LANDERER_J_PER_BIT = K_B * T_ROOM * math.log(2.0)   # ≈ 2.871e-21 J

#: 固定工作（ops 次 FMA、bytes 次 DRAM 存取）在參考電壓下的能量，單位 pJ
def switch_energy(ops: float, bytes_moved: float = 0.0, dtype: str = "f64",
                  sram_bytes: float = 0.0) -> float:
    pj = PJ_FP32_FMA if str(dtype).lower() in ("f32", "float32") else PJ_FP64_FMA
    return (ops * pj + bytes_moved * PJ_PER_BYTE_DRAM + sram_bytes * PJ_PER_BYTE_SRAM)


def landauer_joules(bits: float) -> float:
    """抹除 ``bits`` 位元的 Landauer 下界（焦耳）。"""
    return LANDERER_J_PER_BIT * float(bits)


def landauer_efficiency(energy_j: float, bits: float) -> float:
    """熱力學效率 η = E_min / E（0 < η ≤ 1）；E 為實際能量。"""
    if energy_j <= 0:
        return float("inf")
    return landauer_joules(bits) / energy_j


def ops_per_joule(ops: float, energy_j: float) -> float:
    return ops / energy_j if energy_j > 0 else float("inf")


# --------------------------------------------------------------------------- #
# CMOS 動態 + 靜態能量，與 DVFS 最佳點
# --------------------------------------------------------------------------- #

def cmos_energy(ops: float, cycles: float, cap_ff: float = 1.0, vdd: float = 0.8,
                freq_hz: float = 2.5e9, alpha: float = 0.1, i_leak_ua: float = 50.0,
                n_units: float = 1.0) -> dict:
    """動態（α C V²）與靜態（V I_leak t）能量。

    E_dyn = alpha * C * V^2 * N_switch,  N_switch = ops / n_units
    電荷以 fF 計：C[F] = cap_ff * 1e-15，故 E_dyn = alpha*C*V^2*N_switch 焦耳。
    """
    c_farad = cap_ff * 1e-15 * n_units
    switches = ops / max(n_units, 1.0)
    e_dyn = alpha * c_farad * vdd ** 2 * switches
    seconds = cycles / freq_hz if freq_hz > 0 else float("inf")
    e_static = vdd * i_leak_ua * 1e-6 * seconds
    total = e_dyn + e_static
    return {"e_dyn_j": e_dyn, "e_static_j": e_static, "energy_j": total,
            "seconds": seconds, "power_w": total / seconds if seconds > 0 else float("inf"),
            "freq_hz": freq_hz, "vdd": vdd}


def alpha_power_freq(vdd: float, vth: float = 0.3, k: float = 1.0,
                     alpha: float = 1.3) -> float:
    """alpha-power law：f = k (V - Vth)^alpha / V（V ≤ Vth 時為 0）。"""
    if vdd <= vth:
        return 0.0
    return k * (vdd - vth) ** alpha / vdd


def energy_per_op_vs_vdd(vdd: float, vth: float = 0.3, cap_ff: float = 1.0,
                         alpha: float = 0.1, alpha_p: float = 1.3,
                         i_leak_ua: float = 50.0, c_load_ff: float = 50.0,
                         f_max_ref: float = 1.0) -> float:
    """單一運算的總能量（焦耳）隨電壓 V 的函數。

    E(V) = α C V²              （動態，每運算一次開關）
         + V I_leak τ(V)       （靜態；τ = 1/f(V) 為單運算延遲）
    τ(V) = V / (k (V-Vth)^α_p)，故第二項 = (V² I_leak) / (k (V-Vth)^α_p)。
    兩項皆在 V→Vth⁺ 時爆炸，於 (Vth, ∞) 上有唯一內部極小 ⇒ 存在最佳工作電壓 V*。
    """
    if vdd <= vth:
        return float("inf")
    e_dyn = alpha * cap_ff * 1e-15 * vdd ** 2
    f = alpha_power_freq(vdd, vth, k=f_max_ref, alpha=alpha_p)
    tau = 1.0 / f if f > 0 else float("inf")
    e_static = vdd * i_leak_ua * 1e-6 * tau
    return e_dyn + e_static


def dvfs_optimum(vth: float = 0.3, v_lo: float = 0.31, v_hi: float = 1.2,
                 alpha: float = 0.1, alpha_p: float = 1.3, i_leak_ua: float = 50.0,
                 cap_ff: float = 1.0, iters: int = 200) -> dict:
    """以黃金分割搜尋 E(V) 的極小點（單峰），回傳 V*、E* 與邊界值。"""
    def e(v):
        return energy_per_op_vs_vdd(v, vth, cap_ff, alpha, alpha_p, i_leak_ua)

    a, b = v_lo, v_hi
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = e(c), e(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = e(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = e(d)
    v_star = 0.5 * (a + b)
    return {"v_star": v_star, "e_star": e(v_star),
            "e_at_v_lo": e(v_lo), "e_at_v_hi": e(v_hi),
            "freq_at_v_star": alpha_power_freq(v_star, vth, alpha=alpha_p),
            "freq_at_v_hi": alpha_power_freq(v_hi, vth, alpha=alpha_p)}


# --------------------------------------------------------------------------- #
# 記憶體階層：分塊（tiling）成本模型
# --------------------------------------------------------------------------- #

LINE_BYTES = 64.0


def cache_model(n: int, block: int, model: str = "matmul", line: float = LINE_BYTES,
                elem: float = 8.0, cache_bytes: float = 32768.0) -> dict:
    """分塊 vs 未分塊的 DRAM 流量與算術強度。

    model = "matmul" —— n×n 矩陣乘：未分塊 DRAM 流量 Θ(n³)（每個內層都重讀），
        分塊 B 後為 Θ(n³/B + n²)（B² 的工作集放入快取）。
    model = "update" —— 序列式增量更新：未分塊每次重建 Θ(n)，分塊/樹狀 Θ(log n)。
    model = "sweep"  —— 單次線性掃描：未分塊 Θ(n)，分塊不改變量級。
    """
    n = int(n)
    block = max(1, int(block))
    per_elem = elem + 128.0 / line  # 8 bytes 資料 + tag/校驗攤銷
    if model == "matmul":
        base = n ** 3 * per_elem
        tiled = (n ** 3 / block + n * n) * per_elem
        base_ops, tiled_ops = 2.0 * n ** 3, 2.0 * n ** 3
        working_set = (block * block + block * block + block * block) * elem
    elif model == "update":
        base = n * per_elem           # 重建整棵樹
        tiled = math.log2(n) * per_elem * 2.0   # 只碰 O(log n) 個節點
        base_ops = n
        tiled_ops = 2.0 * math.log2(n)
        working_set = math.log2(n) * elem
    elif model == "sweep":
        base = tiled = n * per_elem
        base_ops = tiled_ops = n
        working_set = elem
    else:
        raise ValueError(f"unknown cache model {model!r}")
    fits = working_set <= cache_bytes
    return {"model": model, "n": n, "block": block,
            "dram_bytes_untiled": base, "dram_bytes_tiled": tiled,
            "traffic_gain": base / tiled if tiled > 0 else float("inf"),
            "intensity_untiled": base_ops / base if base else float("inf"),
            "intensity_tiled": tiled_ops / tiled if tiled else float("inf"),
            "ops": tiled_ops, "working_set_bytes": working_set,
            "fits_cache": fits, "cache_bytes": cache_bytes,
            "energy_untiled_j": switch_energy(base_ops, base) * 1e-12,
            "energy_tiled_j": switch_energy(tiled_ops, tiled) * 1e-12}


def best_block(n: int, cache_bytes: float = 32768.0, elem: float = 8.0,
               model: str = "matmul") -> dict:
    """在 1..n 之間選出使 DRAM 流量最小的分塊大小（工作集需放入快取）。"""
    best = None
    for b in range(1, max(2, int(n) + 1)):
        m = cache_model(n, b, model, elem=elem, cache_bytes=cache_bytes)
        if m["fits_cache"] and (best is None or m["dram_bytes_tiled"] < best["dram_bytes_tiled"]):
            best = m
    return best or cache_model(n, 1, model, elem=elem, cache_bytes=cache_bytes)
