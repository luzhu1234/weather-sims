//! 灰体辐射：短波（云反射 + 水汽/臭氧吸收 + 地表反射）与长波（Frierson 2006 灰体两流）。
//! 日平均，无日变化。云通过层云量同时影响短波反照率与长波光学厚度。

use super::thermo::*;
use crate::model::sigma::NL;

#[derive(Clone, Copy, Debug)]
pub struct RadParams {
    /// 长波赤道 / 极地光学厚度（Frierson 2006: 7.2 / 1.8）
    pub tau_e: f64,
    pub tau_p: f64,
    /// 光学厚度垂直廓线中线性项权重 f_l（其余为 σ⁴）
    pub f_l: f64,
    /// 温室强度倍数（玩法旋钮，默认 1）
    pub greenhouse: f64,
    /// 晴空瑞利/气溶胶散射反射比例
    pub ra_clear: f64,
    /// 水汽、臭氧吸收的短波比例
    pub abs_wv: f64,
    pub abs_oz: f64,
    /// 低/中/高云的**光学厚度**（整组满云值）。
    ///
    /// 短波反照率与长波光学厚度都由它决定，不再单独给反照率参数。
    /// 历史上这里另有一个 `cloud_alb: [f64;3]` 当"反照率旋钮"，但 `radiate()`
    /// 从未读过它，调它毫无效果——2026-11-08 已删除，别再把它加回来。
    pub cloud_tau: [f64; 3],
}

impl Default for RadParams {
    fn default() -> Self {
        Self {
            // 长波光学厚度：Frierson 2006 的理想化值 7.2/1.8 只代表水汽，
            // 不含 CO₂/CH₄/N₂O/O₃ 的额外温室效应。
            //
            // ⚠ 这段参数曾被一个统计 bug 污染过：2026-11-07 把 tau_e 从 7.2 提到 11，
            //   理由是"7.2 给 OLR 195、比地球 239 低 44 W/m²，整层偏冷 7–8 K"。
            //   但 2026-11-08 查出那个"偏冷"里有 3 K 是面积权重口径错（global_stats
            //   拿钳制 cosφ 积分，把极区权重放大 1.39 倍，见 五⁶ 节）。修正口径后
            //   同一组参数实测 T2m 16.58 °C（地球 15），即**偏暖**而非偏冷。
            //   11 是在给一个不存在的问题打补丁，副作用是温室过强：
            //   400 天末 ASR 225 / OLR 223 —— 净收支近零，但总辐射比地球低 16 W/m²，
            //   即地面偏暖（16.58 vs 15）、大气顶偏冷（OLR 223 vs 239），
            //   典型的"温室过度"形态。退回 Frierson 原值。
            //   单列扫描（examples/rad_check）佐证：11→7.2 使 OLR 从 200 升到 216，
            //   恰好补上 3D 模型缺的 16 W/m²。
            tau_e: 7.2,
            tau_p: 1.8,
            f_l: 0.1,
            greenhouse: 1.0,
            ra_clear: 0.05,
            abs_wv: 0.17,
            abs_oz: 0.03,
            // 云光学厚度（整组满云的值）。短波反照率由它按 α = τ/(τ+2.0) 算出：
            //   τ=0.61/0.44/0.22 → α=0.23/0.18/0.10
            //
            // ⚠ 标定历史（重要，别重复走弯路）：
            //   2026-11-07 取 1.0/0.7/0.35，当时实测云量 78%、反照率 0.46、T2m 7.5。
            //   2026-11-08 修正面积权重口径 + 退回 tau_e=7.2 后，同一组值给出
            //   云量 68.5%（已接近地球 67%）但反照率仍高达 0.372（地球 0.30）——
            //   **云量是对的，是每朵云反射太强**。80 天扫描（WX_CLTAU）：
            //     1.00 → ALB 0.372 / ASR 213    0.55 → 0.319 / 231
            //     0.45 → 0.302 / 237            0.35 → 0.289 / 242
            //   降 τ 是**降温**（不是早期以为的升温）——那次的错误结论是因为
            //   tau_e=11 的长波过度截留掩盖了短波效应。
            //
            // ⚠ 二次校准（2026-11-08 晚，120 天 × 4 组缩放）——**结论是不要动**：
            //   缩放   ASR(120d)  OLR(120d)  净     ALB(120d)
            //   1.00    238.2     230.4     +7.8    0.299
            //   1.12    234.9     228.6     +6.3    0.309
            //   1.24    232.5     227.7     +4.8    0.316
            //   1.36    228.8     226.2     +2.7    0.327
            //   我曾按"120 天快照 → 平衡"外推选了 1.36，**跑 200 天后证明是错的**：
            //   1.36 的 200 天 ASR 234.1 / OLR 228.8 / SST 15.30，
            //   而 1.00 的 200 天 ASR 244.0 / OLR 235.2 / SST 16.19，全面更接近地球。
            //   外推错在假设"不同 τ 的反照率漂移量相同"——实测两档漂移量确实相近
            //   （−0.017 vs −0.018 / 80 天），但绝对偏移不变，所以高峰值就是高峰值。
            //
            //   **真正的发现**：反照率随时间单调下降（0.30→0.276），云量单调上升
            //   （67%→71%），两个 τ 档都一样。这是"升温 → 云增多 → 反照率降"的正反馈，
            //   是灰体 + Slingo 方案的结构特性，调 τ 消不掉。
            //   因此取 400 天实测最优的 1.00 档。
            cloud_tau: [0.45, 0.32, 0.16],
        }
    }
}

/// 气候辐射参数，允许用环境变量覆盖（标定扫描用，正常运行时全用默认值）。
pub fn params_from_env() -> RadParams {
    let mut p = RadParams::default();
    if let Some(v) = std::env::var("WX_TAU_E").ok().and_then(|s| s.parse::<f64>().ok()) {
        p.tau_e = v;
        p.tau_p = v * 2.6 / 11.0; // 保持原有的极/赤道比
    }
    if let Some(v) = std::env::var("WX_CLTAU").ok().and_then(|s| s.parse::<f64>().ok()) {
        for k in 0..3 {
            p.cloud_tau[k] *= v;
        }
    }
    p
}

pub struct RadIn<'a> {
    pub ps: f64,
    pub t: &'a [f64],
    pub q: &'a [f64],
    /// 各层云量 0–1
    pub cl: &'a [f64],
    pub ts: f64,
    pub lat_deg: f64,
    /// 日平均大气顶入射 W/m²
    pub insol: f64,
    pub alb: f64,
}

pub struct RadOut {
    /// 各层加热率 K/s（短波 + 长波）
    pub heat: [f64; NL],
    /// 地表吸收短波 W/m²（按格点平均反照率）
    pub sw_sfc: f64,
    /// 到达地表的向下短波 W/m²（未乘 1−α，供各地表瓦片用各自反照率）
    pub sw_dn: f64,
    /// 地表向下长波 W/m²
    pub lw_down: f64,
    /// 出射长波 W/m²
    pub olr: f64,
    /// 系统吸收短波 W/m²（忽略地表反射光再被大气吸收的小项）
    pub sw_abs: f64,
}

/// 云层分类：σ>0.7 低云，0.4–0.7 中云，其余高云。
pub fn cloud_class(l: usize) -> usize {
    let s = (l as f64 + 0.5) / NL as f64;
    if s > 0.7 {
        0
    } else if s > 0.4 {
        1
    } else {
        2
    }
}

pub fn radiate(p: &RadParams, x: &RadIn) -> RadOut {
    let dp = x.ps / NL as f64;
    let k_heat = G / (CP * dp);
    let mut out = RadOut { heat: [0.0; NL], sw_sfc: 0.0, sw_dn: 0.0, lw_down: 0.0, olr: 0.0, sw_abs: 0.0 };

    // ---- 短波：散射 → 云反射 → 大气吸收 → 地表吸收 ----
    let s1 = x.insol * (1.0 - p.ra_clear);
    // 云反射按低/中/高三组：组内最大重叠，组间相乘。
    // ⚠ 实测踩坑：12 层各自独立相乘等于全随机重叠，云多时透过率被连乘压到 0.2 以下，
    //   行星反照率 >0.55、OLR 只有 145 W/m²，高层降温后更易饱和成云，形成正反馈。
    let mut cov = [0.0f64; 3];
    for l in 0..NL {
        let k = cloud_class(l);
        cov[k] = cov[k].max(x.cl[l]);
    }
    // 云短波反照率由长波光学厚度推导：α = τ/(τ+6.6)（Slingo 1989 非吸收云关系）。
    // 云短波反照率 α = τ/(τ+2.0)，光学厚度 τ = 1.0/0.7/0.35（低/中/高）。
    // 标定依据（单列扫描 `examples/rad_sweep`）：要求"云量 67% → 行星反照率
    // 0.30、ASR 240 W/m²"（地球实测）。灰体三组随机重叠下，云量每增加 1 会
    // 把反照率推高，早期 2.5/1.6/0.8 + τ+4.2 的方案在云量 67% 时给反照率 0.53、
    // ASR 160，整个系统只能靠"地面极冷"来平衡（实测 T2m 只有 4–8 °C）。
    // 换算到地球的 0.30，云的光学厚度必须小一个量级——灰体框架里没有多次散射，
    // 薄光学厚度才能对应真实云的反照率。
    let alb = |tau: f64| (tau / (tau + 2.0)).min(0.80);
    let tc: f64 = (0..3).map(|k| 1.0 - alb(p.cloud_tau[k]) * cov[k]).product();
    let s2 = s1 * tc;
    let (wv, oz) = (p.abs_wv * s2, p.abs_oz * s2);
    let wsum: f64 = x.q.iter().map(|q| q + 0.002).sum();
    for l in 0..NL {
        out.heat[l] += wv * (x.q[l] + 0.002) / wsum * k_heat;
    }
    out.heat[0] += 0.5 * oz * k_heat;
    out.heat[1] += 0.5 * oz * k_heat;
    out.sw_dn = s2 - wv - oz;
    out.sw_sfc = out.sw_dn * (1.0 - x.alb);
    out.sw_abs = wv + oz + out.sw_sfc;

    // ---- 长波：层内等温两流，Δτ 含气体 + 云 ----
    let sin2 = x.lat_deg.to_radians().sin().powi(2);
    let tau0 = (p.tau_e + (p.tau_p - p.tau_e) * sin2) * p.greenhouse;
    let mut tau_if = [0.0; NL + 1];
    let mut cum_c = 0.0;
    // ⚠ 实测踩坑：cloud_tau 是"整组满云"的光学厚度，不是每层的。旧代码对 12 层各加一份，
    //   云量 80% 时云总光学厚度 ≈26，大气近乎不透明，OLR 只有 ~149 W/m²（地球约 240）。
    let mut n_cls = [0.0f64; 3];
    for l in 0..NL {
        n_cls[cloud_class(l)] += 1.0;
    }
    for i in 0..=NL {
        let s = i as f64 / NL as f64;
        if i > 0 {
            let k = cloud_class(i - 1);
            cum_c += p.cloud_tau[k] * x.cl[i - 1] / n_cls[k];
        }
        tau_if[i] = tau0 * (p.f_l * s + (1.0 - p.f_l) * s.powi(4)) + cum_c;
    }
    let (mut d, mut u) = ([0.0; NL + 1], [0.0; NL + 1]);
    for l in 0..NL {
        let tr = (-(tau_if[l + 1] - tau_if[l])).exp();
        d[l + 1] = d[l] * tr + SIGMA_SB * x.t[l].powi(4) * (1.0 - tr);
    }
    u[NL] = SIGMA_SB * x.ts.powi(4);
    for l in (0..NL).rev() {
        let tr = (-(tau_if[l + 1] - tau_if[l])).exp();
        u[l] = u[l + 1] * tr + SIGMA_SB * x.t[l].powi(4) * (1.0 - tr);
    }
    for l in 0..NL {
        out.heat[l] += ((u[l + 1] - d[l + 1]) - (u[l] - d[l])) * k_heat;
    }
    out.lw_down = d[NL];
    out.olr = u[0];
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 能量守恒：大气净加热 + 地表净吸收 = 系统吸收短波 − 出射长波。
    #[test]
    fn energy_closes() {
        let t: Vec<f64> = (0..NL).map(|l| 215.0 + 75.0 * (l as f64 + 0.5) / NL as f64).collect();
        let q = vec![0.004; NL];
        let cl = vec![0.3; NL];
        let x = RadIn { ps: 1.0e5, t: &t, q: &q, cl: &cl, ts: 290.0, lat_deg: 30.0, insol: 400.0, alb: 0.15 };
        let o = radiate(&RadParams::default(), &x);
        let atm: f64 = o.heat.iter().sum::<f64>() * CP * x.ps / NL as f64 / G;
        let sfc_net = o.sw_sfc + o.lw_down - SIGMA_SB * x.ts.powi(4);
        let toa = o.sw_abs - o.olr;
        assert!((atm + sfc_net - toa).abs() < 1e-6, "{atm} {sfc_net} {toa}");
    }

    #[test]
    fn clouds_reflect_and_trap() {
        let t = vec![250.0; NL];
        let q = vec![0.003; NL];
        let (clear, cloudy) = (vec![0.0; NL], vec![0.8; NL]);
        let mk = |cl: &Vec<f64>| radiate(&RadParams::default(), &RadIn {
            ps: 1.0e5, t: &t, q: &q, cl, ts: 288.0, lat_deg: 0.0, insol: 400.0, alb: 0.1 });
        let (a, b) = (mk(&clear), mk(&cloudy));
        assert!(b.sw_abs < a.sw_abs && b.olr < a.olr && b.lw_down > a.lw_down);
    }
}
