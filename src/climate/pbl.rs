//! 边界层 / 自由大气垂直混合：Louis 式稳定度依赖涡扩散，隐式三对角求解。
//! 地表通量作为最低层源项；表面拖曳与次网格地形阻尼并入动量方程对角线（隐式，无稳定性约束）。

use super::moist::{sig_c, KAPPA};
use super::thermo::*;
use crate::model::sigma::NL;

pub struct PblIn {
    pub ps: f64,
    /// 表面动量交换 ρ·Cd·|V| kg/m²/s
    pub cm: f64,
    /// 次网格地形阻尼率 1/s（底层值，向上按 σ 权重衰减）
    pub oro: f64,
    /// 地表感热通量 W/m²（向上为正）与蒸发 kg/m²/s
    pub h: f64,
    pub e: f64,
}

/// Thomas 算法，原地返回解。a 下对角，b 主对角，c 上对角。
fn thomas(a: &[f64; NL], b: &[f64; NL], c: &[f64; NL], d: &mut [f64; NL]) {
    let mut cp = [0.0; NL];
    cp[0] = c[0] / b[0];
    d[0] /= b[0];
    for i in 1..NL {
        let den = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / den;
        d[i] = (d[i] - a[i] * d[i - 1]) / den;
    }
    for i in (0..NL - 1).rev() {
        d[i] -= cp[i] * d[i + 1];
    }
}

fn exner(ps: f64, l: usize) -> f64 {
    (ps * sig_c(l) / 1.0e5).powf(KAPPA)
}

/// 界面 i（层 i 与 i+1 之间）的无量纲交换系数 w_i = dt·ρK/(Δz·m)。
/// ⚠ 试过把混合限制在 σ>0.72（最低 3 层），结果热带高空出现 −100 m/s 的
///   非物理东风：低层动量无法向上/向下耗散，切变持续累积。全柱 Louis 混合
///   虽然会削弱近地面西风，但那是稳定的必要条件，不能简单截断。
fn coeffs(inp: &PblIn, th: &[f64; NL], q: &[f64; NL], u: &[f64; NL], v: &[f64; NL], dt: f64) -> [f64; NL] {
    let m = inp.ps / (G * NL as f64);
    // ⚠ 性能：exner() 含 powf（~40 ns），原来在层间循环里被反复调用 2×(NL−1) 次，
    //   而且是每个格点每步物理一次，是 pbl::mix 的主要热点之一。此处预算一次复用。
    let mut ex = [0.0; NL];
    for l in 0..NL {
        ex[l] = exner(inp.ps, l);
    }
    let mut w = [0.0; NL];
    for i in 0..NL - 1 {
        let (t_i, t_j) = (th[i] * ex[i], th[i + 1] * ex[i + 1]);
        let tm = 0.5 * (t_i + t_j);
        let dz = RD * tm / G * (sig_c(i + 1) / sig_c(i)).ln();
        let thv = |l: usize| th[l] * (1.0 + 0.61 * q[l]);
        let n2 = G / (0.5 * (thv(i) + thv(i + 1))) * (thv(i) - thv(i + 1)) / dz;
        let s2 = ((u[i] - u[i + 1]).powi(2) + (v[i] - v[i + 1]).powi(2)) / (dz * dz) + 1e-8;
        let sg = 0.5 * (sig_c(i) + sig_c(i + 1));
        // 混合长度 30–150 m（近地面按 z0+κz 增长，到自由大气迅速衰减）。
        // ⚠ 实测踩坑：原式 lm=30+120σ² 在 σ=0.96 给 140 m，配合 k 上限 1000 m²/s，
        //   相当于每 600 s 步长内混合远超过层厚（Δz≈1.5 km），整柱被抹平，
        //   中纬近地面两层西风被压到 ~0 m/s（地球 5–8 m/s）。现把上限降到 250 m²/s。
        let lm = 30.0 + 120.0 * sg * sg;
        let k = if n2 < 0.0 {
            lm * lm * (s2 - 1.5 * n2).sqrt()
        } else {
            lm * lm * s2.sqrt() / (1.0 + 10.0 * n2 / s2).powi(2)
        };
        // 上限 250 m²/s ≈ 100 m 混合长度 + 10 m/s 切变的强湍流，与陆面观测相符。
        let k = k.clamp(0.1, 250.0);
        let rho = inp.ps * sg / (RD * tm);
        w[i] = dt * rho * k / (dz * m);
    }
    w
}

fn solve(w: &[f64; NL], extra: &[f64; NL], rhs: &mut [f64; NL]) {
    let (mut a, mut b, mut c) = ([0.0; NL], [0.0; NL], [0.0; NL]);
    for i in 0..NL {
        let up = if i > 0 { w[i - 1] } else { 0.0 };
        let dn = if i < NL - 1 { w[i] } else { 0.0 };
        a[i] = -up;
        c[i] = -dn;
        b[i] = 1.0 + up + dn + extra[i];
    }
    thomas(&a, &b, &c, rhs);
}

/// 就地更新 T、q、u、v。T 内部转成位温混合（绝热上升不被误混）。
pub fn mix(inp: &PblIn, t: &mut [f64; NL], q: &mut [f64; NL], u: &mut [f64; NL], v: &mut [f64; NL], dt: f64) -> f64 {
    let mut cond = 0.0f64;
    let m = inp.ps / (G * NL as f64);
    // 同 coeffs：exner 含 powf，预算一次供全局复用。
    let mut ex = [0.0; NL];
    for l in 0..NL {
        ex[l] = exner(inp.ps, l);
    }
    let mut th = [0.0; NL];
    for l in 0..NL {
        th[l] = t[l] / ex[l];
    }
    let w = coeffs(inp, &th, q, u, v, dt);
    let zero = [0.0; NL];
    th[NL - 1] += dt * inp.h / (CP * ex[NL - 1]) / m;
    solve(&w, &zero, &mut th);
    q[NL - 1] += dt * inp.e / m;
    solve(&w, &zero, q);
    let mut drag = [0.0; NL];
    for l in 0..NL {
        let wgt = ((sig_c(l) - 0.5) / 0.5).clamp(0.0, 1.0);
        drag[l] = dt * inp.oro * wgt;
    }
    drag[NL - 1] += dt * inp.cm / m;
    solve(&w, &drag, u);
    solve(&w, &drag, v);
    for l in 0..NL {
        t[l] = th[l] * ex[l];
        // ⚠ 实测踩坑：PBL 混合水汽后必须截断到饱和以内，否则近地面 RH 长期贴 1.0，
        //   云诊断把整片海洋铺满层云（总云量 71–78%，地球 67%）。
        //   ⚠ 只截断、不加潜热是错的：那等于持续从气柱抽走水汽而不返还能量，
        //   实测让系统在"净辐射 +24 W/m²"下温度停滞不升（凭空多了一个 24 W/m² 的冷汇）。
        //   正确做法：凝结出的水汽按潜热加热该层，凝结量计入 `cond` 由调用方
        //   并入降水（质量与能量都闭合）。
        let qs = qsat(t[l], inp.ps * sig_c(l));
        if q[l] > qs {
            let dq = q[l] - qs;
            q[l] = qs;
            t[l] += latent(t[l]) / CP * dq;
            cond += dq;
        }
        q[l] = q[l].max(0.0);
    }
    cond
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet(ps: f64) -> PblIn {
        PblIn { ps, cm: 0.0, oro: 0.0, h: 0.0, e: 0.0 }
    }

    #[test]
    fn mixing_conserves_and_stabilizes() {
        let ps = 1.0e5;
        let mut t = [0.0; NL];
        for l in 0..NL {
            t[l] = (250.0 + 40.0 * (1.0 - sig_c(l)).powi(2)).max(200.0) * exner(ps, l) / exner(ps, l);
        }
        // 底层 θ 比上层高 → 超绝热，应被混匀
        let mut th0 = [0.0; NL];
        for l in 0..NL {
            th0[l] = 300.0 + 8.0 * sig_c(l);
            t[l] = th0[l] * exner(ps, l);
        }
        // 纯混合的 θ 守恒要用不凝结的干算例检验（q 很小，绝不饱和）。
        // 湿算例下 q 超饱和会凝结放潜热，θ 总量本就该变化。
        let (mut q, mut u, mut v) = ([1e-5; NL], [10.0; NL], [0.0; NL]);
        let before: f64 = th0.iter().sum();
        for _ in 0..20 {
            mix(&quiet(ps), &mut t, &mut q, &mut u, &mut v, 600.0);
        }
        let th1: Vec<f64> = (0..NL).map(|l| t[l] / exner(ps, l)).collect();
        assert!((th1.iter().sum::<f64>() - before).abs() / before < 1e-4, "θ 总量应守恒（允许微量凝结/浮点）");
        assert!((th1.iter().sum::<f64>() - before).abs() / before < 1e-4, "θ 总量应守恒（允许微量凝结/浮点）");
        assert!(th1[NL - 1] - th1[0] < 8.0 * 0.9, "超绝热层应被削弱");
    }

    #[test]
    fn surface_drag_slows_lowest_wind() {
        let ps = 1.0e5;
        let mut t = [280.0; NL];
        let (mut q, mut u, mut v) = ([0.003; NL], [15.0; NL], [0.0; NL]);
        let inp = PblIn { ps, cm: 0.02, oro: 0.0, h: 0.0, e: 0.0 };
        for _ in 0..10 {
            mix(&inp, &mut t, &mut q, &mut u, &mut v, 600.0);
        }
        assert!(u[NL - 1] < 15.0 && u[0] > u[NL - 1]);
    }
}
