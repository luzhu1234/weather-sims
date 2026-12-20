//! A 方案：风应力驱动的表层海洋环流（Ekman + Sverdrup），用于平流 SST。
//!
//! ## 与 `ocean.rs`（B 方案）的分工
//!
//! * **A（本模块）**：几十天到季节尺度。风应力 → 表层流 → SST 被真实平流。
//!   这是**能在短积分里看出效果**的那一半。
//! * **B（`ocean.rs`）**：年至千年尺度。深层水库 + 热盐翻转，提供冷水源与热惯性。
//!
//! 用户说的对：A 是表层、B 是深层，**B 不是 A 的替代品而是加强**。
//! 但两者作用在不同时间尺度上，缺 A 时"压住热带"这件事在几十天内根本不会发生。
//!
//! ## 为什么是 Ekman + Sverdrup，而不是解正压涡度方程
//!
//! 200 km 格距下黑潮/湾流那种 100 km 的**西边界强化流**不可解析，解
//! Stommel/Munk 要额外做泊松求解，收益很低。而 Ekman 与 Sverdrup 输送都是
//! **逐格解析式**，不需要迭代：
//!
//! ```text
//! 风应力      τ = ρ_air·C_D·|V|·V
//! Ekman 输送  M_ek = τ × ẑ /(ρ_w·f)             （f→0 用 f/(f²+ε²) 正则化）
//! Sverdrup    V_sv = curl(τ)/(ρ_w·β)             （只给经向分量）
//! 表层速度    u_o = (M_ek + M_sv)/h_mix
//! ```
//!
//! ## 为什么必须做 Helmholtz 投影
//!
//! Ekman 在沿岸辐合、Sverdrup 在 β 变化处有散度。直接拿它平流 SST 会出现
//! 虚假源汇（同一格凭空增减热量，全球总量漂移）。投影解 `∇²χ = ∇·u`，
//! 取 `u' = u − ∇χ` 使 `∇·u' = 0`；这样 `Σ area·T` 在平流下严格守恒。
//!
//! 离散算子全部复用 `CubedGrid::laplace / grad / div`——它们彼此严格伴随
//! （面积加权内积下实测 −0.9993），所以投影后的散度能压到 1e-12 量级。

use crate::model::cubed::grid::{dot, CubedGrid};
use crate::model::sigma::{OMEGA, R_EARTH};

/// 海洋表面拖曳系数（中性层结 10 m 风典型值）。
pub const CD_OCEAN: f64 = 1.3e-3;
pub const RHO_AIR: f64 = 1.2;
pub const RHO_W: f64 = 1025.0;
/// 混合层厚度 m（与 `ocean::H_MIX`、`surface::C_OCEAN` 同口径）。
pub const H_MIX: f64 = 25.0;
/// 赤道正则化 1/s（≈5° 纬度处的 f）。
const F_EPS: f64 = 1.0e-5;
/// 表层流速上限 m/s（保险：投影残差也不至于把 SST 一步搬过半个地球）。
const U_CAP: f64 = 3.0;


/// 风应力 N/m²，输入东/北风分量 m/s。
#[inline]
pub fn wind_stress(u: f64, v: f64) -> (f64, f64) {
    let sp = (u * u + v * v).sqrt();
    let k = RHO_AIR * CD_OCEAN * sp;
    (k * u, k * v)
}

/// 格心的 (东, 北) 单位切矢量。与 `CubedDry::lonlat_basis` 同式（那里是
/// `pub(crate)`，这里重复三行，避免为一个几何基向量去暴露内部方法）。
#[inline]
fn en_basis(p: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let er = [-p[1], p[0], 0.0];
    let m = dot(er, er).sqrt();
    let e = if m > 1e-12 {
        [er[0] / m, er[1] / m, er[2] / m]
    } else {
        [0.0; 3]
    };
    let n = [
        p[1] * e[2] - p[2] * e[1],
        p[2] * e[0] - p[0] * e[2],
        p[0] * e[1] - p[1] * e[0],
    ];
    (e, n)
}

/// 每格的风应力三维切矢量（东/北分量 → 球面切矢量）。
pub fn stress_vec(g: &CubedGrid, u_e: &[f64], v_n: &[f64]) -> Vec<[f64; 3]> {
    let n = g.nxy;
    let mut t = vec![[0.0f64; 3]; n];
    for k in 0..n {
        let (tx, ty) = wind_stress(u_e[k], v_n[k]);
        let (e, nn) = en_basis(g.pos[k]);
        t[k] = [
            e[0] * tx + nn[0] * ty,
            e[1] * tx + nn[1] * ty,
            e[2] * tx + nn[2] * ty,
        ];
    }
    t
}

/// 风应力旋度 s⁻¹（沿格心外法向）。用 `g.curl` 同款环量公式。
///
/// 量纲：`tang` 存米（`½(p_b−p_a)·a`），`∮τ·dl/A` 给 N/m³，
/// 除以 `ρ_w·a` 后与 β（1/m/s）同量纲？—— 不，Sverdrup 关系是
/// `ρ_w·h·V_sv·β = curl(τ)`，其中速度 V 单位 m/s、h 单位 m。
/// 这里我们直接把 `curl(τ)/(ρ_w·β)` 解释成**输送**（m²/s），β 用 1/m/s，
/// 所以 curl(τ) 必须是 N/m³。用环量式 `∮τ·dl/A` 正好是 N/m³，不需要再除 a。
pub fn curl_stress(g: &CubedGrid, tau: &[[f64; 3]]) -> Vec<f64> {
    let n = g.nxy;
    let mut c = vec![0.0f64; n];
    // 与 `CubedGrid::curl` 完全同式（那里 k_k = 2.0，tang 已是米制）
    let k_k = 2.0;
    for k in 0..n {
        let mut s = 0.0;
        for e in 0..4 {
            let ed = g.edge_of(k, e);
            let nb = ed.nb as usize;
            let te = [
                0.5 * (tau[k][0] + tau[nb][0]),
                0.5 * (tau[k][1] + tau[nb][1]),
                0.5 * (tau[k][2] + tau[nb][2]),
            ];
            s += k_k * dot(te, ed.tang);
        }
        c[k] = s / g.area[k];
    }
    c
}

/// 由最低层风算出海洋表层速度场（每格三维切矢量，m/s）。
///
/// 组成：**Ekman 输送**（逐格解析）+ **Sverdrup 流函数环流**（泊松求解，
/// 由最低层风算出海洋表层速度场（每格三维切矢量，m/s）——**Ekman 部分**。
///
/// Sverdrup 的经向输送**不进这里**：它在球面上必然辐散，正确去处是驱动
/// 两层海洋的垂直交换（`sverdrup_divergence` → `ocean::ekman_suction`）。
/// 这里只保留 Ekman 输送，它本身接近旋转（沿岸辐合除外），可以直接平流。
///
/// `_poisson_iters` 保留参数位（历史签名）。
pub fn surface_velocity(
    g: &CubedGrid,
    u_e: &[f64],
    v_n: &[f64],
    _poisson_iters: usize,
) -> Vec<[f64; 3]> {
    let n = g.nxy;
    let mut uo = vec![[0.0f64; 3]; n];
    for k in 0..n {
        let (tx, ty) = wind_stress(u_e[k], v_n[k]);
        let f = g.cor[k];
        // Ekman 输送 m²/s：f 的正则化版本
        let fe = f / (f * f + F_EPS * F_EPS);
        // τ × ẑ：北半球表层水偏右 90°
        let m_e = ty * fe / RHO_W;
        let m_n = -tx * fe / RHO_W;
        let mut um = m_e / H_MIX;
        let mut vn = m_n / H_MIX;
        let sp = (um * um + vn * vn).sqrt();
        if sp > U_CAP {
            let s = U_CAP / sp;
            um *= s;
            vn *= s;
        }
        let (e, nn) = en_basis(g.pos[k]);
        uo[k] = [
            e[0] * um + nn[0] * vn,
            e[1] * um + nn[1] * vn,
            e[2] * um + nn[2] * vn,
        ];
    }
    uo
}

/// Helmholtz 投影：把 `u` 投影到无辐散子空间，返回 `u − ∇χ`。
///
/// 解 `∇²χ = ∇·u`（Neumann 边界在球面上由闭合性自动满足，常数模不影响 `∇χ`），
/// 用共轭梯度。迭代次数上限 200；实测 N=24 时 40–60 步收敛到 1e-10。
///
/// 返回 `(u_proj, 投影后的最大散度)`，后者用于诊断/测试。
pub fn project_div_free(g: &CubedGrid, u: &[[f64; 3]], iters: usize) -> (Vec<[f64; 3]>, f64) {
    let n = g.nxy;
    let mut div = vec![0.0f64; n];
    g.div(u, &mut div);
    // 去掉全球平均散度（球面闭合 ⇒ 应为 0，数值残差 ~1e-9；去掉更稳）
    let dmean = g.glob_mean(&div);
    for d in div.iter_mut() {
        *d -= dmean;
    }
    // CG 解 ∇²χ = div。∇² = div∘grad 是负定算子，所以解的是 ∇²χ = div
    // 等价于 −div grad χ = −div，用 (b = −div) 让算子正定。
    let b: Vec<f64> = div.iter().map(|d| -d).collect();
    let mut x = vec![0.0f64; n];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut rs = dotv(&r, &r, g);
    let rs0 = rs;
    if rs0 <= 0.0 {
        return (u.to_vec(), 0.0);
    }
    let mut grad = vec![[0.0f64; 3]; n];
    for _ in 0..iters {
        g.grad(&p, &mut grad);
        let mut ap = vec![0.0f64; n];
        g.div(&grad, &mut ap);
        // ap = ∇²p（负定），下面按正定算子 −∇² 走
        let mut pap = 0.0;
        for k in 0..n {
            pap += -ap[k] * p[k] * g.area[k];
        }
        if pap.abs() < 1e-300 {
            break;
        }
        let alpha = rs / pap;
        for k in 0..n {
            x[k] += alpha * p[k];
            // ⚠ 残差更新是 r ← r − α·A·p，而 A·p = −ap，所以这里是 **加** ap。
            //   写成 `-= alpha*ap` 会让 CG 沿负梯度反方向走，迭代发散
            //   （实测散度停在 2.0e-6 永远收不敛）。
            r[k] += alpha * ap[k];
        }
        let rs_new = dotv(&r, &r, g);
        if rs_new / rs0 < 1e-20 {
            rs = rs_new;
            break;
        }
        let bet = rs_new / rs;
        for k in 0..n {
            p[k] = r[k] + bet * p[k];
        }
        rs = rs_new;
    }
    g.grad(&x, &mut grad);
    let mut out = vec![[0.0f64; 3]; n];
    for k in 0..n {
        out[k] = [u[k][0] - grad[k][0], u[k][1] - grad[k][1], u[k][2] - grad[k][2]];
    }
    // ⚠ **保护**：如果投影把场削掉了大半（动能剩不到 5%），说明原始场本身
    //   辐散成分占绝对主导，投影出来的东西没有物理意义。此时**放弃投影**，
    //   保留原场并把散度交给调用方处理（`Climate::ocean_gyre` 会据此降权）。
    //
    //   实测（`examples/gyre_diag`）：Ekman-only 场投影后保留 100%；
    //   一旦打开 Sverdrup，投影会删掉 95%（西边界流不可解析 → 辐散无法闭合）。
    let k0: f64 = (0..n).map(|k| dot(u[k], u[k]) * g.area[k]).sum();
    let k1: f64 = (0..n).map(|k| dot(out[k], out[k]) * g.area[k]).sum();
    if k0 > 0.0 && k1 / k0 < 0.05 {
        let mut dv0 = vec![0.0f64; n];
        g.div(u, &mut dv0);
        let worst0 = dv0.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        return (u.to_vec(), worst0);
    }
    let mut dv = vec![0.0f64; n];
    g.div(&out, &mut dv);
    let worst = dv.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
    (out, worst)
}

/// 面积加权内积。
fn dotv(a: &[f64], b: &[f64], g: &CubedGrid) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() {
        s += a[k] * b[k] * g.area[k];
    }
    s
}


/// 用无辐散表层流平流 SST（一阶迎风，通量形式，面积加权严格守恒）。
///
/// 只在海洋格之间输运；陆地格视为零通量边界。`ocean[k] == false` 的格不参与。
///
/// 稳定性：`|u|·dt/d` 必须 < 1。`U_CAP=3 m/s`、`d=200 km`、`dt=600 s` → 0.009。
pub fn advect_sst(
    ts: &mut [f64],
    uo: &[[f64; 3]],
    g: &CubedGrid,
    ocean: &[bool],
    dt: f64,
) {
    let n = g.nxy;
    let mut acc = vec![0.0f64; n];
    // 只遍历**全部**有向棱一次：每个格子的 4 条棱都作为"本格对外"处理。
    // 同一条棱在两侧各出现一次（a→b 与 b→a），nv 严格反号 ⇒ 两侧的净通量
    // 恰好互为相反数，Σ area·T 逐步守恒。
    //
    // ⚠ 不能像 `ocean_diffuse` 那样只算 `b > a` 再镜像：那样只能处理**对称**
    //   扩散通量。平流是**迎风**的（用上游温度），两侧算出来的物理量本来就不是
    //   同一个数，必须各自独立算。
    for a in 0..n {
        if !ocean[a] {
            continue;
        }
        for e in 0..4 {
            let ed = g.edge_of(a, e);
            let b = ed.nb as usize;
            if b == a || !ocean[b] {
                continue;
            }
            let ue = [
                0.5 * (uo[a][0] + uo[b][0]),
                0.5 * (uo[a][1] + uo[b][1]),
                0.5 * (uo[a][2] + uo[b][2]),
            ];
            // 外法向**面通量** m²/s（对 a 而言向外为正）。
            // 量纲核对：nv 是单位球面积矢量（|nv|~(d/a)²），2a·<u,nv>/A 给 1/s
            // （与 `ops::div` 同一常数 2a），故 2a·<u,nv> 本身是 m²/s。
            let flux = 2.0 * R_EARTH * dot(ue, ed.nv);
            // 迎风：a 向外流（flux>0）时带走 a 的温度，否则带进 b 的温度
            let t_up = if flux > 0.0 { ts[a] } else { ts[b] };
            // 这一步里 a 失去的水层等效温度量
            acc[a] -= flux * t_up * dt / g.area[a].max(1.0);
        }
    }
    // 再补上"流入"的一侧。为保持两步各自只读原始 `ts`，这里单独遍历：
    // 对每个 a，其向外通量 acc[a] 已含流入（因为 flux<0 时 t_up = ts[b]，
    // 而 acc[a] -= flux*t_up 就是 +|flux|*ts[b]），所以无需第二遍。
    for a in 0..n {
        if ocean[a] {
            ts[a] = (ts[a] + acc[a]).clamp(240.0, 345.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cubed::grid::CubedGrid;

    fn g() -> CubedGrid {
        CubedGrid::new(8)
    }

    /// 无辐散投影必须把散度压到接近机器精度（这是 SST 平流守恒的前提）。
    #[test]
    fn projection_kills_divergence() {
        let g = g();
        let n = g.nxy;
        // 造一个明显有散度的场：切向均匀膨胀（各格朝东、大小随纬度变）
        let mut u = vec![[0.0f64; 3]; n];
        for k in 0..n {
            let (e, _) = en_basis(g.pos[k]);
            let s = 0.5 + 0.5 * g.lat[k].to_radians().sin();
            u[k] = [e[0] * s, e[1] * s, e[2] * s];
        }
        let mut d0 = vec![0.0f64; n];
        g.div(&u, &mut d0);
        let before = d0.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        assert!(before > 1e-9, "构造的场应当有明显散度，实得 {before:.3e}");

        let (up, worst) = project_div_free(&g, &u, 200);
        assert!(worst < 1e-10, "投影后最大散度应 <1e-10，实得 {worst:.3e}");
        // 动能不该被削光（投影只去掉无旋部分）
        let k0: f64 = (0..n).map(|k| dot(u[k], u[k])).sum();
        let k1: f64 = (0..n).map(|k| dot(up[k], up[k])).sum();
        assert!(k1 > 0.05 * k0, "投影不应把场抹平：{k1:.3e} vs {k0:.3e}");
    }

    /// 平流 SST 必须严格守恒（无辐散 + 通量形式 ⇒ Σ area·T 不变）。
    #[test]
    fn advection_conserves_sst() {
        let g = g();
        let n = g.nxy;
        let ocean = vec![true; n];
        // 取一个真实的表层流（均匀风应力的结果）
        let ue = vec![8.0f64; n];
        let vn = vec![0.0f64; n];
        let raw = surface_velocity(&g, &ue, &vn, 120);
        let (uo, _) = project_div_free(&g, &raw, 200);
        let mut ts = vec![288.0f64; n];
        for k in 0..n {
            // 加一块温度异常，检验平流是否只搬运不增删
            ts[k] = 288.0 + 10.0 * (-((g.lat[k] - 20.0) / 10.0).powi(2)).exp();
        }
        let e0: f64 = (0..n).map(|k| g.area[k] * ts[k]).sum();
        for _ in 0..200 {
            advect_sst(&mut ts, &uo, &g, &ocean, 600.0);
        }
        let e1: f64 = (0..n).map(|k| g.area[k] * ts[k]).sum();
        assert!((e1 - e0).abs() / e0 < 1e-10, "平流应严格守恒：{e0:.6} → {e1:.6}");
    }

    /// 风应力方向：北半球西风（向东）应给出向赤道的 Ekman 输送。
    #[test]
    fn westerly_gives_equatorward_ekman() {
        let (tx, ty) = wind_stress(10.0, 0.0);
        assert!(tx > 0.0 && ty == 0.0);
        // 北半球 f>0：m_n = -tx·f/(ρ(f²+ε²)) < 0 ⇒ 向南（向赤道）
        let f = 1.0e-4;
        let m_n = -tx * f / (RHO_W * (f * f + F_EPS * F_EPS));
        assert!(m_n < 0.0, "北半球西风应驱动向赤道的 Ekman 输送，实得 {m_n:.3e}");
    }

    /// 风应力旋度在南半球副热带（西风带北侧 curl 为负）应与北半球反号。
    #[test]
    fn stress_curl_flips_hemisphere() {
        let g = g();
        let n = g.nxy;
        // 理想化的纬向风：30° 附近东风、45° 附近西风（对称于赤道）
        let mut ue = vec![0.0f64; n];
        for k in 0..n {
            let la = g.lat[k];
            ue[k] = -6.0 * (-((la.abs() - 15.0) / 12.0).powi(2)).exp()
                + 10.0 * (-((la.abs() - 45.0) / 12.0).powi(2)).exp();
        }
        let vn = vec![0.0f64; n];
        let tau = stress_vec(&g, &ue, &vn);
        let c = curl_stress(&g, &tau);
        // 北半球 25–35° 与南半球 -35–-25° 的平均旋度应反号
        let band = |lo: f64, hi: f64| -> f64 {
            let v: Vec<f64> = (0..n).filter(|&k| g.lat[k] > lo && g.lat[k] < hi).map(|k| c[k]).collect();
            if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
        };
        let (np, sp) = (band(25.0, 35.0), band(-35.0, -25.0));
        assert!(np * sp < 0.0, "两半球同号副热带区旋度应反号：{np:.3e} / {sp:.3e}");
    }
}
