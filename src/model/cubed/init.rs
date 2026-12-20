//! `CubedDry` 的初始化：HS94 平衡温度、静力位势、地转风、噪声。
//!
//! 与 M3 的口径逐一对应（见 `primitive.rs` 的 `init_flow` / `balance_winds_impl`），
//! 只是把"行纬度"换成"每格纬度"，地转风反解改成在球面上做。

use super::grid::cross;
use super::*;

impl CubedDry {
    /// HS94 平衡温度 T_eq(φ,σ)（K）。标准对称式。
    pub(crate) fn hs_teq(&self, lat: f64, l: usize) -> f64 {
        let s = lat.to_radians().sin();
        let sg = sigma_c(l);
        let teq = (315.0 - 60.0 * s * s - 10.0 * sg.ln() * (1.0 - s * s)) * sg.powf(KAPPA);
        teq.max(200.0)
    }

    /// 初始化：ps ← 地形静力、θ ← T_eq、位势、地转风、参考廓线、噪声。
    pub fn init_flow(&mut self) {
        let nxy = self.g.nxy;
        for k in 0..nxy {
            self.ps[k] = P0 * (-(self.topo[k] * G / (R_AIR * 288.15))).exp();
        }
        for l in 0..NL {
            for k in 0..nxy {
                let teq = self.hs_teq(self.g.lat[k], l);
                let pi = self.pi_c(self.ps[k], l);
                self.th[l * nxy + k] = teq / pi;
            }
        }
        self.update_static();
        self.balance_winds();
        self.th_ref.copy_from_slice(&self.th);
        self.add_theta_noise();
        self.refresh_diagnostics();
    }
    /// 地转纬向风：只依赖纬度的 `u(φ,l)`。
    ///
    /// ```text
    /// u(φ,l) = −(1/(f·a))·∂M/∂φ,   M = Φ + cₚθ_c·σ^κ·(ps/p₀)^κ
    /// ```
    ///
    /// ⚠ 三条硬性约束（每条都由实测踩出来）：
    /// 1. **∂M/∂φ 必须在纬度廓线上做一维差分**。把按纬度分箱平均后的场放回格点再调
    ///    `grad` 会得到"箱间跳变 / 一格距离"的假梯度，放大 ~40 倍（初值 umax=195 m/s）。
    /// 2. **必须拆成 ∂Φ/∂φ + cₚθ_c·σ^κ·∂(ps^κ)/∂φ 两项分别差分**，不能对 M 整体求差：
    ///    整体差分会多出 cₚ·π·∂θ/∂φ 的伪力（π~0.63、∂θ/∂φ~1e-6 → 6e-3 m/s²，
    ///    而真 PGF 只有 ~2.7e-2），实测让 l=5 的风从 27 涨到 132 m/s。
    /// 3. **不做赤道 taper**。曾经的 8°–22° 或 0–26° 渐隐都会人为造出赤道外侧的强切变
    ///    （13–16° 处 |ζ|≈4e-5 ≈ f，即 f+ζ≈0 的正压不稳定急流），
    ///    积分 30–50 小时在急流核爆发到 250 m/s。HS94 的 T_eq ∝ sin²φ 使 ∂Φ/∂φ 与 f
    ///    同阶趋零，赤道比值自然有限（M3 实测初始 umax=59 m/s 就在 lat=0.8°）。
    ///
    /// 风沿东向单位矢量 `ê = ẑ×p/|ẑ×p|`，在极点退化为 0（那里 f→0 且 ê 不定）。

    /// 地转纬向风：只依赖纬度的 `u(φ,l)`。
    ///
    /// ```text
    /// u(φ,l) = −(1/(f·a))·∂M/∂φ,   M = Φ + cₚθ_c·σ^κ·(ps/p₀)^κ
    /// ```
    ///
    /// ⚠ 三条硬性约束（每条都由实测踩出来）：
    /// 1. **∂M/∂φ 必须在纬度廓线上做一维差分**。把按纬度分箱平均后的场放回格点再调
    ///    `grad` 会得到"箱间跳变 / 一格距离"的假梯度，放大 ~40 倍（初值 umax=195 m/s）。
    /// 2. **必须拆成 ∂Φ/∂φ + cₚθ_c·σ^κ·∂(ps^κ)/∂φ 两项分别差分**，不能对 M 整体求差：
    ///    整体差分会多出 cₚ·π·∂θ/∂φ 的伪力（π~0.63、∂θ/∂φ~1e-6 → 6e-3 m/s²，
    ///    而真 PGF 只有 ~2.7e-2），实测让 l=5 的风从 27 涨到 132 m/s。
    /// 3. **不做赤道 taper**。曾经的 8°–22° 或 0–26° 渐隐都会人为造出赤道外侧的强切变
    ///    （13–16° 处 |ζ|≈4e-5 ≈ f，即 f+ζ≈0 的正压不稳定急流），
    ///    积分 30–50 小时在急流核爆发到 250 m/s。HS94 的 T_eq ∝ sin²φ 使 ∂Φ/∂φ 与 f
    ///    同阶趋零，赤道比值自然有限（M3 实测初始 umax=59 m/s 就在 lat=0.8°）。
    ///
    /// 风沿东向单位矢量 `ê = ẑ×p/|ẑ×p|`；极点处 ê 不定，置零。
    pub fn balance_winds(&mut self) {
        let nxy = self.g.nxy;
        let mut phi = vec![0.0f64; nxy];
        let mut psk = vec![0.0f64; nxy];
        for l in 0..NL {
            let off = l * nxy;
            let sc = sigk_c()[l];
            for k in 0..nxy {
                phi[k] = self.phi_c[off + k];
                psk[k] = self.ps_kappa[k];
            }
            let pphi = zonal_profile_by_lat(&phi, &self.g);
            let ppsk = zonal_profile_by_lat(&psk, &self.g);
            let nb = pphi.len();
            let dphi = std::f64::consts::PI / nb as f64;
            let diff = |p: &[f64]| {
                let mut d = vec![0.0f64; nb];
                for bb in 0..nb {
                    let bp = (bb + 1).min(nb - 1);
                    let bm = bb.saturating_sub(1);
                    let dn = (bp - bm).max(1) as f64;
                    d[bb] = (p[bp] - p[bm]) / (dn * dphi);
                }
                d
            };
            let dphi_dphi = diff(&pphi);
            let dps_dphi = diff(&ppsk);
            for k in 0..nxy {
                let lat = self.g.lat[k];
                let f = self.g.cor[k];
                if f.abs() < 1e-8 {
                    self.u[off + k] = [0.0; 3];
                    continue;
                }
                let bb = (((lat + 90.0) / 2.0) as usize).min(nb - 1);
                let dmdphi = dphi_dphi[bb] + CP * self.th[off + k] * sc * dps_dphi[bb];
                let uu = (-dmdphi / (f * R_EARTH)).clamp(-U_CAP, U_CAP);
                let p = self.g.pos[k];
                let e = cross([0.0, 0.0, 1.0], p);
                let s = dot(e, e).sqrt();
                self.u[off + k] = if s > 1e-12 {
                    [e[0] / s * uu, e[1] / s * uu, e[2] / s * uu]
                } else {
                    [0.0; 3]
                };
            }
        }
    }

    /// 在低层 θ 上叠加平滑随机扰动（激发斜压波）。
    ///
    /// 先在立方球网格上撒白噪声，再用 `laplace` 迭代几次做平滑——立方球没有
    /// "经向循环"，所以不需要 M3 里那套 x 周期 / y 钳制的 1-2-1。
    pub fn add_theta_noise(&mut self) {
        use rand::Rng;
        if self.noise_amp <= 0.0 {
            return;
        }
        let (nxy, n) = (self.g.nxy, self.g.n);
        let mut f = vec![0.0f64; nxy];
        let mut g = vec![0.0f64; nxy];
        let mut lap = vec![0.0f64; nxy];
        for l in (NL / 2)..NL {
            for v in f.iter_mut() {
                *v = self.rng.r#gen::<f64>() * 2.0 - 1.0;
            }
            // 3 次显式扩散（Δτ 取到稳定）：网格尺度衰减约 1/20
            for _ in 0..3 {
                self.g.laplace(&f, &mut lap);
                let h2 = self.g.area[0] * 0.25;
                for k in 0..nxy {
                    g[k] = f[k] + 0.25 * h2 * lap[k];
                }
                std::mem::swap(&mut f, &mut g);
            }
            let amp = self.noise_amp * 4.0 * (n as f64 / 48.0).sqrt();
            for k in 0..nxy {
                self.th[l * nxy + k] += amp * f[k];
            }
        }
        self.update_static();
    }

    /// 以当前 θ 作为顶层 sponge 的锚定参考廓线。
    pub fn snapshot_theta_ref(&mut self) {
        self.th_ref.copy_from_slice(&self.th);
    }

    /// 地形注入：把 `topo_target` 以有限速率逼近 `topo`。
    pub(crate) fn inject(&mut self) {
        let cap = MAX_DH_PER_DAY * self.dt / 86400.0;
        let approach = 1.0 - (-(self.dt / TAU_INJ)).exp();
        for k in 0..self.g.nxy {
            let want = self.topo_target[k] - self.topo[k];
            let dh = (want * approach).clamp(-cap, cap);
            if dh != 0.0 {
                self.topo[k] += dh;
            }
        }
    }
}

/// 按纬度带做面积加权平均，返回 90 箱廓线（2° 一箱）。
///
/// ⚠ 返回**廓线**而不是回填到格点：地转风必须在廓线上做一维差分。
///   回填后再调 `grad` 会得到"箱间跳变 / 一格距离"的假梯度（放大 ~40 倍）。
fn zonal_profile_by_lat(f: &[f64], g: &CubedGrid) -> Vec<f64> {
    const NB: usize = 90;
    let mut acc = vec![0.0f64; NB];
    let mut wsum = vec![0.0f64; NB];
    for k in 0..g.nxy {
        let b = (((g.lat[k] + 90.0) / 2.0) as usize).min(NB - 1);
        acc[b] += g.area[k] * f[k];
        wsum[b] += g.area[k];
    }
    for b in 0..NB {
        if wsum[b] > 0.0 {
            acc[b] /= wsum[b];
        }
    }
    let mut last = 0.0;
    for b in 0..NB {
        if wsum[b] > 0.0 {
            last = acc[b];
        } else {
            acc[b] = last;
        }
    }
    for b in (0..NB).rev() {
        if wsum[b] == 0.0 && b + 1 < NB {
            acc[b] = acc[b + 1];
        }
    }
    acc
}
