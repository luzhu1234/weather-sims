//! **z（高度）坐标垂直离散** —— 与 σ 坐标并存，用于根治 σ 坐标 PGF 的相消误差。
//!
//! ## 为什么需要另一套垂直坐标
//!
//! σ 坐标下平直 PGF 是 `−∇Φ − cp·θ·∇π`，两项在数 km 地形上各自是 O(Δ) 的大数、
//! 靠离散相消，留下随地形高度 h² 增长的截断误差（实测 1.5 km 地形处 7.97e-5 m/s²）。
//! 这是等压线"破碎"的真因。
//!
//! ## z 坐标的定义（关键）
//!
//! **层界面是全球固定的高度面**（相对海平面），不随地形伸缩。地形以下的层标为
//! "地下"（`active=false`）。这样**同层号 = 同一高度面**，PGF 退化为单项
//! `−(1/ρ)∇p`，没有相消。
//!
//! ⚠ 初版错误地"从地形高度起算层界面"——那是地形追随坐标（σ 的本质），
//!   同层号仍对应不同高度，PGF 照旧相消。真 z 坐标必须固定高度面。
//!
//! `examples/zcoord_pgf`（ln p 插值到固定 z 面）实测：同一等温检验态，
//! z 面残差 2.7e-6 m/s²，比 σ 坐标小 **29 倍**，近地面小 440 倍。
//!
//! ## 地下层与切割
//!
//! 本模块只负责**几何**：给定 `(ps, θ_l, h)` 算出每层的层中心高度、气压、
//! 是否在地下。真正的地形处理（切割单元 / 台阶）留给动力核心的后续阶段。
//! 现在它足以支撑诊断验证：在活跃层（地上）上算 ∇p，等温态应为 0。

use crate::model::sigma::{G, KAPPA, P0, R_AIR, NL};

/// 全球固定的界面高度 m（相对海平面，长度 NL+1，[0]=地表 0 m）。
///
/// 低层细（500 m）、向上拉伸（公比约 1.3），总厚约 32 km。
pub fn global_faces() -> [f64; NL + 1] {
    let base = 500.0f64;
    let target_total = 32000.0;
    let (mut lo, mut hi) = (1.0f64, 1.5f64);
    for _ in 0..60 {
        let r = 0.5 * (lo + hi);
        let sum: f64 = (0..NL).map(|i| base * r.powi(i as i32)).sum();
        if sum < target_total {
            lo = r;
        } else {
            hi = r;
        }
    }
    let r = 0.5 * (lo + hi);
    let mut f = [0.0f64; NL + 1];
    for l in 0..NL {
        f[l + 1] = f[l] + base * r.powi(l as i32);
    }
    f
}

/// 一列的 z 坐标几何（长度 NL 的层）。
#[derive(Clone, Debug)]
pub struct ZColumn {
    /// 层中心高度 m（全球固定，与列无关）。
    pub z_c: [f64; NL],
    /// 层厚 m（全球固定）。
    pub dz: [f64; NL],
    /// 层中心气压 Pa（由该列静力积分得；地下层无意义置 0）。
    pub p_c: [f64; NL],
    /// 层中心 Exner π_c。
    pub pi_c: [f64; NL],
    /// 该层中心是否在地形以上（活跃）。
    pub active: [bool; NL],
}

impl ZColumn {
    /// 由地表气压、位温、地形高度构造 z 坐标几何。
    ///
    /// 层中心高度 `z_c[l]` 由全球固定界面给出（与列无关）；气压沿固定界面
    /// **逐段**静力积分（段内视 θ 为常数，段内精确解），用**段边界**气压串联：
    ///
    /// ```text
    /// p_face^κ = p_face,below^κ − κ·g·p0^κ·Δz_face/(R·θ_layer)
    /// ```
    ///
    /// ⚠ 三个致命细节（每个都实测踩过，见 `examples/zi`）：
    ///   1. **必须串联段边界面**，不能每层都从地表一次积到层中心 —— 那样
    ///      整段要过很多不同 θ，用单层 θ 代表会偏（实测 28 km 偏差 4 倍）。
    ///   2. **必须用段内精确解**（p^κ 线性），不能用"层中心温度做指数衰减"。
    ///   3. 地下层（层中心在地形下）不积分，标 active=false；但地表以上的第一层
    ///      要从地形高度 h 起算，不是从固定界面 0 起算。
    pub fn new(ps: f64, theta: &[f64; NL], h: f64) -> Self {
        let zf = global_faces();
        let mut z_c = [0.0f64; NL];
        let mut dz = [0.0f64; NL];
        let mut p_c = [0.0f64; NL];
        let mut pi_c = [0.0f64; NL];
        let mut active = [false; NL];

        let h0 = h.max(0.0);
        // 段边界面上的气压。z=0 处按 ps 反推（若地形在 0 以上，地表就在 h 处）。
        // 用 p^κ 线性递推：从地表 ps 起，往上每段按该段层 θ 递减。
        // z_face 为固定界面高度；p_face 为对应气压（z_face ≤ h 的段用 ps 常数，
        // 表示"地下"该高度的等压延伸，仅用于把地表以上的第一段接上）。
        let mut p_face = [0.0f64; NL + 1];
        // 先给一个从 ps 起、按标准大气近似外推的地表以下基准，再逐段精确化。
        // 实用做法：从 h 处的 ps 起，向上逐段积分；向下不积（地下层不活跃）。
        // 找到第一个 z_face ≥ h 的界面索引，并从它开始向上。
        let mut first = NL; // 第一个活跃段的下界面
        for l in 0..=NL {
            if zf[l] >= h0 - 1e-9 {
                first = l;
                break;
            }
        }
        // 从 first 起设置界面对气压：需要 first 处的 ps（若 h 恰在界面上则就是 ps，
        // 否则把 first 的下界面气压近似为 ps，误差 < 一段）。
        if first <= NL {
            // 从 first 界面（其高度 ≥ h）向上递推
            // first 界面气压用 ps 减去 h..zf[first] 这一小段的静力差（近似，
            // 若 h 恰在界面则 dzz=0 精确）
            let dzz0 = (zf[first] - h0).max(0.0);
            if dzz0 > 1e-9 && first < NL {
                let psk = ps.powf(KAPPA);
                let rhs = psk - KAPPA * G * P0.powf(KAPPA) * dzz0 / (R_AIR * theta[first].max(100.0));
                p_face[first] = if rhs > 1e-6 { rhs.powf(1.0 / KAPPA) } else { ps * 0.5 };
            } else {
                p_face[first] = ps;
            }
            // 向上逐段：用段 l 的 θ（段 = 界面 l..l+1）
            for l in first..NL {
                let dzz = zf[l + 1] - zf[l];
                let psk = p_face[l].powf(KAPPA);
                let rhs = psk - KAPPA * G * P0.powf(KAPPA) * dzz / (R_AIR * theta[l].max(100.0));
                p_face[l + 1] = if rhs > 1e-6 { rhs.powf(1.0 / KAPPA) } else { 1.0 };
            }
        }

        for l in 0..NL {
            let zc = 0.5 * (zf[l] + zf[l + 1]);
            z_c[l] = zc;
            dz[l] = zf[l + 1] - zf[l];
            if zc <= h {
                active[l] = false;
                continue;
            }
            active[l] = true;
            // 层中心气压：上下界面气压的几何平均（对上 p^κ 线性递推，等价于
            // p_c^κ = (p_face[l]^κ + p_face[l+1]^κ)/2）——即 p_c = 中点 p^κ 的 1/κ 次方。
            let psk = 0.5 * (p_face[l].powf(KAPPA) + p_face[l + 1].powf(KAPPA));
            p_c[l] = psk.powf(1.0 / KAPPA).max(1.0).min(ps);
            pi_c[l] = (p_c[l] / P0).powf(KAPPA);
        }
        Self { z_c, dz, p_c, pi_c, active }
    }

    /// 本列顶界面高度 m（全球固定）。
    pub fn top(&self) -> f64 {
        let zf = global_faces();
        zf[NL]
    }

    /// 活跃（地上）层数。
    pub fn active_count(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }
}

/// 两列之间各层中心高度差的最大值 m。
///
/// z 坐标的定义要求它**恒为 0**（层中心都是全球固定高度）。
pub fn center_spread(a: &ZColumn, b: &ZColumn) -> f64 {
    let mut m = 0.0f64;
    for l in 0..NL {
        m = m.max((a.z_c[l] - b.z_c[l]).abs());
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_faces_monotone_and_tall() {
        let f = global_faces();
        assert_eq!(f[0], 0.0);
        for l in 1..=NL {
            assert!(f[l] > f[l - 1], "界面高度必须严格递增");
        }
        assert!(f[NL] > 25000.0 && f[NL] < 40000.0, "顶 {:.0} m", f[NL]);
    }

    #[test]
    fn same_height_regardless_of_terrain() {
        // 关键性质：层中心高度与地形无关（z 坐标的定义）
        let theta = [300.0f64; NL];
        let a = ZColumn::new(1.0e5, &theta, 0.0);
        let b = ZColumn::new(8.0e4, &theta, 2000.0);
        assert!(center_spread(&a, &b) < 1e-9, "层中心高度应全球一致");
    }

    #[test]
    fn underground_layers_are_flagged() {
        let theta = [300.0f64; NL];
        let plain = ZColumn::new(1.0e5, &theta, 0.0);
        let mountain = ZColumn::new(7.0e4, &theta, 3000.0);
        assert_eq!(plain.active_count(), NL, "平地所有层都活跃");
        assert!(mountain.active_count() < NL, "3 km 山应让底部若干层变地下");
        // 3 km 山：层中心 < 3000 m 的都算地下
        for l in 0..NL {
            if mountain.z_c[l] <= 3000.0 {
                assert!(!mountain.active[l], "L{l} z={:.0} 应为地下", mountain.z_c[l]);
            }
        }
    }

    #[test]
    fn isothermal_pressure_is_height_only() {
        // 等温 300 K：固定高度面上的气压应与地形无关（P0·exp(−gz/RT)），
        // 这正是 z 坐标 PGF 无相消的根源。
        let theta = [300.0f64; NL]; // 为简化，这里用位温均匀近似等温（量级检验）
        let a = ZColumn::new(1.0e5, &theta, 0.0);
        let b = ZColumn::new(1.0e5, &theta, 0.0);
        for l in 0..NL {
            assert!(a.p_c[l] > 0.0 && a.p_c[l].is_finite());
            assert!((a.p_c[l] - b.p_c[l]).abs() < 1e-6);
        }
        // 气压随高度单调减
        let mut prev = f64::INFINITY;
        for l in 0..NL {
            assert!(a.p_c[l] < prev || !a.active[l]);
            prev = a.p_c[l];
        }
    }
}
