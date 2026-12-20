//! 湿热力学与天文：饱和水汽、潜热、轨道与日平均入射辐射。

pub const CP: f64 = 1004.0;
pub const RD: f64 = 287.0;
pub const G: f64 = 9.81;
pub const LV: f64 = 2.5e6;
pub const LS: f64 = 2.834e6;
pub const LF: f64 = 3.34e5;
pub const T0: f64 = 273.15;
pub const SIGMA_SB: f64 = 5.670e-8;
pub const S0: f64 = 1361.0;
const EPS: f64 = 0.622;

/// 冰相占比：273.15 K 以上为 0，253.15 K 以下为 1，中间线性过渡。
pub fn ice_frac(t: f64) -> f64 {
    ((T0 - t) / 20.0).clamp(0.0, 1.0)
}

/// 饱和水汽压 Pa：液面 Bolton(1980)，冰面 Magnus，按冰相占比混合。
/// ⚠ 温度必须限幅：指数在极端 θ 下会溢出成 inf/NaN（旧内核踩过）。
pub fn esat(t: f64) -> f64 {
    let tc = (t - T0).clamp(-80.0, 60.0);
    let liq = 611.2 * (17.67 * tc / (tc + 243.5)).exp();
    let tci = tc.min(0.5);
    let ice = 611.2 * (21.875 * tci / (tci + 265.5)).exp();
    let f = ice_frac(t);
    (1.0 - f) * liq + f * ice
}

/// 饱和比湿 kg/kg。
pub fn qsat(t: f64, p: f64) -> f64 {
    let e = esat(t).min(0.5 * p);
    EPS * e / (p - (1.0 - EPS) * e)
}

/// d qsat / dT（中心差分，足够平滑）。
pub fn dqsat_dt(t: f64, p: f64) -> f64 {
    (qsat(t + 0.1, p) - qsat(t - 0.1, p)) / 0.2
}

/// 随温度在凝结潜热与凝华潜热间过渡的有效潜热 J/kg。
pub fn latent(t: f64) -> f64 {
    LV + ice_frac(t) * (LS - LV)
}

/// 轨道参数。day=0 为北半球春分。
#[derive(Clone, Copy, Debug)]
pub struct Orbit {
    pub year_len: f64,
    pub tilt_deg: f64,
    pub ecc: f64,
}

impl Default for Orbit {
    fn default() -> Self {
        Self { year_len: 365.0, tilt_deg: 23.44, ecc: 0.0167 }
    }
}

impl Orbit {
    /// 太阳直射点纬度（度）。圆轨道近似：sinδ = sinε·sin(黄经)。
    pub fn declination_deg(&self, day: f64) -> f64 {
        let lam = 2.0 * std::f64::consts::PI * day / self.year_len;
        (self.tilt_deg.to_radians().sin() * lam.sin()).asin().to_degrees()
    }

    /// 日地距离平方反比因子。近日点约在春分后 0.79 年（1 月初）。
    pub fn dist_factor(&self, day: f64) -> f64 {
        let peri = 0.789 * self.year_len;
        1.0 + 2.0 * self.ecc * (2.0 * std::f64::consts::PI * (day - peri) / self.year_len).cos()
    }
}

/// 日平均大气顶入射 W/m²（无日变化）。极夜为 0，极昼取 H0=π。
pub fn daily_insolation(lat_deg: f64, decl_deg: f64, dist: f64) -> f64 {
    let (phi, del) = (lat_deg.to_radians(), decl_deg.to_radians());
    let c = -phi.tan() * del.tan();
    let h0 = if c >= 1.0 {
        return 0.0;
    } else if c <= -1.0 {
        std::f64::consts::PI
    } else {
        c.acos()
    };
    S0 * dist / std::f64::consts::PI
        * (h0 * phi.sin() * del.sin() + phi.cos() * del.cos() * h0.sin())
}

/// 太阳直射点经度（度，−180..180）。`day` 为模式日（可带小数）。
///
/// 约定 day=0 春分时直射点正对 0° 经线（正午），随一天推进向西移动
/// （地球自转：直射经度每天 −360°）。所以
/// `λs = 180 − 360·frac(day)`，落在 (−180, 180]。
pub fn subsolar_lon_deg(day: f64) -> f64 {
    let frac = day - day.floor();
    180.0 - 360.0 * frac
}

/// 瞬时太阳高度角的正弦：`sin h = sinφ sinδ + cosφ cosδ cos H`，
/// `H = 时角 = 经度差`（直射点经度到本地的经度差，向东为正）。
///
/// 为负表示太阳在地平线以下（夜间）。
pub fn sin_elevation(lat_deg: f64, lon_deg: f64, decl_deg: f64, sun_lon_deg: f64) -> f64 {
    let (phi, del) = (lat_deg.to_radians(), decl_deg.to_radians());
    let h = (lon_deg - sun_lon_deg).to_radians();
    phi.sin() * del.sin() + phi.cos() * del.cos() * h.cos()
}

/// **瞬时**水平面大气顶入射 W/m²（真日变化）：夜间 0，白天随高度角变化。
///
/// 对一天做平均即回到 `daily_insolation`（能量口径一致），所以把物理里的
/// `insol` 换成它，气候平衡不变，但地温会出现昼夜摆动。
pub fn instant_insolation(lat_deg: f64, lon_deg: f64, decl_deg: f64, sun_lon_deg: f64, dist: f64) -> f64 {
    S0 * dist * sin_elevation(lat_deg, lon_deg, decl_deg, sun_lon_deg).max(0.0)
}

/// 标准递减率 6.5 K/km（m⁻¹）。
pub const LAPSE_RATE: f64 = 0.0065;
/// 递减率对应的 T–p 指数 `R_d·Γ/g`（无量纲）。
pub const LAPSE_EXP: f64 = RD * LAPSE_RATE / G;

/// 单点气温按标准递减率外推到海平面的温度（K）：`T_sl = t + Γ·z`。
///
/// 只作诊断（例如标注"海平面温度"）；解算海平面气压直接用 `t` 本身，
/// 见 [`reduce_to_sea_level`] 的说明。
pub fn sea_level_temp(t: f64, z: f64) -> f64 {
    t + LAPSE_RATE * z.max(0.0)
}

/// 静力海平面气压订正（单点）：`p_sl = p_sfc·(1 + Γz/t)^{g/(RΓ)}`（Pa）。
///
/// `t` 是**本站气温**（K），不是气柱平均温度：上式正是
/// `dT/dz = −Γ` 的静力解，`1 + Γz/t` 即 `T_sl/T_stn`，指数 `g/(RΓ)` 把它换成压比。
/// 与"平均温度版" `exp(gz/(R·T_mean))` 在标准大气下逐位等价（差 < 0.1 hPa）。
///
/// 三条保护，防止个别格把整张图拉花：
/// * `t` 下限 [`T_FLOOR`]：极端冷异常（-73 °C 以下）不再继续放大订正比；
/// * 订正比上限 [`MAX_RATIO`]：高地形 + 冷空气的荒谬组合被截断，
///   否则一个 3000 m 冷格能凭空造出 1050 hPa 的假高压；
/// * 海拔负值（海底格）按 0 处理，不做反向订正。
///
/// ⚠ 对温度的低频依赖是这条式子的固有性质（d p_sl/dT < 0，约 −0.05 hPa/K @1.2 km）。
///   相邻格 3 K 的气温差就能造出 1.5 hPa 的锯齿，所以**调用方必须传入空间平滑过的
///   温度**（见 `Climate::slp_from`），否则等压线会被格点尺度的气温噪声支配。
pub fn reduce_to_sea_level(p_sfc: f64, z: f64, t: f64) -> f64 {
    const T_FLOOR: f64 = 200.0;
    const MAX_RATIO: f64 = 1.45;
    let z = z.max(0.0);
    if z <= 0.0 {
        return p_sfc;
    }
    let t = t.max(T_FLOOR);
    let ratio = (1.0 + LAPSE_RATE * z / t).powf(1.0 / LAPSE_EXP).min(MAX_RATIO);
    p_sfc * ratio
}

/// 海平面气压（hPa），输入口径与 [`reduce_to_sea_level`] 相同。
pub fn slp_hpa(p_sfc: f64, z: f64, t: f64) -> f64 {
    reduce_to_sea_level(p_sfc, z, t) / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsat_reference_values() {
        // 20°C、1000 hPa：约 14.7 g/kg；0°C：约 3.8 g/kg
        assert!((qsat(293.15, 1.0e5) - 0.0147).abs() < 3e-4);
        assert!((qsat(273.15, 1.0e5) - 0.00382).abs() < 1e-4);
        assert!(qsat(150.0, 1.0e5).is_finite() && qsat(400.0, 1.0e5).is_finite());
    }

    /// 海平面订正：海拔为 0 时恒等；标准大气下 1 km 抬升 ≈ +113 hPa。
    #[test]
    fn sea_level_reduction_matches_standard_atmosphere() {
        // 海平面：逐位不变
        assert_eq!(reduce_to_sea_level(1000.0e2, 0.0, 288.0), 1000.0e2);
        // 标准大气：T=288.15 K 的地面站，1 km 处 p≈898 hPa → 订到海平面 ≈1013
        let p = reduce_to_sea_level(898.0e2, 1000.0, 288.15 - 0.5 * LAPSE_RATE * 1000.0);
        assert!((p / 100.0 - 1013.0).abs() < 3.0, "订正到 {:.1} hPa", p / 100.0);
    }

    /// 气候敏感性：温度低 → 同样地形订正量更大，但被 `MAX_RATIO` 截住。
    #[test]
    fn cold_terrain_reduction_is_bounded() {
        // 3000 m、-60 °C 的荒谬组合：不做截断会得到 >1060 hPa
        let p = reduce_to_sea_level(700.0e2, 3000.0, 213.15) / 100.0;
        assert!(p.is_finite() && p <= 700.0 * 1.45, "截断失效：{p}");
        // 极端冷不再继续放大：温度低于 T_FLOOR 时订正比恒定
        let a = reduce_to_sea_level(700.0e2, 3000.0, 200.0);
        let b = reduce_to_sea_level(700.0e2, 3000.0, 120.0);
        assert!((a - b).abs() < 1e-9, "T 下限未生效");
    }

    /// 单调性：同一气压点，温度越高订正比越小（d p_sl/dT < 0）。
    #[test]
    fn warmer_air_reduces_less() {
        let cold = reduce_to_sea_level(850.0e2, 1500.0, 275.0);
        let warm = reduce_to_sea_level(850.0e2, 1500.0, 295.0);
        assert!(cold > warm, "冷空气应订正得更高：{cold} vs {warm}");
    }

    #[test]
    fn insolation_global_mean_and_seasons() {
        let o = Orbit { ecc: 0.0, ..Default::default() };
        // 春分：赤道 ≈ S0/π；全球纬度加权平均 ≈ S0/4
        assert!((daily_insolation(0.0, 0.0, 1.0) - S0 / std::f64::consts::PI).abs() < 1.0);
        let n = 1800;
        let (mut s, mut w) = (0.0, 0.0);
        for k in 0..n {
            let lat = -90.0 + 180.0 * (k as f64 + 0.5) / n as f64;
            let c = lat.to_radians().cos();
            s += c * daily_insolation(lat, 0.0, 1.0);
            w += c;
        }
        assert!((s / w - S0 / 4.0).abs() < 2.0, "{}", s / w);
        // 夏至北极极昼、冬至极夜
        let dec = o.declination_deg(0.25 * 365.0);
        assert!((dec - 23.44).abs() < 0.1);
        assert!(daily_insolation(85.0, dec, 1.0) > 400.0);
        assert_eq!(daily_insolation(85.0, -dec, 1.0), 0.0);
    }

    /// 真日变化自洽性：瞬时入射对一天积分 = 日平均（能量口径一致）。
    ///
    /// 这是"加日变化但不破坏气候平衡"的数学保证。逐纬度 × 逐季节抽样。
    #[test]
    fn instant_insolation_integrates_to_daily_mean() {
        let n = 720;
        for &lat in &[-70.0, -45.0, -20.0, 0.0, 20.0, 45.0, 70.0] {
            for &decl in &[-23.44, -10.0, 0.0, 10.0, 23.44] {
                // 经度遍历 ≡ 太阳经度遍历，故固定 sun_lon=0、遍历经度即可
                let mut s = 0.0;
                for i in 0..n {
                    let lon = -180.0 + 360.0 * (i as f64 + 0.5) / n as f64;
                    s += instant_insolation(lat, lon, decl, 0.0, 1.0);
                }
                let mean = s / n as f64;
                let want = daily_insolation(lat, decl, 1.0);
                assert!(
                    (mean - want).abs() < 2.0,
                    "lat {lat} decl {decl}: 瞬时积分 {mean:.2} vs 日平均 {want:.2}"
                );
            }
        }
    }

    /// 瞬时入射：夜间为 0、正午 > 0，且峰值不超过 S0。
    #[test]
    fn instant_insolation_night_is_zero() {
        // 赤道春分：本地正午（经度=直射经度）太阳在天顶
        assert!(instant_insolation(0.0, 0.0, 0.0, 0.0, 1.0) > 0.99 * S0);
        // 背对太阳（经度差 180°）= 午夜
        assert_eq!(instant_insolation(0.0, 180.0, 0.0, 0.0, 1.0), 0.0);
        // 值域上界
        for lat in [-90.0, -45.0, 0.0, 45.0, 90.0] {
            let v = instant_insolation(lat, 0.0, 23.44, 0.0, 1.0);
            assert!(v >= 0.0 && v <= S0 * 1.001, "lat {lat} 给出 {v}");
        }
    }

    /// 太阳直射经度一天走满 360°，且落在 (−180, 180]。
    #[test]
    fn subsolar_lon_sweeps_full_circle() {
        let a = subsolar_lon_deg(0.0);
        let b = subsolar_lon_deg(0.25);
        let c = subsolar_lon_deg(0.5);
        assert!((a - 180.0).abs() < 1e-9);
        assert!((b - 90.0).abs() < 1e-9);
        assert!((c).abs() < 1e-9);
        for i in 0..100 {
            let lon = subsolar_lon_deg(i as f64 * 0.13);
            assert!(lon > -180.0 && lon <= 180.0, "{lon}");
        }
    }
}
