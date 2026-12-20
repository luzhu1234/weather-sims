//! 地表：陆面（土壤水桶 + 积雪 + 能量平衡）、海洋混合层 + 海冰、体块通量。

use super::thermo::*;

pub const SOIL_MAX: f64 = 150.0; // 土壤持水上限 kg/m²
pub const SNOW_MAX: f64 = 3000.0; // 积雪上限 kg/m²，超出按冰川流失
/// 陆面**深层**热容 J/m²/K（约 2 m 土层）：负责季节响应，日内几乎不动。
///
/// 原来单层陆面只有这一个热容，同时兼顾昼夜与季节——结果昼夜摆动被压到 ~1.7 K
/// （真实陆地 8–13 K）。现在改成两层（见 `C_SKIN`/`G_COUP`），深层仍是它。
pub const C_LAND: f64 = 8.0e6;
/// 陆面**表皮**热容 J/m²/K（约 0.1–0.15 m 有效土层）：响应日照、产生日变化。
pub const C_SKIN: f64 = 3.0e5;
/// 表皮↔深层地热耦合系数 W/m²/K。表皮吸收净辐射后一部分漏给深层，
/// 于是日内摆 8–13 K 而深层一天几乎不变、季节照常。
pub const G_COUP: f64 = 6.0;
/// 海洋混合层热容：25 m 等效层（地球 20–50 m，取偏小值让平衡时间常数 ≈7 年，
/// 否则 40 m 层要数百年才能到平衡，短积分只能看到"永远偏冷"的瞬态）。
pub const C_OCEAN: f64 = 1025.0 * 3990.0 * 25.0;
pub const T_FRZ: f64 = 271.35; // 海水冰点
const RHO_ICE: f64 = 917.0;
const K_ICE: f64 = 2.0; // 海冰导热 W/m/K
const C_ICE: f64 = 2.0e5; // 冰面薄层热容 J/m²/K
const H_MIN: f64 = 0.3; // 局地冰厚下限 m（决定冰盖率随体积的饱和速度）

#[derive(Clone, Copy, Debug)]
pub struct Sfc {
    pub land: bool,
    /// 陆面温度，或海表温度 SST
    pub ts: f64,
    /// 冰面温度（仅海冰）
    pub ti: f64,
    /// 格点平均冰体积 m
    pub ice: f64,
    /// 土壤水 kg/m²
    pub soil: f64,
    /// 雪水当量 kg/m²
    pub snow: f64,
    /// 该格的**干地反照率**（地表类型底色，见 `biome_base`）。
    ///
    /// 只对陆地有意义；海洋不读它。它是"地表类型"的唯一载体：
    /// 雨林 0.13 / 温带 0.16 / 苔原 0.20 / 沙漠 0.30–0.36 / 高原裸岩 0.28。
    /// 实际反照率还要叠土壤湿度与积雪（`land_albedo_b`），所以这里不是最终值。
    ///
    /// ⚠ 不进存档：`SfcState` 没有这个字段，读档时由 `Climate::refresh_biome`
    ///   用纬度 + 地形 + 大陆性重算。这样存档版本不用动（`mapsave::VERSION` 仍是 3），
    ///   而且改这套表不需要作废旧存档。
    pub alb: f64,
    /// 陆面**深层**温度（仅陆地，force-restore 的第二层）。
    ///
    /// `ts` 现在是**表皮**温度（薄层，日内摆 8–13 K）；整季的冷/暖由这一层承载。
    /// 净辐射先加热表皮 `ts`，表皮再以 `G_COUP·(ts−tsdeep)` 漏热给深层。
    ///
    /// ⚠ 不进存档（同 `alb` 的理由）：读档时置为 = `ts`，几小时内自平衡。
    ///   海洋格此值不读（用 `ti`/`ts` 双瓦片），保持 0。
    pub tsdeep: f64,
}

/// 冰盖率：体积小时线性增长，体积大时饱和为 1，局地厚度 = ice/cover ≥ H_MIN。
pub fn ice_cover(ice: f64) -> f64 {
    1.0 - (-ice / H_MIN).exp()
}

/// 陆地干地反照率的"无信息兜底"值（没有逐格地表类型时使用）。
pub const ALB_LAND_DEFAULT: f64 = 0.30;
/// 雪面反照率（积雪饱和时地表趋向它）。
pub const ALB_SNOW: f64 = 0.78;

/// 陆地反照率：**干地底色按地表类型给定**，再叠土壤湿度与积雪。
///
/// `base` 是该格的干地反照率（由 `Climate::refresh_biome` 按干燥度/大陆性/
/// 高寒裸岩给出，见那里的说明）：热带雨林 ≈0.13、温带植被 ≈0.17、草原 ≈0.20、
/// 沙漠 ≈0.36。湿度把裸土压暗（湿土 < 干土），积雪把一切推向 `ALB_SNOW`。
///
/// ⚠ 这里湿度的压暗量是 0.06（旧公式是 0.12，且底色固定 0.30）。
///   收紧的理由：旧公式给沙漠 0.18（偏暗 0.2），是方向性错误——沙漠反照率
///   高恰恰是撒哈拉维持自身干旱的机制之一（Charney 1975 的正反馈）。
pub fn land_albedo_b(base: f64, s: &Sfc) -> f64 {
    let wet = (s.soil / SOIL_MAX).clamp(0.0, 1.0);
    let dry = (base - 0.06 * wet).clamp(0.05, 0.65);
    let sn = (s.snow / 50.0).min(1.0);
    dry + (ALB_SNOW - dry) * sn
}

/// 无地表类型信息时的陆地反照率（测例 / 微基准用）。
pub fn land_albedo(s: &Sfc) -> f64 {
    land_albedo_b(ALB_LAND_DEFAULT, s)
}

/// 无云海面反照率（日平均，随纬度升高增亮：太阳高度角小 + 波浪前向散射）。
pub fn ocean_albedo(lat_deg: f64) -> f64 {
    0.06 + 0.10 * (lat_deg / 90.0).powi(2)
}

pub fn ice_albedo(ti: f64) -> f64 {
    if ti > T0 - 1.0 { 0.55 } else { 0.65 }
}

/// 格点平均反照率（与逐瓦片吸收严格一致，线性混合）。
pub fn albedo(s: &Sfc, lat_deg: f64) -> f64 {
    if s.land {
        return land_albedo_b(s.alb, s);
    }
    let a = ice_cover(s.ice);
    (1.0 - a) * ocean_albedo(lat_deg) + a * ice_albedo(s.ti)
}

/// 干地反照率底色的理想化气候学表（没有植被/土地覆盖数据集，用"纬度带 + 大陆性
/// + 海拔"参数化）。返回该格**无雪无湿**时的反照率。
///
/// * `lat_deg` 纬度（°），`elev_m` 海拔（m，仅陆地），
/// * `interior` 0–1：局部陆地占比平滑值（1 = 大陆腹地，0 = 海岸/岛）。
///
/// 取值依据（Henderson-Sellers & Wilson 1983 / 典型地表反照率表，日平均）：
/// 雨林 0.12–0.14、阔叶/混交林 0.15–0.18、草原 0.20–0.25、农田 0.18、
/// 沙漠 0.30–0.40、苔原 0.18–0.22、高山裸岩 0.20–0.28。
///
/// 干旱带的形状来自副热带下沉带（哈得来环流下沉支，15°–35°），
/// 乘以大陆性——海滨即使在同一纬度也偏湿（海风 + 水汽供应）。
/// ⚠ 这是**统计形态**，不是地理真值：程序生成的地形没有真实大陆分布，
///   所以不能硬编码撒哈拉/戈壁的位置。真正要的是"内陆副热带亮、海岸热带暗"
///   这种统计差异，让沙漠—反照率正反馈（Charney 1975）有机会出现。
pub fn biome_base(lat_deg: f64, elev_m: f64, interior: f64) -> f64 {
    let alat = lat_deg.abs();
    // 副热带干旱带：|lat| 在 15–35 之间最强，10 以下与 45 以上归零
    let rise = ((alat - 10.0) / 8.0).clamp(0.0, 1.0);
    let fall = ((45.0 - alat) / 8.0).clamp(0.0, 1.0);
    let belt = rise * fall;
    // 大陆性：海岸 0.25 起步，腹地 1.0（海岸线自带水汽，不会成沙漠）
    let cont = (0.25 + 0.75 * interior.clamp(0.0, 1.0)).min(1.0);
    let aridity = (belt * cont).clamp(0.0, 1.0);

    // 湿润植被带底色：热带最暗（常绿、叶面低反射），向极地渐亮（灌木/苔原）
    let veg = if alat < 23.0 {
        0.13
    } else if alat < 50.0 {
        0.16
    } else if alat < 65.0 {
        0.15
    } else {
        0.19
    };
    let mut base = veg + (0.36 - veg) * aridity;

    // 高海拔裸岩：树线以上无植被，反照率收敛到碎石/裸岩值。
    // ⚠ 用"收敛"而不是"加一个增量"：加法在沙漠高原上会把 0.36 再往上推，
    //   实际 3000 m 以上不管是草原还是沙漠都是裸岩，应该统一到 0.26 附近。
    let rock = ((elev_m - 1200.0) / 1300.0).clamp(0.0, 1.0);
    base += (0.26 - base) * rock;
    base.clamp(0.10, 0.40)
}
/// 长波等效辐射温度：冰与海水按面积混合的四次方平均。
pub fn rad_temp(s: &Sfc) -> f64 {
    if s.land {
        return s.ts;
    }
    let a = ice_cover(s.ice);
    ((1.0 - a) * s.ts.powi(4) + a * s.ti.powi(4)).powf(0.25)
}

/// 大气低层状态与体块交换参数。
#[derive(Clone, Copy)]
pub struct Atm {
    pub ps: f64,
    pub t: f64,
    pub q: f64,
    pub wind: f64,
    /// 热量 / 水汽交换系数（无量纲 Ch），动量 Cd 另算
    pub ch: f64,
    pub dt: f64,
}

/// 体块通量及其对地表温度的导数：(感热 W/m², 蒸发 kg/m²/s, dH/dTs, dE/dTs)。
pub fn bulk(ts: f64, beta: f64, a: &Atm) -> (f64, f64, f64, f64) {
    let rho = a.ps / (RD * a.t);
    // 最低层中心 σ=(NL−½)/NL，把层温干绝热订正到地表气压后再与 Ts 比较。
    // ⚠ 不订正的话感热通量系统性偏差 Δ≈3.7 K × ρ·cp·Ch·V ≈ 35 W/m²。
    let sig_low = (crate::model::sigma::NL as f64 - 0.5) / crate::model::sigma::NL as f64;
    let th_atm = a.t * sig_low.powf(-RD / CP);
    let v = a.wind.max(1.0);
    let h = rho * CP * a.ch * v * (ts - th_atm);
    let dh = rho * CP * a.ch * v;
    let qs = qsat(ts, a.ps);
    let e = rho * a.ch * v * beta * (qs - a.q);
    let de = rho * a.ch * v * beta * dqsat_dt(ts, a.ps);
    (h, e, dh, de)
}

/// 表面能量通量输入：地表向下短波（未乘 (1−α)）、向下长波。
#[derive(Clone, Copy)]
pub struct Rad {
    pub sw_dn: f64,
    pub lw_dn: f64,
}

/// 地表对大气的输出：感热、蒸发、融化量（kg/m²，仅供诊断）。
#[derive(Clone, Copy, Default)]
pub struct Out {
    pub h: f64,
    pub e: f64,
    pub snowmelt: f64,
}
/// 半隐式地表能量方程的一步解：dT = F·dt / (C - dF·dt)。
/// ⚠ 实测踩坑：`dF·dt` 不是无量纲小量。C_ICE 只有 2e5 J/(m²·K)（≈10 cm 冰），
///   大风时体块通量导数 dh = ρcₚCh·V 可达数×10² W/(m²·K)，dF·dt 超过 C 后分母变负，
///   一次步进就符号翻转 → 冰面温度正反馈发散（96×48 第 110 天 OLR 冲到 2180 W/m²，
///   48×24 因为风小一直没触发）。这里把隐式增益钳在 0.9C，保证分母恒正、步进单调。
///   物理上等价于"这一小步内最多把地表拉向平衡温度 90%"，不改变平衡解。
#[inline]
fn implicit_dt(f: f64, df: f64, c: f64, dt: f64) -> f64 {
    let gain = (-df * dt).min(0.9 * c);
    f * dt / (c + gain)
}

/// 陆面一步（两层 force-restore）：表皮吸收净辐射 → 漏热给深层；积雪融化 → 蒸发。
///
/// 为什么要两层：单层（只用 `C_LAND`=2 m 土层）把日内摆动压到 ~1.7 K，而真实
/// 陆地日较差 8–13 K。物理上日照只加热最上几厘米，几个月才传到 2 m 深。
/// 所以 `ts` 当**表皮**（`C_SKIN`，薄），另设 `tsdeep`（`C_LAND`，厚）承载季节。
/// 表皮以 `G_COUP·(ts−tsdeep)` 与深层交换，日内摆动因此既真实又不会漂移。
pub fn land_step(s: &mut Sfc, rad: Rad, a: &Atm) -> Out {
    let beta = if s.snow > 1.0 { 1.0 } else { (s.soil / SOIL_MAX).clamp(0.0, 1.0) };
    let lat_heat = if s.snow > 1.0 || s.ts < T0 { LS } else { LV };
    let (h, e, dh, de) = bulk(s.ts, beta, a);
    // 表皮净通量：辐射 − 长波 − 湍流 − 潜热 − 漏给深层的热流
    let surf = SIGMA_SB * s.ts.powi(4);
    let leak = G_COUP * (s.ts - s.tsdeep);
    let f = rad.sw_dn * (1.0 - land_albedo_b(s.alb, s)) + rad.lw_dn - surf - h - lat_heat * e - leak;
    // 对表皮温度求导：−4σT³ − dh − L·de − G
    let df = -4.0 * SIGMA_SB * s.ts.powi(3) - dh - lat_heat * de - G_COUP;
    let dts = implicit_dt(f, df, C_SKIN, a.dt);
    let mut ts = s.ts + dts;
    let (h_new, e_new) = (h + dh * dts, e + de * dts);
    let mut melt = 0.0;
    if s.snow > 0.0 && ts > T0 {
        let excess = (ts - T0) * C_SKIN;
        melt = (excess / LF).min(s.snow);
        ts -= melt * LF / C_SKIN;
    }
    // 深层：接收从表皮漏下的那一份（用新表皮温度重算，能量近似守恒），
    // 自身无辐射收支 → 只被这一项缓慢加热/冷却。
    let leak_new = G_COUP * (ts - s.tsdeep);
    s.tsdeep += leak_new * a.dt / C_LAND;
    s.snow -= melt;
    s.soil += melt;
    // 蒸发 / 升华：可用水量封顶，负值（凝露）并入土壤
    let want = e_new * a.dt;
    let got = if want > 0.0 { want.min(s.snow + s.soil) } else { want };
    let from_snow = got.max(0.0).min(s.snow);
    s.snow -= from_snow;
    s.soil -= got - from_snow;
    s.soil = s.soil.clamp(0.0, SOIL_MAX);
    s.snow = s.snow.clamp(0.0, SNOW_MAX);
    s.ts = ts.clamp(180.0, 345.0);
    s.tsdeep = s.tsdeep.clamp(160.0, 345.0);
    Out { h: h_new, e: got / a.dt, snowmelt: melt }
}

/// 降水落地：陆地雨入土壤、雪入积雪（超限即径流 / 冰川流失）。海洋忽略淡水通量。
pub fn precip_to_land(s: &mut Sfc, rain: f64, snow: f64, dt: f64) {
    if s.land {
        s.soil = (s.soil + rain * dt).min(SOIL_MAX);
        s.snow = (s.snow + snow * dt).min(SNOW_MAX);
    }
}
/// 海洋一步：开阔水 + 海冰双瓦片。冰内导热的热量由冰底冻结潜热承担，不消耗混合层；
/// SST 低于冰点时多余冷却转成霜冰，高于冰点且有冰时多余热量侧向融冰。
pub fn ocean_step(s: &mut Sfc, rad: Rad, a: &Atm, lat_deg: f64) -> Out {
    let cov = ice_cover(s.ice);
    let (h_w, e_w, _, _) = bulk(s.ts, 1.0, a);
    let f_w = rad.sw_dn * (1.0 - ocean_albedo(lat_deg)) + rad.lw_dn
        - SIGMA_SB * s.ts.powi(4) - h_w - LV * e_w;
    let (mut h_i, mut e_i, mut cond, mut melt_top) = (0.0, 0.0, 0.0, 0.0);
    if cov > 1e-4 {
        let hi = (s.ice / cov).max(H_MIN);
        let (h, e, dh, de) = bulk(s.ti, 1.0, a);
        let f = rad.sw_dn * (1.0 - ice_albedo(s.ti)) + rad.lw_dn - SIGMA_SB * s.ti.powi(4)
            - h - LS * e + K_ICE * (T_FRZ - s.ti) / hi;
        let df = -4.0 * SIGMA_SB * s.ti.powi(3) - dh - LS * de - K_ICE / hi;
        let dti = implicit_dt(f, df, C_ICE, a.dt);
        let mut ti = s.ti + dti;
        (h_i, e_i) = (h + dh * dti, e + de * dti);
        if ti > T0 {
            melt_top = (ti - T0) * C_ICE / (RHO_ICE * LF);
            ti = T0;
        }
        // ⚠ 实测踩坑：ti 原来完全没有限幅（ts 有 180–345 钳制，ti 没有）。
        //   一旦发散就是 OLR 数千 W/m² 的假象。保险起见与 ts 同口径钳制。
        s.ti = ti.clamp(150.0, T0);
        cond = K_ICE * (T_FRZ - ti) / hi;
    }
    let q_oi = 100.0 * (s.ts - T_FRZ).max(0.0);
    let grow = cov * ((cond - q_oi) / (RHO_ICE * LF) * a.dt - melt_top);
    s.ice = (s.ice + grow).max(0.0);
    let mut ts = s.ts + a.dt / C_OCEAN * ((1.0 - cov) * f_w - cov * q_oi);
    if ts < T_FRZ {
        s.ice += (T_FRZ - ts) * C_OCEAN / (RHO_ICE * LF);
        ts = T_FRZ;
    } else if s.ice > 0.0 {
        let m = (s.ice).min((ts - T_FRZ) * C_OCEAN / (RHO_ICE * LF));
        s.ice -= m;
        ts -= m * RHO_ICE * LF / C_OCEAN;
    }
    if s.ice < 1e-6 {
        s.ice = 0.0;
        s.ti = T_FRZ;
    }
    s.ts = ts.clamp(T_FRZ, 345.0);
    Out { h: (1.0 - cov) * h_w + cov * h_i, e: (1.0 - cov) * e_w + cov * e_i, snowmelt: 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atm(t: f64) -> Atm {
        Atm { ps: 1.0e5, t, q: 0.002, wind: 5.0, ch: 1.5e-3, dt: 600.0 }
    }

    fn mk(land: bool, ts: f64) -> Sfc {
        Sfc { land, ts, ti: T_FRZ, ice: 0.0, soil: 75.0, snow: 0.0, alb: ALB_LAND_DEFAULT, tsdeep: ts }
    }

    /// 两层陆面：日照把**表皮**摆出 10 K 量级的日较差，而**深层**一天几乎不动。
    ///
    /// 这是"真日变化"的核心物理验证。若单层（大热容）则日较差被压到 ~2 K。
    #[test]
    fn diurnal_swing_is_skin_only_deep_stays_put() {
        let mut s = mk(true, 280.0);
        s.soil = 60.0;
        let a = atm(280.0);
        // 一天 = 144 步 × 600 s。白天给强日照、夜间给 0，模拟昼夜。
        let (mut lo, mut hi) = (1e9f64, -1e9f64);
        let deep0 = s.tsdeep;
        for step in 0..144 {
            // 白天 12 小时（前 72 步）给日照，入夜给 0
            let sw = if step < 72 { 700.0 } else { 0.0 };
            let rad = Rad { sw_dn: sw, lw_dn: 300.0 };
            land_step(&mut s, rad, &a);
            lo = lo.min(s.ts);
            hi = hi.max(s.ts);
        }
        let swing = hi - lo;
        assert!(swing > 6.0, "表皮日较差应 >6 K，实际 {swing:.1}");
        assert!(swing < 40.0, "表皮日较差不应失控，实际 {swing:.1}");
        // 深层一天变化应远小于表皮摆动
        let deep_drift = (s.tsdeep - deep0).abs();
        assert!(deep_drift < 1.0, "深层一天漂移应 <1 K，实际 {deep_drift:.2}");
    }

    #[test]
    fn warm_land_melts_snow_and_pins_surface() {        let mut s = mk(true, 272.0);
        s.snow = 20.0;
        let (soil0, snow0) = (s.soil, s.snow);
        let rad = Rad { sw_dn: 600.0, lw_dn: 300.0 };
        for _ in 0..30 {
            land_step(&mut s, rad, &atm(280.0));
            if s.snow > 0.0 {
                assert!(s.ts <= T0 + 1e-6, "雪未化完地表不得超过 0°C: {}", s.ts);
            }
        }
        assert!(s.snow < snow0 && s.soil > soil0 - 5.0);
    }

    #[test]
    fn cold_ocean_makes_ice_and_holds_freezing() {
        let mut s = mk(false, T_FRZ + 0.5);
        let rad = Rad { sw_dn: 0.0, lw_dn: 150.0 };
        for _ in 0..4000 {
            ocean_step(&mut s, rad, &atm(240.0), 75.0);
        }
        assert!(s.ice > 0.2, "极夜应结冰: {}", s.ice);
        assert!((s.ts - T_FRZ).abs() < 0.5);
        assert!(s.ti < T_FRZ + 1e-9 && s.ti > 200.0);
    }

    #[test]
    fn summer_sun_melts_ice_away() {
        let mut s = mk(false, T_FRZ);
        s.ice = 1.0;
        let rad = Rad { sw_dn: 450.0, lw_dn: 300.0 };
        for _ in 0..8000 {
            ocean_step(&mut s, rad, &atm(274.0), 75.0);
        }
        assert!(s.ice < 0.05, "夏季应融冰: {}", s.ice);
    }

    /// 地表类型底色：湿热带最暗、内陆副热带最亮、高海拔裸岩压到中间值。
    #[test]
    fn biome_albedo_ordering() {
        let jungle = biome_base(0.0, 100.0, 1.0);
        let temperate = biome_base(45.0, 200.0, 1.0);
        let desert = biome_base(25.0, 300.0, 1.0);
        let coast = biome_base(25.0, 100.0, 0.0);
        let alpine = biome_base(30.0, 3000.0, 1.0);
        assert!(jungle < 0.15, "热带雨林应 <0.15，得 {jungle}");
        assert!(temperate < 0.20, "温带应 <0.20，得 {temperate}");
        assert!(desert > 0.32, "内陆副热带沙漠应 >0.32，得 {desert}");
        assert!(coast < desert - 0.10, "同纬度海岸应明显暗于内陆：{coast} vs {desert}");
        assert!(alpine > 0.22 && alpine < 0.30, "高海拔裸岩 0.22–0.30，得 {alpine}");
        // 全部落在物理可接受区间
        for lat in -90..=90 {
            for e in [0.0, 800.0, 4000.0] {
                for it in [0.0, 0.5, 1.0] {
                    let b = biome_base(lat as f64, e, it);
                    assert!((0.10..=0.40).contains(&b), "lat{lat} e{e} it{it} → {b}");
                }
            }
        }
    }

    /// 湿度压暗、积雪提亮的单调性（地气正反馈的两端）。
    #[test]
    fn wet_dark_and_snow_bright() {
        let mut s = mk(true, 290.0);
        s.alb = 0.36; // 沙漠
        let dry = land_albedo_b(s.alb, &s);
        s.soil = SOIL_MAX;
        let wet = land_albedo_b(s.alb, &s);
        assert!(wet < dry, "湿土应更暗：干 {dry} vs 湿 {wet}");
        s.snow = 100.0;
        let snowy = land_albedo_b(s.alb, &s);
        assert!((snowy - ALB_SNOW).abs() < 1e-9, "积雪饱和应到 {ALB_SNOW}，得 {snowy}");
        // 原固定 0.30 的公式在干沙上明显偏暗
        assert!(dry > 0.32, "干沙反照率应 >0.32，得 {dry}");
    }
}
