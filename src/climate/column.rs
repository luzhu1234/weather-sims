//! 单列物理驱动：云 → 辐射 → 地表 → 边界层 → 对流 → 大尺度凝结 → 降水落地。
//! 纯函数式单列，不碰全球数组，便于多线程并行与单列测试。

use super::moist::{self, sig_c};
use super::pbl::{self, PblIn};
use super::radiation::{radiate, RadIn, RadParams};
use super::surface::{self, Atm, Rad, Sfc};
use super::thermo::*;
use crate::model::sigma::NL;

#[derive(Clone)]
pub struct Col {
    pub ps: f64,
    pub t: [f64; NL],
    pub q: [f64; NL],
    pub u: [f64; NL],
    pub v: [f64; NL],
    pub sfc: Sfc,
    /// 降水 / 对流降水的一日指数滑动平均 mm/日
    pub p_ema: f64,
    pub c_ema: f64,
}

#[derive(Clone, Copy)]
pub struct Forc {
    pub lat: f64,
    /// 日平均大气顶入射 W/m²
    pub insol: f64,
    /// 次网格地形阻尼率 1/s
    pub oro: f64,
    pub dt: f64,
    /// 陆地占比 0–1（用于海陆通量系数连续过渡：0 = 纯海洋，1 = 纯陆地）。
    ///
    /// ⚠ 以前用 `c.sfc.land` 布尔值在 0.5 处一刀切：海岸线两侧
    ///   `(ch, cd)` 从 (2.0e-3, 4.0e-3) 突跳到 (1.2e-3, 1.5e-3)，在
    ///   `land_frac` 跨过 0.5 的格边上人为造出系数跳变。改用占比线性
    ///   过渡后，0/1 端点与旧值逐位一致，中间值是连续混合。
    pub landf: f64,
}

#[derive(Clone, Default)]
pub struct Diag {
    /// 瞬时降水 / 其中对流 / 其中降雪，mm/日
    pub precip: f64,
    pub conv: f64,
    pub snow: f64,
    pub cl: [f64; NL],
    /// [低, 中, 高, 总] 云覆盖
    pub cover: [f64; 4],
    pub olr: f64,
    pub sw_abs: f64,
    pub t2m: f64,
    /// 蒸发 mm/日
    pub evap: f64,
    // ---- 分环节增量（`WX_PHYSDIAG` 噪声归因用；关闭时不写，保持 0）----
    /// 辐射对 t 的增量（K，已乘 dt）
    pub t_rad: [f64; NL],
    /// PBL 混合对 t / q 的增量
    pub t_pbl: [f64; NL],
    pub q_pbl: [f64; NL],
    /// 对流调整（Betts-Miller）对 t / q 的增量
    pub t_conv: [f64; NL],
    pub q_conv: [f64; NL],
    /// 大尺度凝结对 t / q 的增量
    pub t_cond: [f64; NL],
    pub q_cond: [f64; NL],
    /// 地表温度增量（K）
    pub ts_inc: f64,
}

/// 分环节物理增量诊断（`WX_PHYSDIAG=1` 时由 `Climate::physics` 累计）。
///
/// 每步、每层，把各环节增量场的**邻格差 rms**（`inc − 四邻平均`）累加：
/// 谁在注入网格尺度噪声，就看谁的 rms 大。环节顺序：
/// `0=t_rad 1=t_pbl 2=q_pbl 3=t_conv 4=q_conv 5=t_cond 6=q_cond 7=ts_inc(仅层0)`。
#[derive(Clone, Default)]
pub struct PhysDiag {
    pub steps: u64,
    /// `[层][环节]` 累计的 rms（每步累加，报告时除以 steps）。
    pub acc: Vec<[f64; 8]>,
}

impl PhysDiag {
    pub fn report(&self) -> String {
        const NAMES: [&str; 8] = ["t_rad", "t_pbl", "q_pbl", "t_conv", "q_conv", "t_cond", "q_cond", "ts_inc"];
        if self.steps == 0 || self.acc.is_empty() {
            return String::from("(phys_diag 未启用)\n");
        }
        let mut s = format!("物理分环节增量诊断（{} 步，邻格差 rms 平均）\n", self.steps);
        s.push_str(&format!("{:>3} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}\n",
            "层", "σ", "", "", "", "", "", "", "", ""));
        s.push_str(&format!("{:>3} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}\n",
            "", "", NAMES[0], NAMES[1], NAMES[2], NAMES[3], NAMES[4], NAMES[5], NAMES[6], NAMES[7]));
        let n = self.steps as f64;
        for (l, row) in self.acc.iter().enumerate() {
            let entries: String = row
                .iter()
                .map(|&v| format!("{:>10.2e} ", v / n))
                .collect::<Vec<_>>()
                .join("");
            s.push_str(&format!("{:>3} {:>5.2} {}\n", l, (l as f64 + 0.5) / NL as f64, entries));
        }
        s
    }
}

/// 降雪占比：低层气温 0.5°C 以下渐变到全雪，3.5°C 以上全雨。
fn snow_frac(t_low: f64) -> f64 {
    ((T0 + 3.5 - t_low) / 3.0).clamp(0.0, 1.0)
}

/// 物理环节开关（诊断用）。默认全开。
///
/// ⚠ 实测踩坑：原实现每次调用都执行 `std::env::var(name)`，而 `step_column`
///   里有 5 处开关判断，于是每个格点每步物理都做 5 次环境变量查询。
///   96×48 下就是 4608×5×144 ≈ 330 万次/模式日 —— 光这一项就占了物理总耗时的
///   **60%**（微基准：分项相加 6.4 µs，step_column 实测 16.0 µs）。
///   改为进程内 OnceLock 缓存，只在首次调用时读环境。
fn flag(name: &'static str) -> bool {
    use std::sync::OnceLock;
    static RAD: OnceLock<bool> = OnceLock::new();
    static PBL: OnceLock<bool> = OnceLock::new();
    static CONV: OnceLock<bool> = OnceLock::new();
    static COND: OnceLock<bool> = OnceLock::new();
    static SFC: OnceLock<bool> = OnceLock::new();
    let cell = match name {
        "WX_NORAD" => &RAD,
        "WX_NOPBL" => &PBL,
        "WX_NOCONV" => &CONV,
        "WX_NOCOND" => &COND,
        "WX_NOSFC" => &SFC,
        _ => return false,
    };
    *cell.get_or_init(|| std::env::var(name).map(|v| v == "1").unwrap_or(false))
}

/// 海陆通量系数连续过渡开关（默认**关**；实测略负，见 MEMORY 2026-12-19。
/// `WX_LANDBLEND=1` 开启对照）。
fn land_blend() -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("WX_LANDBLEND").map(|v| v == "1").unwrap_or(false))
}

pub fn step_column(c: &mut Col, f: &Forc, rp: &RadParams) -> Diag {
    let mut d = Diag::default();
    let dt = f.dt;
    let cl = moist::clouds(&c.t, &c.q, c.ps, c.c_ema);
    d.cl = cl;
    d.cover = moist::cover(&cl);
    let alb = surface::albedo(&c.sfc, f.lat);
    let ts_rad = surface::rad_temp(&c.sfc);
    let r = radiate(rp, &RadIn {
        ps: c.ps, t: &c.t, q: &c.q, cl: &cl, ts: ts_rad, lat_deg: f.lat, insol: f.insol, alb,
    });
    if !flag("WX_NORAD") {
        for l in 0..NL {
            let inc = r.heat[l] * dt;
            c.t[l] += inc;
            d.t_rad[l] = inc;
        }
    }
    d.olr = r.olr;
    d.sw_abs = r.sw_abs;

    let wind = (c.u[NL - 1].powi(2) + c.v[NL - 1].powi(2)).sqrt();
    // 海陆通量系数：旧版按 `c.sfc.land` 布尔 0/1 一刀切；`WX_LANDBLEND` 默认开，
    // 按 `forc.landf`（0–1 陆占比）线性过渡，消除海岸线两侧的系数跳变。
    // 端点逐位一致：landf = 0 → (1.2e-3, 1.5e-3)，landf = 1 → (2.0e-3, 4.0e-3)。
    let (ch, cd) = if land_blend() {
        let w = f.landf.clamp(0.0, 1.0);
        let (cho, cdo) = (1.2e-3, 1.5e-3);
        let (chl, cdl) = (2.0e-3, 4.0e-3);
        ((1.0 - w) * cho + w * chl, (1.0 - w) * cdo + w * cdl)
    } else if c.sfc.land {
        (2.0e-3, 4.0e-3)
    } else {
        (1.2e-3, 1.5e-3)
    };
    let atm = Atm { ps: c.ps, t: c.t[NL - 1], q: c.q[NL - 1], wind, ch, dt };
    let rad = Rad { sw_dn: r.sw_dn, lw_dn: r.lw_down };
    let ts0 = c.sfc.ts;
    let out = if flag("WX_NOSFC") {
        surface::Out::default()
    } else if c.sfc.land {
        surface::land_step(&mut c.sfc, rad, &atm)
    } else {
        surface::ocean_step(&mut c.sfc, rad, &atm, f.lat)
    };
    d.ts_inc = c.sfc.ts - ts0;
    let rho = c.ps / (RD * c.t[NL - 1]);
    let inp = PblIn { ps: c.ps, cm: rho * cd * wind.max(1.0), oro: f.oro, h: out.h, e: out.e };
    // PBL 的饱和截断会产生凝结水，计入降水（质量守恒）
    let p_pbl = if flag("WX_NOPBL") {
        0.0
    } else {
        let (t0, q0) = (c.t, c.q);
        let cond_kg = pbl::mix(&inp, &mut c.t, &mut c.q, &mut c.u, &mut c.v, dt);
        for l in 0..NL {
            d.t_pbl[l] = c.t[l] - t0[l];
            d.q_pbl[l] = c.q[l] - q0[l];
        }
        cond_kg * c.ps / (G * NL as f64) / dt
    };
    d.evap = out.e * 86400.0;
    let p_conv = if flag("WX_NOCONV") {
        0.0
    } else {
        let (t0, q0) = (c.t, c.q);
        let r = moist::betts_miller(&mut c.t, &mut c.q, c.ps, dt);
        for l in 0..NL {
            d.t_conv[l] = c.t[l] - t0[l];
            d.q_conv[l] = c.q[l] - q0[l];
        }
        r
    };
    let p_ls = if flag("WX_NOCOND") {
        0.0
    } else {
        let (t0, q0) = (c.t, c.q);
        let r = moist::large_scale(&mut c.t, &mut c.q, c.ps, dt);
        for l in 0..NL {
            d.t_cond[l] = c.t[l] - t0[l];
            d.q_cond[l] = c.q[l] - q0[l];
        }
        r
    };
    let p_tot = p_conv + p_ls + p_pbl;
    let sf = snow_frac(c.t[NL - 1]);
    surface::precip_to_land(&mut c.sfc, p_tot * (1.0 - sf), p_tot * sf, dt);
    d.precip = p_tot * 86400.0;
    d.conv = p_conv * 86400.0;
    d.snow = p_tot * sf * 86400.0;
    let w = 1.0 - (-dt / 86400.0).exp();
    c.p_ema += w * (d.precip - c.p_ema);
    c.c_ema += w * (d.conv - c.c_ema);

    // 2 m 气温：最低层气温沿 6.5 K/km 订正到 2 m。
    // ⚠ 实测踩坑：旧版再与地表辐射温度 `rad_temp` 各取一半，陆面上地表辐射温度
    //   比 2 m 空气高 8–10 K，等于凭空给陆地加 4–5 K（全局偏暖 4 °C 的主因之一）。
    //   2 m 气温的定义就是近地面空气温度，不该掺地表皮温。
    let z_low = RD * c.t[NL - 1] / G * (1.0 / sig_c(NL - 1)).ln();
    d.t2m = c.t[NL - 1] + 0.0065 * (z_low - 2.0);
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ocean_col(ts: f64) -> Col {
        let mut t = [0.0; NL];
        let mut q = [0.0; NL];
        for l in 0..NL {
            t[l] = (ts * sig_c(l).powf(0.19)).max(215.0);
            q[l] = 0.7 * qsat(t[l], 1.0e5 * sig_c(l));
        }
        let sfc = Sfc { land: false, ts, ti: 271.35, ice: 0.0, soil: 75.0, snow: 0.0, alb: 0.0, tsdeep: ts };
        Col { ps: 1.0e5, t, q, u: [5.0; NL], v: [0.0; NL], sfc, p_ema: 0.0, c_ema: 0.0 }
    }

    #[test]
    fn tropical_ocean_column_stays_physical() {
        let mut c = ocean_col(300.0);
        let f = Forc { lat: 5.0, insol: 420.0, oro: 0.0, dt: 600.0, landf: 0.0 };
        let rp = RadParams::default();
        let mut rain = 0.0;
        for _ in 0..2000 {
            let d = step_column(&mut c, &f, &rp);
            rain += d.precip;
            assert!(d.olr.is_finite() && d.t2m > 250.0 && d.t2m < 330.0, "t2m {}", d.t2m);
        }
        assert!(c.t.iter().all(|&t| t > 150.0 && t < 340.0));
        assert!(c.q.iter().all(|&q| (0.0..0.05).contains(&q)));
        assert!(c.sfc.ts > 285.0 && c.sfc.ts < 315.0, "SST {}", c.sfc.ts);
        assert!(rain > 0.0, "热带湿柱应有降水");
    }

    #[test]
    fn polar_night_land_cools_and_snows() {
        let mut c = ocean_col(250.0);
        c.sfc.land = true;
        c.sfc.ts = 255.0;
        let f = Forc { lat: 75.0, insol: 0.0, oro: 0.0, dt: 600.0, landf: 1.0 };
        let rp = RadParams::default();
        for _ in 0..1000 {
            step_column(&mut c, &f, &rp);
        }
        assert!(c.sfc.ts < 255.0 && c.sfc.ts > 180.0, "ts {}", c.sfc.ts);
        assert!(c.t.iter().all(|t| t.is_finite()));
    }
}
