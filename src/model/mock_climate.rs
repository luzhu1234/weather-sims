//! 开发用假气候内核：包一个真动力内核，叠加物理上"像样"的合成气候场。
//!
//! 只用于在真正的湿内核 `Climate` 落地之前开发、目测界面。所有气候量都是
//! "解析气候态（随日序和地表类型变化）+ 内核风场/涡度带来的天气扰动"，
//! 不满足任何守恒律，也不应拿它做物理结论。
//!
//! 约定（与真内核一致）：行 0 在北；年内日序 0 = 北半球春分；year_len = 365。

use super::{bilinear, Diag, DynCore, ProfileLevel, SeasonInfo, StateSample};
use crate::koppen;
use std::f64::consts::PI;

pub const YEAR: f64 = 365.0;
pub const TILT: f64 = 23.44;
/// 气候场重算的模式日间隔：太频繁浪费，太稀会让云场/气压场跳变
const REFRESH_DAYS: f64 = 0.25;
/// 历月长度（模式日），zone 分类用
const MONTH_DAYS: f64 = YEAR / 12.0;
/// 日历 1 月 1 日相对北半球春分（3 月 20 日前后）提前的天数：模式日序 = 日历日序 − 79
const EQUINOX_CAL_DAY: f64 = 79.0;

#[inline]
fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// exp(-x²/2σ²)
#[inline]
fn gauss(x: f64, sigma: f64) -> f64 {
    (-0.5 * (x / sigma) * (x / sigma)).exp()
}

/// 北半球夏至 = +1 的年周期因子（day 为模式日序，0 = 春分）
#[inline]
fn year_phase(day: f64) -> f64 {
    (2.0 * PI * day / YEAR).sin()
}

#[inline]
pub fn declination(day: f64) -> f64 {
    TILT * year_phase(day)
}

/// 单格的静态地表属性
#[derive(Clone, Copy)]
struct Cell {
    lat: f64,
    /// 陆地占比 0–1
    f: f64,
    /// 大范围陆地占比（约 ±12° 邻域），用来区分"大陆内部"与"海岛 / 沿岸"
    blur: f64,
    /// 该格以东一段距离内的陆地占比：>0 且本格是海 → 大陆西岸外海，副热带有层积云
    east: f64,
    /// 地表海拔 m（≥0）
    elev: f64,
    /// 格内海拔标准差 m
    std: f64,
}

/// 2 m 气温气候态 °C。
fn t2m_clim(c: &Cell, day: f64) -> f64 {
    // 陆地对太阳强迫响应快（滞后约 25 天），海洋慢（约 52 天）
    let lag = 52.0 - 27.0 * c.f;
    let x = year_phase(day - lag);
    // 热赤道随太阳南北移动，但幅度只有直射点的 1/4
    let s = (c.lat - 0.25 * TILT * x).to_radians().sin();
    let zonal = 27.0 - 29.0 * s.powi(2) - 11.0 * s.powi(4) - 12.0 * s.powi(8);
    // 季节振幅关于赤道奇对称；大陆内部远大于海洋
    let sl = c.lat.to_radians().sin();
    let g = sl.signum() * sl.abs().powf(1.3);
    let amp = 3.5 + (18.0 - 3.5) * c.f * (0.65 + 0.35 * c.blur);
    zonal + amp * x * g - 6.5 * c.elev / 1000.0
}

/// 降水气候态 mm/日（无天气扰动）。
fn precip_clim(c: &Cell, day: f64) -> f64 {
    let lat = c.lat;
    let alat = lat.abs();
    let sgn = lat.signum();
    // 辐合带：海上只跟随直射点的 0.25–0.3，大陆季风区追到 0.8
    let k = 0.28 + 0.52 * smoothstep(0.2, 0.8, c.blur);
    let itcz_lat = k * declination(day - 15.0);
    let width = 6.5 + 3.5 * c.blur;
    // 大陆深处水汽少，内陆热带雨林弱于沿海
    let inland = 1.0 - 0.45 * smoothstep(0.65, 0.97, c.blur);
    let p_itcz = 9.0 * gauss(lat - itcz_lat, width) * inland;
    // 中纬风暴带：冬半年更强，夏半年略向极地移动
    let xs = year_phase(day);
    let wf = 1.0 - 0.25 * sgn * xs;
    let storm_lat = 46.0 + 3.0 * sgn * xs;
    let storm_inland = 1.0 - 0.6 * smoothstep(0.55, 0.95, c.blur);
    let p_storm = 4.2 * wf * gauss(alat - storm_lat, 8.0) * storm_inland;
    // 副热带下沉区：陆地深处最干（沙漠），海上较弱
    let dry = gauss(alat - 26.0, 7.0) * (0.45 + 0.5 * c.blur);
    let mut p = (p_itcz + p_storm + 1.4) * (1.0 - 0.9 * dry);
    // 极地冷干
    p *= 1.0 - 0.6 * smoothstep(60.0, 80.0, alat);
    // 地形增强：粗糙度越大降水越多，3 km 以上空气变干又回落
    let rough = (c.std / 600.0).clamp(0.0, 1.5);
    p *= (1.0 + 0.7 * rough) * (1.0 - 0.5 * smoothstep(3000.0, 6000.0, c.elev));
    p.clamp(0.0, 30.0)
}

/// 海平面气压气候态 hPa（无天气扰动）。lon 单位度。
fn slp_clim(c: &Cell, lon: f64, day: f64) -> f64 {
    let lat = c.lat;
    let alat = lat.abs();
    let xs = year_phase(day);
    // 气压带随季节平移（约为直射点移动的 0.3）
    let sh = 0.3 * TILT * xs;
    let eq = -4.0 * gauss(lat - sh, 10.0);
    let hn = 10.0 * (1.0 + 0.25 * xs) * gauss(lat - (30.0 + sh), 8.0);
    let hs = 9.0 * (1.0 - 0.25 * xs) * gauss(lat - (-30.0 + sh), 8.0);
    let ln = -9.0 * (1.0 - 0.2 * xs) * gauss(lat - (62.0 + 0.2 * sh), 9.0);
    let ls = -26.0 * gauss(lat - (-64.0 + 0.2 * sh), 8.0);
    let polar = 3.0 * smoothstep(70.0, 85.0, alat);
    // 陆地热力：冬季冷高压、夏季热低压；副热带夏季热低压（季风低压）加强
    let xl = year_phase(day - 25.0);
    let sl = lat.to_radians().sin();
    let g = sl.signum() * sl.abs().powf(1.3);
    let heat_low = 1.0 + if lat > 0.0 { 1.5 * gauss(lat - 28.0, 8.0) } else { 0.0 };
    let taper = 1.0 - smoothstep(68.0, 80.0, alat);
    let cont = -0.9 * 16.0 * xl * g * smoothstep(0.35, 0.8, c.blur) * heat_low * taper;
    // 三波驻波：位置固定，振幅小，让等压线不至于是纯纬向直线
    let wave = 2.5 * (3.0 * lon.to_radians() + 0.6).sin() * (2.0 * lat.to_radians()).sin();
    1013.0 + eq + hn + hs + ln + ls + polar + cont + wave
}

/// 可分离箱式模糊：x 周期、y 钳制。半径单位为格。
fn box_blur(src: &[f64], nx: usize, ny: usize, rx: usize, ry: usize) -> Vec<f64> {
    let mut tmp = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let mut s = 0.0;
            for d in -(rx as i64)..=(rx as i64) {
                s += src[j * nx + (i as i64 + d).rem_euclid(nx as i64) as usize];
            }
            tmp[j * nx + i] = s / (2 * rx + 1) as f64;
        }
    }
    let mut out = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let mut s = 0.0;
            for d in -(ry as i64)..=(ry as i64) {
                let jj = (j as i64 + d).clamp(0, ny as i64 - 1) as usize;
                s += tmp[jj * nx + i];
            }
            out[j * nx + i] = s / (2 * ry + 1) as f64;
        }
    }
    out
}

/// 假气候内核。包一个真动力内核（风场、涡度、地形全部委托），气候量合成。
pub struct MockClimate {
    inner: Box<dyn DynCore>,
    nx: usize,
    ny: usize,
    lat: Vec<f64>,
    lon: Vec<f64>,

    // 地表统计（set_surface_stats 传入；之前用 topo>0 兜底）
    have_stats: bool,
    land_frac: Vec<f64>,
    topo_std: Vec<f32>,
    mask: Vec<f64>,
    blur: Vec<f64>,
    east: Vec<f64>,

    // 合成场
    t2m: Vec<f64>,
    slp: Vec<f64>,
    precip: Vec<f64>,
    cloud: Vec<f64>,
    cl_low: Vec<f64>,
    cl_mid: Vec<f64>,
    cl_high: Vec<f64>,
    snow: Vec<f64>,
    zone: Vec<u8>,

    last_refresh: f64,
    last_zone_day: f64,
}

impl MockClimate {
    pub fn new(inner: Box<dyn DynCore>) -> Self {
        let (nx, ny) = (inner.nx(), inner.ny());
        let n = nx * ny;
        let lat = (0..ny).map(|j| inner.lat_row(j)).collect();
        let lon = (0..nx).map(|i| inner.lon_col(i)).collect();
        let mut m = Self {
            inner,
            nx,
            ny,
            lat,
            lon,
            have_stats: false,
            land_frac: vec![0.0; n],
            topo_std: vec![0.0; n],
            mask: vec![0.0; n],
            blur: vec![0.0; n],
            east: vec![0.0; n],
            t2m: vec![0.0; n],
            slp: vec![1013.0; n],
            precip: vec![0.0; n],
            cloud: vec![0.0; n],
            cl_low: vec![0.0; n],
            cl_mid: vec![0.0; n],
            cl_high: vec![0.0; n],
            snow: vec![0.0; n],
            zone: vec![0; n],
            last_refresh: f64::NEG_INFINITY,
            last_zone_day: 0.0,
        };
        m.rebuild_static();
        m.recompute_zones();
        m.refresh();
        m
    }

    /// 陆地占比 / 掩膜 / 大范围模糊 / 东侧陆地占比。
    /// 没收到 set_surface_stats 时用当前地形 topo>0 兜底。
    fn rebuild_static(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        if !self.have_stats {
            for (k, &h) in self.inner.topo().iter().enumerate() {
                self.land_frac[k] = if h > 0.0 { 1.0 } else { 0.0 };
            }
        }
        for k in 0..nx * ny {
            self.mask[k] = if self.land_frac[k] >= 0.5 { 1.0 } else { 0.0 };
        }
        // 半径随网格缩放：192×96 下 x 方向 ±8 格（约 ±15°），y 方向 ±6 格
        let (rx, ry) = ((nx / 24).max(1), (ny / 16).max(1));
        let b1 = box_blur(&self.land_frac, nx, ny, rx, ry);
        self.blur = box_blur(&b1, nx, ny, rx / 2 + 1, ry / 2 + 1);
        // 东侧陆地占比：取本格以东 lo..=hi 格的平均
        let (lo, hi) = ((nx / 96).max(1), (nx / 20).max(2));
        let mut east = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let mut s = 0.0;
                for d in lo..=hi {
                    s += self.land_frac[j * nx + (i + d) % nx];
                }
                east[j * nx + i] = s / (hi - lo + 1) as f64;
            }
        }
        self.east = box_blur(&east, nx, ny, 0, (ny / 48).max(1));
    }

    #[inline]
    fn cell(&self, k: usize, j: usize, topo: &[f64]) -> Cell {
        Cell {
            lat: self.lat[j],
            f: self.land_frac[k],
            blur: self.blur[k],
            east: self.east[k],
            elev: topo[k].max(0.0),
            std: self.topo_std[k] as f64,
        }
    }

    /// 每个陆地格用 12 个月的气候态气温 / 降水做柯本分类。海格为 0。
    fn recompute_zones(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let mut zone = std::mem::take(&mut self.zone);
        {
            let topo = self.inner.topo();
            for j in 0..ny {
                for i in 0..nx {
                    let k = j * nx + i;
                    if self.mask[k] < 0.5 {
                        zone[k] = 0;
                        continue;
                    }
                    let c = self.cell(k, j, topo);
                    let (mut t, mut p) = ([0.0; 12], [0.0; 12]);
                    for m in 0..12 {
                        // 日历月（1 月 = 0）→ 模式日序（0 = 春分，约 3 月 20 日）
                        let day = ((m as f64 + 0.5) * MONTH_DAYS - EQUINOX_CAL_DAY).rem_euclid(YEAR);
                        t[m] = t2m_clim(&c, day);
                        p[m] = precip_clim(&c, day) * MONTH_DAYS;
                    }
                    zone[k] = koppen::classify(&t, &p, c.lat);
                }
            }
        }
        self.zone = zone;
        self.last_zone_day = self.inner.time_days();
    }

    /// 重算全部瞬时气候场：气候态 + 内核涡度 / 经向风带来的天气扰动。
    fn refresh(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let day = self.inner.time_days();
        self.last_refresh = day;

        // 涡度平滑两遍，去掉格点尺度噪声再当"风暴强度"用
        let zeta: Vec<f64> =
            self.inner.vort().iter().map(|&z| if z.is_finite() { z } else { 0.0 }).collect();
        let zs = box_blur(&box_blur(&zeta, nx, ny, 1, 1), nx, ny, 1, 1);

        let mut t2m = std::mem::take(&mut self.t2m);
        let mut slp = std::mem::take(&mut self.slp);
        let mut precip = std::mem::take(&mut self.precip);
        let mut cloud = std::mem::take(&mut self.cloud);
        let mut cl_low = std::mem::take(&mut self.cl_low);
        let mut cl_mid = std::mem::take(&mut self.cl_mid);
        let mut cl_high = std::mem::take(&mut self.cl_high);
        let mut snow = std::mem::take(&mut self.snow);
        {
            let topo = self.inner.topo();
            let wv = self.inner.wind_v();
            for j in 0..ny {
                let lat = self.lat[j];
                let alat = lat.abs();
                // 南北半球气旋涡度符号相反，tanh 让赤道附近自然淡出
                let hs = (lat / 12.0).tanh();
                let w_ex = smoothstep(12.0, 35.0, alat);
                for i in 0..nx {
                    let k = j * nx + i;
                    let c = self.cell(k, j, topo);
                    let cy = (zs[k] * hs / 3.0e-5).clamp(-1.5, 1.5);
                    let v = if wv[k].is_finite() { wv[k] } else { 0.0 };

                    // 向极暖平流 / 向赤冷平流：北半球南风偏暖，南半球北风偏冷
                    let t = t2m_clim(&c, day) + (0.4 * v * hs).clamp(-6.0, 6.0) * w_ex;
                    t2m[k] = t;

                    let p_dyn = (precip_clim(&c, day) * (1.0 + 0.9 * w_ex * cy) + 1.0 * w_ex * cy.max(0.0))
                        .clamp(0.0, 30.0);
                    precip[k] = p_dyn;

                    // 气旋处气压低
                    slp[k] = (slp_clim(&c, self.lon[i], day) - 9.0 * cy * smoothstep(10.0, 30.0, alat))
                        .clamp(976.0, 1042.0);

                    // ---- 云：低 / 中 / 高 ----
                    let conv = 1.0 - (-p_dyn / 5.0).exp();
                    let stormy = (0.6 + 0.4 * cy.clamp(-1.0, 1.0)).clamp(0.0, 1.0);
                    let high = (0.8 * conv + 0.35 * gauss(alat - 38.0, 12.0) * stormy).clamp(0.0, 1.0);
                    let mid = (0.5 * conv + 0.55 * gauss(alat - 50.0, 11.0) * stormy).clamp(0.0, 1.0);
                    // 副热带大陆西岸外海的层积云带 + 高纬海洋层云 + 信风积云底噪
                    let sc = 0.7 * gauss(alat - 22.0, 7.0) * smoothstep(0.02, 0.25, c.east) * (1.0 - c.f);
                    let st = 0.45 * gauss(alat - 62.0, 9.0) * (1.0 - c.f);
                    let base = 0.16 * (1.0 - c.f);
                    let low = 1.0 - (1.0 - 0.9 * conv) * (1.0 - sc) * (1.0 - st) * (1.0 - base);
                    // 沙漠上空晴朗
                    let dry = gauss(alat - 26.0, 8.0) * smoothstep(0.4, 0.9, c.blur) * c.f;
                    let clear = 1.0 - 0.85 * dry;
                    let (low, mid, high) = (low * clear, mid * clear, high * clear);
                    cl_low[k] = low;
                    cl_mid[k] = mid;
                    cl_high[k] = high;
                    cloud[k] = 1.0 - (1.0 - low) * (1.0 - mid) * (1.0 - high);

                    // ---- 积雪 / 海冰 ----
                    let land_snow = 1.0 - smoothstep(-8.0, 2.0, t);
                    let sea_ice = 1.0 - smoothstep(-4.0, -1.5, t);
                    snow[k] = c.f * land_snow + (1.0 - c.f) * sea_ice;
                }
            }
        }
        self.t2m = t2m;
        self.slp = slp;
        self.precip = precip;
        self.cloud = cloud;
        self.cl_low = cl_low;
        self.cl_mid = cl_mid;
        self.cl_high = cl_high;
        self.snow = snow;
    }
}

impl DynCore for MockClimate {
    fn name(&self) -> &'static str {
        "MOCK-CLIMATE / 界面调试（合成气候场，非物理）"
    }
    fn nx(&self) -> usize {
        self.nx
    }
    fn ny(&self) -> usize {
        self.ny
    }
    fn lat_max(&self) -> f64 {
        self.inner.lat_max()
    }
    fn lat_row(&self, j: usize) -> f64 {
        self.inner.lat_row(j)
    }
    fn lon_col(&self, i: usize) -> f64 {
        self.inner.lon_col(i)
    }
    fn fi_of_lon(&self, lon: f64) -> f64 {
        self.inner.fi_of_lon(lon)
    }
    fn fj_of_lat(&self, lat: f64) -> f64 {
        self.inner.fj_of_lat(lat)
    }

    fn step(&mut self) {
        self.inner.step();
        let day = self.inner.time_days();
        // day < last_*：内核被重置过，时间倒流
        if day - self.last_refresh >= REFRESH_DAYS || day < self.last_refresh {
            self.refresh();
        }
        // 海拔在地形注入期间缓变，分区每 5 个模式日才跟一次
        if day - self.last_zone_day >= 5.0 || day < self.last_zone_day {
            self.recompute_zones();
        }
    }
    fn time_days(&self) -> f64 {
        self.inner.time_days()
    }
    fn dt_s(&self) -> f64 {
        self.inner.dt_s()
    }
    fn steps_per_day(&self) -> f64 {
        self.inner.steps_per_day()
    }
    fn diag(&self) -> Diag {
        self.inner.diag()
    }

    fn set_topo_target(&mut self, target: &[f32]) {
        self.inner.set_topo_target(target)
    }
    fn reset_with_topo(&mut self, mean: &[f32]) {
        self.inner.reset_with_topo(mean);
        self.rebuild_static();
        self.recompute_zones();
        self.refresh();
    }
    fn add_topo_delta(&mut self, cell: usize, dh_m: f32) {
        self.inner.add_topo_delta(cell, dh_m)
    }
    fn terrain_pending_max(&self) -> f64 {
        self.inner.terrain_pending_max()
    }

    fn set_gwd_gain(&mut self, v: f64) {
        self.inner.set_gwd_gain(v)
    }

    fn wind_u(&self) -> &[f64] {
        self.inner.wind_u()
    }
    fn wind_v(&self) -> &[f64] {
        self.inner.wind_v()
    }
    fn vort(&self) -> &[f64] {
        self.inner.vort()
    }
    fn pv(&self) -> &[f64] {
        self.inner.pv()
    }
    fn depth(&self) -> &[f64] {
        self.inner.depth()
    }
    fn topo(&self) -> &[f64] {
        self.inner.topo()
    }

    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize> {
        self.inner.cell_of(lat, lon)
    }
    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64) {
        self.inner.wind_at(lat, lon)
    }
    fn vort_at(&self, lat: f64, lon: f64) -> f64 {
        self.inner.vort_at(lat, lon)
    }
    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        let mut s = self.inner.sample_state(lat, lon);
        let la = lat.clamp(-self.lat_max(), self.lat_max());
        let (fi, fj) = (self.fi_of_lon(lon), self.fj_of_lat(la));
        s.t_k = bilinear(&self.t2m, self.nx, self.ny, fi, fj) + 273.15;
        s.precip_mm_day = bilinear(&self.precip, self.nx, self.ny, fi, fj).max(0.0);
        s.cloud = bilinear(&self.cloud, self.nx, self.ny, fi, fj).clamp(0.0, 1.0);
        s
    }
    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        self.inner.sample_profile(lat, lon, top_m, step_m)
    }

    // ---- 气候扩展 ----
    fn has_climate(&self) -> bool {
        true
    }
    fn season(&self) -> Option<SeasonInfo> {
        let day = self.inner.time_days().rem_euclid(YEAR);
        Some(SeasonInfo {
            day_of_year: day,
            year_len: YEAR,
            declination_deg: declination(day),
            tilt_deg: TILT,
            sun_lon_deg: crate::climate::thermo::subsolar_lon_deg(day),
        })
    }
    fn slp_hpa(&self) -> Option<&[f64]> {
        Some(&self.slp)
    }
    fn t2m_c(&self) -> Option<&[f64]> {
        Some(&self.t2m)
    }
    /// 合成场没有垂直层，用表温代替位温（测试只验"能出线、不贴海岸"）。
    fn front_scalar(&self) -> Option<&[f64]> {
        Some(&self.t2m)
    }
    fn precip_mm_day(&self) -> Option<&[f64]> {
        Some(&self.precip)
    }
    fn cloud_total(&self) -> Option<&[f64]> {
        Some(&self.cloud)
    }
    fn cloud_low_mid_high(&self) -> Option<[&[f64]; 3]> {
        Some([&self.cl_low, &self.cl_mid, &self.cl_high])
    }
    fn snow_ice_cover(&self) -> Option<&[f64]> {
        Some(&self.snow)
    }
    fn land_mask(&self) -> Option<&[f64]> {
        Some(&self.mask)
    }
    fn climate_zone(&self) -> Option<&[u8]> {
        Some(&self.zone)
    }
    fn climate_progress(&self) -> f64 {
        (self.inner.time_days() / YEAR).clamp(0.0, 1.0)
    }
    fn set_surface_stats(&mut self, land_frac: &[f32], topo_std: &[f32]) {
        let n = self.nx * self.ny;
        if land_frac.len() != n || topo_std.len() != n {
            return;
        }
        self.have_stats = true;
        for k in 0..n {
            self.land_frac[k] = land_frac[k] as f64;
        }
        self.topo_std.copy_from_slice(topo_std);
        self.rebuild_static();
        self.recompute_zones();
        self.refresh();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::barotropic::Barotropic;

    const NX: usize = 192;
    const NY: usize = 96;

    /// 粗糙的"大陆"：几个经纬盒子，海拔 300 m，够让分区和云场出现陆海对比。
    fn toy_topo() -> Vec<f32> {
        let boxes: [(f64, f64, f64, f64); 6] = [
            (-18.0, 50.0, -34.0, 36.0),   // 非洲
            (30.0, 140.0, 10.0, 70.0),    // 欧亚
            (-125.0, -60.0, 15.0, 65.0),  // 北美
            (-80.0, -36.0, -50.0, 10.0),  // 南美
            (113.0, 153.0, -38.0, -12.0), // 澳洲
            (-180.0, 180.0, -80.0, -70.0), // 南极
        ];
        let mut t = vec![-3000.0f32; NX * NY];
        for j in 0..NY {
            let lat = 80.0 - (j as f64 + 0.5) * 160.0 / NY as f64;
            for i in 0..NX {
                let lon = -180.0 + (i as f64 + 0.5) * 360.0 / NX as f64;
                for &(l0, l1, a0, a1) in &boxes {
                    if lon >= l0 && lon <= l1 && lat >= a0 && lat <= a1 {
                        t[j * NX + i] = 300.0;
                    }
                }
            }
        }
        t
    }

    fn make() -> MockClimate {
        let mut inner = Barotropic::new(NX, NY, 80.0, 7);
        let topo = toy_topo();
        inner.reset_with_topo(&topo);
        MockClimate::new(Box::new(inner))
    }

    fn stats_from(topo: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (topo.iter().map(|&h| if h > 0.0 { 1.0 } else { 0.0 }).collect(), vec![50.0; topo.len()])
    }

    fn land_cell(lat: f64) -> Cell {
        Cell { lat, f: 1.0, blur: 1.0, east: 1.0, elev: 200.0, std: 50.0 }
    }

    fn ocean_cell(lat: f64) -> Cell {
        Cell { lat, f: 0.0, blur: 0.0, east: 0.0, elev: 0.0, std: 0.0 }
    }

    #[test]
    fn fields_finite_and_in_range() {
        let mut m = make();
        let (lf, sd) = stats_from(&toy_topo());
        m.set_surface_stats(&lf, &sd);
        for _ in 0..300 {
            m.step();
        }
        assert!(m.has_climate());
        let chk = |name: &str, f: &[f64], lo: f64, hi: f64| {
            for &v in f {
                assert!(v.is_finite() && v >= lo && v <= hi, "{name} 越界: {v}");
            }
        };
        chk("t2m", m.t2m_c().unwrap(), -80.0, 50.0);
        chk("slp", m.slp_hpa().unwrap(), 970.0, 1045.0);
        chk("precip", m.precip_mm_day().unwrap(), 0.0, 30.0);
        chk("cloud", m.cloud_total().unwrap(), 0.0, 1.0);
        for f in m.cloud_low_mid_high().unwrap() {
            chk("cloud3", f, 0.0, 1.0);
        }
        chk("snow", m.snow_ice_cover().unwrap(), 0.0, 1.0);
        chk("mask", m.land_mask().unwrap(), 0.0, 1.0);
        for f in [m.t2m_c().unwrap(), m.slp_hpa().unwrap(), m.precip_mm_day().unwrap()] {
            assert_eq!(f.len(), NX * NY);
        }
    }

    #[test]
    fn solar_declination_follows_the_calendar() {
        // 小网格：192×96 推进一个模式日要 1.5 s，lib 测试里承受不起
        let mut inner = Barotropic::new(48, 24, 80.0, 7);
        inner.reset_with_topo(&vec![0.0f32; 48 * 24]);
        let mut m = MockClimate::new(Box::new(inner));
        let s = m.season().unwrap();
        assert!(s.declination_deg.abs() < 1e-9, "春分点直射赤道");
        assert_eq!((s.year_len, s.tilt_deg), (365.0, 23.44));
        assert!((declination(YEAR / 4.0) - TILT).abs() < 1e-9);
        assert!((declination(YEAR * 0.75) + TILT).abs() < 1e-9);
        let steps = (m.steps_per_day() * 5.0) as usize;
        for _ in 0..steps {
            m.step();
        }
        let s = m.season().unwrap();
        assert!((s.day_of_year - 5.0).abs() < 0.05);
        assert!((s.declination_deg - TILT * (2.0 * PI * 5.0 / 365.0).sin()).abs() < 0.05);
        assert!((m.climate_progress() - 5.0 / 365.0).abs() < 1e-3);
    }

    #[test]
    fn continental_seasons_are_opposite_across_hemispheres() {
        let summer_n = YEAR * 0.25 + 25.0;
        let winter_n = YEAR * 0.75 + 25.0;
        let (n, s) = (land_cell(50.0), land_cell(-40.0));
        assert!(t2m_clim(&n, summer_n) - t2m_clim(&n, winter_n) > 30.0, "50N 大陆年较差应 > 30K");
        assert!(t2m_clim(&s, winter_n) - t2m_clim(&s, summer_n) > 8.0, "南半球季节反相");
        // 同纬度海洋的季节振幅远小于大陆
        let o = ocean_cell(50.0);
        let ocean_range = t2m_clim(&o, summer_n) - t2m_clim(&o, winter_n);
        assert!(ocean_range > 3.0 && ocean_range < 14.0, "海洋年较差 {ocean_range}");
        // 经向温度梯度：赤道暖于极地
        let eq = t2m_clim(&ocean_cell(0.0), 0.0);
        let pole = t2m_clim(&ocean_cell(80.0), 0.0);
        assert!(eq > 24.0 && eq < 30.0 && pole < -10.0, "eq {eq} pole {pole}");
        // 海拔递减率 6.5 K/km
        let mut hi = land_cell(30.0);
        hi.elev = 3000.0;
        let lo = land_cell(30.0);
        let d = t2m_clim(&lo, 50.0) - t2m_clim(&hi, 50.0);
        assert!((d - 6.5 * (3000.0 - 200.0) / 1000.0).abs() < 1e-9);
    }

    #[test]
    fn itcz_and_pressure_belts_migrate_with_the_sun() {
        let july = YEAR * 0.25;
        let jan = YEAR * 0.75;
        let rain_at = |lat: f64, day: f64| precip_clim(&ocean_cell(lat), day);
        assert!(rain_at(8.0, july) > rain_at(8.0, jan), "7 月辐合带北移");
        assert!(rain_at(-8.0, jan) > rain_at(-8.0, july), "1 月辐合带南移");
        // 副热带干区明显干于赤道
        assert!(rain_at(0.0, 0.0) > 2.0 * rain_at(27.0, 0.0));
        // 副热带高压：北半球在 7 月更强，且 30° 高于 60°
        let p = |lat: f64, day: f64| slp_clim(&ocean_cell(lat), 0.0, day);
        assert!(p(30.0, july) > p(60.0, july) + 8.0);
        assert!(p(-30.0, july) > p(-60.0, july) + 8.0);
        assert!(p(30.0, july) > p(0.0, july));
        // 冬季亚欧大陆内部为冷高压、夏季为热低压
        let c = land_cell(55.0);
        assert!(slp_clim(&c, 90.0, jan + 25.0) > slp_clim(&c, 90.0, july + 25.0) + 12.0);
    }

    #[test]
    fn zones_only_on_land_and_diverse() {
        let mut m = make();
        let topo = toy_topo();
        let (lf, sd) = stats_from(&topo);
        m.set_surface_stats(&lf, &sd);
        let zone = m.climate_zone().unwrap();
        let mask = m.land_mask().unwrap();
        let mut kinds = std::collections::BTreeSet::new();
        for k in 0..NX * NY {
            if mask[k] > 0.5 {
                assert!(zone[k] >= 1 && zone[k] <= koppen::COUNT, "陆地格分区 {}", zone[k]);
                kinds.insert(zone[k]);
            } else {
                assert_eq!(zone[k], 0, "海洋格分区必须为 0");
            }
        }
        assert!(kinds.len() >= 8, "分区太单调: {:?}", kinds.iter().map(|&z| koppen::code(z)).collect::<Vec<_>>());
        // 赤道非洲应是热带，撒哈拉应是沙漠，南极应是冰原，西伯利亚应是 D 类
        let at = |lat: f64, lon: f64| {
            let k = m.cell_of(lat, lon).unwrap();
            koppen::code(zone[k])
        };
        assert!(at(0.0, 20.0).starts_with('A'), "赤道非洲: {}", at(0.0, 20.0));
        assert!(at(25.0, 15.0).starts_with('B'), "撒哈拉: {}", at(25.0, 15.0));
        assert_eq!(at(-78.0, 0.0), "EF");
        assert!(at(60.0, 100.0).starts_with('D') || at(60.0, 100.0) == "ET", "西伯利亚: {}", at(60.0, 100.0));
    }

    #[test]
    fn land_mask_uses_surface_stats_then_topo_fallback() {
        let mut m = make();
        let topo = toy_topo();
        // 兜底：topo>0
        let k_land = m.cell_of(0.0, 20.0).unwrap();
        let k_sea = m.cell_of(0.0, -150.0).unwrap();
        assert_eq!(m.land_mask().unwrap()[k_land], 1.0);
        assert_eq!(m.land_mask().unwrap()[k_sea], 0.0);
        // 统计传入后以 land_frac ≥ 0.5 为准
        let (mut lf, sd) = stats_from(&topo);
        lf[k_land] = 0.49;
        lf[k_sea] = 0.5;
        m.set_surface_stats(&lf, &sd);
        assert_eq!(m.land_mask().unwrap()[k_land], 0.0);
        assert_eq!(m.land_mask().unwrap()[k_sea], 1.0);
        // 长度不符时静默忽略，不 panic
        m.set_surface_stats(&lf[..10], &sd[..10]);
        assert_eq!(m.land_mask().unwrap()[k_sea], 1.0);
    }

    #[test]
    fn non_climate_default_methods_stay_none() {
        let b = Barotropic::new(48, 24, 80.0, 1);
        assert!(!b.has_climate());
        assert!(b.t2m_c().is_none() && b.climate_zone().is_none() && b.season().is_none());
        assert_eq!(b.climate_progress(), 0.0);
    }
}
