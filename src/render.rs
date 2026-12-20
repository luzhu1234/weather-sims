//! 渲染：分层设色地图 + 风场粒子。
//! 性能：经/纬索引与插值权重按列/行预计算，内层循环只做双线性取值。
//! （渲染骨架沿用旧版前端代码，数据源改为 DynCore trait。）

use crate::model::barotropic::{OMEGA, R_EARTH};
use crate::model::DynCore;
use crate::terrain::{Terrain, LAT_MAX};

pub const LAT_SPAN: f64 = 2.0 * LAT_MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    Terrain,
    Wind,
    Vort,
    Depth,
    Pv,
    // ---- 气候图层：仅 core.has_climate() 时可用，否则按地形渲染 ----
    T2m,
    Slp,
    Precip,
    Cloud,
    Climate,
}

impl Layer {
    /// 存档用的稳定编号（**不要随意调换顺序**：会让老存档读错图层）。
    pub fn to_u8(self) -> u8 {
        match self {
            Layer::Terrain => 0,
            Layer::Wind => 1,
            Layer::Vort => 2,
            Layer::Depth => 3,
            Layer::Pv => 4,
            Layer::T2m => 5,
            Layer::Slp => 6,
            Layer::Precip => 7,
            Layer::Cloud => 8,
            Layer::Climate => 9,
        }
    }

    /// 从存档读回；未知编号退回地形。
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Layer::Wind,
            2 => Layer::Vort,
            3 => Layer::Depth,
            4 => Layer::Pv,
            5 => Layer::T2m,
            6 => Layer::Slp,
            7 => Layer::Precip,
            8 => Layer::Cloud,
            9 => Layer::Climate,
            _ => Layer::Terrain,
        }
    }
}

impl Layer {
    /// 所有内核都有的动力图层。
    pub const ALL: [Layer; 5] = [
        Layer::Terrain,
        Layer::Wind,
        Layer::Vort,
        Layer::Depth,
        Layer::Pv,
    ];
    /// 仅气候内核提供的图层。
    pub const CLIMATE: [Layer; 5] = [
        Layer::T2m,
        Layer::Slp,
        Layer::Precip,
        Layer::Cloud,
        Layer::Climate,
    ];
    pub fn name(&self) -> &'static str {
        match self {
            Layer::Terrain => "地形",
            Layer::Wind => "风速",
            Layer::Vort => "相对涡度",
            Layer::Depth => "气柱深度",
            Layer::Pv => "位涡",
            Layer::T2m => "地表气温",
            Layer::Slp => "海平面气压",
            Layer::Precip => "降水",
            Layer::Cloud => "云量（卫星）",
            Layer::Climate => "气候区（柯本）",
        }
    }
    pub fn is_climate(&self) -> bool {
        Self::CLIMATE.contains(self)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub lon: f64,
    pub lat: f64,
    /// 每度像素数（经纬度同）
    pub ppd: f64,
}

impl Camera {
    pub fn fit(w: usize, h: usize) -> Self {
        let p1 = w as f64 / 360.0;
        let p2 = h as f64 / LAT_SPAN;
        Self { lon: 0.0, lat: 0.0, ppd: p1.min(p2) }
    }
    #[inline] pub fn lon_at(&self, px: f64, cx: f64) -> f64 { self.lon + (px - cx) / self.ppd }
    #[inline] pub fn lat_at(&self, py: f64, cy: f64) -> f64 { self.lat - (py - cy) / self.ppd }
    #[inline] pub fn px_of_lon(&self, lon: f64, cx: f64) -> f64 { cx + (lon - self.lon) * self.ppd }
    #[inline] pub fn py_of_lat(&self, lat: f64, cy: f64) -> f64 { cy + (self.lat - lat) * self.ppd }
}

#[inline]
fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
pub fn mix_u8(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * t) as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t) as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * t) as u8,
    ]
}

#[inline]
fn to_rgb(c: [f64; 3]) -> [u8; 3] {
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

pub fn terrain_color(e: f64, lat: f64) -> [u8; 3] {
    let snow = 5200.0 - 62.0 * lat.abs();
    if e < 0.0 {
        let t = (-e / 5500.0).min(1.0);
        return to_rgb(mix([0.42, 0.68, 0.85], [0.03, 0.09, 0.28], t.powf(0.6)));
    }
    let c = if e < 90.0 {
        mix([0.86, 0.81, 0.62], [0.45, 0.62, 0.34], e / 90.0)
    } else if e < 900.0 {
        mix([0.45, 0.62, 0.34], [0.24, 0.45, 0.24], (e - 90.0) / 810.0)
    } else if e < 2200.0 {
        mix([0.24, 0.45, 0.24], [0.52, 0.42, 0.28], (e - 900.0) / 1300.0)
    } else {
        mix([0.52, 0.42, 0.28], [0.42, 0.38, 0.36], ((e - 2200.0) / 1800.0).min(1.0))
    };
    let c = if e > snow { mix(c, [0.97, 0.98, 1.0], ((e - snow) / 700.0).clamp(0.0, 1.0)) } else { c };
    to_rgb(c)
}

/// 发散色标：负蓝 / 正橙（终末地配色）
fn diverging(x: f64) -> [u8; 3] {
    let x = x.clamp(-1.0, 1.0);
    let base = [0.05, 0.06, 0.10];
    let neg = [0.16, 0.45, 0.78];
    let pos = [1.0, 0.48, 0.10];
    let c = if x < 0.0 { mix(base, neg, -x) } else { mix(base, pos, x) };
    to_rgb(c)
}

pub fn vort_color(z: f64) -> [u8; 3] {
    diverging(z / 8.0e-5)
}

/// 位涡以 45°N 标准值 f/D₀ 为参考中心
pub fn pv_color(q: f64) -> [u8; 3] {
    let qref = 2.0 * OMEGA * 45f64.to_radians().sin() / 1.0e4;
    diverging((q - qref) / qref / 0.3)
}

pub fn depth_color(d: f64) -> [u8; 3] {
    let t = ((d - 600.0) / 9400.0).clamp(0.0, 1.0);
    to_rgb(mix([0.06, 0.07, 0.11], [0.62, 0.66, 0.72], t))
}

pub fn wind_color(s: f64) -> [u8; 3] {
    to_rgb(mix([0.10, 0.12, 0.18], [1.0, 0.85, 0.30], (s / 45.0).clamp(0.0, 1.0)))
}

/// 列/行预计算表
struct Tables {
    ti0: Vec<usize>, ti1: Vec<usize>, tfx: Vec<f64>,
    mi0: Vec<usize>, mi1: Vec<usize>, mfx: Vec<f64>,
    tj0: Vec<usize>, tj1: Vec<usize>, tfy: Vec<f64>,
    mj0: Vec<usize>, mj1: Vec<usize>, mfy: Vec<f64>,
    lat: Vec<f64>,
    in_range: Vec<bool>,
}

impl Tables {
    fn build(w: usize, h: usize, cam: &Camera, terrain: &Terrain, core: &dyn DynCore) -> Self {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let (tnx, tny) = (terrain.w, terrain.h);
        let (nx, ny) = (core.nx(), core.ny());
        let mut t = Tables {
            ti0: vec![0; w], ti1: vec![0; w], tfx: vec![0.0; w],
            mi0: vec![0; w], mi1: vec![0; w], mfx: vec![0.0; w],
            tj0: vec![0; h], tj1: vec![0; h], tfy: vec![0.0; h],
            mj0: vec![0; h], mj1: vec![0; h], mfy: vec![0.0; h],
            lat: vec![0.0; h],
            in_range: vec![false; h],
        };
        for px in 0..w {
            let mut lon = cam.lon_at(px as f64, cx);
            lon = ((lon + 180.0).rem_euclid(360.0)) - 180.0;
            let fi = terrain.i_of_lon(lon);
            let fx = fi - fi.floor();
            let i0 = ((fi.floor() as i64).rem_euclid(tnx as i64)) as usize;
            t.ti0[px] = i0 % tnx;
            t.ti1[px] = (i0 + 1) % tnx;
            t.tfx[px] = fx;
            let mf = core.fi_of_lon(lon);
            let mfx = mf - mf.floor();
            let m0 = ((mf.floor() as i64).rem_euclid(nx as i64)) as usize;
            t.mi0[px] = m0 % nx;
            t.mi1[px] = (m0 + 1) % nx;
            t.mfx[px] = mfx;
        }
        for py in 0..h {
            let lat = cam.lat_at(py as f64, cy);
            t.lat[py] = lat;
            t.in_range[py] = lat.abs() <= LAT_MAX;
            let lc = lat.clamp(-LAT_MAX, LAT_MAX);
            let fj = terrain.j_of_lat(lc).clamp(0.0, tny as f64 - 1.001);
            let fy = fj - fj.floor();
            let j0 = fj.floor() as usize;
            t.tj0[py] = j0.min(tny - 1);
            t.tj1[py] = (j0 + 1).min(tny - 1);
            t.tfy[py] = fy;
            let mj = core.fj_of_lat(lc).clamp(0.0, ny as f64 - 1.001);
            let my = mj - mj.floor();
            let jj = mj.floor() as usize;
            t.mj0[py] = jj.min(ny - 1);
            t.mj1[py] = (jj + 1).min(ny - 1);
            t.mfy[py] = my;
        }
        t
    }
}

#[inline]
fn bilat(f: &[f64], a: usize, b: usize, c: usize, d: usize, fx: f64, fy: f64) -> f64 {
    let v0 = f[a] + (f[b] - f[a]) * fx;
    let v1 = f[c] + (f[d] - f[c]) * fx;
    v0 + (v1 - v0) * fy
}

pub fn render_base(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cam: &Camera,
    terrain: &Terrain,
    core: &dyn DynCore,
    layer: Layer,
    show_grid: bool,
    show_cloud: bool,
) {
    let tb = Tables::build(w, h, cam, terrain, core);
    let nx = core.nx();
    let ny = core.ny();
    let elev = &terrain.elev;
    let tw = terrain.w;

    // 气候图层在非气候内核下退回地形（切换内核时界面可能还停留在气候图层上）
    let has_clim = core.has_climate();
    let layer = if layer.is_climate() && !has_clim { Layer::Terrain } else { layer };
    let t2m = core.t2m_c();
    let slp = core.slp_hpa();
    let precip = core.precip_mm_day();
    let snow = core.snow_ice_cover();
    // 分区只覆盖陆地格，向海外扩两格后再采样，避免沿海露出无色带
    let zone_filled = if layer == Layer::Climate {
        core.climate_zone().map(|z| crate::climview::fill_zones(z, nx, ny))
    } else {
        None
    };
    // 统计未满一年时整层半透明，满一年后恢复不透明
    let zone_alpha = {
        let p = core.climate_progress();
        if p >= 1.0 { 1.0 } else { 0.35 + 0.4 * p.clamp(0.0, 1.0) }
    };

    for py in 0..h {
        let row_o = py * w * 4;
        if !tb.in_range[py] {
            for px in 0..w {
                buf[row_o + px * 4..row_o + px * 4 + 4].copy_from_slice(&[8, 10, 16, 255]);
            }
            continue;
        }
        let lat = tb.lat[py];
        let j0 = tb.mj0[py];
        let j1 = tb.mj1[py];
        let fy = tb.mfy[py];
        let tj0 = tb.tj0[py];
        let tj1 = tb.tj1[py];
        let tfy = tb.tfy[py];
        let base0 = j0 * nx;
        let base1 = j1 * nx;

        for px in 0..w {
            let i0 = tb.mi0[px];
            let i1 = tb.mi1[px];
            let fx = tb.mfx[px];
            let o = row_o + px * 4;

            // 显示层海拔（陆海判定与地形图层共用）
            let ev = {
                let a = elev[tj0 * tw + tb.ti0[px]] as f64;
                let b = elev[tj0 * tw + tb.ti1[px]] as f64;
                let c = elev[tj1 * tw + tb.ti0[px]] as f64;
                let d = elev[tj1 * tw + tb.ti1[px]] as f64;
                let v0 = a + (b - a) * tb.tfx[px];
                let v1 = c + (d - c) * tb.tfx[px];
                v0 + (v1 - v0) * tfy
            };
            let sample = |f: &[f64]| bilat(f, base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy);

            let mut rgb = match layer {
                Layer::Terrain => terrain_color(ev, lat),
                Layer::T2m => t2m.map(|f| crate::climview::t2m_color(sample(f))).unwrap_or([0, 0, 0]),
                Layer::Slp => slp.map(|f| crate::climview::slp_color(sample(f))).unwrap_or([0, 0, 0]),
                Layer::Precip => precip.map(|f| crate::climview::precip_color(sample(f))).unwrap_or([0, 0, 0]),
                Layer::Cloud => {
                    // 云量图层只出暗化的海陆底图，云本身由 clouds 模块叠加
                    let mut c = if ev < 0.0 {
                        crate::climview::sat_ocean(ev)
                    } else {
                        let t = terrain_color(ev, lat);
                        [(t[0] as f64 * 0.55) as u8, (t[1] as f64 * 0.55) as u8, (t[2] as f64 * 0.55) as u8]
                    };
                    if let Some(s) = snow {
                        let sv = sample(s);
                        if sv > 0.02 {
                            c = mix_u8(c, [226, 232, 240], (sv * 0.9).min(0.9));
                        }
                    }
                    c
                }
                Layer::Climate => {
                    if ev < 0.0 {
                        crate::climview::ZONE_OCEAN
                    } else {
                        let z = zone_filled
                            .as_ref()
                            .map(|zf| crate::climview::sample_zone(zf, nx, ny, i0 as f64 + fx, j0 as f64 + fy))
                            .unwrap_or(0);
                        if z == 0 {
                            crate::climview::ZONE_NONE
                        } else {
                            mix_u8(crate::climview::ZONE_NONE, crate::koppen::color(z), zone_alpha)
                        }
                    }
                }
                Layer::Wind => {
                    let u = bilat(core.wind_u(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy);
                    let v = bilat(core.wind_v(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy);
                    wind_color((u * u + v * v).sqrt())
                }
                Layer::Vort => vort_color(bilat(core.vort(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
                Layer::Depth => depth_color(bilat(core.depth(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
                Layer::Pv => pv_color(bilat(core.pv(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
            };

            // 动力图层上海洋压暗；气候图层自己决定海陆配色，不再压暗
            if matches!(layer, Layer::Wind | Layer::Vort | Layer::Depth | Layer::Pv) && ev < 0.0 {
                rgb = [rgb[0] / 2 + 12, rgb[1] / 2 + 22, rgb[2] / 2 + 42];
            }

            // 云层（M1 涡度代理：气旋性相对涡度 → 云）。气候内核改用 clouds 模块的真云，这里不再画
            if show_cloud && !has_clim {
                let z = bilat(core.vort(), base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy);
                if z > 2.0e-5 {
                    let a = ((z - 2.0e-5) / 1.0e-4).clamp(0.0, 1.0) * 0.8;
                    let inv = 1.0 - a;
                    rgb = [
                        (rgb[0] as f64 * inv + 237.0 * a) as u8,
                        (rgb[1] as f64 * inv + 240.0 * a) as u8,
                        (rgb[2] as f64 * inv + 247.0 * a) as u8,
                    ];
                }
            }

            buf[o] = rgb[0];
            buf[o + 1] = rgb[1];
            buf[o + 2] = rgb[2];
            buf[o + 3] = 255;
        }
    }

    if show_grid {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let (nx, ny) = (core.nx(), core.ny());
        let step = (nx / 32).max(1);
        for j in (0..ny).step_by(step) {
            let lat = LAT_MAX - (j as f64 + 0.5) / ny as f64 * LAT_SPAN;
            let py = cam.py_of_lat(lat, cy) as isize;
            if py >= 0 && py < h as isize {
                let o = py as usize * w * 4;
                for px in 0..w {
                    for c in 0..3 {
                        buf[o + px * 4 + c] = (buf[o + px * 4 + c] as f64 * 0.72 + 40.0) as u8;
                    }
                }
            }
        }
        for i in (0..nx).step_by(step) {
            let lon = -180.0 + (i as f64 + 0.5) / nx as f64 * 360.0;
            let px = cam.px_of_lon(lon, cx) as isize;
            if px >= 0 && px < w as isize {
                for py in 0..h {
                    let o = (py * w + px as usize) * 4;
                    for c in 0..3 {
                        buf[o + c] = (buf[o + c] as f64 * 0.72 + 40.0) as u8;
                    }
                }
            }
        }
    }
}

// ---------- 风场粒子（轨迹历史制） ----------
//
// 旧实现的两个毛病（"一个个点 + 不动"）：
//   1) 每帧平流 ×6 加速的 8 小时位移、却只画 2.5 小时长的线段 ——
//      粒子每帧瞬移远超线段长度，看起来就是随机跳动的噪点；
//   2) 整张地图每帧重绘，没有任何轨迹积累。
// 新实现：粒子携带经纬度轨迹历史（K 帧），每帧按真实模拟时长平流一步并追加轨迹点，
// 绘制时把整条轨迹投影到屏幕画渐亮折线 —— 拖尾长度 = 真实路径，与镜头变换无关。

pub struct Particle {
    pub lon: f64,
    pub lat: f64,
    /// 轨迹历史（经度, 纬度），尾旧头新
    pub trail: Vec<(f64, f64)>,
    age: f64,
    lifetime: f64,
}

pub struct Particles {
    pub items: Vec<Particle>,
    trail_len: usize,
}

impl Particles {
    pub fn new(n: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            let mut p = Particle {
                lon: rng.gen_range(-180.0..180.0),
                lat: rng.gen_range(-LAT_MAX..LAT_MAX),
                trail: Vec::new(),
                age: 0.0,
                lifetime: rng.gen_range(40.0..120.0),
            };
            // 初始相位错开，避免全体同时重生
            p.age = rng.gen_range(0.0..p.lifetime);
            p.trail.push((p.lon, p.lat));
            items.push(p);
        }
        Self { items, trail_len: 10 }
    }

    fn respawn(&mut self, idx: usize) {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let p = &mut self.items[idx];
        p.lon = rng.gen_range(-180.0..180.0);
        p.lat = rng.gen_range(-LAT_MAX..LAT_MAX);
        p.trail.clear();
        p.trail.push((p.lon, p.lat));
        p.age = 0.0;
        p.lifetime = rng.gen_range(40.0..120.0);
    }

    /// 每帧调用一次：按真实模拟时长平流并记录轨迹。
    /// `hours` = 本帧推进的模拟小时数（steps_per_frame × dt / 3600，不加戏）。
    pub fn advect(&mut self, core: &dyn DynCore, hours: f64) {
        let dt = hours.max(0.0) * 3600.0;
        if dt <= 0.0 {
            return;
        }
        let deg = 180.0 / std::f64::consts::PI;
        for idx in 0..self.items.len() {
            {
                let p = &mut self.items[idx];
                let (u, v) = core.wind_at(p.lat, p.lon);
                let cl = p.lat.to_radians().cos().max(0.08);
                let dlat = v * dt / R_EARTH * deg;
                let dlon = u * dt / (R_EARTH * cl) * deg;
                p.lat = (p.lat + dlat).clamp(-LAT_MAX, LAT_MAX);
                p.lon = ((p.lon + dlon + 180.0).rem_euclid(360.0)) - 180.0;
                p.trail.push((p.lon, p.lat));
                if p.trail.len() > self.trail_len {
                    p.trail.remove(0);
                }
                p.age += 1.0;
            }
            let (age, lifetime, lat) = {
                let p = &self.items[idx];
                (p.age, p.lifetime, p.lat)
            };
            if age >= lifetime || lat >= LAT_MAX - 0.5 || lat <= -LAT_MAX + 0.5 {
                self.respawn(idx);
            }
        }
    }

    /// 把轨迹投影到屏幕画渐亮折线；不依赖镜头历史，平移缩放自然正确。
    pub fn draw(&self, buf: &mut [u8], w: usize, h: usize, cam: &Camera, core: &dyn DynCore) {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        for p in &self.items {
            let n = p.trail.len();
            if n < 2 {
                continue;
            }
            let (u, v) = core.wind_at(p.lat, p.lon);
            let sp = (u * u + v * v).sqrt();
            let base_a = 0.12 + 0.55 * (sp / 40.0).min(1.0);
            let mut px0 = 0.0f64;
            let mut py0 = 0.0f64;
            for s in 0..n {
                let (lon, lat) = p.trail[s];
                let x = cam.px_of_lon(lon, cx);
                let y = cam.py_of_lat(lat, cy);
                if s > 0 {
                    let t = s as f64 / (n - 1) as f64;
                    // 日期变更线跨界段跳过（避免横穿整屏的直线）
                    if (x - px0).abs() < w as f64 * 0.5 {
                        line(
                            buf, w, h, px0, py0, x, y,
                            [255, 238, 210],
                            base_a * (0.12 + 0.88 * t),
                        );
                    }
                }
                px0 = x;
                py0 = y;
            }
        }
    }
}

fn line(buf: &mut [u8], w: usize, h: usize, x0: f64, y0: f64, x1: f64, y1: f64, rgb: [u8; 3], alpha: f64) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = (dx.abs().max(dy.abs()) * 1.5).ceil() as usize;
    let steps = steps.clamp(1, 48);
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let xi = (x0 + dx * t).round() as isize;
        let yi = (y0 + dy * t).round() as isize;
        if xi < 0 || yi < 0 || xi >= w as isize || yi >= h as isize {
            continue;
        }
        let o = (yi as usize * w + xi as usize) * 4;
        for c in 0..3 {
            let v = buf[o + c] as f64 * (1.0 - alpha) + rgb[c] as f64 * alpha;
            buf[o + c] = v as u8;
        }
    }
}
