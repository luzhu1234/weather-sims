//! 渲染：分层设色地图 + 风场粒子 + 降水叠加。
//! 性能：经/纬索引与插值权重按列/行预计算，内层循环只做双线性取值。

use crate::model::Model;
use crate::terrain::{LAT_MAX, Terrain};

pub const LAT_SPAN: f64 = 2.0 * LAT_MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    Terrain,
    Temp,
    Pressure,
    Precip,
    Wind,
}

impl Layer {
    pub fn name(&self) -> &'static str {
        match self {
            Layer::Terrain => "地形",
            Layer::Temp => "地面温度",
            Layer::Pressure => "地面气压",
            Layer::Precip => "降水率",
            Layer::Wind => "风速",
        }
    }
}

#[derive(Clone, Copy)]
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

pub fn terrain_color(e: f64, lat: f64) -> [u8; 3] {
    let snow = 5200.0 - 62.0 * lat.abs();
    if e < 0.0 {
        let t = (-e / 5500.0).min(1.0);
        let c = mix([0.42, 0.68, 0.85], [0.03, 0.09, 0.28], t.powf(0.6));
        return [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8];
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
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

pub fn temp_color(t: f64) -> [u8; 3] {
    let x = ((t - 235.0) / 75.0).clamp(0.0, 1.0);
    let s: [[f64; 3]; 5] = [
        [0.15, 0.20, 0.55],
        [0.35, 0.62, 0.85],
        [0.95, 0.95, 0.88],
        [0.92, 0.55, 0.25],
        [0.65, 0.12, 0.12],
    ];
    let u = x * 4.0;
    let i = (u.floor() as usize).min(3);
    let c = mix(s[i], s[i + 1], u - i as f64);
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

pub fn press_color(p: f64) -> [u8; 3] {
    let a = ((p - 1013.0) / 28.0).clamp(-1.0, 1.0);
    let c = if a >= 0.0 {
        mix([0.97, 0.97, 0.94], [0.75, 0.20, 0.20], a)
    } else {
        mix([0.97, 0.97, 0.94], [0.20, 0.35, 0.80], -a)
    };
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
}

pub fn precip_color(p: f64) -> [u8; 3] {
    let x = (p / 40.0).clamp(0.0, 1.0);
    let c = if x < 0.5 {
        mix([0.20, 0.45, 0.75], [0.25, 0.75, 0.95], x * 2.0)
    } else {
        mix([0.25, 0.75, 0.95], [0.98, 0.99, 1.0], (x - 0.5) * 2.0)
    };
    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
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
    fn build(w: usize, h: usize, cam: &Camera, terrain: &Terrain, model: &Model) -> Self {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let (tnx, tny) = (terrain.w, terrain.h);
        let (nx, ny) = (model.nx, model.ny);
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
            let mf = model.fi_of_lon(lon);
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
            let mj = model.fj_of_lat(lc, LAT_MAX).clamp(0.0, ny as f64 - 1.001);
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
    model: &Model,
    layer: Layer,
    show_rain: bool,
    show_grid: bool,
) {
    let tb = Tables::build(w, h, cam, terrain, model);
    let (nx, ny, nz) = (model.nx, model.ny, model.nz);
    let nl = nz - 1;
    let elev = &terrain.elev;
    let tw = terrain.w;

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

            let mut rgb = match layer {
                Layer::Terrain => {
                    let a = elev[tj0 * tw + tb.ti0[px]] as f64;
                    let b = elev[tj0 * tw + tb.ti1[px]] as f64;
                    let c = elev[tj1 * tw + tb.ti0[px]] as f64;
                    let d = elev[tj1 * tw + tb.ti1[px]] as f64;
                    let v0 = a + (b - a) * tb.tfx[px];
                    let v1 = c + (d - c) * tb.tfx[px];
                    let e = v0 + (v1 - v0) * tfy;
                    terrain_color(e, lat)
                }
                Layer::Temp => temp_color(bilat(&model.t_surf, base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
                Layer::Pressure => press_color(bilat(&model.p_surf, base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
                Layer::Precip => precip_color(bilat(&model.precip, base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy)),
                Layer::Wind => {
                    let a0 = (base0 + i0) * nz + nl;
                    let b0 = (base0 + i1) * nz + nl;
                    let c0 = (base1 + i0) * nz + nl;
                    let d0 = (base1 + i1) * nz + nl;
                    let u = bilat(&model.u, a0, b0, c0, d0, fx, fy);
                    let v = bilat(&model.v, a0, b0, c0, d0, fx, fy);
                    let s = (u * u + v * v).sqrt();
                    let c = mix([0.10, 0.12, 0.18], [1.0, 0.85, 0.30], (s / 45.0).clamp(0.0, 1.0));
                    [(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8]
                }
            };

            if layer != Layer::Terrain {
                let a = elev[tj0 * tw + tb.ti0[px]] as f64;
                let b = elev[tj0 * tw + tb.ti1[px]] as f64;
                let c = elev[tj1 * tw + tb.ti0[px]] as f64;
                let d = elev[tj1 * tw + tb.ti1[px]] as f64;
                let v0 = a + (b - a) * tb.tfx[px];
                let v1 = c + (d - c) * tb.tfx[px];
                let e = v0 + (v1 - v0) * tfy;
                if e < 0.0 {
                    rgb = [rgb[0] / 2 + 12, rgb[1] / 2 + 22, rgb[2] / 2 + 42];
                }
            }

            if show_rain {
                let p = bilat(&model.precip, base0 + i0, base0 + i1, base1 + i0, base1 + i1, fx, fy);
                if p > 0.35 {
                    let al = ((p / 30.0).clamp(0.0, 1.0) * 0.80) as f64;
                    let pc = precip_color(p);
                    for c in 0..3 {
                        rgb[c] = (rgb[c] as f64 * (1.0 - al) + pc[c] as f64 * al) as u8;
                    }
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
        let step = (model.nx / 32).max(1);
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

// ---------- 风场粒子 ----------
pub struct Particles {
    pub lon: Vec<f64>,
    pub lat: Vec<f64>,
}

impl Particles {
    pub fn new(n: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let mut lon = Vec::with_capacity(n);
        let mut lat = Vec::with_capacity(n);
        for _ in 0..n {
            lon.push(rng.gen_range(-180.0..180.0));
            lat.push(rng.gen_range(-LAT_MAX..LAT_MAX));
        }
        Self { lon, lat }
    }

    pub fn advect(&mut self, model: &Model, hours: f64) {
        let dt = hours * 3600.0;
        for p in 0..self.lon.len() {
            let (u, v) = sample_wind(model, self.lon[p], self.lat[p]);
            let cl = self.lat[p].to_radians().cos().max(0.08);
            let dlat = v * dt / crate::model::R_EARTH * 180.0 / std::f64::consts::PI;
            let dlon = u * dt / (crate::model::R_EARTH * cl) * 180.0 / std::f64::consts::PI;
            self.lat[p] = (self.lat[p] + dlat).clamp(-LAT_MAX, LAT_MAX);
            self.lon[p] = ((self.lon[p] + dlon + 180.0).rem_euclid(360.0)) - 180.0;
        }
    }

    pub fn draw(&self, buf: &mut [u8], w: usize, h: usize, cam: &Camera, model: &Model, hours: f64) {
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let dt = hours * 3600.0;
        for p in 0..self.lon.len() {
            let lon = self.lon[p];
            let lat = self.lat[p];
            let (u, v) = sample_wind(model, lon, lat);
            let x0 = cam.px_of_lon(lon, cx);
            let y0 = cam.py_of_lat(lat, cy);
            if x0 < -50.0 || y0 < -50.0 || x0 > w as f64 + 50.0 || y0 > h as f64 + 50.0 {
                continue;
            }
            let cl = lat.to_radians().cos().max(0.08);
            let dlat = v * dt / crate::model::R_EARTH * 180.0 / std::f64::consts::PI;
            let dlon = u * dt / (crate::model::R_EARTH * cl) * 180.0 / std::f64::consts::PI;
            let x1 = x0 + dlon * cam.ppd;
            let y1 = y0 - dlat * cam.ppd;
            let sp = (u * u + v * v).sqrt();
            let a = 0.25 + 0.55 * (sp / 35.0).min(1.0);
            line(buf, w, h, x0, y0, x1, y1, [255, 255, 255], a);
        }
    }
}

#[inline]
pub fn sample_wind(model: &Model, lon: f64, lat: f64) -> (f64, f64) {
    let (nx, ny, nz) = (model.nx, model.ny, model.nz);
    let nl = nz - 1;
    let fi = model.fi_of_lon(lon);
    let fj = model.fj_of_lat(lat, LAT_MAX).clamp(0.0, ny as f64 - 1.001);
    let fx = fi - fi.floor();
    let fy = fj - fj.floor();
    let i0 = ((fi.floor() as i64).rem_euclid(nx as i64)) as usize;
    let i1 = (i0 + 1) % nx;
    let j0 = fj.floor() as usize;
    let j1 = (j0 + 1).min(ny - 1);
    let a = (j0 * nx + i0) * nz + nl;
    let b = (j0 * nx + i1) * nz + nl;
    let c = (j1 * nx + i0) * nz + nl;
    let d = (j1 * nx + i1) * nz + nl;
    let u = bilat(&model.u, a, b, c, d, fx, fy);
    let v = bilat(&model.v, a, b, c, d, fx, fy);
    (u, v)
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
