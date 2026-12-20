//! 地形场：高分辨率显示层 + 聚合到气象模式网格。
//!
//! 两层设计：
//!   * `elev`  —— 高分辨率地形（渲染 / 玩家改造在此发生）
//!   * `mean` `std` `land_frac` —— 每个模式格子的聚合量，喂给动力内核
//! 玩家改造先改 `elev`，再增量聚合，从而把"移山"翻译成模式看得懂的强迫。

use crate::noise::{Noise, smoothstep};

pub const LAT_MAX: f64 = 80.0;
pub const LON_SPAN: f64 = 360.0;

pub struct Terrain {
    pub w: usize,
    pub h: usize,
    pub nx: usize,
    pub ny: usize,
    sx: usize,
    sy: usize,

    /// 海拔，米（负值为海面下）
    pub elev: Vec<f32>,

    // ---- 每模式格子的聚合量 ----
    sum: Vec<f64>,
    sum2: Vec<f64>,
    land: Vec<u32>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub land_frac: Vec<f32>,
    pub dirty: Vec<bool>,
}

impl Terrain {
    pub fn new(w: usize, h: usize, nx: usize, ny: usize) -> Self {
        assert!(w % nx == 0 && h % ny == 0, "地形分辨率必须是模式网格的整数倍");
        let sx = w / nx;
        let sy = h / ny;
        let ncell = nx * ny;
        Self {
            w,
            h,
            nx,
            ny,
            sx,
            sy,
            elev: vec![0.0; w * h],
            sum: vec![0.0; ncell],
            sum2: vec![0.0; ncell],
            land: vec![0; ncell],
            mean: vec![0.0; ncell],
            std: vec![0.0; ncell],
            land_frac: vec![0.0; ncell],
            dirty: vec![false; ncell],
        }
    }

    // ---------- 坐标 ----------
    #[inline]
    pub fn lon_of_i(&self, ti: f64) -> f64 {
        -180.0 + LON_SPAN * (ti + 0.5) / self.w as f64
    }
    #[inline]
    pub fn lat_of_j(&self, tj: f64) -> f64 {
        LAT_MAX - 2.0 * LAT_MAX * (tj + 0.5) / self.h as f64
    }
    #[inline]
    pub fn i_of_lon(&self, lon: f64) -> f64 {
        (lon + 180.0) / LON_SPAN * self.w as f64 - 0.5
    }
    #[inline]
    pub fn j_of_lat(&self, lat: f64) -> f64 {
        (LAT_MAX - lat) / (2.0 * LAT_MAX) * self.h as f64 - 0.5
    }

    /// 双线性采样海拔
    pub fn sample(&self, lon: f64, lat: f64) -> f32 {
        let fi = self.i_of_lon(lon);
        let fj = self.j_of_lat(lat).clamp(0.0, self.h as f64 - 1.0);
        let fx = fi - fi.floor();
        let fy = fj - fj.floor();
        let i0w = ((((fi.floor() as i64) % self.w as i64) + self.w as i64) % self.w as i64) as usize;
        let i1w = (i0w + 1) % self.w;
        let j0c = (fj.floor() as i64).clamp(0, self.h as i64 - 1) as usize;
        let j1c = (j0c + 1).min(self.h - 1);
        let a = self.elev[j0c * self.w + i0w] as f64;
        let b = self.elev[j0c * self.w + i1w] as f64;
        let c = self.elev[j1c * self.w + i0w] as f64;
        let d = self.elev[j1c * self.w + i1w] as f64;
        let t = (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy;
        t as f32
    }

    // ---------- 生成 ----------
    pub fn generate(&mut self, seed: u64) {
        let noise = Noise::new(seed);
        let warp = Noise::new(seed ^ 0x9E3779B97F4A7C15);
        let w = self.w;
        let h = self.h;

        for tj in 0..h {
            let latr = self.lat_of_j(tj as f64).to_radians();
            let cl = latr.cos();
            let sl = latr.sin();
            for ti in 0..w {
                let lonr = self.lon_of_i(ti as f64).to_radians();
                let px = cl * lonr.cos();
                let py = cl * lonr.sin();
                let pz = sl;

                // 域扭曲：让海岸线有机化，避免噪声的"网格感"
                let wx = warp.fbm3(px * 1.7 + 11.3, py * 1.7 - 4.1, pz * 1.7 + 7.7, 3, 2.0, 0.5) * 0.5;
                let wy = warp.fbm3(px * 1.7 - 8.2, py * 1.7 + 3.4, pz * 1.7 - 1.9, 3, 2.0, 0.5) * 0.5;
                let wz = warp.fbm3(px * 1.7 + 2.6, py * 1.7 + 9.8, pz * 1.7 - 6.3, 3, 2.0, 0.5) * 0.5;
                let (cx, cy, cz) = (px + wx, py + wy, pz + wz);

                // 大陆掩膜
                let cont = noise.fbm3(cx * 1.25, cy * 1.25, cz * 1.25, 5, 2.0, 0.5) + 0.05;
                let sea_t = -0.03;

                let e = if cont > sea_t {
                    let lh = smoothstep(sea_t, 0.55, cont); // 内陆度 0..1
                    let ridges = noise.ridged3(cx * 3.1, cy * 3.1, cz * 3.1, 5, 2.1, 0.5);
                    let mtn = ridges * 4300.0 * smoothstep(0.08, 0.50, lh);
                    let hills = noise.fbm3(cx * 6.0, cy * 6.0, cz * 6.0, 3, 2.0, 0.5) * 380.0;
                    let detail = noise.fbm3(cx * 15.0, cy * 15.0, cz * 15.0, 4, 2.0, 0.5) * 240.0;
                    30.0 + lh * 420.0 + hills + mtn + detail
                } else {
                    let oh = smoothstep(sea_t, -0.60, cont);
                    let rough = noise.fbm3(cx * 9.0, cy * 9.0, cz * 9.0, 3, 2.0, 0.5) * 200.0;
                    -50.0 - oh * oh * 5400.0 - rough
                };

                self.elev[tj * w + ti] = e as f32;
            }
        }
        self.recompute_all();
    }

    // ---------- 聚合 ----------
    pub fn recompute_all(&mut self) {
        for cj in 0..self.ny {
            for ci in 0..self.nx {
                self.recompute_cell(ci, cj);
            }
        }
        self.dirty.fill(false);
    }

    fn recompute_cell(&mut self, ci: usize, cj: usize) {
        let (sx, sy, w) = (self.sx, self.sy, self.w);
        let mut s = 0.0f64;
        let mut s2 = 0.0f64;
        let mut land = 0u32;
        for j in cj * sy..(cj + 1) * sy {
            let row = j * w;
            for i in ci * sx..(ci + 1) * sx {
                let e = self.elev[row + i] as f64;
                s += e;
                s2 += e * e;
                if e > 0.0 {
                    land += 1;
                }
            }
        }
        let n = (sx * sy) as f64;
        let k = cj * self.nx + ci;
        self.sum[k] = s;
        self.sum2[k] = s2;
        self.land[k] = land;
        let m = s / n;
        self.mean[k] = m as f32;
        let var = (s2 / n - m * m).max(0.0);
        self.std[k] = var.sqrt() as f32;
        self.land_frac[k] = land as f32 / n as f32;
    }

    // ---------- 玩家改造 ----------
    /// 笔刷：抬升 / 降低地形。radius_deg 为经度方向角半径。
    /// 返回受影响的模式格子数。
    pub fn apply_brush(&mut self, lon: f64, lat: f64, radius_deg: f64, delta_m: f32) -> usize {
        let clat = lat.to_radians().cos().max(0.05);
        let fi = self.i_of_lon(lon);
        let fj = self.j_of_lat(lat);
        let ri = radius_deg / LON_SPAN * self.w as f64;
        let rj = radius_deg / (2.0 * LAT_MAX) * self.h as f64;
        let ri = ri.max(0.7);
        let rj = rj.max(0.7);
        let _ = clat;

        let i0 = (fi - ri).floor() as i64 - 1;
        let i1 = (fi + ri).ceil() as i64 + 1;
        let j0 = ((fj - rj).floor() as i64 - 1).max(0);
        let j1 = ((fj + rj).ceil() as i64 + 1).min(self.h as i64 - 1);

        let mut touched: Vec<(usize, usize)> = Vec::new();
        for j in j0..=j1 {
            let dj = (j as f64 + 0.5 - fj) / rj;
            for ii in i0..=i1 {
                let mut i = ii;
                let di = (ii as f64 + 0.5 - fi) / ri;
                let d2 = di * di + dj * dj;
                if d2 > 1.0 {
                    continue;
                }
                // 经度环绕
                i = ((i % self.w as i64) + self.w as i64) % self.w as i64;
                let k = j as usize * self.w + i as usize;
                let fall = (1.0 - d2).sqrt();
                let wgt = fall * fall * (3.0 - 2.0 * fall); // smoothstep 边缘
                self.elev[k] += delta_m * wgt as f32;
                let ci = (i as usize) / self.sx;
                let cj = (j as usize) / self.sy;
                if !touched.contains(&(ci, cj)) {
                    touched.push((ci, cj));
                }
            }
        }
        let n = touched.len();
        for (ci, cj) in touched {
            self.recompute_cell(ci, cj);
            self.dirty[cj * self.nx + ci] = true;
        }
        n
    }

    pub fn take_dirty(&mut self) -> Vec<usize> {
        let mut out = Vec::new();
        for k in 0..self.dirty.len() {
            if self.dirty[k] {
                out.push(k);
                self.dirty[k] = false;
            }
        }
        out
    }

    pub fn stats(&self) -> (f32, f32, f32) {
        let mut land = 0usize;
        let mut mx = f32::NEG_INFINITY;
        let mut mn = f32::INFINITY;
        for &e in &self.elev {
            if e > 0.0 {
                land += 1;
            }
            if e > mx {
                mx = e;
            }
            if e < mn {
                mn = e;
            }
        }
        (land as f32 / self.elev.len() as f32, mn, mx)
    }
}
