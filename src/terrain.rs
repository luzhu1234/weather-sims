//! 地形场：球面 fBm 程序生成 + 显示层/模式层聚合 + 笔刷改造。
//!
//! * 显示层 768×384（1:1 等距圆柱投影，纬度 ±80°），模式层 192×96（4:1 聚合）。
//! * 噪声在球面上取样（经纬度 → 单位球坐标），无投影接缝。
//! * 聚合产物：格点平均海拔（地形注入目标）、海拔标准差（后续 GWD 用）、陆地占比。

pub const LAT_MAX: f64 = 80.0;

pub struct Terrain {
    pub w: usize,
    pub h: usize,
    pub mw: usize,
    pub mh: usize,
    pub elev: Vec<f32>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub land_frac: Vec<f32>,
}

impl Terrain {
    pub fn new(w: usize, h: usize, mw: usize, mh: usize) -> Self {
        Self {
            w,
            h,
            mw,
            mh,
            elev: vec![0.0; w * h],
            mean: vec![0.0; mw * mh],
            std: vec![0.0; mw * mh],
            land_frac: vec![0.0; mw * mh],
        }
    }

    // ---------- 球面值噪声 ----------
    fn hash(seed: u64, x: i64, y: i64, z: i64) -> f64 {
        let mut h = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (z as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        (h >> 11) as f64 / (1u64 << 53) as f64
    }

    fn vnoise(seed: u64, x: f64, y: f64, z: f64) -> f64 {
        let xi = x.floor() as i64;
        let yi = y.floor() as i64;
        let zi = z.floor() as i64;
        let fx = x - xi as f64;
        let fy = y - yi as f64;
        let fz = z - zi as f64;
        let fade = |t: f64| t * t * (3.0 - 2.0 * t);
        let (ux, uy, uz) = (fade(fx), fade(fy), fade(fz));
        let corner = |dx: i64, dy: i64, dz: i64| {
            Self::hash(seed, xi + dx, yi + dy, zi + dz)
        };
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let c00 = lerp(corner(0, 0, 0), corner(1, 0, 0), ux);
        let c10 = lerp(corner(0, 1, 0), corner(1, 1, 0), ux);
        let c01 = lerp(corner(0, 0, 1), corner(1, 0, 1), ux);
        let c11 = lerp(corner(0, 1, 1), corner(1, 1, 1), ux);
        lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz)
    }

    fn fbm(seed: u64, x: f64, y: f64, z: f64, oct: usize) -> f64 {
        let (mut a, mut f, mut sum, mut norm) = (1.0, 1.0, 0.0, 0.0);
        for o in 0..oct {
            sum += a * Self::vnoise(seed + o as u64 * 7919, x * f, y * f, z * f);
            norm += a;
            a *= 0.5;
            f *= 2.03;
        }
        sum / norm
    }

    fn ridged(seed: u64, x: f64, y: f64, z: f64, oct: usize) -> f64 {
        let (mut a, mut f, mut sum, mut norm) = (1.0, 1.0, 0.0, 0.0);
        for o in 0..oct {
            let n = Self::vnoise(seed + o as u64 * 6151, x * f, y * f, z * f);
            sum += a * (1.0 - (2.0 * n - 1.0).abs()).powi(2);
            norm += a;
            a *= 0.55;
            f *= 2.11;
        }
        sum / norm
    }

    fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    // ---------- 生成与聚合 ----------
    pub fn generate(&mut self, seed: u64) {
        let dlon = 360.0 / self.w as f64;
        let dlat = 2.0 * LAT_MAX / self.h as f64;
        for j in 0..self.h {
            let lat = LAT_MAX - dlat * (j as f64 + 0.5);
            for i in 0..self.w {
                let lon = -180.0 + dlon * (i as f64 + 0.5);
                let (la, lo) = (lat.to_radians(), lon.to_radians());
                let (sx, sy, sz) = (la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin());
                // 大陆低频 + 细节 + 山脊（球面取样，无接缝）
                let c = Self::fbm(seed, sx * 1.5, sy * 1.5, sz * 1.5, 5);
                let d = Self::fbm(seed ^ 0x1234, sx * 5.5, sy * 5.5, sz * 5.5, 5);
                let r = Self::ridged(seed ^ 0xABCD, sx * 3.2, sy * 3.2, sz * 3.2, 4);
                let land = Self::smoothstep(0.50, 0.56, c);
                let mount = Self::smoothstep(0.55, 0.75, c);
                let e = if land > 0.0 {
                    land * 1500.0 + r * mount * land * 4600.0 + (d - 0.5) * 700.0 * land
                } else {
                    -Self::smoothstep(0.50, 0.28, c) * 5400.0 + (d - 0.5) * 250.0
                };
                self.elev[j * self.w + i] = e.clamp(-6500.0, 7800.0) as f32;
            }
        }
        // 一次 3×3 平滑去高频锯齿
        let src = self.elev.clone();
        for j in 0..self.h {
            for i in 0..self.w {
                let jm = if j == 0 { 0 } else { j - 1 };
                let jp = if j == self.h - 1 { self.h - 1 } else { j + 1 };
                let mut s = 0.0;
                for jj in [jm, j, jp] {
                    for ii in [(i + self.w - 1) % self.w, i, (i + 1) % self.w] {
                        s += src[jj * self.w + ii];
                    }
                }
                self.elev[j * self.w + i] = (s / 9.0) as f32;
            }
        }
        self.aggregate();
    }

    /// 显示层 → 模式层聚合（公开包装，供存档读回后重建 mean/std/land_frac）
    pub fn aggregate_public(&mut self) {
        self.aggregate();
    }

    /// 显示层 → 模式层聚合
    fn aggregate(&mut self) {
        let rx = self.w / self.mw;
        let ry = self.h / self.mh;
        for mj in 0..self.mh {
            for mi in 0..self.mw {
                let (mut sum, mut sum2, mut land, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for j in mj * ry..(mj + 1) * ry {
                    for i in mi * rx..(mi + 1) * rx {
                        let e = self.elev[j * self.w + i] as f64;
                        sum += e;
                        sum2 += e * e;
                        if e > 0.0 {
                            land += 1.0;
                        }
                        n += 1.0;
                    }
                }
                let mean = sum / n;
                let var = (sum2 / n - mean * mean).max(0.0);
                self.mean[mj * self.mw + mi] = mean as f32;
                self.std[mj * self.mw + mi] = var.sqrt() as f32;
                self.land_frac[mj * self.mw + mi] = (land / n) as f32;
            }
        }
    }

    // ---------- 采样与笔刷 ----------
    pub fn i_of_lon(&self, lon: f64) -> f64 {
        (lon + 180.0) / 360.0 * self.w as f64 - 0.5
    }
    pub fn j_of_lat(&self, lat: f64) -> f64 {
        (LAT_MAX - lat) / (2.0 * LAT_MAX) * self.h as f64 - 0.5
    }

    pub fn sample(&self, lon: f64, lat: f64) -> f32 {
        let fi = self.i_of_lon(lon);
        let fj = self.j_of_lat(lat).clamp(0.0, self.h as f64 - 1.001);
        let fx = fi - fi.floor();
        let fy = fj - fj.floor();
        let i0 = (((fi.floor() as i64) % self.w as i64) + self.w as i64) as usize % self.w;
        let i1 = (i0 + 1) % self.w;
        let j0 = fj.floor() as usize;
        let j1 = (j0 + 1).min(self.h - 1);
        let a = self.elev[j0 * self.w + i0] as f64;
        let b = self.elev[j0 * self.w + i1] as f64;
        let c = self.elev[j1 * self.w + i0] as f64;
        let d = self.elev[j1 * self.w + i1] as f64;
        ((a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy) as f32
    }

    /// 高斯笔刷，返回受影响的显示格数。
    pub fn apply_brush(&mut self, lon: f64, lat: f64, radius_deg: f64, amount_m: f32) -> usize {
        if lat.abs() > LAT_MAX {
            return 0;
        }
        let r_lo = (lat - radius_deg).max(-LAT_MAX);
        let r_hi = (lat + radius_deg).min(LAT_MAX);
        let j0 = (self.j_of_lat(r_hi).floor() as i64).max(0) as usize;
        let j1 = ((self.j_of_lat(r_lo).ceil() as i64) + 1).min(self.h as i64) as usize;
        let cl = lat.to_radians().cos().max(0.05);
        let dlon_span = radius_deg / cl;
        let i0 = ((self.i_of_lon(lon - dlon_span).floor() as i64) - 1).rem_euclid(self.w as i64) as usize;
        let i1 = ((self.i_of_lon(lon + dlon_span).ceil() as i64) + 1).rem_euclid(self.w as i64) as usize;
        let (mut cnt, mut touched) = (0usize, false);
        let mut j = j0;
        loop {
            let mut i = i0;
            loop {
                let cell_lon = -180.0 + (i as f64 + 0.5) / self.w as f64 * 360.0;
                let cell_lat = LAT_MAX - (j as f64 + 0.5) / self.h as f64 * 2.0 * LAT_MAX;
                let dlon = (cell_lon - lon + 540.0).rem_euclid(360.0) - 180.0;
                let dx_deg = dlon * cl;
                let dy_deg = cell_lat - lat;
                let d2 = (dx_deg * dx_deg + dy_deg * dy_deg) / (radius_deg * radius_deg);
                if d2 < 1.0 {
                    let w = (-2.2 * d2).exp();
                    let e = self.elev[j * self.w + i] + amount_m * w as f32;
                    self.elev[j * self.w + i] = e.clamp(-6500.0, 7800.0);
                    cnt += 1;
                    touched = true;
                }
                if i == i1 {
                    break;
                }
                i = (i + 1) % self.w;
            }
            if j == j1 || j == self.h - 1 {
                break;
            }
            j += 1;
        }
        if touched {
            self.aggregate();
        }
        cnt
    }

    pub fn stats(&self) -> (f64, f64, f64) {
        let mut land = 0.0;
        let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
        for &e in &self.elev {
            if e > 0.0 {
                land += 1.0;
            }
            mn = mn.min(e);
            mx = mx.max(e);
        }
        (land / self.elev.len() as f64, mn as f64, mx as f64)
    }
}
