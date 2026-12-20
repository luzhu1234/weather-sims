//! 多层等密度面（isopycnal）动力内核 —— 气象后端核心。
//!
//! 设计要点：
//!   * 层厚 h 同时承担"温度"角色：h/H0 = T/288K（等密度面静力关系），
//!     一套状态量同时驱动动力学与热力学。
//!   * 层间耦合用严格静力一致的 Montgomery 势，无虚假能量增长。
//!   * 湿度 q 为被动示踪 + 饱和凝结 → 降水；叠加地形抬升产生地形雨。
//!   * 玩家改造地形 → 限幅 + 升余弦缓变 + 跨层重分配注入，避免激发虚假重力波。

use rand::distributions::Standard;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const G: f64 = 9.81;
pub const R_EARTH: f64 = 6.371e6;
pub const OMEGA: f64 = 7.292e-5;

const T_REF: f64 = 288.0;
const H_LAYER: f64 = 2000.0; // 每层 2 km，5 层共 10 km ≈ 对流层
const MIN_LAYER_H: f64 = 150.0;
const TAU_RELAX: f64 = 20.0 * 86400.0;
const TAU_RELAX_POLE: f64 = 5.0 * 86400.0;
const NU: f64 = 2.0e5;
const NU_Q: f64 = 1.2e5;
const TAU_COND: f64 = 10800.0;
const MAX_DH_PER_DAY: f64 = 200.0;
const DX_CAP_LAT: f64 = 55.0;
const RH_OCEAN: f64 = 0.78;
const RH_LAND: f64 = 0.42;
const TAU_EVAP_OCEAN: f64 = 1.5 * 86400.0;
const TAU_EVAP_LAND: f64 = 8.0 * 86400.0;
const GWD_BASE: f64 = 1.0 / (2.0 * 86400.0);
const ORO_GAIN: f64 = 0.05;
/// 气温垂直递减率 K/m（用于地表温度的海拔订正）
const LAPSE_RATE: f64 = 6.5e-3;
/// 风速上限 m/s（超过即钳制，防止单点发散扩散）
const U_CAP: f64 = 120.0;

/// 饱和比湿（Tetens 公式）。
/// tc 必须限幅：tc → -243.5 时分母趋零、指数溢出，会直接产生 inf/NaN。
#[inline]
pub fn qsat(t_k: f64, p_hpa: f64) -> f64 {
    let tc = (t_k - 273.15).clamp(-80.0, 60.0);
    let p = p_hpa.max(10.0);
    let es = (6.112 * (17.67 * tc / (tc + 243.5)).exp()).min(p * 0.95).max(1e-6);
    (0.622 * es / (p - 0.378 * es).max(1e-3)).clamp(1e-7, 0.5)
}

pub struct Model {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub ncell: usize,

    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    dx: Vec<f64>,
    pub dy: f64,
    cor: Vec<f64>,

    pub href: Vec<f64>,
    rho: Vec<f64>,
    rho_air: Vec<f64>,

    pub topo: Vec<f64>,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub h: Vec<f64>,
    pub q: Vec<f64>,

    tu: Vec<f64>,
    tv: Vec<f64>,
    th: Vec<f64>,
    tq: Vec<f64>,
    u0: Vec<f64>,
    v0: Vec<f64>,
    hs: Vec<f64>,
    q0: Vec<f64>,
    mont: Vec<f64>,
    sup: Vec<f64>,
    slo: Vec<f64>,

    pub h_eq: Vec<f64>,
    pub precip: Vec<f64>,
    pub t_surf: Vec<f64>,
    pub p_surf: Vec<f64>,

    eps: Vec<f64>,
    scratch: Vec<f64>,
    tmp: Vec<f64>,
    std_cache: Vec<f64>,
    land_cache: Vec<f64>,

    pub rate: Vec<f64>,
    pub dt: f64,
    pub steps_per_day: f64,
    pub time_days: f64,
    pub steps: u64,
    day_frac: f64,

    pub noise_amp: f64,
    pub gwd_gain: f64,
    rng: StdRng,

    /// 初始化后的层厚廓线（气候态参考）。地表温度的动力学异常取相对它的偏差，
    /// 这样地形造成的气柱变薄不会直接被误读成"变冷"。
    h_ref: Vec<f64>,
    /// 每格的辐射平衡温度 K（仅纬度函数），用于地表温度计算
    t_eq: Vec<f64>,
}

impl Model {
    pub fn new(nx: usize, ny: usize, nz: usize, lat_max: f64, seed: u64) -> Self {
        let ncell = nx * ny;
        let n = ncell * nz;

        let dlon = 360.0 / nx as f64;
        let dlat = 2.0 * lat_max / ny as f64;
        let dy = dlat.to_radians() * R_EARTH;
        let dx_cap = dlon.to_radians() * R_EARTH * DX_CAP_LAT.to_radians().cos();

        let mut lat = vec![0.0; ny];
        let mut cor = vec![0.0; ny];
        let mut dx = vec![0.0; ny];
        for j in 0..ny {
            let la = lat_max - dlat * (j as f64 + 0.5);
            lat[j] = la;
            cor[j] = 2.0 * OMEGA * la.to_radians().sin();
            dx[j] = (dlon.to_radians() * R_EARTH * la.to_radians().cos()).max(dx_cap);
        }
        let lon: Vec<f64> = (0..nx).map(|i| -180.0 + dlon * (i as f64 + 0.5)).collect();

        let href = vec![H_LAYER; nz];
        let rho: Vec<f64> = (0..nz).map(|l| 1.0 + 0.02 * l as f64).collect();
        let rho_air: Vec<f64> = (0..nz).map(|l| 1.2 * 0.82f64.powi(l as i32)).collect();

        let mut h_eq = vec![0.0; n];
        let mut t_eq = vec![0.0; ncell];
        for j in 0..ny {
            let s = lat[j].to_radians().sin();
            let te = 300.0 - 45.0 * s * s; // 辐射平衡温度 K
            for i in 0..nx {
                t_eq[j * nx + i] = te;
                for l in 0..nz {
                    h_eq[(j * nx + i) * nz + l] = href[l] * te / T_REF;
                }
            }
        }

        let mut m = Self {
            nx,
            ny,
            nz,
            ncell,
            lat,
            lon,
            dx,
            dy,
            cor,
            href,
            rho,
            rho_air,
            topo: vec![0.0; ncell],
            u: vec![0.0; n],
            v: vec![0.0; n],
            h: h_eq.clone(),
            q: vec![0.006; n],
            tu: vec![0.0; n],
            tv: vec![0.0; n],
            th: vec![0.0; n],
            tq: vec![0.0; n],
            u0: vec![0.0; n],
            v0: vec![0.0; n],
            hs: vec![0.0; n],
            q0: vec![0.0; n],
            mont: vec![0.0; n],
            sup: vec![0.0; n],
            slo: vec![0.0; n],
            h_eq,
            precip: vec![0.0; ncell],
            t_surf: vec![288.0; ncell],
            p_surf: vec![1013.0; ncell],
            eps: vec![0.0; ncell],
            scratch: vec![0.0; ncell],
            tmp: vec![0.0; ncell],
            std_cache: vec![0.0; ncell],
            land_cache: vec![0.0; ncell],
            rate: vec![0.0; ncell],
            dt: 60.0,
            steps_per_day: 1440.0,
            time_days: 0.0,
            steps: 0,
            day_frac: 0.0,
            noise_amp: 1.0,
            gwd_gain: 1.0,
            rng: StdRng::seed_from_u64(seed),
            h_ref: h_eq.clone(),
            t_eq,
        };

        let htot: f64 = m.href.iter().sum();
        let c = (G * htot).sqrt() + 60.0;
        let hmin = m.dx.iter().cloned().fold(f64::INFINITY, f64::min).min(m.dy);
        m.dt = 0.35 * hmin / c;
        m.steps_per_day = 86400.0 / m.dt;
        m
    }

    /// 用初始地形初始化：地转平衡风场 + 小扰动打破对称
    pub fn init_from_terrain(&mut self, mean: &[f32], std: &[f32], land: &[f32]) {
        for k in 0..self.ncell {
            self.topo[k] = mean[k] as f64;
            self.std_cache[k] = std[k] as f64;
            self.land_cache[k] = land[k] as f64;
        }
        // ---- 关键：气柱厚度补偿地形，使自由面 η = topo + Σh 近似水平 ----
        // 若不补偿，几千米的地形起伏会让 Montgomery 势产生巨大水平梯度，
        // 地转初始化算出上万 m/s 的风，模型立刻发散（这就是降水 NaN /
        // 温度归零 / 风速爆表的根因）。
        let nz = self.nz;
        let htot_ref: f64 = self.href.iter().sum();
        let topo_ref: f64 = self.topo.iter().sum::<f64>() / self.ncell as f64;
        let min_total = nz as f64 * MIN_LAYER_H * 2.0;

        let mut rng = StdRng::seed_from_u64(20261030);
        for k in 0..self.ncell {
            let target = (htot_ref - (self.topo[k] - topo_ref)).max(min_total);
            let w: f64 = (0..nz).map(|l| self.h_eq[k * nz + l]).sum();
            let w = if w > 1.0 { w } else { 1.0 };
            for l in 0..nz {
                let p = k * nz + l;
                let frac = self.h_eq[p] / w;
                self.h[p] = (target * frac) * (1.0 + 0.004 * rng.sample::<f64, _>(Standard));
                self.q[p] = 0.006;
            }
        }
        self.h_ref.copy_from_slice(&self.h);
        self.compute_montgomery();

        // 地转平衡：u = -(1/f) dM/dy, v = (1/f) dM/dx
        for j in 0..self.ny {
            let jp = (j + 1).min(self.ny - 1);
            let jm = j.saturating_sub(1);
            let dy2 = self.dy * (jp as f64 - jm as f64).max(1.0);
            for i in 0..self.nx {
                let ip = (i + 1) % self.nx;
                let im = (i + self.nx - 1) % self.nx;
                for l in 0..nz {
                    let f = self.cor[j];
                    let f = if f.abs() < 2.0e-5 {
                        if f >= 0.0 { 2.0e-5 } else { -2.0e-5 }
                    } else { f };
                    let b = (j * self.nx + i) * self.nz + l;
                    let dMdy = (self.mont[(jp * self.nx + i) * self.nz + l]
                        - self.mont[(jm * self.nx + i) * self.nz + l]) / dy2;
                    let dMdx = (self.mont[(j * self.nx + ip) * self.nz + l]
                        - self.mont[(j * self.nx + im) * self.nz + l]) / (2.0 * self.dx[j]);
                    self.u[b] = (-dMdy / f).clamp(-80.0, 80.0);
                    self.v[b] = (dMdx / f).clamp(-80.0, 80.0);
                }
            }
        }
        self.physics();
    }

    fn compute_montgomery(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        for j in 0..ny {
            for i in 0..nx {
                let b = (j * nx + i) * nz;
                let mut s = 0.0;
                for l in (0..nz).rev() {
                    s += self.h[b + l];
                    self.sup[b + l] = s;
                }
                let mut t = 0.0;
                for l in 0..nz {
                    self.slo[b + l] = t;
                    t += self.rho[l] * self.h[b + l];
                }
                let hs = self.topo[j * nx + i];
                for l in 0..nz {
                    self.mont[b + l] = G * (hs + self.sup[b + l]) + G * self.slo[b + l] / self.rho[l];
                }
            }
        }
    }

    #[inline]
    fn relax_tau(&self, j: usize) -> f64 {
        if self.lat[j].abs() > 62.0 { TAU_RELAX_POLE } else { TAU_RELAX }
    }

    #[inline]
    fn drag_gwd(&self, k: usize) -> (f64, f64) {
        let lf = self.land_cache[k];
        let rough = (self.std_cache[k] / 800.0).min(3.0);
        let drag = (1.0 - lf) / (4.0 * 86400.0) + lf / (1.2 * 86400.0) + rough / (6.0 * 86400.0);
        let gwd = GWD_BASE * self.gwd_gain * rough * rough;
        (drag, gwd)
    }

    fn update_noise(&mut self) {
        let phi = (-self.dt / (2.0 * 86400.0)).exp();
        let sigma = 2.2e-5 * self.noise_amp * (1.0 - phi * phi).sqrt();
        let (nx, ny) = (self.nx, self.ny);
        for k in 0..self.ncell {
            let xi: f64 = self.rng.sample(Standard);
            self.scratch[k] = phi * self.eps[k] + sigma * (xi * 2.0 - 1.0);
        }
        // 两遍 [1,2,1] 平滑 → 空间相关红噪声（白噪声会被扩散立刻抹平）
        self.tmp.copy_from_slice(&self.scratch);
        for _ in 0..2 {
            for j in 0..ny {
                for i in 0..nx {
                    let im = (i + nx - 1) % nx;
                    let ip = (i + 1) % nx;
                    self.scratch[j * nx + i] =
                        0.25 * self.tmp[j * nx + im] + 0.5 * self.tmp[j * nx + i] + 0.25 * self.tmp[j * nx + ip];
                }
            }
            for j in 0..ny {
                let jm = if j == 0 { 0 } else { j - 1 };
                let jp = if j == ny - 1 { ny - 1 } else { j + 1 };
                for i in 0..nx {
                    self.tmp[j * nx + i] = 0.25 * self.scratch[jm * nx + i]
                        + 0.5 * self.scratch[j * nx + i]
                        + 0.25 * self.scratch[jp * nx + i];
                }
            }
        }
        self.eps.copy_from_slice(&self.tmp);
    }

    fn tendency(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        self.compute_montgomery();
        self.update_noise();

        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let f = self.cor[j];
            let i2dx = 1.0 / (2.0 * self.dx[j]);
            let i2dy = 1.0 / (2.0 * self.dy * (jp as f64 - jm as f64).max(1.0));
            let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
            let idy2 = 1.0 / (self.dy * self.dy);
            let tau = self.relax_tau(j);
            let row = j * nx;
            let row_n = jp * nx;
            let row_s = jm * nx;

            for i in 0..nx {
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                let b = (row + i) * nz;
                let be = (row + ip) * nz;
                let bw = (row + im) * nz;
                let bn = (row_n + i) * nz;
                let bs = (row_s + i) * nz;
                let k = row + i;
                let (drag, gwd) = self.drag_gwd(k);
                let eps = self.eps[k];

                for l in 0..nz {
                    let p = b + l;
                    let uu = self.u[p];
                    let vv = self.v[p];
                    let hh = self.h[p];
                    let qq = self.q[p];

                    let dmdx = (self.mont[be + l] - self.mont[bw + l]) * i2dx;
                    let dmdy = (self.mont[bn + l] - self.mont[bs + l]) * i2dy;
                    let dudx = (self.u[be + l] - self.u[bw + l]) * i2dx;
                    let dudy = (self.u[bn + l] - self.u[bs + l]) * i2dy;
                    let dvdx = (self.v[be + l] - self.v[bw + l]) * i2dx;
                    let dvdy = (self.v[bn + l] - self.v[bs + l]) * i2dy;
                    let dhdx = (self.h[be + l] - self.h[bw + l]) * i2dx;
                    let dhdy = (self.h[bn + l] - self.h[bs + l]) * i2dy;
                    let dqdx = (self.q[be + l] - self.q[bw + l]) * i2dx;
                    let dqdy = (self.q[bn + l] - self.q[bs + l]) * i2dy;

                    let lapu = (self.u[be + l] + self.u[bw + l] - 2.0 * uu) * idx2
                        + (self.u[bn + l] + self.u[bs + l] - 2.0 * uu) * idy2;
                    let lapv = (self.v[be + l] + self.v[bw + l] - 2.0 * vv) * idx2
                        + (self.v[bn + l] + self.v[bs + l] - 2.0 * vv) * idy2;
                    let laph = (self.h[be + l] + self.h[bw + l] - 2.0 * hh) * idx2
                        + (self.h[bn + l] + self.h[bs + l] - 2.0 * hh) * idy2;
                    let lapq = (self.q[be + l] + self.q[bw + l] - 2.0 * qq) * idx2
                        + (self.q[bn + l] + self.q[bs + l] - 2.0 * qq) * idy2;

                    self.tu[p] = f * vv - uu * dudx - vv * dudy - dmdx + NU * lapu;
                    self.tv[p] = -f * uu - uu * dvdx - vv * dvdy - dmdy + NU * lapv;
                    self.th[p] = -uu * dhdx - vv * dhdy - hh * (dudx + dvdy) + NU * laph
                        - (hh - self.h_eq[p]) / tau + eps;
                    self.tq[p] = -uu * dqdx - vv * dqdy + NU_Q * lapq;
                }

                let pb = b + nz - 1;
                let ub = self.u[pb];
                let vb = self.v[pb];
                let sp = (ub * ub + vb * vb).sqrt();
                let tot = drag + gwd * (1.0 + 0.06 * sp);
                self.tu[pb] -= tot * ub;
                self.tv[pb] -= tot * vb;
            }
        }
    }

    // ---------- 时间推进（SSP-RK3） ----------
    pub fn step(&mut self, terrain_mean: &[f32], terrain_std: &[f32], terrain_land: &[f32]) {
        let n = self.ncell * self.nz;
        self.u0.copy_from_slice(&self.u);
        self.v0.copy_from_slice(&self.v);
        self.hs.copy_from_slice(&self.h);
        self.q0.copy_from_slice(&self.q);

        self.tendency();
        for p in 0..n {
            self.u[p] = self.u0[p] + self.dt * self.tu[p];
            self.v[p] = self.v0[p] + self.dt * self.tv[p];
            self.h[p] = self.hs[p] + self.dt * self.th[p];
            self.q[p] = self.q0[p] + self.dt * self.tq[p];
        }
        self.tendency();
        for p in 0..n {
            self.u[p] = (3.0 * self.u0[p] + self.u[p] + self.dt * self.tu[p]) * 0.25;
            self.v[p] = (3.0 * self.v0[p] + self.v[p] + self.dt * self.tv[p]) * 0.25;
            self.h[p] = (3.0 * self.hs[p] + self.h[p] + self.dt * self.th[p]) * 0.25;
            self.q[p] = (3.0 * self.q0[p] + self.q[p] + self.dt * self.tq[p]) * 0.25;
        }
        self.tendency();
        for p in 0..n {
            self.u[p] = (self.u0[p] + 2.0 * (self.u[p] + self.dt * self.tu[p])) / 3.0;
            self.v[p] = (self.v0[p] + 2.0 * (self.v[p] + self.dt * self.tv[p])) / 3.0;
            self.h[p] = (self.hs[p] + 2.0 * (self.h[p] + self.dt * self.th[p])) / 3.0;
            self.q[p] = (self.q0[p] + 2.0 * (self.q[p] + self.dt * self.tq[p])) / 3.0;
        }

        self.inject_terrain(terrain_mean);
        self.physics();
        self.sanitize();

        self.steps += 1;
        self.day_frac += self.dt / 86400.0;
        self.time_days += self.dt / 86400.0;
        if self.day_frac >= 1.0 {
            self.day_frac -= 1.0;
            self.begin_day(terrain_mean);
        }
        self.update_surface(terrain_std, terrain_land);
    }

    /// 数值兜底：把非有限值、负层厚、超速风拉回合法范围。
    /// 单点发散若不加拦截，几十步内就会污染整个场并让所有诊断量变 NaN。
    fn sanitize(&mut self) {
        let n = self.ncell * self.nz;
        let floor = MIN_LAYER_H * 0.5;
        for p in 0..n {
            if !self.h[p].is_finite() || self.h[p] < floor {
                self.h[p] = self.h_ref[p].max(MIN_LAYER_H);
            }
            if !self.u[p].is_finite() {
                self.u[p] = 0.0;
            } else if self.u[p] > U_CAP {
                self.u[p] = U_CAP;
            } else if self.u[p] < -U_CAP {
                self.u[p] = -U_CAP;
            }
            if !self.v[p].is_finite() {
                self.v[p] = 0.0;
            } else if self.v[p] > U_CAP {
                self.v[p] = U_CAP;
            } else if self.v[p] < -U_CAP {
                self.v[p] = -U_CAP;
            }
            if !self.q[p].is_finite() || self.q[p] < 0.0 {
                self.q[p] = 1e-4;
            } else if self.q[p] > 0.06 {
                self.q[p] = 0.06;
            }
        }
    }

    pub fn update_surface(&mut self, std: &[f32], land: &[f32]) {
        for k in 0..self.ncell {
            self.std_cache[k] = std[k] as f64;
            self.land_cache[k] = land[k] as f64;
        }
    }

    /// 日界：重算待注入量并限幅（每模式日最多 200 m）
    pub fn begin_day(&mut self, terrain_mean: &[f32]) {
        for k in 0..self.ncell {
            let pending = terrain_mean[k] as f64 - self.topo[k];
            self.rate[k] = if pending.abs() < 1.0 { pending } else { pending.clamp(-MAX_DH_PER_DAY, MAX_DH_PER_DAY) };
        }
    }

    /// 升余弦缓变注入：速率在日界两端为 0，无冲激强迫
    fn inject_terrain(&mut self, terrain_mean: &[f32]) {
        let w = std::f64::consts::FRAC_PI_2 * (std::f64::consts::PI * self.day_frac).sin();
        let frac = self.dt / 86400.0;
        let nz = self.nz;
        for k in 0..self.ncell {
            let r = self.rate[k];
            if r == 0.0 { continue; }
            let dh = r * w * frac;
            if dh.abs() < 1e-9 { continue; }
            self.topo[k] += dh;
            if dh > 0.0 {
                // 地形升高：自底向上跨层吸收（每层留 MIN_LAYER_H 地板）
                let mut rem = dh;
                for l in (0..nz).rev() {
                    let p = k * nz + l;
                    let take = rem.min((self.h[p] - MIN_LAYER_H).max(0.0));
                    self.h[p] -= take;
                    rem -= take;
                    if rem <= 1e-9 { break; }
                }
            } else {
                // 地形降低：按比例回补各层厚度
                let add = -dh;
                let tot: f64 = (0..nz).map(|l| self.h[k * nz + l]).sum();
                if tot > 1.0 {
                    for l in 0..nz {
                        self.h[k * nz + l] += add * self.h[k * nz + l] / tot;
                    }
                } else {
                    self.h[k * nz + nz - 1] += add;
                }
            }
            let _ = terrain_mean;
        }
    }

    /// 蒸发 / 凝结 / 地形雨 / 诊断量
    fn physics(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let dt = self.dt;
        let cond_frac = 1.0 - (-dt / TAU_COND).exp();

        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                let b = k * nz;

                // 地面气压 = g·Σρh / 100（hPa）
                let mut acc = 0.0;
                for l in 0..nz {
                    acc += self.rho[l] * self.h[b + l];
                }
                let psurf = G * acc / 100.0;
                self.p_surf[k] = psurf;

                // ---- 地表温度 ----
                // 不能直接用 T_REF*h/href：山区气柱被地形挤薄后该式会给出
                // 几十 K 的荒谬值（这就是 -273°C 的来源）。改为：
                //   辐射平衡温度（纬度） - 递减率×海拔 + 动力学异常
                // 动力学异常取相对初始廓线的偏差并限幅，避免层厚变化被误读成降温。
                let t_dyn = T_REF
                    * (self.h[b + nz - 1] / self.h_ref[b + nz - 1].max(1.0) - 1.0)
                        .clamp(-0.12, 0.12);
                let topo_eff = self.topo[k].max(0.0);
                let t_s = (self.t_eq[k] - LAPSE_RATE * topo_eff + t_dyn).clamp(180.0, 340.0);
                self.t_surf[k] = t_s;

                // --- 蒸发（底层，海洋快、陆地慢） ---
                let lf = self.land_cache[k];
                let qs_s = qsat(t_s, psurf);
                let (target, tau_e) = if lf > 0.5 {
                    (qs_s * RH_LAND, TAU_EVAP_LAND)
                } else {
                    (qs_s * RH_OCEAN, TAU_EVAP_OCEAN)
                };
                let pb = b + nz - 1;
                self.q[pb] += (target - self.q[pb]) * (1.0 - (-dt / tau_e).exp());

                // --- 凝结降水 ---
                // 每步凝结水柱 = dq·ρ·h [kg/m² = mm]；乘 86400/dt 得 mm/日。
                let mut mm_day = 0.0;
                let mut acc2 = 0.0;
                for l in 0..nz {
                    let p = b + l;
                    let pm = (G * (acc2 + 0.5 * self.rho[l] * self.h[b + l]) / 100.0).max(50.0);
                    acc2 += self.rho[l] * self.h[b + l];
                    let t = (T_REF * self.h[p] / self.href[l]).clamp(180.0, 340.0);
                    let qs = qsat(t, pm);
                    let excess = self.q[p] - qs;
                    if excess > 0.0 {
                        let dq = (excess * cond_frac).min(self.q[p]).max(0.0);
                        self.q[p] -= dq;
                        mm_day += dq * self.rho_air[l] * self.h[p] * 86400.0 / dt;
                    }
                }

                // --- 地形雨：气流爬坡 ---
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                let jp = (j + 1).min(ny - 1);
                let jm = j.saturating_sub(1);
                let dhdx = (self.topo[j * nx + ip] - self.topo[j * nx + im]) / (2.0 * self.dx[j]);
                let dhdy = (self.topo[jp * nx + i] - self.topo[jm * nx + i])
                    / (2.0 * self.dy * (jp as f64 - jm as f64).max(1.0));
                let w_s = self.u[pb] * dhdx + self.v[pb] * dhdy;
                if w_s > 0.0 {
                    mm_day += ORO_GAIN * w_s * self.q[pb] * self.rho_air[nz - 1] * 86400.0;
                }

                // 限幅：spin-up 初期水汽过饱和会产生瞬态大值，钳到合理区间
                mm_day = if mm_day.is_finite() {
                    mm_day.clamp(0.0, 300.0)
                } else {
                    0.0
                };
                let sm = (dt / 3600.0).min(1.0);
                self.precip[k] += (mm_day - self.precip[k]) * sm;
                if !self.precip[k].is_finite() {
                    self.precip[k] = 0.0;
                }
            }
        }
    }

    // ---------- 采样（供渲染） ----------
    /// 在模式网格上双线性采样（fi,fj 为连续格点坐标）
    pub fn sample_cell(f: &[f64], nx: usize, ny: usize, fi: f64, fj: f64) -> f64 {
        let fj = fj.clamp(0.0, ny as f64 - 1.001);
        let fx = fi - fi.floor();
        let fy = fj - fj.floor();
        let i0 = (((fi.floor() as i64) % nx as i64) + nx as i64) as usize % nx;
        let i1 = (i0 + 1) % nx;
        let j0 = fj.floor() as usize;
        let j1 = (j0 + 1).min(ny - 1);
        let a = f[j0 * nx + i0];
        let b = f[j0 * nx + i1];
        let c = f[j1 * nx + i0];
        let d = f[j1 * nx + i1];
        (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy
    }

    pub fn fi_of_lon(&self, lon: f64) -> f64 {
        (lon + 180.0) / 360.0 * self.nx as f64 - 0.5
    }
    pub fn fj_of_lat(&self, lat: f64, lat_max: f64) -> f64 {
        (lat_max - lat) / (2.0 * lat_max) * self.ny as f64 - 0.5
    }

    pub fn stats(&self) -> (f64, f64, f64, f64) {
        let mut umax = 0.0f64;
        let mut pmax = 0.0f64;
        let mut psum = 0.0f64;
        let mut tsum = 0.0f64;
        for k in 0..self.ncell {
            let p = k * self.nz + self.nz - 1;
            let s = (self.u[p] * self.u[p] + self.v[p] * self.v[p]).sqrt();
            if s > umax { umax = s; }
            if self.precip[k] > pmax { pmax = self.precip[k]; }
            psum += self.precip[k];
            tsum += self.t_surf[k];
        }
        (umax, pmax, psum / self.ncell as f64, tsum / self.ncell as f64)
    }
}
