//! M2 内核：显式浅水方程（自由面 + 重力波）。
//!
//! 相对 M1（位涡平流、刚盖式 D）的物理增量：
//!   * 真实自由面 η：重力外波、地转适应、质量连续性全部成为动态过程；
//!     改地形时柱质量真实减少（山体 displaces 大气），地面气压下降，
//!     邻近气压梯度驱动调整流——与真实大气一致。
//!   * 质量严格守恒（通量形式 + 刚壁零通量）。
//!
//! 方程（矢量不变形式，A 网格，无平流抵消项噪声）：
//!   ∂u/∂t = −g∇η·x − ∂xK + (f+ζ)v − drag     （K = (u²+v²)/2）
//!   ∂v/∂t = −g∇η·y − ∂yK − (f+ζ)u − drag
//!   ∂η/∂t = −∇·(u(D̄+η))                      （通量形式，D̄ = H₀ − topo）
//! 时间积分：leapfrog + Roberts 滤波，全显式。
//!
//! ⚠ 工程决策记录：曾实现半隐式（Hoskins-Simmons 时均 + Helmholtz PCG），
//!   但单层场景下时层分裂的一致性 bug 密集（地转平衡符号、两层投影、
//!   滤波对象、非守恒散度），且显式小步长实测算力反而更低
//!   （dt=150s 无迭代求解器，~20 ms/模式日）。半隐式技术留给 M3
//!   三维原始方程（那里 dt=150 的显式代价才不可接受）。
//!
//! 稳定性 checklist（dt=150 s）：
//!   * 重力波 CFL：150×313/1.19e5 = 0.39 ✓
//!   * 平流 CFL：150×130/1.19e5 = 0.16 ✓（u 钳 130）
//!   * Coriolis：dt·f = 0.02 ✓
//!   * κ4·dt·λ²(2dx,最小dx) = 0.023 ✓

use crate::model::{bilinear, Diag, DynCore, ProfileLevel, StateSample};
use crate::protocol::us76;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const OMEGA: f64 = 7.292e-5;
pub const R_EARTH: f64 = 6.371e6;
pub const G: f64 = 9.81;

const H0: f64 = 10000.0; // 参考柱厚度 m（≈对流层）
const D_MIN: f64 = 600.0; // 柱厚度地板
const MAX_DH_PER_DAY: f64 = 200.0; // 地形注入限幅 m/模式日
const TAU_INJ: f64 = 86400.0; // 地形指数趋近时标 s
const DT: f64 = 150.0; // 时间步 s（全 CFL 舒适）
const KAPPA: f64 = 2.0e4; // 动量 Laplacian 扩散 m²/s
const KAPPA4: f64 = 5.0e14; // 动量双调和 m⁴/s（稳定上限内）
const ASS: f64 = 0.08; // Roberts/Asselin 滤波系数
const U_CAP: f64 = 130.0; // 风速硬钳（平流 CFL 上限）
const R_EKMAN: f64 = 1.0 / (10.0 * 86400.0); // 基础 Ekman 消散
const DX_CAP_LAT: f64 = 55.0;

pub struct ShallowSi {
    nx: usize,
    ny: usize,
    lat_max: f64,
    dlon: f64,
    dy: f64,
    lat: Vec<f64>,
    cor: Vec<f64>,
    dx: Vec<f64>,

    u: Vec<f64>,
    v: Vec<f64>,
    eta: Vec<f64>, // 自由面异常 m（D = D̄ + η）
    u_old: Vec<f64>,
    v_old: Vec<f64>,
    eta_old: Vec<f64>,
    tu: Vec<f64>,
    tv: Vec<f64>,
    teta: Vec<f64>,
    zeta: Vec<f64>, // 诊断相对涡度
    pv: Vec<f64>,   // 诊断位涡 (ζ+f)/D
    depth: Vec<f64>, // 诊断 D = D̄ + η

    topo: Vec<f64>,
    topo_target: Vec<f32>,
    dbar: Vec<f64>, // D̄ = H₀ − topo（≥D_MIN）

    scratch: Vec<f64>,
    scratch2: Vec<f64>,

    dt: f64,
    t_days: f64,
    first: bool,
    gwd_gain: f64,
    /// 初始扰动振幅（0 = 完美对称场）
    pub noise_amp: f64,
    rng: StdRng,
}

impl ShallowSi {
    pub fn new(nx: usize, ny: usize, lat_max: f64, seed: u64) -> Self {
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

        Self {
            nx,
            ny,
            lat_max,
            dlon,
            dy,
            lat,
            cor,
            dx,
            u: vec![0.0; nx * ny],
            v: vec![0.0; nx * ny],
            eta: vec![0.0; nx * ny],
            u_old: vec![0.0; nx * ny],
            v_old: vec![0.0; nx * ny],
            eta_old: vec![0.0; nx * ny],
            tu: vec![0.0; nx * ny],
            tv: vec![0.0; nx * ny],
            teta: vec![0.0; nx * ny],
            zeta: vec![0.0; nx * ny],
            pv: vec![0.0; nx * ny],
            depth: vec![H0; nx * ny],
            topo: vec![0.0; nx * ny],
            topo_target: vec![0.0; nx * ny],
            dbar: vec![H0; nx * ny],
            scratch: vec![0.0; nx * ny],
            scratch2: vec![0.0; nx * ny],
            dt: DT,
            t_days: 0.0,
            first: true,
            gwd_gain: 1.0,
            noise_amp: 1.0,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// 初始化：零平均输运纬向急流 + 地转平衡 η + 小扰动。
    /// 地转平衡（由动量方程 0 = −gη_y − (f+ζ)u）：∂η/∂y = −(f+ζ)u/g ≈ −fu/g。
    /// ⚠ 方向不可反：西风急流北侧为低压。自南壁向上积分，均值归零。
    pub fn init_flow(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let mut u_prof = vec![0.0; ny];
        for j in 0..ny {
            let phi = self.lat[j];
            let jets = 28.0 * (-((phi.abs() - 45.0) / 12.0).powi(2)).exp();
            let trades = -8.0 * (-(phi / 22.0).powi(2)).exp();
            u_prof[j] = jets + trades;
        }
        let um = u_prof.iter().sum::<f64>() / ny as f64;
        for v in u_prof.iter_mut() {
            *v -= um;
        }
        for j in 0..ny {
            for i in 0..nx {
                self.u[j * nx + i] = u_prof[j];
                self.v[j * nx + i] = 0.0;
                self.eta[j * nx + i] = 0.0;
            }
        }
        // 地转平衡 η（自南壁向上积分；η_y = −fu/g）
        for j in 1..ny {
            let dy_m = (self.lat[j] - self.lat[j - 1]).to_radians() * R_EARTH;
            let fu = 0.5 * (self.cor[j] * u_prof[j] + self.cor[j - 1] * u_prof[j - 1]);
            let deta = -fu * dy_m / G;
            for i in 0..nx {
                self.eta[j * nx + i] = self.eta[(j - 1) * nx + i] + deta;
            }
        }
        let em = self.eta.chunks(nx).map(|r| r[0]).sum::<f64>() / ny as f64;
        for e in self.eta.iter_mut() {
            *e -= em;
        }
        if self.noise_amp > 0.0 {
            for e in self.eta.iter_mut() {
                *e += self.noise_amp * 0.3 * (self.rng.r#gen::<f64>() * 2.0 - 1.0);
            }
        }
        self.update_diagnostics();
        self.u_old.copy_from_slice(&self.u);
        self.v_old.copy_from_slice(&self.v);
        self.eta_old.copy_from_slice(&self.eta);
        self.first = true;
    }

    /// 诊断场：ζ、D、q
    fn update_diagnostics(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx = 1.0 / (2.0 * self.dx[j]);
            let idy = 1.0 / (self.dy * (jp as f64 - jm as f64).max(1.0));
            for i in 0..nx {
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                let k = j * nx + i;
                let z = (self.v[j * nx + ip] - self.v[j * nx + im]) * idx
                    - (self.u[jp * nx + i] - self.u[jm * nx + i]) * idy;
                self.zeta[k] = z;
                self.depth[k] = self.dbar[k] + self.eta[k];
                self.pv[k] = (z + self.cor[j]) / self.depth[k].max(1.0);
            }
        }
    }

    /// 地形注入（同 M1：指数趋近 + 限幅；改 D̄ 时返回 true）
    fn inject(&mut self) -> bool {
        let cap = MAX_DH_PER_DAY * self.dt / 86400.0;
        let approach = 1.0 - (-(self.dt / TAU_INJ)).exp();
        let mut changed = false;
        for k in 0..self.topo.len() {
            let want = self.topo_target[k] as f64 - self.topo[k];
            let dh = (want * approach).clamp(-cap, cap);
            if dh != 0.0 {
                self.topo[k] += dh;
                self.dbar[k] = (H0 - self.topo[k]).max(D_MIN);
                changed = true;
            }
        }
        changed
    }

    fn sanitize(&mut self) -> usize {
        let mut bad = 0;
        for k in 0..self.u.len() {
            if !self.u[k].is_finite() {
                self.u[k] = 0.0;
                bad += 1;
            }
            if !self.v[k].is_finite() {
                self.v[k] = 0.0;
                bad += 1;
            }
            if !self.eta[k].is_finite() {
                self.eta[k] = 0.0;
                bad += 1;
            }
            self.u[k] = self.u[k].clamp(-U_CAP, U_CAP);
            self.v[k] = self.v[k].clamp(-U_CAP, U_CAP);
            let eta_min = D_MIN - self.dbar[k];
            if self.eta[k] < eta_min {
                self.eta[k] = eta_min;
            }
            if self.eta[k] > 2000.0 {
                self.eta[k] = 2000.0;
            }
        }
        // 刚壁：法向速度为零（质量守恒的边界条件）
        let nx = self.nx;
        let last = (self.ny - 1) * nx;
        for i in 0..nx {
            self.v[i] = 0.0;
            self.v[last + i] = 0.0;
        }
        bad
    }
}

impl DynCore for ShallowSi {
    fn name(&self) -> &'static str {
        "SHALLOW / v2（显式浅水：自由面 + 重力波，dt=150s）"
    }
    fn nx(&self) -> usize {
        self.nx
    }
    fn ny(&self) -> usize {
        self.ny
    }
    fn lat_max(&self) -> f64 {
        self.lat_max
    }
    fn lat_row(&self, j: usize) -> f64 {
        self.lat[j]
    }
    fn lon_col(&self, i: usize) -> f64 {
        -180.0 + self.dlon * (i as f64 + 0.5)
    }
    fn fi_of_lon(&self, lon: f64) -> f64 {
        (lon + 180.0) / 360.0 * self.nx as f64 - 0.5
    }
    fn fj_of_lat(&self, lat: f64) -> f64 {
        (self.lat_max - lat) / (2.0 * self.lat_max) * self.ny as f64 - 0.5
    }

    fn step(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        let geometry_changed = self.inject();
        if geometry_changed {
            // 几何（D̄）变化步：重启 leapfrog（M1 教训）
            self.u_old.copy_from_slice(&self.u);
            self.v_old.copy_from_slice(&self.v);
            self.eta_old.copy_from_slice(&self.eta);
            self.first = true;
        }
        self.update_diagnostics();

        // ---- pass A：u,v 的 Laplacian（供双调和项） ----
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
            let idy2 = 1.0 / (self.dy * self.dy);
            for i in 0..nx {
                let k = j * nx + i;
                let im = (i + nx - 1) % nx;
                let ip = (i + 1) % nx;
                self.scratch[k] = (self.u[j * nx + ip] + self.u[j * nx + im] - 2.0 * self.u[k])
                    * idx2
                    + (self.u[jp * nx + i] + self.u[jm * nx + i] - 2.0 * self.u[k]) * idy2;
                self.scratch2[k] = (self.v[j * nx + ip] + self.v[j * nx + im] - 2.0 * self.v[k])
                    * idx2
                    + (self.v[jp * nx + i] + self.v[jm * nx + i] - 2.0 * self.v[k]) * idy2;
            }
        }

        // ---- pass B：显式倾向（全量：气压梯度不分裂，直接进倾向） ----
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx = 1.0 / (2.0 * self.dx[j]);
            let idy = 1.0 / (self.dy * (jp as f64 - jm as f64).max(1.0));
            let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
            let idy2 = 1.0 / (self.dy * self.dy);
            for i in 0..nx {
                let k = j * nx + i;
                let im = (i + nx - 1) % nx;
                let ip = (i + 1) % nx;
                let ke = 0.5 * (self.u[j * nx + ip].powi(2) + self.v[j * nx + ip].powi(2));
                let kw = 0.5 * (self.u[j * nx + im].powi(2) + self.v[j * nx + im].powi(2));
                let kn = 0.5 * (self.u[jp * nx + i].powi(2) + self.v[jp * nx + i].powi(2));
                let ks = 0.5 * (self.u[jm * nx + i].powi(2) + self.v[jm * nx + i].powi(2));
                let zc = self.zeta[k];
                let fc = self.cor[j];
                let r = R_EKMAN
                    * self.gwd_gain
                    * (0.3 + 3.0 * (self.topo[k] / 1500.0).clamp(0.0, 3.0));
                let ulap1 = self.scratch[k];
                let ulap2 = (self.scratch[j * nx + ip] + self.scratch[j * nx + im] - 2.0 * ulap1)
                    * idx2
                    + (self.scratch[jp * nx + i] + self.scratch[jm * nx + i] - 2.0 * ulap1) * idy2;
                let vlap1 = self.scratch2[k];
                let vlap2 = (self.scratch2[j * nx + ip] + self.scratch2[j * nx + im] - 2.0 * vlap1)
                    * idx2
                    + (self.scratch2[jp * nx + i] + self.scratch2[jm * nx + i] - 2.0 * vlap1)
                        * idy2;
                self.tu[k] = -G
                    * (self.eta[j * nx + ip] - self.eta[j * nx + im])
                    * idx
                    - (ke - kw) * idx
                    + (fc + zc) * self.v[k]
                    - r * self.u[k]
                    + KAPPA * ulap1
                    - KAPPA4 * ulap2;
                self.tv[k] = -G
                    * (self.eta[jp * nx + i] - self.eta[jm * nx + i])
                    * idy
                    - (kn - ks) * idy
                    - (fc + zc) * self.u[k]
                    - r * self.v[k]
                    + KAPPA * vlap1
                    - KAPPA4 * vlap2;
            }
        }

        // ---- 通量形式连续方程：tη = −∇·(u·D)（真面通量：telescoping 精确闭合） ----
        // 面通量 = 相邻两格平均（速度×柱厚），x 向周期、y 向壁面为零（v壁=0）。
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx = 1.0 / self.dx[j];
            let idy = 1.0 / self.dy;
            for i in 0..nx {
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                let k = j * nx + i;
                // x 向面通量（周期：face i±1/2）
                let fe = 0.25 * (self.u[k] + self.u[j * nx + ip])
                    * (self.depth[k] + self.depth[j * nx + ip]);
                let fw = 0.25 * (self.u[k] + self.u[j * nx + im])
                    * (self.depth[k] + self.depth[j * nx + im]);
                // y 向面通量（壁面外侧为零：j=0 的南面、j=ny−1 的北面不取）
                let mut s = (fe - fw) * idx;
                if j < ny - 1 {
                    let fnn = 0.25 * (self.v[k] + self.v[jp * nx + i])
                        * (self.depth[k] + self.depth[jp * nx + i]);
                    s += fnn * idy;
                }
                if j > 0 {
                    let fs = 0.25 * (self.v[k] + self.v[jm * nx + i])
                        * (self.depth[k] + self.depth[jm * nx + i]);
                    s -= fs * idy;
                }
                self.teta[k] = -s;
            }
        }

        // ---- leapfrog + Roberts（u/v/η 三场同步） ----
        let n = nx * ny;
        let un: Vec<f64> = (0..n)
            .map(|k| self.u_old[k] + 2.0 * self.dt * self.tu[k])
            .collect();
        let vn: Vec<f64> = (0..n)
            .map(|k| self.v_old[k] + 2.0 * self.dt * self.tv[k])
            .collect();
        let etan: Vec<f64> = (0..n)
            .map(|k| self.eta_old[k] + 2.0 * self.dt * self.teta[k])
            .collect();
        if self.first {
            self.u_old.copy_from_slice(&self.u);
            self.v_old.copy_from_slice(&self.v);
            self.eta_old.copy_from_slice(&self.eta);
            self.u.copy_from_slice(&un);
            self.v.copy_from_slice(&vn);
            self.eta.copy_from_slice(&etan);
            self.first = false;
        } else {
            for k in 0..n {
                self.u[k] += ASS * (self.u_old[k] - 2.0 * self.u[k] + un[k]);
                self.v[k] += ASS * (self.v_old[k] - 2.0 * self.v[k] + vn[k]);
                self.eta[k] += ASS * (self.eta_old[k] - 2.0 * self.eta[k] + etan[k]);
            }
            std::mem::swap(&mut self.u_old, &mut self.u);
            std::mem::swap(&mut self.v_old, &mut self.v);
            std::mem::swap(&mut self.eta_old, &mut self.eta);
            self.u.copy_from_slice(&un);
            self.v.copy_from_slice(&vn);
            self.eta.copy_from_slice(&etan);
        }

        self.t_days += self.dt / 86400.0;
        let _ = self.sanitize();
        self.update_diagnostics();
    }

    fn time_days(&self) -> f64 {
        self.t_days
    }
    fn dt_s(&self) -> f64 {
        self.dt
    }
    fn steps_per_day(&self) -> f64 {
        86400.0 / self.dt
    }

    fn diag(&self) -> Diag {
        let mut d = Diag {
            time_days: self.t_days,
            dt_s: self.dt,
            steps_per_day: 86400.0 / self.dt,
            ..Default::default()
        };
        let mut dmin = f64::INFINITY;
        for k in 0..self.u.len() {
            let s = (self.u[k] * self.u[k] + self.v[k] * self.v[k]).sqrt();
            if s > d.umax {
                d.umax = s;
            }
            d.zeta_min = d.zeta_min.min(self.zeta[k]);
            d.zeta_max = d.zeta_max.max(self.zeta[k]);
            d.pv_min = d.pv_min.min(self.pv[k]);
            d.pv_max = d.pv_max.max(self.pv[k]);
            dmin = dmin.min(self.depth[k]);
            if !self.u[k].is_finite() || !self.eta[k].is_finite() {
                d.nan += 1;
            }
        }
        d.depth_min = if dmin.is_finite() { dmin } else { 0.0 };
        d
    }

    fn set_topo_target(&mut self, target: &[f32]) {
        let n = self.topo_target.len().min(target.len());
        self.topo_target[..n].copy_from_slice(&target[..n]);
    }

    fn reset_with_topo(&mut self, mean: &[f32]) {
        let n = self.topo.len().min(mean.len());
        for k in 0..n {
            self.topo[k] = mean[k] as f64;
            self.topo_target[k] = mean[k];
        }
        for k in 0..self.dbar.len() {
            self.dbar[k] = (H0 - self.topo[k]).max(D_MIN);
        }
        self.init_flow();
    }

    fn add_topo_delta(&mut self, cell: usize, dh_m: f32) {
        if cell < self.topo_target.len() {
            self.topo_target[cell] = (self.topo_target[cell] + dh_m).clamp(-6500.0, 8000.0);
        }
    }

    fn terrain_pending_max(&self) -> f64 {
        self.topo
            .iter()
            .zip(self.topo_target.iter())
            .map(|(a, b)| (a - *b as f64).abs())
            .fold(0.0f64, f64::max)
    }

    fn set_gwd_gain(&mut self, v: f64) {
        self.gwd_gain = v.clamp(0.0, 4.0);
    }

    fn wind_u(&self) -> &[f64] {
        &self.u
    }
    fn wind_v(&self) -> &[f64] {
        &self.v
    }
    fn vort(&self) -> &[f64] {
        &self.zeta
    }
    fn pv(&self) -> &[f64] {
        &self.pv
    }
    fn depth(&self) -> &[f64] {
        &self.depth
    }
    fn topo(&self) -> &[f64] {
        &self.topo
    }

    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize> {
        if !(-90.0..=90.0).contains(&lat) || lat.abs() > self.lat_max {
            return None;
        }
        let fi = self.fi_of_lon(lon);
        let i = (((fi.round() as i64) % self.nx as i64) + self.nx as i64) as usize % self.nx;
        let fj = self.fj_of_lat(lat).clamp(0.0, self.ny as f64 - 1.0);
        Some(fj.round() as usize * self.nx + i)
    }

    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64) {
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(lat);
        (
            bilinear(&self.u, self.nx, self.ny, fi, fj),
            bilinear(&self.v, self.nx, self.ny, fi, fj),
        )
    }
    fn vort_at(&self, lat: f64, lon: f64) -> f64 {
        bilinear(
            &self.zeta,
            self.nx,
            self.ny,
            self.fi_of_lon(lon),
            self.fj_of_lat(lat),
        )
    }

    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        let la = lat.clamp(-self.lat_max, self.lat_max);
        let (u, v) = self.wind_at(la, lon);
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(la);
        let topo = bilinear(&self.topo, self.nx, self.ny, fi, fj);
        let d = bilinear(&self.depth, self.nx, self.ny, fi, fj);
        let t = 302.15 - 45.0 * la.to_radians().sin().powi(2) - 6.5 * topo.max(0.0) / 1000.0;
        // 柱质量 → 地面气压（含天气尺度 η 信号）
        let p = (1013.25 * d / H0).clamp(50.0, 1200.0);
        StateSample {
            t_k: t,
            p_hpa: p,
            rh: 0.6,
            wind_u: u,
            wind_v: v,
            precip_mm_day: 0.0,
            cloud: 0.0,
        }
    }

    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        let la = lat.clamp(-self.lat_max, self.lat_max);
        let (u, v) = self.wind_at(la, lon);
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(la);
        let topo = bilinear(&self.topo, self.nx, self.ny, fi, fj);
        let step = step_m.clamp(50.0, 5000.0);
        let n = ((top_m.max(500.0).min(85000.0) / step).floor() as usize + 1).min(256);
        (0..n)
            .map(|i| {
                let alt = i as f64 * step;
                let (t, p, rho) = us76(alt);
                let valid = alt > topo + 50.0;
                ProfileLevel {
                    alt_m: alt,
                    t_k: t,
                    p_hpa: p,
                    rho,
                    wind_u: if valid { u } else { 0.0 },
                    wind_v: if valid { v } else { 0.0 },
                    valid,
                }
            })
            .collect()
    }
}

// ---- 测试/诊断辅助 ----
impl ShallowSi {
    /// 测试/诊断用：自由面异常访问
    pub fn eta(&self) -> &[f64] {
        &self.eta
    }
    /// 测试/诊断用：自由面异常可变访问
    pub fn eta_mut(&mut self) -> &mut [f64] {
        &mut self.eta
    }

    /// 添加高斯 η 扰动（同时写入 ηⁿ 与 ηⁿ⁻¹ 两个 leapfrog 层——
    /// 只写当前层的话扰动会在第一步被 leapfrog 丢弃）。
    pub fn add_eta_bump(&mut self, lat0: f64, lon0: f64, amp: f64, sigma_deg: f64) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            for i in 0..nx {
                let dy = (self.lat[j] - lat0) / sigma_deg;
                let dlon = ((self.lon_col(i) - lon0 + 540.0) % 360.0 - 180.0) / sigma_deg;
                let k = j * nx + i;
                let bump = amp * (-0.5 * (dy * dy + dlon * dlon)).exp();
                self.eta[k] += bump;
                self.eta_old[k] += bump;
            }
        }
        self.update_diagnostics();
    }
}
