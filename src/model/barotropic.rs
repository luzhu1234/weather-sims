//! M1 内核：球面位涡平流 barotropic 模式（含地形）。
//!
//! 物理与数值方案全部采用教科书级成熟组合，不自造轮子：
//!   * 方程：q = (ζ + f) / D 的守恒形式，∂q/∂t = −J(ψ, q) + κ∇²q − 拖曳
//!     —— 一层浅水的位涡守恒（Hoskins 1975 意义下的等价正压模式），
//!     山脉通过 D = H₀ − h_topo 改变位涡，从而偏转急流：这正是"造墙改气候"
//!     最干净的一层物理，也是 Williamson et al. (1992) 标准试验族的框架。
//!   * 平流算子：Arakawa (1966) 能量-拟能守恒雅可比（J1+J2+J3 平均），
//!     杜绝格点模式常见的非线性能量虚假增长。
//!   * 时间积分：leapfrog + Roberts/Asselin 滤波（γ=0.06），业务模式经典组合。
//!   * ζ→ψ 反演：逐超松弛（SOR，ω=1.75，热启动）解泊松方程；
//!     经向 Dirichlet（±80° 边界 ψ=0），纬向周期。
//!   * 地形注入：指数趋近（1 天时标）+ 200 m/模式日 限幅，无冲激强迫。
//!
//! 已知近似（M1 有意为之，见《重构设计.md》）：
//!   * 无温湿场、无降水 —— get_state 中温湿为气候学占位，M4 内核替换。
//!   * dx 按 55° 截断（沿用项目网格约定，等效极区坐标拉伸）。

use crate::model::{bilinear, Diag, DynCore, ProfileLevel, StateSample};
use crate::protocol::us76;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub const OMEGA: f64 = 7.292e-5;
pub const R_EARTH: f64 = 6.371e6;

const H0: f64 = 10000.0; // 未扰动气柱厚度 m
const D_MIN: f64 = 600.0; // 气柱厚度地板（8 km 高峰下仍有 2 km 气柱）
const MAX_DH_PER_DAY: f64 = 200.0; // 地形注入限幅 m/模式日（交接文档 4.7）
const TAU_INJ: f64 = 86400.0; // 地形指数趋近时标 s
const DT: f64 = 900.0; // 时间步 s（CFL：dt·U/dx，急流增强后仍 < 0.35）
const KAPPA: f64 = 2.0e4; // Laplacian PV 扩散 m²/s（温和底噪控制）
const KAPPA4: f64 = 5.0e14; // 双调和扩散 m⁴/s —— 显式稳定上限内（κ4·dt·λ²(2dx)≈0.09 < 0.15）：
                             // 2dx(高纬最小dx) τ≈1.8h。压住网格噪声，涡拟能级串正常终止。
const ASS: f64 = 0.08; // Roberts/Asselin 滤波系数
/// 泊松解相对残差容限（PCG，Jacobi 预条件）。
/// ⚠ 不能用定步数 SOR：对大网格最粗模态收敛率 ~0.999/次，永远解不干净，
/// 初始 ψ 带数十 m/s 伪风——这正是此前"第 9 天必炸"的根源。
const PSI_TOL: f64 = 1e-9;
const PSI_ITERS_WARM: usize = 60;
const PSI_ITERS_COLD: usize = 2000;
/// ζ 物理封顶 s⁻¹（约 20× 急流涡度）。超出即钳制并反投影回 q，
/// 绝对约束泊松方程右端 —— 这是"改地形后风速飙到数千 m/s"的根治手段：
/// 不稳定涡动成长后 q 撞旧 q 钳制值时，ζ = q·D 会给出 1e-2 量级（数百倍急流），
/// 直接产出数千 m/s 的伪风。
const ZETA_CAP: f64 = 5.0e-4;
/// 显示/采样风速硬钳 m/s（动力学走 ψ，不受此限；渲染与 IPC 只见有界值）
const U_CAP: f64 = 150.0;
const Q_CAP: f64 = 3.0e-7; // 位涡钳制（背景 ~1e-8，留 30× 余量）
const R_EKMAN: f64 = 1.0 / (10.0 * 86400.0); // 基础 Ekman 消散
const DX_CAP_LAT: f64 = 55.0;

pub struct Barotropic {
    nx: usize,
    ny: usize,
    lat_max: f64,
    dlon: f64,
    dy: f64,
    lat: Vec<f64>,
    cor: Vec<f64>,
    dx: Vec<f64>,

    q: Vec<f64>,
    q_old: Vec<f64>,
    tq: Vec<f64>,
    qn: Vec<f64>,
    zeta: Vec<f64>,
    psi: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    scratch: Vec<f64>,

    topo: Vec<f64>,
    topo_target: Vec<f32>,
    depth: Vec<f64>,

    dt: f64,
    t_days: f64,
    first: bool,
    gwd_gain: f64,
    /// 初始扰动振幅（诊断用：0 = 完美对称场，可检验数值自激发）
    pub noise_amp: f64,
    rng: StdRng,
    // PCG 工作数组（内部行参与运算，Dirichlet 行恒 0）
    cg_r: Vec<f64>,
    cg_z: Vec<f64>,
    cg_p: Vec<f64>,
    cg_ap: Vec<f64>,
    diag: Vec<f64>,
}

impl Barotropic {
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

        // PCG 对角预条件子（每格点 2/dx² + 2/dy²）
        let diag = {
            let mut d = vec![0.0; nx * ny];
            let idy2 = 1.0 / (dy * dy);
            for j in 0..ny {
                let idx2 = 1.0 / (dx[j] * dx[j]);
                for i in 0..nx {
                    d[j * nx + i] = 2.0 * idx2 + 2.0 * idy2;
                }
            }
            d
        };

        Self {
            nx,
            ny,
            lat_max,
            dlon,
            dy,
            lat,
            cor,
            dx,
            q: vec![0.0; nx * ny],
            q_old: vec![0.0; nx * ny],
            tq: vec![0.0; nx * ny],
            qn: vec![0.0; nx * ny],
            zeta: vec![0.0; nx * ny],
            psi: vec![0.0; nx * ny],
            u: vec![0.0; nx * ny],
            v: vec![0.0; nx * ny],
            scratch: vec![0.0; nx * ny],
            topo: vec![0.0; nx * ny],
            topo_target: vec![0.0; nx * ny],
            depth: vec![H0; nx * ny],
            dt: DT,
            t_days: 0.0,
            first: true,
            gwd_gain: 1.0,
            noise_amp: 1.0,
            rng: StdRng::seed_from_u64(seed),
            cg_r: vec![0.0; nx * ny],
            cg_z: vec![0.0; nx * ny],
            cg_p: vec![0.0; nx * ny],
            cg_ap: vec![0.0; nx * ny],
            diag,
        }
    }

    /// 初始化纬向急流 + 地转平衡，并用当前地形重建位涡。
    /// 基本态：中纬西风急流（±45°，~25 m/s）+ 热带东风补偿，
    /// **域平均纬向风强制为零** —— 双边界 Dirichlet 的 ψ 求解隐含
    /// ∫u dy = 0 约束，廓线自带非零平均的话求解器会硬减一个均匀风，
    /// 得到变形基本态（赤道强切变）立即自激不稳定。
    /// ⚠ ζ 用与泊松算子一致的平面离散形式 ζ = −∂u/∂y 计算。
    pub fn init_flow(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        // ---- 1) 廓线 + 零平均输运约束 ----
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
        // ---- 2) ζ = −∂u/∂y = −(1/R)∂u/∂φ（与泊松算子同口径） ----
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let dphi = (self.lat[jp] - self.lat[jm]).to_radians();
            let dudphi = if dphi.abs() > 1e-15 {
                (u_prof[jp] - u_prof[jm]) / dphi
            } else {
                0.0
            };
            let z = -dudphi / R_EARTH;
            for i in 0..nx {
                self.zeta[j * nx + i] = z;
            }
        }
        // ---- 2) 小振幅随机扰动打破纬向对称（激发斜压/正压不稳定） ----
        if self.noise_amp > 0.0 {
            for k in 0..nx * ny {
                self.zeta[k] += self.noise_amp * 5.0e-7 * (self.rng.r#gen::<f64>() * 2.0 - 1.0);
            }
        }
        // ---- 3) 位涡 = (ζ+f)/D；地形必须是最终形态（避免冷启动大注入） ----
        for k in 0..nx * ny {
            self.depth[k] = (H0 - self.topo[k]).max(D_MIN);
            self.q[k] = (self.zeta[k] + 0.0) / self.depth[k];
        }
        for j in 0..ny {
            for i in 0..nx {
                self.q[j * nx + i] += self.cor[j] / self.depth[j * nx + i];
            }
        }
        // ---- 4) 解 ψ 并算 u,v ----
        self.psi.fill(0.0);
        self.compute_zeta();
        self.solve_psi(PSI_ITERS_COLD);
        self.update_uv();
        self.q_old.copy_from_slice(&self.q);
        self.first = true;
    }

    /// ζ = q·D − f（每步刷新，供解 ψ 与渲染）。纯计算，不做任何投影 ——
    /// 物理域投影统一放在步末 sanitize（见其注释：两时间层必须一起投影，
    /// 否则层间撕裂会持续泵入 2Δt 计算模态，产生全场棋盘噪声）。
    fn compute_zeta(&mut self) {
        for j in 0..self.ny {
            let f = self.cor[j];
            for i in 0..self.nx {
                let k = j * self.nx + i;
                let z = self.q[k] * self.depth[k] - f;
                self.zeta[k] = if z.is_finite() { z } else { 0.0 };
            }
        }
    }

    /// PCG（Jacobi 预条件共轭梯度）解 ∇²ψ = ζ。
    /// 纬向周期、经向 Dirichlet（边界行 ψ=0，不参与迭代）。
    /// 残差驱动：达到 PSI_TOL·‖ζ‖∞ 或迭代上限即返回；暖启动使后续步通常 <60 次收敛。
    fn solve_psi(&mut self, max_it: usize) {
        let (nx, ny) = (self.nx, self.ny);
        let idy2 = 1.0 / (self.dy * self.dy);
        // 右端无穷范数（相对容限基准）
        let mut zmax: f64 = 1e-12;
        for k in 0..nx * ny {
            zmax = zmax.max(self.zeta[k].abs());
        }
        let tol_abs = PSI_TOL * zmax;

        // 初始残差 r = b − Lψ，其中 L = −∇²（正定，CG 要求），b = −ζ
        // （∇² 负定，直接对 ∇² 跑 CG 会在首个迭代 pap≤0 退出）
        let mut rmax = 0.0f64;
        for j in 1..ny - 1 {
            let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
            for i in 0..nx {
                let k = j * nx + i;
                let lap = (self.psi[j * nx + (i + 1) % nx] + self.psi[j * nx + (i + nx - 1) % nx]
                    - 2.0 * self.psi[k])
                    * idx2
                    + (self.psi[(j + 1) * nx + i] + self.psi[(j - 1) * nx + i] - 2.0 * self.psi[k])
                        * idy2;
                let r = -self.zeta[k] - (-lap);
                self.cg_r[k] = r;
                self.cg_z[k] = r / self.diag[k];
                rmax = rmax.max(r.abs());
            }
        }
        if rmax <= tol_abs {
            return;
        }
        let mut rz = 0.0f64;
        for k in 0..nx * ny {
            rz += self.cg_r[k] * self.cg_z[k];
        }
        // p = z（边界行保持 0：cg_* 数组只在内部行写入）
        self.cg_p.copy_from_slice(&self.cg_z);

        for _ in 0..max_it {
            // Ap
            for j in 1..ny - 1 {
                let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
                for i in 0..nx {
                    let k = j * nx + i;
                self.cg_ap[k] = -((self.cg_p[j * nx + (i + 1) % nx]
                    + self.cg_p[j * nx + (i + nx - 1) % nx]
                    - 2.0 * self.cg_p[k])
                    * idx2
                    + (self.cg_p[(j + 1) * nx + i] + self.cg_p[(j - 1) * nx + i]
                        - 2.0 * self.cg_p[k])
                        * idy2);
                }
            }
            let mut pap = 0.0f64;
            for j in 1..ny - 1 {
                for i in 0..nx {
                    let k = j * nx + i;
                    pap += self.cg_p[k] * self.cg_ap[k];
                }
            }
            if pap <= 0.0 || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            let mut rmax_new = 0.0f64;
            let mut rz_new = 0.0f64;
            for j in 1..ny - 1 {
                for i in 0..nx {
                    let k = j * nx + i;
                    self.psi[k] += alpha * self.cg_p[k];
                    self.cg_r[k] -= alpha * self.cg_ap[k];
                    let z = self.cg_r[k] / self.diag[k];
                    self.cg_z[k] = z;
                    rz_new += self.cg_r[k] * z;
                    rmax_new = rmax_new.max(self.cg_r[k].abs());
                }
            }
            if rmax_new <= tol_abs {
                break;
            }
            let beta = rz_new / rz;
            rz = rz_new;
            for k in 0..nx * ny {
                self.cg_p[k] = self.cg_z[k] + beta * self.cg_p[k];
            }
        }
        // Dirichlet 边界行
        self.psi[0..nx].fill(0.0);
        let b = (ny - 1) * nx;
        self.psi[b..b + nx].fill(0.0);
    }

    /// u = −∂ψ/∂y, v = +∂ψ/∂x（球面度量坐标）
    fn update_uv(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        for j in 1..ny - 1 {
            for i in 0..nx {
                let p = j * nx + i;
                self.u[p] = -(self.psi[(j + 1) * nx + i] - self.psi[(j - 1) * nx + i])
                    / (2.0 * self.dy);
                self.v[p] = (self.psi[j * nx + (i + 1) % nx]
                    - self.psi[j * nx + (i + nx - 1) % nx])
                    / (2.0 * self.dx[j]);
            }
        }
        // 边界行复制内邻行（不参与动力学）
        for i in 0..nx {
            self.u[i] = self.u[nx + i];
            self.v[i] = self.v[nx + i];
            let b = (ny - 1) * nx + i;
            let s = (ny - 2) * nx + i;
            self.u[b] = self.u[s];
            self.v[b] = self.v[s];
        }
        // 显示/采样硬钳（动力学用 ψ，不受影响）
        for p in 0..nx * ny {
            self.u[p] = self.u[p].clamp(-U_CAP, U_CAP);
            self.v[p] = self.v[p].clamp(-U_CAP, U_CAP);
        }
    }

    /// Arakawa 能量-拟能守恒雅可比 J(ψ, q)
    #[inline]
    fn arakawa(&self, i: usize, j: usize, jp: usize, jm: usize, idx: f64, idy: f64) -> f64 {
        let nx = self.nx;
        let im = (i + nx - 1) % nx;
        let ip = (i + 1) % nx;
        macro_rules! p {
            ($ii:expr, $jj:expr) => {
                self.psi[$jj * nx + $ii]
            };
        }
        macro_rules! qq {
            ($ii:expr, $jj:expr) => {
                self.q[$jj * nx + $ii]
            };
        }
        let c = 0.25 * idx * idy;
        let j1 = ((p!(ip, j) - p!(im, j)) * (qq!(i, jp) - qq!(i, jm))
            - (p!(i, jp) - p!(i, jm)) * (qq!(ip, j) - qq!(im, j)))
            * c;
        let j2 = (p!(ip, j) * (qq!(ip, jp) - qq!(ip, jm))
            - p!(im, j) * (qq!(im, jp) - qq!(im, jm))
            - p!(i, jp) * (qq!(ip, jp) - qq!(im, jp))
            + p!(i, jm) * (qq!(ip, jm) - qq!(im, jm)))
            * c;
        let j3 = (qq!(i, jp) * (p!(ip, jp) - p!(im, jp))
            - qq!(i, jm) * (p!(ip, jm) - p!(im, jm))
            - qq!(ip, j) * (p!(ip, jp) - p!(ip, jm))
            + qq!(im, j) * (p!(im, jp) - p!(im, jm)))
            * c;
        (j1 + j2 + j3) / 3.0
    }

    /// 地形注入：指数趋近（时标 1 天）+ 200 m/日 限幅。
    /// 指数趋近速率处处连续（无线性斜坡的日界折角），超限部分自动排队。
    /// 本步发生几何（D）变化时返回 true —— leapfrog 的 q_old 是旧几何下的状态，
    /// 两层几何不一致会持续泵入计算模态（连续注入时表现为共振式爆表），
    /// 因此调用方须重启 leapfrog（欧拉一步，标准做法：间歇强迫处重启）。
    fn inject(&mut self) -> bool {
        let cap = MAX_DH_PER_DAY * self.dt / 86400.0;
        let approach = 1.0 - (-(self.dt / TAU_INJ)).exp();
        let mut changed = false;
        for k in 0..self.topo.len() {
            let want = self.topo_target[k] as f64 - self.topo[k];
            let dh = (want * approach).clamp(-cap, cap);
            if dh != 0.0 {
                self.topo[k] += dh;
                self.depth[k] = (H0 - self.topo[k]).max(D_MIN);
                changed = true;
            }
        }
        changed
    }

    /// 数值兜底 + 物理域投影（步末执行）。
    ///
    /// ⚠ 关键：q 与 q_old 必须一起投影。若只投影当前层，两层之间出现
    /// 格点级撕裂，leapfrog 每步都被泵入 2Δt 计算模态——其增长快于
    /// Roberts 滤波与 ∇⁴ 的清除，表现为全场棋盘噪声钉死在钳制值。
    fn sanitize(&mut self) -> usize {
        let mut bad = 0;
        for j in 0..self.ny {
            let f = self.cor[j];
            for i in 0..self.nx {
                let k = j * self.nx + i;
                let mut q = self.q[k];
                if !q.is_finite() {
                    q = f / self.depth[k];
                    bad += 1;
                }
                let mut z = q * self.depth[k] - f;
                let mut projected = false;
                if !z.is_finite() {
                    z = 0.0;
                    projected = true;
                } else if z > ZETA_CAP || z < -ZETA_CAP {
                    z = z.clamp(-ZETA_CAP, ZETA_CAP);
                    projected = true;
                }
                if projected {
                    // 回投影 q 并对齐 q_old（两层一致，掐断 2Δt 模态）
                    q = (z + f) / self.depth[k];
                    self.q_old[k] = q;
                    self.zeta[k] = z;
                }
                self.q[k] = q;
            }
        }
        bad
    }
}

impl DynCore for Barotropic {
    fn name(&self) -> &'static str {
        "BARO-PV / v1（位涡平流 + Arakawa 雅可比 + Roberts 滤波）"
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
            // 几何变化步：重启 leapfrog（q_old 与 q 对齐到同一几何，掐断计算模态泵浦）
            self.q_old.copy_from_slice(&self.q);
            self.first = true;
        }
        self.compute_zeta();
        self.solve_psi(PSI_ITERS_WARM);
        self.update_uv();

        // ---- 倾向：−J(ψ,q) + κ∇²q + κ4∇⁴q − 拖曳 ----
        // 第一遍：全场 ∇²q 存入 scratch；第二遍再加双调和项 ∇⁴q = ∇²(∇²q)
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx2 = 1.0 / (self.dx[j] * self.dx[j]);
            let idy2 = 1.0 / (self.dy * self.dy);
            for i in 0..nx {
                let k = j * nx + i;
                let im = (i + nx - 1) % nx;
                let ip = (i + 1) % nx;
                self.scratch[k] = (self.q[j * nx + ip] + self.q[j * nx + im] - 2.0 * self.q[k])
                    * idx2
                    + (self.q[jp * nx + i] + self.q[jm * nx + i] - 2.0 * self.q[k]) * idy2;
            }
        }
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            let idx = 1.0 / self.dx[j];
            let idy = 1.0 / self.dy;
            let idx2 = idx * idx;
            let idy2 = idy * idy;
            for i in 0..nx {
                let k = j * nx + i;
                let im = (i + nx - 1) % nx;
                let ip = (i + 1) % nx;
                let jac = self.arakawa(i, j, jp, jm, idx, idy);
                let lap1 = self.scratch[k];
                let lap2 = (self.scratch[j * nx + ip] + self.scratch[j * nx + im] - 2.0 * lap1)
                    * idx2
                    + (self.scratch[jp * nx + i] + self.scratch[jm * nx + i] - 2.0 * lap1) * idy2;
                // Ekman 型消散：由 gwd_gain 全程缩放（增益 0 = 无拖曳的纯平流），
                // 山脉上方拖曳按地形高度增强（GWD 增益挂钩）
                let r = R_EKMAN
                    * self.gwd_gain
                    * (0.3 + 3.0 * (self.topo[k] / 1500.0).clamp(0.0, 3.0));
                // ∇⁴q 对傅里叶模 = +k⁴q，故双调和阻尼必须取负号（反了就是反扩散爆炸）
                self.tq[k] = -jac + KAPPA * lap1 - KAPPA4 * lap2
                    - r * (self.q[k] - self.cor[j] / self.depth[k]);
            }
        }

        // ---- leapfrog + Roberts 滤波 ----
        let n = nx * ny;
        if self.first {
            for k in 0..n {
                self.qn[k] = self.q[k] + self.dt * self.tq[k];
            }
            self.q_old.copy_from_slice(&self.q);
            self.q.copy_from_slice(&self.qn);
            self.first = false;
        } else {
            for k in 0..n {
                self.qn[k] = self.q_old[k] + 2.0 * self.dt * self.tq[k];
            }
            for k in 0..n {
                self.q[k] += ASS * (self.q_old[k] - 2.0 * self.q[k] + self.qn[k]);
            }
            std::mem::swap(&mut self.q_old, &mut self.q);
            self.q.copy_from_slice(&self.qn);
        }

        self.t_days += self.dt / 86400.0;
        let _ = self.sanitize();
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
        for k in 0..self.q.len() {
            let s = (self.u[k] * self.u[k] + self.v[k] * self.v[k]).sqrt();
            if s > d.umax {
                d.umax = s;
            }
            d.zeta_min = d.zeta_min.min(self.zeta[k]);
            d.zeta_max = d.zeta_max.max(self.zeta[k]);
            d.pv_min = d.pv_min.min(self.q[k]);
            d.pv_max = d.pv_max.max(self.q[k]);
            dmin = dmin.min(self.depth[k]);
            if !self.q[k].is_finite() {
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
        &self.q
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

    /// MC get_state：风为动力学真值；温压为气候学近似（M4 内核接入后换真值）。
    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        let la = lat.clamp(-self.lat_max, self.lat_max);
        let (u, v) = self.wind_at(la, lon);
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(la);
        let topo = bilinear(&self.topo, self.nx, self.ny, fi, fj);
        let t = 302.15 - 45.0 * la.to_radians().sin().powi(2) - 6.5 * topo.max(0.0) / 1000.0;
        let (_, p, _) = us76(topo.max(0.0));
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

    /// MC get_profile：US76 分段公式 + 动力学风场。
    /// M1 为正压单层：风全高度同值（文档已注明）；M3 三维内核后按层给出。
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

#[cfg(test)]
mod tests {
    use super::*;

    fn ridge_topo(nx: usize, ny: usize) -> Vec<f32> {
        // 45°N 上一道 3000 m 南北向长墙（交接文档"最见效的验证"场景）
        let mut t = vec![0.0f32; nx * ny];
        let dlon = 360.0 / nx as f64;
        let dlat = 160.0 / ny as f64;
        for j in 0..ny {
            for i in 0..nx {
                let la = 80.0 - dlat * (j as f64 + 0.5);
                let lo = -180.0 + dlon * (i as f64 + 0.5);
                let d = ((la - 45.0) / 4.0).powi(2) + (((lo - 90.0 + 540.0) % 360.0 - 180.0) / 6.0).powi(2);
                t[j * nx + i] = (3000.0 * (-d).exp()) as f32;
            }
        }
        t
    }

    /// Williamson 型检验：无拖曳（gain=0）时纯纬向平衡流在平地上保持定常（J(ψ,q)=0）。
    #[test]
    fn zonal_flow_stays_steady() {
        let mut c = Barotropic::new(96, 48, 80.0, 42);
        c.set_gwd_gain(0.0);
        c.reset_with_topo(&vec![0.0f32; 96 * 48]);
        let d0 = c.diag();
        for _ in 0..(3.0 * c.steps_per_day()) as usize {
            c.step();
        }
        let d1 = c.diag();
        assert_eq!(d1.nan, 0, "出现非有限值");
        assert!(
            (d1.umax - d0.umax).abs() < 2.0,
            "纬向流衰减过多: {} -> {}",
            d0.umax,
            d1.umax
        );
    }

    /// 山脉必须偏转急流（位涡守恒），且全程数值有限。
    #[test]
    fn mountain_deflects_jet() {
        let (nx, ny) = (96usize, 48usize);
        let mut c = Barotropic::new(nx, ny, 80.0, 42);
        c.reset_with_topo(&vec![0.0f32; nx * ny]);
        for _ in 0..(2.0 * c.steps_per_day()) as usize {
            c.step();
        }
        let flat_u: Vec<f64> = c.wind_u().to_vec();

        let mut c2 = Barotropic::new(nx, ny, 80.0, 42);
        c2.reset_with_topo(&ridge_topo(nx, ny));
        for _ in 0..(5.0 * c2.steps_per_day()) as usize {
            c2.step();
        }
        let d = c2.diag();
        assert_eq!(d.nan, 0, "山脉场景出现非有限值");
        // 与平地情形相比风场显著改变（急流被偏转）
        let rms: f64 = flat_u
            .iter()
            .zip(c2.wind_u().iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / flat_u.len() as f64;
        let rms = rms.sqrt();
        assert!(rms > 0.3, "山脉对急流无显著影响 rms={rms}");
        // 地形注入限幅生效：5 天后应完全贴合目标
        assert!(c2.terrain_pending_max() < 5.0, "地形注入未收敛");
    }

    /// IPC 地形增量入口必须走限幅通道。
    #[test]
    fn topo_delta_is_rate_limited() {
        let mut c = Barotropic::new(48, 24, 80.0, 7);
        c.reset_with_topo(&vec![0.0f32; 48 * 24]);
        c.add_topo_delta(0, 5000.0);
        assert!(c.terrain_pending_max() > 4900.0);
        c.step();
        // 单步注入 ≤ 200 m/日 × dt
        let d = (c.topo()[0] as f64).abs();
        assert!(d <= 200.0 * c.dt_s() / 86400.0 + 1.0, "单步注入超限: {d} m");
    }
}
