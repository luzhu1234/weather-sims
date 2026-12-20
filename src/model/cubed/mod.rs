//! M5：立方球干原始方程内核。
//!
//! 相对 M4（经纬 A 网格 + 极区滤波）的改动：
//!   * **网格**：等角 gnomonic 立方球，6 面 × N×N；无极点、无经线汇聚。
//!     **极区滤波整块删除**——它存在的唯一理由是经纬网格的极点奇异性。
//!   * **速度**：存环境三维切矢量 v（v·p = 0），逐格 3 分量；跨面无需旋转簿记。
//!   * **算子**：全有限体积，只用 area / 棱长 / 棱外法向（见 `grid.rs`）。
//!   * **时间积分**：沿用 M3 的统一 SSP-RK3（无分裂、无半隐式）。
//!
//! 垂直结构、静力积分、Exner、σ 层与 M3 完全一致（共享 `model::sigma`），
//! 因此 `climate/*` 的逐列物理可以原样接上（阶段 2）。

pub mod grid;
pub(crate) mod ops;

pub mod init;
pub mod tend;
pub mod core;

#[cfg(test)]
mod grid_tests;
#[cfg(test)]
mod core_tests;

use crate::model::sigma::*;
use grid::{dot, CubedGrid, NE};

/// 地形注入限幅 m/模式日（与 M3 同一纪律）。
const MAX_DH_PER_DAY: f64 = 200.0;
const TAU_INJ: f64 = 86400.0;
/// 双调和扩散时标（2Δx 的 e-folding 秒数），κ4 = d⁴/(16τ)。
///
/// ⚠ 这个常数在换用**紧模板** ∇² 之后才真正生效，因此必须重新标定 ——
/// 但结论是**保持 4 h 不动**，不是放宽。
///
/// ## 1D/2D 的倍数差
///
/// * 1D 条纹模 `(-1)^i` 在紧模板上是 `−4/d²`，`∇⁴` 是 `16/d⁴`；
/// * 2D 棋盘模 `(-1)^(i+j)`（四条棱同时反向）是 `−8/d²`，`∇⁴` 是 `64/d⁴`。
///
/// 于是 `κ₄·|λ₄| = [d⁴/(16τ)]·64/d⁴ = 4/τ` —— 2D 棋盘模的 e-folding 其实是
/// `τ/4`。按这个推理有人会想把 τ 放宽到 8 h（让 2D 模回到 2h），**实测证明
/// 那是错的方向**：
///
/// | 指标（day 7） | τ=4h | τ=16h |
/// |---|---|---|
/// | 2Δx 噪声振幅 | **121.4 Pa** | 139.0 Pa |
/// | ps 极值跨度 | **23383 Pa** | 23870 Pa |
///
/// τ=4h 在两项上都更好：噪声低 13%，而气旋强度只差 0.6%（甚至略低，但在
/// 噪声量级内）。说明 2Δx 处的阻尼**还没有过量**，`τ/4` 那个"1 小时"的
/// e-folding 不是问题 —— 因为噪声是持续被激发的，而不是一次性衰减。
///
/// 旧算子 `div∘grad` 是跨两格宽模板，2Δx 本征值恒为 0，所以这个常数此前
/// 一直是"名义值"，从未生效。改紧模板后它才开始按设计工作 —— 这也是必须
/// 同步下调 `K_H2` 的原因（见该常数的注释）。
///
/// `WX_HYPER_TAU`（单位：小时）可覆盖，重新标定时请同时量噪声与极值跨度。
const HYPER_TAU: f64 = 4.0 * 3600.0;
const U_CAP: f64 = 250.0;
pub const P_CAP: (f64, f64) = (30000.0, 115000.0);
/// 默认步长 s（N=48：最短棱 147 km，外重力波 CFL = 330·200/147000 = 0.45）。
pub const DT_DEFAULT: f64 = 200.0;
/// 渲染/IPC 暴露的低层索引（σ≈0.875）。
pub const K_LOW: usize = NL - 2;

/// HS94 强迫参数。
const HS_KA: f64 = 1.0 / (40.0 * 86400.0);
const HS_KS: f64 = 1.0 / (4.0 * 86400.0);
const HS_KF: f64 = 1.0 / 86400.0;
const HS_SIGMA_B: f64 = 0.7;
const SPONGE_TOP: f64 = 0.2;
const SPONGE_K: f64 = 1.0 / (2.0 * 86400.0);

/// 立方球干原始方程内核。
pub struct CubedDry {
    pub(crate) g: CubedGrid,
    /// 输出网格尺寸（DynCore 的 nx/ny）
    pub(crate) onx: usize,
    pub(crate) ony: usize,
    pub(crate) lat_max: f64,

    // 3D 预报场：每层 nxy 个三维矢量（切向）。索引 l*nxy + k
    pub(crate) u: Vec<[f64; 3]>,
    pub(crate) th: Vec<f64>,
    pub(crate) qq: Vec<f64>,
    pub(crate) q: Vec<f64>,
    // RK3 阶段快照
    pub(crate) u0: Vec<[f64; 3]>,
    pub(crate) th0: Vec<f64>,
    pub(crate) qq0: Vec<f64>,
    pub(crate) ps0: Vec<f64>,
    // 倾向
    pub(crate) fu: Vec<[f64; 3]>,
    pub(crate) fth: Vec<f64>,
    pub(crate) fq: Vec<f64>,

    // 2D 预报场
    pub(crate) ps: Vec<f64>,
    pub(crate) tps: Vec<f64>,

    // 诊断/工作区
    pub(crate) ps_kappa: Vec<f64>,
    pub(crate) phi_c: Vec<f64>,
    /// 界面 σ 速度，(NL+1)*nxy
    pub(crate) omg: Vec<f64>,
    /// 低层切片（输出网格，供渲染/IPC）
    pub(crate) ulow: Vec<f64>,
    pub(crate) vlow: Vec<f64>,
    pub(crate) zeta: Vec<f64>,
    pub(crate) pv: Vec<f64>,
    pub(crate) depth: Vec<f64>,
    /// 输出网格上的地形 / ps / 低层 θ（DynCore 的 `&[f64]` getter 需要）
    pub(crate) topo_out: Vec<f64>,
    pub(crate) ps_out: Vec<f64>,
    pub(crate) th_low_out: Vec<f64>,
    /// 输出网格上的全层 θ、q、ps（采样/诊断用）
    pub(crate) th_out: Vec<f64>,
    /// 输出网格上的全层东/北风（`NL*onx*ony`），诊断脚本用
    pub(crate) u_out: Vec<f64>,
    pub(crate) v_out: Vec<f64>,
    /// 低层三维矢量（立方球侧）
    pub(crate) vlow3: Vec<[f64; 3]>,
    /// 立方球侧的涡度
    pub(crate) zeta_c: Vec<f64>,
    pub(crate) th_ref: Vec<f64>,

    pub(crate) topo: Vec<f64>,
    pub(crate) topo_target: Vec<f64>,

    /// 输出网格 ← 立方球（`remap`）；立方球 ← 输出网格（地形反投影）
    pub(crate) in_map: Vec<(u32, f32)>,
    pub(crate) in_norm: Vec<f32>,

    pub(crate) dt: f64,
    pub(crate) t_days: f64,
    pub(crate) gwd_gain: f64,
    /// Held–Suarez 理想强迫开关（测试与诊断用）
    pub hs94: bool,
    /// 湿度示踪量开关
    pub moist: bool,
    /// 初始 θ 扰动振幅 K
    pub noise_amp: f64,
    pub(crate) sponge_vadv: bool,
    pub(crate) theta_vdiff: bool,
    /// sponge 层是否把 θ 拉回参考廓线
    pub theta_anchor: bool,
    /// 诊断开关（默认全开）
    pub(crate) k4on: bool,
    pub(crate) fon: bool,
    pub(crate) pgon: bool,
    pub(crate) rng: rand::rngs::StdRng,
}

impl CubedDry {
    pub fn new(n: usize, onx: usize, ony: usize, lat_max: f64, seed: u64) -> Self {
        use rand::SeedableRng;
        let mut g = CubedGrid::new(n);
        g.set_out_grid(onx, ony, lat_max);
        let nxy = g.nxy;
        let n3 = NL * nxy;
        let (in_map, in_norm) = Self::build_in_map(&g);
        Self {
            onx,
            ony,
            lat_max,
            g,
            u: vec![[0.0; 3]; n3],
            th: vec![300.0; n3],
            qq: vec![0.0; n3],
            q: vec![0.0; n3],
            u0: vec![[0.0; 3]; n3],
            th0: vec![0.0; n3],
            qq0: vec![0.0; n3],
            ps0: vec![P0; nxy],
            fu: vec![[0.0; 3]; n3],
            fth: vec![0.0; n3],
            fq: vec![0.0; n3],
            ps: vec![P0; nxy],
            tps: vec![0.0; nxy],
            ps_kappa: vec![1.0; nxy],
            phi_c: vec![0.0; n3],
            omg: vec![0.0; (NL + 1) * nxy],
            ulow: vec![0.0; onx * ony],
            vlow: vec![0.0; onx * ony],
            zeta: vec![0.0; onx * ony],
            pv: vec![0.0; onx * ony],
            depth: vec![8000.0; onx * ony],
            topo_out: vec![0.0; onx * ony],
            ps_out: vec![P0; onx * ony],
            th_low_out: vec![300.0; onx * ony],
            th_out: vec![300.0; NL * onx * ony],
            u_out: vec![0.0; NL * onx * ony],
            v_out: vec![0.0; NL * onx * ony],
            vlow3: vec![[0.0; 3]; nxy],
            zeta_c: vec![0.0; nxy],
            th_ref: vec![300.0; n3],
            topo: vec![0.0; nxy],
            topo_target: vec![0.0; nxy],
            in_map,
            in_norm,
            dt: DT_DEFAULT,
            t_days: 0.0,
            gwd_gain: 1.0,
            hs94: true,
            moist: false,
            noise_amp: 0.5,
            sponge_vadv: false, // M3 口径：sponge 层关垂直平流，只留 θ 锚定+垂直扩散
            theta_vdiff: true,
            theta_anchor: true,
            k4on: true,
            fon: true,
            pgon: true,
            // ⚠ 参考态相减（Mahrer–Pielke）在 2026-11-29 试过并**撤回**：
            //   在"Θ 线性、grad 对常数场精确为 0"的这套有限体积里，它是严格的
            //   代数恒等式，不减少任何截断误差（推导与实测见 tend.rs 的注释）。
            //   错误地用 exp 形式的 π_ref 时 PGF 残差反而恶化 2.6 倍。
            //   要削减 σ 坐标 PGF 相消误差必须换离散算子或垂直坐标。
            rng: rand::rngs::StdRng::seed_from_u64(seed),
        }
    }

    /// 输出网格 → 立方球的反投影权重（地形注入用）。
    ///
    /// 每个输出格把值按双线性权重**散布**给它覆盖的 4 个立方球格，再按总权重归一化。
    /// 这样"输出网格上的地形数组"能忠实地变成"立方球格上的地形"，
    /// 且同一块地形在不同分辨率下总量一致。
    fn build_in_map(g: &CubedGrid) -> (Vec<(u32, f32)>, Vec<f32>) {
        let mut norm = vec![0.0f32; g.nxy];
        let mut map = Vec::with_capacity(g.out.len() * 4);
        for c in g.out.iter() {
            for t in 0..4 {
                map.push((c.idx[t], c.w[t] as f32));
                norm[c.idx[t] as usize] += c.w[t] as f32;
            }
        }
        for n in norm.iter_mut() {
            if *n <= 0.0 {
                *n = 1.0; // 未被任何输出格覆盖的角点，保持原值
            }
        }
        (map, norm)
    }

    /// 输出网格数组 → 立方球格（散射平均）。
    pub fn scatter_out_to_cube(&self, src: &[f32]) -> Vec<f64> {
        let mut acc = vec![0.0f64; self.g.nxy];
        for (i, &(k, w)) in self.in_map.iter().enumerate() {
            let out_k = i / 4;
            if out_k < src.len() {
                acc[k as usize] += w as f64 * src[out_k] as f64;
            }
        }
        for k in 0..self.g.nxy {
            acc[k] /= self.in_norm[k] as f64;
        }
        acc
    }

    /// 同 `scatter_out_to_cube`，但输入是 `f64`（气候诊断场用）。
    pub fn scatter_out_to_cube_f64(&self, src: &[f64]) -> Vec<f64> {
        let mut acc = vec![0.0f64; self.g.nxy];
        for (i, &(k, w)) in self.in_map.iter().enumerate() {
            let out_k = i / 4;
            if out_k < src.len() {
                acc[k as usize] += w as f64 * src[out_k];
            }
        }
        for k in 0..self.g.nxy {
            acc[k] /= self.in_norm[k] as f64;
        }
        acc
    }

    /// 层中心 Exner π_c = ((l+0.5)/NL)^κ · (ps/p₀)^κ。
    #[inline]
    pub(crate) fn pi_c(&self, ps: f64, l: usize) -> f64 {
        sigk_c()[l] * (ps / P0).powf(KAPPA)
    }

    /// 由 ps、th、topo 重算 ps_kappa 与层中心位势（静力积分，与 M3 同一口径）。
    pub(crate) fn update_static(&mut self) {
        let nxy = self.g.nxy;
        let (sf, sc, dsk) = (sigk_face(), sigk_c(), dsk());
        let g0 = G;
        for k in 0..nxy {
            let psk = (self.ps[k] / P0).powf(KAPPA);
            self.ps_kappa[k] = psk;
            let phis = self.topo[k] * g0;
            let mut s_below = 0.0;
            for l in (0..NL).rev() {
                let kc = l * nxy + k;
                let th = self.th[kc];
                self.phi_c[kc] = phis + CP * psk * (s_below + th * (sf[l + 1] - sc[l]));
                s_below += th * dsk[l];
            }
        }
    }

    /// 由 q 重建质量加权示踪量 qq = ps·q。
    pub(crate) fn sync_qq(&mut self) {
        let nxy = self.g.nxy;
        for l in 0..NL {
            for k in 0..nxy {
                self.qq[l * nxy + k] = self.ps[k] * self.q[l * nxy + k];
            }
        }
    }

    /// 由 qq 恢复 q（截负、上限 0.05 kg/kg）。
    pub(crate) fn recover_q(&mut self) {
        let nxy = self.g.nxy;
        for l in 0..NL {
            for k in 0..nxy {
                let v = (self.qq[l * nxy + k] / self.ps[k]).clamp(0.0, 0.05);
                self.q[l * nxy + k] = v;
                self.qq[l * nxy + k] = self.ps[k] * v;
            }
        }
    }
}
