//! M4 湿气候内核：在立方球干原始方程之上叠加太阳年周期、辐射、陆海热力差异、
//! 边界层、对流、凝结、云与降水，以及柯本气候统计。
//!
//! ## 网格
//!
//! **物理跑在立方球网格上**（`6N²` 格），不是输出经纬网格。理由：
//! * `ocean_diffuse` 需要真实的水平邻格与面积权重，立方球有精确的棱边（`edge.nb`
//!   跨面已由 halo 处理、`area` 是精确球面四边形面积）；经纬网格要额外处理极区周期。
//! * 逐列物理（`column/moist/pbl/radiation/surface/thermo`）本来就只吃标量与单列数组，
//!   换成哪个网格的格点都一样，零改动。
//!
//! 诊断场（t2m/slp/云/降水…）在立方球上算完，再 `remap` 到输出网格（`onx×ony`）
//! 供前端渲染与 IPC —— 这与动力场的输出路径一致。

pub mod column;
pub mod gyre;
pub mod moist;
pub mod ocean;
pub mod pbl;
pub mod radiation;
pub mod surface;
pub mod thermo;
pub mod clim;
mod dyncore;

use crate::model::cubed::CubedDry;
use crate::model::DynCore;
use column::{step_column, Col, Diag, Forc};
use moist::sig_c;
use radiation::RadParams;
use surface::{ice_cover, Sfc, T_FRZ};
use thermo::*;
use crate::model::sigma::{n_threads, NL};

/// 与动力内核一致的参考气压（Exner 用）。
const P00: f64 = 101325.0;
const KAP: f64 = RD / CP;
/// 标准递减率 6.5 K/km 对应的 T–p 指数 R·Γ/g。
const LAPSE_EXP: f64 = RD * 0.0065 / G;
const K_OCEAN: f64 = 5.0e4; // 海洋热输送扩散系数 m²/s，对应经向输送峰值约 1 PW

fn pi_c(ps: f64, l: usize) -> f64 {
    (ps * sig_c(l) / P00).powf(KAP)
}

/// 海平面气温 K 随纬度（0°≈27°C，30°≈18°C，80°≈-27°C）。
fn t_sea(lat: f64) -> f64 {
    let s2 = lat.to_radians().sin().powi(2);
    300.0 - 30.0 * s2 - 26.0 * s2 * s2
}

/// 动力步长：按 CFL 反比于分辨率缩小。
///
/// 约束来自最快的显式波（外重力波 c≈330 m/s）：c·dt 必须明显小于最短格距。
/// **实参 `n` 是立方球每面格数**（N=48 → 13824 格、最短棱距 147 km），
/// 不是输出网格列数（192/96 只用于渲染，与 CFL 无关）。
///
/// 标定：N=48 → 300 s（长期稳定、实测半天无 NaN）。格距 ∝ 1/N，所以
/// `dt ∝ 1/N`：N=96 → 150 s。原来按"输出列 192"写死，N=96 时会错误地仍选
/// 300 s，CFL 直接翻倍到 ~1.3 必然失稳——这是加 N=96 选项时踩到的坑。
/// 候选值都能整除 86400 s，避免日平均诊断出现半步抖动。
/// 环境变量 WX_DT 可强制指定（诊断用）。
fn pick_dt(n: usize) -> f64 {
    if let Some(v) = std::env::var("WX_DT").ok().and_then(|s| s.parse::<f64>().ok()) {
        return v.max(5.0);
    }
    // N=48 → 300 s；N=96 → 150 s；N=192 → 75 s（按 1/N 缩放）
    let want = 300.0 * 48.0 / n as f64;
    const CAND: [f64; 14] = [
        300.0, 240.0, 200.0, 150.0, 120.0, 100.0, 90.0, 80.0, 75.0, 60.0, 50.0, 40.0, 30.0, 20.0,
    ];
    CAND.into_iter().find(|&d| d <= want).unwrap_or(10.0)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GlobalStats {
    pub t2m: f64,
    pub sst: f64,
    pub precip: f64,
    pub olr: f64,
    pub asr: f64,
    pub cloud: f64,
    pub ice_n: f64,
    pub ice_s: f64,
}
pub struct Climate {
    /// 立方球动力内核（物理跑在它的网格上，`6N²` 格）
    core: CubedDry,
    /// 立方球格数 `6N²`
    nxy: usize,
    pub orbit: Orbit,
    pub rad: RadParams,
    /// 每 n_sub 个动力步做一次物理（约 600 s）
    n_sub: usize,
    sub_ctr: usize,
    dt_phys: f64,
    gwd_gain: f64,
    /// 关掉后只积分动力核心（能量收支诊断用）
    pub physics_on: bool,
    /// 开关真日变化（瞬时太阳高度角）。默认开；关掉即退回旧的日平均入射
    /// （对照实验用，`WX_NODIURNAL`）。
    pub diurnal: bool,
    have_stats: bool,
    land_frac: Vec<f32>,
    topo_std: Vec<f32>,
    topo_raw: Vec<f64>,
    sfc: Vec<Sfc>,
    /// 大陆性：平滑陆地占比 0（孤岛/海岸）–1（大陆腹地），由 `refresh_biome` 算。
    /// 只影响地表类型反照率底色，不进存档。
    interior: Vec<f64>,
    /// 上一次算 `interior`/底色时用的地形快照。
    ///
    /// ⚠ 必需：地形注入是**限速**的（`MAX_DH_PER_DAY`=200 m/模式日，τ=1 天），
    ///   笔刷抬 4000 m 要 20 天才到位。若只在笔刷那一刻算一次底色，
    ///   此后地形一路长高而底色永远停在低地值（实测：抬到 1000 m 时
    ///   反照率仍是 0.130 的雨林底色，而高原应为 0.26）。
    ///   这里每步物理前比一次快照，变了就重算，地形与底色始终同步。
    biome_topo: Vec<f64>,
    /// **深层水温** K（立方球海洋格，陆格不读）。见 `ocean` 模块的说明。
    ///
    /// 为什么不放进 `Sfc`：`Sfc` 是逐列物理的入参（`Copy`、每格一份），
    /// 而深层温度不参与任何逐列计算，只在物理步收尾做一次两层交换。
    /// 塞进去会白白放大 `Col` 的拷贝量，而且让"地表状态"的语义变糊。
    t_deep: Vec<f64>,
    /// 全球翻转量 Sv（构造时从 `WX_OVERTURN` 读一次，0 = 关闭海洋翻转）。
    ///
    /// 做成字段而不是每步读环境变量：`pbl::flag` 的注释记录过"每格每步查环境变量
    /// 吃掉 60% 物理耗时"的坑。测试也直接改这个字段做开/关对照。
    pub overturn_sv: f64,
    /// 是否启用表层环流（A 方案）。默认开；`WX_NOGYRE=1` 关掉。
    pub gyre_on: bool,
    /// Ekman 抽吸强度系数（构造时读 `WX_SUCT`，默认 1）。
    suct_gain: f64,
    /// 最近一次无辐散投影后的最大散度 1/s（诊断：应 ~1e-10 量级）。
    gyre_div_worst: f64,
    /// 最近一次投影后的表层流场（立方球格，m/s），诊断/测试用。
    gyre_u: Vec<[f64; 3]>,
    /// 立方球静态几何缓存：格心纬度、格面积、4 邻格表。
    ///
    /// ⚠ 这三样从构造起就不变（网格固定），但每步物理都要用。现算的话
    ///   `neighbors()` = 4 次 `edge_of` 查表，13824 格 × 144 步/天 = 800 万次/天。
    ///   缓存一份（432 KB）省掉这一步。`pos` 不缓存，直接从 `core.grid()` 借用。
    lat_c: Vec<f64>,
    area_c: Vec<f64>,
    nb_cube: Vec<[usize; 4]>,
    p_ema: Vec<f64>,
    c_ema: Vec<f64>,
    // 诊断场（**输出网格**行主序，行 0 在北；长度 = onx*ony）
    t2m: Vec<f64>,
    slp: Vec<f64>,
    precip: Vec<f64>,
    cloud: Vec<f64>,
    cl_lmh: [Vec<f64>; 3],
    snow_ice: Vec<f64>,
    /// 锋面识别用的标量场：近地面三层位温的平均（σ 0.79–0.96）。
    ///
    /// 为什么不用地表 T2m：地表温度由海陆热力差异主导，热锋参数的零线会
    /// 变成围着海岸和山地的闭合环。低层位温是真正的气团属性，锋带在那里
    /// 呈开放曲线（2026-11-15 在真实 M4 上实测：地表场 3/4 条闭合，
    /// 本场 0 条闭合、每天 5–6 条锋带）。见 `overlay::build_fronts`。
    front_th: Vec<f64>,
    landf: Vec<f64>,
    olr: Vec<f64>,
    asr: Vec<f64>,
    evap: Vec<f64>,
    rh_low: Vec<f64>,
    clim: clim::Clim,
    /// 分环节物理增量诊断累计（`WX_PHYSDIAG=1` 才累积；默认 None）。
    phys_diag: Option<column::PhysDiag>,
}

impl Climate {
    /// 构造：立方球每面 `N×N`，输出网格 `onx×ony`。
    pub fn new(n: usize, onx: usize, ony: usize, lat_max: f64, seed: u64) -> Self {
        let mut core = CubedDry::new(n, onx, ony, lat_max, seed);
        core.hs94 = false;
        core.moist = true;
        core.noise_amp = 0.0;
        core.sponge_vadv = std::env::var("WX_SVADV").map(|v| v != "0").unwrap_or(true);
        core.theta_anchor = std::env::var("WX_ANCHOR").map(|v| v != "0").unwrap_or(false);
        core.theta_vdiff = std::env::var("WX_TVDIFF").map(|v| v != "0").unwrap_or(false);
        let dt = pick_dt(n);
        core.set_dt(dt);
        let n_sub = ((600.0 / dt).round() as usize).max(1);
        let nxy = core.grid().nxy;
        let ntot = onx * ony;
        let z = || vec![0.0; ntot];
        // 立方球几何缓存：网格是固定的，只在构造时取一次
        let lat_c: Vec<f64> = (0..nxy).map(|k| core.lat_at(k)).collect();
        let area_c: Vec<f64> = (0..nxy).map(|k| core.area_at(k)).collect();
        let nb_cube: Vec<[usize; 4]> = (0..nxy).map(|k| core.neighbors(k)).collect();
        Self {
            core,
            nxy,
            orbit: Orbit::default(),
            rad: radiation::params_from_env(),
            n_sub,
            sub_ctr: 0,
            dt_phys: dt * n_sub as f64,
            gwd_gain: 1.0,
            physics_on: true,
            diurnal: std::env::var("WX_NODIURNAL").is_err(),
            have_stats: false,
            land_frac: vec![0.0; nxy],
            topo_std: vec![0.0; nxy],
            topo_raw: vec![0.0; nxy],
            sfc: vec![Sfc { land: false, ts: 288.0, ti: T_FRZ, ice: 0.0, soil: 75.0, snow: 0.0, alb: 0.0, tsdeep: 288.0 }; nxy],
            interior: vec![0.0; nxy],
            biome_topo: vec![f64::NAN; nxy],
            t_deep: vec![ocean::T_DEEP_INIT; nxy],
            overturn_sv: ocean::overturn_sv_from_env(),
            gyre_on: std::env::var("WX_NOGYRE").is_err(),
            suct_gain: std::env::var("WX_SUCT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(1.0),
            gyre_div_worst: 0.0,
            gyre_u: vec![[0.0; 3]; nxy],
            lat_c,
            area_c,
            nb_cube,
            p_ema: vec![0.0; nxy],
            c_ema: vec![0.0; nxy],
            t2m: z(),
            slp: vec![1013.0; ntot],
            precip: z(),
            cloud: z(),
            cl_lmh: [z(), z(), z()],
            snow_ice: z(),
            front_th: z(),
            landf: z(),
            olr: z(),
            asr: z(),
            evap: z(),
            rh_low: z(),
            clim: clim::Clim::new(ntot),
            phys_diag: if std::env::var("WX_PHYSDIAG").map(|v| v == "1").unwrap_or(false) {
                Some(column::PhysDiag { steps: 0, acc: vec![[0.0; 8]; NL] })
            } else {
                None
            },
        }
    }

    /// 分环节物理增量诊断报告（`WX_PHYSDIAG=1` 时非空；否则提示未启用）。
    pub fn phys_diag_report(&self) -> String {
        match &self.phys_diag {
            Some(d) => d.report(),
            None => String::from("(phys_diag 未启用：设 WX_PHYSDIAG=1)\n"),
        }
    }

    pub fn core(&self) -> &CubedDry {
        &self.core
    }
    fn is_land(&self, k: usize) -> bool {
        if self.have_stats {
            self.land_frac[k] >= 0.5
        } else {
            self.topo_raw[k] > 0.0
        }
    }

    fn fresh_sfc(&self, k: usize, land: bool) -> Sfc {
        let lat = self.core.lat_at(k);
        let ts_sea = t_sea(lat);
        // 反照率底色：先按"大陆腹地"给（interior=1），由 `refresh_biome` 再用
        // 平滑陆地占比改成海岸/腹地各自的底色。海洋格给 0（不读）。
        let elev = self.core.topo_cube()[k];
        let alb = if land { surface::biome_base(lat, elev, 1.0) } else { 0.0 };
        if land {
            let ts = ts_sea - 0.0065 * elev;
            let snow = if ts < 270.0 { 100.0 } else { 0.0 };
            Sfc { land, ts, ti: T_FRZ, ice: 0.0, soil: 75.0, snow, alb, tsdeep: ts }
        } else {
            let ice = if ts_sea < T_FRZ - 3.0 { 1.0 } else { 0.0 };
            Sfc { land, ts: ts_sea.max(T_FRZ), ti: ts_sea.clamp(230.0, T_FRZ), ice, soil: 75.0, snow: 0.0, alb, tsdeep: ts_sea }
        }
    }

    /// 重算每格陆地的干地反照率底色（地表类型）。
    ///
    /// 唯一需要"邻域信息"的量是**大陆性** `interior`：离海岸多远。
    ///
    /// 用**多源 BFS 求到最近海洋格的跳数**（海洋格 dist=0），再归一化。
    ///
    /// ⚠ 别用"邻格平均陆地占比"（第一版这么写的，实测 interior 全 0）：N=48 时
    ///   做 10 次平均的支撑半径已接近全球，结果必然收敛到**全球陆地占比 0.4**，
    ///   任何格都到不了 1，sand 前 10 亮只有 0.25。距离场没有这个问题——
    ///   它衡量的是"离水汽源多远"，这才是干旱的物理成因。
    ///
    /// 尺度：N=48 格距约 200 km，取 1.5→8 跳（≈300→1600 km）的 smoothstep，
    /// 海岸 0、大陆腹地 1。撒哈拉跨约 4000 km，中心 10 跳以上，饱和为 1。
    fn refresh_biome(&mut self) {
        let n = self.nxy;
        const FAR: u16 = u16::MAX;
        let mut dist = vec![FAR; n];
        let mut q: Vec<usize> = Vec::with_capacity(n);
        for k in 0..n {
            if !self.sfc[k].land {
                dist[k] = 0;
                q.push(k);
            }
        }
        let any_ocean = !q.is_empty();
        let mut head = 0;
        while head < q.len() {
            let k = q[head];
            head += 1;
            let d = dist[k];
            for nb in self.core.neighbors(k) {
                if dist[nb] == FAR {
                    dist[nb] = d.saturating_add(1);
                    q.push(nb);
                }
            }
        }
        for k in 0..n {
            // 全陆地（罕见）或该格不可达时按"极深内陆"处理
            let d = if any_ocean && dist[k] != FAR { dist[k] as f64 } else { 60.0 };
            let t = ((d - 1.5) / 8.0).clamp(0.0, 1.0);
            self.interior[k] = t * t * (3.0 - 2.0 * t);
        }
        let topo = self.core.topo_cube().to_vec();
        for k in 0..n {
            if !self.sfc[k].land {
                self.sfc[k].alb = 0.0;
                continue;
            }
            let lat = self.core.lat_at(k);
            self.sfc[k].alb = surface::biome_base(lat, topo[k], self.interior[k]);
        }
        // 记快照：`sync_biome()` 靠它判断"地形变了没有"
        self.biome_topo.copy_from_slice(&topo);
    }

    /// 地形若变了就重算地表类型底色，并处理"陆地从海里长出来"。
    ///
    /// 每步物理前调用（代价 = 一次 nxy 比较）。
    ///
    /// 两件事：
    /// 1. **底色跟着地形走**。限速注入下地形每天最多涨 200 m，而 `biome_base`
    ///    的裸岩项在 1200–2500 m 之间变化 0.26 量级，所以 10 m 的更新阈值对应
    ///    <0.2% 的反照率滞后，物理上看不出来。用阈值是为了避免每步都跑 BFS。
    /// 2. **陆海翻转**。IPC 的 `SetTerrain` 只调 `add_topo_delta`（改 `topo_target`），
    ///    **不更新 `land_frac`**，于是 `is_land` 恒为 false、`sfc.land` 恒为 false，
    ///    抬出来的新陆地永远被当海洋（反照率 0.06+，且没有土壤/积雪）。
    ///    这里用"已注入地形 > 0"兜底：地形一旦从海底升到海平面以上，
    ///    就补建该格的陆地表面。
    fn sync_biome(&mut self) {
        const EPS_M: f64 = 10.0;
        let topo = self.core.topo_cube();
        let changed = topo
            .iter()
            .zip(self.biome_topo.iter())
            .any(|(a, b)| (a - b).abs() > EPS_M);
        if !changed {
            return;
        }
        // 地形变了才可能发生陆海翻转（代价：一次 nxy 遍历）
        for k in 0..self.nxy {
            if self.sfc[k].land || topo[k] <= 0.0 {
                continue;
            }
            // 未登记为陆地、但已注入地形 > 海平面 → 新生成的陆地。
            // 同步把 land_frac 抬到 1，否则下次 `apply_surface_stats`
            // 会按旧的 0 又把它判回海洋。
            self.sfc[k] = self.fresh_sfc(k, true);
            self.land_frac[k] = 1.0;
            self.have_stats = true;
        }
        self.refresh_biome();
    }

    /// 用给定地形重置整个气候态（海底地形不进入大气，大气看到的下边界是海平面）。
    ///
    /// `mean` 是**输出网格**（`onx×ony`）的地形；内部散布到立方球。
    pub fn reset(&mut self, mean: &[f32]) {
        // ⚠ `mean` 是**输出网格**（onx×ony）长度，先散布到立方球。
        let cube = self.core.scatter_out_to_cube(mean);
        self.reset_cube_topo(&cube);
    }

    /// 直接用**立方球网格**的地形重置（`cube` 已是 6N² 长）。
    ///
    /// ⚠ 不能传给 `reset_with_topo`：那个方法会再 scatter 一次（把 6N² 当输出网格解析），
    ///   长度不符时 `in_map` 越界读到错位地形 → ps 崩到 40 kPa、t2m 出现 200°C。
    pub fn reset_cube_topo(&mut self, cube: &[f64]) {
        for k in 0..self.nxy {
            self.topo_raw[k] = cube[k];
        }
        let clamped: Vec<f64> = cube.iter().map(|&h| h.max(0.0)).collect();
        self.core.reset_with_topo_cube(&clamped);
        // 地形平滑（σ 坐标模式的标准预处理）。
        // ⚠ 立方球 200 km 格距下真实地形的孤立尖峰很致命：实测有 4882 m 的格紧邻 0 m，
        //   这种高差让 PGF 的离散抵消误差变成持续伪力（t=0 就有 1.2e-2 m/s² 的
        //   局地单向加速度），1 天内把风推到 250 m/s 钳制上限。
        // ⚠ 但 2 次 pass 只够压住"第 1 天的尖峰冲击"，**不够长期稳定**：
        //   2026-11-22 实测 N=24 有地形时，第 23 天顶层（L0）温度从 213 K 爆到
        //   1300 K、同时出现 66 K 冷点，而**平地形 38 天完全稳定**
        //   （T2m 10.8、SST 15.5、umax 10）。说明是残余的陡坡在每个模式日
        //   持续给顶层注入伪加热，20 多天累积到发散。
        //   次数可用 `WX_SMOOTH` 覆盖（诊断用）。
        let passes: usize = std::env::var("WX_SMOOTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        self.core.smooth_topo(passes);
        // **地形幅度压缩**：σ 坐标下 PGF 的两个大项 `−∇Φ` 与 `cₚθ∇π` 靠离散相消，
        // `Φ = g·h` 越大，截断误差的绝对值越大、越难抵消。
        //
        // 2026-11-22 三组对照（`examples/topo_kind`，N=24，25 天）确认
        // **损失的是幅度，不是粗糙度**：
        //
        // | 地形 | 峰值 | 结果 |
        // |---|---|---|
        // | 真实地形 | 3869 m | 第 2 天崩（顶层 θ 到 1300 K） |
        // | 真实地形 ×0.3 | 1326 m | 25 天稳定 |
        // | 光滑高斯山包 | 3869 m | 25 天稳定 |
        // | 真实地形 + 限坡 800 m | 4018 m | 仍然崩（限坡只压单步落差，
        // |   |  | 压不住 40 格累积起来的高原） |
        //
        // 所以这里按峰值做**等比压缩**（形状不变、海拔数字变小）：
        // 可视地形仍是原样（显示层 `Terrain` 不动），只是模式层的地形。
        // 可用 `WX_HSCALE` 覆盖（1.0 = 不压缩）。
        let hscale: f64 = std::env::var("WX_HSCALE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.3);
        if (hscale - 1.0).abs() > 1e-9 {
            let topo = self.core.topo_cube().to_vec();
            let scaled: Vec<f64> = topo.iter().map(|&h| (h * hscale).max(0.0)).collect();
            self.core.reset_with_topo_cube(&scaled);
            // 模式层地形与 `topo_raw` 都跟着压，后面 `fresh_sfc` 的递减率订正才一致
            for k in 0..self.nxy {
                self.topo_raw[k] = scaled[k];
            }
        }
        // **地形限坡**（2026-11-29 接入主路径）。
        //
        // ⚠ 历史：2026-11-22 测过"真实地形（未压幅度）+ 限坡 800m → 仍崩"，
        //   那时判定限坡无效。但当时没做幅度压缩（HSCALE=1）。现在 HSCALE=0.3
        //   已把峰值压到 ~1.2 km，条件不同，值得重测。
        //
        // 限坡约束的正是 σ 坐标 PGF 相消失效的那个量——相邻格高差 ΔΦ。
        // `limit_slope` 迭代把每格夹到 `[邻格最小−max_dh, 邻格最大+max_dh]`，
        // 多 pass 让约束沿格边传播（尖峰被邻格反复夹低）。
        // 800 m/格 @200 km 格距 = 4‰ 坡度，与真实大陆坡同量级。
        // 用 `WX_MAXDH` 覆盖（0 = 关闭）。
        let max_dh: f64 = std::env::var("WX_MAXDH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(800.0);
        if max_dh > 0.0 {
            self.core.limit_slope(max_dh, 8);
            // topo_raw 与模式层地形保持一致（fresh_sfc 的递减率订正要用）
            let limited = self.core.topo_cube().to_vec();
            for k in 0..self.nxy {
                self.topo_raw[k] = limited[k];
            }
        }
        let sm = self.core.topo_cube().to_vec();
        self.core.reset_with_topo_cube(&sm);
        self.init_state();
    }

    fn init_state(&mut self) {
        let nxy = self.nxy;
        // 逐格初始化（立方球没有"行 = 纬度"的结构，一切按格心纬度算）
        for k in 0..nxy {
            let land = self.is_land(k);
            self.sfc[k] = self.fresh_sfc(k, land);
            self.p_ema[k] = 0.0;
            self.c_ema[k] = 0.0;
        }
        // 地表类型底色需要陆地占比场，必须在上面的 `sfc` 建好（`land` 标志就位）之后
        self.refresh_biome();
        {
            let n = nxy;
            let lat_c: Vec<f64> = (0..n).map(|k| self.core.lat_at(k)).collect();
            let topo = self.core.topo_cube().to_vec();
            let (ps_v, th_v, q_v) = self.core.fields_mut();
            for k in 0..n {
                let lat = lat_c[k];
                let ts_sea = t_sea(lat);
                // ⚠ `floor` 必须随地形下移，否则高原上空的初值被钳成一条**平直的
                //   215 K 廓线**，与邻近海面格的 θ 形成几百 K 的水平梯度——这是
                //   2026-11-22 定位到的长积分失稳源（`examples/track_cell` 记录到
                //   单格 θ 逐小时在 190–556 K 振荡）。物理上 4 km 高空的绝对温度
                //   本来就该比海平面低 ~26 K，钳到同一个 floor 是错的。
                //
                //   下移量按 6.5 K/km 的 60% 给：这样即使 `t_surf·σ^κ` 已经低于
                //   海平面 floor，也不会被抬回去造出"高原顶上比海面同层还暖"。
                let floor = 215.0 - 10.0 * (lat.abs() / 90.0).powi(2)
                    - 0.6 * 0.0065 * topo[k];
                // 等温位的标准递减率大气：p 面上温度只依赖纬度，故地形不产生虚假 PGF
                let t_surf = ts_sea - 0.0065 * topo[k];
                let ps = P00 * (t_surf / ts_sea).powf(1.0 / LAPSE_EXP);
                ps_v[k] = ps;
                for l in 0..NL {
                    let sg = sig_c(l);
                    let t = (t_surf * sg.powf(LAPSE_EXP)).max(floor);
                    let rh = (0.8 * sg).clamp(0.02, 0.7);
                    th_v[l * n + k] = t / pi_c(ps, l);
                    q_v[l * n + k] = rh * qsat(t, ps * sg);
                }
            }
        }
        self.core.restatic();
        self.core.balance_winds();
        // 赤道附近 f→0，热成风反解出的西风过强且无物理依据，按纬度渐隐。
        // ⚠ 这里与 `balance_winds` 内部保持一致的 taper（8°–22° smoothstep），
        //   只为削掉赤道奇点；N=48 干核心的稳定性验证里已经确认这个 taper 是安全的
        //   （真正危险的是把 ∂M/∂φ 在分箱场上求梯度，那是另一回事）。
        //
        // ⚠ `WX_EQTAPER=0` 关闭（消融用）：`init.rs::balance_winds` 的注释明确说
        //   **不做赤道 taper**（曾经的 8°–22° 会在 13–16° 造出 f+ζ≈0 的急流），
        //   而这里却做了——两处口径矛盾，是 Gemini 审稿指出的根因候选之一。
        //   默认 1 保持已验证基线，消融实验用 0 对照。
        let eqtaper = std::env::var("WX_EQTAPER").map(|v| v != "0").unwrap_or(true);
        if eqtaper {
            for l in 0..NL {
                for k in 0..nxy {
                    let lat = self.core.lat_at(k);
                    let a = ((lat.abs() - 8.0) / 14.0).clamp(0.0, 1.0);
                    let w = a * a * (3.0 - 2.0 * a);
                    self.core.scale_u(l, k, w);
                }
            }
        }
        self.core.snapshot_theta_ref();
        // 诊断用：`WX_UINIT=<factor>` 缩放初始地转风，检验"初值不平衡是否失稳元凶"。
        if let Ok(v) = std::env::var("WX_UINIT") {
            if let Ok(fac) = v.parse::<f64>() {
                for l in 0..NL {
                    for k in 0..nxy {
                        self.core.scale_u(l, k, fac);
                    }
                }
            }
        }
        self.core.noise_amp = 0.3;
        self.core.add_theta_noise();
        self.core.noise_amp = 0.0;
        self.core.sync_qq_pub();
        *self.core.t_days_mut() = 0.0;
        self.sub_ctr = 0;
        self.clim.reset();
        self.diagnose_surface();
    }

    /// 立方球网格上的海平面气压场（hPa）。
    ///
    /// ## 为什么需要一个统一入口
    ///
    /// 旧版两处各自抄了一份
    /// `p·(1 + 0.0065·min(h,2500)/t2m)^{1/(RΓ/g)}`，直接拿**瞬时逐格 2 m 气温**
    /// 做分母。这在立方球 200 km 格距上是等压线破碎的主要放大器之一：
    ///
    /// * `d p_sl/dT < 0`，约 −0.05 hPa/K @1.2 km 地形；
    /// * 相邻格的 `t2m` 受云影、积雪、海陆跳变、土壤湿度影响，差 4–5 K 是常态；
    /// * 于是**同一片光滑气压场**被订正成 2–4 hPa 的格点锯齿 —— 量级恰好等于
    ///   等压距 4 hPa，画出来就是断成一片片小碎岛。
    ///
    /// ## 现在的口径
    ///
    /// 1. **订正温度取平滑过的近地面气温**。平滑用 `smooth_field`（棱通量型，
    ///    严格保全球面积积分，不改变全球平均气压），默认 2 pass；`WX_SLPSMOOTH`
    ///    可调，`0` 关闭（= 逐格瞬时温度，仅用于 A/B 对照）。
    /// 2. **订正式改用带截断的静力解** `reduce_to_sea_level`：温度下限 200 K、
    ///    压比上限 1.45，防止高地形冷异常凭空造出 >1060 hPa 的假高压。
    /// 3. `t` 用**最低模式层气温**（`th_low·π`），不是 `0.5(t_air + 地表皮温)`：
    ///    地表辐射温度比 2 m 气温高 8–10 K，掺进去等于凭空加 4–5 K 的偏暖
    ///    （`column.rs` 里对 `t2m` 已修过同一个坑）。
    ///
    /// 输入 `t_stn` 是**格点本站气温 K**（调用方已按自己口径算好）。
    ///
    /// ## 平滑作用在哪一层
    ///
    /// 两级，各自独立开关：
    ///
    /// 1. `WX_SLPSMOOTH`（默认 2）作用在**订正温度**上。这一级只压"订正比"的低频
    ///    抖动，物理上是在假设"邻近格的近地面气温不该差 5 K"。
    /// 2. `WX_SLPFIELD`（默认 0，**关闭**）作用在**算完的 slp 场本身**上。
    ///    默认关闭是有意的：`ps` 的格点噪声是动力侧的问题，在诊断里抹掉它会让
    ///    "动力学修好了"的结论变成自欺。只有在需要出图、或明确只要视觉干净时才开。
    ///    打开时它是全局最后一道低通，`smooth_field` 严格保 `Σ A·slp`，
    ///    全球平均气压不受影响。
    fn slp_cube(&self, ps: &[f64], topo: &[f64], t_stn: &[f64]) -> Vec<f64> {
        let nxy = self.nxy;
        let passes: usize = std::env::var("WX_SLPSMOOTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        let field_passes: usize = std::env::var("WX_SLPFIELD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let t_sm = self.core.smooth_field(t_stn, passes);
        let mut out = vec![0.0f64; nxy];
        for k in 0..nxy {
            out[k] = thermo::slp_hpa(ps[k], topo[k], t_sm[k]);
        }
        if field_passes > 0 {
            out = self.core.smooth_field(&out, field_passes);
        }
        out
    }

    /// 由地表状态刷新不依赖物理步的诊断场（初始化 / 地形改动后调用）。
    ///
    /// 先在**立方球网格**上算，再 remap 到输出网格。
    fn diagnose_surface(&mut self) {
        let nxy = self.nxy;
        let mut t2m_c = vec![0.0f64; nxy];
        let mut t_stn_c = vec![0.0f64; nxy];
        let mut front_c = vec![0.0f64; nxy];
        let mut landf_c = vec![0.0f64; nxy];
        let mut snow_c = vec![0.0f64; nxy];
        let slp_c;
        {
            let ps = self.core.ps_cube();
            let th = self.core.th_cube();
            let topo = self.core.topo_cube();
            for k in 0..nxy {
                let s = &self.sfc[k];
                let ts = surface::rad_temp(s);
                landf_c[k] = if s.land { 1.0 } else { 0.0 };
                snow_c[k] = if s.land { (s.snow / 50.0).min(1.0) } else { ice_cover(s.ice) };
                let t_air = th[(NL - 1) * nxy + k] * pi_c(ps[k], NL - 1);
                t_stn_c[k] = t_air;
                let t2m = 0.5 * (t_air + ts) - T0;
                t2m_c[k] = t2m;
                front_c[k] = (1..=3).map(|d| th[(NL - d) * nxy + k]).sum::<f64>() / 3.0;
            }
            slp_c = self.slp_cube(ps, topo, &t_stn_c);
        }
        self.t2m = self.core.remap_to_out(&t2m_c);
        self.slp = self.core.remap_to_out(&slp_c);
        self.front_th = self.core.remap_to_out(&front_c);
        self.landf = self.core.remap_to_out(&landf_c);
        self.snow_ice = self.core.remap_to_out(&snow_c);
    }

    /// 前进一个动力步；每 n_sub 步触发一次物理。
    pub fn advance(&mut self) {
        self.core.step();
        // 地表类型底色随限速注入的地形更新。放在这里而不是 `physics()`，
        // 是为了让它**不依赖 `physics_on`**：关掉物理只做纯动力时，
        // 笔刷/ IPC 抬出来的地形同样要正确反映成地表类型。
        // （地形每天只涨 200 m，每步比一次 nxy 的代价可以忽略。）
        self.sync_biome();
        self.sub_ctr += 1;
        if self.sub_ctr >= self.n_sub {
            self.sub_ctr = 0;
            if self.physics_on {
                self.physics();
            }
        }
    }
    fn physics(&mut self) {
        let nxy = self.nxy;
        let day = self.core.t_days;
        let decl = self.orbit.declination_deg(day);
        let dist = self.orbit.dist_factor(day);
        // 真日变化：太阳直射点经度随一天推进向西移（Earth 自转）。
        let sun_lon = subsolar_lon_deg(day);
        let dt = self.dt_phys;
        // 逐列装填：一切按立方球格心纬度与格点场
        // 逐列装填：一切按立方球格心纬度与格点场
        //
        // `WX_PHYSIN`（passes，默认 0 = 关）：喂给逐列物理之前的输入平滑。
        // 诊断（WX_PHYSDIAG）显示 `t_pbl`/`t_conv` 的增量邻格差 rms 达 2–3e-2 K，
        // 是网格尺度噪声的主要注入源；相邻格各自跨过对流/PBL 阈值，根源在
        // **输入场**（t/q/u/v）本身的格点跳变。先对输入做面积加权邻域平滑，
        // 让相邻列的物理状态连续，再跑 step_column。输出仍走 `WX_PHYSMOOTH`
        // 增量平滑，两者叠加；`passes=0` 时逐位等价旧行为。
        let pin: usize = std::env::var("WX_PHYSIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let mut cols: Vec<(Col, Forc)> = Vec::with_capacity(nxy);
        {
            let ps_v = self.core.ps_cube();
            let th_v = self.core.th_cube();
            let q_v = self.core.q_cube();
            // 输入平滑：对每层的 t、q 以及东/北风分量做 smooth_field（标量场，
            // 面积加权守恒）。风的分量是东/北分量，跨面会旋转——这里只用于
            // 物理列输入（不写回核心），所以不涉及跨面基矢量一致性问题。
            let mut ts: Vec<Vec<f64>> = (0..NL).map(|l| vec![0.0f64; nxy]).collect();
            let mut qs: Vec<Vec<f64>> = (0..NL).map(|l| vec![0.0f64; nxy]).collect();
            let mut us: Vec<Vec<f64>> = (0..NL).map(|l| vec![0.0f64; nxy]).collect();
            let mut vs: Vec<Vec<f64>> = (0..NL).map(|l| vec![0.0f64; nxy]).collect();
            for k in 0..nxy {
                let ps = ps_v[k];
                for l in 0..NL {
                    let kc = l * nxy + k;
                    ts[l][k] = th_v[kc] * pi_c(ps, l);
                    qs[l][k] = q_v[kc];
                    let (uu, vv) = self.core.uv_at(l, k);
                    us[l][k] = uu;
                    vs[l][k] = vv;
                }
            }
            if pin > 0 {
                for l in 0..NL {
                    ts[l] = self.core.smooth_field(&ts[l], pin);
                    qs[l] = self.core.smooth_field(&qs[l], pin);
                    us[l] = self.core.smooth_field(&us[l], pin);
                    vs[l] = self.core.smooth_field(&vs[l], pin);
                }
            }
            for k in 0..nxy {
                let lat = self.core.lat_at(k);
                let lon = self.core.lon_at(k);
                // 瞬时入射（真日变化）：夜间为 0、正午达峰值。跨一天平均 = 原日平均。
                let insol = if self.diurnal {
                    instant_insolation(lat, lon, decl, sun_lon, dist)
                } else {
                    daily_insolation(lat, decl, dist)
                };
                let ps = ps_v[k];
                let (mut t, mut q, mut u, mut v) = ([0.0; NL], [0.0; NL], [0.0; NL], [0.0; NL]);
                for l in 0..NL {
                    t[l] = ts[l][k];
                    q[l] = qs[l][k];
                    u[l] = us[l][k];
                    v[l] = vs[l][k];
                }
                let col = Col { ps, t, q, u, v, sfc: self.sfc[k], p_ema: self.p_ema[k], c_ema: self.c_ema[k] };
                let oro = if self.sfc[k].land {
                    ((self.topo_std[k] as f64 / 500.0).powi(2) / 86400.0 * self.gwd_gain).min(1.7e-5)
                } else {
                    0.0
                };
                // 陆地占比：有统计时用真实的 `land_frac`（0–1，连续），否则退回 0/1。
                // 供 `step_column` 做海陆通量系数的连续过渡（`WX_LANDBLEND`）。
                let landf = if self.have_stats {
                    self.land_frac[k] as f64
                } else if self.sfc[k].land {
                    1.0
                } else {
                    0.0
                };
                cols.push((col, Forc { lat, insol, oro, dt, landf }));
            }
        }
        // 物理前快照（供增量平滑用，见下面 WX_PHYSMOOTH）
        let t_before: Vec<Vec<f64>> = (0..NL).map(|l| cols.iter().map(|(c, _)| c.t[l]).collect()).collect();
        let q_before: Vec<Vec<f64>> = (0..NL).map(|l| cols.iter().map(|(c, _)| c.q[l]).collect()).collect();
        let rp = self.rad;
        let nt = n_threads().min(nxy).max(1);
        let chunk = nxy.div_ceil(nt);
        let mut diags = vec![Diag::default(); nxy];
        std::thread::scope(|s| {
            for (cs, ds) in cols.chunks_mut(chunk).zip(diags.chunks_mut(chunk)) {
                let rp = &rp;
                s.spawn(move || {
                    for ((c, f), d) in cs.iter_mut().zip(ds.iter_mut()) {
                        *d = step_column(c, f, rp);
                    }
                });
            }
        });
        // 分环节物理增量诊断（`WX_PHYSDIAG=1`）：在平滑前统计各环节增量的
        // 邻格差 rms，看谁在注入网格尺度噪声。只在开启时计算，不拖慢正常路径。
        if let Some(pd) = &mut self.phys_diag {
            let g = self.core.grid();
            let get = |d: &Diag, j: usize, l: usize| -> f64 {
                match j {
                    0 => d.t_rad[l],
                    1 => d.t_pbl[l],
                    2 => d.q_pbl[l],
                    3 => d.t_conv[l],
                    4 => d.q_conv[l],
                    5 => d.t_cond[l],
                    6 => d.q_cond[l],
                    _ => if l == 0 { d.ts_inc } else { 0.0 },
                }
            };
            for l in 0..NL {
                for j in 0..8usize {
                    let vals: Vec<f64> = (0..nxy).map(|k| get(&diags[k], j, l)).collect();
                    // 邻格差 rms：val[k] − 四邻平均（面积加权）
                    let mut sq = 0.0;
                    let mut wsum = 0.0;
                    for k in 0..nxy {
                        let a = g.area[k];
                        let mut s = 0.0;
                        let mut w = 0.0;
                        for e in 0..4 {
                            let nb = g.edge_of(k, e).nb as usize;
                            if nb == k {
                                continue;
                            }
                            s += g.area[nb] * vals[nb];
                            w += g.area[nb];
                        }
                        if w <= 0.0 {
                            continue;
                        }
                        let d = vals[k] - s / w;
                        sq += a * d * d;
                        wsum += a;
                    }
                    if wsum > 0.0 {
                        pd.acc[l][j] += (sq / wsum).sqrt();
                    }
                }
            }
            pd.steps += 1;
        }
        // ---- 物理倾向水平邻域滤波（`WX_PHYSMOOTH`，默认 2 = 开启）----
        //
        // 动机：`physics_ab` 实测关掉物理后赤道相邻差 p99.9 从 2.39 降到 0.30 hPa。
        // 逐列物理是唯一“逐格独立 → 全局场”的通道，相邻格各自跨过对流/PBL 阈值
        // 就会在温度/湿度场上注入网格尺度噪声，紧模板扩散与 κ₄ 都压不住**持续注入**。
        //
        // ⚠ 必须平滑**物理增量**（`t_after − t_before`），不能直接平滑整场：
        //   整场每 600 s 被平滑一次 ÷ 一天 144 次，4Δx 很快被磨掉，实测 slp 极值
        //   跨度从 46.5 跌到 34.1 hPa（−27%），把真实天气扰动一起削了。
        //   增量平滑只滤物理注入的网格尺度部分，大尺度场原样保留（= 非局地参数化）。
        //   增量经 smooth_field（面积加权、严格守恒）平滑后加回原场，总质量不变。
        //
        // 实测（day 3，physics_ab）：passes=2 折线 143→85、闭合 116→61、
        // 中位长 983→3378 km、赤道 p99.9 2.39→1.87 hPa、slp 跨度 46.5→47.0
        // （天气扰动保留）。passes 3 与 2 接近但中位长 3378→2035 变差，故取 2。
        //
        // ⚠ 只平滑 t/q，不动 u/v：`cols` 里的风是东/北分量，跨立方球面时基矢量
        //   旋转，直接对分量做邻域平均会混入错误的切向分量。t/q 是标量，跨面无此问题。
        let psm: usize = std::env::var("WX_PHYSMOOTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        if psm > 0 {
            for l in 0..NL {
                let dtv: Vec<f64> = (0..nxy).map(|k| cols[k].0.t[l] - t_before[l][k]).collect();
                let dqv: Vec<f64> = (0..nxy).map(|k| cols[k].0.q[l] - q_before[l][k]).collect();
                let dts = self.core.smooth_field(&dtv, psm);
                let dqs = self.core.smooth_field(&dqv, psm);
                for k in 0..nxy {
                    let (c, _) = &mut cols[k];
                    c.t[l] = t_before[l][k] + dts[k];
                    c.q[l] = q_before[l][k] + dqs[k];
                }
            }
        }
        // 诊断缓存（立方球网格，随后 remap 到输出网格）
        let mut t2m_c = vec![0.0f64; nxy];
        let mut t_stn_c = vec![0.0f64; nxy];
        let mut front_c = vec![0.0f64; nxy];
        let mut landf_c = vec![0.0f64; nxy];
        let mut snow_c = vec![0.0f64; nxy];
        let mut precip_c = vec![0.0f64; nxy];
        let mut cloud_c = vec![0.0f64; nxy];
        let mut cl_c = [vec![0.0f64; nxy], vec![0.0f64; nxy], vec![0.0f64; nxy]];
        let mut olr_c = vec![0.0f64; nxy];
        let mut asr_c = vec![0.0f64; nxy];
        let mut evap_c = vec![0.0f64; nxy];
        let mut rh_c = vec![0.0f64; nxy];
        let topo = self.core.topo_cube().to_vec();
        // 海平面气压的 `ps`：逐列物理可能改了 ps（质量调整），回写后再取。
        let mut ps_c = vec![0.0f64; nxy];
        for k in 0..nxy {
            ps_c[k] = cols[k].0.ps;
        }
        // 先回写 θ/q（单次可变借用）
        {
            let (th_v, q_v) = self.core.th_q_mut();
            for k in 0..nxy {
                let (c, _) = &cols[k];
                for l in 0..NL {
                    let kc = l * nxy + k;
                    th_v[kc] = c.t[l] / pi_c(c.ps, l);
                    q_v[kc] = c.q[l];
                }
            }
        }
        // 风力逐格转成三维切矢量
        for k in 0..nxy {
            let (c, _) = &cols[k];
            for l in 0..NL {
                self.core.set_uv_at(l, k, c.u[l], c.v[l]);
            }
        }
        let th_ref = self.core.th_cube().to_vec();
        {
            for k in 0..nxy {
                let (c, _) = &cols[k];
                let d = &diags[k];
                self.sfc[k] = c.sfc;
                self.p_ema[k] = c.p_ema;
                self.c_ema[k] = c.c_ema;
                t2m_c[k] = d.t2m - T0;
                precip_c[k] = c.p_ema;
                cloud_c[k] = d.cover[3];
                for g in 0..3 {
                    cl_c[g][k] = d.cover[g];
                }
                olr_c[k] = d.olr;
                asr_c[k] = d.sw_abs;
                evap_c[k] = d.evap;
                snow_c[k] = if c.sfc.land { (c.sfc.snow / 50.0).min(1.0) } else { ice_cover(c.sfc.ice) };
                rh_c[k] = c.q[NL - 1] / qsat(c.t[NL - 1], c.ps * sig_c(NL - 1));
                front_c[k] = (1..=3).map(|dd| th_ref[(NL - dd) * nxy + k]).sum::<f64>() / 3.0;
                landf_c[k] = if c.sfc.land { 1.0 } else { 0.0 };
                // 海平面气压的订正温度用逐列物理给出的 2 m 气温（K）。
                // 注意 `d.t2m` 是绝对温度，`t2m_c` 存的才是摄氏 —— 别混用。
                t_stn_c[k] = d.t2m;
            }
        }
        // 海平面气压统一走 `slp_cube`（平滑订正温度 + 截断静力解），
        // 与 `diagnose_surface` 同一口径，避免两处公式各自漂移。
        let slp_c = self.slp_cube(&ps_c, &topo, &t_stn_c);
        // remap 到输出网格（前端只认输出网格）
        self.t2m = self.core.remap_to_out(&t2m_c);
        self.slp = self.core.remap_to_out(&slp_c);
        self.precip = self.core.remap_to_out(&precip_c);
        self.cloud = self.core.remap_to_out(&cloud_c);
        for g in 0..3 {
            self.cl_lmh[g] = self.core.remap_to_out(&cl_c[g]);
        }
        self.olr = self.core.remap_to_out(&olr_c);
        self.asr = self.core.remap_to_out(&asr_c);
        self.evap = self.core.remap_to_out(&evap_c);
        self.rh_low = self.core.remap_to_out(&rh_c);
        self.snow_ice = self.core.remap_to_out(&snow_c);
        self.front_th = self.core.remap_to_out(&front_c);
        self.landf = self.core.remap_to_out(&landf_c);
        self.core.sync_qq_pub();
        self.ocean_gyre();
        self.ocean_diffuse();
        self.ocean_overturn();
        self.push_climatology();
    }

    /// **A 方案**：风应力驱动的表层海洋。
    ///
    /// 两个互补的作用：
    ///
    /// 1. **水平**：Ekman 输送（投影成无辐散）平流 SST —— 沿岸上升流区、
    ///    信风堆积区因此有正确的温度结构。
    /// 2. **垂直**：Sverdrup 输送的**辐散**驱动两层海洋交换
    ///    （`sverdrup_divergence` → `ocean::ekman_suction` → `exchange_signed`）。
    ///
    /// ⚠ 第 2 条是关键设计，走过三次弯路才定下来：
    ///
    /// * 直接拿 Sverdrup 速度投影 → 删掉 95%（辐散在 200 km 格距上不可闭合）；
    /// * 取旋度做流函数 → 无辐散完美但幅度只剩 0.037 m/s（纬向对称部分无旋，
    ///   被取旋度丢掉）；
    /// * 逐纬度带扣纬向均值 → 纬向平均的经向输运被整个删掉。
    ///
    /// 根因是**球面拓扑**：纯纬向对称的经向输送不可能有单值流函数
    /// （绕纬圈一圈 ψ 增加 `V·2πa cosφ ≠ 0`）。那个辐散不是数值误差，
    /// 而是物理——Sverdrup 输送靠**垂直方向**闭合（副热带潜沉、赤道/南大洋
    /// 上翻）。所以它该去驱动垂直交换，而不是被硬抹成水平环流。
    fn ocean_gyre(&mut self) {
        if !self.gyre_on {
            return;
        }
        let nxy = self.nxy;
        let dt = self.dt_phys;
        // 最低层东/北风（立方球网格）
        let (mut u_e, mut v_n) = (vec![0.0f64; nxy], vec![0.0f64; nxy]);
        for k in 0..nxy {
            let (uu, vv) = self.core.uv_at(NL - 1, k);
            u_e[k] = uu;
            v_n[k] = vv;
        }
        let g = self.core.grid();
        let ocean: Vec<bool> = (0..nxy).map(|k| !self.sfc[k].land).collect();

        // ---- 1) 水平：Ekman 平流 ----
        let raw = gyre::surface_velocity(g, &u_e, &v_n, 120);
        let (uo, worst) = gyre::project_div_free(g, &raw, 120);
        self.gyre_div_worst = worst;
        let mut ts: Vec<f64> = (0..nxy).map(|k| self.sfc[k].ts).collect();
        gyre::advect_sst(&mut ts, &uo, g, &ocean, dt);

        // ---- 2) 垂直：Ekman 抽吸/上翻（w = curl(τ)/(ρf)）----
        // ⚠ 用 curl(τ)/(ρf) 直接算 w，不是"经向 Sverdrup 输送的散度 × h"。
        //   后者在 200 km 格距上离散散度到 2e-5 /s，乘 25 m 后比物理值高 500 倍。
        let tau = gyre::stress_vec(g, &u_e, &v_n);
        let curl_tau = gyre::curl_stress(g, &tau);
        let cor: Vec<f64> = (0..nxy).map(|k| self.core.cor_at(k)).collect();
        let w_ek = ocean::ekman_pumping(&curl_tau, &cor, &ocean);
        // ⚠ 扣掉面积加权平均：水不可压缩，净上翻必须为零（`Σ area·w = 0`）。
        //   不扣的话实测净上翻 +180 Sv，深层会被单向抽干。
        let (mut num, mut den) = (0.0, 0.0);
        for k in 0..nxy {
            if ocean[k] {
                num += self.area_c[k] * w_ek[k];
                den += self.area_c[k];
            }
        }
        let wmean = num / den.max(1e-9);
        let mut q = vec![0.0f64; nxy];
        for k in 0..nxy {
            if ocean[k] {
                q[k] = (w_ek[k] - wmean) * self.area_c[k] * self.suct_gain;
            }
        }
        ocean::exchange_signed(&mut ts, &mut self.t_deep, &q, &self.area_c, &ocean, dt);

        for k in 0..nxy {
            if ocean[k] {
                self.sfc[k].ts = ts[k].clamp(T_FRZ, 345.0);
                self.t_deep[k] = self.t_deep[k].clamp(240.0, 345.0);
            }
        }
        self.gyre_u.copy_from_slice(&uo);
    }

    /// 深海翻转：热带上升流把深层冷水带到混合层，高纬深层水形成。
    ///
    /// 与 `ocean_diffuse`（表层水平热输送）是两个独立的物理过程：
    /// 那一个负责"把热带的暖水往极地搬"，这一个负责"给热带一个冷的边界条件"。
    /// 两者都关掉，热带 SST 就只剩辐射-蒸发平衡，会明显偏高。
    ///
    /// 代价：一次 nxy 归一化 + 一次 nxy 交换 + 一次深层扩散，13824 格合计约
    /// 0.3 ms/步，相对 `physics()` 的十几毫秒可以忽略。
    fn ocean_overturn(&mut self) {
        let nxy = self.nxy;
        let dt = self.dt_phys;
        let ocean: Vec<bool> = (0..nxy).map(|k| !self.sfc[k].land).collect();
        let mut ts: Vec<f64> = (0..nxy).map(|k| self.sfc[k].ts).collect();

        let q = ocean::overturn_rate(&self.lat_c, &self.area_c, &ocean, self.overturn_sv);
        if self.overturn_sv <= 0.0 {
            return; // 关掉时不碰 t_deep / 不做深层扩散（对照实验用）
        }
        ocean::exchange(&mut ts, &mut self.t_deep, &q, &self.area_c, &ocean, dt);
        // 交换后混合层可能低于冰点（上升流带来 3 °C 的水），钳回冰点。
        // ⚠ 这会让热量账不严格闭合；但 20 Sv 对应的温度修正 ~1e-3 K/步，
        //   而冰点是硬约束（`ocean_step` 里同样钳），不是可选项。
        for k in 0..nxy {
            if !ocean[k] {
                continue;
            }
            self.sfc[k].ts = ts[k].clamp(T_FRZ, 345.0);
            self.t_deep[k] = self.t_deep[k].clamp(240.0, 345.0);
        }
        ocean::diffuse_deep(
            &mut self.t_deep,
            &ocean,
            &self.nb_cube,
            &self.area_c,
            &self.core.grid().pos,
            crate::model::sigma::R_EARTH,
            dt,
        );
    }

    /// 海洋热输送：对 SST 做通量形式扩散。
    ///
    /// 立方球上直接用**棱边有限体积**：每格的 4 条棱都有 `nb`（跨面已由 halo 处理）
    /// 与格面积 `area`，所以通量天然守恒、不需要极区特判。
    ///
    /// 通量 `F = K·area_e·(T_b − T_a)/d_e`，其中距离 d_e 取两格心的实际间距
    /// （`g.edge.len` 是棱长，这里用弦长更贴近拉普拉斯）。离散形式
    /// `dT_a/dt = Σ_e F/(area_a·d_e)`，反对称交换 ⇒ Σ area·T 严格守恒。
    fn ocean_diffuse(&mut self) {
        let nxy = self.nxy;
        let kk = K_OCEAN * self.dt_phys;
        let mut acc = vec![0.0f64; nxy];
        let mut seen = vec![false; nxy];
        for a in 0..nxy {
            if self.sfc[a].land {
                continue;
            }
            let nbs = self.core.neighbors(a);
            for &b in nbs.iter() {
                // 每条棱只算一次：只处理 b > a 的方向。
                // ⚠ 不能用 `b < a → skip` 之外的条件，因为 a 的 4 个邻居不按索引有序，
                //   仅靠 b>a 就能保证"每条棱恰好被两个端点之一处理一次"
                //   （相邻格互为邻居，nbs 双向对称）。
                if b <= a || self.sfc[b].land {
                    continue;
                }
                let d_e = self.core.chord_len(a, b).max(1.0);
                let area_e = self.core.area_at(a).min(self.core.area_at(b));
                let flux = kk * area_e * (self.sfc[b].ts - self.sfc[a].ts) / d_e;
                // 两侧各自除以本格体积（area·d_e）
                acc[a] += flux / (self.core.area_at(a) * d_e);
                acc[b] -= flux / (self.core.area_at(b) * d_e);
                seen[a] = true;
                seen[b] = true;
            }
        }
        for a in 0..nxy {
            if !self.sfc[a].land && seen[a] {
                self.sfc[a].ts = (self.sfc[a].ts + acc[a]).max(T_FRZ);
            }
        }
    }

    /// 当前模式月（0 = 春分后第一个月）。
    fn model_month(&self) -> usize {
        let frac = (self.core.t_days / self.orbit.year_len).rem_euclid(1.0);
        ((frac * 12.0) as usize).min(11)
    }

    fn push_climatology(&mut self) {
        let m = self.model_month();
        if self.clim.push(m, self.dt_phys / 86400.0, &self.t2m, &self.precip) {
            self.classify();
        }
    }

    /// 柯本分类。统计场（`clim`）与 `landf` 都在**输出网格**上，这里也按输出网格分类。
    fn classify(&mut self) {
        let (onx, ony) = self.core.out_dims();
        let ntot = onx * ony;
        let land: Vec<bool> = (0..ntot).map(|k| self.landf[k] >= 0.5).collect();
        let lat: Vec<f64> = (0..ntot).map(|k| self.lat_of_out_row(k / onx)).collect();
        self.clim.classify(&land, &lat);
    }

    fn lat_of_out_row(&self, j: usize) -> f64 {
        let (_, ony) = self.core.out_dims();
        let lat_max = self.core.lat_max();
        lat_max - 2.0 * lat_max * (j as f64 + 0.5) / ony as f64
    }

    /// 前端地形聚合变化后调用：更新陆地占比与海拔标准差，陆海属性翻转的格点重建地表。
    ///
    /// ⚠ 前端给的 `land_frac/topo_std` 是**输出网格**（`onx×ony`）长度，而 `sfc`
    ///   在立方球网格上。这里把二者**散布**到立方球再逐格判断陆海翻转。
    pub fn apply_surface_stats(&mut self, land_frac: &[f32], topo_std: &[f32]) {
        let lf_c = self.core.scatter_out_to_cube(land_frac);
        let ts_c = self.core.scatter_out_to_cube(topo_std);
        let n = self.nxy;
        for k in 0..n {
            self.land_frac[k] = lf_c[k] as f32;
            self.topo_std[k] = ts_c[k] as f32;
        }
        self.have_stats = true;
        for k in 0..n {
            let land = self.is_land(k);
            if land != self.sfc[k].land {
                self.sfc[k] = self.fresh_sfc(k, land);
            }
        }
        self.refresh_biome();
        self.diagnose_surface();
    }

    /// 导出可存档状态（见 `CoreState` 的说明：不含派生量）。
    ///
    /// ⚠ **风力存成东/北分量**：立方球内部是三维切矢量，但存档格式（`CoreState`）
    ///   与 M3 共用同一套标量 `u/v`。长度仍为 `NL * 6N²`（立方球网格），
    ///   每格的东/北基由 `lonlat_basis` 给出，读档时按同一基还原。
    pub fn export_core_state(&self) -> crate::model::CoreState {
        let (mon_t, mon_p, filled, cur, zone) = self.clim.export();
        let nxy = self.nxy;
        let mut u = vec![0.0f64; NL * nxy];
        let mut v = vec![0.0f64; NL * nxy];
        for l in 0..NL {
            for k in 0..nxy {
                let (uu, vv) = self.core.uv_at(l, k);
                u[l * nxy + k] = uu;
                v[l * nxy + k] = vv;
            }
        }
        crate::model::CoreState {
            t_days: self.core.t_days,
            u,
            v,
            th: self.core.th_cube().to_vec(),
            qq: self.core.qq_cube().to_vec(),
            ps: self.core.ps_cube().to_vec(),
            p_ema: self.p_ema.clone(),
            c_ema: self.c_ema.clone(),
            sfc: self
                .sfc
                .iter()
                .map(|s| crate::model::SfcState {
                    land: s.land,
                    ts: s.ts,
                    ti: s.ti,
                    ice: s.ice,
                    soil: s.soil,
                    snow: s.snow,
                })
                .collect(),
            ocean_deep_t: self.t_deep.clone(),
            clim_mon_t: mon_t,
            clim_mon_p: mon_p,
            clim_filled: filled,
            clim_zone: zone,
            clim_cur: cur,
        }
    }

    /// 恢复状态。只写"预报量 + 陆面 + 气候统计"，派生量交给下一步重算。
    ///
    /// ⚠ 地形不在这里恢复：地形属于显示层（`Terrain`），由存档的地形段负责。
    ///   这里如实恢复 `sfc`（含海温/冰/土壤水）与气候统计，所以读档后大气能接着演变、
    ///   柯本气候区也还在，而不是从冷启动重来（用户要求"下次重进可以直接重建"）。
    ///
    /// ⚠ 风力是**东/北分量**（长度 `NL * 6N²`，立方球网格），按每格的 `lonlat_basis`
    ///   还原成三维切矢量。
    pub fn import_core_state(&mut self, s: &crate::model::CoreState) -> Result<(), String> {
        let n3 = NL * self.nxy;
        if s.u.len() != n3 || s.v.len() != n3 || s.th.len() != n3 || s.qq.len() != n3 {
            // 网格不匹配的诊断：区分"旧经纬存档"与"立方球分辨率不同"两种情况
            let got_nxy = if NL > 0 { s.th.len() / NL } else { 0 };
            let hint = if got_nxy == 192 * 96 {
                "（这是旧版 192×96 经纬网格存档，与立方球内核不兼容）"
            } else {
                "（立方球每面 N 数不同）"
            };
            return Err(format!(
                "3D 场长度不符{hint}：期望 {n3}（=NL×6N²，N={}），得到 th={}（nxy={got_nxy}）",
                self.core.grid().n, s.th.len()
            ));
        }
        if s.ps.len() != self.nxy {
            return Err(format!("ps 长度不符：期望 {}，得到 {}", self.nxy, s.ps.len()));
        }
        if s.sfc.len() != self.nxy {
            return Err(format!("陆面场长度不符：期望 {}，得到 {}", self.nxy, s.sfc.len()));
        }
        let nxy = self.nxy;
        for l in 0..NL {
            for k in 0..nxy {
                self.core.set_uv_at(l, k, s.u[l * nxy + k], s.v[l * nxy + k]);
            }
        }
        self.core.th_cube_mut().copy_from_slice(&s.th);
        self.core.qq_cube_mut().copy_from_slice(&s.qq);
        self.core.ps_cube_mut().copy_from_slice(&s.ps);
        // q 由 qq/ps 反解，与质量加权示踪量自洽
        {
            let ps = self.core.ps_cube().to_vec();
            let qq = self.core.qq_cube().to_vec();
            let q = self.core.q_cube_mut();
            for k in 0..nxy {
                q[k] = if ps[k] > 1.0 { qq[k] / ps[k] } else { 0.0 };
            }
        }
        *self.core.t_days_mut() = s.t_days;
        if s.p_ema.len() == self.nxy {
            self.p_ema.copy_from_slice(&s.p_ema);
        }
        if s.c_ema.len() == self.nxy {
            self.c_ema.copy_from_slice(&s.c_ema);
        }
        for (k, src) in s.sfc.iter().enumerate() {
            self.sfc[k] = Sfc {
                land: src.land,
                ts: src.ts,
                ti: src.ti,
                ice: src.ice,
                soil: src.soil,
                snow: src.snow,
                // 不存档：由 `refresh_biome` 用纬度+地形+大陆性重算
                alb: 0.0,
                // 不存档的深层温度：置为 = 表皮，几小时内自平衡
                tsdeep: src.ts,
            };
        }
        // 反照率底色随纬度/地形/大陆性重建（存档不含它，见 `Sfc::alb` 的说明）
        self.refresh_biome();
        // 深层水温：长度对得上就直接覆盖（陆格值无所谓，读不到）
        if s.ocean_deep_t.len() == self.nxy {
            self.t_deep.copy_from_slice(&s.ocean_deep_t);
        } else {
            self.t_deep.fill(ocean::T_DEEP_INIT);
        }
        self.clim
            .import(&s.clim_mon_t, &s.clim_mon_p, s.clim_filled, s.clim_cur, &s.clim_zone)?;
        // 派生量先算一遍，让诊断场（t2m/slp/云）读档后立刻可用
        self.core.refresh_static();
        self.diagnose_surface();
        Ok(())
    }

    /// 全球面积加权平均（**真实** cosφ 权重，见 `PrimitiveDry::cw`）。
    /// 冰面积为各半球冰盖率的面积加权和（单位：格点等效，1e6 km² 量级需另乘）。
    ///
    /// ⚠ 不能用 `cj`：它是差分算子的钳制度量（|lat|>55° 铆在 cos55°），
    ///   拿来做面积积分会把极区权重放大 1.39 倍，全球平均偏冷约 2.6 K。
    pub fn global_stats(&self) -> GlobalStats {
        let (onx, ony) = self.core.out_dims();
        let mut g = GlobalStats::default();
        let (mut w_tot, mut w_oc) = (0.0, 0.0);
        // 输出网格等经纬：每格面积 ∝ cosφ，纬度由行号给出（精确）
        let mut w_row = vec![0.0f64; ony];
        for (j, wj) in w_row.iter_mut().enumerate() {
            *wj = self.lat_of_out_row(j).to_radians().cos().max(1e-6);
        }
        // 输出网格上的诊断量
        for j in 0..ony {
            let wl = w_row[j] / onx as f64;
            for i in 0..onx {
                let k = j * onx + i;
                w_tot += wl;
                g.t2m += wl * self.t2m[k];
                g.precip += wl * self.precip[k];
                g.olr += wl * self.olr[k];
                g.asr += wl * self.asr[k];
                g.cloud += wl * self.cloud[k];
            }
        }
        // 海洋 SST / 冰：陆面状态在立方球上，权重用立方球面积
        let mut w_oc_tot = 0.0f64;
        let mut w_all_tot = 0.0f64;
        for k in 0..self.nxy {
            let a = self.core.area_at(k);
            w_all_tot += a;
            if !self.sfc[k].land {
                w_oc_tot += a;
                if w_oc == 0.0 {
                    w_oc = 1.0;
                }
                g.sst += a * (self.sfc[k].ts - T0);
                let c = ice_cover(self.sfc[k].ice);
                if self.core.lat_at(k) > 0.0 {
                    g.ice_n += a * c
                } else {
                    g.ice_s += a * c
                }
            }
        }
        for v in [&mut g.t2m, &mut g.precip, &mut g.olr, &mut g.asr, &mut g.cloud] {
            *v /= w_tot;
        }
        g.sst /= w_oc_tot.max(1e-9);
        g.ice_n /= w_all_tot.max(1e-9);
        g.ice_s /= w_all_tot.max(1e-9);
        let _ = w_oc;
        g
    }

    pub fn set_year_len(&mut self, days: f64) {
        self.orbit.year_len = days.max(30.0);
    }
    pub fn dt_phys(&self) -> f64 {
        self.dt_phys
    }

    /// 面积加权的大气显热含量 ∫cp·T dm（J/m²）。动力核心单独积分时应近似守恒。
    ///
    /// 用真实 cosφ 权重（`cw`）：这是物理量的面积平均，不是离散守恒量。
    pub fn enthalpy(&self) -> f64 {
        let nxy = self.nxy;
        let (mut s, mut w) = (0.0, 0.0);
        let ps = self.core.ps_cube();
        let th = self.core.th_cube();
        for k in 0..nxy {
            let psk = ps[k];
            let h: f64 = (0..NL).map(|l| CP * th[l * nxy + k] * pi_c(psk, l)).sum();
            let a = self.core.area_at(k);
            s += a * h * psk / (G * NL as f64);
            w += a;
        }
        s / w.max(1e-9)
    }
    pub fn mass_integral(&self) -> f64 {
        self.core.mass_integral()
    }
    pub fn core_mut(&mut self) -> &mut CubedDry {
        &mut self.core
    }
    /// 立方球网格上的陆面状态（诊断脚本用）。
    pub fn sfc_cube(&self) -> &[Sfc] {
        &self.sfc
    }
    /// 立方球网格上的**大陆性**（平滑陆地占比 0–1，诊断脚本用）。
    ///
    /// 只存最近一次 `refresh_biome` 的结果，不进存档。
    pub fn interior_cube(&self) -> &[f64] {
        &self.interior
    }
    /// 立方球网格上的**深层水温** K（陆格填 `T_DEEP_INIT`，不读）。
    ///
    /// 诊断用：纬向深层温度剖面能直接看出翻转是否在起作用
    /// （热带应保持接近初始值，高纬下沉后逐步变冷）。
    pub fn deep_temp_cube(&self) -> &[f64] {
        &self.t_deep
    }
    /// 深层温度的全球海洋面积加权平均（°C）。
    pub fn deep_temp_mean(&self) -> f64 {
        let (mut s, mut a) = (0.0, 0.0);
        for k in 0..self.nxy {
            if self.sfc[k].land {
                continue;
            }
            let w = self.area_c[k];
            s += w * self.t_deep[k];
            a += w;
        }
        s / a.max(1e-9) - T0
    }
}

#[cfg(test)]
mod albedo_topo_tests {
    use super::*;

    /// 小网格快速构造：N=6（216 格），输出 16×8。
    fn mk() -> Climate {
        let mut c = Climate::new(6, 16, 8, 80.0, 7);
        c.physics_on = false; // 只测地表/反照率，不需要物理
        c.reset(&vec![0.0f32; 16 * 8]);
        c
    }

    /// **回归**：IPC/笔刷路径抬地形，反照率必须跟着地形长高。
    ///
    /// 历史 bug：`refresh_biome` 只在笔刷那一刻算一次，而地形注入限速 200 m/天，
    /// 此后底色永远停在低地值（实测抬到 1000 m 时仍给雨林 0.130）。
    #[test]
    fn albedo_follows_injected_topo() {
        let mut c = mk();
        let cell = c.cell_of(0.0, 0.0).expect("格点应在网格内");
        DynCore::add_topo_delta(&mut c, cell, 3000.0);
        let per_day = c.steps_per_day() as usize;
        // 先跑几天让地形注入并完成陆海翻转（翻转在 `sync_biome` 里，随物理步触发）
        for _ in 0..(per_day * 4) {
            c.step();
        }

        let nxy = c.nxy;
        let lat = c.core.lat_cube();
        let lon = c.core.grid().lon.clone();
        // 目标附近的立方球陆地格
        let near: Vec<usize> = (0..nxy)
            .filter(|&k| c.sfc_cube()[k].land && lat[k].abs() < 8.0 && lon[k].abs() < 8.0)
            .collect();
        assert!(!near.is_empty(), "抬出来的地形应当变成陆地");

        let alb_at = |c: &Climate| -> (f64, f64) {
            let v: Vec<f64> = near.iter().map(|&k| c.sfc_cube()[k].alb).collect();
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let mx = v.iter().cloned().fold(0.0f64, f64::max);
            (m, mx)
        };
        let (a0, _) = alb_at(&c);
        // 抬 3000 m 需 15 天（200 m/天）
        for _ in 0..(per_day * 14) {
            c.step();
        }
        let topo = near.iter().map(|&k| c.core().topo_cube()[k]).fold(0.0f64, f64::max);
        let (a1, amax) = alb_at(&c);
        assert!(topo > 2400.0, "地形应当注入到位，实得 {topo:.0} m");
        assert!(a1 > a0 + 0.03, "反照率应随地形升高（{a0:.3} → {a1:.3}）");
        // 峰顶格应到高山裸岩量级（邻格只分摊一半地形，所以看最大值）
        assert!(amax > 0.24, "峰顶裸岩反照率应 >0.24，实得 {amax:.3}");
    }

    /// **回归**：`cell_of` 返回输出网格下标，`add_topo_delta` 不能把它当立方球下标。
    ///
    /// 历史 bug：直接透传 ⇒ `cell < nxy` 恒成立，地形被改到完全不相干的位置。
    /// 这里用"注入后地形落在哪"来检验，而不是查内部字段。
    #[test]
    fn topo_delta_lands_at_requested_latlon() {
        let mut c = mk();
        let cell = c.cell_of(0.0, 0.0).expect("格点应在网格内");
        DynCore::add_topo_delta(&mut c, cell, 3000.0);
        let per_day = c.steps_per_day() as usize;
        for _ in 0..(per_day * 18) {
            c.step();
        }
        let n = c.nxy;
        let lat = c.core.lat_cube();
        let lon = c.core.grid().lon.clone();
        let topo = c.core().topo_cube();
        let peak = |la0: f64, lo0: f64, d: f64| -> f64 {
            (0..n)
                .filter(|&k| (lat[k] - la0).abs() < d && (lon[k] - lo0).abs() < d)
                .map(|k| topo[k])
                .fold(0.0f64, f64::max)
        };
        let at_target = peak(0.0, 0.0, 10.0);
        let at_anti = peak(0.0, 180.0, 10.0);
        assert!(at_target > 2000.0, "目标位置应长高，实得 {at_target:.0} m");
        assert!(at_anti < 1.0, "对跖点不应被动到，实得 {at_anti:.0} m");
    }

    /// **回归**：深海翻转必须真的给热带降温，而不是只做一个守恒的空转。
    ///
    /// 判据用"同一个模式态下开/关翻转的 SST 差"，这样不受初始化偏差影响。
    /// 20 Sv 的交换在 25 m 混合层上约 -0.2 K/天，跑 20 天应当能看出明确的差值。
    #[test]
    fn overturn_cools_tropics() {
        let run = |overturn: bool| -> f64 {
            // ⚠ 不能用 `mk()`：它关掉了 physics_on，而翻转在 `physics()` 收尾处调用。
            let mut c = Climate::new(6, 16, 8, 80.0, 7);
            c.reset(&vec![0.0f32; 16 * 8]);
            c.overturn_sv = if overturn { ocean::OVERTURN_SV } else { 0.0 };
            for _ in 0..(c.steps_per_day() as usize * 20) {
                c.step();
            }
            // 热带海洋格（|lat|<12°）的平均 SST
            let (mut s, mut n) = (0.0, 0);
            for k in 0..c.nxy {
                let sf = c.sfc_cube()[k];
                if sf.land || c.core().lat_at(k).abs() >= 12.0 {
                    continue;
                }
                s += sf.ts;
                n += 1;
            }
            s / n.max(1) as f64
        };
        let with = run(true);
        let without = run(false);
        assert!(
            with < without - 0.02,
            "翻转应压低热带 SST：开 {with:.2} K vs 关 {without:.2} K"
        );
    }
}

#[cfg(test)]
mod slp_tests {
    use super::*;

    /// 快速构造：N=8（384 格），输出 16×8，只测诊断。
    fn mk() -> Climate {
        let mut c = Climate::new(8, 16, 8, 80.0, 11);
        c.physics_on = false;
        c.reset(&vec![0.0f32; 16 * 8]);
        c
    }

    /// `slp_cube` 的订正温度平滑必须**不改变全球平均气压**。
    ///
    /// 这是 `smooth_field` 的棱通量形式最重要的性质：`Σ A·f` 严格守恒。
    /// 若哪天有人把它换成"归一化平均"或加了下限截断，全球平均气压就会漂，
    /// H/L 标注与气候统计会一起偏 —— 这条测试就是那个护栏。
    #[test]
    fn slp_cube_preserves_global_mean_pressure() {
        let c = mk();
        let nxy = c.nxy;
        let ps = c.core.ps_cube().to_vec();
        let topo = c.core.topo_cube().to_vec();
        // 造一个"噪声很大"的本站温度场：南北梯度 + 格点交替
        let t: Vec<f64> = (0..nxy)
            .map(|k| {
                let lat = c.core.lat_at(k);
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                290.0 - 0.4 * lat.abs() + 6.0 * sign
            })
            .collect();

        // 不开平滑（WX_SLPSMOOTH 由环境决定，这里直接对比同一函数的两端）
        let raw: Vec<f64> = (0..nxy).map(|k| thermo::slp_hpa(ps[k], topo[k], t[k])).collect();
        let sm = c.slp_cube(&ps, &topo, &t);

        let mean = |f: &[f64]| -> f64 {
            let (mut s, mut w) = (0.0, 0.0);
            for k in 0..nxy {
                let a = c.core.area_at(k);
                s += a * f[k];
                w += a;
            }
            s / w
        };
        let (m0, m1) = (mean(&raw), mean(&sm));
        assert!(
            (m1 - m0).abs() < 1e-6 * m0.abs(),
            "全球平均气压被平滑改变：{m0:.6} → {m1:.6}"
        );
        assert!(sm.iter().all(|v| v.is_finite() && *v > 500.0 && *v < 1200.0), "slp 超出合理范围");
    }

    /// 新口径必须压掉高地形冷异常造出的假高压（旧公式没有截断）。
    #[test]
    fn slp_cube_clamps_absurd_high_terrain() {
        let c = mk();
        let nxy = c.nxy;
        let mut ps = vec![101325.0; nxy];
        let mut topo = vec![0.0; nxy];
        let mut t = vec![300.0; nxy];
        // 一个 3000 m 的冷格：旧公式会给出 >1060 hPa
        let k0 = nxy / 2;
        ps[k0] = 70000.0;
        topo[k0] = 3000.0;
        t[k0] = 213.15;
        let slp = c.slp_cube(&ps, &topo, &t);
        assert!(slp[k0] < 1060.0, "冷高原假高压未被截断：{:.1} hPa", slp[k0]);
        assert!(slp[k0] > 950.0, "截断过头：{:.1} hPa", slp[k0]);
        // 海平面格：订正应恒等
        assert!((slp[0] - 1013.25).abs() < 0.5, "海平面格应 ≈1013：{:.2}", slp[0]);
    }
}
