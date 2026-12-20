//! 动力内核层：可插拔 trait + 第一版内核。
//!
//! 设计原则（对应《重构设计.md》）：
//!   * 内核实现 `DynCore` trait，前端与 IPC 只依赖 trait —— 升级内核不动外壳。
//!   * 升级路线对标 SpeedyWeather.jl（MIT）的成熟路径：
//!     M1 位涡平流 barotropic → M2 浅水半隐式 → M3 干原始方程 → M4 湿原始方程 + 参数化。
//!   * 地形注入沿用交接文档 4.7/4.8 的纪律：限幅 200 m/模式日 + 每步连续缓变，
//!     内核内部完成，上层只喂 `topo_target`。

pub mod barotropic;
pub mod cubed;
pub mod mock_climate;

pub mod shallow;
pub mod sigma;
/// z（高度）坐标垂直离散：与 σ 并存，用于根治 σ 坐标 PGF 的相消误差。
pub mod vert_z;

use serde::Serialize;

/// 一个格点的陆面状态（存档用；与 `climate::Sfc` 逐字段对应）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SfcState {
    pub land: bool,
    pub ts: f64,
    pub ti: f64,
    pub ice: f64,
    pub soil: f64,
    pub snow: f64,
}

/// 内核的完整可存取状态（地图存档用）。
///
/// 设计：只装**演化出来的东西**（时间、预报场、陆面/气候统计），
/// 不装能从参数重算的派生量（静力位势、诊断场、工作区）。
/// 这样文件不会无限膨胀，读回后第一步 `step()` 会自动把派生量算好。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CoreState {
    /// 模式时间（模式日），决定太阳直射纬度 / 季节
    pub t_days: f64,
    /// 3D 预报场：u, v, θ, qq（ps·q），各 NL*nxy
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub th: Vec<f64>,
    pub qq: Vec<f64>,
    /// 2D 预报场：地表气压 Pa
    pub ps: Vec<f64>,
    /// 地表气压的 EMA（降水/云诊断依赖它，不存会突变一下）
    pub p_ema: Vec<f64>,
    pub c_ema: Vec<f64>,
    /// 陆面状态
    pub sfc: Vec<SfcState>,
    /// **深层水温** K（立方球海洋格；陆格的值不读）。
    ///
    /// 只有两层海洋（`climate::ocean`）用它。长度 = 立方球格数 6N²。
    /// 空向量（旧存档 / 非气候内核）时读档侧按 `T_DEEP_INIT` 补。
    pub ocean_deep_t: Vec<f64>,
    /// 气候月统计：逐月气温/降水累加器（nxy*12）
    pub clim_mon_t: Vec<f32>,
    pub clim_mon_p: Vec<f32>,
    /// 气候统计已填满的月份位掩码（12 位）
    pub clim_filled: u16,
    /// 柯本气候区代码（nxy），0 = 尚未分类
    pub clim_zone: Vec<u8>,
    /// 当前模式月 0..11
    pub clim_cur: usize,
}

/// MC `get_state` 的返回样本。
/// M1（barotropic）内核只有动力学场，温湿字段用气候学近似填充并在字段上注明；
/// M4 湿内核接入后替换为真值。
#[derive(Debug, Serialize, Clone, Copy)]
pub struct StateSample {
    /// 地面气温 K（M1：纬度+海拔气候学）
    pub t_k: f64,
    /// 地面气压 hPa（M1：US76 依海拔）
    pub p_hpa: f64,
    /// 相对湿度 0–1（M1：常数占位）
    pub rh: f64,
    /// 地面风 u 分量 m/s（动力学真值）
    pub wind_u: f64,
    /// 地面风 v 分量 m/s（动力学真值）
    pub wind_v: f64,
    /// 降水率 mm/日（M1：0 占位）
    pub precip_mm_day: f64,
    /// 云量 0–1（M1：0 占位）
    pub cloud: f64,
}

/// MC `get_profile` 的单层样本（垂直廓线，喂给航空学 DimensionPhysics）。
#[derive(Debug, Serialize, Clone)]
pub struct ProfileLevel {
    /// 海拔 m
    pub alt_m: f64,
    /// 气温 K
    pub t_k: f64,
    /// 气压 hPa
    pub p_hpa: f64,
    /// 密度 kg/m³
    pub rho: f64,
    /// 纬向风 m/s
    pub wind_u: f64,
    /// 经向风 m/s
    pub wind_v: f64,
    /// 该层是否在大气中（低于地形表面时 false）
    pub valid: bool,
}

/// 内核诊断摘要（侧栏五行读数的数据源）。
#[derive(Debug, Clone, Copy, Default)]
pub struct Diag {
    pub time_days: f64,
    pub dt_s: f64,
    pub steps_per_day: f64,
    /// 地面风速峰值 m/s
    pub umax: f64,
    /// 相对涡度范围 s⁻¹
    pub zeta_min: f64,
    pub zeta_max: f64,
    /// 位涡范围 m⁻¹s⁻¹
    pub pv_min: f64,
    pub pv_max: f64,
    /// 气柱厚度最小值 m
    pub depth_min: f64,
    /// 非有限值计数
    pub nan: usize,
}

/// 可插拔动力内核接口。前端渲染、IPC 服务都只认这个 trait。
pub trait DynCore: Send {
    fn name(&self) -> &'static str;

    // ---- 网格几何 ----
    fn nx(&self) -> usize;
    fn ny(&self) -> usize;
    fn lat_max(&self) -> f64;
    fn lat_row(&self, j: usize) -> f64;
    fn lon_col(&self, i: usize) -> f64;
    /// 经度（度）→ 连续格点 x 坐标
    fn fi_of_lon(&self, lon: f64) -> f64;
    /// 纬度（度）→ 连续格点 y 坐标
    fn fj_of_lat(&self, lat: f64) -> f64;

    // ---- 时间推进 ----
    fn step(&mut self);
    fn time_days(&self) -> f64;
    fn dt_s(&self) -> f64;
    fn steps_per_day(&self) -> f64;
    fn diag(&self) -> Diag;

    // ---- 地形耦合（玩家改造的唯一入口） ----
    /// 设置模式网格地形目标（显示层聚合结果）；内核按限幅纪律缓变逼近。
    fn set_topo_target(&mut self, target: &[f32]);
    /// 用给定地形重置大气（初始地转平衡）。
    fn reset_with_topo(&mut self, mean: &[f32]);
    /// IPC / MC 侧地形事件：叠加一个高度增量到目标。
    fn add_topo_delta(&mut self, cell: usize, dh_m: f32);
    /// 尚未注入完的地形差（最大绝对值）。
    fn terrain_pending_max(&self) -> f64;

    // ---- 参数 ----
    fn set_gwd_gain(&mut self, v: f64);

    // ---- 存档（地图存档用；不支持的内核返回 None / 忽略） ----
    /// 导出内核状态。不支持存档的内核返回 `None`。
    fn export_state(&self) -> Option<CoreState> {
        None
    }
    /// 恢复内核状态（尺寸不符时返回 Err 说明原因）。
    fn import_state(&mut self, _s: &CoreState) -> Result<(), String> {
        Err("该内核不支持状态存取".into())
    }

    // ---- 渲染场 ----
    fn wind_u(&self) -> &[f64];
    fn wind_v(&self) -> &[f64];
    /// 相对涡度 s⁻¹
    fn vort(&self) -> &[f64];
    /// 位涡 m⁻¹s⁻¹
    fn pv(&self) -> &[f64];
    /// 气柱厚度 m
    fn depth(&self) -> &[f64];
    /// 当前地形（注入后）
    fn topo(&self) -> &[f64];

    // ---- 采样（渲染 / IPC 共用） ----
    /// (纬度, 经度) → 模式格点一维索引（超出网格返回 None）
    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize>;
    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64);
    fn vort_at(&self, lat: f64, lon: f64) -> f64;
    fn sample_state(&self, lat: f64, lon: f64) -> StateSample;
    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel>;

    // ---- 气候扩展（M4 湿内核 Climate 实现；M1–M3 沿用默认值，前端据 has_climate 隐藏相关图层）----
    // 所有场为 nx*ny 的行主序数组，行 0 在北（与 wind_u 等一致）。
    fn has_climate(&self) -> bool {
        false
    }
    /// 太阳年周期信息。
    fn season(&self) -> Option<SeasonInfo> {
        None
    }
    /// 海平面气压 hPa
    fn slp_hpa(&self) -> Option<&[f64]> {
        None
    }
    /// 2 m 气温 °C
    fn t2m_c(&self) -> Option<&[f64]> {
        None
    }
    /// 降水率 mm/日（近一模式日滑动平均，雨雪合计的水当量）
    fn precip_mm_day(&self) -> Option<&[f64]> {
        None
    }
    /// 总云量 0–1
    fn cloud_total(&self) -> Option<&[f64]> {
        None
    }
    /// [低云, 中云, 高云] 云量 0–1（低 σ>0.7，中 0.4–0.7，高 <0.4）
    fn cloud_low_mid_high(&self) -> Option<[&[f64]; 3]> {
        None
    }
    /// 积雪 / 海冰覆盖 0–1
    fn snow_ice_cover(&self) -> Option<&[f64]> {
        None
    }
    /// 陆地掩膜 0/1（1 = 陆地）
    fn land_mask(&self) -> Option<&[f64]> {
        None
    }
    /// 锋面识别用的标量场（行主序 nx*ny）。
    ///
    /// 为什么不用地表 T2m：地表温度被海陆热力差异主导，热锋参数的零线会变成
    /// 一圈圈围着海岸和山地的**闭合环**。2026-11-15 实测（真实 M4、200 步）：
    /// 用地表场时 4 条线里 3 条闭合、最长 225 格；改用近地面层位温后
    /// 闭合环为 0，锋带全部是开放曲线。详见 `overlay::build_fronts` 的说明。
    fn front_scalar(&self) -> Option<&[f64]> {
        None
    }
    /// 柯本气候区代码，每格一个 u8：0 = 无（海洋或统计未满一年）；1..=koppen::COUNT 见 `crate::koppen`。
    fn climate_zone(&self) -> Option<&[u8]> {
        None
    }
    /// 气候统计进度 0–1。1 表示已累计满一个模式年，climate_zone 才有意义。
    fn climate_progress(&self) -> f64 {
        0.0
    }
    /// 前端每次地形聚合变化（初始化、笔刷改造后）都要调用：陆地占比 0–1 与海拔标准差 m（均为模式网格 nx*ny）。
    fn set_surface_stats(&mut self, _land_frac: &[f32], _topo_std: &[f32]) {}
}

/// 太阳年周期信息（日平均辐射，无日变化）。
#[derive(Debug, Clone, Copy, Default)]
pub struct SeasonInfo {
    /// 年内日序，0 = 北半球春分，范围 [0, year_len)
    pub day_of_year: f64,
    /// 一年的模式日数
    pub year_len: f64,
    /// 太阳直射点纬度（度）
    pub declination_deg: f64,
    /// 黄赤交角（度）
    pub tilt_deg: f64,
    /// 太阳直射点经度（度，−180..180）。用于画太阳位置与晨昏线。
    pub sun_lon_deg: f64,
}

/// 双线性采样（周期经向、钳制纬向）。
pub fn bilinear(f: &[f64], nx: usize, ny: usize, fi: f64, fj: f64) -> f64 {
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
