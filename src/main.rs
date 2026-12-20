//! WX-OPS —— 气象动力学沙盘前端。
//!
//! 交互（沿用旧版前端）：
//!   * 滚轮 —— 以光标为中心缩放
//!   * 左键按住 —— 抬升地形   右键按住 —— 降低地形
//!   * 中键拖动 / Shift+左键 —— 平移
//! 地形改动经显示层聚合 → 内核限幅注入，可直接观察急流/涡旋响应。

// 双击 exe 时不要弹出一个空的黑控制台窗口。
//
// Cargo 默认把 bin 链接成 CONSOLE 子系统（PE 头 Subsystem=3），双击会挂一个
// 命令行窗口 —— 用户报告的"启动时跳出来一个空命令行"。GUI 子系统（=2）不带窗口。
// 代价：release 下 stdout/stderr 不再可见，所以诊断输出改成写日志文件（见 main 里的 panic 钩子）。
// `windows` 条件是为了在非 Windows 目标上不触发"未知属性"警告。
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use eframe::egui::{
    self, Align2, Color32, FontId, PointerButton, Pos2, Rect, Sense, TextureHandle, TextureOptions,
};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use weather_sim::ipc::{self, CoreRef, IpcLog};
use weather_sim::climview;
use weather_sim::koppen;
use weather_sim::mapsave;
use weather_sim::model::barotropic::Barotropic;
use weather_sim::model::mock_climate::MockClimate;
use weather_sim::model::shallow::ShallowSi;
use weather_sim::model::{Diag, DynCore, SeasonInfo};
use weather_sim::overlay::{LabelKind, MapLabel, OverlayOpts};
use weather_sim::protocol::DEFAULT_PORT;
use weather_sim::render::{Camera, Layer, Particles};
use weather_sim::scene::{epoch_of, is_static, render_scene, SceneCache, SceneOpts};
use weather_sim::terrain::{Terrain, LAT_MAX};
use weather_sim::theme;

/// 离屏 UI 截图（无 GPU）。见 `ui_snapshot.rs` 顶部说明。
#[cfg(test)]
#[path = "ui_snapshot.rs"]
mod ui_snapshot;

/// 立方球每面格数（总格数 6·CN²）。48 → 13824 格，最短棱距 147 km。
const CN: usize = 48;
const NX: usize = 192;
const NY: usize = 96;
const TX: usize = 768;
const TY: usize = 384;
const MAX_TEX_W: usize = 1024;
const MAX_TEX_H: usize = 576;

/// 内核选择器的条目。接入真内核 `Climate` 时：加一个枚举值，在 ALL / label / build 各加一行；
/// 界面其余部分只认 `DynCore::has_climate()`，不认具体内核。
///
/// ⚠ 2026-11-15：M1 位涡平流 / M2 半隐式浅水已从 UI 摘掉（用户要求）。
///   代码与测试仍保留（`Barotropic` / `ShallowSi` 是气候内核的底座与回归基线），
///   只是不再出现在选择器里。`MockClimate` 仍作为界面调试项保留。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CoreKind {
    /// 当前唯一的正式内核：湿气候（季节/海陆/云降水），立方球 N=48。
    Climate,
    /// 同上，但立方球每面 N=96（4× 格数）。为解析黑潮/湾流那种约 100 km 的
    /// 西边界流而加——N=48 的最短棱距 147 km 根本画不出 100 km 急流。
    /// 代价：单步约 4×、步长减半 → 每模式日约 8× 慢（并行后实测约 4×）。
    ClimateN96,
    /// 界面调试用的假气候内核（包一个 M2 浅水，场是合成的，物理上不成立）
    MockClimate,
}

impl CoreKind {
    /// 选择器里的正式条目（M4 N=48 与 N=96 两档分辨率）。
    const ALL: [CoreKind; 2] = [CoreKind::Climate, CoreKind::ClimateN96];

    /// 调试条目（单独一段，靠 `is_debug` 区分）。
    const DEBUG: [CoreKind; 1] = [CoreKind::MockClimate];

    fn label(&self) -> &'static str {
        match self {
            CoreKind::Climate => "M4 湿气候（N=48）",
            CoreKind::ClimateN96 => "M4 湿气候 高分辨率（N=96 · 西边界流）",
            CoreKind::MockClimate => "MOCK-CLIMATE（界面调试）",
        }
    }

    fn is_debug(&self) -> bool {
        matches!(self, CoreKind::MockClimate)
    }

    /// 该内核有没有气候场（季节 /  Köppen / 等值线）。UI 用它决定显示哪些区块。
    ///
    /// 与 `DynCore::has_climate()` 一致，但**不用加锁**——`self.climate` 就从这里推。
    fn has_climate(self) -> bool {
        matches!(self, CoreKind::Climate | CoreKind::ClimateN96 | CoreKind::MockClimate)
    }

    /// 内核自报的名字（与 `DynCore::name()` 同源，用于侧栏缓存）。
    ///
    /// 这些字符串在各自实现的 `name()` 里是常量；这里再写一份是为了**不加锁**就能
    /// 显示内核名（UI 线程禁止阻塞等内核锁，见 `core_name_cache` 的注释）。
    /// ⚠ 改内核名字时两处都要改；`core_name_matches_impl` 测试会核对。
    fn build_name(&self) -> String {
        match self {
            // ⚠ 必须与 `Climate`（src/climate/dyncore.rs 的 `name()`）逐字一致。
            //   N=48 与 N=96 都构造 `Climate`，所以名字相同（分辨率体现在 HUD 的 GRID 行）。
            //   曾错写成内层 PRIM-D3 的名字；`core_name_matches_impl` 测试会核对全部内核。
            CoreKind::Climate | CoreKind::ClimateN96 => {
                "CLIMATE-M4（湿原始方程 + 辐射/海陆/云降水，σ 12 层）"
            }
            CoreKind::MockClimate => "MOCK-CLIMATE / 界面调试（合成气候场，非物理）",
        }
        .to_string()
    }

    /// 该内核的立方球每面格数（HUD 显示与存档指纹用）。
    fn cube_n(self) -> usize {
        match self {
            CoreKind::ClimateN96 => 96,
            _ => CN,
        }
    }

    fn build(&self, seed: u64) -> Box<dyn DynCore> {
        let s = seed ^ 0xA11CE;
        match self {
            CoreKind::Climate | CoreKind::ClimateN96 => {
                // 立方球每面 n×n（共 6·n² 格），输出网格仍是 NX×NY 供渲染/IPC。
                Box::new(weather_sim::climate::Climate::new(self.cube_n(), NX, NY, LAT_MAX, s))
            }
            CoreKind::MockClimate => {
                Box::new(MockClimate::new(Box::new(ShallowSi::new(NX, NY, LAT_MAX, s))))
            }
        }
    }
}

/// 静态合成缓存的键：相机（lon/lat/ppd 的位模式）、纹理尺寸、场景开关、气候场批次、内核代、地形版本。
type StaticKey = (u64, u64, u64, usize, usize, SceneOpts, i64, u32, u32);

struct App {
    terrain: Terrain,
    core: CoreRef,
    core_kind: CoreKind,
    cam: Camera,
    layer: Layer,
    running: bool,
    brush_deg: f64,
    brush_m: f32,
    show_wind: bool,
    show_cloud: bool,
    show_grid: bool,
    gwd: f64,
    particles: Particles,
    tex: Option<TextureHandle>,
    buf: Vec<u8>,
    tw: usize,
    th: usize,
    seed: u64,
    status: String,
    dirty: bool,
    font_label: String,
    diag: Diag,

    // ---- 气候界面 ----
    /// 当前内核是否带气候场（每帧从内核读，决定气候图层 / 叠加层是否显示）
    climate: bool,
    overlay: OverlayOpts,
    cloud_overlay: bool,
    scene_cache: SceneCache,
    /// 最近一次渲染产出的文字标注（纹理像素坐标）
    labels: Vec<MapLabel>,
    /// 等值线折线（世界坐标）：每帧用当前相机投影到屏幕，交给 egui 矢量绘制。
    ///
    /// ⚠ 为什么不放进纹理：纹理是 1024×576、显示要放大 ~1.3 倍，细线必糊。
    ///   矢量路径在屏幕空间画，线宽恒为物理像素，任何缩放下都锐利。
    vec_lines: Vec<weather_sim::overlay::StyledLine>,
    /// 标注锚点（世界坐标），同样每帧投影。
    vec_anchors: Vec<weather_sim::overlay::LabelAnchor>,
    /// 气候区图例的 (进度, 已出现分区掩码)。用 try_core 读不到锁时沿用旧值。
    legend_cache: (f64, u32),
    /// 待注入地形最大值（try_core 拿不到锁时沿用）
    pending_cache: f64,
    /// 交给仿真线程的地形聚合缓冲区。
    ///
    /// ⚠ 2026-11-15 bug：原来 `SimThread::spawn` 里写的是
    ///   `Arc::new(Mutex::new(terrain.mean.clone()))` —— 一个**一次性拷贝**。
    ///   笔刷改了 `terrain.mean`，仿真线程手里那份副本永远不变，
    ///   于是 `topo_target` 永不更新、"待注入地形"恒为 0（用户报告"数字一直不变"）。
    ///   现在把 Arc 存到 App 上，地形一变就写进去。
    terrain_mean: Arc<Mutex<Vec<f32>>>,
    /// 季节信息缓存（同上）
    season_cache: Option<SeasonInfo>,
    /// 内核名缓存。内核只在切换时变，没必要每帧加锁取。
    ///
    /// ⚠ 2026-11-15 白屏根因：这里原来是每帧 `with_core(|c| c.name())`（阻塞 lock）。
    ///   调试构建内核一步要 ~0.5 s，仿真线程一步接一步地持锁，而 std 的 `Mutex`
    ///   **不保证公平**，UI 线程可能连续输给仿真线程 —— 实测单帧卡 10.1 s（`c-name` 计时点）。
    ///   规格：UI 线程**任何**路径都不许阻塞等内核锁，只能 try_lock / 读缓存。
    core_name_cache: String,
    /// 静态场景（底图 + 云）的合成缓存；等值线不再计入，见 `vec_lines`。
    static_buf: Vec<u8>,
    static_key: Option<StaticKey>,

    // ---- IPC ----
    ipc_on: bool,
    ipc_port: u16,
    ipc_stop: Option<Arc<AtomicBool>>,
    ipc_handle: Option<JoinHandle<()>>,
    ipc_log: Arc<Mutex<IpcLog>>,

    // ---- 仿真线程 ----
    /// 目标模拟速度（动力步 / 秒）。仿真在独立线程里连续推进，UI 线程不再被它阻塞。
    ///
    /// ⚠ 历史教训：原先 `run_frame` 里同步跑 `steps_per_frame` 步。192×96 气候内核
    ///   一步约 74 ms（12 层 × 6 场 × 稀疏模板），默认 6 步 = 444 ms/帧 → **2 fps**，
    ///   实测见 `examples/ui_bench`。这不是渲染慢（动态图层只占 13 ms），是仿真串在
    ///   UI 线程里。现在仿真独占一个线程，UI 以 ~8 fps 刷新画面、60 fps 响应交互。
    sim: Option<SimThread>,
    /// 上次把纹理交给 GPU 时的相机：拖动/缩放期间用它对当前纹理做透视变换预览，
    /// 等手停下来再重新渲染（否则每帧重合成要 600–700 ms）。
    tex_cam: Option<Camera>,
    tex_time: f64,
    /// 最近一次实际渲染耗时的滑动值（ms），显示在状态栏，用来判断是否该降分辨率。
    render_ms: f32,
    last_render_at: Option<std::time::Instant>,
    /// 上次看到的仿真步计数（用于判断画面是否该刷新）
    sim_step_seen: u64,
    /// 上一帧地图是否处于"正在拖动"。拖拽期间禁止重合成纹理（见 run_frame）。
    dragging_map: bool,
    /// 地形改动后，陆地掩膜 / 海拔标准差还没交给内核（等下次持锁时补应用）。
    ///
    /// ⚠ 笔刷拖动时**不能**用阻塞 `with_core(set_surface_stats)`：仿真线程一步占锁
    ///   约 300 ms，UI 每帧都死等 → 一拖地形就"未响应"。改成先 try_lock，
    ///   拿不到就置位，由渲染路径（已经持锁、也在让路旗保护下）补应用。
    stats_pending: bool,
    /// 底部读数缓存：主文本 / 附加上下文 / 是否已有值。
    ///
    /// 用途：指针仍在图上、但这一帧 `try_core` 没拿到内核锁时沿用旧文本，
    /// 否则会整块文字闪（2026-11-15 用户报告）。
    /// ⚠ 指针**离开**地图时读数必须消失（用户明确要求），所以绘制条件里要判 `hover_pos`。
    readout_main: String,
    readout_extra: Option<String>,
    readout_seen: bool,
    /// 上一帧的光标世界坐标（经度, 纬度）。
    ///
    /// ⚠ "左下角那行字不刷新"的根因：读数原来在 CentralPanel 里用 `try_core` 现读，
    ///   但同一帧 `update_texture` 举旗抢到锁、合成完**立刻撤旗**，仿真线程随即
    ///   抢回锁跑满一整步（300 ms），于是紧接着的 `try_core` 几乎必然失败 →
    ///   读数永远停在第一次成功时的值。现在改为：CentralPanel 只记坐标，
    ///   真正取样由 `sample_readout()` 在**下一帧开头**举旗拿锁做（几微秒），
    ///   既不受纹理合成时机影响，也不会卡住 UI。
    readout_at: Option<(f64, f64)>,
    /// 上一次存档 / 读档的结果，显示在侧栏（"✓ 已保存" / "✗ 打不开"）。
    save_msg: Option<String>,
    /// 快进剩余步数（从快照抄过来，供侧栏显示进度）。
    fast_left: u64,
}

/// 仿真线程句柄：连续推进内核，并把诊断量发布成轻量快照。
///
/// ⚠ 为什么要有 `snapshot`：内核锁在一步动力期间被持有 74–115 ms。UI 若直接
///   `core.lock()` 读诊断，就会每帧卡这么久（实测最差 114.7 ms）。
///   `Diag` 只有 9 个标量，仿真线程每步结束后顺手拷一份，UI 读它的锁几乎零成本，
///   于是稳态下 UI 完全不碰内核锁。
struct SimThread {
    running: Arc<AtomicBool>,
    speed: Arc<std::sync::atomic::AtomicU32>,
    stop: Arc<AtomicBool>,
    snapshot: Arc<Mutex<SimSnapshot>>,
    /// 快进剩余步数（UI 递增，仿真线程消费）
    fast: Arc<std::sync::atomic::AtomicU64>,
    /// UI 请求让路：为 true 时仿真线程在两步之间不抢内核锁。
    ///
    /// ⚠ 这是"地图完全不动"的根因修复。仿真线程一步约 300 ms，步间只让 4 ms，
    ///   而 `std::sync::Mutex` 不保证公平 —— UI 的 `try_lock` 命中概率约 1%，
    ///   于是第一张纹理**永远生不出来**（`tex` 一直是 `None`），屏幕上连底图
    ///   都没有，缩放自然也不刷新。举旗 + 等待把"碰运气"变成"必然"。
    ui_wants: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

/// 仿真线程发布给 UI 的快照。
#[derive(Clone, Copy, Default)]
struct SimSnapshot {
    diag: Diag,
    climate: bool,
    /// 太阳位置（直射纬度 + 直射经度）。晨昏线每帧要用，必须随步走。
    ///
    /// ⚠ 不能让 UI 每帧 `try_core(|c| c.season())` 现读：仿真持锁跑一步约 300 ms，
    ///   UI 抢不到锁就会沿用旧值 —— 晨昏线跟着卡顿，正是用户报的"一卡一卡"。
    ///   仿真线程在锁内顺手拷一份（SeasonInfo 是 Copy，代价可忽略）。
    season: Option<SeasonInfo>,
    /// 已推进的动力步数（UI 用它判断"画面该不该刷新"）
    step_count: u64,
    /// 快进还剩多少步（0 = 没在快进）
    fast_left: u64,
}

impl SimThread {
    /// 起一个后台线程：按 `speed` 步/秒推进内核。
    ///
    /// 每步单独加锁，所以 IPC 客户端最坏只等一步；UI 干脆不碰内核锁，只读快照。
    fn spawn(core: CoreRef, terrain_mean: Arc<Mutex<Vec<f32>>>) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let speed = Arc::new(std::sync::atomic::AtomicU32::new(6));
        let stop = Arc::new(AtomicBool::new(false));
        let snapshot = Arc::new(Mutex::new(SimSnapshot::default()));
        // 快进剩余步数：UI 线程只递增，仿真线程消费（不再阻塞界面）
        let fast = Arc::new(std::sync::atomic::AtomicU64::new(0));
        // UI 让路旗（见 `SimThread::ui_wants` 的说明）
        let ui_wants = Arc::new(AtomicBool::new(false));
        let (r, s, st, snap, fa) =
            (running.clone(), speed.clone(), stop.clone(), snapshot.clone(), fast.clone());
        let uw = ui_wants.clone();
        let handle = std::thread::Builder::new()
            .name("sim".into())
            .spawn(move || {
                let mut backlog = 0.0f64;
                let mut last = std::time::Instant::now();
                let mut steps = 0u64;
                loop {
                    if st.load(Ordering::Relaxed) {
                        break;
                    }
                    // UI 要纹理：让路。**在任何加锁之前**检查并空转等待，
                    // 保证 UI 的 try_lock 一定能命中（否则一步 300 ms 的仿真会
                    // 以 ~99% 概率赢下这把不公平的锁，纹理永远生不出来）。
                    while uw.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(2));
                        if st.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    let now = std::time::Instant::now();
                    let dt = now.duration_since(last).as_secs_f64().min(0.25);
                    last = now;
                    // 积压上限 2 步：窗口被拖动/挂起后不要疯狂追帧
                    backlog = (backlog + s.load(Ordering::Relaxed) as f64 * dt).min(2.0);
                    // 快进：跳过"暂停"检查，也不受每秒步数限制，能跑多快跑多快。
                    // 但**每次只跑一步就释放锁**，让 UI 的 try_lock 有机会命中。
                    let fast_left = fa.load(Ordering::Relaxed);
                    if fast_left > 0 {
                        fa.fetch_sub(1, Ordering::Relaxed);
                        let Ok(mut g) = core.lock() else { continue };
                        {
                            let c: &mut dyn DynCore = &mut **g;
                            if let Ok(m) = terrain_mean.lock() {
                                c.set_topo_target(&m);
                            }
                            c.step();
                            steps += 1;
                            let d = c.diag();
                            let cl = c.has_climate();
                            if let Ok(mut sn) = snap.lock() {
                                sn.diag = d;
                                sn.climate = cl;
                                sn.season = c.season();
                                sn.step_count = steps;
                                sn.fast_left = fast_left - 1;
                            }
                        }
                        continue;
                    }
                    if !r.load(Ordering::Relaxed) {
                        backlog = 0.0;
                        std::thread::sleep(Duration::from_millis(20));
                        continue;
                    }
                    if backlog < 1.0 {
                        std::thread::sleep(Duration::from_millis(4));
                        continue;
                    }
                    backlog -= 1.0;
                    let Ok(mut g) = core.lock() else { continue };
                    {
                        let c: &mut dyn DynCore = &mut **g;
                        if let Ok(m) = terrain_mean.lock() {
                            c.set_topo_target(&m);
                        }
                        c.step();
                        steps += 1;
                        // 快照在锁内拷（Diag 是 Copy，代价可忽略），保证与场自洽
                        let d = c.diag();
                        let cl = c.has_climate();
                        if let Ok(mut sn) = snap.lock() {
                            sn.diag = d;
                            sn.climate = cl;
                            sn.season = c.season();
                            sn.step_count = steps;
                        }
                    }
                }
            })
            .ok();
        Self {
            running,
            speed,
            stop,
            snapshot,
            fast,
            ui_wants,
            handle: Some(handle.unwrap_or_else(|| std::thread::spawn(|| {}))),
        }
    }

    /// 申请快进 n 步（由仿真线程消费，不阻塞调用方）。
    fn request_fast(&self, n: u64) {
        self.fast.fetch_add(n, Ordering::Relaxed);
    }

    fn set_running(&self, on: bool) {
        self.running.store(on, Ordering::Relaxed);
    }
    fn set_speed(&self, v: u32) {
        self.speed.store(v, Ordering::Relaxed);
    }
    fn speed(&self) -> u32 {
        self.speed.load(Ordering::Relaxed)
    }
    fn read(&self) -> SimSnapshot {
        self.snapshot.lock().map(|s| *s).unwrap_or_default()
    }
}

impl Drop for SimThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl App {
    fn new(seed: u64, font_label: String) -> Self {
        let mut terrain = Terrain::new(TX, TY, NX, NY);
        terrain.generate(seed);
        // 启动即 M4 湿气候（用户要求默认用正式内核，M1/M2 已从选择器摘掉）
        let core_kind = CoreKind::Climate;
        let core: CoreRef = Arc::new(Mutex::new(core_kind.build(seed)));
        let core_name_cache = core_kind.build_name();
        let mean = terrain.mean.clone();
        core.lock().unwrap().reset_with_topo(&mean);
        let (lf, mn, mx) = terrain.stats();
        let terrain_mean = Arc::new(Mutex::new(terrain.mean.clone()));
        let mut app = Self {
            terrain,
            core,
            core_kind,
            cam: Camera::fit(MAX_TEX_W, MAX_TEX_H),
            layer: Layer::Terrain,
            running: true,
            brush_deg: 6.0,
            brush_m: 25.0,
            show_wind: true,
            show_cloud: true,
            show_grid: false,
            gwd: 1.0,
            particles: Particles::new(2600),
            tex: None,
            buf: Vec::new(),
            tw: 0,
            th: 0,
            seed,
            status: format!("陆地 {:.0}%   海拔 {:.0} ~ {:.0} m", lf * 100.0, mn, mx),
            dirty: true,
            font_label,
            diag: Diag::default(),
            climate: false,
            overlay: OverlayOpts::default(),
            cloud_overlay: false,
            scene_cache: SceneCache::new(),
            labels: Vec::new(),
            vec_lines: Vec::new(),
            vec_anchors: Vec::new(),
            legend_cache: (0.0, 0),
            terrain_mean,
            pending_cache: 0.0,
            season_cache: None,
            core_name_cache,
            static_buf: Vec::new(),
            static_key: None,
            ipc_on: false,
            ipc_port: DEFAULT_PORT,
            ipc_stop: None,
            ipc_handle: None,
            ipc_log: Arc::new(Mutex::new(IpcLog::new())),
            sim: None,
            tex_cam: None,
            tex_time: 0.0,
            render_ms: 0.0,
            last_render_at: None,
            sim_step_seen: 0,
            dragging_map: false,
            stats_pending: false,
            readout_main: String::new(),
            readout_extra: None,
            readout_seen: false,
            readout_at: None,
            save_msg: None,
            fast_left: 0,
        };
        app.sim = Some(SimThread::spawn(app.core.clone(), app.terrain_mean.clone()));
        app.push_log("WX-OPS 就绪".into());
        app.sync_surface(true);
        app
    }

    /// 地形聚合结果变了（启动、笔刷、新地形）或内核被重置：把陆地占比 / 海拔标准差交给内核，
    /// 并让场景缓存失效。内核不用这两个量时 `set_surface_stats` 是空操作。
    fn sync_surface(&mut self, core_reset: bool) {
        // 把**最新的模式层地形**交给仿真线程（这把锁是 `terrain_mean`，仿真每步只
        // 短暂持有，不会卡）。放在最前面：即使内核锁暂时拿不到，注入链路也已经更新。
        if let Ok(mut m) = self.terrain_mean.lock() {
            m.clear();
            m.extend_from_slice(&self.terrain.mean);
        }
        self.scene_cache.bump_terrain();
        if core_reset {
            self.scene_cache.bump_core();
        }
        self.dirty = true;
        // 内核侧统计：非阻塞。拿得到就立刻应用，拿不到就挂起由渲染帧补。
        self.try_apply_stats();
    }

    /// 笔刷期间调用：只抬"地形已变"的状态，**绝不阻塞等内核锁**。
    ///
    /// ⚠ 这是"一改地形就未响应"的修复。原来笔刷每帧走 `sync_surface` →
    ///   阻塞 `with_core(set_surface_stats)`；仿真一步占锁 ~300 ms，拖动时 UI
    ///   每帧死等，整窗口卡死。现在只推送地形（`terrain_mean` 锁很轻），
    ///   掩膜统计交由 `try_apply_stats` 在能拿锁时补。
    fn sync_surface_brush(&mut self) {
        if let Ok(mut m) = self.terrain_mean.lock() {
            m.clear();
            m.extend_from_slice(&self.terrain.mean);
        }
        self.scene_cache.bump_terrain();
        self.dirty = true;
        self.try_apply_stats();
    }

    /// 尝试把陆地掩膜 / 海拔标准差交给内核；拿不到锁就挂起。
    ///
    /// `stats_pending` 一旦置位，会在 `update_texture` 持锁时（那里本来就在让路旗
    /// 保护下确定性拿到了锁）被消化掉，所以挂起的统计不会丢、也不会拖到很久。
    fn try_apply_stats(&mut self) {
        let Ok(mut g) = self.core.try_lock() else {
            self.stats_pending = true;
            return;
        };
        g.set_surface_stats(&self.terrain.land_frac, &self.terrain.std);
        self.stats_pending = false;
    }

    fn with_core<R>(&self, f: impl FnOnce(&mut dyn DynCore) -> R) -> R {
        let mut g = self.core.lock().unwrap();
        f(&mut **g)
    }

    /// 举/撤"UI 要内核锁"旗。仿真线程看到旗后在两步之间停住，把锁留给 UI。
    ///
    /// ⚠ 只在需要重合成本时举旗，拿到锁后**立刻**撤（见 `update_texture`）：
    ///   旗子挂着时仿真完全停止推进，长时间挂着会让"地图冻结"。
    fn set_ui_wants(&self, on: bool) {
        if let Some(s) = &self.sim {
            s.ui_wants.store(on, Ordering::SeqCst);
        }
    }

    /// 只读访问内核；仿真线程正持锁时返回 `None`，**不阻塞**。
    ///
    /// 用途：渲染、悬停读数这些"这一帧没有也能过"的路径。仿真线程一步可能持有
    /// 内核锁 70–115 ms，若 UI 死等，拖动就会被卡成 10 fps 以下（已实测）。
    /// 用 `try_lock` 拿不到就跳过这一帧，下一帧再来 —— 画面会迟一帧，但交互不掉帧。
    fn try_core<R>(&self, f: impl FnOnce(&dyn DynCore) -> R) -> Option<R> {
        let g = self.core.try_lock().ok()?;
        Some(f(&**g))
    }

    fn push_log(&self, s: String) {
        if let Ok(mut l) = self.ipc_log.lock() {
            l.push(s);
        }
    }

    /// 切换动力内核，保留当前地形与参数。调用方已把 `self.core_kind` 改成新值（单选框直接改的），
    /// 所以这里不能再用 "kind == self.core_kind 就返回" 判重：那样永远提前返回，内核根本没换。
    /// 内核对象原地替换（Arc 不变），IPC 线程持有的是同一个 Arc，切换后仍指向活内核。
    fn switch_core(&mut self, kind: CoreKind) {
        self.core_kind = kind;
        let fresh = kind.build(self.seed);
        // 换内核必须拿写锁（阻塞是唯一选择）。为免等太久，先让仿真线程停一拍：
        // std 的 Mutex 不公平，仿真线程一步接一步地抢锁能把这里饿十几秒（已实测）。
        if let Some(sim) = &self.sim {
            sim.set_running(false);
        }
        std::thread::sleep(Duration::from_millis(8));
        *self.core.lock().unwrap() = fresh;
        let mean = self.terrain.mean.clone();
        let gwd = self.gwd;
        self.with_core(|c| {
            c.reset_with_topo(&mean);
            c.set_gwd_gain(gwd);
        });
        if let Some(sim) = &self.sim {
            sim.set_running(self.running);
        }
        self.sync_surface(true);
        // 名字缓存随内核一起换（否则侧栏一直显示旧内核名）
        self.core_name_cache = kind.build_name();
        self.push_log(format!("内核切换 → {}", kind.label()));
    }

    fn rebuild_world(&mut self, seed: u64) {
        self.seed = seed;
        self.terrain.generate(seed);
        let mean = self.terrain.mean.clone();
        self.with_core(|c| c.reset_with_topo(&mean));
        self.sync_surface(true);
        let (lf, mn, mx) = self.terrain.stats();
        self.status = format!("陆地 {:.0}%   海拔 {:.0} ~ {:.0} m", lf * 100.0, mn, mx);
    }

    /// 存档路径：**exe 同目录**下的 `./saves/map.wxmap`。
    ///
    /// 用 `current_exe()` 而不是当前工作目录：双击 exe 时 cwd 可能是别处
    /// （甚至 C:\Windows\System32），存档就会散落到意料之外的地方。
    fn save_path() -> std::path::PathBuf {
        let dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        dir.join("saves").join("map.wxmap")
    }

    /// 当前叠加开关打包成一个位掩码，随存档一起存（读回来界面状态一致）。
    fn overlay_mask(&self) -> u32 {
        let o = &self.overlay;
        (o.elev as u32)
            | (o.isobar as u32) << 1
            | (o.isohyet as u32) << 2
            | (o.isotherm as u32) << 3
            | (o.graticule as u32) << 4
            | (o.parallels as u32) << 5
            | (o.subsolar as u32) << 6
            | (o.front as u32) << 7
            | (o.terminator as u32) << 8
    }

    fn apply_overlay_mask(&mut self, m: u32) {
        let b = |k: u32| m >> k & 1 != 0;
        self.overlay.elev = b(0);
        self.overlay.isobar = b(1);
        self.overlay.isohyet = b(2);
        self.overlay.isotherm = b(3);
        self.overlay.graticule = b(4);
        self.overlay.parallels = b(5);
        self.overlay.subsolar = b(6);
        self.overlay.front = b(7);
        self.overlay.terminator = b(8);
    }

    fn save_map(&mut self) {
        let mut s = mapsave::MapSave::capture(
            &self.terrain,
            self.seed,
            (self.cam.lon, self.cam.lat, self.cam.ppd),
            (self.brush_deg, self.brush_m),
            self.gwd,
            self.layer.to_u8(),
            (self.show_wind, self.show_cloud, self.show_grid, self.cloud_overlay),
            self.overlay_mask(),
        );
        // 抓内核状态（模式时间 / 预报场 / 陆面 / 气候统计）。
        //
        // ⚠ 必须**确定性地拿到锁**：`try_core` 在仿真线程正跑一步时会返回 None，
        //   那样就会静默写一份"只有地形"的存档 —— 用户以为大气也存了，
        //   重启才发现要重算一整天（实测踩过：显示"大气 0 KB"）。
        //   这里先让仿真线程停一拍再取，取完立刻恢复。
        let was_running = self.running;
        if let Some(sim) = &self.sim {
            sim.set_running(false);
        }
        std::thread::sleep(Duration::from_millis(8));
        s.core = self.with_core(|c| c.export_state());
        if let Some(sim) = &self.sim {
            sim.set_running(was_running);
        }
        let got_core = s.core.is_some();
        let path = Self::save_path();
        self.save_msg = Some(match mapsave::save(&path, &s) {
            Ok(()) => {
                let core_kb = s
                    .core
                    .as_ref()
                    .map(|c| {
                        // 3D 场（4 个）+ 2D 场（3 个）+ 陆面 + 气候统计，单位 f64
                        let n3 = c.u.len() * 4;
                        let n2 = (c.ps.len() * 3
                            + c.sfc.len() * 5
                            + c.clim_mon_t.len()
                            + c.clim_mon_p.len())
                            * 8;
                        (n3 * 8 + n2) / 1024
                    })
                    .unwrap_or(0);
                let core_part = if got_core {
                    format!("大气 {core_kb} KB，模式日 {:.2}", self.diag.time_days)
                } else {
                    "⚠ 大气未保存（当前内核不支持状态存取）".to_string()
                };
                format!(
                    "✓ 已保存 {}（地形 {kb} KB + {core_part}）",
                    path.display(),
                    kb = s.elev.len() * 4 / 1024,
                )
            }
            Err(e) => format!("✗ 保存失败：{e}"),
        });
        if let Some(m) = &self.save_msg {
            self.push_log(m.clone());
        }
    }

    fn load_map(&mut self) {
        let path = Self::save_path();
        let s = match mapsave::load(&path) {
            Ok(s) => s,
            Err(e) => {
                self.save_msg = Some(format!("✗ 读取失败：{e}"));
                if let Some(m) = &self.save_msg {
                    self.push_log(m.clone());
                }
                return;
            }
        };
        // 尺寸必须与当前程序一致，否则地形/模式网格对不上
        if s.w != self.terrain.w || s.h != self.terrain.h {
            self.save_msg = Some(format!(
                "✗ 尺寸不符（存档 {}×{}，当前 {}×{}）",
                s.w, s.h, self.terrain.w, self.terrain.h
            ));
            return;
        }
        self.terrain = s.into_terrain();
        self.seed = s.seed;
        self.cam.lon = s.cam_lon;
        self.cam.lat = s.cam_lat;
        self.cam.ppd = s.cam_ppd;
        self.brush_deg = s.brush_deg;
        self.brush_m = s.brush_m;
        self.gwd = s.gwd;
        self.layer = Layer::from_u8(s.layer);
        self.show_wind = s.show_wind;
        self.show_cloud = s.show_cloud;
        self.show_grid = s.show_grid;
        self.cloud_overlay = s.cloud_overlay;
        self.apply_overlay_mask(s.overlay_mask);
        // 地形换了 → 先重挂地形与聚合（这会给内核一份"冷启动"的初始场）
        let mean = self.terrain.mean.clone();
        let gwd = self.gwd;
        self.with_core(|c| {
            c.reset_with_topo(&mean);
            c.set_gwd_gain(gwd);
        });
        self.sync_surface(true);
        // 再把存档里的大气状态盖回去（模式时间 / 预报场 / 陆面 / 气候统计）。
        // ⚠ 必须在地形重挂**之后**：reset_with_topo 会重算初始场，顺序反了就白恢复。
        let mut core_note = String::from("大气：未包含");
        if let Some(st) = &s.core {
            // 仿真线程可能正在跑：先停下，避免它立刻用旧场覆盖
            if let Some(sim) = &self.sim {
                sim.set_running(false);
            }
            std::thread::sleep(Duration::from_millis(8));
            match self.with_core(|c| c.import_state(st)) {
                Ok(()) => {
                    core_note = format!("大气：模式日 {:.2}", st.t_days);
                }
                Err(e) => {
                    core_note = format!("大气恢复失败（{e}）");
                }
            }
            if let Some(sim) = &self.sim {
                sim.set_running(self.running);
            }
        }
        // 让画面立刻反映新状态
        self.scene_cache.bump_core();
        self.dirty = true;
        let (lf, mn, mx) = self.terrain.stats();
        self.status = format!("陆地 {:.0}%   海拔 {:.0} ~ {:.0} m", lf * 100.0, mn, mx);
        self.save_msg = Some(format!("✓ 已读取 {}（{core_note}）", path.display()));
        self.push_log(self.save_msg.clone().unwrap_or_default());
    }

    fn reset_atmo(&mut self) {
        let mean = self.terrain.mean.clone();
        self.with_core(|c| c.reset_with_topo(&mean));
        self.sync_surface(true);
    }

    /// 快进：**交给仿真线程**加速跑，UI 立刻返回。
    ///
    /// ⚠ 2026-11-15：原来这里是 `with_core(|c| for _ in 0..n { c.step() })` ——
    ///   在 UI 线程同步跑 5760 步（10 模式日 × 576）。M4 一步约 70 ms，
    ///   合计约 7 分钟，窗口全程无响应（实测 Responding=False，CPU 拉满）。
    ///   现在改成把"还需要跑多少步"记在 `fast_steps` 上，由仿真线程消费，
    ///   界面上显示剩余量，随时可以继续操作。
    fn fast_forward(&mut self, days: f64) {
        let n = (days * self.with_core(|c| c.steps_per_day())).max(0.0) as u64;
        if n == 0 {
            return;
        }
        match &self.sim {
            Some(sim) => {
                sim.request_fast(n);
                self.status = format!("快进中：{n} 步（后台执行）");
                self.push_log(format!("快进 {days} 模式日（{n} 步，后台执行）"));
            }
            None => {
                self.status = "仿真线程未就绪，无法快进".into();
            }
        }
    }

    fn edit(&mut self, lon: f64, lat: f64, sign: f32) {
        if lat.abs() > LAT_MAX {
            return;
        }
        if self.terrain.apply_brush(lon, lat, self.brush_deg, sign * self.brush_m) > 0 {
            // 笔刷路径必须非阻塞：拖动时每帧都会走到这里，阻塞等内核锁 = 未响应。
            self.sync_surface_brush();
        }
    }

    fn ipc_toggle(&mut self) {
        if self.ipc_on {
            if let Some(flag) = &self.ipc_stop {
                flag.store(true, Ordering::Relaxed);
            }
            if let Some(h) = self.ipc_handle.take() {
                let _ = h.join();
            }
            self.ipc_stop = None;
            self.ipc_on = false;
        } else {
            match TcpListener::bind(("127.0.0.1", self.ipc_port)) {
                Ok(l) => {
                    let stop = Arc::new(AtomicBool::new(false));
                    let handle = ipc::spawn(l, self.core.clone(), stop.clone(), self.ipc_log.clone());
                    self.ipc_stop = Some(stop);
                    self.ipc_handle = Some(handle);
                    self.ipc_on = true;
                }
                Err(e) => self.push_log(format!("监听失败: {e}")),
            }
        }
    }

    /// 底部光标读数取样：举旗 → 拿锁 → 几微秒之内读完 → 立刻撤旗。
    ///
    /// 为什么单独一步而不是塞进 `update_texture`：
    ///   * `update_texture` 只在"需要重合成"时才跑（静止、缓存命中时压根不调用），
    ///     而读数随内核每步都在变，必须每帧都更新；
    ///   * 这里只持锁做 3 次双线性采样（微秒级），对仿真推进的打扰可忽略，
    ///     也不会像 `lock()` 那样把 UI 卡住。
    ///
    /// 拿不到锁就这一帧跳过（沿用旧文本），下一帧再试。
    fn sample_readout(&mut self) {
        let Some((lon, lat)) = self.readout_at else {
            return;
        };
        // 举旗：让仿真线程在两步之间停住，给 try_lock 创造确定命中的窗口。
        self.set_ui_wants(true);
        let g = match self.core.try_lock() {
            Ok(g) => g,
            Err(_) => return, // 旗子保持到下一帧（见 update_texture 的说明）
        };
        let core: &dyn DynCore = &**g;
        let (uu, vv) = core.wind_at(lat, lon);
        let zz = core.vort_at(lat, lon);
        let extra = climview::hover_text(core, lat, lon);
        let e = self.terrain.sample(lon, lat);
        self.readout_main = format!(
            "{:>7.1}° {:>7.1}°   海拔 {:>6.0} m   风 {:>5.1} m/s (u{:+.1} v{:+.1})   涡度 {:+.1}e-5   缩放 {:.1}×",
            lon,
            lat,
            e,
            (uu * uu + vv * vv).sqrt(),
            uu,
            vv,
            zz * 1e5,
            self.cam.ppd / Camera::fit(self.tw, self.th).ppd
        );
        self.readout_extra = extra;
        self.readout_seen = true;
        self.set_ui_wants(false); // 读完了，放仿真继续跑
    }

    /// 把当前场景合成到 `self.buf` 并上传纹理。返回 false 表示**没拿到内核锁**（跳过本帧）。
    ///
    /// ⚠ 这里用 `try_lock` 而不是 `lock`：仿真线程跑一步要持锁 70–115 ms，
    ///   UI 若死等，拖动就会一格一格地卡（实测"拖拽不跟手"的主因之一）。
    ///   拿不到锁就跳过这次重绘，画面沿用上一帧（或上面的几何预览），
    ///   下一帧（120 ms 后）再试。丢一帧几乎没有代价，卡一次却很明显。
    fn update_texture(&mut self, ctx: &egui::Context) -> bool {
        let (tw, th) = (self.tw, self.th);
        if self.buf.len() != tw * th * 4 {
            self.buf = vec![0u8; tw * th * 4];
        }
        let opts = SceneOpts {
            layer: self.layer,
            show_grid: self.show_grid,
            cloud_proxy: self.show_cloud,
            cloud_overlay: self.cloud_overlay,
            overlay: self.overlay,
        };
        let cam = self.cam;
        // 合成纹理要拿到内核锁。仿真线程一步约 300 ms、步间只让几毫秒，
        // `std::sync::Mutex` 又不保证公平 —— 纯 `try_lock` 命中率只有约 1%，
        // 于是首帧之后画面基本不再更新（用户实测："看到了，但不刷新"）。
        //
        // 解法：UI 举"我要锁"旗 → 仿真线程在**两步之间**停在旗上不再推进 →
        // 下一帧 `try_lock` 必定成功。旗子跨帧保持，直到真正拿到锁才撤。
        //
        // ⚠ 绝不阻塞 `lock()`：`no_ui_blocking_tests::frame_completes_while_core_lock_is_held`
        //   要求 UI 在有人死抱锁时也照常返回（实测单帧卡 10 s 的历史故障）。
        self.set_ui_wants(true);
        let mut g = match self.core.try_lock() {
            Ok(g) => {
                // 拿到了：撤旗，让仿真线程在我们放开锁后立刻继续推进。
                self.set_ui_wants(false);
                g
            }
            Err(_) => {
                // 这一步还没跑完：旗子保持，仿真线程跑完当前步后会停在旗上，
                // 下一帧（120 ms 后）再来就必成。
                return false;
            }
        };
        // 笔刷期间挂起的陆地掩膜统计，在此刻（已确定性持锁）补应用。
        if self.stats_pending {
            g.set_surface_stats(&self.terrain.land_frac, &self.terrain.std);
            self.stats_pending = false;
        }
        // 底部光标读数在本帧更早的 `sample_readout()` 里已经取过（那里只持锁几微秒）。
        {
            let core: &dyn DynCore = &**g;
            if is_static(core, &opts) {
                // 气候底图 / 云 / 等值线只随相机、开关和气候场批次变化：命中缓存就只拷贝，
                // 避免每帧重做。未命中（拖动 / 缩放相机时每帧都会）实测 1280×576 下：
                // 单个气候底图 35–110 ms，叠加线全开 + 云约 390 ms，所以拖动时帧率不高
                let key: StaticKey = (
                    cam.lon.to_bits(),
                    cam.lat.to_bits(),
                    cam.ppd.to_bits(),
                    tw,
                    th,
                    opts,
                    epoch_of(core),
                    self.scene_cache.core_gen,
                    self.scene_cache.terrain_rev,
                );
                if self.static_key != Some(key) || self.static_buf.len() != self.buf.len() {
                    self.static_buf.resize(self.buf.len(), 0);
                    let out = render_scene(
                        &mut self.static_buf,
                        tw,
                        th,
                        &cam,
                        &self.terrain,
                        core,
                        &opts,
                        &mut self.scene_cache,
                    );
                    self.labels = out.labels;
                    self.vec_lines = out.lines;
                    self.vec_anchors = out.anchors;
                    self.static_key = Some(key);
                }
                self.buf.copy_from_slice(&self.static_buf);
            } else {
                self.static_key = None;
                let out = render_scene(
                    &mut self.buf,
                    tw,
                    th,
                    &cam,
                    &self.terrain,
                    core,
                    &opts,
                    &mut self.scene_cache,
                );
                self.labels = out.labels;
                self.vec_lines = out.lines;
                self.vec_anchors = out.anchors;
            }
            if self.show_wind {
                self.particles.draw(&mut self.buf, tw, th, &cam, core);
            }
        }
        let img = egui::ColorImage::from_rgba_unmultiplied([tw, th], &self.buf);
        match &mut self.tex {
            Some(t) => t.set(img, TextureOptions::LINEAR),
            None => {
                self.tex = Some(ctx.load_texture("map", img, TextureOptions::LINEAR));
            }
        }
        true
    }

    // ---------------- 侧栏 ----------------
    fn side_panel(&mut self, ui: &mut egui::Ui) {
        // 侧栏分段计时，配合 WX_FRAME_LOG（见 run_frame 里的 mark!）。
        // 只在某一段超过 30 ms 时打印 —— 正常侧栏每段都在 5 ms 以内，不该刷屏。
        let mut t_last = std::time::Instant::now();
        macro_rules! sp_mark {
            ($name:expr) => {
                if std::env::var_os("WX_FRAME_LOG").is_some() {
                    let now = std::time::Instant::now();
                    let ms = now.duration_since(t_last).as_secs_f32() * 1000.0;
                    if ms > 30.0 {
                        eprintln!("  [side] {:<12} {ms:>7.1} ms", $name);
                    }
                    t_last = now;
                }
            };
        }
        sp_mark!("enter");

        // 图层 / 叠加开关变化后纹理必须重画（暂停时也要）；原先 layer 切换只靠"模拟在跑"碰巧刷新
        let before = (
            self.layer,
            self.overlay,
            self.cloud_overlay,
            self.show_wind,
            self.show_cloud,
            self.show_grid,
        );
        egui::ScrollArea::vertical()
            .id_salt("ctrl_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // ---- 头部（文档原则 2：标签贴边，主标题左侧对齐）----
                ui.horizontal(|ui| {
                    // 信号黄小方块 + 主标题：视觉锚点
                    let (r, _) = ui.allocate_exact_size(egui::vec2(4.0, 18.0), Sense::hover());
                    ui.painter().rect_filled(r, 0.0, theme::SIGNAL);
                    ui.label(
                        egui::RichText::new("WX-OPS")
                            .size(19.0)
                            .strong()
                            .color(theme::TXT),
                    );
                    ui.label(
                        egui::RichText::new("v0.2")
                            .monospace()
                            .size(10.0)
                            .color(theme::TXT_FAINT),
                    );
                });
                theme::micro(ui, "weather dynamics sandbox");
                theme::hazard_bar(ui);

                if self.font_label == "无可用字体" {
                    ui.colored_label(theme::BAD, "未找到 CJK 字体 —— 中文会显示为空白");
                }
                ui.label(
                    egui::RichText::new(&self.status)
                        .monospace()
                        .size(10.0)
                        .color(theme::TXT_FAINT),
                );
                // 显示实际加载的字体来源。用户问过"exe 旁边明明没有 fonts 文件夹，
                // 中文怎么还能显示" —— 因为 `setup_fonts` 会回退到系统字体
                // （Windows 下是 C:\Windows\Fonts\simhei.ttf 等）。写在这里就不用猜。
                ui.label(
                    egui::RichText::new(format!("字体 {}", self.font_label))
                        .monospace()
                        .size(9.5)
                        .color(theme::TXT_FAINT),
                );

                // ---- 时间 ----
                sp_mark!("time");
                theme::section(ui, "时间", "TIME");
                let d = self.diag;
                theme::data_row(
                    ui,
                    "模式日",
                    &format!("{:>8.2}", d.time_days),
                    theme::AMBER,
                );
                theme::data_row(
                    ui,
                    "风速峰值",
                    &format!("{:>6.1} m/s", d.umax),
                    if d.umax > 90.0 { theme::BAD } else { theme::AMBER },
                );
                theme::data_row(
                    ui,
                    "待注入地形",
                    &format!(
                        "{:>6.0} m",
                        // try_core：读不到锁就显示上一次的值，别把侧栏卡住
                        match self.try_core(|c| c.terrain_pending_max()) {
                            Some(v) => {
                                self.pending_cache = v;
                                v
                            }
                            None => self.pending_cache,
                        }
                    ),
                    theme::TXT_DIM,
                );

                // ---- 季节（仅气候内核） ----
                if self.climate {
                sp_mark!("season");
                    theme::section(ui, "季节", "SEASON");
                    if let Some(s) = self.try_core(|c| c.season()).flatten() {
                        self.season_cache = Some(s);
                    }
                    if let Some(s) = self.season_cache {
                        theme::data_row(
                            ui,
                            "年内日序 / 年长",
                            &format!("{:>5.1} / {:.0}", s.day_of_year, s.year_len),
                            theme::AMBER,
                        );
                        theme::data_row(
                            ui,
                            "太阳直射纬度",
                            &format!(
                                "{:>5.1}°{}",
                                s.declination_deg.abs(),
                                if s.declination_deg >= 0.0 { "N" } else { "S" }
                            ),
                            theme::AMBER,
                        );
                        let (name, detail) = climview::season_name(s.day_of_year, s.year_len);
                        theme::data_row(ui, "北半球季节", &name, theme::ACCENT);
                        // 太阳直射经度 + 对应的世界时（直射经线是当地正午 12:00）
                        let sun_lon = s.sun_lon_deg;
                        // UTC：直射经度 = 180−360·frac(day)，故 frac(day) = (180−λs)/360
                        let utc_h = ((180.0 - sun_lon) / 360.0).rem_euclid(1.0) * 24.0;
                        theme::data_row(
                            ui,
                            "太阳直射经度",
                            &format!("{sun_lon:>+6.1}°   UT {utc_h:>4.1}h"),
                            theme::AMBER,
                        );
                        ui.label(egui::RichText::new(detail).size(10.5).color(theme::TXT_DIM));
                        orbit_bar(ui, &s);
                    }
                }

                // ---- 诊断 ----
                sp_mark!("diag");
                theme::section(ui, "诊断", "DIAGNOSTICS");
                theme::data_row(
                    ui,
                    "涡度 1e-4",
                    &format!("{:+.2} ~ {:+.2}", d.zeta_min * 1e4, d.zeta_max * 1e4),
                    theme::TXT,
                );
                theme::data_row(
                    ui,
                    "位涡 1e-8",
                    &format!("{:+.2}~{:+.2}", d.pv_min * 1e8, d.pv_max * 1e8),
                    theme::TXT,
                );
                theme::data_row(
                    ui,
                    "最小气柱",
                    &format!("{:>6.0} m", d.depth_min),
                    if d.depth_min <= 601.0 { theme::BAD } else { theme::TXT },
                );
                if d.nan > 0 {
                    ui.colored_label(theme::BAD, format!("⚠ 非有限值计数 {}", d.nan));
                } else {
                    ui.label(
                        egui::RichText::new("数值有限（无 NaN）")
                            .size(10.5)
                            .color(theme::TXT_DIM),
                    );
                }

                // ---- 控制 ----
                sp_mark!("control");
                theme::section(ui, "控制", "CONTROL");
                // 运行/暂停用胶囊（文档 shape 语义：胶囊 = 短状态切换），
                // 让"当前状态"用信号黄，一眼能扫到。
                ui.horizontal(|ui| {
                    if theme::pill(ui, if self.running { "■ 暂停" } else { "▶ 运行" }, self.running) {
                        self.running = !self.running;
                    }
                    if theme::pill(ui, "单步 ×20", false) {
                        let mean = self.terrain.mean.clone();
                        // 单步按钮要拿内核锁（仿真线程会短暂让路）
                        self.with_core(|c| {
                            c.set_topo_target(&mean);
                            for _ in 0..20 {
                                c.step();
                            }
                        });
                        self.dirty = true;
                    }
                });
                // 仿真速度：步/秒。
                //
                // ⚠ 2026-11-14：上限从 200 降到 20。用户报告"一拉就崩"——
                //   不是滑杆的 bug，而是把速度设到远超单核能力时（192×96 气候内核
                //   一步约 74 ms ≈ 13.5 步/s），仿真线程要么疯狂追帧、要么因为每步都
                //   抢内核锁把 UI 拖死，看起来就是"未响应"。
                //   所以上限设成"本机实测能跑满的量级"：20 步/秒 ≈ 2× 实时速度。
                //   需要更快请换更便宜的内核（M1/M2），或者降分辨率。
                let mut spd = self.sim.as_ref().map(|s| s.speed()).unwrap_or(6) as f64;
                if theme::slider(ui, "仿真速度 步/秒", &mut spd, 1.0..=20.0, |v| {
                    format!("{v:.0}")
                }) {
                    if let Some(s) = &self.sim {
                        s.set_speed(spd.round() as u32);
                    }
                }
                let realtime = self.diag.steps_per_day.max(1.0) / spd;
                theme::micro(ui, &format!(
                    "≈ {:.1}s real / model day{}",
                    realtime,
                    if self.render_ms > 200.0 { "  · render slow" } else { "" }
                ));
                // 快进：交给仿真线程跑，界面不阻塞。跑的时候显示剩余步数。
                let fast_left = self.fast_left;
                if fast_left > 0 {
                    ui.label(
                        egui::RichText::new(format!("⏩ 快进中… 剩余 {fast_left} 步（可继续操作）"))
                            .monospace()
                            .size(10.5)
                            .color(theme::SIGNAL),
                    );
                } else if theme::pill(ui, "⏩ 快进 10 模式日", false) {
                    self.fast_forward(10.0);
                }

                // ---- 图层 ----
                sp_mark!("layers");
                theme::section(ui, "显示", "LAYERS");
                // 图层列表用滑动指示器：选中底"滑过去"，而不是在这一项消失、在那项出现
                // （规范"选中指示的滑动"，200ms）。
                {
                    // 先占位，行画完后回填 —— 指示器才能压在文字之下（否则黄底糊字）
                    let slot = theme::indicator_slot(ui);
                    let mut rects: Vec<Rect> = Vec::new();
                    let mut sel = None;
                    for (i, l) in Layer::ALL.iter().copied().enumerate() {
                        let is = self.layer == l;
                        if is {
                            sel = Some(i);
                        }
                        let (r, clicked) = theme::radio_row(ui, l.name(), is);
                        rects.push(r);
                        if clicked {
                            self.layer = l;
                        }
                    }
                    theme::set_indicator(ui, slot, egui::Id::new("layer_ind"), &rects, sel);
                }
                if self.climate {
                    theme::micro(ui, "climate layers");
                    let slot = theme::indicator_slot(ui);
                    let mut rects: Vec<Rect> = Vec::new();
                    let mut sel = None;
                    for (i, l) in Layer::CLIMATE.iter().copied().enumerate() {
                        let is = self.layer == l;
                        if is {
                            sel = Some(i);
                        }
                        let (r, clicked) = theme::radio_row(ui, l.name(), is);
                        rects.push(r);
                        if clicked {
                            self.layer = l;
                        }
                    }
                    theme::set_indicator(ui, slot, egui::Id::new("clim_ind"), &rects, sel);
                }
                theme::checkbox(ui, &mut self.show_wind, "风场流线");
                if self.climate {
                    theme::checkbox(ui, &mut self.cloud_overlay, "叠加云层（真云）");
                } else {
                    theme::checkbox(ui, &mut self.show_cloud, "云层（涡度代理）");
                }
                theme::checkbox(ui, &mut self.show_grid, "模式网格");

                if self.climate {
                sp_mark!("overlays");
                    theme::section(ui, "叠加", "OVERLAYS");
                    theme::checkbox(ui, &mut self.overlay.elev, "等高线（显示层地形）");
                    if self.overlay.elev {
                        step_picker(ui, "间隔 m", &mut self.overlay.elev_step, &[250.0, 500.0, 1000.0]);
                    }
                    theme::checkbox(ui, &mut self.overlay.isobar, "等压线（含气压标注 / H L）");
                    if self.overlay.isobar {
                        step_picker(ui, "间隔 hPa", &mut self.overlay.isobar_step, &[2.0, 4.0, 8.0]);
                    }
                    theme::checkbox(ui, &mut self.overlay.isohyet, "等降水量线（1/2/5/10/20 mm）");
                    theme::checkbox(ui, &mut self.overlay.isotherm, "等温线（每 5°C）");
                    theme::checkbox(ui, &mut self.overlay.front, "锋面（冷锋蓝 / 暖锋红）");
                    theme::checkbox(ui, &mut self.overlay.graticule, "经纬网");
                    theme::checkbox(ui, &mut self.overlay.parallels, "赤道 / 回归线 / 极圈");
                    theme::checkbox(ui, &mut self.overlay.subsolar, "太阳直射纬度线");
                    theme::checkbox(ui, &mut self.overlay.terminator, "晨昏线（昼夜分界）");
                }

                // ---- 笔刷 ----
                sp_mark!("brush");
                theme::section(ui, "笔刷", "BRUSH");
                theme::slider(ui, "半径 (°)", &mut self.brush_deg, 0.3..=30.0, |v| {
                    format!("{v:.1}")
                });
                let mut bm = self.brush_m as f64;
                if theme::slider(ui, "强度 (m/帧)", &mut bm, 2.0..=200.0, |v| format!("{v:.0}")) {
                    self.brush_m = bm as f32;
                }
                ui.label(
                    egui::RichText::new("左键抬升 / 右键降低 / 中键平移 / 滚轮缩放")
                        .size(10.5)
                        .color(theme::TXT_DIM),
                );
                ui.horizontal(|ui| {
                    if theme::button(ui, "新地形", false) {
                        let s = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        self.rebuild_world(s);
                    }
                    if theme::button(ui, "重置大气", false) {
                        self.reset_atmo();
                    }
                });

                // ---- 存档 ----
                theme::section(ui, "地图存档", "SAVE / LOAD");
                ui.horizontal(|ui| {
                    if theme::button(ui, "保存", false) {
                        self.save_map();
                    }
                    if theme::button(ui, "读取", false) {
                        self.load_map();
                    }
                });
                theme::micro(ui, "saves/map.wxmap  ·  地形 + 相机 + 参数");
                if let Some(msg) = &self.save_msg {
                    ui.label(
                        egui::RichText::new(msg)
                            .monospace()
                            .size(10.0)
                            .color(if msg.starts_with("✗") {
                                theme::BAD
                            } else {
                                theme::OK
                            }),
                    );
                }

                // ---- 内核 ----
                sp_mark!("core");
                theme::section(ui, "内核", "CORE");
                // 正式条目 = CoreKind::ALL（目前只有 M4），调试条目 = CoreKind::DEBUG。
                // 不能直接改 self.core_kind：switch_core 要拿"旧值"判断，改了就切不动。
                // 两组（正式 / 调试）共用一个滑动指示器，所以 rect 收集到同一个表里。
                {
                    let mut pick = None;
                    let slot = theme::indicator_slot(ui);
                    let mut rects: Vec<Rect> = Vec::new();
                    let mut sel = None;
                    for k in CoreKind::ALL.iter().copied() {
                        let is = self.core_kind == k;
                        if is {
                            sel = Some(rects.len());
                        }
                        let (r, clicked) = theme::radio_row(ui, k.label(), is);
                        rects.push(r);
                        if clicked && !is {
                            pick = Some(k);
                        }
                    }
                    theme::micro(ui, "debug");
                    for k in CoreKind::DEBUG.iter().copied() {
                        let is = self.core_kind == k;
                        if is {
                            sel = Some(rects.len());
                        }
                        let (r, clicked) = theme::radio_row(ui, k.label(), is);

                        rects.push(r);
                        if clicked && !is {
                            pick = Some(k);
                        }
                    }
                    theme::set_indicator(ui, slot, egui::Id::new("core_ind"), &rects, sel);
                    if let Some(k) = pick {
                        self.switch_core(k);
                    }
                }
                sp_mark!("core-radios");
                // 内核名只随 switch_core 变化，缓存着用；拿不到锁也不卡帧。
                if self.core_name_cache.is_empty() {
                    if let Some(n) = self.try_core(|c| c.name().to_string()) {
                        self.core_name_cache = n;
                    }
                }
                let name = self.core_name_cache.clone();
                sp_mark!("core-name");
                ui.label(
                    egui::RichText::new(name)
                        .monospace()
                        .size(10.5)
                        .color(theme::TXT_DIM),
                );
                let d = self.diag;
                let cn = self.core_kind.cube_n();
                ui.label(
                    egui::RichText::new(format!(
                        "立方球 N={cn}（{} 格）  dt {:.0}s   {:.0} 步/模式日",
                        cn * cn * 6,
                        d.dt_s,
                        d.steps_per_day
                    ))
                    .monospace()
                    .size(10.5)
                    .color(theme::TXT_DIM),
                );
                if theme::slider(ui, "地形拖曳增益", &mut self.gwd, 0.0..=4.0, |v| {
                    format!("{v:.2}")
                }) {
                    let v = self.gwd;
                    self.with_core(|c| c.set_gwd_gain(v));
                }
                theme::micro(ui, "higher = stronger pv drag of ridges on the jet");

                // ---- IPC ----
                sp_mark!("ipc");

                theme::section(ui, "链路", "IPC LINK");
                ui.horizontal(|ui| {
                    theme::dot(ui, if self.ipc_on { theme::OK } else { theme::BAD });
                    ui.label(
                        egui::RichText::new(format!("127.0.0.1:{}", self.ipc_port))
                            .monospace()
                            .size(12.0)
                            .color(theme::TXT),
                    );
                    let (txt, danger) = if self.ipc_on {
                        ("断开", true)
                    } else {
                        ("监听", false)
                    };
                    if theme::button(ui, txt, danger) {
                        self.ipc_toggle();
                    }
                });
                let clients = self.ipc_log.lock().map(|l| l.clients).unwrap_or(0);
                ui.label(
                    egui::RichText::new(format!("MC 客户端 {}", clients))
                        .monospace()
                        .size(10.5)
                        .color(theme::TXT_DIM),
                );
                egui::ScrollArea::vertical()
                    .id_salt("ipc_log")
                    .max_height(96.0)
                    .show(ui, |ui| {
                        if let Ok(log) = self.ipc_log.lock() {
                            for line in log.lines.iter().rev() {
                                ui.label(
                                    egui::RichText::new(line)
                                        .monospace()
                                        .size(10.0)
                                        .color(theme::TXT_DIM),
                                );
                            }
                        }
                    });
                ui.add_space(6.0);
                theme::hazard_bar(ui);
            });
        let after = (
            self.layer,
            self.overlay,
            self.cloud_overlay,
            self.show_wind,
            self.show_cloud,
            self.show_grid,
        );
        if before != after {
            self.dirty = true;
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.run_frame(ctx);
    }
}

impl App {
    /// 一帧的全部逻辑。从 `eframe::App::update` 拆出来，是为了无头冒烟测试不必构造 `eframe::Frame`。
    ///
    /// ⚠ 性能结构（2026-11-14 实测，`examples/ui_bench`）：
    ///   192×96 气候内核**一步 74 ms**，而老代码每帧同步跑 `steps_per_frame`(默认 6) 步
    ///   = 444 ms → **2 fps**。动态图层渲染只要 13 ms、粒子 1 ms、纹理打包 1.6 ms，
    ///   也就是说 96% 的帧时间死在"仿真串在 UI 线程里"。
    ///   现在仿真在 `SimThread` 里连续推进（步/秒由侧栏控制），UI 线程只：
    ///     (1) 读诊断量（加锁 < 1 ms）
    ///     (2) 按需重绘纹理（静态图层走缓存；拖动期间用上一帧纹理做预览）
    ///   于是交互始终 60 fps，画面按渲染能力刷新。
    fn run_frame(&mut self, ctx: &egui::Context) {
        // 帧内分段计时（WX_FRAME_LOG=1）：哪一段占掉整帧，看这一行就够。
        //
        // 保留这个开关是有意的：这类"整屏纯白但进程还活着"的问题只能靠分段计时定位
        // （2026-11-15 就是这样找到 `c-name` 那段卡 10.1 s 的）。关掉时开销仅是
        // 几次 env 查询（每次一帧最多十几次），不值得做成编译期开关。
        let t_frame = std::time::Instant::now();
        let mut t_mark = t_frame;
        macro_rules! mark {
            ($name:expr) => {
                if std::env::var_os("WX_FRAME_LOG").is_some() {
                    let now = std::time::Instant::now();
                    let ms = now.duration_since(t_mark).as_secs_f32() * 1000.0;
                    if ms > 50.0 {
                        eprintln!("[frame] {:<14} {ms:>7.1} ms", $name);
                    }
                    t_mark = now;
                }
            };
        }
        if let Some(s) = &self.sim {
            s.set_running(self.running);
        }
        // 读快照（几乎零成本）：**不碰内核锁**，所以稳态下 UI 不会被动力步阻塞。
        let (snap, prev_steps) = match &self.sim {
            Some(s) => (s.read(), self.sim_step_seen),
            None => (SimSnapshot::default(), 0),
        };
        self.diag = snap.diag;
        // 太阳位置从快照拿（每步随动力一起更新）。晨昏线每帧按它现算，
        // 不再走"0.25 模式日一批"的静态叠加缓存 —— 那样一天只更 4 次，整条线跳 90°。
        if snap.season.is_some() {
            self.season_cache = snap.season;
        }
        // 快进进度给侧栏用
        self.fast_left = snap.fast_left;
        // 气候与否由内核种类唯一决定，不看快照——暂停时快照不会更新，
        // 靠快照会出现"暂停后切 M4，侧栏仍显示非气候 UI"（实测）。
        self.climate = self.core_kind.has_climate();
        self.sim_step_seen = snap.step_count;
        if snap.step_count != prev_steps {
            // 内核确实往前走了：画面需要刷新（风场粒子与气候场都位在图里）
            self.dirty = true;
        }
        if prev_steps == 0 && snap.step_count == 0 {
            // ⚠ 这里**绝对不能用 lock()**：启动瞬间仿真线程正持锁跑第一步
            //   （192×96 一步 70–115 ms 且会连续跑），UI 若阻塞等待就卡死，
            //   整帧渲染不出来 —— 实测症状是"窗口一片纯白，侧栏和地图都没有"。
            //   改用 try_lock：拿不到就跳过，下一帧再取（第一次成功后不再走这里）。
            if let Ok(g) = self.core.try_lock() {
                self.diag = g.diag();
            }
        }
        // 切到非气候内核时界面可能还停在气候图层上，退回地形
        if !self.climate && self.layer.is_climate() {
            self.layer = Layer::Terrain;
            self.dirty = true;
        }

        // 底部光标读数：用**上一帧**记下的坐标在帧初取样（举旗拿锁几微秒）。
        // 放在这里而不是 CentralPanel 里，是为了不与纹理合成抢同一把锁 —— 那里
        // 仿真线程刚被放跑、正在跑整步，try_lock 基本必败（读数不刷新的根因）。
        self.sample_readout();

        // 风场粒子在 UI 线程推进：每帧只挪一点点，代价 ~0.3 ms，远小于一次动力步。
        // （仿真线程只负责推进内核，不碰渲染资源。）
        if self.show_wind && self.running {
            let dt_s = self.diag.dt_s * self.diag.steps_per_day.max(1.0) / 86400.0;
            let hours = (1.0 / 30.0) * dt_s * 24.0; // 大致跟上，纯视觉
            // 同样用 try_lock：粒子只是视觉效果，抢不到锁就这一帧不动，
            // 绝不能为了挪几个粒子把整帧卡住（同上，会白屏）。
            if let Ok(g) = self.core.try_lock() {
                self.particles.advect(&**g, hours * 0.5);
            }
        }
        mark!("prelude");

        // ---- 侧栏 ----
        // 宽度从 260 加到 300：原先"BARO-PV / v1（位涡平流 + Arakawa 雅可比 + Roberts 滤波）"
        // 这类等宽长句会被挤成截断，滑杆也被压成一条细线（截图实测）。
        // 允许拖动改宽，默认 300 是"中文 11 px + 数据右对齐"不换行的下限。
        egui::SidePanel::left("ctrl")
            .resizable(true)
            .default_width(300.0)
            .min_width(276.0)
            .max_width(420.0)
            .frame(theme::panel_frame())
            .show(ctx, |ui| self.side_panel(ui));
        mark!("side_panel");

        // ---- 主视图 ----
        egui::CentralPanel::default()
            .frame(theme::base_frame())
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let scale = (MAX_TEX_W as f32 / avail.x.max(1.0))
                    .min(MAX_TEX_H as f32 / avail.y.max(1.0))
                    .min(1.0);
                let tw = ((avail.x * scale) as usize).max(64);
                let th = ((avail.y * scale) as usize).max(64);
                if tw != self.tw || th != self.th {
                    self.tw = tw;
                    self.th = th;
                    self.dirty = true;
                }

                // ---- 何时重新渲染纹理 ----
                //
                // 一次重合成很贵（192×96 + 全叠加最坏 700 ms），所以：
                //   * 拖动 / 缩放相机期间 —— 用上一帧纹理做整幅平移+缩放预览（GPU 只做一次 blit），
                //     手停下 120 ms 后再真正重渲染；
                //   * 图层 / 叠加开关变化、尺寸变化 —— 立即重渲染；
                //   * 只有一个"渲染预算"：两次重渲染至少间隔 200 ms，避免锁死事件循环。
                let cam_changed = self.tex_cam.map(|c| c != self.cam).unwrap_or(true);
                // ⚠ 2026-11-15 修"拖拽卡卡的"：
                //   原来用一个 180 ms 的"渲染预算"，拖拽途中照样会重合成纹理。
                //   一次合成（192×96 + 叠加全开）几十到几百毫秒，正好卡在手在拖的时候，
                //   于是拖动一顿一顿。改成**拖拽期间完全不重合成**：
                //   只用上一帧纹理做几何预览（一次 GPU blit，~0.1 ms），
                //   手松开后自由落体到下面的节流分支，一次性重合成。
                let dragging = self.dragging_map;
                let throttle_ok = self
                    .last_render_at
                    .map(|t| t.elapsed() >= Duration::from_millis(180))
                    .unwrap_or(true);
                let want = self.dirty || self.tex.is_none();
                let cam_still = !cam_changed;
                // 相机静止 → 正常按需渲染；相机在动 → 只在非拖拽（滚轮缩放等）
                // 且冷却期已过时渲染，避免连缩放也卡住。
                let may_render =
                    if dragging { self.tex.is_none() } else { cam_still || throttle_ok };
                if want && may_render {
                    let t0 = std::time::Instant::now();
                    // 拿不到内核锁（仿真正在跑一步）就跳过本帧，不阻塞 UI。
                    // dirty 保持 true，下一帧再试。
                    if self.update_texture(ctx) {
                        self.render_ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.last_render_at = Some(t0);
                        self.tex_cam = Some(self.cam);
                        self.tex_time = self.diag.time_days;
                        self.dirty = false;
                    } else {
                        // 稍后就重试（120 ms 的常规节奏下最多迟一帧）
                        ctx.request_repaint_after(Duration::from_millis(32));
                    }
                }

                let size = egui::vec2(avail.x, avail.y);
                let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());

                if let Some(tex) = &self.tex {
                    // 相机变了但还没重渲染：用旧纹理做几何预览，手一停就换成新纹理。
                    //
                    // ⚠ 2026-11-14 修复"拖拽不跟手"：X 偏移的符号原来是反的。
                    //   旧纹理的中心对应 `tc.lon`，它在**新视野**里的屏幕位置应为
                    //   `(tc.lon − cam.lon) · ppd`（向东为正 = 屏幕向右）。
                    //   原代码写的是 `(cam.lon − tc.lon) · ppd`，正好相反 ——
                    //   于是拖动时画面往反方向跑，跟手变成"反手"。
                    //   Y 方向：屏幕向下 = 纬度减小，用 `(cam.lat − tc.lat)`，原式是对的。
                    if let Some(tc) = self.tex_cam.filter(|tc| *tc != self.cam) {
                        let k = (self.cam.ppd / tc.ppd) as f32;
                        let center = rect.center();
                        // ⚠ 2026-11-15 修复"等值线和地图不同步"：
                        //   预览图是**纹理**按 rect 缩放显示的，`cam.ppd` 的单位是
                        //   **纹理像素/度**，不是屏幕像素/度。位移必须换算成屏幕像素：
                        //     屏幕像素/度 = cam.ppd × (rect.width() / tw)
                        //   原来少了 `rect.width()/tw` 这个因子（约 1.0–1.5），
                        //   于是预览图走的距离和矢量等值线（按世界坐标正确投影）对不上
                        //   —— 手一拖两者就错开，看起来"卡卡的/不同步"。
                        let sx = rect.width() / self.tw.max(1) as f32;
                        let sy = rect.height() / self.th.max(1) as f32;
                        let dx = (tc.lon - self.cam.lon) as f32 * self.cam.ppd as f32 * sx;
                        let dy = (self.cam.lat - tc.lat) as f32 * self.cam.ppd as f32 * sy;
                        let half = rect.size() * 0.5 * k;
                        let c = center + egui::vec2(dx, dy);
                        ui.painter().image(
                            tex.id(),
                            Rect::from_center_size(c, half * 2.0),
                            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        // 拖动期间每帧重发：预览要贴着指针走，不能等 120 ms
                        ctx.request_repaint();
                    } else {
                        ui.painter().image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                }
                if self.climate {
                    // 等值线走**矢量**：世界坐标 → 屏幕坐标，直接交给 egui 画。
                    // 这样线宽恒为屏幕物理像素，不随纹理放大而糊（旧的纹理路线实测
                    // 被放大 1.3 倍，细线有明显的像素感）。
                    let to_screen = {
                        let cam = self.cam;
                        let (tw_, th_) = (self.tw, self.th);
                        move |lon: f64, lat: f64| {
                            let (px, py) = weather_sim::overlay::world_to_px(&cam, tw_, th_, lon, lat);
                            Pos2::new(
                                rect.min.x + px as f32 / tw_ as f32 * rect.width(),
                                rect.min.y + py as f32 / th_ as f32 * rect.height(),
                            )
                        }
                    };
                    if !self.vec_lines.is_empty() {
                        draw_vector_overlay(
                            &ui.painter().with_clip_rect(rect),
                            rect,
                            self.tw,
                            &self.vec_lines,
                            &to_screen,
                        );
                    }
                    // ---- 晨昏线：每帧按快照里的实时太阳位置现算 ----
                    //
                    // ⚠ 必须在这里画、不能塞进 `SceneCache` 的静态叠加：那个缓存
                    //   每 0.25 模式日才换一批。太阳直射经度一天走 360°，按批次
                    //   更新等于每 12 秒整条线猛跳 90° —— 用户报的"一卡一卡"。
                    //   这里代价只有 720 个点的大圆采样（<0.05 ms），每帧都算得起。
                    let mut sun_anchor = None;
                    if self.overlay.terminator {
                        if let Some(s) = self.season_cache {
                            let term =
                                weather_sim::overlay::terminator_lines(s.declination_deg, s.sun_lon_deg);
                            draw_vector_overlay(
                                &ui.painter().with_clip_rect(rect),
                                rect,
                                self.tw,
                                &term,
                                &to_screen,
                            );
                            sun_anchor = Some((s.sun_lon_deg, s.declination_deg));
                        }
                    }
                    // 文字标注同样按世界坐标重新投影（与线严格同步）
                    let anchors = self.vec_anchors.clone();
                    if !anchors.is_empty() || sun_anchor.is_some() {
                        draw_vector_labels(
                            &ui.painter().with_clip_rect(rect),
                            rect,
                            &anchors,
                            sun_anchor,
                            &to_screen,
                        );
                    } else {
                        draw_labels(ui.painter(), rect, &self.labels, self.tw, self.th);
                    }
                    // ⚠ 必须用 try_core：仿真线程持锁跑一步要 70–115 ms，
                    //   这里每帧都要读一次，用阻塞 lock() 会把整帧拖死（实测白屏）。
                    //   拿不到锁就沿用上一次的值（图例只是显示用）。
                    if let Some((progress, present)) = self.try_core(|c| {
                        let mut mask = 0u32;
                        if let Some(z) = c.climate_zone() {
                            for &v in z {
                                // 内核给出 COUNT 以外的值时忽略，免得移位溢出
                                if v > 0 && v <= koppen::COUNT {
                                    mask |= 1u32 << v;
                                }
                            }
                        }
                        (c.climate_progress(), mask)
                    }) {
                        self.legend_cache = (progress, present);
                    }
                    let (progress, present) = self.legend_cache;
                    draw_legend(ui.painter(), rect, self.layer, progress, present);
                }
                // 角标入场：八段线从角的顶点伸长（规范 animate-bracket-in，200ms）
                let br = theme::anim_bool(
                    ui,
                    egui::Id::new("map_brackets"),
                    true,
                    theme::D_FAST,
                    theme::ease_exit,
                );
                theme::corner_brackets_anim(ui.painter(), rect, 18.0, theme::SIGNAL, br);
                // HUD 左上：状态块（截角底 + 状态点 + 数据）。文档"signal 只出现在当前状态"。
                //
                // 动效（按规范）：
                //   · 状态点 RUN↔HOLD 换色 200ms 补间；
                //   · RUN 时点外圈"呼吸"（规范允许的例外：提示点可呼吸，其余不许持续漂浮）；
                //   · DAY 读数**不滚动**——规范说滚动数字用于"进视口一次"的大数值，
                //     而这里是每帧都在变的实时计数，滚动会永远追不上，反而晕。
                let st_a = theme::anim_bool(ui, egui::Id::new("hud_run"), self.running, theme::D_FAST, theme::ease_standard);
                let st_col = theme::mix(theme::NOTICE, theme::OK, st_a);
                let st_txt = if self.running { "RUN" } else { "HOLD" };
                let st_txt_col = theme::mix(theme::NOTICE, theme::OK, st_a);
                let hud = Rect::from_min_size(
                    rect.min + egui::vec2(14.0, 14.0),
                    egui::vec2(214.0, 46.0),
                );
                theme::cut_br(
                    ui.painter(),
                    hud,
                    theme::CUT_MD,
                    Color32::from_rgba_unmultiplied(0x0E, 0x0E, 0x0E, 226),
                    theme::LINE,
                );
                let dot_c = hud.min + egui::vec2(15.0, 15.0);
                ui.painter().circle_filled(dot_c, 3.5, st_col);
                if self.running {
                    // 呼吸环：规范"提示点除外"允许的循环动画，2 s 一程
                    let t = (ui.input(|i| i.time) as f32 * 0.5).fract(); // 0..1，2 s
                    let pulse = 1.0 - (t * 2.0 - 1.0).abs(); // 三角波 0→1→0
                    let r = 4.0 + 4.0 * pulse;
                    ui.painter().circle_stroke(
                        dot_c,
                        r,
                        egui::Stroke::new(1.0_f32, theme::OK.gamma_multiply(0.42 * (1.0 - pulse))),
                    );
                    ui.ctx().request_repaint();
                }
                ui.painter().text(
                    hud.min + egui::vec2(25.0, 15.0),
                    Align2::LEFT_CENTER,
                    st_txt,
                    FontId::monospace(11.0),
                    st_txt_col,
                );
                ui.painter().text(
                    hud.max - egui::vec2(10.0, 31.0),
                    Align2::RIGHT_CENTER,
                    format!("DAY {:.2}", self.diag.time_days),
                    FontId::monospace(15.0),
                    theme::SIGNAL,
                );
                ui.painter().text(
                    hud.min + egui::vec2(10.0, 34.0),
                    Align2::LEFT_CENTER,
                    format!(
                        "立方球 N={}  {:.0}s  {:.0} 步/日",
                        self.core_kind.cube_n(),
                        self.diag.dt_s,
                        self.diag.steps_per_day
                    ),
                    FontId::monospace(9.5),
                    theme::TXT_FAINT,
                );
                ui.painter().text(
                    Pos2::new(rect.max.x - 14.0, rect.min.y + 14.0),
                    Align2::RIGHT_TOP,
                    if self.ipc_on {
                        format!("IPC :{} ●", self.ipc_port)
                    } else {
                        "IPC OFF".to_string()
                    },
                    FontId::monospace(12.0),
                    if self.ipc_on { theme::OK } else { theme::TXT_FAINT },
                );

                // 缩放（以光标为中心）
                if response.hovered() {
                    let s = ui.input(|i| i.raw_scroll_delta.y + i.smooth_scroll_delta.y);
                    if s.abs() > 0.01 {
                        if let Some(p) = response.hover_pos() {
                            let mx = (p.x - rect.min.x) / rect.width() * self.tw as f32;
                            let my = (p.y - rect.min.y) / rect.height() * self.th as f32;
                            let cx = self.tw as f64 * 0.5;
                            let cy = self.th as f64 * 0.5;
                            let lon0 = self.cam.lon_at(mx as f64, cx);
                            let lat0 = self.cam.lat_at(my as f64, cy);
                            let f = 1.15f64.powf(s as f64 / 100.0);
                            let fit_ppd = Camera::fit(self.tw, self.th).ppd;
                            self.cam.ppd =
                                (self.cam.ppd * f).clamp(fit_ppd * 0.9, fit_ppd * 260.0);
                            self.cam.lon = lon0 - (mx as f64 - cx) / self.cam.ppd;
                            self.cam.lat = lat0 + (my as f64 - cy) / self.cam.ppd;
                            self.cam.lat = self.cam.lat.clamp(-LAT_MAX, LAT_MAX);
                            self.cam.lon =
                                ((self.cam.lon + 180.0).rem_euclid(360.0)) - 180.0;
                            self.dirty = true;
                        }
                    }
                }

                // 平移
                let shift = ui.input(|i| i.modifiers.shift);
                let panning = response.dragged_by(PointerButton::Middle)
                    || (shift && response.dragged_by(PointerButton::Primary));
                // 记给下一帧的渲染决策用（本帧的纹理已经在上面决策过了）
                let was_dragging = self.dragging_map;
                self.dragging_map = panning;
                if was_dragging && !panning {
                    // 手刚松开：立刻允许重合成，否则要等 180 ms 冷却
                    self.last_render_at = None;
                    self.dirty = true;
                }
                if panning {
                    let d = response.drag_delta();
                    self.cam.lon -= (d.x as f64) / self.cam.ppd;
                    self.cam.lat += (d.y as f64) / self.cam.ppd;
                    self.cam.lat = self.cam.lat.clamp(-LAT_MAX, LAT_MAX);
                    self.cam.lon = ((self.cam.lon + 180.0).rem_euclid(360.0)) - 180.0;
                    self.dirty = true;
                } else if response.hovered() {
                    // 笔刷
                    let p = ui.input(|i| i.pointer.primary_down());
                    let s = ui.input(|i| i.pointer.secondary_down());
                    if (p || s) && !shift {
                        if let Some(hp) = response.hover_pos() {
                            let mx =
                                (hp.x - rect.min.x) / rect.width() * self.tw as f32;
                            let my =
                                (hp.y - rect.min.y) / rect.height() * self.th as f32;
                            let lon =
                                self.cam.lon_at(mx as f64, self.tw as f64 * 0.5);
                            let lat =
                                self.cam.lat_at(my as f64, self.th as f64 * 0.5);
                            self.edit(lon, lat, if p { 1.0 } else { -1.0 });
                        }
                    }
                }

                // 底部光标读数
                //
                // 语义（用户 2026-11-15 明确要求）：**指针不在图上就消失**。
                // 但要区分"指针真的离开了"和"指针还在图上、只是这一帧没拿到内核锁"：
                //   * 真的离开 —— 立刻不画（这是期望行为）；
                //   * 还在图上 —— 用 `readout_main` 兜底，`try_core` 没拿到锁时沿用旧文本，
                //     否则会整块文字闪。
                let hp = response.hover_pos();
                if let Some(hp) = hp {
                    let mx = (hp.x - rect.min.x) / rect.width() * self.tw as f32;
                    let my = (hp.y - rect.min.y) / rect.height() * self.th as f32;
                    let lon = self.cam.lon_at(mx as f64, self.tw as f64 * 0.5);
                    let lat = self.cam.lat_at(my as f64, self.th as f64 * 0.5);
                    if lat.abs() <= LAT_MAX {
                        // 只记坐标。取样在**下一帧开头**的 `sample_readout()` 里做
                        // （举旗拿锁几微秒）。这里若直接 `try_core`，几乎必然抢不到锁
                        // （仿真线程刚在 update_texture 放锁后抢回去跑整步），
                        // 那行字就会停在旧值 —— 用户报的"左下角那行字不刷新"。
                        self.readout_at = Some((lon, lat));
                    }
                }
                // 只在指针还在图上时画（指针离开 → 立刻消失）
                if hp.is_some() && self.readout_seen {
                    if let Some(txt) = &self.readout_extra {
                        ui.painter().text(
                            Pos2::new(rect.min.x + 12.0, rect.max.y - 34.0),
                            Align2::LEFT_BOTTOM,
                            txt,
                            FontId::monospace(13.0),
                            Color32::from_rgba_premultiplied(255, 200, 120, 235),
                        );
                    }
                    ui.painter().text(
                        Pos2::new(rect.min.x + 12.0, rect.max.y - 12.0),
                        Align2::LEFT_BOTTOM,
                        &self.readout_main,
                        FontId::monospace(13.0),
                        Color32::from_rgba_premultiplied(255, 240, 220, 235),
                    );
                }
            });
        mark!("central");

        // 仿真在独立线程跑；UI 只需周期性刷新读数与画面。
        // 8 fps 的画面刷新对气象场完全够（一天 288 步，本来就看不到"帧"），
        // 而交互（拖动、悬停读数）由 egui 事件驱动，始终保持 60 fps。
        ctx.request_repaint_after(Duration::from_millis(120));
        if std::env::var_os("WX_FRAME_LOG").is_some() {
            let ms = t_frame.elapsed().as_secs_f32() * 1000.0;
            if ms > 60.0 {
                eprintln!("[frame] TOTAL          {ms:>7.1} ms");
            }
        }
    }
}

/// 间隔选择：一排胶囊（文档 shape 语义：胶囊 = 筛选）。
///
/// 动效：选中项 = 同一块信号黄底**滑过去**（规范"选中指示的滑动"，200ms），
/// 而不是在这一项消失、在那项出现。
fn step_picker(ui: &mut egui::Ui, label: &str, value: &mut f64, options: &[f64]) {
    use eframe::egui::Vec2;
    const H: f32 = 16.0;
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(10.5).color(theme::TXT_DIM));

        // 整排胶囊画在一块**连续的画布**上：先量总宽，一次性 allocate，
        // 然后自己按 x 偏移逐个摆放。
        //
        // ⚠ 为什么不再用"每个胶囊各自 allocate + 事后回填选中底"（上一版的写法）：
        //   那版的选中黄块是**单独一个形状**，与胶囊底、文字分三次提交。
        //   只要有一次提交顺序或滚动偏移没对齐，黄块就会被不透明胶囊底盖住，
        //   或者露在错位的地方 —— 实测表现为"平常黑糊一片、滚动时露出黄边"。
        //   改成"一块画布 + 内部按顺序画"之后，层级由代码顺序唯一确定：
        //   选中底 → 胶囊底 → 描边 → 文字，永远不可能错。
        let font = FontId::monospace(10.5);
        let mut widths: Vec<f32> = Vec::with_capacity(options.len());
        for &o in options {
            let g = ui
                .painter()
                .layout_no_wrap(format!("{o}"), font.clone(), theme::TXT);
            widths.push(g.size().x + 12.0);
        }
        let gap = 4.0f32;
        let total: f32 = widths.iter().sum::<f32>() + gap * (options.len().saturating_sub(1)) as f32;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(total, H), Sense::hover());
        let p = ui.painter().with_clip_rect(rect);

        // 1) 先算每项的 rect
        let mut xs = Vec::with_capacity(options.len());
        let mut x = rect.left();
        for w in &widths {
            xs.push(Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(*w, H)));
            x += w + gap;
        }

        // 2) 选中底（滑过去）：画在所有胶囊之下，但因为它先画，所以不会被盖住
        let sel = options.iter().position(|o| (*value - o).abs() < 1e-9);
        if let Some(i) = sel {
            let target = xs[i];
            let key = egui::Id::new(("step_pick", label));
            // ⚠ 滚动时不能动画：`animate_value_with_time` 的起点来自上一次调用的
            //   目标值，而滚动会整体平移目标 rect，于是黄块会在"旧位置"和"新位置"
            //   之间滑 —— 视觉上就是"滚动时露出一截黄边"。这里检测到整排的 y 变了
            //   （或选中项没变但 x 跳变），直接把动画值钉到目标，跳过补间。
            let memo = egui::Id::new(("step_pick_anchor", label));
            let prev: Option<(Option<usize>, f32, f32)> = ui.ctx().data(|d| d.get_temp(memo));
            let cur = (sel, rect.left(), rect.top());
            let jump = match prev {
                Some((p_sel, p_x, p_y)) => {
                    // 滚动：整排平移；布局变化：起点 x 变了但选中项没变
                    (cur.2 - p_y).abs() > 0.5 || (p_sel == cur.0 && (cur.1 - p_x).abs() > 0.5)
                }
                None => true, // 首帧直接定位，不要从左上角滑进来
            };
            ui.ctx().data_mut(|d| d.insert_temp(memo, cur));
            let secs = if jump { 0.0 } else { theme::dur(theme::D_FAST) };
            let g = |name: &str, v: f32| {
                let raw = ui.ctx().animate_value_with_time(key.with(name), v, secs);
                if (raw - v).abs() > 0.5 {
                    ui.ctx().request_repaint();
                }
                raw
            };
            let (sx, sw) = (g("x", target.left()), g("w", target.width()));
            p.rect_filled(
                Rect::from_min_size(Pos2::new(sx, target.top()), Vec2::new(sw, target.height())),
                H * 0.5,
                theme::SIGNAL,
            );
        }

        // 3) 胶囊底 + 描边（未选中的才画底，选中的底由上面的黄块承担）
        for (i, r) in xs.iter().enumerate() {
            let id = egui::Id::new(("step_item", label, i));
            let resp = ui.interact(*r, id, Sense::click());
            let hv = theme::hover_t(ui, id, resp.hovered());
            let is_sel = sel == Some(i);
            if !is_sel {
                p.rect_filled(*r, H * 0.5, theme::mix(theme::BG_SUNK, theme::BG_RAISED, hv));
            } else {
                p.rect_filled(*r, H * 0.5, theme::SIGNAL);
            }
            p.rect_stroke(
                *r,
                H * 0.5,
                egui::Stroke::new(
                    1.0_f32,
                    if is_sel {
                        theme::SIGNAL
                    } else {
                        theme::mix(theme::LINE, theme::LINE_STRONG, hv)
                    },
                ),
                eframe::egui::StrokeKind::Inside,
            );
            if resp.clicked() {
                *value = options[i];
            }
            resp.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::RadioButton,
                    ui.is_enabled(),
                    is_sel,
                    format!("{label} {}", options[i]),
                )
            });
        }

        // 4) 文字最后画（永远在最上层，且颜色对比明确）
        for (i, r) in xs.iter().enumerate() {
            let is_sel = sel == Some(i);
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                format!("{}", options[i]),
                font.clone(),
                if is_sel { theme::BG_BASE } else { theme::TXT_DIM },
            );
        }
    });
}

fn border(p: &egui::Painter, r: Rect, col: Color32) {
    let s = egui::Stroke::new(1.0_f32, col);
    p.line_segment([r.left_top(), r.right_top()], s);
    p.line_segment([r.right_top(), r.right_bottom()], s);
    p.line_segment([r.right_bottom(), r.left_bottom()], s);
    p.line_segment([r.left_bottom(), r.left_top()], s);
}

/// 太阳年轨道条：横条 = 一年，四个刻度 = 春分 / 夏至 / 秋分 / 冬至，橙色标记 = 当前日序。
fn orbit_bar(ui: &mut egui::Ui, s: &SeasonInfo) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 40.0), Sense::hover());
    let p = ui.painter();
    // 面板自身没有内边距，轨道两端各缩进 14 px，给两端的刻度文字留位置
    let (x0, x1) = (rect.left() + 14.0, rect.right() - 14.0);
    let y = rect.top() + 14.0;
    let track = Rect::from_min_max(Pos2::new(x0, y - 3.0), Pos2::new(x1, y + 3.0));
    p.rect_filled(track, 0.0, theme::BG_SUNK);
    let frac = (s.day_of_year / s.year_len.max(1.0)).clamp(0.0, 1.0) as f32;
    let xm = x0 + (x1 - x0) * frac;
    p.rect_filled(Rect::from_min_max(track.min, Pos2::new(xm, track.max.y)), 0.0, theme::ACCENT_DIM);
    border(p, track, theme::LINE);
    for (f, name) in [(0.0f32, "春分"), (0.25, "夏至"), (0.5, "秋分"), (0.75, "冬至"), (1.0, "春分")] {
        let x = x0 + (x1 - x0) * f;
        p.line_segment([Pos2::new(x, y - 6.0), Pos2::new(x, y + 6.0)], egui::Stroke::new(1.0_f32, theme::LINE_STRONG));
        p.text(Pos2::new(x, y + 9.0), Align2::CENTER_TOP, name, FontId::proportional(10.0), theme::TXT_DIM);
    }
    p.line_segment([Pos2::new(xm, y - 8.0), Pos2::new(xm, y + 6.0)], egui::Stroke::new(1.5_f32, theme::ACCENT));
    p.add(egui::Shape::convex_polygon(
        vec![Pos2::new(xm - 4.0, y - 12.0), Pos2::new(xm + 4.0, y - 12.0), Pos2::new(xm, y - 6.0)],
        theme::ACCENT,
        egui::Stroke::NONE,
    ));
}

/// 带黑色描边的文字：叠在任意底图上都能读。
fn halo_text(p: &egui::Painter, pos: Pos2, anchor: Align2, text: &str, font: FontId, col: Color32) {
    let halo = Color32::from_rgba_unmultiplied(0, 0, 0, 210);
    for (dx, dy) in [(-1.0f32, 0.0f32), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        p.text(pos + egui::vec2(dx, dy), anchor, text, font.clone(), halo);
    }
    p.text(pos, anchor, text, font, col);
}

/// 画文字标注。MapLabel 的坐标是纹理像素（整数 = 像素中心），按 rect 缩放到屏幕。
fn draw_labels(p: &egui::Painter, rect: Rect, labels: &[MapLabel], tw: usize, th: usize) {
    let to_screen = |x: f32, y: f32| {
        Pos2::new(
            rect.min.x + (x + 0.5) / tw as f32 * rect.width(),
            rect.min.y + (y + 0.5) / th as f32 * rect.height(),
        )
    };
    let clip = p.with_clip_rect(rect);
    for l in labels {
        let pos = to_screen(l.x, l.y);
        let col = Color32::from_rgb(l.rgb[0], l.rgb[1], l.rgb[2]);
        match l.kind {
            LabelKind::Isobar => {
                // 压在等压线上的数值：深色底片把线截断，数字才读得清
                let g = clip.layout_no_wrap(l.text.clone(), FontId::monospace(11.0), Color32::WHITE);
                let r = Rect::from_center_size(pos, g.size() + egui::vec2(6.0, 2.0));
                clip.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(11, 11, 14, 205));
                clip.galley(r.min + egui::vec2(3.0, 1.0), g, Color32::WHITE);
            }
            LabelKind::High | LabelKind::Low => {
                halo_text(&clip, pos - egui::vec2(0.0, 7.0), Align2::CENTER_CENTER, &l.text, FontId::monospace(22.0), col);
                if let Some(v) = &l.sub {
                    halo_text(&clip, pos + egui::vec2(0.0, 11.0), Align2::CENTER_CENTER, v, FontId::monospace(11.0), col);
                }
            }
            LabelKind::EdgeLeft => {
                halo_text(&clip, pos, Align2::LEFT_BOTTOM, &l.text, FontId::proportional(11.0), col);
            }
            LabelKind::EdgeRight => {
                halo_text(&clip, pos, Align2::RIGHT_BOTTOM, &l.text, FontId::proportional(11.0), col);
            }
        }
    }
}

/// 图例（右下角，留出底部两行悬停读数的位置）。气候区图层另画统计进度条和已出现分区的色块表。
fn draw_legend(p: &egui::Painter, rect: Rect, layer: Layer, progress: f64, present: u32) {
    let right = rect.max.x - 16.0;
    let bottom = rect.max.y - 58.0;
    let backdrop = Color32::from_rgba_unmultiplied(11, 11, 14, 220);
    if let Some(lg) = climview::legend_for(layer) {
        let (w, h) = (240.0f32, 10.0f32);
        let (x0, y0) = (right - w, bottom - 26.0);
        let back = Rect::from_min_max(Pos2::new(x0 - 10.0, y0 - 26.0), Pos2::new(right + 10.0, bottom + 6.0));
        p.rect_filled(back, 0.0, backdrop);
        border(p, back, theme::LINE);
        p.text(
            Pos2::new(x0, y0 - 8.0),
            Align2::LEFT_BOTTOM,
            format!("{} ({})", lg.title, lg.unit),
            FontId::proportional(11.5),
            theme::TXT,
        );
        let n = lg.colors.len();
        for (i, c) in lg.colors.iter().enumerate() {
            let (xa, xb) = (x0 + w * i as f32 / n as f32, x0 + w * (i + 1) as f32 / n as f32);
            p.rect_filled(
                Rect::from_min_max(Pos2::new(xa, y0), Pos2::new(xb + 0.5, y0 + h)),
                0.0,
                Color32::from_rgb(c[0], c[1], c[2]),
            );
        }
        for (pos, txt) in &lg.ticks {
            let x = x0 + w * *pos as f32;
            p.line_segment([Pos2::new(x, y0 + h), Pos2::new(x, y0 + h + 3.0)], egui::Stroke::new(1.0_f32, theme::TXT_DIM));
            p.text(Pos2::new(x, y0 + h + 4.0), Align2::CENTER_TOP, txt, FontId::monospace(10.0), theme::TXT_DIM);
        }
    }
    if layer == Layer::Climate {
        let codes: Vec<u8> = (1..=koppen::COUNT).filter(|&z| present & (1u32 << z) != 0).collect();
        let (colw, rowh) = (158.0f32, 16.0f32);
        let w = colw * 2.0 + 20.0;
        let h = 54.0 + codes.len().div_ceil(2) as f32 * rowh + 6.0;
        let panel = Rect::from_min_max(Pos2::new(right - w, bottom - h + 6.0), Pos2::new(right, bottom + 6.0));
        p.rect_filled(panel, 0.0, backdrop);
        border(p, panel, theme::LINE);
        p.text(panel.min + egui::vec2(10.0, 6.0), Align2::LEFT_TOP, "气候区 // KÖPPEN", FontId::proportional(11.5), theme::TXT);
        let bar = Rect::from_min_size(panel.min + egui::vec2(10.0, 24.0), egui::vec2(w - 20.0, 8.0));
        p.rect_filled(bar, 0.0, theme::BG_SUNK);
        let fill = Rect::from_min_size(bar.min, egui::vec2(bar.width() * progress.clamp(0.0, 1.0) as f32, bar.height()));
        p.rect_filled(fill, 0.0, if progress >= 1.0 { theme::OK } else { theme::ACCENT });
        border(p, bar, theme::LINE);
        let label = if progress >= 1.0 {
            "气候统计 100%".to_string()
        } else {
            format!("气候统计 {:.0}%（需满一个模式年）", progress.clamp(0.0, 1.0) * 100.0)
        };
        p.text(bar.left_bottom() + egui::vec2(0.0, 3.0), Align2::LEFT_TOP, label, FontId::proportional(10.5), theme::TXT_DIM);
        for (i, &z) in codes.iter().enumerate() {
            let cx = panel.min.x + 10.0 + colw * (i % 2) as f32;
            let cy = panel.min.y + 54.0 + rowh * (i / 2) as f32;
            let c = koppen::color(z);
            p.rect_filled(
                Rect::from_min_size(Pos2::new(cx, cy + 2.0), egui::vec2(12.0, 11.0)),
                0.0,
                Color32::from_rgb(c[0], c[1], c[2]),
            );
            p.text(
                Pos2::new(cx + 17.0, cy),
                Align2::LEFT_TOP,
                format!("{} {}", koppen::code(z), koppen::name_zh(z)),
                FontId::proportional(10.5),
                theme::TXT,
            );
        }
    }
}

/// 字体加载（沿用旧版前端实现）。
/// egui 默认只内嵌英文字符集，没有 CJK 字形会把中文渲染成空白。
/// 策略：自带 fonts/ 目录与系统字体全部注册，egui 逐字形回退。
fn setup_fonts(ctx: &egui::Context) -> (bool, String) {
    use egui::{FontData, FontDefinitions, FontFamily};
    use std::path::PathBuf;

    let mut fonts = FontDefinitions::default();
    let mut loaded: Vec<(String, Vec<u8>)> = Vec::new();
    let mut found_custom = false;

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.join("fonts"));
            dirs.push(dir.to_path_buf());
        }
    }
    dirs.push(PathBuf::from("fonts"));
    dirs.push(PathBuf::from("."));

    for dir in &dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut files: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    ext == "otf" || ext == "ttf"
                })
                .collect();
            files.sort();
            for f in files {
                if let Ok(bytes) = std::fs::read(&f) {
                    if bytes.len() < 1024 {
                        continue;
                    }
                    let ok = (bytes.len() >= 4)
                        && (&bytes[0..4] == b"OTTO"
                            || &bytes[0..4] == b"\x00\x01\x00\x00"
                            || &bytes[0..4] == b"true");
                    if !ok {
                        continue;
                    }
                    let name = f
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom")
                        .to_string();
                    loaded.push((format!("custom:{name}"), bytes));
                    found_custom = true;
                }
            }
        }
        if found_custom {
            break;
        }
    }

    let system = [
        "C:\\Windows\\Fonts\\simhei.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
        "C:\\Windows\\Fonts\\simkai.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ];
    for path in system {
        if let Ok(bytes) = std::fs::read(path) {
            let name = std::path::Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sys")
                .to_string();
            loaded.push((format!("sys:{name}"), bytes));
        }
    }

    if loaded.is_empty() {
        ctx.set_fonts(fonts);
        return (false, "无可用字体".to_string());
    }

    let mut names: Vec<String> = Vec::new();
    for (name, bytes) in loaded {
        if fonts.font_data.contains_key(&name) {
            continue;
        }
        fonts
            .font_data
            .insert(name.clone(), std::sync::Arc::new(FontData::from_owned(bytes)));
        names.push(name);
    }

    for fam in [FontFamily::Proportional, FontFamily::Monospace] {
        let list = fonts.families.entry(fam).or_default();
        list.retain(|n| !n.starts_with("custom:") && !n.starts_with("sys:"));
        for n in names.iter().rev() {
            list.insert(0, n.clone());
        }
    }

    let label = names
        .first()
        .cloned()
        .unwrap_or_else(|| "default".to_string());
    ctx.set_fonts(fonts);
    (true, label)
}

fn main() -> eframe::Result<()> {
    // 把 panic 写进文件。winit/eframe 会吞掉渲染阶段的 panic，表现成"窗口纯白但
    // 进程还在"，没有这个钩子根本看不到原因。
    //
    // ⚠ release 版是 GUI 子系统（没有控制台），`prev(info)` 打印到 stderr 等于丢弃。
    //   所以这里**默认**就写文件，不再需要 WX_PANIC_LOG —— 否则双击 exe 崩溃时
    //   用户只看到窗口一闪而过，无从排查。日志放在 exe 同目录，找不到才退回 cwd。
    {
        use std::io::Write;
        let path = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("wx-panic.log")))
            .unwrap_or_else(|| std::path::PathBuf::from("wx-panic.log"));
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                let _ = writeln!(f, "=== panic ===\n{info}\n");
            }
            prev(info);
        }));
    }
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 900.0])
            .with_title("WX-OPS · 气象动力学沙盘"),
        ..Default::default()
    };
    eframe::run_native(
        "wx-ops",
        opts,
        Box::new(|cc| {
            theme::apply(&cc.egui_ctx);
            let (ok, label) = setup_fonts(&cc.egui_ctx);
            Ok(Box::new(App::new(20261031, if ok { label } else { "无可用字体".to_string() })))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 无头跑一帧。悬停需要 egui 在上一帧见过指针，所以调用方要连跑几帧。
    fn frame(ctx: &egui::Context, app: &mut App, hover: Option<Pos2>) {
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(1500.0, 900.0)));
        if let Some(p) = hover {
            input.events.push(egui::Event::PointerMoved(p));
        }
        let _ = ctx.run(input, |ctx| app.run_frame(ctx));
    }

    fn core_name(app: &App) -> String {
        app.with_core(|c| c.name().to_string())
    }

    /// 陆地掩膜必须等于 terrain.land_frac ≥ 0.5：证明 set_surface_stats 真的被调用且传的是聚合结果。
    fn mask_matches_terrain(app: &App) -> bool {
        app.with_core(|c| {
            let m = c.land_mask().unwrap().to_vec();
            app.terrain.land_frac.iter().zip(m).all(|(&f, m)| (f >= 0.5) == (m >= 0.5))
        })
    }

    #[test]
    fn climate_ui_runs_headless() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut app = App::new(7, "test".into());
        let hover = Some(Pos2::new(900.0, 450.0));
        for _ in 0..3 {
            frame(&ctx, &mut app, hover);
        }
        // 2026-11-15：默认内核改成 M4（湿气候），所以启动就有气候场。
        assert!(app.climate, "启动内核（M4）应有气候场");
        assert!(app.tex.is_some());

        // 切到 MOCK：必须真的换了内核（原先的判重 bug 会让这里永远不换）
        app.switch_core(CoreKind::MockClimate);
        assert!(core_name(&app).starts_with("MOCK-CLIMATE"), "内核没切过去: {}", core_name(&app));
        for _ in 0..3 {
            frame(&ctx, &mut app, hover);
        }
        assert!(app.climate);
        assert!(mask_matches_terrain(&app), "切换内核后必须把地形聚合结果交给内核");

        // 每个气候图层 × 全部叠加开着，各跑几帧（含悬停路径）
        app.overlay = OverlayOpts {
            elev: true,
            isobar: true,
            isohyet: true,
            isotherm: true,
            graticule: true,
            parallels: true,
            subsolar: true,
            ..OverlayOpts::default()
        };
        app.cloud_overlay = true;
        app.running = false;
        for l in Layer::CLIMATE {
            app.layer = l;
            app.dirty = true;
            for _ in 0..3 {
                frame(&ctx, &mut app, hover);
            }
            assert_eq!(app.layer, l);
            assert!(app.static_key.is_some(), "{l:?} 是静态场景，应命中合成缓存");
            if l == Layer::Slp {
                assert!(app.labels.iter().any(|m| m.kind == LabelKind::Isobar), "等压线应有气压标注");
            }
        }
        // 动力图层每帧都要重画，不走静态缓存
        app.layer = Layer::Wind;
        app.dirty = true;
        frame(&ctx, &mut app, hover);
        assert!(app.static_key.is_none());

        // 悬停气候读数
        let txt = app.with_core(|c| climview::hover_text(&*c, 30.0, 20.0)).expect("气候内核应有悬停读数");
        assert!(txt.contains("气温") && txt.contains("海平面气压") && txt.contains("气候区"), "{txt}");

        // 笔刷改地形：版本号递增，且重新聚合的结果被交给内核
        app.layer = Layer::Terrain;
        let rev = app.scene_cache.terrain_rev;
        app.brush_deg = 12.0;
        app.brush_m = 200.0;
        for _ in 0..6 {
            app.edit(0.0, 10.0, 1.0);
        }
        assert!(app.scene_cache.terrain_rev != rev, "笔刷后等高线缓存应失效");
        assert!(mask_matches_terrain(&app));
        frame(&ctx, &mut app, hover);

        // 新地形 / 重置大气也要重新同步
        app.rebuild_world(99);
        assert!(mask_matches_terrain(&app));
        app.reset_atmo();
        assert!(mask_matches_terrain(&app));

        // 内核切换后仍要能正常渲染：M4 → MOCK → M4。
        // （M1/M2 已于 2026-11-15 从选择器摘掉，只剩这两个气候内核，
        //   所以"切回非气候内核、气候图层退回地形"这条路径不再可测。）
        app.layer = Layer::T2m;
        app.switch_core(CoreKind::MockClimate);
        assert!(core_name(&app).starts_with("MOCK-CLIMATE"), "{}", core_name(&app));
        app.running = true;
        for _ in 0..3 {
            frame(&ctx, &mut app, hover);
        }
        assert!(app.climate, "Mock 也是气候内核");
        app.switch_core(CoreKind::Climate);
        assert!(core_name(&app).starts_with("CLIMATE-M4"), "{}", core_name(&app));
        for _ in 0..3 {
            frame(&ctx, &mut app, hover);
        }
        assert!(app.climate);
    }
}

#[cfg(test)]
mod slider_crash_tests {
    use super::*;

    /// 在滑杆上模拟"按下 → 连续拖动 → 松开"，复现崩溃。
    #[test]
    fn slider_drag_does_not_panic() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut v = 6.0f64;
        let run = |ctx: &egui::Context, v: &mut f64, ev: &[egui::Event], ptr: Pos2| {
            let mut input = egui::RawInput::default();
            input.screen_rect =
                Some(Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(400.0, 300.0)));
            input.events = ev.to_vec();
            let _ = ctx.run(input, |c| {
                egui::CentralPanel::default().show(c, |ui| {
                    theme::slider(ui, "测试", v, 1.0..=200.0, |x| format!("{x:.0}"));
                });
            });
            let _ = ptr;
        };
        // 先跑两帧让布局稳定
        run(&ctx, &mut v, &[], Pos2::ZERO);
        run(&ctx, &mut v, &[], Pos2::ZERO);
        // 按下
        let p0 = Pos2::new(100.0, 60.0);
        run(&ctx, &mut v, &[egui::Event::PointerMoved(p0), egui::Event::PointerButton {
            pos: p0, button: PointerButton::Primary, pressed: true, modifiers: Default::default(),
        }], p0);
        // 连续拖动
        for i in 0..20 {
            let p = Pos2::new(100.0 + i as f32 * 8.0, 60.0);
            run(&ctx, &mut v, &[egui::Event::PointerMoved(p)], p);
        }
        // 松开
        let pe = Pos2::new(260.0, 60.0);
        run(&ctx, &mut v, &[egui::Event::PointerButton {
            pos: pe, button: PointerButton::Primary, pressed: false, modifiers: Default::default(),
        }], pe);
        assert!(v.is_finite(), "滑杆值变成非有限数: {v}");
        eprintln!("拖动后的值 = {v}");
    }

    /// **拖动必须跟手**：拖动当帧写回的值就该对应指针位置，不能慢一帧。
    ///
    /// 2026-11-15 用户报"滑块动画效果划完了才显示"。两个根因都已修：
    ///  1. 数值原来在绘制**之后**才写回 → 本帧画的是上一帧的值；
    ///  2. 只用 `is_pointer_button_down_on()` 判断拖动，该标志实测会间歇为
    ///     false，200 ms 补间就一路追在后面。
    /// 这里逐帧检查：拖到最右时值必须**立刻**接近上限（允许补间首帧的小差）。
    #[test]
    fn slider_tracks_pointer_without_lag() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut v = 1.0f64;
        let run = |ctx: &egui::Context, v: &mut f64, ev: Vec<egui::Event>| {
            let mut input = egui::RawInput::default();
            input.screen_rect =
                Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 300.0)));
            input.events = ev;
            let _ = ctx.run(input, |c| {
                egui::CentralPanel::default().show(c, |ui| {
                    theme::slider(ui, "测试", v, 1.0..=200.0, |x| format!("{x:.0}"));
                });
            });
        };
        run(&ctx, &mut v, vec![]);
        run(&ctx, &mut v, vec![]);
        let p0 = Pos2::new(60.0, 40.0);
        let down = egui::Event::PointerButton {
            pos: p0,
            button: PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        };
        run(&ctx, &mut v, vec![egui::Event::PointerMoved(p0), down]);
        let v_after_press = v;
        // 一帧之内拖到右侧 3/4 处
        let p1 = Pos2::new(285.0, 40.0);
        run(&ctx, &mut v, vec![egui::Event::PointerMoved(p1)]);
        assert!(
            v > v_after_press + 20.0,
            "拖动当帧没跟上：按下时 {v_after_press}，拖到 x=285 后仍为 {v}（应大幅增大）"
        );
    }

    /// **补间不能被帧率拖慢**：200ms 内必须走完，哪怕这程序空闲时 120ms 才重绘一帧。
    ///
    /// 真实根因（2026-11-15 用户第二次反馈"还是有动画问题"）：先前用
    /// `ctx.animate_value_with_time`，它按 `InputState::stable_dt` 累加进度；
    /// 而"上一帧没有请求重绘"时 egui 会把 `stable_dt` 换成 `predicted_dt`(1/60 s)。
    /// 本程序每帧末尾 `request_repaint_after(120ms)`，于是每个真实 120ms 的帧
    /// 只推进 16.7ms 的动画 → 200ms 补间被拖成 1.4 s。
    ///
    /// 这里用 `RawInput::time` 显式给时间轴，按 120ms 步进，断言 200ms 后到位。
    #[test]
    fn slider_animation_completes_on_real_clock() {
        let mut a = theme::SlideAnim::default();
        a.snap(0.0, 0.0);
        let (_v, moving) = a.step(1.0, 0.0);
        assert!(moving, "改值后应进入补间");
        // 120ms 那一帧：必须已过半（线性 60%，ease 约 80%）
        let (mid, moving) = a.step(1.0, 0.120);
        assert!(mid > 0.5, "120ms 时进度应过半，实际 {mid}");
        assert!(moving, "120ms 时还不该结束");
        // 200ms 那一帧：必须精确到终点
        let (end, moving) = a.step(1.0, 0.200);
        assert!(!moving, "200ms 时补间应已结束");
        assert!((end - 1.0).abs() < 1e-6, "终点应为 1.0，实际 {end}");
    }
}

#[cfg(test)]
mod save_roundtrip_tests {
    use super::*;

    /// 端到端：保存 → 读回 → 时间 / 气候区 / 陆面 / 气压全部还原。
    ///
    /// 用户要求"存档能保持天数、气候区、气压等信息，下次重进可以直接重建"。
    /// 这个测试用真实 M4 内核走一遍完整链路（不是拿假数据），
    /// 断言读回后**模式时间和柯本分区逐格一致**。
    #[test]
    fn save_and_load_restores_atmosphere_and_climate() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);

        // 1) 造一个跑过几步、有气候统计的 App
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        // 测试里必须显式停掉仿真线程：`try_core` 拿不到锁就会返回 None，
        // 而这里需要确定性的导出。
        if let Some(sim) = &app.sim {
            sim.set_running(false);
        }
        std::thread::sleep(Duration::from_millis(120));
        // 直接推进内核若干步，攒出非零时间与场
        app.with_core(|c| {
            for _ in 0..12 {
                c.step();
            }
        });
        let t_before = app.with_core(|c| c.time_days());
        assert!(t_before > 0.0, "应先推进时间，实际 {t_before}");

        // 人为写一个可辨识的气候区，验证它真的被存下来
        let zone_marker = 7u8;
        app.with_core(|c| {
            if let Some(z) = c.export_state() {
                let mut st = z;
                for v in st.clim_zone.iter_mut() {
                    *v = zone_marker;
                }
                st.clim_filled = 0b0000_0000_1111_1111;
                st.t_days = 42.5;
                let _ = c.import_state(&st);
            }
        });
        assert_eq!(app.with_core(|c| c.time_days()), 42.5);

        // 2) 存档到临时路径
        let tmp = std::env::temp_dir().join("wxops_roundtrip.wxmap");
        let mut s = mapsave::MapSave::capture(
            &app.terrain,
            app.seed,
            (app.cam.lon, app.cam.lat, app.cam.ppd),
            (app.brush_deg, app.brush_m),
            app.gwd,
            app.layer.to_u8(),
            (true, true, false, false),
            0,
        );
        s.core = app.try_core(|c| c.export_state()).flatten();
        assert!(s.core.is_some(), "M4 应能导出状态");
        mapsave::save(&tmp, &s).expect("写存档应成功");

        // 3) 换一个全新的 App（模拟重启），读档
        let mut app2 = App::new(999, "test".into());
        app2.running = false;
        if let Some(sim) = &app2.sim {
            sim.set_running(false);
        }
        std::thread::sleep(Duration::from_millis(120));
        let loaded = mapsave::load(&tmp).expect("读存档应成功");
        std::fs::remove_file(&tmp).ok();
        assert_eq!(loaded.core.as_ref().map(|c| c.t_days), Some(42.5));

        // 4) 走 UI 同款恢复流程
        app2.terrain = loaded.into_terrain();
        let mean = app2.terrain.mean.clone();
        app2.with_core(|c| c.reset_with_topo(&mean));
        if let Some(st) = loaded.core.as_ref() {
            app2.with_core(|c| c.import_state(st))
                .expect("恢复状态应成功");
        }

        // 5) 断言关键量都回来了
        assert!(
            (app2.with_core(|c| c.time_days()) - 42.5).abs() < 1e-9,
            "模式时间未还原"
        );
        let zones = app2.with_core(|c| c.climate_zone().map(|z| z.to_vec()));
        let zones = zones.expect("应有气候区");
        assert!(
            zones.iter().all(|&v| v == zone_marker),
            "气候区未还原（首格 {:?}）",
            zones.first()
        );
        // 气压场必须是非零的物理值
        let p0 = app2.with_core(|c| c.slp_hpa().map(|p| p[0]));
        let p0 = p0.expect("应有气压场");
        assert!((950.0..1060.0).contains(&p0), "气压不合理：{p0} hPa");
        // 气候统计进度也要回来（8 个月 = 8/12）
        let prog = app2.with_core(|c| c.climate_progress());
        assert!((prog - 8.0 / 12.0).abs() < 1e-9, "气候进度未还原：{prog}");
    }
}

#[cfg(test)]
mod core_kind_tests {
    use super::*;

    /// `CoreKind::build_name()` 必须与内核真正自报的 `name()` 完全一致。
    ///
    /// 2026-11-15 抓到过：M4 的缓存名写成了内层 `PRIM-D3`，侧栏显示的内核名与实际不符。
    /// 侧栏为了不加锁而缓存名字，所以两处必须手动同步 —— 这个测试就是那个同步检查。
    #[test]
    fn core_name_matches_impl() {
        for k in CoreKind::ALL.iter().chain(CoreKind::DEBUG.iter()) {
            let real = k.build(7).name().to_string();
            assert_eq!(
                k.build_name(),
                real,
                "CoreKind::{:?} 的缓存名与内核自报名不一致",
                k
            );
        }
    }

    /// N=96 内核必须真的按 96×96 每面构造，且步长减半（CFL），且能推进不 NaN。
    #[test]
    fn high_res_core_builds_and_steps() {
        let k = CoreKind::ClimateN96;
        assert_eq!(k.cube_n(), 96);
        let mut core = k.build(7);
        // 步长必须 ≤150 s（N=48 是 300 s，分辨率翻倍必须减半）。
        let d = core.diag();
        assert!(d.dt_s <= 150.0 + 1e-9, "N=96 步长应 ≤150 s，实际 {}", d.dt_s);
        // 跑几步确认不崩、不出 NaN。
        for _ in 0..3 {
            core.step();
        }
        let d = core.diag();
        assert_eq!(d.nan, 0, "N=96 起步不应出现 NaN");
        assert!(d.umax < 300.0, "N=96 风速应在物理范围，实际 {}", d.umax);
    }

    /// 默认内核必须是 M4 湿气候（用户 2026-11-15 要求）。
    #[test]
    fn default_core_is_m4() {
        let app = App::new(7, "test".into());
        assert_eq!(app.core_kind, CoreKind::Climate);
        // `app.climate` 要跑过一帧才刷新，这里直接问枚举
        assert!(app.core_kind.has_climate(), "M4 有气候场");
    }

    /// 选择器里不应该再出现 M1 / M2。
    #[test]
    fn selector_has_no_m1_m2() {
        for k in CoreKind::ALL.iter().chain(CoreKind::DEBUG.iter()) {
            let l = k.label();
            assert!(!l.contains("M1"), "{l} 不该再出现");
            assert!(!l.contains("M2"), "{l} 不该再出现");
        }
        // 正式条目：M4 的两档分辨率（N=48 / N=96），默认第一项
        assert_eq!(CoreKind::ALL.len(), 2);
        assert_eq!(CoreKind::ALL[0], CoreKind::Climate);
        assert_eq!(CoreKind::ALL[1], CoreKind::ClimateN96);
        assert_eq!(CoreKind::ClimateN96.cube_n(), 96);
        assert_eq!(CoreKind::Climate.cube_n(), 48);
    }

    /// 笔刷抬升地形后，「待注入地形」必须变成非零。
    ///
    /// 2026-11-15 的真 bug：`SimThread::spawn` 拿的是 `terrain.mean.clone()` 的**一次性拷贝**，
    /// 笔刷改了 `terrain.mean` 而仿真线程手里那份永远不变 → `topo_target` 永不更新
    /// → 待注入量恒为 0（用户报告"带注入地形的数字一直不变"）。
    /// 现在 Arc 存在 App 上、`sync_surface` 负责写入，这里就守这条链路。
    #[test]
    fn brush_updates_pending_terrain() {
        let mut app = App::new(7, "test".into());
        app.running = false;
        // 记下初始状态
        let before = app.try_core(|c| c.terrain_pending_max()).unwrap_or(0.0);
        assert!(before < 1e-6, "初始应无待注入地形，实际 {before}");

        // 猛刷一笔，制造明显地形差
        app.brush_deg = 15.0;
        app.brush_m = 200.0;
        for _ in 0..5 {
            app.edit(0.0, 20.0, 1.0);
        }

        // 1) App 侧：交给仿真线程的缓冲区必须已经变了
        let pushed = app.terrain_mean.lock().unwrap().clone();
        assert_eq!(pushed.len(), app.terrain.mean.len());
        assert!(
            pushed.iter().zip(&app.terrain.mean).all(|(a, b)| a == b),
            "sync_surface 应把最新的 mean 推送出去"
        );

        // 2) 内核侧：仿真线程下一步会把它设成 topo_target，于是出现待注入量
        let mean = app.terrain.mean.clone();
        app.with_core(|c| {
            c.set_topo_target(&mean);
            let pend = c.terrain_pending_max();
            assert!(pend > 1.0, "笔刷后待注入地形应 > 1 m，实际 {pend}");
        });
    }
}

#[cfg(test)]
mod no_ui_blocking_tests {
    use super::*;

    /// UI 线程绝不能阻塞等内核锁：仿真线程持锁时，`run_frame` 必须照常返回。
    ///
    /// 2026-11-15 的真实故障：侧栏每帧 `with_core(|c| c.name())` 走阻塞 `lock()`，
    /// 而 std 的 `Mutex` 不保证公平，仿真线程一步接一步抢锁 → UI 单帧卡 10.1 s，
    /// 表现成"整屏纯白、进程还在、元素树照常 65 个"。这里用"有人死抱锁"复现该条件。
    #[test]
    fn frame_completes_while_core_lock_is_held() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut app = App::new(99, "test".into());

        // 造一个"仿真线程"：持续持有内核锁 3 s，期间绝不释放。
        // 若 UI 还残留阻塞 lock()，这个测试会一直等到它松手（断言即失败）。
        let core = app.core.clone();
        let holder = std::thread::spawn(move || {
            let g = core.lock().unwrap();
            std::thread::sleep(Duration::from_secs(3));
            drop(g);
        });
        std::thread::sleep(Duration::from_millis(120)); // 等它确实拿到锁

        let t = std::time::Instant::now();
        for _ in 0..3 {
            let mut input = egui::RawInput::default();
            input.screen_rect =
                Some(Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(1500.0, 900.0)));
            // 悬停读数是最容易踩到"每帧读内核"的路径，一并覆盖
            input.events.push(egui::Event::PointerMoved(Pos2::new(900.0, 450.0)));
            let _ = ctx.run(input, |ctx| app.run_frame(ctx));
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        holder.join().unwrap();

        // 三帧加起来必须远小于"持锁 3 s"：说明一帧都没等锁。
        assert!(
            ms < 600.0,
            "UI 帧被内核锁阻塞了 {ms:.0} ms（三帧）；说明 run_frame 里有阻塞 lock()"
        );
    }

    /// 笔刷改地形时**不能**阻塞等内核锁。
    ///
    /// 用户实测："一修改地形就卡住未响应"。根因：`edit()` 每帧走
    /// `sync_surface` → 阻塞 `with_core(set_surface_stats)`，而仿真一步占锁 ~300 ms，
    /// 拖动笔刷时每帧都死等。这里用"有人死抱锁"复现，要求连续笔刷 20 次远小于 3 s。
    #[test]
    fn brush_edit_does_not_block_on_core_lock() {
        let mut app = App::new(99, "test".into());
        // 先拆掉真实仿真线程（它自己会不停抢锁），用下面的 holder 精确复现"锁被占住"。
        if let Some(s) = app.sim.take() {
            drop(s);
        }

        let core = app.core.clone();
        let holder = std::thread::spawn(move || {
            let g = core.lock().unwrap();
            std::thread::sleep(Duration::from_secs(3));
            drop(g);
        });
        std::thread::sleep(Duration::from_millis(120)); // 等它确实拿到锁

        let t = std::time::Instant::now();
        app.brush_deg = 12.0;
        app.brush_m = 200.0;
        for i in 0..20 {
            app.edit(0.0, 10.0 + i as f64, 1.0);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        holder.join().unwrap();

        assert!(
            ms < 600.0,
            "笔刷被内核锁阻塞了 {ms:.0} ms（20 次）；edit() 里还在阻塞等锁"
        );
        // 锁释放后统计必须补上（挂起不能丢）。
        app.try_apply_stats();
        assert!(!app.stats_pending, "锁释放后挂起的统计应被应用");
        let (bad, total) = {
            let m = app.with_core(|c| c.land_mask().unwrap().to_vec());
            let n = app.terrain.land_frac.len().min(m.len());
            let bad = (0..n)
                .filter(|&k| (app.terrain.land_frac[k] >= 0.5) != (m[k] >= 0.5))
                .count();
            (bad, n)
        };
        eprintln!("mask mismatch {bad}/{total}");
        assert!(bad * 50 < total, "掩膜必须基本与地形一致（不匹配 {bad}/{total}）");
    }
}

/// 把世界坐标折线投影到屏幕，并用 egui 矢量绘制。
///
/// 与旧的"栅格化进纹理"相比：线宽是屏幕像素的恒定值，不随纹理放大而糊。
/// 转换关系：纹理像素 → 屏幕像素 = `rect.min + tex_px / (tw,th) * rect.size()`。
/// 线宽只需按 X 方向的放大倍率缩放（纹理与屏幕同为等比例缩放，X/Y 一致）。
fn draw_vector_overlay(
    painter: &egui::Painter,
    rect: Rect,
    tw: usize,
    lines: &[weather_sim::overlay::StyledLine],
    to_screen: impl Fn(f64, f64) -> Pos2 + Copy,
) {
    // 纹理→屏幕的放大倍数：线宽按它缩放，视觉粗细才和以前一致
    let scale = (rect.width() / tw as f32).max(0.5);
    for l in lines {
        for shift in [-360.0f64, 0.0, 360.0] {
            let mut pts: Vec<Pos2> = Vec::with_capacity(l.pts.len());
            for &(lon, lat) in &l.pts {
                let p = to_screen(lon + shift, lat);
                match pts.last() {
                    Some(q) if (p.x - q.x).abs() + (p.y - q.y).abs() < 0.35 => {}
                    _ => pts.push(p),
                }
            }
            if pts.len() < 2 {
                continue;
            }
            // 视野剔除：整条线都在画布外就跳过
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for p in &pts {
                lo = lo.min(p.x);
                hi = hi.max(p.x);
            }
            if hi < rect.left() - 8.0 || lo > rect.right() + 8.0 {
                continue;
            }
            let visible: Vec<Pos2> = pts
                .into_iter()
                .filter(|p| p.y > rect.top() - 40.0 && p.y < rect.bottom() + 40.0)
                .collect();
            if visible.len() < 2 {
                continue;
            }
            let col = Color32::from_rgba_unmultiplied(
                l.rgb[0],
                l.rgb[1],
                l.rgb[2],
                (l.alpha.clamp(0.0, 1.0) * 255.0) as u8,
            );
            let w = (l.width as f32 * scale).max(0.9);
            let draw = |p: &egui::Painter, width: f32, c: Color32| {
                match l.dash {
                    Some((on, off)) if on > 0.5 => {
                        // 虚线：按弧长切段
                        let (on, off) = (on as f32 * scale, off as f32 * scale);
                        let mut acc = 0.0f32;
                        for seg in visible.windows(2) {
                            let (a, b) = (seg[0], seg[1]);
                            let len = (b - a).length();
                            if len <= 0.01 {
                                continue;
                            }
                            let mut t = 0.0f32;
                            while t < len {
                                let phase = (acc + t) % (on + off);
                                let end = if phase < on {
                                    (t + (on - phase)).min(len)
                                } else {
                                    (t + (on + off - phase)).min(len)
                                };
                                if phase < on {
                                    let p0 = a + (b - a) * (t / len);
                                    let p1 = a + (b - a) * (end / len);
                                    p.line_segment([p0, p1], egui::Stroke::new(width, c));
                                }
                                t = end.max(t + 0.01);
                            }
                            acc += len;
                        }
                    }
                    _ => {
                        p.add(egui::Shape::line(visible.clone(), egui::Stroke::new(width, c)));
                    }
                }
            };
            if l.halo {
                // 半透明黑垫底：任何底图上都看得清（与旧纹理路径一致）
                draw(
                    painter,
                    w + 1.8,
                    Color32::from_rgba_unmultiplied(0, 0, 0, (110.0 * l.alpha) as u8),
                );
            }
            draw(painter, w, col);
        }
    }
}

/// 按世界坐标锚点画标注（矢量路径）。
///
/// 与 `draw_labels` 的区别：那个吃的是"纹理像素"坐标，需要二次换算，
/// 且相机一动就与线错位；这里直接按当前相机投影，和矢量线永远同步。
///
/// `sun` 是太阳直射点（经度, 纬度）：单独传是因为它每帧都在动（直射经度一天
/// 走 360°），不能跟着 `vec_anchors` 那批 0.25 模式日一次的重算走。
fn draw_vector_labels(
    p: &egui::Painter,
    rect: Rect,
    anchors: &[weather_sim::overlay::LabelAnchor],
    sun: Option<(f64, f64)>,
    to_screen: impl Fn(f64, f64) -> Pos2,
) {
    use weather_sim::overlay::LabelKind;
    // 简单避让：先放 H/L（重要），再放等压线数字
    let mut boxes: Vec<Rect> = Vec::new();
    let mut ordered: Vec<&weather_sim::overlay::LabelAnchor> = anchors.iter().collect();
    ordered.sort_by_key(|a| match a.kind {
        LabelKind::High | LabelKind::Low => 0,
        LabelKind::EdgeLeft | LabelKind::EdgeRight => 1,
        LabelKind::Isobar => 2,
    });
    for a in ordered {
        let col = Color32::from_rgb(a.rgb[0], a.rgb[1], a.rgb[2]);
        match a.kind {
            LabelKind::High | LabelKind::Low => {
                let pos = to_screen(a.lon, a.lat);
                if !rect.contains(pos) {
                    continue;
                }
                let big = if a.text == "H" { "H" } else { "L" };
                // 深色底片：让字母在任意底图上都读得清
                let g = p.layout_no_wrap(
                    big.to_string(),
                    FontId::monospace(22.0),
                    Color32::WHITE,
                );
                let r = Rect::from_center_size(pos, g.size() + egui::vec2(8.0, 4.0));
                if boxes.iter().any(|b| b.intersects(r)) {
                    continue;
                }
                boxes.push(r);
                p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(10, 10, 10, 205));
                p.galley(r.min + egui::vec2(4.0, 2.0), g, col);
                if let Some(sub) = &a.sub {
                    let g2 = p.layout_no_wrap(
                        sub.clone(),
                        FontId::monospace(10.0),
                        Color32::WHITE,
                    );
                    let r2 = Rect::from_center_size(
                        pos + egui::vec2(0.0, r.height() * 0.5 + 8.0),
                        g2.size() + egui::vec2(6.0, 2.0),
                    );
                    p.rect_filled(r2, 0.0, Color32::from_rgba_unmultiplied(10, 10, 10, 190));
                    p.galley(r2.min + egui::vec2(3.0, 1.0), g2, col);
                }
            }
            LabelKind::EdgeLeft | LabelKind::EdgeRight => {
                let pos = to_screen(a.lon, a.lat);
                if pos.y < rect.top() + 8.0 || pos.y > rect.bottom() - 8.0 {
                    continue;
                }
                let g = p.layout_no_wrap(
                    a.text.clone(),
                    FontId::proportional(11.0),
                    Color32::WHITE,
                );
                let x = if matches!(a.kind, LabelKind::EdgeLeft) {
                    rect.left() + 8.0
                } else {
                    rect.right() - 8.0 - g.size().x
                };
                let r = Rect::from_min_size(Pos2::new(x, pos.y - g.size().y), g.size());
                p.rect_filled(r.expand2(egui::vec2(2.0, 1.0)), 0.0,
                    Color32::from_rgba_unmultiplied(10, 10, 10, 170));
                p.galley(r.min, g, col);
            }
            LabelKind::Isobar => {
                let pos = to_screen(a.lon, a.lat);
                if !rect.contains(pos) {
                    continue;
                }
                let g = p.layout_no_wrap(
                    a.text.clone(),
                    FontId::monospace(10.5),
                    Color32::WHITE,
                );
                let r = Rect::from_center_size(pos, g.size() + egui::vec2(5.0, 2.0));
                if boxes.iter().any(|b| b.intersects(r)) {
                    continue;
                }
                boxes.push(r);
                // 深色底片把等值线截断，数字才读得清（与旧路径同样的做法）
                p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(10, 10, 10, 200));
                p.galley(r.min + egui::vec2(2.5, 1.0), g, col);
            }
        }
    }
    // 太阳直射点：单独画（它每帧都在动，不随 vec_anchors 那批重算周期走）。
    // 经度补 ±360 副本，跟随矢量线的接缝处理。
    if let Some((lon, lat)) = sun {
        for shift in [-360.0f64, 0.0, 360.0] {
            let pos = to_screen(lon + shift, lat);
            if rect.contains(pos) {
                let g = p.layout_no_wrap("☀".to_string(), FontId::proportional(16.0), Color32::WHITE);
                let r = Rect::from_center_size(pos, g.size() + egui::vec2(8.0, 4.0));
                p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(12, 10, 6, 200));
                p.galley(r.min + egui::vec2(4.0, 2.0), g, Color32::from_rgb(255, 200, 60));
            }
        }
    }
}
