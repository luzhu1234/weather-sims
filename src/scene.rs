//! 场景合成：底图 → 真云 → 叠加线。前端与无头截图测试走同一个入口，
//! 所以测试里目测到的就是界面里画出来的。

use crate::clouds::{self, CloudCache};
use crate::model::DynCore;
use crate::overlay::{self, MapLabel, OverlayCache, OverlayOpts, Stamp};
use crate::render::{render_base, Camera, Layer};
use crate::terrain::Terrain;

/// 气候场的刷新批次长度（模式日）。与 MockClimate / 真内核的气候场刷新节奏对齐：
/// 云纹理与等值线只在批次变化时重算，批次之间只重投影。
pub const EPOCH_DAYS: f64 = 0.25;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SceneOpts {
    pub layer: Layer,
    /// 模式网格线（原有开关）
    pub show_grid: bool,
    /// 旧的涡度代理云，仅非气候内核使用
    pub cloud_proxy: bool,
    /// 真云叠加层（气候内核）；云量图层本身总是画云
    pub cloud_overlay: bool,
    pub overlay: OverlayOpts,
}

impl Default for SceneOpts {
    fn default() -> Self {
        Self {
            layer: Layer::Terrain,
            show_grid: false,
            cloud_proxy: false,
            cloud_overlay: false,
            overlay: OverlayOpts::default(),
        }
    }
}

#[derive(Default)]
pub struct SceneCache {
    pub clouds: CloudCache,
    pub overlay: OverlayCache,
    /// 内核切换 / 重置时加一，使云与等值线缓存失效
    pub core_gen: u32,
    /// 地形改动时加一，使等高线与海岸线缓存失效
    pub terrain_rev: u32,
}

impl SceneCache {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn bump_core(&mut self) {
        self.core_gen = self.core_gen.wrapping_add(1);
    }
    pub fn bump_terrain(&mut self) {
        self.terrain_rev = self.terrain_rev.wrapping_add(1);
    }
}

pub fn epoch_of(core: &dyn DynCore) -> i64 {
    (core.time_days() / EPOCH_DAYS).floor() as i64
}

/// 当前图层 / 开关下，场景内容是否只随批次、相机、开关变化（不随每步动力场变化）。
/// 为真时前端可以缓存整幅静态合成，只在其上重画风场粒子。
pub fn is_static(core: &dyn DynCore, o: &SceneOpts) -> bool {
    core.has_climate() && (o.layer == Layer::Terrain || o.layer.is_climate()) && !o.show_grid
}

/// `render_scene` 的产物。
pub struct SceneOut {
    /// 投影好的文字标注（**纹理像素**坐标）。旧路径用；矢量路径改用 `anchors`。
    pub labels: Vec<MapLabel>,
    /// 世界坐标（经度/纬度）的标注锚点 + 待画的等值线折线。
    /// 前端每帧用当前相机把它们投影到**屏幕**，就能得到恒为物理像素的锐利线条。
    pub lines: Vec<crate::overlay::StyledLine>,
    pub anchors: Vec<crate::overlay::LabelAnchor>,
}

/// 渲染整个场景到 RGBA 缓冲区（底图 + 云只进位图，等值线不进去）。
///
/// ⚠ 线不再栅格化进纹理：纹理 1024×576 在窗口里被放大约 1.3 倍，细线必然发虚。
///   矢量路径见 `SceneOut::lines`。
pub fn render_scene(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cam: &Camera,
    terrain: &Terrain,
    core: &dyn DynCore,
    o: &SceneOpts,
    cache: &mut SceneCache,
) -> SceneOut {
    render_base(buf, w, h, cam, terrain, core, o.layer, o.show_grid, o.cloud_proxy);
    if !core.has_climate() {
        return SceneOut { labels: Vec::new(), lines: Vec::new(), anchors: Vec::new() };
    }
    let epoch = epoch_of(core);
    if o.layer == Layer::Cloud || o.cloud_overlay {
        if let Some(map) = cache.clouds.update(core, epoch, cache.core_gen) {
            clouds::apply_clouds(buf, w, h, cam, map, 1.0);
        }
    }
    let mut ov = o.overlay;
    // 气候底图没有陆海压暗，海岸线靠单独描一条；等高线开着时 0 m 线已经在里面
    //
    // `WX_COAST=0` 可关闭（诊断用）：Slp 图层上那条暗灰海岸线在低分辨率
    // 随机大陆上很显眼，容易与等压线混为一谈，做"视觉分界来自哪里"的对照时需要它消失。
    let coast_off = std::env::var("WX_COAST").map(|v| v == "0").unwrap_or(false);
    ov.coast = overlay::wants_coast(o.layer) && !ov.elev && !coast_off;
    let stamp = Stamp { epoch, core_gen: cache.core_gen, terrain_rev: cache.terrain_rev };
    cache.overlay.update(core, terrain, stamp, &ov);
    // 纹理里只留底图与云；等值线改走矢量（见 SceneOut 的说明）
    let labels = cache.overlay.render_no_lines(buf, w, h, cam, core.season(), &ov);
    let (lines, anchors) = cache.overlay.screen_lines(&ov, core.season());
    SceneOut { labels, lines, anchors }
}
