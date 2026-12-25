//! 叠加层：等高线 / 等压线 / 等降水量线 / 等温线 / 经纬网 / 回归线极圈 / 太阳直射线。
//!
//! 流程：模式网格场 → 三次插值上采样 → marching squares → (lon, lat) 折线（缓存）
//!       → 每次渲染按相机投影，抗锯齿画进 RGBA 缓冲区。
//! 文字标注不画进位图：这里只产出屏幕（纹理像素）坐标，由前端用 egui painter 绘制。
//! 坐标约定与 `render_base` 一致：像素索引即连续坐标（整数 = 像素中心），用 `Camera::px_of_lon/py_of_lat`。

use crate::contour::contour_lines;
use crate::model::{DynCore, SeasonInfo};
use crate::render::{Camera, Layer};
use crate::terrain::{Terrain, LAT_MAX};

/// 一条要画的线。顶点为 (经度, 纬度) 度；经度允许超出 ±180（跨缝的线），画的时候会补 ±360 的副本。
#[derive(Clone)]
pub struct StyledLine {
    pub pts: Vec<(f64, f64)>,
    pub rgb: [u8; 3],
    pub alpha: f64,
    pub width: f64,
    /// (实, 虚) 像素长度
    pub dash: Option<(f64, f64)>,
    /// 先垫一条更宽的半透明黑线，任何底图上都看得清
    pub halo: bool,
    lon_min: f64,
    lon_max: f64,
}

impl StyledLine {
    pub fn new(pts: Vec<(f64, f64)>, rgb: [u8; 3], alpha: f64, width: f64) -> Self {
        let lon_min = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let lon_max = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        Self { pts, rgb, alpha, width, dash: None, halo: false, lon_min, lon_max }
    }
    pub fn dashed(mut self, on: f64, off: f64) -> Self {
        self.dash = Some((on, off));
        self
    }
    pub fn with_halo(mut self) -> Self {
        self.halo = true;
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LabelKind {
    Isobar,
    High,
    Low,
    /// 贴在屏幕左缘、随纬度定位（回归线 / 极圈 / 赤道）
    EdgeLeft,
    /// 贴在屏幕右缘（太阳直射线）
    EdgeRight,
}

/// 世界坐标系里的标注锚点（经度、纬度），投影推迟到渲染时。
#[derive(Clone)]
pub struct LabelAnchor {
    pub lon: f64,
    pub lat: f64,
    pub text: String,
    pub sub: Option<String>,
    pub kind: LabelKind,
    pub rgb: [u8; 3],
}

/// 投影后的标注：x、y 为纹理像素坐标（整数 = 像素中心）。
#[derive(Clone, Debug)]
pub struct MapLabel {
    pub x: f32,
    pub y: f32,
    pub text: String,
    pub sub: Option<String>,
    pub kind: LabelKind,
    pub rgb: [u8; 3],
}

/// 各线型是否开启及参数。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct OverlayOpts {
    pub elev: bool,
    pub elev_step: f64,
    pub isobar: bool,
    pub isobar_step: f64,
    pub isohyet: bool,
    pub isotherm: bool,
    pub graticule: bool,
    pub parallels: bool,
    pub subsolar: bool,
    /// 晨昏线：太阳高度角 = 0 的等值线（昼夜分界）。
    pub terminator: bool,
    /// 气候底图上单独描一条海岸线（等高线开着时不需要）
    pub coast: bool,
    /// 锋面：由温度梯度 + 气压槽 + 风切变合成锋带，按冷/暖/静止分色。
    pub front: bool,
}

impl Default for OverlayOpts {
    fn default() -> Self {
        Self {
            elev: false,
            elev_step: 500.0,
            isobar: false,
            isobar_step: 4.0,
            isohyet: false,
            isotherm: false,
            graticule: false,
            parallels: false,
            subsolar: false,
            terminator: false,
            coast: false,
            front: false,
        }
    }
}

impl OverlayOpts {
    pub fn any(&self) -> bool {
        self.elev || self.isobar || self.isohyet || self.isotherm || self.graticule
            || self.parallels || self.subsolar || self.terminator || self.coast
            || self.front
    }
}

/// 把 items 按线程数切块并行 map，保持输出顺序。
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8).min(n);
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let chunk = n.div_ceil(threads);
    let mut out = Vec::with_capacity(n);
    std::thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(chunk)
            .map(|c| {
                let f = &f;
                s.spawn(move || c.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        for h in hs {
            out.extend(h.join().expect("等值线线程 panic"));
        }
    });
    out
}

#[inline]
fn catmull(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
}

/// Catmull-Rom + **单调限幅**（Fritsch–Carlson 式）：插值结果夹到 `[min(p1,p2), max(p1,p2)]`。
///
/// ⚠ 为什么要限幅：无约束的 Catmull-Rom 在"两个格点值几乎相等、两侧邻居反向偏"时
///   会过冲。等压线场最典型的情形是格点尺度噪声：`p1=1012.4, p2=1012.6, p0=1010,
///   p3=1015`，插值在中段冲到 1013.6 再回落。**过冲会凭空造出闭合小环**——
///   场里本来只有一条直等压线，画出来变成一串碎丁。实测这正是"等压线破碎"的
///   视觉放大器之一（源头在动力/诊断场，这里只负责不再二次放大）。
///
/// 限幅后：光滑区（p0→p3 单调、p1→p2 单调）内几乎不触发，形状与原样一致；
/// 只在噪声处压平过冲，因此**不损失等压线的圆滑度**（半径仍由 4× 上采样保证）。
#[inline]
fn catmull_clamped(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let v = catmull(p0, p1, p2, p3, t);
    // 边界取 p1、p2 的极值（端点值必须在数据范围内，不能靠 p0/p3 支撑）
    let lo = p1.min(p2);
    let hi = p1.max(p2);
    if !v.is_finite() {
        return p1;
    }
    v.clamp(lo, hi)
}

/// Catmull-Rom 双三次上采样 k 倍。x 周期：输出宽 nx*k，节点 (ui) 对应模式 fi = ui/k；
/// y 节点对齐：输出高 (ny-1)*k+1，行 ur 对应模式 fj = ur/k，首尾行与原网格行重合。
/// 不用双线性：209 km 格距下双线性的等值线在格点处有明显折角。
///
/// 插值用带单调限幅的 `catmull_clamped`：既保住圆滑形状，又不在噪声处过冲
/// （过冲会造出假闭环，见该函数的说明）。
pub fn upsample(field: &[f64], nx: usize, ny: usize, k: usize) -> (Vec<f64>, usize, usize) {
    let (ux, uy) = (nx * k, (ny - 1) * k + 1);
    // 先沿 x：每个模式行展开成 ux 个点
    let mut tmp = vec![0.0; ux * ny];
    for j in 0..ny {
        let row = &field[j * nx..(j + 1) * nx];
        for ui in 0..ux {
            let (i0, s) = (ui / k, (ui % k) as f64 / k as f64);
            let g = |d: i64| row[(i0 as i64 + d).rem_euclid(nx as i64) as usize];
            tmp[j * ux + ui] = catmull_clamped(g(-1), g(0), g(1), g(2), s);
        }
    }
    // 再沿 y：纬向不周期，越界行钳制到边行
    let mut out = vec![0.0; ux * uy];
    for ur in 0..uy {
        let (j0, s) = (ur / k, (ur % k) as f64 / k as f64);
        let row = |d: i64| ((j0 as i64 + d).clamp(0, ny as i64 - 1) as usize) * ux;
        let (r0, r1, r2, r3) = (row(-1), row(0), row(1), row(2));
        for ui in 0..ux {
            out[ur * ux + ui] =
                catmull_clamped(tmp[r0 + ui], tmp[r1 + ui], tmp[r2 + ui], tmp[r3 + ui], s);
        }
    }
    (out, ux, uy)
}

/// 抗锯齿线画布：沿线每 0.5 px 取一个样点，把"到样点的距离 → 覆盖率"以取最大的方式写进覆盖缓冲，
/// 整条折线画完再一次性混合进位图。逐段直接混合的话，段与段的交界处会被叠两次、出现亮珠。
struct Canvas<'a> {
    buf: &'a mut [u8],
    w: usize,
    h: usize,
    cov: Vec<f32>,
    touched: Vec<u32>,
}

impl<'a> Canvas<'a> {
    fn new(buf: &'a mut [u8], w: usize, h: usize) -> Self {
        Self { buf, w, h, cov: vec![0.0; w * h], touched: Vec::new() }
    }

    #[inline]
    fn stamp(&mut self, x: f64, y: f64, hw: f64) {
        let r = hw + 0.5;
        let (x0, x1) = (((x - r).floor() as i64).max(0), ((x + r).ceil() as i64).min(self.w as i64 - 1));
        let (y0, y1) = (((y - r).floor() as i64).max(0), ((y + r).ceil() as i64).min(self.h as i64 - 1));
        for py in y0..=y1 {
            for px in x0..=x1 {
                let d = ((px as f64 - x).powi(2) + (py as f64 - y).powi(2)).sqrt();
                let c = (hw + 0.5 - d).clamp(0.0, 1.0) as f32;
                if c <= 0.0 {
                    continue;
                }
                let k = py as usize * self.w + px as usize;
                if self.cov[k] == 0.0 {
                    self.touched.push(k as u32);
                }
                if c > self.cov[k] {
                    self.cov[k] = c;
                }
            }
        }
    }

    /// 画一条折线进覆盖缓冲（不混合）。`phase` 是已走过的弧长，用来延续虚线相位。
    fn trace(&mut self, pts: &[(f64, f64)], hw: f64, dash: Option<(f64, f64)>) {
        let m = 2.0 + hw;
        let (xmin, xmax, ymin, ymax) = (-m, self.w as f64 - 1.0 + m, -m, self.h as f64 - 1.0 + m);
        let mut phase = 0.0f64;
        for seg in pts.windows(2) {
            let ((x0, y0), (x1, y1)) = (seg[0], seg[1]);
            let (dx, dy) = (x1 - x0, y1 - y0);
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-9 {
                continue;
            }
            // Liang-Barsky 裁剪到视口：放大后单段可能长达数万像素，不裁剪会白跑
            let (mut t0, mut t1) = (0.0f64, 1.0f64);
            let mut ok = true;
            for (p, q) in [(-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)] {
                if p == 0.0 {
                    if q < 0.0 {
                        ok = false;
                        break;
                    }
                } else {
                    let r = q / p;
                    if p < 0.0 {
                        t0 = t0.max(r);
                    } else {
                        t1 = t1.min(r);
                    }
                }
            }
            if ok && t0 <= t1 {
                let n = (((t1 - t0) * len / 0.5).ceil() as usize).max(1);
                for s in 0..=n {
                    let t = t0 + (t1 - t0) * s as f64 / n as f64;
                    if let Some((on, off)) = dash {
                        // 虚线相位用未裁剪的弧长，保证平移 / 缩放时虚线不乱跳
                        if (phase + t * len).rem_euclid(on + off) > on {
                            continue;
                        }
                    }
                    self.stamp(x0 + dx * t, y0 + dy * t, hw);
                }
            }
            phase += len;
        }
    }

    fn flush(&mut self, rgb: [u8; 3], alpha: f64) {
        for &k in &self.touched {
            let k = k as usize;
            let a = (self.cov[k] as f64 * alpha).clamp(0.0, 1.0);
            let o = k * 4;
            for c in 0..3 {
                self.buf[o + c] = (self.buf[o + c] as f64 * (1.0 - a) + rgb[c] as f64 * a) as u8;
            }
            self.cov[k] = 0.0;
        }
        self.touched.clear();
    }
}

/// 世界坐标 (经度, 纬度) → 纹理像素坐标。线绘制、标注、测试共用这一个函数。
#[inline]
pub fn world_to_px(cam: &Camera, w: usize, h: usize, lon: f64, lat: f64) -> (f64, f64) {
    (cam.px_of_lon(lon, w as f64 * 0.5), cam.py_of_lat(lat, h as f64 * 0.5))
}

/// 把若干 StyledLine 按相机投影画进 RGBA 缓冲区。
pub fn draw_lines(buf: &mut [u8], w: usize, h: usize, cam: &Camera, groups: &[&[StyledLine]]) {
    let mut cv = Canvas::new(buf, w, h);
    let mut scr: Vec<(f64, f64)> = Vec::new();
    for l in groups.iter().flat_map(|g| g.iter()) {
        for shift in [-360.0, 0.0, 360.0] {
            let xa = world_to_px(cam, w, h, l.lon_min + shift, 0.0).0;
            let xb = world_to_px(cam, w, h, l.lon_max + shift, 0.0).0;
            if xb < -6.0 || xa > w as f64 + 6.0 {
                continue;
            }
            // 屏幕空间抽稀：小于 0.6 px 的顶点对形状没有贡献，只会拖慢绘制
            scr.clear();
            for &(lon, lat) in &l.pts {
                let p = world_to_px(cam, w, h, lon + shift, lat);
                match scr.last() {
                    Some(q) if (p.0 - q.0).abs() + (p.1 - q.1).abs() < 0.6 => {}
                    _ => scr.push(p),
                }
            }
            if let (Some(&last), Some(&raw)) = (scr.last(), l.pts.last()) {
                let p = world_to_px(cam, w, h, raw.0 + shift, raw.1);
                if last != p {
                    scr.push(p);
                }
            }
            if scr.len() < 2 {
                continue;
            }
            if l.halo {
                cv.trace(&scr, l.width * 0.5 + 0.9, l.dash);
                cv.flush([0, 0, 0], 0.42 * l.alpha);
            }
            cv.trace(&scr, l.width * 0.5, l.dash);
            cv.flush(l.rgb, l.alpha);
        }
    }
}

/// 连续格点坐标 → (经度, 纬度)。核心网格与显示层网格的行列定义不同，各给一个。
struct GridMap {
    lon0: f64,
    dlon: f64,
    lat0: f64,
    dlat: f64,
}

impl GridMap {
    fn of_core(core: &dyn DynCore) -> Self {
        let (nx, ny) = (core.nx(), core.ny());
        Self {
            lon0: core.lon_col(0),
            dlon: 360.0 / nx as f64,
            lat0: core.lat_row(0),
            dlat: (core.lat_row(ny - 1) - core.lat_row(0)) / (ny - 1) as f64,
        }
    }
    fn of_terrain(t: &Terrain) -> Self {
        let dlon = 360.0 / t.w as f64;
        let dlat = -2.0 * LAT_MAX / t.h as f64;
        Self { lon0: -180.0 + 0.5 * dlon, dlon, lat0: LAT_MAX + 0.5 * dlat, dlat }
    }
    #[inline]
    fn world(&self, fi: f64, fj: f64) -> (f64, f64) {
        (self.lon0 + fi * self.dlon, self.lat0 + fj * self.dlat)
    }
}

fn finite_range(f: &[f64]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// [lo, hi] 内 step 的整数倍。上限 240 条，防止异常场 / 异常 step 把等值线数量炸掉。
fn multiples(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let step = step.max(1e-9);
    let (a, b) = ((lo / step).ceil() as i64, (hi / step).floor() as i64);
    (a..=b).take(240).map(|k| k as f64 * step).collect()
}

/// 并行提取多个等级的等值线并换算到 (经度, 纬度)。
fn trace_levels(
    field: &[f64],
    nx: usize,
    ny: usize,
    levels: &[f64],
    conv: impl Fn(f64, f64) -> (f64, f64) + Sync,
) -> Vec<Vec<Vec<(f64, f64)>>> {
    par_map(levels, |&lv| {
        contour_lines(field, nx, ny, lv)
            .into_iter()
            .map(|pl| pl.into_iter().map(|(a, b)| conv(a, b)).collect())
            .collect()
    })
}

/// 等高线 + 海岸线（显示层 768×384）。`full=false` 时只出 0 m 海岸线。
fn build_elev(t: &Terrain, step: f64, full: bool) -> Vec<StyledLine> {
    let step = step.max(1.0);
    let field: Vec<f64> = t.elev.iter().map(|&e| e as f64).collect();
    let gm = GridMap::of_terrain(t);
    let levels = if full {
        let (lo, hi) = finite_range(&field).unwrap_or((0.0, 0.0));
        multiples(lo, hi, step)
    } else {
        vec![0.0]
    };
    let per = trace_levels(&field, t.w, t.h, &levels, |a, b| gm.world(a, b));
    let mut out = Vec::new();
    for (&lv, lines) in levels.iter().zip(per) {
        let bold = ((lv / step).round() as i64) % 5 == 0;
        // 只描海岸线（`!full`）时底图是 SLP/T2m/降水这类气候图层，上面还压着
        // 暖白 4 hPa 等压线 `[242,238,230]`/1.4。原来海岸线 `[236,240,246]`/1.4
        // 与之几乎同色同宽，赤道陆地多时满屏白线糊在一起，肉眼把海岸线当成碎
        // 等压线。气候图层下改成低对比暗灰细线，只做位置参考。
        //
        // ⚠ 2026-12-25 再降一档：实测 `slp_coast` 证明**订正后的 slp 在海岸
        //   没有台阶**（有符号差均值 +0.08 hPa、57% 同号，基本随机；海岸 |Δslp|
        //   中位 0.62 与陆内 0.42 / 海内 0.44 同量级）。也就是说"等压线沿海岸
        //   断开"是**这条线本身**造成的视觉错觉。暗灰 α0.55/1.0 px 仍在大陆边缘
        //   形成明显分界，这里再压到 α0.32，宽度 0.9，让它退成很淡的位置参考。
        let (rgb, alpha, width) = if lv == 0.0 && !full {
            ([52, 58, 68], 0.32, 0.9)
        } else if lv == 0.0 {
            ([236, 240, 246], 0.9, 1.4)
        } else if lv > 0.0 {
            ([178, 120, 66], if bold { 0.85 } else { 0.5 }, if bold { 1.5 } else { 1.0 })
        } else {
            ([96, 160, 220], if bold { 0.8 } else { 0.45 }, if bold { 1.5 } else { 1.0 })
        };
        for pl in lines {
            out.push(StyledLine::new(pl, rgb, alpha, width));
        }
    }
    out
}

/// 沿折线按弧长（度）等距放置标注锚点。`frac` 错开不同等级的标注位置，避免一排排整齐的"1012"。
fn anchors_along(pts: &[(f64, f64)], text: &str, frac: f64, rgb: [u8; 3], out: &mut Vec<LabelAnchor>) {
    let mut cum = Vec::with_capacity(pts.len());
    let mut total = 0.0;
    cum.push(0.0);
    for w in pts.windows(2) {
        total += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
        cum.push(total);
    }
    if total < 14.0 {
        return;
    }
    let n = ((total / 70.0).floor() as usize).max(1);
    for m in 0..n {
        let s = total * (m as f64 + 0.25 + 0.5 * frac) / n as f64;
        let k = cum.partition_point(|&c| c < s).clamp(1, pts.len() - 1);
        let t = ((s - cum[k - 1]) / (cum[k] - cum[k - 1]).max(1e-12)).clamp(0.0, 1.0);
        let (a, b) = (pts[k - 1], pts[k]);
        out.push(LabelAnchor {
            lon: a.0 + (b.0 - a.0) * t,
            lat: a.1 + (b.1 - a.1) * t,
            text: text.to_string(),
            sub: None,
            kind: LabelKind::Isobar,
            rgb,
        });
    }
}

/// 局部极值（高压 / 低压中心）：在 (2r+1)² 窗口里最大 / 最小，且比窗口均值突出 ≥ prom。
/// 返回 (列, 行, 是否高压)，按突出度取前 `cap` 个，并剔除彼此太近的重复点。
pub fn find_extremes(f: &[f64], nx: usize, ny: usize, prom: f64, cap: usize) -> Vec<(usize, usize, bool)> {
    let r = (nx / 32).max(3) as i64;
    let mut cand: Vec<(f64, usize, usize, bool)> = Vec::new();
    for j in 3..ny.saturating_sub(3) {
        for i in 0..nx {
            let v = f[j * nx + i];
            if !v.is_finite() {
                continue;
            }
            let (mut mx, mut mn, mut sum, mut cnt) = (f64::NEG_INFINITY, f64::INFINITY, 0.0, 0.0);
            for dj in -r..=r {
                let jj = (j as i64 + dj).clamp(0, ny as i64 - 1) as usize;
                for di in -r..=r {
                    let u = f[jj * nx + (i as i64 + di).rem_euclid(nx as i64) as usize];
                    if u.is_finite() {
                        mx = mx.max(u);
                        mn = mn.min(u);
                        sum += u;
                        cnt += 1.0;
                    }
                }
            }
            let mean = sum / cnt;
            if v >= mx && v - mean >= prom {
                cand.push((v - mean, i, j, true));
            } else if v <= mn && mean - v >= prom {
                cand.push((mean - v, i, j, false));
            }
        }
    }
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut out: Vec<(usize, usize, bool)> = Vec::new();
    for (_, i, j, high) in cand {
        let near = out.iter().any(|&(oi, oj, oh)| {
            let di = (i as i64 - oi as i64).rem_euclid(nx as i64);
            let di = di.min(nx as i64 - di);
            oh == high && di.max((j as i64 - oj as i64).abs()) < 2 * r
        });
        if !near && out.iter().filter(|o| o.2 == high).count() < cap {
            out.push((i, j, high));
        }
    }
    out
}

/// 上采样倍数。209 km 格距下 4 倍已足够平滑，再高只增加提取耗时。
const UP: usize = 4;

type Traced = Vec<Vec<Vec<(f64, f64)>>>;

/// 模式网格场 → 上采样 → 逐级提取。`pick` 根据上采样后的 (min, max) 决定等级。
fn field_levels(core: &dyn DynCore, f: &[f64], pick: impl Fn(f64, f64) -> Vec<f64>) -> (Vec<f64>, Traced) {
    let (nx, ny) = (core.nx(), core.ny());
    let (u, ux, uy) = upsample(f, nx, ny, UP);
    let Some((lo, hi)) = finite_range(&u) else { return (Vec::new(), Vec::new()) };
    let levels = pick(lo, hi);
    let gm = GridMap::of_core(core);
    let per = trace_levels(&u, ux, uy, &levels, |a, b| gm.world(a / UP as f64, b / UP as f64));
    (levels, per)
}

/// 等压线 + 沿线气压标注锚点 + H/L 极值锚点。
///
/// 折线的实际长度（km）。按球面近似：1° 纬度 ≈ 111.2 km，1° 经度 ≈ 111.2·cosφ km。
///
/// ⚠ 不能直接数"度"：在 70°N 处 1° 经度只有 38 km，而赤道有 111 km。
///   用度数做阈值会把极区真实等压线误删、却放过热带的假碎环。
fn polyline_km(pts: &[(f64, f64)]) -> f64 {
    let mut s = 0.0;
    for w in pts.windows(2) {
        let dlat = w[1].1 - w[0].1;
        let mut dlon = w[1].0 - w[0].0;
        // 跨反经线时取短弧
        if dlon > 180.0 {
            dlon -= 360.0;
        } else if dlon < -180.0 {
            dlon += 360.0;
        }
        let mlat = 0.5 * (w[0].1 + w[1].1);
        let dx = dlon * 111.2 * mlat.to_radians().cos();
        let dy = dlat * 111.2;
        s += (dx * dx + dy * dy).sqrt();
    }
    s
}

/// 最小等压线长度（km）：短于此的碎环当成格点噪声丢掉。
///
/// 一个模式格约 200 km，`UP=4` 上采样后插值出来的假闭环通常只有 1–2 个格宽。
/// 取 300 km（≈1.5 格）只删掉亚格尺度的小圈，不动任何真实天气系统
/// （最小的热带低压闭合等压线也有 ~500 km 直径）。可用 `WX_ISOBAR_MIN_KM` 覆盖，
/// `0` = 不滤（A/B 对照用）。
fn isobar_min_km() -> f64 {
    std::env::var("WX_ISOBAR_MIN_KM")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(300.0)
}

/// 终末地风格（2026-11-14）：
///   · **主等值线（每 20 hPa）用信号黄 `#FFFA00` 且最粗** —— 一眼抓住气压场骨架；
///   · 次等值线（每 4 hPa）用暖白；
///   · 其余用冷白、更淡，退到背景里。
/// 原来三级全用 `[250,250,250]`，只靠粗细区分，压在卫星云图上几乎分不出主次。
fn build_isobars(core: &dyn DynCore, step: f64) -> (Vec<StyledLine>, Vec<LabelAnchor>) {
    let Some(slp) = core.slp_hpa() else { return (Vec::new(), Vec::new()) };
    let step = step.max(0.5);
    let min_km = isobar_min_km();
    let (levels, per) = field_levels(core, slp, |lo, hi| multiples(lo, hi, step));
    let (mut lines, mut anchors) = (Vec::new(), Vec::new());
    let mut dropped = 0usize;
    for (&lv, pls) in levels.iter().zip(per) {
        let li = lv.round() as i64;
        let key = li % 20 == 0;
        let bold = li % 4 == 0;
        // 三档：主（信号黄）/ 次（暖白）/ 底（冷白）
        let (rgb, alpha, width, label_rgb) = if key {
            ([0xFF, 0xFA, 0x00], 1.0, 2.1, [0xFF, 0xFA, 0x00])
        } else if bold {
            ([0xF2, 0xEE, 0xE6], 0.95, 1.4, [0xF2, 0xEE, 0xE6])
        } else {
            ([0xCF, 0xD8, 0xE4], 0.55, 1.0, [0xCF, 0xD8, 0xE4])
        };
        let frac = (li.rem_euclid(100)) as f64 / 100.0;
        for pl in pls {
            // 碎环过滤：只对**闭合**小圈下手。开放折线常是跨反经线/跨图边的
            // 正常断段，删了会让等压线断开，所以不做长度过滤。
            let closed = pl.len() >= 4 && {
                let (a, b) = (pl[0], pl[pl.len() - 1]);
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
            };
            if min_km > 0.0 && closed && polyline_km(&pl) < min_km {
                dropped += 1;
                continue;
            }
            if bold {
                anchors_along(&pl, &format!("{li}"), frac, label_rgb, &mut anchors);
            }
            lines.push(StyledLine::new(pl, rgb, alpha, width).with_halo());
        }
    }
    if dropped > 0 && std::env::var("WX_ISOBAR_DEBUG").is_ok() {
        eprintln!("[isobar] 丢弃 {dropped} 个 <{min_km:.0} km 的碎环");
    }
    let (nx, ny) = (core.nx(), core.ny());
    for (i, j, high) in find_extremes(slp, nx, ny, 2.0, 8) {
        anchors.push(LabelAnchor {
            lon: core.lon_col(i),
            lat: core.lat_row(j),
            text: if high { "H" } else { "L" }.to_string(),
            sub: Some(format!("{:.0}", slp[j * nx + i])),
            kind: if high { LabelKind::High } else { LabelKind::Low },
            // H/L 也收进信号色系：高压=信号黄，低压=alert 红。
            // 原来是蓝/橙，与主线的黄不成体系。
            rgb: if high { [0xFF, 0xFA, 0x00] } else { [0xF6, 0x2A, 0x2A] },
        });
    }
    (lines, anchors)
}

/// 等降水量线：固定阈值，颜色随量级加深。
fn build_isohyets(core: &dyn DynCore) -> Vec<StyledLine> {
    let Some(p) = core.precip_mm_day() else { return Vec::new() };
    const LV: [(f64, [u8; 3]); 5] = [
        (1.0, [128, 214, 120]),
        (2.0, [60, 196, 150]),
        (5.0, [48, 156, 232]),
        (10.0, [78, 98, 240]),
        (20.0, [176, 76, 232]),
    ];
    let (levels, per) = field_levels(core, p, |lo, hi| {
        LV.iter().map(|l| l.0).filter(|&v| v > lo && v < hi).collect()
    });
    let mut out = Vec::new();
    for (&lv, pls) in levels.iter().zip(per) {
        let rgb = LV.iter().find(|l| l.0 == lv).map(|l| l.1).unwrap_or([255, 255, 255]);
        for pl in pls {
            out.push(StyledLine::new(pl, rgb, 0.95, 1.2).with_halo());
        }
    }
    out
}

/// 等温线：每 5°C 一条，0°C 线加粗成白色。
fn build_isotherms(core: &dyn DynCore) -> Vec<StyledLine> {
    let Some(t) = core.t2m_c() else { return Vec::new() };
    let (levels, per) = field_levels(core, t, |lo, hi| multiples(lo, hi, 5.0));
    let mut out = Vec::new();
    for (&lv, pls) in levels.iter().zip(per) {
        let (rgb, alpha, width) = if lv == 0.0 {
            ([255, 255, 255], 1.0, 2.0)
        } else if lv < 0.0 {
            ([130, 176, 255], 0.75, 1.0)
        } else {
            ([255, 150, 96], 0.75, 1.0)
        };
        for pl in pls {
            out.push(StyledLine::new(pl, rgb, alpha, width).with_halo());
        }
    }
    out
}

/// 锋面（front）识别 —— **脊线检测**，不是等值线圈。
///
/// ## 为什么不能用 `|∇T|` 的等值线
///
/// 2026-11-15 用户指出："锋面怎么可能构成一个闭合曲线"。第一版把温度梯度模长
/// `|∇T|` 直接当标量场取等值线，画出来必然是一圈圈**闭合轮廓**（圈住梯度大区）。
/// 但锋面在几何上是一条**脊线**（开放曲线），不是包围圈。
///
/// ## 正确做法：热锋参数 TFP（Renard & Clarke 1965，业务标准）
///
/// ```text
/// n̂   = ∇S / |∇S|          锋面法向（指向暖侧）
/// TFP = −n̂ · ∇|∇S|          |∇S| 沿法向的变化率
/// ```
///
/// `TFP = 0` 处 `|∇S|` 沿法向取极值 → 正是锋区中心线，所以 **TFP 零线**是
/// 沿脊走的开放曲线。`|∇S|` 的强度只做事后门限（沿线峰值），不参与场构造，
/// 否则强梯度区的边界本身会跨过零线、又长出一圈伪闭合线。
///
/// ## 标量场 S 选什么：**低层位温**，不是地表温度
///
/// 这是第二个坑，2026-11-15 在真实 M4 上按模式日 1/2/3/4/6 扫出来的：
///
/// | 标量场 | 开放锋带 | 闭合团块 |
/// |---|---|---|
/// | 地表 T2m | 1–4 条 | 3–4 条，最长 225 格 |
/// | 低层 θ（σ 0.79–0.96 平均）| **5–6 条** | **0–2 条** |
///
/// 地表温度由海陆热力差异主导，TFP 零线于是严丝合缝地描着海岸线和山地；
/// 位温是气团属性，沿等熵面移动守恒，锋带才连续。内核通过
/// `DynCore::front_scalar()` 提供该场（`Climate::front_th`）。
///
/// 冷/暖按温度平流 `−V⃗·∇S` 的符号（暖平流 → 暖锋，冷平流 → 冷锋），
/// 先在 3×3 上平滑，避免符号在锋带内逐格翻转把一条锋带切碎。
///
/// 兜底：即便标量场选对了，个别时刻仍可能出现闭合环。最后按首尾点重合
/// 丢弃它们 —— 锋面**必须**是开放曲线。
fn build_fronts(core: &dyn DynCore) -> Vec<StyledLine> {
    let Some(s) = core.front_scalar() else {
        return Vec::new();
    };
    let (nx, ny) = (core.nx(), core.ny());
    let nxy = nx * ny;
    if s.len() != nxy {
        return Vec::new();
    }
    let wu = core.wind_u();
    let wv = core.wind_v();
    if wu.len() != nxy || wv.len() != nxy {
        return Vec::new();
    }
    let mut t = s.to_vec();
    if !t.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }

    // ---------- 1) 平滑 + 梯度（格点单位） ----------
    // 粗网格逐格差分会带高频噪声，先 3 遍 1-2-1 平滑；|∇S| 再平滑 2 遍，
    // 让锋带成为一条连续脊而不是碎点。
    fn smooth(a: &mut [f64], nx: usize, ny: usize) {
        let src = a.to_vec();
        for j in 0..ny {
            for i in 0..nx {
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                a[j * nx + i] =
                    0.25 * src[j * nx + im] + 0.5 * src[j * nx + i] + 0.25 * src[j * nx + ip];
            }
        }
        let src = a.to_vec();
        for j in 0..ny {
            let jp = (j + 1).min(ny - 1);
            let jm = j.saturating_sub(1);
            for i in 0..nx {
                a[j * nx + i] =
                    0.25 * src[jm * nx + i] + 0.5 * src[j * nx + i] + 0.25 * src[jp * nx + i];
            }
        }
    }
    for _ in 0..3 {
        smooth(&mut t, nx, ny);
    }
    let mut gx = vec![0.0f64; nxy];
    let mut gy = vec![0.0f64; nxy];
    for j in 0..ny {
        let jp = (j + 1).min(ny - 1);
        let jm = j.saturating_sub(1);
        for i in 0..nx {
            let k = j * nx + i;
            let ip = (i + 1) % nx;
            let im = (i + nx - 1) % nx;
            gx[k] = (t[j * nx + ip] - t[j * nx + im]) * 0.5;
            gy[k] = (t[jp * nx + i] - t[jm * nx + i]) * 0.5;
        }
    }
    let mut gmod: Vec<f64> = (0..nxy).map(|k| (gx[k] * gx[k] + gy[k] * gy[k]).sqrt()).collect();
    for _ in 0..2 {
        smooth(&mut gmod, nx, ny);
    }

    // ---------- 2) 纬度带掩膜 ----------
    // 极区（|lat|>62°）是模式滤波边界，强梯度是数值产物；热带（<12°）冷暖
    // 空气不交汇，本来没有锋。只用于事后过滤，不参与场构造。
    let lat_of_row = |j: usize| -> f64 {
        if ny <= 1 {
            0.0
        } else {
            let l0 = core.lat_row(0);
            let l1 = core.lat_row(ny - 1);
            l0 + (l1 - l0) * (j as f64 / (ny - 1) as f64)
        }
    };
    let mut in_band = vec![false; ny];
    for (j, v) in in_band.iter_mut().enumerate() {
        *v = (12.0..=62.0).contains(&lat_of_row(j).abs());
    }

    // ---------- 3) 强梯度门限（事后用，不进场） ----------
    let mut sorted: Vec<f64> = gmod.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return Vec::new();
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = sorted[(sorted.len() as f64 * 0.85) as usize].max(1e-6);

    // ---------- 4) TFP = −n̂ · ∇|∇S|（全网格） ----------
    // ⚠ 三个坑都实测踩过：
    // ① 非锋区填 NaN：`contour_lines` 把含 NaN 的格判为无效，散布的有效点
    //    → 一条零线都穿不出来。
    // ② 填常数大值：锋区边界跨过零线 → 沿每个锋区轮廓长出一圈伪闭合线。
    // ③ 初始化为 0.0：0 恰等于取线阈值，`v == level` 被归入低于侧 → 整片
    //    非锋区贴着阈值 → 大量退化边 → 拼不出线。
    // 所以对**每个**格算真实值（乘 |∇S| 使弱区自然很小），场连续由物理保证。
    let mut tfp = vec![0.0f64; nxy];
    for k in 0..nxy {
        if gmod[k] < 1e-12 {
            continue;
        }
        let (i, j) = (k % nx, k / nx);
        let ip = (i + 1) % nx;
        let im = (i + nx - 1) % nx;
        let jp = (j + 1).min(ny - 1);
        let jm = j.saturating_sub(1);
        let dgx = (gmod[j * nx + ip] - gmod[j * nx + im]) * 0.5;
        let dgy = (gmod[jp * nx + i] - gmod[jm * nx + i]) * 0.5;
        let (ux, uy) = (gx[k] / gmod[k], gy[k] / gmod[k]);
        tfp[k] = -(ux * dgx + uy * dgy) * gmod[k];
    }

    // ---------- 5) 冷/暖：温度平流（3×3 平滑定符号） ----------
    let mut adv = vec![0.0f64; nxy];
    for k in 0..nxy {
        adv[k] = -(wu[k] * gx[k] + wv[k] * gy[k]);
    }
    let mut adv_s = vec![0.0f64; nxy];
    for j in 0..ny {
        let jp = (j + 1).min(ny - 1);
        let jm = j.saturating_sub(1);
        for i in 0..nx {
            let ip = (i + 1) % nx;
            let im = (i + nx - 1) % nx;
            let mut sum = 0.0;
            let mut n = 0.0;
            for jj in [jm, j, jp] {
                for ii in [im, i, ip] {
                    let a = adv[jj * nx + ii];
                    if a.is_finite() {
                        sum += a;
                        n += 1.0;
                    }
                }
            }
            adv_s[j * nx + i] = if n > 0.0 { sum / n } else { 0.0 };
        }
    }
    let _ = &adv;

    // ---------- 6) 取 TFP = 0 的零线 ----------
    // 闭合环（首尾重合）一律丢弃：锋面是开放曲线，这是用户的明确要求。
    let gm_map = GridMap::of_core(core);
    const MIN_FRONT_PTS: usize = 6;
    let mut out = Vec::new();
    for pl in contour_lines(&tfp, nx, ny, 0.0) {
        if pl.len() < MIN_FRONT_PTS {
            continue;
        }
        // 沿线最大 |∇S|：太弱说明这条零线落在弱梯度区，是数值噪声不是锋。
        // 这是门限的正确位置 —— 事后过滤，不参与场的构造（见第 4 步）。
        // 注意 `contour_lines` 给的是**连续格点坐标**，取整后查场。
        let cell = |fi: f64, fj: f64| -> usize {
            let i = (fi.round() as i64).rem_euclid(nx as i64) as usize;
            let j = (fj.round() as i64).clamp(0, ny as i64 - 1) as usize;
            j * nx + i
        };
        let peak = pl.iter().map(|&(fi, fj)| gmod[cell(fi, fj)]).fold(0.0f64, f64::max);
        if peak < q {
            continue;
        }
        // 整条线都在纬度带外就丢弃（第 4 步是全网格算的，带外也有零线）
        if pl.iter().all(|&(_, fj)| !in_band[(fj.round() as i64).clamp(0, ny as i64 - 1) as usize]) {
            continue;
        }

        let pts: Vec<(f64, f64)> = pl.iter().map(|&(fi, fj)| gm_map.world(fi, fj)).collect();
        // 闭合判定：首尾点（含跨日期变更线的 δlon 折算）几乎重合 → 闭合环，丢弃
        let (a, b) = (pts[0], pts[pts.len() - 1]);
        let mut dlon = (a.0 - b.0).abs();
        if dlon > 180.0 {
            dlon = 360.0 - dlon;
        }
        if dlon < 1e-6 && (a.1 - b.1).abs() < 1e-6 {
            continue;
        }

        // 按平流符号把折线拆段（冷锋蓝 / 暖锋红）
        let mut run: Vec<(f64, f64)> = Vec::new();
        let mut run_warm: Option<bool> = None;
        let mut flush = |run: &mut Vec<(f64, f64)>, warm: Option<bool>| {
            if run.len() >= MIN_FRONT_PTS {
                let (rgb, alpha, width) = if warm.unwrap_or(true) {
                    ([255, 90, 90], 0.95, 2.2)
                } else {
                    ([80, 160, 255], 0.95, 2.2)
                };
                out.push(StyledLine::new(std::mem::take(run), rgb, alpha, width).with_halo());
            } else {
                run.clear();
            }
        };
        for (&(fi, fj), &p) in pl.iter().zip(pts.iter()) {
            let warm = adv_s[cell(fi, fj)] >= 0.0;
            match run_warm {
                Some(w) if w != warm => {
                    // 符号翻转：上色收尾，新段带上衔接点
                    let last = run.last().copied();
                    flush(&mut run, Some(w));
                    if let Some(pp) = last {
                        run.push(pp);
                    }
                    run_warm = Some(warm);
                }
                None => run_warm = Some(warm),
                _ => {}
            }
            run.push(p);
        }
        if let Some(w) = run_warm {
            flush(&mut run, Some(w));
        }
    }
    out
}
/// 经纬网 / 赤道回归线极圈 / 太阳直射纬度线（后三者的位置取决于季节，每次渲染现算，很便宜）。
fn build_misc(o: &OverlayOpts, season: Option<SeasonInfo>) -> (Vec<StyledLine>, Vec<LabelAnchor>) {
    let tilt = season.map(|s| s.tilt_deg).unwrap_or(23.44);
    let (mut lines, mut anchors) = (Vec::new(), Vec::new());
    // 横线从 -180 画到 180，靠 draw_lines 的 ±360 副本在左右接上
    let hline = |lat: f64| vec![(-180.0, lat), (180.0, lat)];
    if o.graticule {
        for m in -6..6 {
            let lon = m as f64 * 30.0;
            lines.push(StyledLine::new(vec![(lon, -LAT_MAX), (lon, LAT_MAX)], [176, 186, 206], 0.3, 1.0));
        }
        for p in [-75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0] {
            lines.push(StyledLine::new(hline(p), [176, 186, 206], 0.3, 1.0));
        }
    }
    if o.parallels {
        let mut add = |lat: f64, rgb: [u8; 3], dash: bool, name: &str| {
            let mut l = StyledLine::new(hline(lat), rgb, 0.85, 1.1).with_halo();
            if dash {
                l = l.dashed(7.0, 5.0);
            }
            lines.push(l);
            let hemi = if lat >= 0.0 { "N" } else { "S" };
            let text = if lat == 0.0 { format!("{name} 0°") } else { format!("{name} {:.1}°{hemi}", lat.abs()) };
            anchors.push(LabelAnchor { lon: 0.0, lat, text, sub: None, kind: LabelKind::EdgeLeft, rgb });
        };
        add(0.0, [255, 255, 255], false, "赤道");
        add(tilt, [255, 190, 80], true, "北回归线");
        add(-tilt, [255, 190, 80], true, "南回归线");
        add(90.0 - tilt, [150, 206, 255], true, "北极圈");
        add(tilt - 90.0, [150, 206, 255], true, "南极圈");
    }
    if o.subsolar {
        if let Some(s) = season {
            let d = s.declination_deg;
            lines.push(StyledLine::new(hline(d), [255, 122, 26], 1.0, 1.7).dashed(10.0, 6.0).with_halo());
            anchors.push(LabelAnchor {
                lon: 0.0,
                lat: d,
                text: format!("太阳直射 {:.1}°{}", d.abs(), if d >= 0.0 { "N" } else { "S" }),
                sub: None,
                kind: LabelKind::EdgeRight,
                rgb: [255, 122, 26],
            });
        }
    }
    // 晨昏线不在这里算：它跟着太阳走（直射经度一天 360°），必须每帧现算，
    // 见 `terminator_lines`。放进这个 0.25 模式日一批的静态缓存会整条线跳 90°。
    (lines, anchors)
}

/// 晨昏线（昼夜分界）：太阳高度角 = 0 的大圆，**按当前太阳位置现算**。
///
/// 为什么单独一条路径：`build_misc` 的结果被塞进"每 0.25 模式日一批"的静态
/// 场景缓存（`SceneCache`）。太阳直射经度一天走 360°，按批次更新等于每 12 秒
/// 整条线猛跳 90° —— 用户看到的就是晨昏线"一卡一卡"。它必须每帧重算。
///
/// 几何用三维大圆参数化而不是"每纬度解经度"：后者在 |tanφ·tanδ| > 1 的纬度
/// 无解（极昼/极夜），跨极点时还会在图上连出一条横贯全图的假线。
///
/// 构造：晨昏线平面法向 = 太阳方向单位矢量
///   `n = (cosδ cosλs, cosδ sinλs, sinδ)`
/// 取与之垂直的两个单位矢量 e1、e2，`p(t) = e1 cos t + e2 sin t` 即整条大圆。
/// 只画 `|lat| ≤ LAT_MAX` 的部分，超出处断开（不连假线）。
pub fn terminator_lines(decl_deg: f64, sun_lon_deg: f64) -> Vec<StyledLine> {
    use std::f64::consts::PI;
    let (del, lam) = (decl_deg.to_radians(), sun_lon_deg.to_radians());
    let n = [del.cos() * lam.cos(), del.cos() * lam.sin(), del.sin()];
    // e1：北极方向的单位矢量去掉 n 分量后归一（太阳不在极点时必然可行）
    let up = [0.0, 0.0, 1.0];
    let d1 = up[0] * n[0] + up[1] * n[1] + up[2] * n[2];
    let mut e1 = [up[0] - d1 * n[0], up[1] - d1 * n[1], up[2] - d1 * n[2]];
    let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    if l1 < 1e-9 {
        // 太阳正对极点（δ=±90°）：此时晨昏线与赤道重合，用 x 轴兜底
        e1 = [1.0, 0.0, 0.0];
    } else {
        e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    }
    // e2 = n × e1（与两者都垂直）
    let e2 = [
        n[1] * e1[2] - n[2] * e1[1],
        n[2] * e1[0] - n[0] * e1[2],
        n[0] * e1[1] - n[1] * e1[0],
    ];
    let lat_max = LAT_MAX.to_radians().sin();
    // 采样一整圈（720 段 = 0.5°），遇到越界纬度就切段，避免跨极假线
    let steps = 720;
    let mut lines: Vec<StyledLine> = Vec::new();
    let mut run: Vec<(f64, f64)> = Vec::new();
    let flush = |run: &mut Vec<(f64, f64)>, lines: &mut Vec<StyledLine>| {
        if run.len() >= 2 {
            // 跨反子午线时经度会从 +180 跳到 −180，画线会横穿全图 —— 在跳变处切断
            let mut seg: Vec<(f64, f64)> = Vec::with_capacity(run.len());
            for &(lon, lat) in run.iter() {
                if let Some(&(plon, _)) = seg.last() {
                    if (lon - plon).abs() > 180.0 {
                        if seg.len() >= 2 {
                            lines.push(
                                StyledLine::new(seg.clone(), [140, 190, 255], 0.95, 1.6)
                                    .with_halo(),
                            );
                        }
                        seg.clear();
                    }
                }
                seg.push((lon, lat));
            }
            if seg.len() >= 2 {
                lines.push(StyledLine::new(seg, [140, 190, 255], 0.95, 1.6).with_halo());
            }
        }
        run.clear();
    };
    for k in 0..=steps {
        let t = 2.0 * PI * k as f64 / steps as f64;
        let p = [
            e1[0] * t.cos() + e2[0] * t.sin(),
            e1[1] * t.cos() + e2[1] * t.sin(),
            e1[2] * t.cos() + e2[2] * t.sin(),
        ];
        if p[2].abs() > lat_max {
            flush(&mut run, &mut lines);
            continue;
        }
        let lat = p[2].clamp(-1.0, 1.0).asin().to_degrees();
        let lon = p[1].atan2(p[0]).to_degrees();
        run.push((lon, lat));
    }
    flush(&mut run, &mut lines);
    lines
}

fn label_extent(a: &LabelAnchor) -> (f32, f32) {
    match a.kind {
        LabelKind::High | LabelKind::Low => (22.0, 32.0),
        _ => {
            let w: f32 = a.text.chars().map(|c| if c.is_ascii() { 7.2 } else { 13.0 }).sum();
            (w + 8.0, 15.0)
        }
    }
}

/// 把世界坐标锚点投影到纹理像素，并剔除重叠。H/L 优先，其次边缘标注，最后等压线数值。
/// 经度补 ±360 副本；贴近纹理边缘 10 px 内的标注丢弃（会被裁掉半截）。
pub fn project_labels(anchors: &[LabelAnchor], cam: &Camera, w: usize, h: usize) -> Vec<MapLabel> {
    let prio = |k: LabelKind| match k {
        LabelKind::High | LabelKind::Low => 0,
        LabelKind::EdgeLeft | LabelKind::EdgeRight => 1,
        LabelKind::Isobar => 2,
    };
    let mut order: Vec<&LabelAnchor> = anchors.iter().collect();
    order.sort_by_key(|a| prio(a.kind));
    // 已放置标注的包围盒 (cx, cy, 半宽, 半高)
    let mut boxes: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut out = Vec::new();
    for a in order {
        let (bw, bh) = label_extent(a);
        let shifts: &[f64] = match a.kind {
            LabelKind::EdgeLeft | LabelKind::EdgeRight => &[0.0],
            _ => &[-360.0, 0.0, 360.0],
        };
        for &s in shifts {
            let (px, py) = world_to_px(cam, w, h, a.lon + s, a.lat);
            let (x, y, cx, cy) = match a.kind {
                LabelKind::EdgeLeft => (8.0f32, py as f32 - 2.0, 8.0 + bw / 2.0, py as f32 - 2.0 - bh / 2.0),
                LabelKind::EdgeRight => (w as f32 - 8.0, py as f32 - 2.0, w as f32 - 8.0 - bw / 2.0, py as f32 - 2.0 - bh / 2.0),
                _ => (px as f32, py as f32, px as f32, py as f32),
            };
            let inside = match a.kind {
                LabelKind::EdgeLeft | LabelKind::EdgeRight => y > bh && y < h as f32 - 2.0,
                _ => cx > 10.0 + bw / 2.0 && cx < w as f32 - 10.0 - bw / 2.0 && cy > 10.0 + bh / 2.0 && cy < h as f32 - 10.0 - bh / 2.0,
            };
            if !inside {
                continue;
            }
            let hit = boxes.iter().any(|b| (cx - b.0).abs() < bw / 2.0 + b.2 + 3.0 && (cy - b.1).abs() < bh / 2.0 + b.3 + 3.0);
            if hit {
                continue;
            }
            boxes.push((cx, cy, bw / 2.0, bh / 2.0));
            out.push(MapLabel { x, y, text: a.text.clone(), sub: a.sub.clone(), kind: a.kind, rgb: a.rgb });
        }
    }
    out
}

/// 缓存失效戳。epoch = 气候场刷新批次（内核每 0.25 模式日换一批），core_gen = 内核切换 / 重置计数，
/// terrain_rev = 地形改动计数。
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Stamp {
    pub epoch: i64,
    pub core_gen: u32,
    pub terrain_rev: u32,
}

/// 等值线缓存：只在对应输入变化时重算，相机移动只重投影。
#[derive(Default)]
pub struct OverlayCache {
    elev: Vec<StyledLine>,
    elev_key: Option<(u32, bool, u64)>,
    isobar: Vec<StyledLine>,
    anchors: Vec<LabelAnchor>,
    isobar_key: Option<(i64, u32, u64)>,
    isohyet: Vec<StyledLine>,
    isohyet_key: Option<(i64, u32)>,
    isotherm: Vec<StyledLine>,
    isotherm_key: Option<(i64, u32)>,
    front: Vec<StyledLine>,
    front_key: Option<(i64, u32)>,
}

impl OverlayCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn isobar_lines(&self) -> &[StyledLine] {
        &self.isobar
    }
    pub fn anchors(&self) -> &[LabelAnchor] {
        &self.anchors
    }
    pub fn front_count(&self) -> usize {
        self.front.len()
    }

    /// 按开关与戳决定是否重算。关掉的线型会清空，下次打开必然重算。
    pub fn update(&mut self, core: &dyn DynCore, terrain: &Terrain, st: Stamp, o: &OverlayOpts) {
        if o.elev || o.coast {
            let key = (st.terrain_rev, o.elev, o.elev_step.to_bits());
            if self.elev_key != Some(key) {
                self.elev = build_elev(terrain, o.elev_step, o.elev);
                self.elev_key = Some(key);
            }
        } else {
            self.elev.clear();
            self.elev_key = None;
        }
        let climate = core.has_climate();
        if o.isobar && climate {
            let key = (st.epoch, st.core_gen, o.isobar_step.to_bits());
            if self.isobar_key != Some(key) {
                let (l, a) = build_isobars(core, o.isobar_step);
                self.isobar = l;
                self.anchors = a;
                self.isobar_key = Some(key);
            }
        } else {
            self.isobar.clear();
            self.anchors.clear();
            self.isobar_key = None;
        }
        if o.isohyet && climate {
            if self.isohyet_key != Some((st.epoch, st.core_gen)) {
                self.isohyet = build_isohyets(core);
                self.isohyet_key = Some((st.epoch, st.core_gen));
            }
        } else {
            self.isohyet.clear();
            self.isohyet_key = None;
        }
        if o.isotherm && climate {
            if self.isotherm_key != Some((st.epoch, st.core_gen)) {
                self.isotherm = build_isotherms(core);
                self.isotherm_key = Some((st.epoch, st.core_gen));
            }
        } else {
            self.isotherm.clear();
            self.isotherm_key = None;
        }
        if o.front && climate {
            if self.front_key != Some((st.epoch, st.core_gen)) {
                self.front = build_fronts(core);
                self.front_key = Some((st.epoch, st.core_gen));
            }
        } else {
            self.front.clear();
            self.front_key = None;
        }
    }

    /// 画线进位图，返回投影好的标注。必须先 `update`。
    pub fn render(
        &self,
        buf: &mut [u8],
        w: usize,
        h: usize,
        cam: &Camera,
        season: Option<SeasonInfo>,
        o: &OverlayOpts,
    ) -> Vec<MapLabel> {
        let (misc, misc_anchors) = build_misc(o, season);
        // 自下而上：等高线 → 等降水量 → 等温 → 等压 → 经纬网 / 回归线 / 直射线
        draw_lines(buf, w, h, cam, &[&self.elev, &self.isohyet, &self.isotherm, &self.isobar, &self.front, &misc]);
        let mut all: Vec<LabelAnchor> = self.anchors.clone();
        all.extend(misc_anchors);
        project_labels(&all, cam, w, h)
    }
}

/// 图层是否为"气候底图"（需要单独描海岸线）。
pub fn wants_coast(layer: Layer) -> bool {
    matches!(layer, Layer::T2m | Layer::Slp | Layer::Precip | Layer::Climate)
}

// ---------------------------------------------------------------- 矢量绘制
//
// 为什么要有这一层（2026-11-14）：
// 等值线原来栅格化进 1024×576 的纹理，再被拉伸到窗口尺寸显示。实测纹理
// 757×576 → 显示约 1000×760，**放大 1.32 倍**，细线必然发虚、有像素感。
// 提高纹理分辨率只是把问题推后（还更慢），根子是"线不该进位图"。
//
// 矢量路径：把 (lon,lat) 折线投影到**屏幕坐标**，交给 egui painter 直接画。
// 好处：线宽恒为屏幕物理像素，任何缩放下都锐利；不需要为缩放重算纹理
// （拖动时线条跟着走，天然跟手）；与文字标注同一坐标系，永远对得上。
//
// ⚠ 本模块属于库层，不依赖 egui（Cargo.toml 里 eframe 只给 bin 用）。
//   所以这里用 (f32, f32) 表示屏幕点，前端再转成 egui::Pos2。

/// 一条已投影到**屏幕坐标**的折线。
pub struct ScreenLine {
    pub pts: Vec<(f32, f32)>,
    pub rgb: [u8; 3],
    pub alpha: f64,
    /// 屏幕像素线宽
    pub width: f32,
    pub dash: Option<(f32, f32)>,
    pub halo: bool,
}

/// 投影用的一次性配置。
pub struct ProjectCfg {
    /// 世界坐标 → 屏幕坐标
    pub to_screen: Box<dyn Fn(f64, f64) -> (f32, f32)>,
    /// 绘制区域（顺便剔视野外的线）
    pub clip: (f32, f32, f32, f32),
    /// 线宽缩放：纹理→屏幕的放大倍数，用来保持视觉线宽一致
    pub width_scale: f32,
}

impl ProjectCfg {
    fn inside(&self, x: f32) -> bool {
        x > self.clip.0 - 8.0 && x < self.clip.2 + 8.0
    }
}

/// 把一组折线投影成屏幕折线。
pub fn project_lines(groups: &[&[StyledLine]], cfg: &ProjectCfg) -> Vec<ScreenLine> {
    let mut out = Vec::new();
    for l in groups.iter().flat_map(|g| g.iter()) {
        for shift in [-360.0f64, 0.0, 360.0] {
            let a = (cfg.to_screen)(l.lon_min + shift, 0.0);
            let b = (cfg.to_screen)(l.lon_max + shift, 0.0);
            // 粗筛：整条线都在画布左/右侧之外就跳过
            if !cfg.inside(b.0) && !cfg.inside(a.0) {
                continue;
            }
            let mut pts: Vec<(f32, f32)> = Vec::with_capacity(l.pts.len());
            for &(lon, lat) in &l.pts {
                let p = (cfg.to_screen)(lon + shift, lat);
                match pts.last() {
                    // 屏幕空间抽稀：位移不足 0.35 px 的顶点对形状没有贡献
                    Some(q) if (p.0 - q.0).abs() + (p.1 - q.1).abs() < 0.35 => {}
                    _ => pts.push(p),
                }
            }
            if pts.len() < 2 {
                continue;
            }
            out.push(ScreenLine {
                pts,
                rgb: l.rgb,
                alpha: l.alpha,
                width: (l.width as f32 * cfg.width_scale).max(0.8),
                dash: l.dash.map(|(a, b)| (a as f32 * cfg.width_scale, b as f32 * cfg.width_scale)),
                halo: l.halo,
            });
        }
    }
    out
}

impl OverlayCache {
    /// 矢量版：把全部叠加线投影成屏幕折线（不写进纹理）。
    ///
    /// 返回 (屏幕折线, 归位到**世界坐标**的标注锚点)。
    /// 标注锚点保持世界坐标是有意的：前端每帧调用时用当前相机投影，
    /// 于是拖动时标注与线严格同步（纹理路线做不到这点，因为标注走的是
    /// "纹理像素 → 屏幕"的二次换算）。
    pub fn screen_lines(&self, o: &OverlayOpts, season: Option<SeasonInfo>) -> (Vec<StyledLine>, Vec<LabelAnchor>) {
        let (misc, misc_anchors) = build_misc(o, season);
        let mut lines: Vec<StyledLine> = Vec::new();
        for g in [&self.elev, &self.isohyet, &self.isotherm, &self.isobar, &self.front, &misc] {
            lines.extend(g.iter().cloned());
        }
        let mut anchors = self.anchors.clone();
        anchors.extend(misc_anchors);
        (lines, anchors)
    }

    /// 供前端查询"这一帧该画哪些线"，附带缓存键，便于前端判断能否复用投影结果。
    pub fn lines_for(&self, o: &OverlayOpts, season: Option<SeasonInfo>) -> (Vec<StyledLine>, Vec<LabelAnchor>) {
        self.screen_lines(o, season)
    }
}

impl OverlayCache {
    /// 只投影标注、**不画线**（线由前端用矢量路径画）。
    ///
    /// 返回的 MapLabel 的 x/y 是**纹理像素坐标**，供旧路径兼容。
    /// 新前端应改用 `screen_lines()` 拿到世界坐标锚点自行投影。
    pub fn render_no_lines(
        &self,
        _buf: &mut [u8],
        w: usize,
        h: usize,
        cam: &Camera,
        season: Option<SeasonInfo>,
        o: &OverlayOpts,
    ) -> Vec<MapLabel> {
        let (misc, misc_anchors) = build_misc(o, season);
        let mut all: Vec<LabelAnchor> = self.anchors.clone();
        all.extend(misc_anchors);
        project_labels(&all, cam, w, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catmull-Rom 限幅必须压掉过冲，但在光滑单调数据上保持插值精度。
    #[test]
    fn catmull_clamped_kills_overshoot_only() {
        // 噪声场景：两端邻居反向偏，无约束插值会在中段冲出去。
        let (p0, p1, p2, p3) = (1010.0, 1012.4, 1012.6, 1015.0);
        for &t in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let free = catmull(p0, p1, p2, p3, t);
            let cl = catmull_clamped(p0, p1, p2, p3, t);
            assert!(cl >= p1.min(p2) - 1e-12 && cl <= p1.max(p2) + 1e-12, "t={t} 仍过冲: {cl}");
            if free > p1.max(p2) + 1e-9 || free < p1.min(p2) - 1e-9 {
                assert!((cl - free).abs() > 1e-9, "t={t} 应被限幅但没改");
            }
        }
        // 光滑单调数据：端点必须精确命中（不能把线拉偏）
        let (a, b, c, d) = (0.0, 1.0, 2.0, 3.0);
        assert!((catmull_clamped(a, b, c, d, 0.0) - b).abs() < 1e-12);
        assert!((catmull_clamped(a, b, c, d, 1.0) - c).abs() < 1e-12);
        // 中段应接近线性插值（线性数据上 Catmull-Rom 本身精确）
        assert!((catmull_clamped(a, b, c, d, 0.5) - 1.5).abs() < 1e-12);
    }

    /// 上采样输出必须保持量值有界，不产生 NaN / 越界。
    #[test]
    fn upsample_stays_within_data_range() {
        let (nx, ny) = (16usize, 8usize);
        let mut f = vec![0.0f64; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                // 格点尺度噪声 + 大尺度倾斜
                let noise = if (i + j) % 2 == 0 { 0.6 } else { -0.6 };
                f[j * nx + i] = 1000.0 + 10.0 * (j as f64 / ny as f64) + noise;
            }
        }
        let lo = f.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = f.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let (u, ux, uy) = upsample(&f, nx, ny, 4);
        assert_eq!((ux, uy), (nx * 4, (ny - 1) * 4 + 1));
        assert!(u.iter().all(|v| v.is_finite()), "出现非有限值");
        let ulo = u.iter().cloned().fold(f64::INFINITY, f64::min);
        let uhi = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // 限幅保证插值不超出原始数据范围（允许 1e-9 的浮点余量）
        assert!(ulo >= lo - 1e-9, "下越界 {ulo} < {lo}");
        assert!(uhi <= hi + 1e-9, "上越界 {uhi} > {hi}");
    }

    /// 碎环过滤用球面真实长度，极区不能被高估。
    #[test]
    fn polyline_km_handles_latitude_and_antimeridian() {
        // 赤道 1° 经度 ≈ 111.2 km
        let eq = polyline_km(&[(0.0, 0.0), (1.0, 0.0)]);
        assert!((eq - 111.2).abs() < 0.5, "赤道 1° 经度: {eq}");
        // 60°N 1° 经度 ≈ 55.6 km（cos60 = 0.5）
        let hi = polyline_km(&[(0.0, 60.0), (1.0, 60.0)]);
        assert!((hi - 55.6).abs() < 0.5, "60°N 1° 经度: {hi}");
        // 跨反经线取短弧（不能算成 359°）
        let am = polyline_km(&[(179.0, 0.0), (-179.0, 0.0)]);
        assert!((am - 2.0 * 111.2).abs() < 1.0, "跨反经线: {am}");
        // 1° 纬度在任何经度都 ≈ 111.2 km
        let lat = polyline_km(&[(30.0, 10.0), (30.0, 11.0)]);
        assert!((lat - 111.2).abs() < 0.5, "1° 纬度: {lat}");
    }
}
