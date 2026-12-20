//! 无头截图：用 MockClimate 渲染各气候图层，存到 target/ui_shots/*.png 供人工目测，
//! 并断言投影 / 方位 / 接缝等几何一致性。egui 文字标注画不进位图，
//! 这里只验证标注锚点的屏幕坐标与位图线条一致，并在截图上用黄色小方框标出标注位置。

mod common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use weather_sim::model::mock_climate::MockClimate;
use weather_sim::model::shallow::ShallowSi;
use weather_sim::model::DynCore;
use weather_sim::model::barotropic::Barotropic;
use weather_sim::model::bilinear;
use weather_sim::overlay::{LabelKind, MapLabel, OverlayOpts};
use weather_sim::png;
use weather_sim::render::{Camera, Layer};
use weather_sim::scene::{render_scene, SceneCache, SceneOpts};
use weather_sim::terrain::Terrain;

const W: usize = 1280;
const H: usize = 576;

struct World {
    terrain: Terrain,
    core: MockClimate,
    clock: Arc<AtomicU64>,
    cache: SceneCache,
}

impl World {
    fn new() -> Self {
        let seed = 20261031u64;
        let mut terrain = Terrain::new(768, 384, 192, 96);
        terrain.generate(seed);
        let mut inner = ShallowSi::new(192, 96, 80.0, seed ^ 0xA11CE);
        inner.reset_with_topo(&terrain.mean);
        let (frozen, clock) = common::Frozen::new(inner);
        let mut core = MockClimate::new(Box::new(frozen));
        core.set_surface_stats(&terrain.land_frac, &terrain.std);
        Self { terrain, core, clock, cache: SceneCache::new() }
    }

    /// 时钟直接跳到指定模式日，再 step 一次触发气候场刷新。
    fn advance_to(&mut self, day: f64) {
        self.clock.store(day.to_bits(), Ordering::Relaxed);
        self.core.step();
    }

    fn render(&mut self, cam: &Camera, o: &SceneOpts) -> (Vec<u8>, Vec<MapLabel>) {
        let mut buf = vec![0u8; W * H * 4];
        let out = render_scene(&mut buf, W, H, cam, &self.terrain, &self.core, o, &mut self.cache);
        (buf, out.labels)
    }
}

fn out_path(name: &str) -> String {
    format!("{}/target/ui_shots/{name}.png", env!("CARGO_MANIFEST_DIR"))
}

/// 在标注位置画黄色小方框（位图里没有文字，靠它确认标注落点）。
fn mark_labels(buf: &mut [u8], labels: &[MapLabel]) {
    for l in labels {
        let (cx, cy) = (l.x.round() as i64, l.y.round() as i64);
        for d in -3i64..=3 {
            for (x, y) in [(cx + d, cy - 3), (cx + d, cy + 3), (cx - 3, cy + d), (cx + 3, cy + d)] {
                if x >= 0 && y >= 0 && (x as usize) < W && (y as usize) < H {
                    let o = (y as usize * W + x as usize) * 4;
                    buf[o..o + 3].copy_from_slice(&[255, 230, 0]);
                }
            }
        }
    }
}

fn save(name: &str, buf: &[u8]) {
    png::save_rgba(out_path(name), W, H, buf).expect("写 PNG 失败");
}

fn opts(layer: Layer) -> SceneOpts {
    SceneOpts { layer, ..Default::default() }
}

/// 云量诊断：先量化"云图为什么太满、太平"，再决定改渲染还是报告给内核侧。
#[test]
fn cloud_cover_diagnostics() {
    let mut w = World::new();
    w.advance_to(91.0);
    let (nx, ny) = (192usize, 96usize);
    let wt: Vec<f64> = (0..ny).map(|j| w.core.lat_row(j).to_radians().cos()).collect();
    let wsum: f64 = wt.iter().sum::<f64>() * nx as f64;
    let mean = |f: &[f64]| -> f64 {
        (0..ny).map(|j| wt[j] * f[j * nx..(j + 1) * nx].iter().sum::<f64>()).sum::<f64>() / wsum
    };
    let [lo, mi, hi] = w.core.cloud_low_mid_high().unwrap();
    eprintln!(
        "面积加权平均云量: 总 {:.3}  低 {:.3}  中 {:.3}  高 {:.3}",
        mean(w.core.cloud_total().unwrap()),
        mean(lo),
        mean(mi),
        mean(hi)
    );
    let map = weather_sim::clouds::compose(&w.core).unwrap();
    let n = map.w * map.h;
    let mean_a = (0..n).map(|k| map.rgba[k * 4 + 3] as f64 / 255.0).sum::<f64>() / n as f64;
    let over = (0..n).filter(|&k| map.rgba[k * 4 + 3] > 128).count() as f64 / n as f64;
    eprintln!("云纹理: 平均不透明度 {mean_a:.3}  不透明度>0.5 的面积 {over:.3}");
}

fn with(layer: Layer, f: impl FnOnce(&mut OverlayOpts)) -> SceneOpts {
    let mut overlay = OverlayOpts::default();
    f(&mut overlay);
    SceneOpts { layer, overlay, ..Default::default() }
}

fn px(buf: &[u8], x: usize, y: usize) -> [u8; 3] {
    let o = (y * W + x) * 4;
    [buf[o], buf[o + 1], buf[o + 2]]
}

fn cdist(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3).map(|k| (a[k] as i32 - b[k] as i32).abs()).sum()
}

/// 四个季节节点（春分 / 夏至 / 秋分 / 冬至）× 五个气候图层。
#[test]
fn shots_seasons() {
    let mut w = World::new();
    let cam = Camera::fit(W, H);
    for day in [0.0, 91.0, 182.0, 273.0] {
        w.advance_to(day);
        for (name, layer) in [
            ("t2m", Layer::T2m),
            ("slp", Layer::Slp),
            ("precip", Layer::Precip),
            ("cloud", Layer::Cloud),
            ("climate", Layer::Climate),
        ] {
            let (buf, _) = w.render(&cam, &opts(layer));
            save(&format!("d{:03}_{name}", day as i64), &buf);
        }
    }
}

/// 统计满一年（climate_progress=1）后气候区不再半透明。
/// 只打印耗时，不做断言（耗时随机器浮动，断言会让测试变脆）。
#[test]
fn render_timings() {
    use std::time::Instant;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let _ = weather_sim::clouds::noise();
    eprintln!("噪声烘焙（一次性）: {:.0} ms", ms(t));
    let mut w = World::new();
    w.advance_to(91.0);
    let t = Instant::now();
    let _ = weather_sim::clouds::compose(&w.core);
    eprintln!("云纹理合成 compose: {:.0} ms", ms(t));
    let cam = Camera::fit(W, H);
    // 拆分：只画底图（不含云 / 叠加线）
    for layer in [Layer::Terrain, Layer::T2m, Layer::Cloud] {
        let mut buf = vec![0u8; W * H * 4];
        let t = Instant::now();
        weather_sim::render::render_base(&mut buf, W, H, &cam, &w.terrain, &w.core, layer, false, false);
        eprintln!("仅 render_base({layer:?}): {:.0} ms", ms(t));
    }
    let mut all = with(Layer::Terrain, |o| {
        o.elev = true;
        o.isobar = true;
        o.isohyet = true;
        o.isotherm = true;
        o.parallels = true;
        o.subsolar = true;
    });
    all.cloud_overlay = true;
    let cases = [
        ("T2m 底图", opts(Layer::T2m)),
        ("云量图层", opts(Layer::Cloud)),
        ("地形 + 全部叠加 + 云", all),
    ];
    for (name, o) in cases {
        let t0 = Instant::now();
        let _ = w.render(&cam, &o);
        let cold = ms(t0);
        let t1 = Instant::now();
        let _ = w.render(&cam, &o);
        eprintln!("{name}: 首次 {cold:.0} ms，缓存命中后 {:.0} ms", ms(t1));
    }
}

#[test]
fn shots_climate_full_year() {
    let mut w = World::new();
    w.advance_to(365.0 + 91.0);
    assert!(w.core.climate_progress() >= 1.0);
    let (buf, _) = w.render(&Camera::fit(W, H), &opts(Layer::Climate));
    save("d456_climate_full", &buf);
}

/// 叠加线组合图。黄色小方框 = 文字标注落点（egui 文字画不进位图）。
#[test]
fn shots_overlay_combos() {
    let mut w = World::new();
    w.advance_to(91.0);
    let fit = Camera::fit(W, H);
    let zoom = Camera { lon: 20.0, lat: 30.0, ppd: fit.ppd * 5.0 };
    let all = |layer: Layer| with(layer, |o| {
        o.elev = true;
        o.isobar = true;
        o.parallels = true;
        o.subsolar = true;
    });
    let mut cloudy = all(Layer::Terrain);
    cloudy.cloud_overlay = true;
    let cases: Vec<(&str, Camera, SceneOpts)> = vec![
        ("slp_isobar", fit, with(Layer::Slp, |o| o.isobar = true)),
        ("t2m_isotherm_grid", fit, with(Layer::T2m, |o| {
            o.isotherm = true;
            o.graticule = true;
        })),
        ("precip_isohyet", fit, with(Layer::Precip, |o| o.isohyet = true)),
        ("terrain_isobar_elev_cloud", fit, cloudy),
        ("terrain_all_lines", fit, all(Layer::Terrain)),
        ("zoom_slp_isobar", zoom, with(Layer::Slp, |o| o.isobar = true)),
        ("zoom_terrain_elev", zoom, with(Layer::Terrain, |o| o.elev = true)),
    ];
    for (name, cam, o) in cases {
        let (mut buf, labels) = w.render(&cam, &o);
        mark_labels(&mut buf, &labels);
        save(&format!("d091_combo_{name}"), &buf);
    }
}

#[test]
fn t2m_pixels_match_field_and_orientation() {
    let mut w = World::new();
    let cam = Camera::fit(W, H);
    assert!(cam.py_of_lat(40.0, H as f64 * 0.5) < cam.py_of_lat(-40.0, H as f64 * 0.5), "北必须在图上方");
    for day in [91.0, 273.0] {
        w.advance_to(day);
        let (buf, _) = w.render(&cam, &opts(Layer::T2m));
        let t2m = w.core.t2m_c().unwrap();
        // 北半球夏季 40°N 带比 40°S 暖，冬季反过来
        let band = |c: f64| -> f64 {
            let (mut s, mut n) = (0.0, 0.0);
            for j in 0..96 {
                if (w.core.lat_row(j) - c).abs() < 5.0 {
                    for i in 0..192 {
                        s += t2m[j * 192 + i];
                        n += 1.0;
                    }
                }
            }
            s / n
        };
        let (north, south) = (band(40.0), band(-40.0));
        if day == 91.0 {
            assert!(north > south + 3.0, "夏至北半球应更暖: {north:.1} vs {south:.1}");
        } else {
            assert!(south > north + 3.0, "冬至北半球应更冷: {north:.1} vs {south:.1}");
        }
        // 深海处的像素颜色必须等于场值经色标得到的颜色（避开海岸线）
        let (mut ok, mut n) = (0, 0);
        for y in (20..H - 20).step_by(13) {
            for x in (0..W).step_by(17) {
                let lon = cam.lon_at(x as f64, W as f64 * 0.5);
                let lat = cam.lat_at(y as f64, H as f64 * 0.5);
                if lat.abs() > 78.0 || w.terrain.sample(lon, lat) > -800.0 {
                    continue;
                }
                let v = bilinear(t2m, 192, 96, w.core.fi_of_lon(lon), w.core.fj_of_lat(lat));
                n += 1;
                if cdist(px(&buf, x, y), weather_sim::climview::t2m_color(v)) <= 8 {
                    ok += 1;
                }
            }
        }
        assert!(n > 100, "采样点太少: {n}");
        assert!(ok as f64 >= 0.97 * n as f64, "day {day}: 像素与场不一致 {ok}/{n}");
    }
}

#[test]
fn longitude_seam_is_continuous() {
    let mut w = World::new();
    w.advance_to(91.0);
    let a = Camera::fit(W, H);
    // 相机转 180°：原图的接缝（±180°）移到画面正中，原图中线（0°）移到两侧
    let b = Camera { lon: 180.0, ..a };
    let (ba, _) = w.render(&a, &opts(Layer::T2m));
    let (bb, _) = w.render(&b, &opts(Layer::T2m));
    let (mut same, mut total) = (0usize, 0usize);
    for y in 10..H - 10 {
        for x in 0..W {
            total += 1;
            if cdist(px(&ba, (x + W / 2) % W, y), px(&bb, x, y)) <= 8 {
                same += 1;
            }
        }
    }
    assert!(same as f64 >= 0.99 * total as f64, "转 180° 后同一经度的像素应一致: {same}/{total}");
    // 接缝正中的相邻两列差别不应大于普通相邻列
    let mut seam: Vec<i32> = (20..H - 20).map(|y| cdist(px(&bb, W / 2 - 1, y), px(&bb, W / 2, y))).collect();
    seam.sort();
    assert!(seam[seam.len() / 2] <= 8, "接缝处颜色跳变，中位差 {}", seam[seam.len() / 2]);
}
/// H/L 的数值必须等于该格海平面气压（与绘制路径无关，仍然有效）。
#[test]
fn isobar_hl_values_match_field() {
    let mut w = World::new();
    w.advance_to(91.0);
    let cam = Camera::fit(W, H);
    let mut buf = vec![0u8; W * H * 4];
    let out = render_scene(
        &mut buf,
        W,
        H,
        &cam,
        &w.terrain,
        &w.core,
        &with(Layer::Slp, |o| o.isobar = true),
        &mut w.cache,
    );
    let slp = w.core.slp_hpa().unwrap();
    let hl: Vec<_> = out
        .anchors
        .iter()
        .filter(|a| matches!(a.kind, LabelKind::High | LabelKind::Low))
        .collect();
    assert!(!hl.is_empty(), "应至少有一个 H/L 中心");
    assert!(hl.iter().any(|a| a.kind == LabelKind::High), "应至少有一个高压中心");
    for a in hl {
        let (px_, py_) = weather_sim::overlay::world_to_px(&cam, W, H, a.lon, a.lat);
        let lon = cam.lon_at(px_, W as f64 * 0.5);
        let lat = cam.lat_at(py_, H as f64 * 0.5);
        if let Some(k) = w.core.cell_of(lat, lon) {
            let shown: f64 = a.sub.as_ref().unwrap().parse().unwrap();
            assert!((slp[k] - shown).abs() <= 1.5, "H/L 数值 {shown} 与该格气压 {} 不符", slp[k]);
        }
    }
}

/// 直射线的行号必须等于 cam.py_of_lat(declination)，并随季节移动。
/// 直射线必须落在 cam.py_of_lat(declination)，并随季节移动。
///
/// ⚠ 改为查**矢量**折线（线不再进纹理）：找 rgb 为 [255,122,26] 那条线，
///   检查它所有顶点的纬度都等于 declination。比原来的"数位图里橙色像素"更直接。
#[test]
fn subsolar_line_follows_declination() {
    let mut w = World::new();
    let cam = Camera::fit(W, H);
    for day in [91.0, 273.0, 182.0] {
        w.advance_to(day);
        let decl = w.core.season().unwrap().declination_deg;
        let mut buf = vec![0u8; W * H * 4];
        let out = render_scene(
            &mut buf,
            W,
            H,
            &cam,
            &w.terrain,
            &w.core,
            &with(Layer::Terrain, |o| o.subsolar = true),
            &mut w.cache,
        );
        // 直射线是唯一的纯橙 [255,122,26]
        let sun = out
            .lines
            .iter()
            .find(|l| l.rgb == [255, 122, 26])
            .unwrap_or_else(|| panic!("day {day}: 缺少直射线"));
        assert!(sun.pts.len() >= 2, "day {day}: 直射线顶点太少");
        for &(_, lat) in &sun.pts {
            assert!(
                (lat - decl).abs() < 0.01,
                "day {day}: 直射线纬度 {lat} 应等于赤纬 {decl}"
            );
        }
        // 屏幕行号也要对得上
        let (_, py) = weather_sim::overlay::world_to_px(&cam, W, H, 0.0, decl);
        let want = cam.py_of_lat(decl, H as f64 * 0.5);
        assert!((py - want).abs() < 1.0, "day {day}: 投影行 {py:.1} 与 {want:.1} 不一致");

        let tag = out
            .anchors
            .iter()
            .find(|a| a.kind == LabelKind::EdgeRight)
            .expect("缺少直射点标注");
        assert!(tag.text.starts_with("太阳直射"));
        assert!((tag.lat - decl).abs() < 0.01, "标注纬度 {} 与赤纬 {decl} 不一致", tag.lat);
    }
}

/// 副热带少云、中纬多云：云纹理要体现云量场，而不是均匀的一团。
#[test]
fn cloud_texture_follows_cover_bands() {
    let mut w = World::new();
    w.advance_to(91.0);
    let map = weather_sim::clouds::compose(&w.core).unwrap();
    let band = |lo: f64, hi: f64| -> f64 {
        let (mut s, mut n) = (0.0, 0.0);
        for j in 0..map.h {
            let lat = 80.0 - (j as f64 + 0.5) * 160.0 / map.h as f64;
            if lat.abs() >= lo && lat.abs() < hi {
                for i in 0..map.w {
                    s += map.rgba[(j * map.w + i) * 4 + 3] as f64 / 255.0;
                    n += 1.0;
                }
            }
        }
        s / n
    };
    let (sub, mid) = (band(18.0, 30.0), band(40.0, 55.0));
    eprintln!("云不透明度: 副热带 {sub:.2}  中纬 {mid:.2}");
    assert!(sub + 0.1 < mid, "副热带应明显少云: {sub:.2} vs {mid:.2}");
}

/// 非气候内核：气候图层退回地形，现有行为不变。
#[test]
fn climate_layers_fall_back_on_dry_cores() {
    let mut t = Terrain::new(768, 384, 192, 96);
    t.generate(5);
    let mut b = Barotropic::new(192, 96, 80.0, 1);
    b.reset_with_topo(&t.mean);
    let cam = Camera::fit(W, H);
    let mut cache = SceneCache::new();
    let mut base = vec![0u8; W * H * 4];
    render_scene(&mut base, W, H, &cam, &t, &b, &opts(Layer::Terrain), &mut cache);
    for l in Layer::CLIMATE {
        let mut buf = vec![0u8; W * H * 4];
        let labels = render_scene(&mut buf, W, H, &cam, &t, &b, &opts(l), &mut cache).labels;
        assert!(labels.is_empty());
        assert!(buf == base, "{l:?} 在非气候内核下应与地形图层逐字节一致");
    }
}

/// 矢量路径的辅助：把 `SceneOut` 的世界坐标折线投影成屏幕折线。
fn project(out: &weather_sim::scene::SceneOut, cam: &Camera) -> Vec<((f32, f32), (f32, f32))> {
    let mut segs = Vec::new();
    for l in &out.lines {
        for shift in [-360.0f64, 0.0, 360.0] {
            let mut prev: Option<(f32, f32)> = None;
            for &(lon, lat) in &l.pts {
                let (px, py) = weather_sim::overlay::world_to_px(cam, W, H, lon + shift, lat);
                let cur = (px as f32, py as f32);
                if let Some(p) = prev {
                    segs.push((p, cur));
                }
                prev = Some(cur);
            }
        }
    }
    segs
}

/// 点到线段的距离（屏幕像素）。
fn dist_to_segs(p: (f32, f32), segs: &[((f32, f32), (f32, f32))]) -> f32 {
    let mut best = f32::INFINITY;
    for &(a, b) in segs {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len2 = dx * dx + dy * dy;
        let t = if len2 <= 1e-9 {
            0.0
        } else {
            (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
        };
        let (qx, qy) = (a.0 + dx * t, a.1 + dy * t);
        best = best.min(((p.0 - qx).powi(2) + (p.1 - qy).powi(2)).sqrt());
    }
    best
}

/// 等压线标注必须落在**矢量**折线上（旧的位图路径已废弃）。
#[test]
fn isobar_labels_sit_on_vector_lines() {
    let mut w = World::new();
    w.advance_to(91.0);
    let cam = Camera::fit(W, H);
    let mut buf = vec![0u8; W * H * 4];
    let out = render_scene(
        &mut buf,
        W,
        H,
        &cam,
        &w.terrain,
        &w.core,
        &with(Layer::Slp, |o| o.isobar = true),
        &mut w.cache,
    );
    assert!(!out.lines.is_empty(), "矢量路径应产出等压线折线");
    assert!(!out.anchors.is_empty(), "矢量路径应产出标注锚点");
    let segs = project(&out, &cam);
    assert!(segs.len() > 500, "折线段太少: {}", segs.len());

    let mut on_line = 0usize;
    let mut n = 0usize;
    for a in out.anchors.iter().filter(|a| a.kind == LabelKind::Isobar) {
        n += 1;
        let (px_, py_) = weather_sim::overlay::world_to_px(&cam, W, H, a.lon, a.lat);
        // 标注锚点本来就取自线上，距离应接近 0
        if dist_to_segs((px_ as f32, py_ as f32), &segs) <= 2.0 {
            on_line += 1;
        }
    }
    assert!(n >= 4, "等压线标注太少: {n}");
    assert_eq!(on_line, n, "标注不在矢量线上: {on_line}/{n}");
}
