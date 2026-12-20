//! 气象后端独立演示程序。
//!
//! 交互：
//!   * 滚轮 —— 以光标为中心缩放
//!   * 左键按住 —— 抬升地形   右键按住 —— 降低地形
//!   * 中键拖动 / Shift+左键 —— 平移
//! 地形改动经「限幅 + 升余弦缓变 + 跨层重分配」注入模式，可直接观察风雨响应。

mod model;
mod noise;
mod render;
mod terrain;

use eframe::egui::{self, Color32, PointerButton, Pos2, Rect, Sense, TextureHandle, TextureOptions};
use render::{Camera, Layer, Particles};
use terrain::{LAT_MAX, Terrain};

const NX: usize = 192;
const NY: usize = 96;
const NZ: usize = 5;
const TX: usize = 768;
const TY: usize = 384;
const MAX_TEX_W: usize = 1024;
const MAX_TEX_H: usize = 576;

struct App {
    terrain: Terrain,
    model: model::Model,
    cam: Camera,
    layer: Layer,
    running: bool,
    steps_per_frame: usize,
    brush_deg: f64,
    brush_m: f32,
    show_wind: bool,
    show_rain: bool,
    show_grid: bool,
    particles: Particles,
    tex: Option<TextureHandle>,
    buf: Vec<u8>,
    tw: usize,
    th: usize,
    seed: u64,
    status: String,
    dirty_render: bool,
    font_label: String,
}

/// 字体加载。
/// egui 默认只内嵌英文字符集，没有 CJK 字形会把中文渲染成空白。
///
/// 策略：把「自带的 壱城ラウラ」和系统字体**全部注册**，按优先级排进
/// families —— egui 会逐字形回退，所以自定义字体缺的字会由系统字体补齐，
/// 覆盖比只挂一个字体更稳。
fn setup_fonts(ctx: &egui::Context) -> (bool, String) {
    use egui::{FontData, FontDefinitions, FontFamily};
    use std::path::PathBuf;

    let mut fonts = FontDefinitions::default();
    let mut loaded: Vec<(String, Vec<u8>)> = Vec::new();
    let mut found_custom = false;

    // ---- 1) 自带字体：exe 同目录的 fonts/，其次当前工作目录 ----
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
                    // OTTO / 0x00010000 / true 三种 SFNT 魔数都接受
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

    // ---- 2) 系统字体作为回退 ----
    let system = [
        "C:\\Windows\\Fonts\\simhei.ttf",
        "C:\\Windows\\Fonts\\simkai.ttf",
        "C:\\Windows\\Fonts\\simfang.ttf",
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

    // 去重（同名只留一份）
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

impl App {
    fn new(seed: u64, font_label: String) -> Self {
        let mut terrain = Terrain::new(TX, TY, NX, NY);
        terrain.generate(seed);
        let mut m = model::Model::new(NX, NY, NZ, LAT_MAX, seed ^ 0xABCDEF);
        m.init_from_terrain(&terrain.mean, &terrain.std, &terrain.land_frac);
        m.begin_day(&terrain.mean);
        let (lf, mn, mx) = terrain.stats();
        let mut app = Self {
            terrain,
            model: m,
            cam: Camera::fit(MAX_TEX_W, MAX_TEX_H),
            layer: Layer::Terrain,
            running: true,
            steps_per_frame: 4,
            brush_deg: 6.0,
            brush_m: 25.0,
            show_wind: true,
            show_rain: true,
            show_grid: false,
            particles: Particles::new(2600),
            tex: None,
            buf: Vec::new(),
            tw: 0,
            th: 0,
            seed,
            status: String::new(),
            dirty_render: true,
            font_label,
        };
        app.status = format!("陆地 {:.0}%   海拔 {:.0} ~ {:.0} m", lf * 100.0, mn, mx);
        app
    }

    fn rebuild_world(&mut self, seed: u64) {
        self.seed = seed;
        self.terrain.generate(seed);
        self.model = model::Model::new(NX, NY, NZ, LAT_MAX, seed ^ 0xABCDEF);
        self.model
            .init_from_terrain(&self.terrain.mean, &self.terrain.std, &self.terrain.land_frac);
        self.model.begin_day(&self.terrain.mean);
        let (lf, mn, mx) = self.terrain.stats();
        self.status = format!("陆地 {:.0}%   海拔 {:.0} ~ {:.0} m", lf * 100.0, mn, mx);
        self.dirty_render = true;
    }

    fn edit(&mut self, lon: f64, lat: f64, sign: f32) {
        if lat.abs() > LAT_MAX {
            return;
        }
        let n = self
            .terrain
            .apply_brush(lon, lat, self.brush_deg, sign * self.brush_m);
        if n > 0 {
            self.dirty_render = true;
        }
    }

    fn fast_forward(&mut self, days: f64) {
        let n = (days * self.model.steps_per_day) as usize;
        let m = &self.terrain.mean;
        let s = &self.terrain.std;
        let l = &self.terrain.land_frac;
        for _ in 0..n {
            self.model.step(m, s, l);
        }
        self.dirty_render = true;
    }

    fn pending_max(&self) -> f64 {
        let mut mx = 0.0f64;
        for k in 0..self.model.ncell {
            let p = (self.terrain.mean[k] as f64 - self.model.topo[k]).abs();
            if p > mx {
                mx = p;
            }
        }
        mx
    }

    fn update_texture(&mut self, ctx: &egui::Context) {
        if self.buf.len() != self.tw * self.th * 4 {
            self.buf = vec![0u8; self.tw * self.th * 4];
        }
        render::render_base(
            &mut self.buf,
            self.tw,
            self.th,
            &self.cam,
            &self.terrain,
            &self.model,
            self.layer,
            self.show_rain,
            self.show_grid,
        );
        if self.show_wind {
            self.particles.draw(
                &mut self.buf,
                self.tw,
                self.th,
                &self.cam,
                &self.model,
                2.5,
            );
        }
        let img = egui::ColorImage::from_rgba_unmultiplied([self.tw, self.th], &self.buf);
        match &mut self.tex {
            Some(t) => t.set(img, TextureOptions::LINEAR),
            None => {
                self.tex = Some(ctx.load_texture("map", img, TextureOptions::LINEAR));
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // ---- 时间推进 ----
        if self.running && self.steps_per_frame > 0 {
            let m = &self.terrain.mean;
            let s = &self.terrain.std;
            let l = &self.terrain.land_frac;
            for _ in 0..self.steps_per_frame {
                self.model.step(m, s, l);
            }
            if self.show_wind {
                let hours = self.steps_per_frame as f64 * self.model.dt / 3600.0 * 6.0;
                self.particles.advect(&self.model, hours.max(0.5));
            }
            self.dirty_render = true;
        }

        // ---- 侧栏 ----
        // 包一层 ScrollArea：SidePanel 默认不滚动，内容超出窗口高度时
        // 下面的控件会被永久遮住，只能靠拉伸窗口才能看到。
        egui::SidePanel::left("ctrl")
            .resizable(false)
            .min_width(250.0)
            .max_width(330.0)
            .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .id_source("ctrl_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
            ui.heading("气象后端");
            ui.separator();

            if self.font_label == "无可用字体" {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 120, 120),
                    "未找到 CJK 字体 —— 中文会显示为空白",
                );
            } else {
                ui.label(
                    egui::RichText::new(format!("字体: {}", self.font_label))
                        .small()
                        .weak(),
                );
            }

            ui.label(egui::RichText::new(&self.status).small().weak());
            let (umax, pmax, pmean, tmean) = self.model.stats();
            ui.label(format!("模式时间  {:.1} 天", self.model.time_days));
            ui.label(format!("最大风速  {:.1} m/s", umax));
            ui.label(format!(
                "降水 均值 {:.1}  峰值 {:.1} mm/日",
                pmean, pmax
            ));
            ui.label(format!("平均地面温度  {:.1} K ({:.1} °C)", tmean, tmean - 273.15));
            ui.label(format!("待注入地形  {:.0} m/日上限, 当前差 {:.0} m", 200.0, self.pending_max()));
            ui.separator();

            // ---- 诊断：各物理场的取值范围与 NaN 计数 ----
            ui.label(egui::RichText::new("诊断").strong());
            let (hmin, hmax, hnan) = range_of(&self.model.h);
            let (tmin, tmax, tnan) = range_of(&self.model.t_surf);
            let (pmin, pmax, pnan) = range_of(&self.model.p_surf);
            let (rmin, rmax, rnan) = range_of(&self.model.precip);
            let (umin, umax2, unan) = range_of(&self.model.u);
            let bad = hnan + tnan + pnan + rnan + unan;
            ui.label(format!("层厚 h    {:>9.1} ~ {:>9.1} m", hmin, hmax));
            ui.label(format!("地面温度  {:>9.1} ~ {:>9.1} °C", tmin - 273.15, tmax - 273.15));
            ui.label(format!("地面气压  {:>9.1} ~ {:>9.1} hPa", pmin, pmax));
            ui.label(format!("降水率    {:>9.1} ~ {:>9.1} mm/日", rmin, rmax));
            ui.label(format!("风速 u    {:>9.1} ~ {:>9.1} m/s", umin, umax2));
            if bad > 0 {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 90, 90),
                    format!("⚠ NaN/Inf 计数: {}", bad),
                );
            } else {
                ui.label(egui::RichText::new("数值有限 (无 NaN)").small().weak());
            }
            ui.separator();

            ui.horizontal(|ui| {
                if ui.button(if self.running { "⏸ 暂停" } else { "▶ 运行" }).clicked() {
                    self.running = !self.running;
                }
                if ui.button("单步×20").clicked() {
                    let m = &self.terrain.mean;
                    let s = &self.terrain.std;
                    let l = &self.terrain.land_frac;
                    for _ in 0..20 {
                        self.model.step(m, s, l);
                    }
                    self.dirty_render = true;
                }
            });
            ui.add(egui::Slider::new(&mut self.steps_per_frame, 0..=24).text("每帧步数"));
            ui.label(
                egui::RichText::new(format!(
                    "dt = {:.0}s  ({:.0} 步/模式日)",
                    self.model.dt, self.model.steps_per_day
                ))
                .small()
                .weak(),
            );
            if ui.button("⏩ 快进 10 模式日").clicked() {
                self.fast_forward(10.0);
            }
            ui.separator();

            ui.label("显示图层");
            for l in [Layer::Terrain, Layer::Temp, Layer::Pressure, Layer::Precip, Layer::Wind] {
                ui.radio_value(&mut self.layer, l, l.name());
            }
            ui.checkbox(&mut self.show_wind, "风场流线");
            ui.checkbox(&mut self.show_rain, "降水叠加");
            ui.checkbox(&mut self.show_grid, "模式网格");
            ui.separator();

            ui.label("地形笔刷");
            ui.add(egui::Slider::new(&mut self.brush_deg, 0.3..=30.0).text("半径 (°)"));
            ui.add(egui::Slider::new(&mut self.brush_m, 2.0..=200.0).text("强度 (m/帧)"));
            ui.label(
                egui::RichText::new("左键抬升 / 右键降低 / 中键平移 / 滚轮缩放")
                    .small()
                    .weak(),
            );
            ui.horizontal(|ui| {
                if ui.button("新地形").clicked() {
                    let s = self.seed.wrapping_add(0x9E3779B97F4A7C15);
                    self.rebuild_world(s);
                }
                if ui.button("重置大气").clicked() {
                    self.model = model::Model::new(NX, NY, NZ, LAT_MAX, self.seed ^ 0xABCDEF);
                    self.model.init_from_terrain(
                        &self.terrain.mean,
                        &self.terrain.std,
                        &self.terrain.land_frac,
                    );
                    self.model.begin_day(&self.terrain.mean);
                    self.dirty_render = true;
                }
            });
            ui.separator();
            ui.add(egui::Slider::new(&mut self.model.noise_amp, 0.0..=4.0).text("随机扰动强度"));
            ui.add(egui::Slider::new(&mut self.model.gwd_gain, 0.0..=4.0).text("重力波拖曳增益"));
            ui.label(
                egui::RichText::new("把 GWD 增益调大 → 山脉对急流的拖曳更明显")
                    .small()
                    .weak(),
            );
                });
        });

        // ---- 主视图 ----
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let scale = (MAX_TEX_W as f32 / avail.x.max(1.0))
                .min(MAX_TEX_H as f32 / avail.y.max(1.0))
                .min(1.0);
            let tw = ((avail.x * scale) as usize).max(64);
            let th = ((avail.y * scale) as usize).max(64);
            if tw != self.tw || th != self.th {
                self.tw = tw;
                self.th = th;
                self.dirty_render = true;
            }

            if self.dirty_render || self.tex.is_none() {
                self.update_texture(ctx);
                self.dirty_render = false;
            }

            let size = egui::vec2(avail.x, avail.y);
            let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());

            if let Some(tex) = &self.tex {
                ui.painter().image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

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
                        self.cam.ppd = (self.cam.ppd * f).clamp(fit_ppd * 0.9, fit_ppd * 260.0);
                        self.cam.lon = lon0 - (mx as f64 - cx) / self.cam.ppd;
                        self.cam.lat = lat0 + (my as f64 - cy) / self.cam.ppd;
                        self.cam.lat = self.cam.lat.clamp(-LAT_MAX, LAT_MAX);
                        self.cam.lon = ((self.cam.lon + 180.0).rem_euclid(360.0)) - 180.0;
                        self.dirty_render = true;
                    }
                }
            }

            // 平移
            let shift = ui.input(|i| i.modifiers.shift);
            if response.dragged_by(PointerButton::Middle) || (shift && response.dragged_by(PointerButton::Primary)) {
                let d = response.drag_delta();
                self.cam.lon -= (d.x as f64) / self.cam.ppd;
                self.cam.lat += (d.y as f64) / self.cam.ppd;
                self.cam.lat = self.cam.lat.clamp(-LAT_MAX, LAT_MAX);
                self.cam.lon = ((self.cam.lon + 180.0).rem_euclid(360.0)) - 180.0;
                self.dirty_render = true;
            } else if response.hovered() {
                // 笔刷
                let p = ui.input(|i| i.pointer.primary_down());
                let s = ui.input(|i| i.pointer.secondary_down());
                if (p || s) && !shift {
                    if let Some(hp) = response.hover_pos() {
                        let mx = (hp.x - rect.min.x) / rect.width() * self.tw as f32;
                        let my = (hp.y - rect.min.y) / rect.height() * self.th as f32;
                        let lon = self.cam.lon_at(mx as f64, self.tw as f64 * 0.5);
                        let lat = self.cam.lat_at(my as f64, self.th as f64 * 0.5);
                        self.edit(lon, lat, if p { 1.0 } else { -1.0 });
                    }
                }
            }

            // 底部提示
            let (u, v) = if let Some(hp) = response.hover_pos() {
                let mx = (hp.x - rect.min.x) / rect.width() * self.tw as f32;
                let my = (hp.y - rect.min.y) / rect.height() * self.th as f32;
                let lon = self.cam.lon_at(mx as f64, self.tw as f64 * 0.5);
                let lat = self.cam.lat_at(my as f64, self.th as f64 * 0.5);
                if lat.abs() <= LAT_MAX {
                    let (uu, vv) = render::sample_wind(&self.model, lon, lat);
                    let fi = self.model.fi_of_lon(lon);
                    let fj = self.model.fj_of_lat(lat, LAT_MAX);
                    let t = model::Model::sample_cell(
                        &self.model.t_surf,
                        self.model.nx,
                        self.model.ny,
                        fi,
                        fj,
                    );
                    let pr = model::Model::sample_cell(
                        &self.model.precip,
                        self.model.nx,
                        self.model.ny,
                        fi,
                        fj,
                    );
                    let e = self.terrain.sample(lon, lat);
                    ui.painter().text(
                        Pos2::new(rect.min.x + 10.0, rect.max.y - 10.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!(
                            "{:.1}°  {:.1}°   海拔 {:>6.0} m   风 {:>5.1} m/s (u{:+.1} v{:+.1})   温度 {:>5.1} °C   降水 {:>5.1} mm/日   缩放 {:.1}×",
                            lon, lat, e, (uu * uu + vv * vv).sqrt(), uu, vv, t - 273.15, pr,
                            self.cam.ppd / Camera::fit(self.tw, self.th).ppd
                        ),
                        egui::FontId::proportional(13.0),
                        Color32::from_rgba_premultiplied(255, 255, 255, 235),
                    );
                }
                (0.0, 0.0)
            } else {
                (0.0, 0.0)
            };
            let _ = (u, v);
        });

        ctx.request_repaint_after_secs(1.0 / 60.0);
    }
}

/// 返回 (min, max, 非有限值计数)
fn range_of(v: &[f64]) -> (f64, f64, usize) {
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    let mut bad = 0usize;
    for &x in v {
        if x.is_finite() {
            if x < mn {
                mn = x;
            }
            if x > mx {
                mx = x;
            }
        } else {
            bad += 1;
        }
    }
    if mn == f64::INFINITY {
        mn = 0.0;
    }
    if mx == f64::NEG_INFINITY {
        mx = 0.0;
    }
    (mn, mx, bad)
}

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 860.0])
            .with_title("气象后端 · 地形与大气耦合演示"),
        ..Default::default()
    };
    eframe::run_native(
        "weather-sim",
        opts,
        Box::new(|cc| {
            let (ok, label) = setup_fonts(&cc.egui_ctx);
            let label = if ok { label } else { "无可用字体".to_string() };
            Ok(Box::new(App::new(20261030, label)))
        }),
    )
}
