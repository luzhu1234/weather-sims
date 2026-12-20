//! 真实 M4 内核的等压线截图：改动前 vs 改动后并排，供人工目测。
//!
//! 输出 `target/isobar_shot/{before,after}.png`。
//!
//! * `before`（`WX_SHOT=before`）：回退到**旧宽模板** ∇²（`WX_COMPACT_LAPLACE=0`），
//!   关掉 ps 高频阻尼（`WX_K4=0` 等价，这里用 `WX_NO_PSDAMP=1`）、
//!   关温度平滑与碎环过滤。这才是"改动前"的真实状态。
//! * `after`：默认全开。
//!
//! 注意 before 仍是"限幅 Catmull"（插值限幅无法用环境变量关），与 A/B 的 C 口径一致。
//!
//! 用 release 跑：`cargo run --release --example isobar_shot [day]`

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::overlay::{world_to_px, OverlayOpts};
use weather_sim::png;
use weather_sim::render::{Camera, Layer};
use weather_sim::scene::{render_scene, SceneCache, SceneOpts};
use weather_sim::terrain::Terrain;

const W: usize = 1920;
const H: usize = 960;

/// 画一条线（屏幕坐标），厚度 `hw` 像素的圆刷。
fn draw_line(buf: &mut [u8], px: &[(f64, f64)], rgb: [u8; 3], hw: i32) {
    for w in px.windows(2) {
        let (x0, y0) = (w[0].0 as i32, w[0].1 as i32);
        let (x1, y1) = (w[1].0 as i32, w[1].1 as i32);
        let steps = ((x1 - x0).abs()).max((y1 - y0).abs()).max(1);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let x = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
            let y = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
            for dy in -hw..=hw {
                for dx in -hw..=hw {
                    if dx * dx + dy * dy > hw * hw {
                        continue;
                    }
                    let (xx, yy) = (x + dx, y + dy);
                    if xx < 0 || yy < 0 || xx >= W as i32 || yy >= H as i32 {
                        continue;
                    }
                    let o = (yy as usize * W + xx as usize) * 4;
                    buf[o] = rgb[0];
                    buf[o + 1] = rgb[1];
                    buf[o + 2] = rgb[2];
                    buf[o + 3] = 255;
                }
            }
        }
    }
}

fn shot(day: f64, name: &str) {
    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days + 1e-9 < day {
        c.step();
    }

    let mut o = SceneOpts {
        layer: Layer::Slp,
        show_grid: false,
        cloud_proxy: false,
        cloud_overlay: false,
        overlay: OverlayOpts::default(),
    };
    o.overlay.isobar = true;
    o.overlay.isobar_step = std::env::var("WX_ISOBAR_STEP")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(4.0);

    let cam = Camera::fit(W, H);
    let mut buf = vec![0u8; W * H * 4];
    let mut cache = SceneCache::new();
    let out = render_scene(&mut buf, W, H, &cam, &terr, &c, &o, &mut cache);

    // `render_scene` 以**矢量折线**返回等压线（不进位图），这里自己栅格化，
    // 否则截图里看不到线。
    let mut n_lines = 0usize;
    for l in &out.lines {
        if l.pts.len() < 2 {
            continue;
        }
        let px: Vec<(f64, f64)> = l.pts.iter().map(|&(lon, lat)| world_to_px(&cam, W, H, lon, lat)).collect();
        // 主等值线（宽 2.1）画粗一点，便于目视
        let hw = if l.width > 2.0 { 2 } else { 1 };
        draw_line(&mut buf, &px, l.rgb, hw);
        n_lines += 1;
    }
    println!("{name}: day {day}, 等压线 {} 条", n_lines);

    let path = format!("{}/target/isobar_shot/{name}.png", env!("CARGO_MANIFEST_DIR"));
    png::save_rgba(&path, W, H, &buf).expect("写 PNG 失败");
    println!("{name}: day {day} → {path}");
}

fn main() {
    let day = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(8.0);
    // `WX_SHOT=before` 时关掉两项新逻辑，其余情况下输出默认（改动后）效果。
    // 分两次独立进程跑更省时（每次只需积分一遍）。
    let before = std::env::var("WX_SHOT").map(|v| v == "before").unwrap_or(false);
    if before {
        // edition 2024 里 `set_var` 是 unsafe（多线程下改环境不安全）；
        // 本 example 单线程、且只在这里设置一次，所以安全。
        unsafe {
            std::env::set_var("WX_ISOBAR_MIN_KM", "0");
            std::env::set_var("WX_SLPSMOOTH", "0");
            // 回退到旧宽模板 ∇²（对 2Δx 完全失明）—— 这是"破碎"的根因
            std::env::set_var("WX_COMPACT_LAPLACE", "0");
            std::env::set_var("WX_NO_PSDAMP", "1");
        }
        shot(day, "before");
    } else {
        shot(day, "after");
    }
}
