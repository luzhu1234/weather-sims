//! 把等压线截图按纬带裁切放大，并在图上画纬线与标注，定位"碎圈"的真实纬度。
//!
//! ## 为什么要这个
//!
//! 目测 `isobar_shot` 的 PNG 时，我一开始把"赤道碎圈"定位在赤道附近，
//! 但换算像素↔纬度后（LAT_MAX=80，图高 960px → 6 px/度），珠链的位置
//! 可能在 **±20°~±40°** 而不是 |lat|<10°。
//!
//! 这直接决定诊断往哪个纬带看 —— 之前所有按纬带的统计都可能看错了地方。
//!
//! 本程序把整图按 10° 一个带切开（放大 2×），每张图上画纬线，并打印
//! 每带的等压线像素密度，用来确认"看起来最碎的是哪一带"。
//!
//! 用法：`cargo run --release --example crop_bands`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::overlay::{world_to_px, OverlayOpts};
use weather_sim::png;
use weather_sim::render::{Camera, Layer, LAT_SPAN};

// `render::LAT_MAX` 是私有的；`Climate::new` 的第 4 个参数就是 lat_max（80.0）。
const LAT_MAX: f64 = 80.0;
use weather_sim::scene::{render_scene, SceneCache, SceneOpts};
use weather_sim::terrain::Terrain;

const W: usize = 1920;
const H: usize = 960;

fn draw_line(buf: &mut [u8], px: &[(f64, f64)], rgb: [u8; 3], hw: i32) {
    for w in px.windows(2) {
        let (x0, y0) = (w[0].0 as i32, w[0].1 as i32);
        let (x1, y1) = (w[1].0 as i32, w[1].1 as i32);
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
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

fn main() {
    let mut terr = Terrain::new(768, 384, 192, 96);
    terr.generate(20240601);
    let mut c = Climate::new(48, 192, 96, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 2.0 {
        c.advance();
    }

    let mut o = SceneOpts {
        layer: Layer::Slp,
        show_grid: false,
        cloud_proxy: false,
        cloud_overlay: false,
        overlay: OverlayOpts::default(),
    };
    o.overlay.isobar = true;
    o.overlay.isobar_step = 4.0;

    let cam = Camera::fit(W, H);
    let mut buf = vec![0u8; W * H * 4];
    let mut cache = SceneCache::new();
    let out = render_scene(&mut buf, W, H, &cam, &terr, &c, &o, &mut cache);
    for l in &out.lines {
        if l.pts.len() < 2 {
            continue;
        }
        let px: Vec<(f64, f64)> = l.pts.iter().map(|&(lon, lat)| world_to_px(&cam, W, H, lon, lat)).collect();
        let hw = if l.width > 2.0 { 2 } else { 1 };
        draw_line(&mut buf, &px, l.rgb, hw);
    }

    // 按 10° 带统计"等压线像素"密度，并给每带画绦线标注后裁出来
    //
    // ⚠ 旧版用亮度阈值 (mx>200 && mx−mn<40) 判"线像素"，但 SLP 底图 1013 hPa
    //   等值带是 [236,236,236]（见 `climview.rs:52`），也满足该条件 → 整个赤道
    //   被误报成 59.9% 密度。改为**收集本帧实际绘制的折线颜色**做白名单，
    //   只统计真正画出来的等压线像素（RGB 精确匹配，±2 容差）。
    let mut colors: Vec<[u8; 3]> = Vec::new();
    for l in &out.lines {
        // 排除海岸线（Slp 图层也输出暗灰细线 [36,42,52]，不是等压线）
        let is_coast = l.rgb[0] < 100 && l.rgb[1] < 100 && l.rgb[2] < 100;
        if is_coast {
            continue;
        }
        if !colors.iter().any(|c| *c == l.rgb) {
            colors.push(l.rgb);
        }
    }
    let is_line_px = |r: i32, g: i32, b: i32| -> bool {
        colors.iter().any(|c| {
            (r - c[0] as i32).abs() <= 2 && (g - c[1] as i32).abs() <= 2 && (b - c[2] as i32).abs() <= 2
        })
    };
    let mut txt = std::fs::File::create("target/crop_bands.txt").expect("建文件");
    let ppd = cam.ppd;
    let cy = H as f64 / 2.0;
    writeln!(txt, "LAT_MAX={LAT_MAX} LAT_SPAN={LAT_SPAN} ppd={ppd:.4} px/度").ok();
    writeln!(txt, "等压线颜色白名单: {:?}", colors).ok();
    writeln!(txt, "{:>10} {:>8} {:>10} {:>12}", "纬带", "像素行", "像素行数", "线像素占比").ok();

    for band in 0..16 {
        let lat_hi = LAT_MAX - band as f64 * 10.0;
        let lat_lo = lat_hi - 10.0;
        let y_hi = cy + (0.0 - lat_hi) * ppd;
        let y_lo = cy + (0.0 - lat_lo) * ppd;
        let (y0, y1) = (y_hi.max(0.0) as usize, y_lo.min(H as f64) as usize);
        if y0 >= y1 {
            continue;
        }
        let mut linepx = 0usize;
        let mut total = 0usize;
        for y in y0..y1 {
            for x in 0..W {
                let o = (y * W + x) * 4;
                let (r, g, b) = (buf[o] as i32, buf[o + 1] as i32, buf[o + 2] as i32);
                total += 1;
                if is_line_px(r, g, b) {
                    linepx += 1;
                }
            }
        }
        writeln!(txt, "{lat_lo:>4.0}~{lat_hi:>4.0}° {y0:>8}-{y1:<6} {:>10} {:>11.4}%",
            y1 - y0, linepx as f64 / total.max(1) as f64 * 100.0).ok();

        // 裁出这一带（高度 = 10° × ppd ≈ 60px），横向压缩到 960 便于看
        let bh = y1 - y0;
        let mut crop = vec![0u8; W * bh * 4];
        crop.copy_from_slice(&buf[y0 * W * 4..(y0 + bh) * W * 4]);
        let path = format!("{}/target/isobar_shot/band_{:02}.png", env!("CARGO_MANIFEST_DIR"), band);
        png::save_rgba(&path, W, bh, &crop).ok();
    }
    println!("done → target/crop_bands.txt + target/isobar_shot/band_*.png");
}
