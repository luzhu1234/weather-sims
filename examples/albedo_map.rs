//! 地表类型反照率检查：按纬度带打印陆地干地底色 / 实际反照率，确认"沙漠亮、
//! 雨林暗、海岸暗于内陆"这三件事真的落在网格上。
//!
//! 用法：albedo_map [nx] [ny]

use weather_sim::climate::surface;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(96);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);

    let nxy = c.core().grid().nxy;
    let sfc = c.sfc_cube();
    let lat = c.core().lat_cube();
    let inter = c.interior_cube();

    // 大陆性分布（这是反照率底色的唯一"空间信息"来源，先确认它是活的）
    {
        let mut v: Vec<f64> = (0..nxy).filter(|&k| sfc[k].land).map(|k| inter[k]).collect();
        v.sort_by(f64::total_cmp);
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        println!("大陆性 interior 分布（陆地 {} 格）：min {:.2}  p10 {:.2}  p50 {:.2}  p90 {:.2}  max {:.2}  mean {:.2}",
            v.len(), q(0.0), q(0.10), q(0.50), q(0.90), q(1.0),
            v.iter().sum::<f64>() / v.len() as f64);
    }

    // 纬度带统计（只统计陆地格）
    println!("{:>10} {:>5} {:>8} {:>8} {:>8} {:>8}", "纬度带", "陆格", "底色min", "底色mean", "底色max", "实际mean");
    let mut bands: Vec<(f64, Vec<usize>)> = Vec::new();
    for lo in (-80..80).step_by(10) {
        bands.push((lo as f64, Vec::new()));
    }
    for k in 0..nxy {
        if !sfc[k].land {
            continue;
        }
        let la = lat[k];
        if let Some((_, v)) = bands.iter_mut().find(|(lo, _)| la >= *lo && la < *lo + 10.0) {
            v.push(k);
        }
    }
    for (lo, ks) in &bands {
        if ks.is_empty() {
            continue;
        }
        let lo = *lo;
        let (mut mn, mut mx, mut sm) = (1e9f64, -1e9f64, 0.0);
        let mut am = 0.0;
        for &k in ks {
            let b = sfc[k].alb;
            mn = mn.min(b);
            mx = mx.max(b);
            sm += b;
            am += surface::albedo(&sfc[k], lat[k]);
        }
        let n = ks.len() as f64;
        println!("{:>10} {:>5} {:>8.3} {:>8.3} {:>8.3} {:>8.3}",
            format!("{lo}..{}", lo + 10.0), ks.len(), mn, sm / n, mx, am / n);
    }

    // 全球面积加权行星反照率：新表 vs 旧公式（固定 0.30 底色）对比
    {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut old = 0.0f64;
        let mut ocean = 0.0f64;
        for k in 0..nxy {
            let a = c.core().area_at(k);
            let la = lat[k];
            num += a * surface::albedo(&sfc[k], la);
            den += a;
            // 旧公式：陆地固定 0.30 底色 + 0.12 湿度压暗，雪推到 0.75
            let oldalb = if sfc[k].land {
                let wet = (sfc[k].soil / surface::SOIL_MAX).clamp(0.0, 1.0);
                let base = 0.30 - 0.12 * wet;
                let sn = (sfc[k].snow / 50.0).min(1.0);
                base + (0.75 - base) * sn
            } else {
                let a_ice = surface::ice_cover(sfc[k].ice);
                (1.0 - a_ice) * surface::ocean_albedo(la) + a_ice * surface::ice_albedo(sfc[k].ti)
            };
            old += a * oldalb;
            if !sfc[k].land {
                ocean += a;
            }
        }
        println!("\n全球表面反照率（面积加权）：新表 {:.4}   旧公式 {:.4}   差 {:+.4}",
            num / den, old / den, num / den - old / den);
        println!("海洋面积占比 {:.1}%   陆地 {:.1}%", 100.0 * ocean / den, 100.0 * (den - ocean) / den);
    }

    // 极值定位
    let mut hi = (0usize, 0.0f64);
    let mut lo2 = (0usize, 1e9f64);
    for k in 0..nxy {
        if sfc[k].land {
            if sfc[k].alb > hi.1 {
                hi = (k, sfc[k].alb);
            }
            if sfc[k].alb < lo2.1 {
                lo2 = (k, sfc[k].alb);
            }
        }
    }
    println!("\n最亮陆地格 k={} lat={:.1} alb={:.3} snow={:.0}  ice_frac={:.2}",
        hi.0, lat[hi.0], hi.1, sfc[hi.0].snow, sfc[hi.0].snow / 50.0);
    println!("最暗陆地格 k={} lat={:.1} alb={:.3} soil={:.0}", lo2.0, lat[lo2.0], lo2.1, sfc[lo2.0].soil);

    // 沙漠 vs 雨林：抽样打印若干副热带内陆格
    println!("\n副热带 (15–35°) 陆地格反照率分布（前 10 亮 / 前 5 暗）");
    let mut sub: Vec<(f64, f64, f64)> = Vec::new();
    for k in 0..nxy {
        let la = lat[k].abs();
        if sfc[k].land && (15.0..35.0).contains(&la) {
            sub.push((sfc[k].alb, lat[k], sfc[k].soil));
        }
    }
    sub.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (b, la, so) in sub.iter().take(10) {
        println!("  alb={:.3} lat={:+.1} soil={:.0}", b, la, so);
    }
    for (b, la, so) in sub.iter().rev().take(5) {
        println!("  alb={:.3} lat={:+.1} soil={:.0}", b, la, so);
    }
}
