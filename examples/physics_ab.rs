//! 判定"碎"的第三个候选来源：**物理过程**（逐柱独立，无水平耦合）。
//!
//! ## 为什么查这个
//!
//! 已经排除：
//! * 格点噪声（`R·d²` 0.004–0.006 vs 纯 2Δx 的 8；k≥16 仅 0–5.5%）
//! * 地形订正放大（订正后相邻差 22.7→4.9 hPa，是削平）
//! * 地形本身（用户明确要求"对任意非极端地形都适用"，不能靠改地形拟合地球）
//!
//! 剩下最大的嫌疑是 **M4 湿物理**。关键理由：
//!
//! * 物理是**逐柱独立**计算的（`physics()` 里对每格单独跑 `column`），
//!   列与列之间没有任何水平耦合 —— 这是格点噪声的经典来源；
//! * 它能解释"海洋比陆地更吵"（暖海面对流/PBL 更活跃）、
//!   "赤道闭合环最多"（ITCZ 对流带）、"动力侧加耗散无效"（噪声不在动力里）。
//!
//! ## 判据
//!
//! 同一初值、同一动力核心，只切换 `physics_on`：
//! * 若关掉物理后等压线明显更连续、闭合比显著下降 → 物理是噪声源；
//! * 若两者差不多 → 物理无关，得回去查动力或渲染。
//!
//! 同时量三组数：闭合比、相邻差 p99.9、2Δx 振幅。
//!
//! 用法：`cargo run --release --example physics_ab`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 等压线形态统计：(折线条数, 闭合条数, 中位长度 km, 赤道带折线数, 赤道带闭合比)
fn shape_stats(slp: &[f64], step: f64) -> (usize, usize, f64, usize, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in slp {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let dlon = 360.0 / NX as f64;
    let dlat = -160.0 / NY as f64;
    let mut lens: Vec<f64> = Vec::new();
    let mut closed_n = 0usize;
    let (mut eq_n, mut eq_closed) = (0usize, 0usize);

    let mut lv = (lo / step).ceil() * step;
    while lv < hi {
        for pl in contour_lines(slp, NX, NY, lv) {
            if pl.len() < 2 {
                continue;
            }
            let mut km = 0.0;
            for w in pl.windows(2) {
                let (lon0, lat0) = (-180.0 + 0.5 * dlon + w[0].0 * dlon, 80.0 + 0.5 * dlat + w[0].1 * dlat);
                let (lon1, lat1) = (-180.0 + 0.5 * dlon + w[1].0 * dlon, 80.0 + 0.5 * dlat + w[1].1 * dlat);
                let mut dlonv = lon1 - lon0;
                if dlonv > 180.0 { dlonv -= 360.0; } else if dlonv < -180.0 { dlonv += 360.0; }
                let mlat = 0.5 * (lat0 + lat1);
                km += 111.2 * ((lat1 - lat0).powi(2) + (dlonv * mlat.to_radians().cos()).powi(2)).sqrt();
            }
            let closed = pl.len() >= 4 && {
                let (a, b) = (pl[0], pl[pl.len() - 1]);
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
            };
            if closed { closed_n += 1; }
            let mean_lat = pl.iter().map(|p| 80.0 + 0.5 * dlat + p.1 * dlat).sum::<f64>() / pl.len() as f64;
            if mean_lat.abs() < 10.0 {
                eq_n += 1;
                if closed { eq_closed += 1; }
            }
            lens.push(km);
        }
        lv += step;
    }
    lens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = if lens.is_empty() { 0.0 } else { lens[lens.len() / 2] };
    let eq_ratio = if eq_n == 0 { 0.0 } else { eq_closed as f64 / eq_n as f64 };
    (lens.len(), closed_n, med, eq_n, eq_ratio)
}

/// 东西向相邻差 p99.9（hPa），限定赤道带。
fn adj_p999_eq(slp: &[f64]) -> f64 {
    let mut ds = Vec::new();
    for j in 0..NY {
        let lat = 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;
        if lat.abs() >= 10.0 {
            continue;
        }
        for i in 0..NX {
            ds.push((slp[j * NX + (i + 1) % NX] - slp[j * NX + i]).abs());
        }
    }
    if ds.is_empty() {
        return f64::NAN;
    }
    ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ds[((ds.len() as f64 * 0.999) as usize).min(ds.len() - 1)]
}

fn run(physics: bool, days: f64, out: &mut std::fs::File) {
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    c.physics_on = physics;
    while c.diag().time_days < days {
        c.advance();
    }
    let slp = c.slp_hpa().unwrap().to_vec();
    let (n, cl, med, eq_n, eq_cl) = shape_stats(&slp, 4.0);
    let adj = adj_p999_eq(&slp);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in &slp {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let label = if physics { "物理开" } else { "物理关" };
    writeln!(
        out,
        "{label}  day {days:.0}:  折线 {n:>3}  闭合 {cl:>3}  中位长 {med:>7.0} km  |  赤道带 {eq_n:>3} 条 闭合比 {eq_cl:.2}  相邻差p99.9 {adj:.2} hPa  slp跨度 {:.1} hPa",
        hi - lo
    )
    .ok();
    if std::env::var("WX_PHYSDIAG").map(|v| v == "1").unwrap_or(false) {
        writeln!(out, "\n{}", c.phys_diag_report()).ok();
    }
    out.flush().ok();
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/physics_ab.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let days: f64 = std::env::var("WX_DAYS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3.0);
    writeln!(out, "物理开/关对照（同一初值、同一动力核心）").ok();
    writeln!(out, "  若关物理后闭合比/相邻差显著下降 → 物理是噪声源").ok();
    run(true, days, &mut out);
    run(false, days, &mut out);
    println!("done → {out_path}");
}
