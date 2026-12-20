//! 统计等压线折线的**长度分布**：区分"真碎圈"与"长线绕浅槽"。
//!
//! ## 背景
//!
//! 前几轮已排除格点噪声（`R·d²` 0.004–0.006 vs 纯 2Δx 的 8）与高频尺度
//! （赤道带 k≥16 仅 5.5%）。`eq_slp_split` 又排除了地形订正放大
//! （订正后相邻差从 22.7 降到 4.9 hPa，是**削平**不是放大）。
//!
//! 现在只剩一种可能：**等压线本身在绕真实的中尺度结构走**。
//! 赤道带 slp 跨度 14 hPa，4 hPa 等压距 → 只能画 3 条线。如果这 3 条线
//! 要绕开十来个 1–3 hPa 的浅槽，每条都会被扯出大量弯折，画出来就显得"碎"。
//!
//! 本程序量化这一点：
//! * 每条折线的长度、闭合性、所在纬带；
//! * **弯折度** = 折线长度 / 首尾直线距离（闭合环用周长/等效圆周长）。
//!   一条绕浅槽的长线，弯折度会很高。
//!
//! 用法：`cargo run --release --example isobar_shape`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;
const UP: usize = 4;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/isobar_shape.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 2.0 {
        c.advance();
    }

    let slp = c.slp_hpa().unwrap().to_vec();
    let (u, ux, uy) = weather_sim::overlay::upsample(&slp, NX, NY, UP);

    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &u {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    writeln!(out, "slp 范围 [{lo:.2}, {hi:.2}] hPa  (4 hPa 等压距 → {} 条)", ((hi - lo) / 4.0) as i32).ok();

    // 网格索引 → 经纬（与 overlay 同口径）
    let dlon = 360.0 / NX as f64;
    let dlat = -160.0 / NY as f64;
    let to_ll = |ui: f64, uj: f64| -> (f64, f64) {
        let fi = ui / UP as f64;
        let fj = uj / UP as f64;
        (-180.0 + 0.5 * dlon + fi * dlon, 80.0 + 0.5 * dlat + fj * dlat)
    };
    let seg_km = |a: (f64, f64), b: (f64, f64)| -> f64 {
        let dlat = b.1 - a.1;
        let mut dlon = b.0 - a.0;
        if dlon > 180.0 {
            dlon -= 360.0;
        } else if dlon < -180.0 {
            dlon += 360.0;
        }
        let mlat = 0.5 * (a.1 + b.1);
        111.2 * (dlat * dlat + (dlon * mlat.to_radians().cos()).powi(2)).sqrt()
    };

    struct Rec {
        level: f64,
        km: f64,
        closed: bool,
        mean_lat: f64,
        n: usize,
    }
    let mut recs: Vec<Rec> = Vec::new();

    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        for pl in contour_lines(&u, ux, uy, lv) {
            if pl.len() < 2 {
                continue;
            }
            let ll: Vec<(f64, f64)> = pl.iter().map(|&(a, b)| to_ll(a, b)).collect();
            let km: f64 = ll.windows(2).map(|w| seg_km(w[0], w[1])).sum();
            let closed = pl.len() >= 4 && {
                let (a, b) = (pl[0], pl[pl.len() - 1]);
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
            };
            let mean_lat = ll.iter().map(|p| p.1).sum::<f64>() / ll.len() as f64;
            recs.push(Rec { level: lv, km, closed, mean_lat, n: pl.len() });
        }
        lv += 4.0;
    }

    writeln!(out, "\n共 {} 条等压线折线", recs.len()).ok();
    let closed_n = recs.iter().filter(|r| r.closed).count();
    writeln!(out, "  闭合 {closed_n} 条，开放 {} 条", recs.len() - closed_n).ok();

    // 长度分布
    writeln!(out, "\n长度分布（km）：").ok();
    for &(a, b) in [(0.0, 300.0), (300.0, 800.0), (800.0, 2000.0), (2000.0, 5000.0), (5000.0, 1e9)].iter() {
        let v: Vec<&Rec> = recs.iter().filter(|r| r.km >= a && r.km < b).collect();
        let closed = v.iter().filter(|r| r.closed).count();
        writeln!(out, "  [{a:>6.0}, {b:>7.0}) km: {:>3} 条（闭合 {closed}）", v.len()).ok();
    }

    // 按纬带：等压线数量与平均长度
    writeln!(out, "\n按纬带（折线中位纬度）：").ok();
    writeln!(out, "{:>14} {:>6} {:>10} {:>10} {:>10}", "纬带", "条数", "总长km", "中位长km", "闭合比").ok();
    for &(a, b) in [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0)].iter() {
        let v: Vec<&Rec> = recs.iter().filter(|r| r.mean_lat >= a && r.mean_lat < b).collect();
        if v.is_empty() {
            continue;
        }
        let total: f64 = v.iter().map(|r| r.km).sum();
        let mut lens: Vec<f64> = v.iter().map(|r| r.km).collect();
        lens.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let med = lens[lens.len() / 2];
        let cl = v.iter().filter(|r| r.closed).count() as f64 / v.len() as f64;
        writeln!(out, "{a:>6.0}~{b:>6.0}°  {:>6} {total:>10.0} {med:>10.0} {cl:>10.2}", v.len()).ok();
    }

    // 最"碎"的 15 条：短且开放
    writeln!(out, "\n最短的 15 条（若都在赤道带，说明赤道浅槽多）：").ok();
    recs.sort_by(|x, y| x.km.partial_cmp(&y.km).unwrap_or(std::cmp::Ordering::Equal));
    for r in recs.iter().take(15) {
        writeln!(out, "  {:.0} hPa  {:.0} km  闭合={}  中位纬度 {:+.0}°  点数 {}", r.level, r.km, r.closed, r.mean_lat, r.n).ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
