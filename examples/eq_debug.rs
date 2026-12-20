//! 排查"赤道碎圈"：slp 在赤道带的实际取值范围与逐格跳变。
//!
//! ## 已经排除的可能
//!
//! * **不是格点噪声**：`lat_noise` 显示 `R·d² = rms(∇²slp)·d²/rms(slp)`
//!   在所有纬带都是 0.004–0.006，纯 2Δx 应为 8。
//! * **不是高频尺度**：`lat_spectrum` 显示赤道带 k≥16（波长≤2.5 格）只占 5.5%，
//!   能量集中在 k=4–8（3000–10000 km）。
//!
//! ## 本程序要看什么
//!
//! 赤道带方差只有 9 hPa²（std ≈ 3 hPa）。4 hPa 等压距比这个还大 ——
//! 按道理赤道带上**几乎不该有等压线**。但截图里赤道满是碎圈。
//!
//! 所以要么 (a) slp 的局部范围比方差暗示的大得多（长尾），
//! 要么 (b) 碎圈的成因是**等压线本身的拓扑**（一条长等压线绕过一个 3 hPa
//! 的浅槽会画出一个巨大的闭合环，环里再套环）。必须看实际数值分布。
//!
//! 输出：赤道带（|lat|<10°）slp 的 min/max/分位数，以及**逐格最大相邻差**。
//!
//! 用法：`cargo run --release --example eq_debug`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/eq_debug.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 8.0 {
        c.advance();
    }

    let slp = c.slp_hpa().unwrap().to_vec();
    let land = c.land_mask().map(|m| m.to_vec()).unwrap_or_default();

    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &slp {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    writeln!(out, "全局 slp 范围 [{lo:.1}, {hi:.1}] hPa，跨度 {:.1}", hi - lo).ok();

    // --- 赤道带（|lat| < 10°）逐行统计 ---
    writeln!(out, "\n赤道带逐行（|lat|<10°）：").ok();
    writeln!(out, "{:>5} {:>8} {:>8} {:>8} {:>8} {:>9} {:>9}", "row", "lat", "min", "max", "跨度", "相邻差max", "等压线数").ok();
    for j in 0..NY {
        let lat = 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;
        if lat.abs() > 10.0 {
            continue;
        }
        let row = &slp[j * NX..(j + 1) * NX];
        let rlo = row.iter().cloned().fold(f64::INFINITY, f64::min);
        let rhi = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // 逐格相邻差（东西向，跨反经线）
        let mut dmax = 0.0f64;
        for i in 0..NX {
            let a = row[i];
            let b = row[(i + 1) % NX];
            dmax = dmax.max((b - a).abs());
        }
        // 这条纬圈上 4 hPa 等压线的段数
        let mut nseg = 0usize;
        let mut lv = (rlo / 4.0).ceil() * 4.0;
        while lv < rhi {
            for pl in contour_lines(&slp, NX, NY, lv) {
                // 只数覆盖本行的段
                if pl.iter().any(|p| (p.1 - j as f64).abs() < 0.5) {
                    nseg += 1;
                }
            }
            lv += 4.0;
        }
        writeln!(out, "{j:>5} {lat:>8.1} {rlo:>8.2} {rhi:>8.2} {:>8.2} {dmax:>9.3} {nseg:>9}", rhi - rlo).ok();
    }

    // --- 全局相邻差分布：若赤道带明显高于中纬，说明有局部尖峰 ---
    writeln!(out, "\n各纬带东西向相邻差的 99.9 分位（hPa）：").ok();
    for &(a, b) in [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0)].iter() {
        let mut ds = Vec::new();
        for j in 0..NY {
            let lat = 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;
            if lat < a || lat >= b {
                continue;
            }
            for i in 0..NX {
                ds.push((slp[j * NX + (i + 1) % NX] - slp[j * NX + i]).abs());
            }
        }
        if ds.is_empty() {
            continue;
        }
        ds.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let p999 = ds[((ds.len() as f64 * 0.999) as usize).min(ds.len() - 1)];
        writeln!(out, "  {a:>5.0}~{b:>4.0}°  p99.9 = {p999:.3} hPa  (n={})", ds.len()).ok();
    }

    // --- 陆海对比：赤道带的碎圈是不是在陆地上（地形订正放大） ---
    let mut sea_n = 0usize;
    let mut land_n = 0usize;
    for j in 0..NY {
        let lat = 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;
        if lat.abs() > 10.0 {
            continue;
        }
        for i in 0..NX {
            if land[j * NX + i] >= 0.5 {
                land_n += 1;
            } else {
                sea_n += 1;
            }
        }
    }
    writeln!(out, "\n赤道带陆/海格数：陆 {land_n}，海 {sea_n}").ok();
    out.flush().ok();
    println!("done → {out_path}");
}
