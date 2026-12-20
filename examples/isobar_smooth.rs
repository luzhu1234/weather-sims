//! 判定"等压线破碎"的尺度来源：对 slp 场做不同程度平滑，看碎段数怎么变。
//!
//! 如果 1 次 1-2-1 平滑就让段数大幅下降 → 碎是**格点尺度噪声**造成的，
//! 不是真实天气系统（大尺度低压/高压带本身是光滑的闭合曲线）。
//!
//! 用法：cargo run --release --example isobar_smooth

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

/// 1-2-1 平滑一次（x 周期，y 钳制）。
fn smooth(f: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for j in 0..ny {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(ny - 1);
        for i in 0..nx {
            let im = (i + nx - 1) % nx;
            let ip = (i + 1) % nx;
            let c = f[j * nx + i];
            let e = 0.5 * c
                + 0.125 * (f[j * nx + im] + f[j * nx + ip] + f[jm * nx + i] + f[jp * nx + i]);
            out[j * nx + i] = e;
        }
    }
    out
}

fn seg_stats(slp: &[f64], nx: usize, ny: usize) -> (usize, f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in slp {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let (mut segs, mut total) = (0usize, 0.0);
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        for pl in contour_lines(slp, nx, ny, lv) {
            if pl.len() < 2 {
                continue;
            }
            segs += 1;
            for w in pl.windows(2) {
                total += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
            }
        }
        lv += 4.0;
    }
    (segs, if segs > 0 { total / segs as f64 } else { 0.0 }, total)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/isobar_smooth.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 10.0 {
        c.advance();
    }

    let base = c.slp_hpa().unwrap().to_vec();
    writeln!(out, "day {:.2}  平滑次数 → 碎段数 / 平均段长", c.diag().time_days).ok();
    let mut f = base.clone();
    for n in 0..=6 {
        let (segs, mean, total) = seg_stats(&f, nx, ny);
        writeln!(out, "  平滑 {:>2} 次: 段 {:>5}  平均长 {:>7.2}  总长 {:>8.1}", n, segs, mean, total).ok();
        out.flush().ok();
        f = smooth(&f, nx, ny);
    }
    println!("done → {out_path}");
}
