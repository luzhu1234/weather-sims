//! 区分噪声源：地形（sigma 坐标 PGF 误差，经典问题）vs 质量通量/连续方程格式。
//!
//! 两个实验，都跑到 day 10，量 slp 的格点粗糙度 + 碎段数：
//!  * 有地形（真实）
//!  * 无地形（flat，ps 只由动力+物理决定，没有 sigma PGF 的地形项）
//!
//! 判据：
//!  * flat 明显更光滑 → 主因是地形（修：地形低通 / PGF 改进 / ps 扩散）
//!  * flat 一样碎       → 主因是动力格式（修：ps 或散度的高频阻尼）
//!
//! 用法：cargo run --release --example noise_source

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn rough(f: &[f64], nx: usize, ny: usize) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 1..ny - 1 {
        for i in 0..nx {
            let k = j * nx + i;
            lo = lo.min(f[k]);
            hi = hi.max(f[k]);
            let d = 2.0 * f[k] - f[k - nx] - f[k + nx];
            s += d * d;
            n += 1;
        }
    }
    (s / n as f64).sqrt() / (hi - lo).max(1e-12)
}

fn segs(f: &[f64], nx: usize, ny: usize) -> usize {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut n = 0;
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        n += contour_lines(f, nx, ny, lv).iter().filter(|p| p.len() >= 2).count();
        lv += 4.0;
    }
    n
}

fn run(topo: Option<&[f32]>, label: &str, out: &mut std::fs::File) {
    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    match topo {
        Some(t) => {
            c.reset(t);
            c.set_surface_stats(&terr.land_frac, &terr.std);
        }
        None => {
            c.reset(&vec![0.0f32; nx * ny]);
            // ⚠ 必须**同样**传地表统计，否则这一组不只少了地形，还少了
            //   海陆热力对比、陆地 PBL、地形重力波拖曳 —— 那不是"无地形对照"，
            //   而是另一个模式（纯水球）。早先的对照因此被污染。
            c.set_surface_stats(&terr.land_frac, &terr.std);
        }
    }
    c.set_year_len(Orbit::default().year_len);
    let days: f64 = std::env::var("WX_DAYS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    while c.diag().time_days < days {
        c.advance();
    }
    let slp = c.slp_hpa().unwrap().to_vec();
    let ps_cube = c.core().ps_cube().to_vec();
    let mean_ps = ps_cube.iter().sum::<f64>() / ps_cube.len() as f64;
    let rms_ps = (ps_cube.iter().map(|v| (v - mean_ps).powi(2)).sum::<f64>()
        / ps_cube.len() as f64)
        .sqrt();
    writeln!(
        out,
        "{label:<8} day {:.2}:  slp粗度 {:.5}   碎段数 {:>4}   ps相对std {:.3}%   umax {:.1}",
        c.diag().time_days,
        rough(&slp, nx, ny),
        segs(&slp, nx, ny),
        rms_ps / mean_ps * 100.0,
        c.diag().umax
    )
    .ok();
    out.flush().ok();
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/noise_source.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    writeln!(out, "对比：地形 vs 无地形（其余完全相同），day 10").ok();
    out.flush().ok();
    run(Some(&terr.mean), "有地形", &mut out);
    run(None, "无地形", &mut out);
    println!("done → {out_path}");
}
