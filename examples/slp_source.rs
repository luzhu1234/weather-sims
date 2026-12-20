//! 定位等压线破碎的来源：立方球 ps 场本身 vs 重映射到输出网格 vs 地形订正。
//!
//! 输出（day 10）：
//!  * 立方球 ps 的格点粗糙度
//!  * 输出网格 slp 的格点粗糙度，分海/陆
//!  * 地形 h 的格点粗糙度
//!  * slp 与环境（纬向平均）偏差的尺度谱：粗尺度 vs 格点尺度各占多少
//!
//! 用法：cargo run --release --example slp_source

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

/// 二阶差分（去掉线性趋势）的 RMS，用场值范围归一化。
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

/// 同一个粗糙度，但只统计 `mask[k]` 为真的格（用左右邻居，保证成对可比）。
fn rough_masked(f: &[f64], nx: usize, ny: usize, mask: &[bool]) -> (f64, usize) {
    let mut s = 0.0;
    let mut n = 0usize;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 1..ny - 1 {
        for i in 0..nx {
            let k = j * nx + i;
            if !mask[k] {
                continue;
            }
            lo = lo.min(f[k]);
            hi = hi.max(f[k]);
            let d = 2.0 * f[k] - f[k - nx] - f[k + nx];
            s += d * d;
            n += 1;
        }
    }
    if n == 0 || !(lo <= hi) {
        return (f64::NAN, 0);
    }
    ((s / n as f64).sqrt() / (hi - lo).max(1e-12), n)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/slp_source.txt".into());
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

    // --- 立方球侧 ---
    let ps_cube = c.core().ps_cube().to_vec();
    let topo_cube = c.core().topo_cube().to_vec();
    let n_cube = ps_cube.len();
    let cn = ((n_cube / 6) as f64).sqrt().round() as usize;
    let mean_ps = ps_cube.iter().sum::<f64>() / n_cube as f64;
    let rms_ps = (ps_cube.iter().map(|v| (v - mean_ps).powi(2)).sum::<f64>() / n_cube as f64).sqrt();
    writeln!(out, "立方球 N={cn}  格数={n_cube}").ok();
    writeln!(out, "  ps 均值 {:.1} Pa  标准差 {:.2} Pa  (相对 {:.3}%)",
        mean_ps, rms_ps, rms_ps / mean_ps * 100.0).ok();
    writeln!(out, "  topo 立方球 粗糙度(1D 邻差代理) {:.4}",
        rough_1d(&topo_cube, cn)).ok();

    // --- 输出网格侧 ---
    let slp = c.slp_hpa().unwrap().to_vec();
    let t2m = c.t2m_c().unwrap().to_vec();
    let land = c.land_mask().map(|m| m.to_vec()).unwrap_or_default();
    // 地形在输出网格上：从 Climate 拿到 topo? 没有直给，用 Terrain 的 mean 近似
    let topo_out: Vec<f64> = terr.mean.iter().map(|&v| v as f64).collect();

    writeln!(out, "输出网格 {nx}x{ny}").ok();
    writeln!(out, "  slp 粗糙度(全)   {:.5}", rough(&slp, nx, ny)).ok();
    writeln!(out, "  slp 粗糙度(海)   {:.5}", rough_masked(&slp, nx, ny, &land.iter().map(|&v| v < 0.5).collect::<Vec<_>>()).0).ok();
    writeln!(out, "  slp 粗糙度(陆)   {:.5}", rough_masked(&slp, nx, ny, &land.iter().map(|&v| v >= 0.5).collect::<Vec<_>>()).0).ok();
    writeln!(out, "  t2m 粗糙度       {:.5}", rough(&t2m, nx, ny)).ok();
    writeln!(out, "  topo 粗糙度      {:.5}", rough(&topo_out, nx, ny)).ok();

    // --- 海上是否也碎：海面 ps 没有地形订正，若海上也碎 → 动力学/重映射问题 ---
    let sea_frac = land.iter().filter(|&&v| v < 0.5).count() as f64 / (nx * ny) as f64;
    writeln!(out, "  海洋占比 {:.1}%", sea_frac * 100.0).ok();
    out.flush().ok();
    println!("done → {out_path}");
}

/// 一维邻近差分的 RMS（立方球没有规则"行"，用这个做粗代理）。
fn rough_1d(f: &[f64], _n: usize) -> f64 {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let mut s = 0.0;
    for w in f.windows(2) {
        let d = w[1] - w[0];
        s += d * d;
    }
    (s / (f.len() - 1) as f64).sqrt() / (hi - lo).max(1e-12)
}
