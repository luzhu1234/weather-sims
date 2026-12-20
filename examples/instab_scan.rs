//! 长积分失稳定位：小网格 + 可选消融开关，按日打印极值。
//!
//! 用法：`instab_scan <N> <nx> <ny> <天数>`
//! 环境变量（置 1 表示**关掉**该机制，用于消融）：
//!   * `WX_NO_K4=1`  → 关双调和 + 二阶水平扩散
//!   * `WX_NO_F=1`   → 关科氏项
//!   * `WX_NO_PGF=1` → 关气压梯度力
//!   * `WX_NO_OVERTURN=1` → 关两层海洋翻转
//!
//! 判据：某天出现 `tmax > 330 K` 或 `tmin < 150 K` 或 `umax > 200` 即视为失稳。

use weather_sim::climate::{moist::sig_c, Climate};
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(24);
    let nx: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ny: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let days: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(40);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(n, nx, ny, 80.0, 7);
    if std::env::var("WX_FLAT").is_ok() {
        c.reset(&vec![0.0f32; nx * ny]);
    } else {
        c.reset(&terr.mean);
        c.set_surface_stats(&terr.land_frac, &terr.std);
    }

    let k4 = std::env::var("WX_NO_K4").is_err();
    let f_on = std::env::var("WX_NO_F").is_err();
    let pgf = std::env::var("WX_NO_PGF").is_err();
    c.core_mut().diag_flags(k4, f_on, pgf);
    if std::env::var("WX_NO_OVERTURN").is_ok() {
        c.overturn_sv = 0.0;
    }
    println!(
        "N={n} out={nx}x{ny} dt={}s k4={k4} f={f_on} pgf={pgf}  (1=on)",
        c.dt_s()
    );

    let per_day = c.steps_per_day() as usize;
    let ncube = c.core().grid().nxy;
    let mut first_bad = None;
    for d in 1..=days {
        for _ in 0..per_day {
            c.step();
        }
        let (tmax, lmax, tmin, lmin) = extremes(&c, ncube);
        let dg = c.diag();
        let g = c.global_stats();
        println!(
            "{:>4}d  T2m {:>7.2}  SST {:>6.2}  OLR {:>8.1}  umax {:>6.1}  nan {:>3}  | [{:>6.1},{:>7.3}] @L{}  [{:>6.1},{:>7.3}] @L{}",
            d, g.t2m, g.sst, g.olr, dg.umax, dg.nan, tmax, 0.0, lmax, tmin, 0.0, lmin
        );
        if first_bad.is_none() && (tmax > 330.0 || tmin < 150.0 || dg.umax > 200.0) {
            first_bad = Some(d);
            println!("*** 第 {d} 天首次失稳（tmax {tmax:.0} / tmin {tmin:.0} / umax {:.0}）", dg.umax);
            break;
        }
    }
    match first_bad {
        None => println!("\n{days} 天内未失稳"),
        Some(d) => println!("\n失稳起始：第 {d} 天"),
    }
}

/// 全层温度极值及其层号。
fn extremes(c: &Climate, ncube: usize) -> (f64, usize, f64, usize) {
    let core = c.core();
    let (th, ps) = (core.theta_raw(), core.ps_field());
    let (mut tmax, mut lmax, mut tmin, mut lmin) = (0.0f64, 0, 1e9f64, 0);
    for l in 0..NL {
        for k in 0..ncube {
            let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
            if t > tmax {
                tmax = t;
                lmax = l;
            }
            if t < tmin {
                tmin = t;
                lmin = l;
            }
        }
    }
    (tmax, lmax, tmin, lmin)
}
