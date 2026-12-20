//! 用三种地形各跑一遍，判断是"地形幅度"还是"地形粗糙度"导致失稳。
//!
//! 三种：1) 真实地形  2) 单个光滑高斯山包  3) 真实地形但降幅到 30%

use weather_sim::climate::{moist::sig_c, Climate};
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn mk_topo(kind: &str, nx: usize, ny: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; nx * ny];
    match kind {
        "real" => {
            let mut t = Terrain::new(768, 384, nx, ny);
            t.generate(20240601);
            t.mean.clone()
        }
        "bump" => {
            // 赤道附近一个半径 25° 的 4000 m 高斯山包（完全光滑）
            for j in 0..ny {
                for i in 0..nx {
                    let lat = 80.0 - 160.0 * (j as f64 + 0.5) / ny as f64;
                    let lon = -180.0 + 360.0 * (i as f64 + 0.5) / nx as f64;
                    let d2 = (lat / 25.0).powi(2) + (lon / 30.0).powi(2);
                    v[j * nx + i] = (4000.0 * (-d2).exp()) as f32;
                }
            }
            v
        }
        "real30" => {
            let mut t = Terrain::new(768, 384, nx, ny);
            t.generate(20240601);
            t.mean.iter().map(|x| x * 0.3).collect()
        }
        _ => unreachable!(),
    }
}

fn main() {
    let kind = std::env::args().nth(1).unwrap_or_else(|| "real".into());
    let days: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let (nx, ny) = (48, 24);
    let topo = mk_topo(&kind, nx, ny);
    let (mx, mn) = topo.iter().fold((0.0f32, 1e9f32), |(a, b), &x| (a.max(x), b.min(x)));
    let mut c = Climate::new(24, nx, ny, 80.0, 7);
    c.reset(&topo);
    c.set_surface_stats(&vec![0.5; nx * ny], &vec![100.0; nx * ny]);

    let ncube = c.core().grid().nxy;
    let per_day = c.steps_per_day() as usize;
    println!("地形={kind}  max {mx:.0} m  min {mn:.0} m");
    for d in 1..=days {
        for _ in 0..per_day {
            c.step();
        }
        let (th, ps) = (c.core().theta_raw(), c.core().ps_field());
        let (mut tmax, mut tmin) = (0.0f64, 1e9f64);
        for l in 0..NL {
            for k in 0..ncube {
                let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
                tmax = tmax.max(t);
                tmin = tmin.min(t);
            }
        }
        let dg = c.diag();
        let g = c.global_stats();
        if d % 5 == 0 || tmax > 330.0 || tmin < 150.0 {
            println!("{:>3}d T2m {:>6.2} OLR {:>6.1} umax {:>5.1} | Tmax {tmax:.0} Tmin {tmin:.0}", d, g.t2m, g.olr, dg.umax);
        }
        if tmax > 330.0 || tmin < 150.0 || dg.umax > 200.0 {
            println!("*** {kind} 第 {d} 天失稳");
            return;
        }
    }
    println!("*** {kind} {days} 天未失稳");
}
