//! 定位 tmin 格：打印它的 ps、θ、纬度、地形，判断"低温"是真是假。

use weather_sim::climate::{moist::sig_c, Climate};
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(24);
    let nx: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ny: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let days: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(n, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);

    let ncube = c.core().grid().nxy;
    let per_day = c.steps_per_day() as usize;
    for d in 1..=days {
        for _ in 0..per_day {
            c.step();
        }
        let core = c.core();
        let (th, ps) = (core.theta_raw(), core.ps_field());
        let topo = core.topo_cube();
        let mut worst = (1e9f64, 0usize, 0usize);
        for l in 0..NL {
            for k in 0..ncube {
                let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
                if t < worst.0 {
                    worst = (t, l, k);
                }
            }
        }
        let (t, l, k) = worst;
        let lat = c.core().lat_at(k);
        let ts = c.sfc_cube()[k].ts;
        println!(
            "day {d}: Tmin {:.2} K @L{} cell {} | lat {:.1} | ps {:.1} kPa | theta {:.2} K | topo {:.0} m | SST {:.1} K",
            t, l, k, lat, ps[k] / 1000.0, th[l * ncube + k], topo[k], ts
        );
    }

    // 全局 ps 分布 + 各层平均
    let core = c.core();
    let ps = core.ps_field();
    let mut pmin = (1e9f64, 0usize);
    let mut pmax = (0.0f64, 0usize);
    for k in 0..ncube {
        if ps[k] < pmin.0 {
            pmin = (ps[k], k);
        }
        if ps[k] > pmax.0 {
            pmax = (ps[k], k);
        }
    }
    println!(
        "\nps 范围 {:.1}–{:.1} kPa @topo {:.0}/{:.0} m",
        pmin.0 / 1000.0, pmax.0 / 1000.0, core.topo_cube()[pmin.1], core.topo_cube()[pmax.1]
    );
    let th = core.theta_raw();
    for l in 0..4 {
        let mut smin = 1e9f64;
        let mut smax = 0.0f64;
        let mut ssum = 0.0;
        for k in 0..ncube {
            let v = th[l * ncube + k];
            smin = smin.min(v);
            smax = smax.max(v);
            ssum += v;
        }
        println!("L{l} theta: min {smin:.1} max {smax:.1} mean {:.1}", ssum / ncube as f64);
    }
}
