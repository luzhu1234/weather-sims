//! 顶层（sponge 区）诊断：初始化后的逐层 θ/T/Q/加热率，以及若干步后的变化。
//!
//! 用法：`top_diag <N> <nx> <ny> [步数]`

use weather_sim::climate::{moist::sig_c, Climate};
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(24);
    let nx: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ny: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let steps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(n, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);

    let report = |c: &Climate, tag: &str, ncube: usize| {
        let core = c.core();
        let (th, ps) = (core.theta_raw(), core.ps_field());
        let q = core.q_cube();
        println!("\n=== {tag} ===");
        println!("{:<4} {:>10} {:>10} {:>10} {:>10} {:>10}", "L", "sig", "T_min", "T_max", "T_mean", "q_mean");
        for l in 0..NL.min(4) {
            let mut tmin = 1e9f64;
            let mut tmax = 0.0f64;
            let mut tsum = 0.0;
            let mut qsum = 0.0;
            for k in 0..ncube {
                let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
                tmin = tmin.min(t);
                tmax = tmax.max(t);
                tsum += t;
                qsum += q[l * ncube + k];
            }
            println!("L{:<3} {:>10.4} {:>10.2} {:>10.2} {:>10.2} {:>10.3e}",
                l, sig_c(l), tmin, tmax, tsum / ncube as f64, qsum / ncube as f64);
        }
        // 底层也看一眼
        let l = NL - 1;
        let mut tsum = 0.0;
        for k in 0..ncube {
            tsum += th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
        }
        println!("L{:<3} {:>10.4} {:>10} {:>10} {:>10.2}", NL - 1, sig_c(NL - 1), "", "", tsum / ncube as f64);
    };

    let ncube = c.core().grid().nxy;
    report(&c, "初始化后 (t=0)", ncube);
    // 按小时打印：定位失稳从哪一小时的哪一层开始
    let per_day = c.steps_per_day() as usize;
    let hours = steps / 24;
    for h in 1..=hours {
        for _ in 0..(per_day / 24 + 1) {
            c.step();
        }
        let core = c.core();
        let (th, ps) = (core.theta_raw(), core.ps_field());
        let mut worst = (1e9f64, 0usize);
        for l in 0..NL {
            for k in 0..ncube {
                let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
                if t < worst.0 {
                    worst = (t, l);
                }
            }
        }
        // 同时看顶层加热率与 q
        let top_t = |l: usize| -> f64 {
            let mut s = 0.0;
            for k in 0..ncube {
                s += th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
            }
            s / ncube as f64
        };
        let q0: f64 = (0..ncube).map(|k| core.q_cube()[k]).sum::<f64>() / ncube as f64;
        println!("h{:>3}  Tmin {:>7.2}K @L{}  | L0 {:>7.2} L1 {:>7.2} L2 {:>7.2}  q0 {:.2e}",
            h, worst.0, worst.1, top_t(0), top_t(1), top_t(2), q0);
        if worst.0 < 150.0 {
            println!("*** 小时 {h} 失稳");
            break;
        }
    }
}

