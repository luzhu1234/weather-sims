//! 追踪单个格子的逐小时演化：θ/T/q/云/加热率，找出是什么在掏空高层。

use weather_sim::climate::{moist::sig_c, Climate};
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let (nx, ny) = (48, 24);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(24, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);

    let ncube = c.core().grid().nxy;
    let per_day = c.steps_per_day() as usize;
    // 先跑 2 天找到最冷格
    for _ in 0..(per_day * 2) {
        c.step();
    }
    let (th, ps) = (c.core().theta_raw().to_vec(), c.core().ps_field().to_vec());
    let mut worst = (1e9f64, 0usize, 0usize);
    for l in 0..NL {
        for k in 0..ncube {
            let t = th[l * ncube + k] * (ps[k] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
            if t < worst.0 {
                worst = (t, l, k);
            }
        }
    }
    let (_, _, k0) = worst;
    let lat = c.core().lat_at(k0);
    let lon = c.core().grid().lon[k0];
    println!("追踪格 k={k0}  lat {lat:.1} lon {lon:.1} topo {:.0} m land {}",
        c.core().topo_cube()[k0], c.sfc_cube()[k0].land);

    // 追踪该格及其 4 邻格的逐层状态，跑 1 天，每小时一次
    let nbs = c.core().neighbors(k0);
    for h in 0..24 {
        for _ in 0..(per_day / 24) {
            c.step();
        }
        let (th, ps) = (c.core().theta_raw().to_vec(), c.core().ps_field().to_vec());
        let q = c.core().q_cube().to_vec();
        let l = 1;
        let t0 = th[l * ncube + k0] * (ps[k0] * sig_c(l) / 101325.0).powf(287.0 / 1004.0);
        let tmin_nb = nbs
            .iter()
            .map(|&n| th[l * ncube + n] * (ps[n] * sig_c(l) / 101325.0).powf(287.0 / 1004.0))
            .fold(1e9f64, f64::min);
        println!(
            "h{h:>2}: L1 T {:.1} K  theta {:.1}  ps {:.1} kPa  q {:.2e}  | 邻格 Tmin {:.1}",
            t0, th[l * ncube + k0], ps[k0] / 1000.0, q[l * ncube + k0], tmin_nb
        );
    }
}
