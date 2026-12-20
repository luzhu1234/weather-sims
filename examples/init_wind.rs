//! 检查 t=0 的初始风场与 PGF 倾向：定位"地形导致能量泵"。

use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    for flat in [true, false] {
        let nx = 48;
        let ny = 24;
        let mut terr = Terrain::new(768, 384, nx, ny);
        terr.generate(20240601);
        let mut c = Climate::new(32, nx, ny, 80.0, 7);
        if flat {
            c.reset(&vec![0.0f32; nx * ny]);
        } else {
            c.reset(&terr.mean);
            c.set_surface_stats(&terr.land_frac, &terr.std);
        }
        let core = c.core();
        let u = core.u_raw();
        let ncube = core.grid().nxy;
        // 各层最大风速（t=0）
        let mut layer_max = vec![0.0f64; weather_sim::model::sigma::NL];
        for l in 0..weather_sim::model::sigma::NL {
            let mut m = 0.0f64;
            for k in 0..ncube {
                let v = u[l * ncube + k];
                m = m.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
            }
            layer_max[l] = m;
        }
        println!("{}: t=0 层风速 max = {:?}", if flat { "平地形" } else { "有地形" }, 
            layer_max.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>());
        let d = c.diag();
        println!("   umax {:.1}  ps {:.1}-{:.1} kPa", d.umax,
            core.ps_field().iter().cloned().fold(1e9f64, f64::min) / 1000.0,
            core.ps_field().iter().cloned().fold(0.0f64, f64::max) / 1000.0);
    }
}
