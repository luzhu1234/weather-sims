//! 打印 t=0 与若干步后各层 θ 平均，判断高层 θ 是否被抽干。

use weather_sim::climate::Climate;
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let days: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let flat = std::env::var("WX_FLAT").is_ok();
    let (nx, ny) = (48, 24);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(24, nx, ny, 80.0, 7);
    if flat {
        c.reset(&vec![0.0f32; nx * ny]);
    } else {
        c.reset(&terr.mean);
        c.set_surface_stats(&terr.land_frac, &terr.std);
    }
    let ncube = c.core().grid().nxy;
    for _ in 0..(c.steps_per_day() as usize * days) {
        c.step();
    }
    let th = c.core().theta_raw();
    print!("day {days} theta mean: ");
    for l in 0..NL {
        let m: f64 = (0..ncube).map(|k| th[l * ncube + k]).sum::<f64>() / ncube as f64;
        print!("{m:.0} ");
    }
    println!();
    // 同时给温度
    let ps = c.core().ps_field();
    print!("day {days} T   mean: ");
    for l in 0..NL {
        let m: f64 = (0..ncube).map(|k| th[l * ncube + k]
            * (ps[k] * ((l as f64 + 0.5) / NL as f64) / 101325.0).powf(287.0 / 1004.0)).sum::<f64>() / ncube as f64;
        print!("{m:.0} ");
    }
    println!();
}
