//! 单步耗时：`Climate::step` 在完整规模上的 ms/步 与 s/模式日。
//! 用法：step_bench [模式天数]
use std::time::Instant;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let days: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let mut terr = Terrain::new(768, 384, 192, 96);
    terr.generate(20240601);
    let mut c = Climate::new(48, 192, 96, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);

    let spd = c.steps_per_day();
    let steps = (spd * days) as usize;
    println!("steps_per_day={spd:.0} dt={}s dt_phys={}s steps={steps}", c.dt_s(), c.dt_phys());

    let t0 = Instant::now();
    for _ in 0..steps {
        c.step();
    }
    let el = t0.elapsed().as_secs_f64();
    println!("Climate::step  {:.1} ms/步   {:.1} s/模式日", el * 1e3 / steps as f64, el / days);
}
