//! 逐层纬向平均风廓线（判断中纬西风是否存在、在哪一层）。
use weather_sim::climate::Climate;
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(96);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let days: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(60.0);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    let nxy = nx * ny;
    let (mut ua, mut va) = (vec![0.0; NL * nxy], vec![0.0; NL * nxy]);
    let steps = (c.steps_per_day() * days) as usize;
    let avg_from = steps.saturating_sub((c.steps_per_day() * 20.0) as usize);
    let mut cnt = 0.0;
    for s in 1..=steps {
        c.step();
        if s > avg_from {
            let core = c.core();
            let (uo, vo) = core.uv_out();
            for k in 0..NL * nxy { ua[k] += uo[k]; va[k] += vo[k]; }
            cnt += 1.0;
        }
    }
    for v in [&mut ua, &mut va] { v.iter_mut().for_each(|x| *x /= cnt); }
    let zonal = |f: &Vec<f64>, l: usize, j: usize| (0..nx).map(|i| f[l*nxy + j*nx + i]).sum::<f64>() / nx as f64;
    print!("  lat  ");
    for l in [0usize,2,4,6,8,10,11] { print!(" L{l:<4}"); }
    println!();
    for j in (0..ny).step_by((ny/16).max(1)) {
        print!("{:>6.1} ", c.lat_row(j));
        for l in [0usize,2,4,6,8,10,11] { print!("{:>6.1}", zonal(&ua, l, j)); }
        println!();
    }
    println!("\n(σ: L0=0.04 顶 ... L11=0.96 底)");
}
