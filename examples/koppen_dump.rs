//! 柯本分类分布：按纬度带统计各类占比，检查是否出现亚马逊/Af、撒哈拉/BW、西伯利亚/Dfc 等。
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let days: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(400.0);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    for _ in 0..(c.steps_per_day() * days) as usize { c.step(); }
    let z = c.climate_zone().unwrap();
    let land = c.land_mask().unwrap();
    let mut cnt = [0usize; 31];
    for k in 0..nx * ny { if land[k] > 0.5 { cnt[z[k] as usize] += 1; } }
    println!("柯本分布（{nx}x{ny}, {days:.0} 天）:");
    let mut v: Vec<(usize, usize)> = (1..31).map(|i| (i, cnt[i])).filter(|&(_, n)| n > 0).collect();
    v.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let tot: usize = v.iter().map(|&(_, n)| n).sum();
    for (i, n) in v {
        println!("  {:>3} {:<24} {:>4} 格 {:>5.1}%", weather_sim::koppen::code(i as u8), weather_sim::koppen::name_zh(i as u8), n, 100.0 * n as f64 / tot as f64);
    }
}
