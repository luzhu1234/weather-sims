//! 多 seed 半球陆海分布统计：判断"南半球陆地偏多"是单颗种子的偶然还是系统性偏差。
use weather_sim::terrain::{Terrain, LAT_MAX};

fn main() {
    let nx = 192;
    let ny = 96;
    let dlat = 2.0 * LAT_MAX / ny as f64;
    println!("{:>12} {:>8} {:>8} {:>8} {:>9} {:>9}", "seed", "全球陆地", "北半球", "南半球", "N-S差", "热带陆地");
    let mut sum_n = 0.0;
    let mut sum_s = 0.0;
    let mut cnt = 0.0;
    for seed in [1u64, 7, 42, 99, 1234, 20240601, 20260101, 555, 8888, 31415] {
        let mut t = Terrain::new(768, 384, nx, ny);
        t.generate(seed);
        let (mut g, mut n, mut s, mut tr, mut tt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut nt, mut st) = (0.0, 0.0);
        for j in 0..ny {
            let lat = LAT_MAX - dlat * (j as f64 + 0.5);
            for i in 0..nx {
                let is_land = if t.land_frac[j * nx + i] > 0.5 { 1.0 } else { 0.0 };
                g += is_land;
                if lat > 0.0 { n += is_land; nt += 1.0; } else { s += is_land; st += 1.0; }
                if lat.abs() < 20.0 { tr += is_land; tt += 1.0; }
            }
        }
        let (gn, gn_t) = (n / nt, s / st);
        sum_n += gn;
        sum_s += gn_t;
        cnt += 1.0;
        println!("{:>12} {:>7.1}% {:>7.1}% {:>7.1}% {:>+8.1} {:>8.1}%",
            seed, g / (nx * ny) as f64 * 100.0, gn * 100.0, gn_t * 100.0,
            (gn - gn_t) * 100.0, tr / tt * 100.0);
    }
    println!("\n10 颗种子平均：北半球 {:.1}%，南半球 {:.1}%，差 {:+.1} 个百分点",
        sum_n / cnt * 100.0, sum_s / cnt * 100.0, (sum_n - sum_s) / cnt * 100.0);
    println!("地球参考：全球 29%，北半球 39%，南半球 21%（差 +18），热带 25%");
}
