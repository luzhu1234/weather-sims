//! 热带（|lat|<25°）陆地的海拔与经度分布：判断赤道槽过深、ITCZ 偏南是否由地形造成。
use weather_sim::terrain::{Terrain, LAT_MAX};

fn main() {
    let (nx, ny) = (192usize, 96usize);
    let mut t = Terrain::new(768, 384, nx, ny);
    t.generate(20240601);
    let dlat = 2.0 * LAT_MAX / ny as f64;
    let dlon = 360.0 / nx as f64;

    let (mut land, mut tot, mut elev_sum, mut elev_n) = (0.0, 0.0, 0.0, 0.0);
    let mut south_ocean = 0.0;
    let mut north_ocean = 0.0;
    let mut south_tot = 0.0;
    let mut north_tot = 0.0;
    for j in 0..ny {
        let lat = LAT_MAX - dlat * (j as f64 + 0.5);
        if lat.abs() >= 25.0 { continue; }
        for i in 0..nx {
            let k = j * nx + i;
            tot += 1.0;
            if t.land_frac[k] > 0.5 {
                land += 1.0;
                elev_sum += t.mean[k] as f64;
                elev_n += 1.0;
            } else {
                if lat > 0.0 { north_ocean += 1.0; } else { south_ocean += 1.0; }
            }
            if lat > 0.0 { north_tot += 1.0 } else { south_tot += 1.0 }
        }
    }
    println!("热带 |lat|<25°：陆地 {:.1}%（地球 25%）", land / tot * 100.0);
    println!("  陆地平均海拔 {:.0} m（地球热带陆地约 400 m）", elev_sum / elev_n);
    println!("  热带海洋占比：北 {:.1}%  南 {:.1}%", north_ocean / north_tot * 100.0, south_ocean / south_tot * 100.0);

    // 按 5° 带打印，看 ITCZ 附近哪边海多
    println!("\n  纬度带（海洋占比 / 陆地平均海拔）：");
    for band in [(-25i32, -20), (-20, -15), (-15, -10), (-10, -5), (-5, 0), (0, 5), (5, 10), (10, 15), (15, 20), (20, 25)] {
        let (mut oc, mut tt, mut es, mut en) = (0.0, 0.0, 0.0, 0.0);
        for j in 0..ny {
            let lat = LAT_MAX - dlat * (j as f64 + 0.5);
            if lat < band.0 as f64 || lat >= band.1 as f64 { continue; }
            for i in 0..nx {
                let k = j * nx + i;
                tt += 1.0;
                if t.land_frac[k] > 0.5 { es += t.mean[k] as f64; en += 1.0; } else { oc += 1.0 }
            }
        }
        if tt > 0.0 {
            println!("  {:>4}~{:<4}°: 海洋 {:5.1}%   陆地海拔 {:6.0} m",
                band.0, band.1, oc / tt * 100.0, if en > 0.0 { es / en } else { 0.0 });
        }
    }
    let _ = dlon;
}
