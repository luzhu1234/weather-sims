//! 半球对称性检查：北/南半球的陆地占比、平均海拔、按纬度带的分布。
//! 用来解释"北半球高纬偏冷、南半球中纬偏暖"是否来自陆海分布不对称。
//!
//! 用法：terr_hemi [seed]

use weather_sim::terrain::{Terrain, LAT_MAX};

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20240601);

    // 用三个分辨率对比，确认结论不依赖分辨率
    for (nx, ny) in [(96usize, 48usize), (192, 96), (384, 192)] {
        let mut t = Terrain::new(768, 384, nx, ny);
        t.generate(seed);

        println!("===== {nx}x{ny}  seed {seed} =====");
        // 半球统计（按模式格：lat = LAT_MAX - dlat*(j+0.5)）
        let (mut n_land, mut n_tot, mut s_land, mut s_tot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut n_elev, mut s_elev) = (0.0f64, 0.0f64);
        let (mut n_std, mut s_std) = (0.0f64, 0.0f64);
        let dlat = 2.0 * LAT_MAX / ny as f64;
        for j in 0..ny {
            let lat = LAT_MAX - dlat * (j as f64 + 0.5);
            for i in 0..nx {
                let k = j * nx + i;
                let e = t.mean[k] as f64;
                if lat > 0.0 {
                    n_tot += 1.0;
                    n_elev += e;
                    n_std += t.std[k] as f64;
                    if t.land_frac[k] > 0.5 {
                        n_land += 1.0;
                    }
                } else {
                    s_tot += 1.0;
                    s_elev += e;
                    s_std += t.std[k] as f64;
                    if t.land_frac[k] > 0.5 {
                        s_land += 1.0;
                    }
                }
            }
        }
        println!(
            "  北半球：陆地 {:5.1}%  平均海拔 {:7.1} m  地形起伏σ {:6.1} m",
            n_land / n_tot * 100.0,
            n_elev / n_tot,
            n_std / n_tot
        );
        println!(
            "  南半球：陆地 {:5.1}%  平均海拔 {:7.1} m  地形起伏σ {:6.1} m",
            s_land / s_tot * 100.0,
            s_elev / s_tot,
            s_std / s_tot
        );
        println!(
            "  差异：陆地面占比 {:+.1} 个百分点",
            (n_land / n_tot - s_land / s_tot) * 100.0
        );

        // 按 10° 带打印陆地占比，找不对称发生在哪个纬度
        println!("  纬度带陆地占比：");
        let bands = [
            (60.0, 80.0),
            (40.0, 60.0),
            (20.0, 40.0),
            (0.0, 20.0),
            (-20.0, 0.0),
            (-40.0, -20.0),
            (-60.0, -40.0),
            (-80.0, -60.0),
        ];
        for (lo, hi) in bands {
            let (mut l, mut n) = (0.0, 0.0);
            for j in 0..ny {
                let lat = LAT_MAX - dlat * (j as f64 + 0.5);
                if lat >= lo && lat < hi {
                    for i in 0..nx {
                        if t.land_frac[j * nx + i] > 0.5 {
                            l += 1.0;
                        }
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                println!(
                    "    {:>6.0} ~ {:>5.0}: 陆地 {:5.1}%{}",
                    lo,
                    hi,
                    l / n * 100.0,
                    if (lo >= 0.0) != (hi > 0.0) && lo < 0.0 { "" } else { "" }
                );
            }
        }
        println!();
    }
}
