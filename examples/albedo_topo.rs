//! 验证"改了地形，反照率会不会跟着变"。
//!
//! 场景：平地整片海洋，把赤道附近一块抬成 4000 m 的高原。
//! 地形注入是限速的（200 m/模式日），所以要看反照率是否**跟着注入进度**走。

use weather_sim::climate::Climate;
use weather_sim::model::DynCore;

fn main() {
    let (nx, ny) = (96usize, 48usize);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&vec![0.0f32; nx * ny]);

    // 造一块高原：以 (0°N, 0°E) 为中心的正方形，抬到 4000 m
    let mut mean = vec![0.0f32; nx * ny];
    for j in 0..ny {
        let lat = 80.0 - 160.0 * (j as f64 + 0.5) / ny as f64;
        for i in 0..nx {
            let lon = -180.0 + 360.0 * (i as f64 + 0.5) / nx as f64;
            if lat.abs() < 8.0 && lon.abs() < 12.0 {
                mean[j * nx + i] = 4000.0;
            }
        }
    }
    // 陆地占比也必须跟着改（否则内核看不见这块新陆地）
    let mut lf = vec![0.0f32; nx * ny];
    let mut sd = vec![0.0f32; nx * ny];
    for k in 0..nx * ny {
        if mean[k] > 0.0 {
            lf[k] = 1.0;
            sd[k] = 400.0;
        }
    }
    c.reset(&mean);
    c.set_surface_stats(&lf, &sd);

    let core = c.core();
    let nxy = core.grid().nxy;
    let lat = core.lat_cube();
    let lon = core.grid().lon.clone();
    // 找一个高原中心附近的立方球格
    let mut target = 0usize;
    let mut best = 1e9f64;
    for k in 0..nxy {
        let (la, lo) = (lat[k], lon[k]);
        if !c.sfc_cube()[k].land {
            continue;
        }
        let d = la * la + lo * lo;
        if d < best {
            best = d;
            target = k;
        }
    }
    println!("目标格 k={target} lat={:.2} lon={:.2} land={} topo={:.0}m alb={:.3}",
        lat[target], lon[target], c.sfc_cube()[target].land,
        c.core().topo_cube()[target], c.sfc_cube()[target].alb);

    let per_day = c.steps_per_day() as usize;
    println!("{:>6} {:>10} {:>10} {:>8}", "day", "topo(m)", "alb", "pending");
    for d in 0..25 {
        for _ in 0..per_day {
            c.step();
        }
        println!("{:>6} {:>10.0} {:>10.3} {:>8.0}",
            c.time_days(), c.core().topo_cube()[target],
            c.sfc_cube()[target].alb, c.core().terrain_pending_max());
    }
}
