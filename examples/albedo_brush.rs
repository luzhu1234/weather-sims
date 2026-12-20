//! 验证**笔刷/IPC 路径**（`set_topo_target` + 限速注入）下反照率是否跟着地形走。
//!
//! 与 `albedo_topo`（走 `reset`，立刻到位）不同，这条路地形是慢慢长高的。

use weather_sim::climate::Climate;
use weather_sim::model::DynCore;

fn main() {
    let (nx, ny) = (48usize, 24usize);
    let mut c = Climate::new(12, nx, ny, 80.0, 7);
    c.reset(&vec![0.0f32; nx * ny]);

    // 平地海洋 → 把 (0N,0E) 附近抬成 4000 m 陆地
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
    let (mut lf, mut sd) = (vec![0.0f32; nx * ny], vec![0.0f32; nx * ny]);
    for k in 0..nx * ny {
        if mean[k] > 0.0 {
            lf[k] = 1.0;
            sd[k] = 400.0;
        }
    }
    // 只交统计 + 目标，不走 reset（模拟笔刷）
    c.set_surface_stats(&lf, &sd);
    DynCore::set_topo_target(&mut c, &mean);

    let core = c.core();
    let nxy = core.grid().nxy;
    let lat = core.lat_cube();
    let lon = core.grid().lon.clone();
    let mut target = 0usize;
    let mut best = 1e9f64;
    for k in 0..nxy {
        if !c.sfc_cube()[k].land {
            continue;
        }
        let d = lat[k] * lat[k] + lon[k] * lon[k];
        if d < best {
            best = d;
            target = k;
        }
    }
    println!("目标格 k={target} lat={:.2} lon={:.2}", lat[target], lon[target]);
    println!("{:>8} {:>10} {:>8} {:>8}", "day", "topo(m)", "alb", "pending");
    let per_day = c.steps_per_day() as usize;
    for d in 0..12 {
        for _ in 0..per_day {
            c.step();
        }
        println!("{:>8.1} {:>10.0} {:>8.3} {:>8.0}",
            c.time_days(), c.core().topo_cube()[target],
            c.sfc_cube()[target].alb, c.core().terrain_pending_max());
    }
}
