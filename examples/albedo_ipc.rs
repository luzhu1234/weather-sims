//! 端到端验证 IPC/笔刷路径：抬地形 → 检查
//! (a) 地形落在**正确位置**（这是 `add_topo_delta` 下标语义 bug 的回归测试）
//! (b) 反照率跟着地形长高而变（高原裸岩 0.26，不是雨林 0.13）
//! (c) 陆地从海里长出来时，`sfc.land` 也翻转

use weather_sim::climate::Climate;
use weather_sim::model::DynCore;

fn main() {
    let (nx, ny) = (48usize, 24usize);
    let mut c = Climate::new(12, nx, ny, 80.0, 7);
    c.reset(&vec![0.0f32; nx * ny]);

    // 找目标：赤道、本初子午线附近的**海洋**格
    let (tlat, tlon) = (0.0f64, 0.0f64);
    let cell = c.cell_of(tlat, tlon).expect("应在网格内");
    println!("目标 cell_of({tlat},{tlon}) = {cell}（输出网格下标，onx*ony={}）", nx * ny);

    // 记录目标位置附近的立方球格（用经纬定位，这是唯一可信的锚）
    let core = c.core();
    let nxy = core.grid().nxy;
    let (glat, glon) = (core.lat_cube(), core.grid().lon.clone());
    let near: Vec<usize> = (0..nxy)
        .filter(|&k| glat[k].abs() < 6.0 && glon[k].abs() < 6.0)
        .collect();
    println!("目标经纬 ±6° 内立方球格 {} 个（nxy={nxy}）", near.len());

    // 通过 IPC 同一条路径抬 4500 m（每天 200 m，需 ~23 天；这里只跑够看趋势）
    DynCore::add_topo_delta(&mut c, cell, 4500.0);

    let per_day = c.steps_per_day() as usize;
    println!("{:>6} {:>9} {:>12} {:>10} {:>8} {:>6}",
        "day", "pending", "目标区topo", "alb", "land?", "远处topo");
    // 「远处」= 对跖点，必须保持 0
    let far: Vec<usize> = (0..nxy)
        .filter(|&k| glat[k].abs() < 6.0 && (glon[k].abs() - 180.0).abs() < 6.0)
        .collect();
    for d in 0..30 {
        for _ in 0..per_day {
            c.step();
        }
        let tc = c.core().topo_cube();
        let tmax = near.iter().map(|&k| tc[k]).fold(0.0f64, f64::max);
        let famax = far.iter().map(|&k| tc[k]).fold(0.0f64, f64::max);
        let albs: Vec<f64> = near
            .iter()
            .filter(|&&k| c.sfc_cube()[k].land)
            .map(|&k| c.sfc_cube()[k].alb)
            .collect();
        let albm = if albs.is_empty() { f64::NAN } else { albs.iter().sum::<f64>() / albs.len() as f64 };
        let nland = near.iter().filter(|&&k| c.sfc_cube()[k].land).count();
        if d % 3 == 2 {
            let iv: Vec<f64> = near.iter().map(|&k| c.interior_cube()[k]).collect();
            println!("{:>6.0} {:>9.0} {:>12.0} {:>10.3} {:>8} {:>6.0} | interior={:.2}",
                c.time_days(), c.core().terrain_pending_max(), tmax, albm,
                format!("{nland}/{}", near.len()), famax,
                iv.iter().sum::<f64>() / iv.len().max(1) as f64);
        }
    }
}
