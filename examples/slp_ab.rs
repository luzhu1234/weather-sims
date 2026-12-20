//! 方案一 + 方案二的 A/B 量化：等压线破碎到底改善了多少。
//!
//! ⚠ 统计口径必须统一：**所有口径都在 4× 上采样场上提取等压线**，
//!   因为 overlay 实际就是在上采样场上跑 marching squares。直接比
//!   "原始输出网格"与"上采样网格"的段数是假比较（分辨率不同，
//!   能分辨出的小闭环数量天然不同）。
//!
//! 四组对照（同一积分状态，只换诊断/插值/过滤口径）：
//!   A 旧公式(瞬时t2m做分母) + 原 Catmull-Rom + 无过滤   ← 改动前现状
//!   B 新公式(平滑温度 + 截断) + 原 Catmull-Rom + 无过滤 ← 只做方案一
//!   C 旧公式 + 限幅 Catmull-Rom + 无过滤                ← 只做方案二.1
//!   D 新公式 + 限幅 Catmull-Rom + 无过滤                ← 方案一 + 方案二.1
//!   E 新公式 + 限幅 Catmull-Rom + 碎环过滤              ← 最终形态
//!
//! 指标：4 hPa 等压线的碎段数（越少越好）+ slp 场格点粗糙度。
//!
//! 用法：
//! ```text
//! cargo run --release --example slp_ab
//! cargo run --release --example slp_ab out.txt
//! ```

use std::io::Write;

use weather_sim::climate::moist::sig_c;
use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const UP: usize = 4;

/// 二阶差分 RMS / 场值域：格点尺度噪声的相对强度。
fn roughness(f: &[f64], nx: usize, ny: usize) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 1..ny - 1 {
        for i in 0..nx {
            let k = j * nx + i;
            let v = f[k];
            lo = lo.min(v);
            hi = hi.max(v);
            let d = 2.0 * v - f[k - nx] - f[k + nx];
            s += d * d;
            n += 1;
        }
    }
    (s / n as f64).sqrt() / (hi - lo).max(1e-12)
}

/// 原 Catmull-Rom（无约束），复刻改动前的 `upsample`，用于 C/A 对照。
fn catmull_free(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
}

/// 旧上采样（无约束）。与 `overlay::upsample` 同结构，只把限幅去掉。
fn upsample_free(field: &[f64], nx: usize, ny: usize, k: usize) -> (Vec<f64>, usize, usize) {
    let (ux, uy) = (nx * k, (ny - 1) * k + 1);
    let mut tmp = vec![0.0; ux * ny];
    for j in 0..ny {
        let row = &field[j * nx..(j + 1) * nx];
        for ui in 0..ux {
            let (i0, s) = (ui / k, (ui % k) as f64 / k as f64);
            let g = |d: i64| row[(i0 as i64 + d).rem_euclid(nx as i64) as usize];
            tmp[j * ux + ui] = catmull_free(g(-1), g(0), g(1), g(2), s);
        }
    }
    let mut out = vec![0.0; ux * uy];
    for ur in 0..uy {
        let (j0, s) = (ur / k, (ur % k) as f64 / k as f64);
        let row = |d: i64| ((j0 as i64 + d).clamp(0, ny as i64 - 1) as usize) * ux;
        let (r0, r1, r2, r3) = (row(-1), row(0), row(1), row(2));
        for ui in 0..ux {
            out[ur * ux + ui] =
                catmull_free(tmp[r0 + ui], tmp[r1 + ui], tmp[r2 + ui], tmp[r3 + ui], s);
        }
    }
    (out, ux, uy)
}

/// 折线球面长度 km（与 overlay 的 `polyline_km` 同口径）。
fn polyline_km(pts: &[(f64, f64)]) -> f64 {
    let mut s = 0.0;
    for w in pts.windows(2) {
        let dlat = w[1].1 - w[0].1;
        let mut dlon = w[1].0 - w[0].0;
        if dlon > 180.0 {
            dlon -= 360.0;
        } else if dlon < -180.0 {
            dlon += 360.0;
        }
        let mlat = 0.5 * (w[0].1 + w[1].1);
        let dx = dlon * 111.2 * mlat.to_radians().cos();
        let dy = dlat * 111.2;
        s += (dx * dx + dy * dy).sqrt();
    }
    s
}

/// 上采样格点索引 → 经纬度，与 `overlay::GridMap::world` **逐字同口径**。
///
/// ⚠ 这里曾经直接把 `contour_lines` 输出的索引当经纬度传给 `polyline_km`，
///   于是 `cos(mlat)` 收到的是一个行号（0..uy），纬度甚至是反的 —— E 列的
///   数字全是假的。必须先把 `ui/UP` 折回模式格、再套 `lon0 + fi*dlon`。
fn grid_to_lonlat(fi: f64, fj: f64, nx: usize, ny: usize) -> (f64, f64) {
    // overlay.rs 里 `GridMap::of_core` 与 `of_terrain` 都按"格心"取原点：
    //   lon0 = -180 + 0.5*dlon,  lat0 = LAT_MAX + 0.5*dlat（dlat < 0）
    // 输出网格是 lat_max..-lat_max 等距、经度全场 360。
    const LAT_MAX: f64 = 80.0;
    let dlon = 360.0 / nx as f64;
    let dlat = -2.0 * LAT_MAX / ny as f64;
    let lon = -180.0 + 0.5 * dlon + fi * dlon;
    let lat = LAT_MAX + 0.5 * dlat + fj * dlat;
    (lon, lat)
}

/// 4 hPa 等压线统计：(碎段数, 平均段长 km, 总长 km)。
///
/// `f` 是**上采样场**，尺寸 `ux×uy`；`contour_lines` 给出的坐标是上采样索引
/// （0..ux, 0..uy），所以要先除以 `UP` 折回模式格，再转经纬度。
fn seg_stats(f: &[f64], ux: usize, uy: usize, min_km: f64, nx: usize, ny: usize) -> (usize, f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (mut segs, mut total) = (0usize, 0.0);
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        for pl in contour_lines(f, ux, uy, lv) {
            if pl.len() < 2 {
                continue;
            }
            // 上采样索引 → 模式格（fi = ui/UP）→ 经纬度
            let ll: Vec<(f64, f64)> = pl
                .iter()
                .map(|&(ui, uj)| grid_to_lonlat(ui as f64 / UP as f64, uj as f64 / UP as f64, nx, ny))
                .collect();
            let km = polyline_km(&ll);
            let closed = pl.len() >= 4 && {
                let (a, b) = (pl[0], pl[pl.len() - 1]);
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
            };
            if closed && km < min_km {
                continue;
            }
            segs += 1;
            total += km;
        }
        lv += 4.0;
    }
    (segs, if segs > 0 { total / segs as f64 } else { 0.0 }, total)
}

/// 旧口径 SLP（改动前实现，逐字复制）：瞬时 t2m 做分母、min(h,2500)、无截断。
fn slp_old(ps: f64, topo: f64, t2m_c: f64) -> f64 {
    const LAPSE_EXP: f64 = 287.0 * 0.0065 / 9.81;
    let h = topo.min(2500.0);
    ps * (1.0 + 0.0065 * h / (t2m_c + 273.15).max(200.0)).powf(1.0 / LAPSE_EXP) / 100.0
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/slp_ab.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建诊断文件失败");

    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    writeln!(out, "方案一 + 方案二 的 A/B 对比（N=48，输出网格 {nx}x{ny}，全部在 {UP}× 上采样场统计）").ok();
    writeln!(
        out,
        "\n  A 旧公式(瞬时t2m) + 原Catmull + 无过滤\n  B 新公式(平滑温度+截断) + 原Catmull + 无过滤\n  C 旧公式 + 限幅Catmull + 无过滤\n  D 新公式 + 限幅Catmull + 无过滤\n  E 新公式 + 限幅Catmull + 碎环过滤(300km) ← 最终形态\n"
    )
    .ok();
    writeln!(
        out,
        "{:>5}  {:>9} {:>9}  {:>7} {:>7} {:>7} {:>7} {:>7}",
        "day", "旧粗度", "新粗度", "A", "B", "C", "D", "E"
    )
    .ok();
    out.flush().ok();

    // 300 km 碎环阈值（与 WX_ISOBAR_MIN_KM 默认一致）
    const MIN_KM: f64 = 300.0;
    // 无过滤
    const NO_FILTER: f64 = 0.0;

    for day in [1.0f64, 2.0, 5.0, 8.0, 10.0, 15.0, 20.0] {
        while c.diag().time_days + 1e-9 < day {
            c.advance();
        }
        let ps_c = c.core().ps_cube().to_vec();
        let topo_c = c.core().topo_cube().to_vec();
        let nxy = ps_c.len();
        let th = c.core().th_cube();
        let mut t_stn = vec![0.0f64; nxy];
        for k in 0..nxy {
            let p = ps_c[k] * sig_c(11) / 101325.0;
            t_stn[k] = th[11 * nxy + k] * p.powf(287.0 / 1004.0);
        }

        // A/C 用旧公式（立方球上算完再 remap）
        let mut slp_old_c = vec![0.0f64; nxy];
        for k in 0..nxy {
            slp_old_c[k] = slp_old(ps_c[k], topo_c[k], t_stn[k] - 273.15);
        }
        let slp_old_out = c.core().remap_to_out(&slp_old_c);
        // B/D/E 用内核当前诊断（已走 slp_cube）
        let slp_new_out = c.slp_hpa().unwrap().to_vec();

        let ro = roughness(&slp_old_out, nx, ny);
        let rn = roughness(&slp_new_out, nx, ny);

        // 统一在上采样场提取
        let (ao, aox, aoy) = upsample_free(&slp_old_out, nx, ny, UP);
        let (bo, box_, boy) = upsample_free(&slp_new_out, nx, ny, UP);
        let (co, cox, coy) = weather_sim::overlay::upsample(&slp_old_out, nx, ny, UP);
        let (do_, dox, doy) = weather_sim::overlay::upsample(&slp_new_out, nx, ny, UP);

        let a = seg_stats(&ao, aox, aoy, NO_FILTER, nx, ny);
        let b = seg_stats(&bo, box_, boy, NO_FILTER, nx, ny);
        let cc = seg_stats(&co, cox, coy, NO_FILTER, nx, ny);
        let d = seg_stats(&do_, dox, doy, NO_FILTER, nx, ny);
        let e = seg_stats(&do_, dox, doy, MIN_KM, nx, ny);

        writeln!(
            out,
            "{:5.1}  {:9.5} {:9.5}  {:7} {:7} {:7} {:7} {:7}",
            c.diag().time_days, ro, rn, a.0, b.0, cc.0, d.0, e.0
        )
        .ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
