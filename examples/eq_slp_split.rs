//! 分离"赤道碎圈"的两个候选来源：地形订正 vs 真实气压结构。
//!
//! ## 前几轮已经排除的
//!
//! * 格点噪声：`R·d² = rms(∇²slp)·d²/rms(slp)` 全场 0.004–0.006（纯 2Δx 为 8）。
//! * 高频尺度：赤道带 k≥16 只占 5.5%，能量在 k=4–8。
//! * 纯动力振幅：赤道带方差仅 9 hPa²（中纬 40° 是 28 hPa²，赤道**更平缓**）。
//!
//! ## 剩下的嫌疑：地形静力订正
//!
//! `eq_debug` 量到赤道带（|lat|<10°）**74% 的格点是陆地**（1709 陆 / 595 海）。
//! 截图里赤道那片碎圈的底色正是橙色（陆地）。
//!
//! SLP 订正 `p_sl = p_s·(1 + Γz/T)^{1/(RΓ/g)}` 在 z 的梯度上放大：
//!
//! ```text
//! dp_sl/dz ≈ p_s·Γ/(T·LAPSE_EXP)·(1+Γz/T)^{1/LAPSE_EXP - 1}
//! ```
//!
//! 在 1 km 处约 **12 hPa/100m**。赤道陆地地形陡（高原边缘 1 格上升 500 m 很常见），
//! 逐格 500 m 的高差就产生 6 hPa 的订正差 —— 比 4 hPa 等压距还大。
//!
//! 本程序对比三条曲线在赤道带的相邻差：
//! 1. **ps**（未订正，纯动力）
//! 2. **slp**（当前，逐格订正）
//! 3. **slp_sm**（对订正**比率**做平滑后再乘，而不是对输出的 slp 平滑）
//!
//! 若 (2) 的相邻差远大于 (1)，则碎圈来自订正放大 → 解法是平滑订正比率。
//!
//! 用法：`cargo run --release --example eq_slp_split`

use std::io::Write;

use weather_sim::climate::thermo::{self, Orbit};
use weather_sim::climate::Climate;
use weather_sim::model::sigma::sigma_c;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 面积无关的逐行相邻差 99.9 分位（东西向，跨反经线）。
fn adj_p999(f: &[f64], lat_of: impl Fn(usize) -> f64, a: f64, b: f64) -> (f64, usize) {
    let mut ds = Vec::new();
    for j in 0..NY {
        let lat = lat_of(j);
        if lat < a || lat >= b {
            continue;
        }
        for i in 0..NX {
            ds.push((f[j * NX + (i + 1) % NX] - f[j * NX + i]).abs());
        }
    }
    if ds.is_empty() {
        return (f64::NAN, 0);
    }
    let n = ds.len();
    ds.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    (ds[((n as f64 * 0.999) as usize).min(n - 1)], n)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/eq_slp_split.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 8.0 {
        c.advance();
    }

    // 在立方球上重算三条场，再 remap 到输出网格（与 slp_cube 同口径）
    let nxy = c.core().grid().nxy;
    let ps_c = c.core().ps_cube().to_vec();
    let topo_c = c.core().topo_cube().to_vec();
    let th = c.core().th_cube().to_vec();
    let nl = 12usize;
    let mut t_stn = vec![0.0f64; nxy];
    for k in 0..nxy {
        // 最低层气温（与 diagnose_surface 同口径）
        let p = ps_c[k] * sigma_c(nl - 1) / 101325.0;
        t_stn[k] = th[(nl - 1) * nxy + k] * p.powf(287.0 / 1004.0);
    }

    // (1) 纯 ps
    let ps_out = c.core().remap_to_out(&ps_c);
    // (2) 当前 slp（已含温度平滑 + 订正）
    let slp_out = c.slp_hpa().unwrap().to_vec();
    // (3) 对**订正比率**平滑后再乘：ratio = slp_hpa/ps，对 ratio 做 2 次平滑
    let mut ratio_c = vec![0.0f64; nxy];
    for k in 0..nxy {
        let slp_pa = thermo::slp_hpa(ps_c[k], topo_c[k], t_stn[k]) * 100.0;
        ratio_c[k] = slp_pa / ps_c[k].max(1e-9);
    }
    let ratio_sm = c.core().smooth_field(&ratio_c, 2);
    let mut slp_ratio_c = vec![0.0f64; nxy];
    for k in 0..nxy {
        slp_ratio_c[k] = ps_c[k] * ratio_sm[k] / 100.0;
    }
    let slp_ratio_out = c.core().remap_to_out(&slp_ratio_c);

    let lat_of = |j: usize| 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;

    writeln!(out, "赤道带相邻差分解（东西向 p99.9，hPa）").ok();
    writeln!(out, "{:>14} {:>12} {:>12} {:>12} {:>12}", "纬带", "ps(纯动力)", "slp(当前)", "slp(比率平滑)", "比值 slp/ps").ok();
    for &(a, b) in [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0)].iter() {
        let (d1, _) = adj_p999(&ps_out, lat_of, a, b);
        let (d2, _) = adj_p999(&slp_out, lat_of, a, b);
        let (d3, _) = adj_p999(&slp_ratio_out, lat_of, a, b);
        writeln!(out, "{a:>6.0}~{b:>6.0}°  {d1:>12.3} {d2:>12.3} {d3:>12.3} {:>12.2}", d2 / d1.max(1e-9)).ok();
    }

    writeln!(out, "\n赤道带（|lat|<10°）方差与等压线段数对比").ok();
    for (name, f) in [("ps", &ps_out), ("slp(当前)", &slp_out), ("slp(比率平滑)", &slp_ratio_out)] {
        let mut vals = Vec::new();
        for j in 0..NY {
            let lat = lat_of(j);
            if lat.abs() >= 10.0 {
                continue;
            }
            for i in 0..NX {
                vals.push(f[j * NX + i]);
            }
        }
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        let sd = (vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64).sqrt();
        let (lo, hi) = vals.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
        writeln!(out, "  {name:<16} std {sd:>7.2}  范围 [{lo:>7.1}, {hi:>7.1}]  跨度 {:>7.2}", hi - lo).ok();
    }

    // ---- 关键：把赤道带按**陆/海**拆开，分别量 slp 的相邻差与方差 ----
    //
    // 这一条是区分两种机制的判据：
    // * 若陆地格的相邻差显著高于海洋格 → 碎片来自地形订正残差（可以再压）；
    // * 若两者相当 → 碎片是真实的气压结构（不该再压）。
    let land = c.land_mask().map(|m| m.to_vec()).unwrap_or_default();
    writeln!(out, "\n赤道带按陆/海拆分（东西向相邻差 p99.9 与 std，hPa）").ok();
    writeln!(out, "{:>12} {:>8} {:>12} {:>10} {:>10}", "类型", "格数", "adj p99.9", "std", "跨度").ok();
    for (name, want_land) in [("陆地", true), ("海洋", false)] {
        let mut ds = Vec::new();
        let mut vals = Vec::new();
        for j in 0..NY {
            let lat = lat_of(j);
            if lat.abs() >= 10.0 {
                continue;
            }
            for i in 0..NX {
                let k = j * NX + i;
                let is_land = land.get(k).map(|&v| v >= 0.5).unwrap_or(false);
                if is_land != want_land {
                    continue;
                }
                vals.push(slp_out[k]);
                // 相邻差只取同类型的邻居，避免海陆跳变本身被算进来
                let kn = j * NX + (i + 1) % NX;
                let nb_land = land.get(kn).map(|&v| v >= 0.5).unwrap_or(false);
                if nb_land == want_land {
                    ds.push((slp_out[kn] - slp_out[k]).abs());
                }
            }
        }
        if vals.is_empty() {
            continue;
        }
        let m = vals.iter().sum::<f64>() / vals.len() as f64;
        let sd = (vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64).sqrt();
        let (lo, hi) = vals.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
        ds.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let p999 = if ds.is_empty() { f64::NAN } else { ds[((ds.len() as f64 * 0.999) as usize).min(ds.len() - 1)] };
        writeln!(out, "{name:>12} {:>8} {p999:>12.3} {sd:>10.2} {:>10.2}", vals.len(), hi - lo).ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
