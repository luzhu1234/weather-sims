//! 用**紧模板 ∇² 归一化残差**定位格点尺度噪声，按纬带分解。
//!
//! ## 为什么换判据（第一版错在哪）
//!
//! 第一版用 `HF = 2·rms(f − smooth_field(f,1))`。实测所有纬带的 `HF2`（2 次平滑）
//! 都**大于** `HF`（1 次），赤道带 143.8 → 266.1 Pa。纯 2Δx 棋盘模经 2 次平滑应
//! 衰减到 1/4，不可能加倍 —— 说明这个残差主要来自**大尺度梯度**（赤道气压梯度
//! 本来就陡，平滑一步就产生大残差），根本没在挑 2Δx。
//!
//! ## 新判据
//!
//! 紧模板 `∇²_c` 对 2Δx 棋盘模的本征值是 `−8/d²`（2D，四条棱同时反向），对长波
//! 是 `≈ −k²`。取归一化量
//!
//! ```text
//! R(f) = rms(∇²_c f) / rms(f)        // 单位 1/m²
//! ```
//!
//! 对纯 2Δx：`R = 8/d²`；对波数 k 的长波：`R = k²`。于是
//!
//! ```text
//! 2Δx 能量占比 ≈ (R² − k_typ⁴) / ((8/d²)² − k_typ⁴)
//! ```
//!
//! 太绕。直接给两个数更清楚：
//! * `R·d²` —— 纯 2Δx 时 = 8，纯长波时 ≈ (kd)² ≪ 8。**这个数值本身就是
//!   "能量集中在多小尺度"的无量纲度量**，跟场的振幅无关，可跨纬带直接比。
//! * 同时给出 `rms(∇²f)` 的绝对值，看各纬带的噪声强度。
//!
//! 用法：`cargo run --release --example lat_noise`
//! 输出 `target/lat_noise.txt`。

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

const BANDS: [(f64, f64); 7] = [
    (60.0, 80.0),
    (30.0, 60.0),
    (10.0, 30.0),
    (-10.0, 10.0),
    (-30.0, -10.0),
    (-60.0, -30.0),
    (-80.0, -60.0),
];

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/lat_noise.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    writeln!(out, "纬带格点尺度诊断（N=48 立方球，ps 场）").ok();
    writeln!(out, "  R·d² = rms(∇²_c ps)·d² / rms(ps)：纯 2Δx ≈ 8，纯长波 ≪ 8").ok();
    writeln!(out, "  lap = rms(∇²_c ps) 绝对值；std = rms(ps − 纬带均值)").ok();

    let mut last = 0.0f64;
    while c.diag().time_days < 10.0 {
        c.advance();
        let d = c.diag().time_days;
        if d - last < 2.0 - 1e-9 {
            continue;
        }
        last = d;

        let g = c.core().grid();
        let ps = c.core().ps_cube().to_vec();
        let mut lap = vec![0.0f64; g.nxy];
        g.laplace_compact_into(&ps, &mut lap);
        let d2 = g.median_edge_len().powi(2);

        writeln!(out, "\n=== day {d:.1} ===").ok();
        writeln!(
            out,
            "{:>14} {:>9} {:>11} {:>10} {:>10}",
            "纬带", "R·d²", "lap(1/s²)", "std(Pa)", "梯度(Pa/格)"
        )
        .ok();
        for &(lo, hi) in BANDS.iter() {
            let (mut a_lap, mut a_f, mut a_d, mut w) = (0.0, 0.0, 0.0, 0.0);
            let (mut sum, mut wsum) = (0.0, 0.0);
            for k in 0..g.nxy {
                let lat = g.lat[k];
                if lat < lo || lat >= hi {
                    continue;
                }
                let a = g.area[k];
                a_lap += a * lap[k] * lap[k];
                sum += a * ps[k];
                wsum += a;
                w += a;
            }
            if w <= 0.0 {
                continue;
            }
            let m = sum / wsum;
            for k in 0..g.nxy {
                let lat = g.lat[k];
                if lat < lo || lat >= hi {
                    continue;
                }
                let a = g.area[k];
                a_f += a * ps[k] * ps[k];
                let dd = ps[k] - m;
                a_d += a * dd * dd;
            }
            let r_lap = (a_lap / w).sqrt();
            // ⚠ 分母必须用**同变量、同量级**的扰动 std（已扣纬带均值），不能用
            //   raw rms(ps)≈1e5：那样 R·d² 被 1e5 稀释成 0.004–0.006，看着像
            //   "没有格点噪声"，其实是分子分母尺度不一致（Gemini 审稿指出）。
            let sd = (a_d / w).sqrt();
            let _ = a_f;
            writeln!(
                out,
                "{:>6.0}~{:>3.0}°  {:>9.3} {:>11.3e} {:>10.1} {:>10.2}",
                lo,
                hi,
                r_lap * d2 / sd.max(1e-300),
                r_lap,
                sd,
                sd / 200.0
            )
            .ok();
        }
        out.flush().ok();
    }
    println!("done → {out_path}");
}
