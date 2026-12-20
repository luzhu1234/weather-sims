//! 量赤道带气压场的**空间尺度**：沿纬圈做一维 FFT-like 分解，看能量在哪个波长。
//!
//! ## 为什么需要这个
//!
//! 纬带诊断（`lat_noise`）给出的结论是反直觉的：
//! * `R·d² = rms(∇²ps)·d²/rms(ps)` 在所有纬带都是 **0.004–0.006**，
//!   而纯 2Δx 棋盘模应该是 **8** —— 说明场里**几乎没有格点噪声**；
//! * 但赤道带 `std = 4133 Pa`，是中纬度（1937 Pa）的 2 倍多。
//!
//! 既然不是格点噪声，那"碎"就来自**真实的中小尺度结构**：赤道有密集的
//! 低压/高压单元（ITCZ 扰动、赤道波），每个单元只有 1–3 个格点宽，
//! 4 hPa 等压线绕着它们画就成了一圈圈小岛。
//!
//! 本程序沿**每一条纬圈**做离散 Fourier 分解，把方差按纬向波数分解，
//! 看赤道的能量集中在波数几。如果是波数 20–48（波长 1–2.5 个格点），
//! 那是噪声；如果集中在波数 4–15（波长 3–12 格，约 600–2400 km），
//! 那是可以用物理/参数化处理的真实结构。
//!
//! 用法：`cargo run --release --example lat_spectrum`
//! 输出 `target/lat_spectrum.txt`。

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 沿一条纬圈做 DFT，返回按波数（1..nx/2）的振幅平方（方差谱）。
///
/// 输出网格是等经纬，纬圈确实是周期闭合的，DFT 精确适用。
fn zonal_spectrum(row: &[f64]) -> Vec<f64> {
    let n = row.len();
    let mean = row.iter().sum::<f64>() / n as f64;
    let mut out = Vec::with_capacity(n / 2);
    for k in 1..n / 2 {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in row.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
            let d = v - mean;
            re += d * ang.cos();
            im += d * ang.sin();
        }
        // 振幅平方，按 n 归一化成方差贡献
        out.push((re * re + im * im) * 2.0 / (n as f64 * n as f64));
    }
    out
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/lat_spectrum.txt".into());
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
    let slp = c.slp_hpa().unwrap().to_vec();

    // 选几条代表纬圈：赤道、±15°、±40°、±70°
    // 纬圈选择依据 `crop_bands`：等压线像素密度最高的是 ±50~60°（~56-60%），
    // 其次是 -30~-20°（42%）。所以要重点看这几带，而不是赤道（仅 9%）。
    let rows: [(usize, f64); 9] = [
        (48, 0.0),
        (33, 25.0),
        (24, 40.0),
        (16, 53.0),   // 北半球最密带
        (80, -53.0),  // 南半球最密带
        (62, -23.0),  // -30~-20°，锯齿最明显
        (66, -30.0),
        (6, 70.0),
        (90, -70.0),
    ];

    writeln!(out, "沿纬圈的方差谱（day 8，slp hPa，输出网格 {NX}×{NY}）").ok();
    writeln!(out, "  波数 k 的波长 = {} km；格距约 {} km", 40075 / 1, 40075 / NX).ok();
    writeln!(out, "  末行给出 k=16..47（波长 ≤ 2.5 格）占全部方差的比例").ok();

    for &(j, lat) in rows.iter() {
        let row = &slp[j * NX..(j + 1) * NX];
        let sp = zonal_spectrum(row);
        let total: f64 = sp.iter().sum();
        writeln!(out, "\n--- 纬度 {lat:+.0}° ---").ok();
        // 按波数分组：k=1-3（行星波）, 4-8, 9-15, 16-23, 24-47
        let groups: [(&str, usize, usize); 5] = [
            ("k 1-3   (行星波, >13000km)", 0, 3),
            ("k 4-8   (3000-10000km)", 3, 8),
            ("k 9-15  (1700-3000km)", 8, 15),
            ("k 16-23 (1100-1700km)", 15, 23),
            ("k 24-47 (<1100km, 近格点)", 23, 47),
        ];
        for &(name, a, b) in groups.iter() {
            let s: f64 = sp[a.min(sp.len())..b.min(sp.len())].iter().sum();
            writeln!(out, "  {name:<34} {:>7.1} %  ({:>8.2} hPa²)", s / total.max(1e-300) * 100.0, s).ok();
        }
        let near: f64 = sp[15.min(sp.len())..].iter().sum();
        writeln!(out, "  → k≥16 占比 {:>5.1}%  方差总量 {:>8.1} hPa²", near / total.max(1e-300) * 100.0, total).ok();
    }

    // 赤道带的极值密度：统计 4 hPa 等压线上"闭合小圈"的数量分布
    writeln!(out, "\n提示：若 k≥16 占比很高（>30%），说明碎圈是格点尺度，加耗散有效；").ok();
    writeln!(out, "      若集中在 k 4-15，那是真实中小尺度扰动，需动物理参数化或降低等压距。").ok();
    out.flush().ok();
    println!("done → {out_path}");
}
