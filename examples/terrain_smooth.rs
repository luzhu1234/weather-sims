//! 决定性：地形仍存在、但只做低通，看碎段数掉多少。
//!
//! 区分两种"地形致碎"机制：
//!  * 若仅平滑地形（保留海陆与山系，去掉格点尺度起伏）就大幅变光滑
//!    → 主因是**地形的高频内容被 σ 坐标 PGF 放大**；修地形/加参考廓线即有效。
//!  * 若平滑地形也照样碎 → 是 PGF 在真实陡坡上的**双项相消截断误差**本身；
//!    必须改 PGF 离散（参考廓线 / Coriolis 型）。
//!
//! 四组，都跑到 day 5（有地形基线此时约 520 段）：
//!  A 原始地形  B 地形平滑1次  C 地形平滑2次  D 无地形
//!
//! 用法：cargo run --release --example terrain_smooth

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn smooth(f: &[f32], passes: usize) -> Vec<f32> {
    let mut cur = f.to_vec();
    for _ in 0..passes {
        let mut out = vec![0.0f32; NX * NY];
        for j in 0..NY {
            let jm = j.saturating_sub(1);
            let jp = (j + 1).min(NY - 1);
            for i in 0..NX {
                let im = (i + NX - 1) % NX;
                let ip = (i + 1) % NX;
                let c = cur[j * NX + i];
                out[j * NX + i] = 0.5 * c
                    + 0.125 * (cur[j * NX + im] + cur[j * NX + ip] + cur[jm * NX + i] + cur[jp * NX + i]);
            }
        }
        cur = out;
    }
    cur
}

fn rough(f: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 1..NY - 1 {
        for i in 0..NX {
            let k = j * NX + i;
            lo = lo.min(f[k]);
            hi = hi.max(f[k]);
            let d = 2.0 * f[k] - f[k - NX] - f[k + NX];
            s += d * d;
            n += 1;
        }
    }
    (s / n as f64).sqrt() / (hi - lo).max(1e-12)
}

fn segs(f: &[f64]) -> usize {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut n = 0;
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        n += contour_lines(f, NX, NY, lv).iter().filter(|p| p.len() >= 2).count();
        lv += 4.0;
    }
    n
}

fn run(topo: &[f32], label: &str, out: &mut std::fs::File) {
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(topo);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    // 用平滑后的地形作为**目标**，让内核的限速注入也走平滑地形
    let mean: Vec<f32> = topo.to_vec();
    while c.diag().time_days < 5.0 {
        c.set_topo_target(&mean);
        c.advance();
    }
    let slp = c.slp_hpa().unwrap().to_vec();
    // 地形自身粗糙度（在模式网格上的目标场）
    let topo64: Vec<f64> = topo.iter().map(|&v| v as f64).collect();
    writeln!(
        out,
        "{label:<12} day {:.2}:  slp粗度 {:.5}  碎段数 {:>4}   topo粗度 {:.4}   umax {:.1}",
        c.diag().time_days, rough(&slp), segs(&slp), rough(&topo64), c.diag().umax
    )
    .ok();
    out.flush().ok();
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/terrain_smooth.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let base = terr.mean.clone();
    writeln!(out, "地形平滑对等压线破碎的影响（day 5）").ok();
    out.flush().ok();
    run(&base, "原始地形", &mut out);
    run(&smooth(&base, 1), "平滑1次", &mut out);
    run(&smooth(&base, 2), "平滑2次", &mut out);
    run(&vec![0.0f32; NX * NY], "无地形", &mut out);
    println!("done → {out_path}");
}
