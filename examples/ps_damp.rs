//! 诊断：给 ps 加 ∇⁴ 高频阻尼，看等压线碎段数降多少。
//!
//! 背景：等压线"破碎"源于 σ 坐标 PGF 相消误差在 2Δx 尺度堆积的噪声。
//! 换 PGF 算子的两条路都失败（参考态相减=恒等式；对数温度=破坏伴随性）。
//! 这条路是**治标**的：直接对 ps 做双调和阻尼，把格点尺度噪声压掉。
//!
//! 关键前提：`Σ area·∇⁴f ≡ 0`（内部棱两侧 nv 严格反号 + 球面闭合），
//! 所以阻尼不改变总质量。本程序先验证这条，再量效果。
//!
//! 用法：cargo run --release --example ps_damp [tau_hours]
//!   tau_hours 是 2Δx 的 e-folding 时标（默认 24h；越大越弱）

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn segs(f: &[f64]) -> (usize, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (mut n, mut total) = (0usize, 0.0);
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        for pl in contour_lines(f, NX, NY, lv) {
            if pl.len() < 2 {
                continue;
            }
            n += 1;
            for w in pl.windows(2) {
                total += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
            }
        }
        lv += 4.0;
    }
    (n, if n > 0 { total / n as f64 } else { 0.0 })
}

/// 每步对立方球 ps 做一次 ∇⁴ 阻尼：ps ← ps − dt·κ4·∇⁴ps。
/// κ4 = d⁴/(16τ)，d 取中位棱长（与动量侧同口径）。
fn damp_ps(c: &mut Climate, tau_sec: f64) {
    let g = c.core().grid();
    let d = g.median_edge_len();
    let k4 = d.powi(4) / (16.0 * tau_sec);
    let dt = c.core().dt_s();
    let nxy = g.nxy;
    // ∇⁴ps = ∇²(∇²ps)，两次 laplace_into
    let mut l2 = vec![0.0f64; nxy];
    let mut l4 = vec![0.0f64; nxy];
    let mut scr = vec![[0.0f64; 3]; nxy];
    {
        let ps = c.core().ps_cube();
        g.laplace_into(ps, &mut l2, &mut scr);
    }
    c.core_mut().grid().laplace_into(&l2.clone(), &mut l4, &mut scr);
    let ps = c.core_mut().ps_cube_mut();
    for k in 0..nxy {
        ps[k] -= dt * k4 * l4[k];
    }
}

fn run(tau_sec: f64, label: &str, out: &mut std::fs::File) {
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    // 阻尼在主循环里每步做
    let mut day_mark = 0.0f64;
    let mut mass0 = 0.0f64;
    while c.diag().time_days < 10.0 {
        c.advance();
        if tau_sec > 0.0 {
            damp_ps(&mut c, tau_sec);
        }
        if day_mark == 0.0 {
            mass0 = c.mass_integral();
            day_mark = 1e-9;
        }
        let d = c.diag().time_days;
        if (d - (d as f64).floor()).abs() < 1e-6 && d > day_mark {
            let slp = c.slp_hpa().unwrap().to_vec();
            let (n, mean) = segs(&slp);
            let dm = (c.mass_integral() - mass0) / mass0;
            writeln!(out, "{label:<16} day {d:5.2}  碎段 {n:>4}  平均长 {mean:>6.2}  质量漂移 {dm:+.2e}").ok();
            out.flush().ok();
            day_mark = d + 0.5;
        }
    }
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/ps_damp.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let tau_h: f64 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(24.0);
    writeln!(out, "ps 高频阻尼对照（τ = {tau_h} h 的 2Δx e-folding）").ok();
    out.flush().ok();
    run(0.0, "无阻尼", &mut out);
    run(tau_h * 3600.0, "有阻尼", &mut out);
    println!("done → {out_path}");
}
