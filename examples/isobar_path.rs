//! 决定性对比：等压线破碎是**场本身**的，还是**画线上采样（Catmull-Rom over-shoot）**放大的？
//!
//! 三条路径，同一个 slp 场：
//!  A. 原始网格 192×96 直接 marching squares（无插值）
//!  B. Catmull-Rom 4× 上采样后提线（当前界面路径）
//!  C. 先对场做 1 次 1-2-1 平滑，再 Catmull 4×（验证"确实是格点噪声"）
//!
//! 判据：
//!  * 若 A 段数 << B → 破碎主要是画线插值放大出来的（可修，改上采样/加平滑）
//!  * 若 A 段数仍很多 → 场本身就碎（要查动力学/物理参数化）
//!
//! 用法：cargo run --release --example isobar_path

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::overlay::upsample;
use weather_sim::terrain::Terrain;

fn smooth(f: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for j in 0..ny {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(ny - 1);
        for i in 0..nx {
            let im = (i + nx - 1) % nx;
            let ip = (i + 1) % nx;
            let c = f[j * nx + i];
            out[j * nx + i] = 0.5 * c
                + 0.125 * (f[j * nx + im] + f[j * nx + ip] + f[jm * nx + i] + f[jp * nx + i]);
        }
    }
    out
}

/// 段数 / 平均段长 / 总长。step=4 hPa；长度单位是**格**（调用方保证 nx*ny 与场匹配）。
fn seg_stats(f: &[f64], nx: usize, ny: usize) -> (usize, f64, f64) {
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
        for pl in contour_lines(f, nx, ny, lv) {
            if pl.len() < 2 {
                continue;
            }
            segs += 1;
            for w in pl.windows(2) {
                total += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
            }
        }
        lv += 4.0;
    }
    (segs, if segs > 0 { total / segs as f64 } else { 0.0 }, total)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/isobar_path.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let (nx, ny) = (192usize, 96usize);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 10.0 {
        c.advance();
    }
    let base = c.slp_hpa().unwrap().to_vec();
    writeln!(out, "day {:.2}", c.diag().time_days).ok();

    // A：原始网格直接提线
    let (sa, ma, ta) = seg_stats(&base, nx, ny);
    writeln!(out, "A 原始网格 {nx}x{ny} 直接提线:        段 {sa:>5}  平均长 {ma:>7.2} 格  总长 {ta:>8.1}").ok();
    out.flush().ok();

    // B：Catmull 4× 上采样（当前界面路径）
    let (ub, uxb, uyb) = upsample(&base, nx, ny, 4);
    let (sb, mb, tb) = seg_stats(&ub, uxb, uyb);
    writeln!(out, "B Catmull-4x 上采样后提线:           段 {sb:>5}  平均长 {mb:>7.2} 上采样格  总长 {tb:>8.1}").ok();

    // C：先平滑再 Catmull 4×
    let sm = smooth(&base, nx, ny);
    let (uc, uxc, uyc) = upsample(&sm, nx, ny, 4);
    let (sc, mc, tc) = seg_stats(&uc, uxc, uyc);
    writeln!(out, "C 平滑1次 + Catmull-4x:              段 {sc:>5}  平均长 {mc:>7.2}  总长 {tc:>8.1}").ok();

    // 换算：上采样格 → 原始格是 /4，便于和 A 同量纲比较
    writeln!(out, "（B/C 平均长换算到原始格: {:.2} / {:.2}）", mb / 4.0, mc / 4.0).ok();
    out.flush().ok();
    println!("done → {out_path}");
}
