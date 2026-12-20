//! 诊断：等压线"破碎"是模拟刚开始的暂态，还是稳态特征？
//!
//! 指标（都在输出网格 96×48 的 slp 场 + 上采样后的等压线折线）：
//!  * 等压线段数 / 平均段长（格）→ 段数多、段长短 = 碎
//!  * slp 场的格点尺度粗糙度：相邻格二阶差分 RMS / 场标准差
//!
//! 用法：cargo run --release --example isobar_diag

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn roughness(f: &[f64], nx: usize, ny: usize) -> f64 {
    // 二阶差分（去掉线性趋势）的 RMS：格点尺度噪声的能量
    let mut s = 0.0;
    let mut n = 0;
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
    let rms = (s / n as f64).sqrt();
    rms / (hi - lo).max(1e-9)
}

fn isobar_stats(slp: &[f64], nx: usize, ny: usize) -> (usize, f64, f64) {
    // 4 hPa 间隔，与界面默认一致；统计段数与平均段长（输出格）
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in slp {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mut segs = 0usize;
    let mut total_len = 0.0;
    let mut lv = (lo / 4.0).ceil() * 4.0;
    while lv < hi {
        for pl in contour_lines(slp, nx, ny, lv) {
            if pl.len() < 2 {
                continue;
            }
            segs += 1;
            let mut l = 0.0;
            for w in pl.windows(2) {
                l += ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
            }
            total_len += l;
        }
        lv += 4.0;
    }
    let mean = if segs > 0 { total_len / segs as f64 } else { 0.0 };
    (segs, mean, total_len)
}

fn main() {
    // Windows 下 stdout 重定向到文件是块缓冲，从外部看不到进度 —— 直接写文件并每行 flush。
    use std::io::Write;
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/isobar_diag.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建诊断文件失败");

    let nx = 192usize;
    let ny = 96usize;
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    writeln!(out, "day    slp粗度   等压线段数  平均段长   总长").ok();
    out.flush().ok();
    for day in [0.0f64, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0] {
        while c.diag().time_days + 1e-9 < day {
            c.advance();
        }
        let slp = c.slp_hpa().unwrap().to_vec();
        let r = roughness(&slp, nx, ny);
        let (segs, mean, total) = isobar_stats(&slp, nx, ny);
        writeln!(
            out,
            "{:5.2}  {:8.5}  {:8}      {:6.2}   {:6.1}",
            c.diag().time_days, r, segs, mean, total
        )
        .ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
