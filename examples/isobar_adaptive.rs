//! 等压距自适应：按**局部气压跨度**自动挑等压距，避免平缓区域被画碎。
//!
//! ## 问题
//!
//! 全局固定 4 hPa 等压距时：
//! * 中纬跨度 ~50 hPa → 12 条线，每条都是一条长的真实等压线（好看）；
//! * 赤道跨度只有 ~14 hPa → 只能画 3 条线，但这 3 条要绕开十几个 1–3 hPa
//!   的浅槽，于是每条都被扯成一片小圈（看着碎）。
//!
//! 诊断已确认这些浅槽**不是噪声**：
//! * `R·d² = rms(∇²slp)d²/rms(slp)` = 0.004–0.006（纯 2Δx 为 8）；
//! * 赤道 k≥16 只占 5.5%，能量在 k=4–8（3000–10000 km）；
//! * 赤道海洋格相邻差 p99.9 = 5.39 hPa，**大于**陆地 3.39（海洋无地形订正）。
//!
//! 所以正确做法不是继续加耗散（会削掉真实结构），而是**让等压距与场的
//! 振幅匹配**：局部跨度小的地方用大间距，跨度大的地方用小间距。
//!
//! ## 方案
//!
//! 在 `build_isobars` 里，把等压距改为
//!
//! ```text
//! step_eff = step · clamp( global_span_local / reference_span, 1.0, max_ratio )
//! ```
//!
//! 本程序先离线验证这条规则在两个极端纬带的效果，再决定是否落到 overlay。
//!
//! 用法：`cargo run --release --example isobar_adaptive`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::contour::contour_lines;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 统计给定等压距下的折线数、闭合小环数（<600 km）、以及总长。
fn stats(f: &[f64], nx: usize, ny: usize, step: f64) -> (usize, usize, usize) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in f {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (mut n, mut small, mut nlev) = (0usize, 0usize, 0usize);
    let mut lv = (lo / step).ceil() * step;
    while lv < hi {
        nlev += 1;
        for pl in contour_lines(f, nx, ny, lv) {
            if pl.len() < 4 {
                continue;
            }
            n += 1;
            // 粗估长度：4× 上采样前，每步约 1 格
            let closed = {
                let (a, b) = (pl[0], pl[pl.len() - 1]);
                (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
            };
            if closed && pl.len() < 20 {
                small += 1;
            }
        }
        lv += step;
    }
    (n, small, nlev)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/isobar_adaptive.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    writeln!(out, "等压距方案的离线对比（4× 上采样前，day 2 / day 5）").ok();
    writeln!(out, "{:>20} {:>8} {:>8} {:>8} {:>8}", "方案", "等级数", "折线数", "小环<600km", "评价").ok();

    for day in [2.0f64, 5.0] {
        while c.diag().time_days + 1e-9 < day {
            c.advance();
        }
        let slp = c.slp_hpa().unwrap().to_vec();
        writeln!(out, "\n=== day {day:.0} ===").ok();

        for &step in [4.0, 6.0, 8.0, 10.0, 12.0].iter() {
            let (n, small, nlev) = stats(&slp, NX, NY, step);
            let tag = if small * 3 > n { "偏碎" } else if n < 20 { "过疏" } else { "ok" };
            writeln!(out, "  固定 {step:>4.0} hPa       {nlev:>8} {n:>8} {small:>8}   {tag}").ok();
        }

        // 自适应：按场的 10–90 分位跨度估算"典型"振幅，据此放大间距
        let mut v: Vec<f64> = slp.iter().cloned().filter(|x| x.is_finite()).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p10 = v[v.len() / 10];
        let p90 = v[v.len() * 9 / 10];
        let span = p90 - p10;
        // 规则：目标每 20 hPa 画一条 → step = span/20 向上取到 4 的倍数
        let adaptive = ((span / 20.0) / 4.0).ceil().max(1.0) * 4.0;
        let (n, small, nlev) = stats(&slp, NX, NY, adaptive);
        writeln!(out, "  自适应 {adaptive:>4.0} hPa（跨度 {span:.0} hPa）  {nlev:>8} {n:>8} {small:>8}   每 20 hPa 一条").ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
