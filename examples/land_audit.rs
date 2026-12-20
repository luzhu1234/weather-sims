//! 核查海陆掩码：赤道带到底应该是海多还是陆多。
//!
//! ## 为什么查这个
//!
//! 子代理指出：真实地球南北纬 10° 内约 **77% 是海、23% 是陆**（非洲/南美只在
//! 少数经度穿过赤道，且大部分赤道沿线是太平洋、大西洋、印度洋）。
//! 但我的 `eq_debug` 统计出 **74% 陆地**，海陆比恰好倒置。
//!
//! 两种可能：
//! 1. `landf` 的真实含义被我理解错了（比如它是"陆地分数"但符号反了）；
//! 2. 地形生成器 `Terrain::generate` 在这个种子上生成了陆多海少的分布。
//!
//! 本程序直接打印赤道带（|lat|<10°）的 `landf` 直方图，并抽样几行看东西向分布。
//!
//! 用法：`cargo run --release --example land_audit`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/land_audit.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    let landf = c.land_mask().map(|m| m.to_vec()).unwrap_or_default();
    writeln!(out, "landf 长度 {} (期望 {})", landf.len(), NX * NY).ok();

    // 全局
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &landf {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    writeln!(out, "landf 全局范围 [{lo:.4}, {hi:.4}]").ok();

    let lat_of = |j: usize| 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;

    // 按纬带统计陆地占比（用 >=0.5 与 >=0.1 两个阈值，看结论是否稳健）
    writeln!(out, "\n{:>14} {:>10} {:>10} {:>10}", "纬带", "陆占比>=.5", "陆占比>=.1", "平均landf").ok();
    for &(a, b) in [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0), (-90.0, 90.0)].iter() {
        let mut n = 0usize;
        let mut c5 = 0usize;
        let mut c1 = 0usize;
        let mut sum = 0.0;
        for j in 0..NY {
            let lat = lat_of(j);
            if lat < a || lat >= b {
                continue;
            }
            for i in 0..NX {
                let v = landf[j * NX + i];
                n += 1;
                sum += v;
                if v >= 0.5 {
                    c5 += 1;
                }
                if v >= 0.1 {
                    c1 += 1;
                }
            }
        }
        if n == 0 {
            continue;
        }
        writeln!(out, "{a:>6.0}~{b:>6.0}°  {:>9.1}% {:>9.1}% {:>10.3}", c5 as f64 / n as f64 * 100.0, c1 as f64 / n as f64 * 100.0, sum / n as f64).ok();
    }

    // 赤道带逐行的东西向分布：打印 0/1 串，直观看海陆格局
    writeln!(out, "\n赤道带（|lat|<10°）逐行海陆格局（'#'=陆 >=0.5, '.'=海）：").ok();
    for j in 0..NY {
        let lat = lat_of(j);
        if lat.abs() > 10.0 {
            continue;
        }
        let row: String = (0..NX)
            .map(|i| if landf[j * NX + i] >= 0.5 { '#' } else { '.' })
            .collect();
        let nland = row.chars().filter(|&ch| ch == '#').count();
        writeln!(out, "j={j:>3} lat={lat:+5.1} 陆{nland:>3}/{NX} {row}").ok();
    }

    // 对照：地形 z 在赤道带的分布。若"陆地"格 z 也是 0，说明掩码与地形不一致。
    writeln!(out, "\n赤道带地形 z 统计（按 landf 分类）:").ok();
    let topo = c.topo().to_vec();
    for want in [true, false] {
        let mut zs = Vec::new();
        for j in 0..NY {
            let lat = lat_of(j);
            if lat.abs() >= 10.0 {
                continue;
            }
            for i in 0..NX {
                let k = j * NX + i;
                let is_land = landf[k] >= 0.5;
                if is_land == want && topo.get(k).is_some() {
                    zs.push(topo[k]);
                }
            }
        }
        if zs.is_empty() {
            continue;
        }
        let m = zs.iter().sum::<f64>() / zs.len() as f64;
        let mx = zs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        writeln!(out, "  {} ({} 格): 平均 z = {m:.1} m, 最大 z = {mx:.1} m", if want { "陆" } else { "海" }, zs.len()).ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
