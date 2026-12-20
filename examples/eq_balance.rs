//! 判定赤道碎圈是"重力波/不平衡"还是"准地转平衡结构"。
//!
//! ## 已排除
//!
//! * 格点噪声：`R·d² = rms(∇²ps)d²/rms(ps)` 全场 0.004–0.006（纯 2Δx 为 8）。
//! * 小尺度：赤道 k≥16 仅 5.5%，能量在 k=4–8。
//! * 地形订正：赤道海洋格相邻差 p99.9 = 5.39 hPa，**大于**陆地 3.39。
//!   海洋无地形、订正比恒为 1，所以那些碎圈纯粹是动力场的。
//!
//! ## 本题要回答
//!
//! 赤道 `f→0`，地转约束失效。若那里的气压扰动伴随**强散度**，就是重力波/
//! 不平衡噪声（可用散度阻尼消）；若散度很小、主要是旋转，就是准平衡结构
//! （真实天气尺度，不该压）。
//!
//! 判据：**`|div|` 与 `|ζ|` 在同纬度带的能量比**
//!
//! ```text
//! ratio = rms(div) / rms(ζ)
//! ```
//!
//! * 准地转平衡：`div/ζ ~ Ro ≪ 1`（Rossby 数）；
//! * 强不平衡重力波：`div/ζ ~ 1` 甚至更大。
//!
//! 用法：`cargo run --release --example eq_balance`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;

const NX: usize = 192;
const NY: usize = 96;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/eq_balance.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = weather_sim::terrain::Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    let bands = [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0)];

    // ⚠ 旧版固定取最低模式层（σ≈0.96，在 PBL 摩擦层内），那里的 div/ζ 被
    //   地表摩擦辐合主导（实测 +0.28 的 div·ps 相关就是它），不能代表自由大气。
    //   默认改取中层 σ≈0.54（l=6），可用 `WX_EQBAL_LAYER` 覆盖对照。
    let layer_idx: usize = std::env::var("WX_EQBAL_LAYER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6)
        .min(11);
    writeln!(out, "赤道平衡性诊断：rms(div)/rms(ζ)，层 l={layer_idx}（σ≈{:.2}）", (layer_idx as f64 + 0.5) / 12.0).ok();
    writeln!(out, "  准地转 ≈ Ro（0.05–0.2）；不平衡重力波 ≈ 1 或更大").ok();
    writeln!(out, "{:>14} {:>10} {:>10} {:>10} {:>8} {:>12}", "纬带", "rms(div)", "rms(ζ)", "div/ζ", "cor", "div·ps相关").ok();

    let mut last = 0.0f64;
    while c.diag().time_days < 6.0 {
        c.advance();
        let d = c.diag().time_days;
        if d - last < 2.0 - 1e-9 {
            continue;
        }
        last = d;

        let g = c.core().grid();
        let nxy = g.nxy;
        let u = c.core().u_raw().to_vec();
        let ps = c.core().ps_cube().to_vec();
        // 自由对流层中层（避开 PBL 摩擦辐合层）
        let off = layer_idx * nxy;
        let layer: Vec<[f64; 3]> = u[off..off + nxy].to_vec();

        let mut div = vec![0.0f64; nxy];
        let mut vor = vec![0.0f64; nxy];
        g.div(&layer, &mut div);
        g.curl(&layer, &mut vor);

        writeln!(out, "\n=== day {d:.1} ===").ok();
        for &(a, b) in bands.iter() {
            let (mut sd, mut sz, mut n) = (0.0, 0.0, 0usize);
            for k in 0..nxy {
                let lat = g.lat[k];
                if lat < a || lat >= b {
                    continue;
                }
                sd += div[k] * div[k];
                sz += vor[k] * vor[k];
                n += 1;
            }
            if n == 0 {
                continue;
            }
            let rd = (sd / n as f64).sqrt();
            let rz = (sz / n as f64).sqrt();
            // div 与 slp 高频的相关系数：重力波会让两者强相关（质量-散度耦合）
            let (mut num, mut d1, mut d2, mut md, mut mp) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cnt = 0.0;
            for k in 0..nxy {
                let lat = g.lat[k];
                if lat < a || lat >= b {
                    continue;
                }
                md += div[k];
                mp += ps[k];
                cnt += 1.0;
            }
            md /= cnt;
            mp /= cnt;
            let mut cor = 0.0;
            for k in 0..nxy {
                let lat = g.lat[k];
                if lat < a || lat >= b {
                    continue;
                }
                let a1 = div[k] - md;
                let b1 = ps[k] - mp;
                num += a1 * b1;
                d1 += a1 * a1;
                d2 += b1 * b1;
            }
            let _ = cor;
            cor = num / (d1.sqrt() * d2.sqrt()).max(1e-300);
            writeln!(
                out,
                "{a:>6.0}~{b:>6.0}° {rd:>10.3e} {rz:>10.3e} {:>10.3} {:>8.2} {cor:>12.3}",
                rd / rz.max(1e-300),
                cor
            )
            .ok();
        }
        // 赤道的地转参数与局部 Rossby 数（尺度判据）
        let mut f_rms = 0.0;
        let mut n_eq = 0.0;
        for k in 0..nxy {
            if g.lat[k].abs() < 10.0 {
                f_rms += g.cor[k] * g.cor[k];
                n_eq += 1.0;
            }
        }
        writeln!(out, "  赤道带 rms(f) = {:.3e} /s", (f_rms / n_eq).sqrt()).ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
