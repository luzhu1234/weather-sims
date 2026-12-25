//! 量化"等压线沿海岸线断开"：海陆交界处的气压跳变有多大。
//!
//! ## 现象
//!
//! 目测 `isobar_shot` 的 PNG：等压线在海岸线处出现**明显分界**，
//! 像是把陆地与海洋各自画了一套。真实大气里海陆热力差异只造成
//! 平滑的斜压带，不会有"沿一条线折断"的气压场。
//!
//! ## 判据
//!
//! 把输出网格上所有**东西向 / 南北向相邻格对**按海陆分类：
//! * 陆-陆、海-海、**陆-海**；
//! 分别统计 `|Δslp|`（订正后）与 `|Δps|`（未订正的模型地面气压）的
//! p50 / p99.9。若：
//!
//! * 陆-海的 `|Δslp|` 远大于陆-陆 / 海-海，而 `|Δps|` 三类的差别不大
//!   ⇒ **静力订正是放大器**（塌缩到"海岸线断线"）；
//! * 两者都是陆-海最大且量级相当
//!   ⇒ 模型地面气压本身在海岸有跳变（更根本，属动力/地形问题）。
//!
//! 同时给出"放大倍数" `|Δslp| / |Δps|` 的三类对比，这是最直接的读数。
//!
//! 用法：`cargo run --release --example slp_coast`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// (陆-陆, 海-海, 陆-海) 三类相邻格对的 |Δ|，返回 p50 与 p99.9。
fn classes(f: &[f64], land: &[bool]) -> [(f64, f64); 3] {
    let mut ds: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for j in 0..NY {
        for i in 0..NX {
            let k = j * NX + i;
            for (di, dj) in [(1i64, 0i64), (0, 1)] {
                let jj = j as i64 + dj;
                if jj < 0 || jj >= NY as i64 {
                    continue;
                }
                let ii = (i as i64 + di).rem_euclid(NX as i64);
                let k2 = (jj as usize) * NX + (ii as usize);
                let d = (f[k2] - f[k]).abs();
                if !d.is_finite() {
                    continue;
                }
                let c = match (land[k], land[k2]) {
                    (true, true) => 0,
                    (false, false) => 1,
                    _ => 2,
                };
                ds[c].push(d);
            }
        }
    }
    let mut out = [(0.0, 0.0); 3];
    for c in 0..3 {
        let v = &mut ds[c];
        if v.is_empty() {
            continue;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = v[v.len() / 2];
        let p999 = v[((v.len() as f64 * 0.999) as usize).min(v.len() - 1)];
        out[c] = (p50, p999);
    }
    out
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/slp_coast.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 3.0 {
        c.advance();
    }

    let slp = c.slp_hpa().unwrap().to_vec();
    let ps = c.core().ps_out().to_vec();
    let topo = c.topo().to_vec();
    let lf = c.land_mask().map(|m| m.to_vec()).unwrap_or_default();
    let land: Vec<bool> = lf.iter().map(|&v| v >= 0.5).collect();

    // 三类相邻格对的 |Δslp| / |Δps|（slp 为 hPa，ps_out 为 Pa，统一成 hPa）
    let cs = classes(&slp, &land);
    let ps_hpa: Vec<f64> = ps.iter().map(|&v| v / 100.0).collect();
    let cp = classes(&ps_hpa, &land);

    writeln!(out, "海陆交界处的气压跳变（day 3，输出网格 {NX}×{NY}）").ok();
    writeln!(out, "  相邻格对按 (格1, 格2) 的海陆分类；|Δps| 是未订正的模型地面气压").ok();
    writeln!(out).ok();
    writeln!(out, "{:>10} {:>12} {:>12} {:>12} {:>10}", "类别", "|Δslp| p50", "|Δslp| p99.9", "|Δps| p50", "放大倍数").ok();
    let names = ["陆-陆", "海-海", "陆-海"];
    for c in 0..3 {
        let amp = if cp[c].0 > 1e-9 { cs[c].0 / cp[c].0 } else { f64::NAN };
        writeln!(out, "{:>10} {:>12.3} {:>12.3} {:>12.3} {:>10.2}", names[c], cs[c].0, cs[c].1, cp[c].0, amp).ok();
    }

    // 海岸线两侧的地形落差：解释放大倍数
    writeln!(out).ok();
    writeln!(out, "海岸线相邻格对的 |Δtopo| 与订正温度差（截面诊断）").ok();
    let mut dtopo = Vec::new();
    let mut dslp = Vec::new();
    for j in 0..NY {
        for i in 0..NX {
            let k = j * NX + i;
            for (di, dj) in [(1i64, 0i64), (0, 1)] {
                let jj = j as i64 + dj;
                if jj < 0 || jj >= NY as i64 {
                    continue;
                }
                let ii = (i as i64 + di).rem_euclid(NX as i64);
                let k2 = (jj as usize) * NX + (ii as usize);
                if land[k] == land[k2] {
                    continue;
                }
                dtopo.push((topo[k2] - topo[k]).abs());
                dslp.push((slp[k2] - slp[k]).abs());
            }
        }
    }
    if !dtopo.is_empty() {
        dtopo.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        dslp.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = dtopo.len();
        writeln!(
            out,
            "  {} 对：|Δtopo| p50 {:.0} m / p99.9 {:.0} m；对应 |Δslp| p50 {:.2} / p99.9 {:.2} hPa",
            n,
            dtopo[n / 2],
            dtopo[((n as f64 * 0.999) as usize).min(n - 1)],
            dslp[n / 2],
            dslp[((n as f64 * 0.999) as usize).min(n - 1)]
        )
        .ok();
    }

    // 海陆格点上的 topo 分布：海洋格应为 0，若有残留说明平滑把陆地高度漏进海里
    let (mut so, mut no, mut mo) = (0.0, 0usize, 0.0f64);
    let (mut sl, mut nl, mut ml) = (0.0, 0usize, 0.0f64);
    for k in 0..lf.len() {
        if land[k] {
            sl += topo[k];
            ml = ml.max(topo[k]);
            nl += 1;
        } else {
            so += topo[k];
            mo = mo.max(topo[k]);
            no += 1;
        }
    }
    writeln!(out).ok();
    writeln!(out, "地形分布（输出网格）：").ok();
    writeln!(out, "  陆 {} 格：平均 {:.0} m，最大 {:.0} m", nl, sl / nl as f64, ml).ok();
    writeln!(out, "  海 {} 格：平均 {:.0} m，最大 {:.0} m", no, so / no.max(1) as f64, mo).ok();
    writeln!(out, "  ⚠ 海洋格应为 0 m；非零是 smooth_topo 把陆地高度摊进海里，").ok();
    writeln!(out, "     slp_cube 的订正比 (1+Γz/T)^(1/κ) 会把它放大成假海陆差。").ok();

    // 按海拔分箱：|Δps| 与 |Δslp| 是否随地形高度增长（PGF 相消误差的特征）
    writeln!(out).ok();
    writeln!(out, "按格点海拔分箱（东西向相邻差，全网格）：").ok();
    writeln!(out, "{:>12} {:>8} {:>12} {:>12} {:>12}", "海拔带 m", "格数", "|Δps|p50", "|Δps|p99.9", "|Δslp|p99.9").ok();
    let bands: [(f64, f64); 5] = [(0.0, 1.0), (1.0, 200.0), (200.0, 500.0), (500.0, 1000.0), (1000.0, 9999.0)];
    for &(lo, hi) in bands.iter() {
        let mut dp: Vec<f64> = Vec::new();
        let mut ds: Vec<f64> = Vec::new();
        let mut n = 0usize;
        for j in 0..NY {
            for i in 0..NX {
                let k = j * NX + i;
                let z = topo[k];
                if z < lo || z >= hi {
                    continue;
                }
                n += 1;
                let k2 = j * NX + (i + 1) % NX;
                dp.push((ps_hpa[k2] - ps_hpa[k]).abs());
                ds.push((slp[k2] - slp[k]).abs());
            }
        }
        if n == 0 {
            continue;
        }
        dp.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p = |v: &Vec<f64>, q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
        writeln!(
            out,
            "{:>5.0}-{:>6.0} {:>8} {:>12.3} {:>12.3} {:>12.3}",
            lo,
            hi,
            n,
            p(&dp, 0.5),
            p(&dp, 0.999),
            p(&ds, 0.999)
        )
        .ok();
    }
    // ---- 决定性测试：订正用**平滑地形** vs 原始地形 ----
    //
    // `slp = ps·(1+Γz/T)^(1/κ)` 对 z 的敏感度约 0.012 hPa/m。陆地格地形 30–200 m
    // 的相邻差 → 0.4–2.4 hPa 的订正差，足以让 4 hPa 等压线沿着海岸弯。
    // 若把**订正用的 z** 换成平滑地形（地形本身不变），等压线的海岸弯折明显减轻，
    // 就说明这是"订正放大粗糙地形"的展示层问题，而不是动力场问题。
    let t_stn: Vec<f64> = {
        let mut v = Vec::with_capacity(lf.len());
        for k in 0..lf.len() {
            // 与 slp_cube 同口径的最低层气温近似（用 slp 反推不方便，这里用 t2m）
            v.push(c.t2m_c().map(|f| f[k] + 273.15).unwrap_or(285.0));
        }
        v
    };
    let z_sm = c.core().smooth_field(&topo, 2);
    let slp_smz: Vec<f64> = (0..lf.len())
        .map(|k| weather_sim::climate::thermo::slp_hpa(ps[k], z_sm[k], t_stn[k]))
        .collect();

    let cz = classes(&slp_smz, &land);
    writeln!(out).ok();
    writeln!(out, "对照：订正用**平滑 2 pass 地形**（z 不再逐格抖）").ok();
    writeln!(out, "{:>10} {:>12} {:>12}", "类别", "|Δslp| p50", "|Δslp| p99.9").ok();
    for c in 0..3 {
        writeln!(out, "{:>10} {:>12.3} {:>12.3}", names[c], cz[c].0, cz[c].1).ok();
    }

    // 陆地 vs 海洋的平均 slp（同纬度对比）：热力对比是否过强
    writeln!(out).ok();
    writeln!(out, "陆海平均 slp（同纬度带对比，hPa）：").ok();
    writeln!(out, "{:>14} {:>10} {:>10} {:>10}", "纬带", "陆", "海", "陆-海").ok();
    let lat_of = |j: usize| 80.0 - 160.0 * (j as f64 + 0.5) / NY as f64;
    for &(a, b) in [(60.0, 80.0), (30.0, 60.0), (10.0, 30.0), (-10.0, 10.0), (-30.0, -10.0), (-60.0, -30.0), (-80.0, -60.0)].iter() {
        let (mut sl, mut nl, mut so, mut no) = (0.0, 0usize, 0.0, 0usize);
        for j in 0..NY {
            let lat = lat_of(j);
            if lat < a || lat >= b {
                continue;
            }
            for i in 0..NX {
                let k = j * NX + i;
                if land[k] {
                    sl += slp[k];
                    nl += 1;
                } else {
                    so += slp[k];
                    no += 1;
                }
            }
        }
        if nl == 0 || no == 0 {
            continue;
        }
        let (ml_, mo_) = (sl / nl as f64, so / no as f64);
        writeln!(out, "{a:>6.0}~{b:>6.0}° {ml_:>10.2} {mo_:>10.2} {:>10.2}", ml_ - mo_).ok();
    }
    // ---- 有符号差：海岸两侧是否**系统性**偏移（真分界）还是只是噪声更大 ----
    //
    // |Δ| 大但符号随机 = 噪声；|Δ| 大且**符号一致** = 台阶（视觉上的"分界"）。
    writeln!(out).ok();
    writeln!(out, "海岸两侧的**有符号**气压差（正值 = 海洋侧更高）").ok();
    for (name, f) in [("ps", &ps_hpa), ("slp", &slp)] {
        let mut ds: Vec<f64> = Vec::new();
        for j in 0..NY {
            for i in 0..NX {
                let k = j * NX + i;
                for (di, dj) in [(1i64, 0i64), (0, 1)] {
                    let jj = j as i64 + dj;
                    if jj < 0 || jj >= NY as i64 {
                        continue;
                    }
                    let ii = (i as i64 + di).rem_euclid(NX as i64);
                    let k2 = (jj as usize) * NX + (ii as usize);
                    if land[k] == land[k2] {
                        continue;
                    }
                    // 统一成"海洋 − 陆地"
                    let d = if land[k] { f[k2] - f[k] } else { f[k] - f[k2] };
                    if d.is_finite() {
                        ds.push(d);
                    }
                }
            }
        }
        if ds.is_empty() {
            continue;
        }
        let n = ds.len();
        let mean = ds.iter().sum::<f64>() / n as f64;
        let mut abs: Vec<f64> = ds.iter().map(|v| v.abs()).collect();
        abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let var = ds.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let sign_pos = ds.iter().filter(|&&v| v > 0.0).count() as f64 / n as f64;
        writeln!(
            out,
            "  {name}：n={n}  均值 {mean:+.3}  std {:.3}  |Δ|中位 {:.3}  正号占比 {:.0}%",
            var.sqrt(),
            abs[n / 2],
            sign_pos * 100.0
        )
        .ok();
    }
    writeln!(out, "  → 均值远小于 |Δ|中位、正号占比 ≈50% ⇒ 无台阶，只是噪声；").ok();
    writeln!(out, "    均值与 |Δ|中位同量级且正号占比偏离 50% ⇒ 存在真实海陆落差。").ok();

    out.flush().ok();
    println!("done → {out_path}");
}
