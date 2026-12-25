//! 平地形对照：确认"陆地 ps 噪声"是否来自地形（σ 坐标 PGF 相消）。
//!
//! `slp_coast` 量到陆格 `|Δps| p50` 4.2 hPa、海格 0.185 hPa（差 20 倍），
//! 且 1–200 m 与 1000+ m 一样吵 —— 怀疑与海拔幅度无关，而与"存在地形"有关。
//!
//! 本程序用**全零地形**跑同一套动力/物理，再统计同样的相邻差。
//! 平地形下所有格 `topo = 0`，`phi_c ≡ 0`，`grad(phi_c) ≡ 0`，
//! PGF 只剩 `−cpθ∇π` 一项，不存在相消误差。
//!
//! * 若平地形下 `|Δps|` 全面落到海格那一档（~0.2 hPa）⇒ **地形/PGF 是根因**；
//! * 若仍有 4 hPa 量级的噪声 ⇒ 与地形无关，回去查其他环节。
//!
//! 用法：`cargo run --release --example flat_topo`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/flat_topo.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);

    writeln!(out, "平地形 vs 真实地形：模型地面气压 ps 的相邻差（day 3）").ok();
    writeln!(out, "  若平地形显著更平滑 → 地形（σ 坐标 PGF 相消）是陆地噪声根因").ok();

    for flat in [true, false] {
        let mut c = Climate::new(48, NX, NY, 80.0, 7);
        if flat {
            c.reset(&vec![0.0f32; NX * NY]);
            c.set_surface_stats(&vec![0.0f32; NX * NY], &vec![0.0f32; NX * NY]);
        } else {
            c.reset(&terr.mean);
            c.set_surface_stats(&terr.land_frac, &terr.std);
        }
        c.set_year_len(Orbit::default().year_len);
        while c.diag().time_days < 3.0 {
            c.advance();
        }

        let ps: Vec<f64> = c.core().ps_out().iter().map(|&v| v / 100.0).collect();
        let slp = c.slp_hpa().unwrap().to_vec();

        let mut dps: Vec<f64> = Vec::new();
        let mut dslp: Vec<f64> = Vec::new();
        for j in 0..NY {
            for i in 0..NX {
                let k = j * NX + i;
                let k2 = j * NX + (i + 1) % NX;
                dps.push((ps[k2] - ps[k]).abs());
                dslp.push((slp[k2] - slp[k]).abs());
            }
        }
        let p = |v: &mut Vec<f64>, q: f64| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[((v.len() as f64 * q) as usize).min(v.len() - 1)]
        };
        let (a, b, cc) = (p(&mut dps, 0.5), p(&mut dps, 0.999), p(&mut dslp, 0.999));
        let span = {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &v in &slp {
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            hi - lo
        };
        writeln!(out).ok();
        writeln!(
            out,
            "{}：|Δps| p50 {:.3}  p99.9 {:.3} hPa   |Δslp| p99.9 {:.3} hPa   slp 跨度 {:.1} hPa",
            if flat { "平地形" } else { "真实地形" },
            a,
            b,
            cc,
            span
        )
        .ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
