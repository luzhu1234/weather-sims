//! 公平对照（修正版）：真实大气上，σ 坐标 vs z 坐标的 PGF 残差。
//!
//! 修正了上一版的两个诊断缺陷：
//!  1. **θ 必须按高度插值**：σ 层中心在高度 z_σ(l)=Φ_l/g，与 z 层中心不同高度；
//!     直接把 σ 层 θ 搬给 z 层是张冠李戴。这里用 `phi_cube()` 拿到 z_σ，再按高度线性
//!     插值 θ 到 z 层中心。
//!  2. **只在内部格算 PGF**：格及其 4 邻都活跃（非地下）才统计，剔除地形边界污染。
//!
//! σ 坐标残差也用**同一个真实场**直接算（−∇Φ − cpθ∇π 的剩余），
//! 不再拿等温态的 7.97e-5 当对照。
//!
//! 用法：cargo run --release --example zcoord_real

use std::io::Write;

use weather_sim::climate::Climate;
use weather_sim::model::sigma::{G, KAPPA, P0, R_AIR, CP};
use weather_sim::model::vert_z::{global_faces, ZColumn};
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;
const NL: usize = 12;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/zcoord_real2.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.physics_on = false;
    while c.diag().time_days < 5.0 {
        c.advance();
    }
    // 触发 update_static 刷新 phi_c
    c.core_mut().diag_flags(true, true, true);
    let _ = c.core().dt_s();

    let g = c.core().grid();
    let nxy = g.nxy;
    let topo = c.core().topo_cube().to_vec();
    let ps = c.core().ps_cube().to_vec();
    let th = c.core().th_cube().to_vec();
    let phi = c.core().phi_cube().to_vec();

    writeln!(out, "day {:.2} 真实大气对照（内部格，剔除地形边界）", c.diag().time_days).ok();

    // ---- σ 坐标：每层的 z_σ(l,k)，以及 PGF 一阶残差 ----
    // σ 层中心位势 phi_c 直接给 z_σ = phi/g。
    // PGF 残差用核心的 −∇Φ − cpθ∇π（这里重算，只取内部格）。
    let mut grad = vec![[0.0f64; 3]; nxy];
    let mut buf = vec![0.0f64; nxy];
    let mut rho_sig = vec![0.0f64; NL * nxy];
    let mut sigma_rms = vec![0.0f64; NL];
    let mut sigma_cnt = vec![0usize; NL];
    for l in 0..NL {
        let off = l * nxy;
        let sig_ok: Vec<bool> = (0..nxy).map(|k| phi[off + k] / G > topo[k]).collect();
        // 梯度 ∇Φ
        for k in 0..nxy {
            buf[k] = phi[off + k];
        }
        g.grad(&buf, &mut grad);
        let gphi = grad.clone();
        // ∇π
        for k in 0..nxy {
            buf[k] = (ps[k] / P0).powf(KAPPA);
        }
        g.grad(&buf, &mut grad);
        let gpi = grad.clone();
        for k in 0..nxy {
            let p = ps[k] * 0.5; // 近似层中气压（只用量级）
            let t = (th[off + k] * (ps[k] / P0).powf(KAPPA)).max(120.0);
            rho_sig[off + k] = p / (R_AIR * t);
        }
        for k in 0..nxy {
            if !sig_ok[k] {
                continue;
            }
            // 内部条件：4 邻都活跃
            let mut interior = true;
            for e in 0..4 {
                let j = g.edge_of(k, e).nb as usize;
                if phi[off + j] / G <= topo[j] {
                    interior = false;
                    break;
                }
            }
            if !interior {
                continue;
            }
            let cpt = CP * th[off + k];
            let a = [
                -gphi[k][0] - cpt * gpi[k][0],
                -gphi[k][1] - cpt * gpi[k][1],
                -gphi[k][2] - cpt * gpi[k][2],
            ];
            let m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if m.is_finite() {
                sigma_rms[l] += m * m;
                sigma_cnt[l] += 1;
            }
        }
    }

    // ---- z 坐标：θ 按高度插值到固定 z 面，建列，算内部 (1/ρ)∇p ----
    let zf = global_faces();
    let mut zcol_rms = vec![0.0f64; NL];
    let mut zcol_cnt = vec![0usize; NL];
    let mut cols: Vec<ZColumn> = Vec::with_capacity(nxy);
    for k in 0..nxy {
        // 按高度插值 θ 到 z 层中心
        let mut theta = [0.0f64; NL];
        // σ 层的 (height, θ) 序列，高度随 l 减小而增（l=0 顶）
        let mut zs = [0.0f64; NL];
        for l in 0..NL {
            zs[l] = phi[l * nxy + k] / G;
        }
        for l in 0..NL {
            let zc = 0.5 * (zf[l] + zf[l + 1]);
            // 找 zs 中包住 zc 的区间
            let mut thv = th[(NL - 1) * nxy + k];
            for ll in 0..NL - 1 {
                let (z0, z1) = (zs[ll], zs[ll + 1]);
                let (lo, hi) = (z0.min(z1), z0.max(z1));
                if zc >= lo && zc <= hi && (z1 - z0).abs() > 1e-9 {
                    let t = (zc - z0) / (z1 - z0);
                    thv = th[ll * nxy + k] + t * (th[(ll + 1) * nxy + k] - th[ll * nxy + k]);
                    break;
                }
            }
            theta[l] = thv;
        }
        cols.push(ZColumn::new(ps[k], &theta, topo[k]));
    }
    for l in 0..NL {
        let zc_ref = 0.5 * (zf[l] + zf[l + 1]);
        let p_ref = P0 * (-G * zc_ref / (R_AIR * 255.0)).exp();
        for k in 0..nxy {
            if cols[k].active[l] {
                buf[k] = cols[k].p_c[l];
            } else {
                buf[k] = p_ref;
            }
        }
        g.grad(&buf, &mut grad);
        for k in 0..nxy {
            if !cols[k].active[l] {
                continue;
            }
            let mut interior = true;
            for e in 0..4 {
                let j = g.edge_of(k, e).nb as usize;
                if !cols[j].active[l] {
                    interior = false;
                    break;
                }
            }
            if !interior {
                continue;
            }
            let p = cols[k].p_c[l];
            let t = (255.0f64).max(120.0);
            let rho = p / (R_AIR * t);
            let m = (grad[k][0].powi(2) + grad[k][1].powi(2) + grad[k][2].powi(2)).sqrt() / rho;
            if m.is_finite() {
                zcol_rms[l] += m * m;
                zcol_cnt[l] += 1;
            }
        }
    }

    writeln!(out, " L  σ层高(m)   σ坐标RMS    z坐标RMS(m/s²)   比值σ/z").ok();
    for l in 0..NL {
        let zs = phi[l * nxy + 1000] / G;
        let sr = (sigma_rms[l] / sigma_cnt[l].max(1) as f64).sqrt();
        let zr = (zcol_rms[l] / zcol_cnt[l].max(1) as f64).sqrt();
        writeln!(
            out,
            " {l:2} {zs:>9.0}   {sr:.3e}   {zr:.3e}   {:>7.2}",
            sr / zr.max(1e-30)
        )
        .ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
