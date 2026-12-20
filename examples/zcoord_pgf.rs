//! 决定性验证：**z 坐标**下 PGF 残差有多大？
//!
//! 检验态与 `pgf_error` 相同（等温静止大气，真实 PGF 应精确为 0）。
//! 但 PGF 在**固定高度 z 面**上计算：
//!   1. 每个格、每个 σ 层，取 z_l = Φ_l/g、p_l = ps·σ_l；
//!   2. 在 z 上线性插值出若干固定高度面的 p(z)；
//!   3. 用有限体积 grad 算 (2/a)·... 即 PGF = −(1/ρ)∂p/∂x 的动量形式。
//!
//! z 坐标下 PGF 是**单项**（没有 σ 坐标的 −∇Φ 与 cpθ∇π 相消问题），
//! 只剩"垂直线性插值到 z 面"的误差。若这个残差比 σ 坐标的一阶 7.97e-5
//! 小几个量级 ⇒ 换 z 坐标能治本；若也不小 ⇒ 问题不在坐标，省掉重写。
//!
//! 用法：cargo run --release --example zcoord_pgf

use std::io::Write;

use weather_sim::model::cubed::CubedDry;
use weather_sim::model::sigma::{sigma_c, sigk_c, NL, G, R_AIR, P0, KAPPA};

const N: usize = 48;
const NX: usize = 192;
const NY: usize = 96;
const T_ISO: f64 = 300.0;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/zcoord_pgf.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = weather_sim::terrain::Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);

    for (hscale, label) in [(1.0f64, "地形×1.0"), (0.3, "地形×0.3")] {
        let mut c = CubedDry::new(N, NX, NY, 80.0, 7);
        let mean: Vec<f32> = terr.mean.iter().map(|&v| v * hscale as f32).collect();
        let cube = c.scatter_out_to_cube(&mean);
        c.reset_with_topo_cube(&cube);

        // 等温静止大气：ps = P0·exp(−g h/(R T))，θ = T/π_c
        let nxy = c.grid().nxy;
        {
            let topo = c.topo_cube().to_vec();
            let (ps, th, _q) = c.fields_mut();
            for k in 0..nxy {
                ps[k] = P0 * (-G * topo[k] / (R_AIR * T_ISO)).exp();
                let psk = (ps[k] / P0).powf(KAPPA);
                for l in 0..NL {
                    th[l * nxy + k] = T_ISO / (sigk_c()[l] * psk);
                }
            }
        }
        for v in c.u_raw_mut().iter_mut() {
            *v = [0.0; 3];
        }
        c.diag_flags(false, false, true); // k4 off, cor off, pgf on
        // 跑一次 tend 触发 update_static（重算 phi_c）
        c.tend();

        let g = c.grid();
        let phi = c.phi_cube().to_vec();
        let psv = c.ps_cube().to_vec();

        // 每格的 z_l（米）与 p_l（Pa）
        let mut zk = vec![0.0f64; NL * nxy];
        let mut pk = vec![0.0f64; NL * nxy];
        for l in 0..NL {
            let s = sigma_c(l);
            for k in 0..nxy {
                zk[l * nxy + k] = phi[l * nxy + k] / G;
                pk[l * nxy + k] = psv[k] * s;
            }
        }

        // 在若干固定 z 面上插值 p，再算梯度
        let z_targets = [500.0f64, 1500.0, 3000.0, 5000.0, 7000.0];
        let mut scr = vec![[0.0f64; 3]; nxy];
        let mut grad = vec![[0.0f64; 3]; nxy];
        for &zt in &z_targets {
            // 插值到 z 面
            let mut pz = vec![0.0f64; nxy];
            let mut valid = vec![false; nxy];
            for k in 0..nxy {
                // 找包含 zt 的 σ 层区间（z 随 l 减小而增大：l=0 顶最高）
                // ⚠ 用 **ln p vs z** 线性插值（等压面定义），不是线性 p：等温大气
                //   p=p0·exp(−gz/RT)，ln p 对 z 严格线性，线性 p 插值会自带曲率误差。
                let mut found = false;
                for l in 0..NL - 1 {
                    let (z0, z1) = (zk[l * nxy + k], zk[(l + 1) * nxy + k]);
                    let (lo, hi) = (z0.min(z1), z0.max(z1));
                    if zt >= lo && zt <= hi && (z1 - z0).abs() > 1e-9 {
                        let t = (zt - z0) / (z1 - z0);
                        let lnp0 = (pk[l * nxy + k]).ln();
                        let lnp1 = (pk[(l + 1) * nxy + k]).ln();
                        pz[k] = (lnp0 + t * (lnp1 - lnp0)).exp();
                        found = true;
                        break;
                    }
                }
                valid[k] = found;
                if !found {
                    pz[k] = f64::NAN;
                }
            }
            // 有限体积梯度（用 NAN 会污染邻格，这里直接对 pz 求 grad，NaN 格跳过统计）
            g.grad(&pz, &mut grad);
            // 动量形式的 PGF 量级：|∇p|/ρ，ρ = p/(R T) 取该高度处约值
            // 但检验只看 ∇p 是否为零（等温态 ∂p/∂x≡0）
            let mut s = 0.0;
            let mut cnt = 0usize;
            let mut mx = 0.0f64;
            for k in 0..nxy {
                if !valid[k] {
                    continue;
                }
                let m = (grad[k][0].powi(2) + grad[k][1].powi(2) + grad[k][2].powi(2)).sqrt();
                if m.is_finite() {
                    s += m * m;
                    mx = mx.max(m);
                    cnt += 1;
                }
            }
            let rms = (s / cnt.max(1) as f64).sqrt();
            // 换算成动量量级 m/s²：(1/ρ)∇p，ρ = p/(RT)，取该 z 面平均 p 估 ρ
            let p_at = 101325.0 * (-G * zt / (R_AIR * T_ISO)).exp();
            let rho = p_at / (R_AIR * T_ISO);
            writeln!(
                out,
                "{label}  z={zt:>5.0}m:  |∇p| RMS {rms:.3e} Pa/m  → (1/ρ)∇p RMS {:.3e} m/s²  (ρ={rho:.3})",
                rms / rho
            )
            .ok();
        }
        // 对照：σ 坐标一阶 PGF 残差（动量形式，m/s²）
        writeln!(out, "  （σ 坐标一阶 PGF 残差见 pgf_error：≈7.97e-5 m/s²）").ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
