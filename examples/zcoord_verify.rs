//! 决定性验证（正式版）：用 `vert_z` 的真 z 坐标几何，证明同高度面上的 PGF ≈ 0。
//!
//! 检验态：等温静止大气（T = T_ISO 处处），真实 PGF ≡ 0。
//! z 坐标下每格用自己的 ps 建列，但**层中心高度全球固定**，所以同层号就是
//! 同高度面——p_c 直接在高度面上，无需插值。
//!
//! 判据：z 面 PGF 残差 ≪ σ 坐标的 7.97e-5 m/s²。
//!
//! 用法：cargo run --release --example zcoord_verify

use std::io::Write;

use weather_sim::model::cubed::CubedDry;
use weather_sim::model::sigma::{G, P0, R_AIR, NL};
use weather_sim::model::vert_z::ZColumn;
use weather_sim::terrain::Terrain;

const N: usize = 48;
const NX: usize = 192;
const NY: usize = 96;
const T_ISO: f64 = 300.0;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/zcoord_verify.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);

    for (hscale, label) in [(1.0f64, "地形×1.0"), (0.3, "地形×0.3")] {
        let mut c = CubedDry::new(N, NX, NY, 80.0, 7);
        let mean: Vec<f32> = terr.mean.iter().map(|&v| v * hscale as f32).collect();
        let cube = c.scatter_out_to_cube(&mean);
        c.reset_with_topo_cube(&cube);
        let g = c.grid();
        let nxy = g.nxy;
        let topo = c.topo_cube().to_vec();

        // 等温静力 ps = P0·exp(−g h/(R T_ISO))
        let ps_of = |k: usize| P0 * (-G * topo[k] / (R_AIR * T_ISO)).exp();
        // ⚠ 等温大气的位温**只随高度变**：θ(z) = T_ISO/(p_ref(z)/P0)^κ，
        //   p_ref(z) = P0·exp(−g z/(R T_ISO))。所有列在同一高度 θ 相同。
        //   初版错误地按"每列自己的 π_c"设 θ → 同高度 θ 不同 → 气压也不同，
        //   于是量到的残差不是 z 坐标的性质，而是这个自相矛盾设置的产物。
        let zf = weather_sim::model::vert_z::global_faces();
        let mut theta_global = [T_ISO; NL];
        for l in 0..NL {
            let zc = 0.5 * (zf[l] + zf[l + 1]);
            let p_ref = P0 * (-G * zc / (R_AIR * T_ISO)).exp();
            theta_global[l] = T_ISO / (p_ref / P0).powf(weather_sim::model::sigma::KAPPA);
        }
        let mut cols: Vec<ZColumn> = Vec::with_capacity(nxy);
        for k in 0..nxy {
            cols.push(ZColumn::new(ps_of(k), &theta_global, topo[k]));
        }

        let mut grad = vec![[0.0f64; 3]; nxy];
        let mut pbuf = vec![0.0f64; nxy];
        writeln!(out, "== {label} ==").ok();
        for l in 0..NL {
            let zc_ref = cols[0].z_c[l];
            // 填充：活跃格用自己的 p_c；**地下格用该高度的解析参考气压**
            // P0·exp(−g z/(R T))。这是等温态的真值，也是正确的边界值——
            // 初版用"邻格平均"填，使活跃格与填充格之间凭空产生巨梯度
            // （低层 L0–L5 炸到 0.85）。地下格本应携带同高度面气压，与地形无关。
            let p_ref = P0 * (-G * zc_ref / (R_AIR * T_ISO)).exp();
            let mut n_act = 0usize;
            for k in 0..nxy {
                if cols[k].active[l] {
                    pbuf[k] = cols[k].p_c[l];
                    n_act += 1;
                } else {
                    pbuf[k] = p_ref;
                }
            }
            g.grad(&pbuf, &mut grad);
            // 总 RMS（只在活跃格统计）
            let mut s = 0.0;
            let mut cnt = 0usize;
            for k in 0..nxy {
                if !cols[k].active[l] {
                    continue;
                }
                let p = cols[k].p_c[l];
                let rho = (p / (R_AIR * T_ISO)).max(1e-9);
                let m = (grad[k][0].powi(2) + grad[k][1].powi(2) + grad[k][2].powi(2)).sqrt() / rho;
                if m.is_finite() {
                    s += m * m;
                    cnt += 1;
                }
            }
            let rms = (s / cnt.max(1) as f64).sqrt();
            // 按地形高度分箱：z 坐标的关键卖点是"残差与地形高度无关"。
            // 低地（<500m）本来就接近 σ 的平地情形，高地才是 σ 的病根。
            let mut hi_sum = 0.0;
            let mut hi_cnt = 0usize;
            let mut lo_sum = 0.0;
            let mut lo_cnt = 0usize;
            for k in 0..nxy {
                if !cols[k].active[l] {
                    continue;
                }
                let p = cols[k].p_c[l];
                let rho = (p / (R_AIR * T_ISO)).max(1e-9);
                let m = (grad[k][0].powi(2) + grad[k][1].powi(2) + grad[k][2].powi(2)).sqrt() / rho;
                if !m.is_finite() {
                    continue;
                }
                if topo[k] > 1000.0 {
                    hi_sum += m * m;
                    hi_cnt += 1;
                } else {
                    lo_sum += m * m;
                    lo_cnt += 1;
                }
            }
            let hi = (hi_sum / hi_cnt.max(1) as f64).sqrt();
            let lo = (lo_sum / lo_cnt.max(1) as f64).sqrt();
            writeln!(
                out,
                "  L{l} z={zc_ref:>6.0}m 活跃{n_act:>5}: RMS {rms:.3e}  低地(<1k) {lo:.3e}  高地(>1k) {hi:.3e} m/s²",
            )
            .ok();
        }
        writeln!(out, "  对照 σ 坐标一阶 PGF 残差 ≈ 7.97e-5 m/s²").ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
