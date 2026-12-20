//! 诊断：σ 坐标 PGF 的离散误差有多大。
//!
//! 检验法（σ 坐标 PGF 的教科书检验）：**静止、等温位温的大气**跨过地形时，
//! 真实水平气压梯度力应严格为 0（等温大气在等压面上温度均匀，无水平梯度）。
//! 而 `−∇Φ`（地形越高越大）与 `cp·θ·∇π`（ps 随地形降低）两项各自很大、
//! 靠离散相消。残余就是 PGF 误差，它直接驱动虚假环流。
//!
//! 这里量的是：把风置零、θ 取常数、ps 按静力由地形给，跑一次 `tendencies`，
//! 看 `|∂_t v|` 的分布（应≈0，实际有多大）。
//!
//! 用法：cargo run --release --example pgf_error

use std::io::Write;

use weather_sim::model::cubed::CubedDry;
use weather_sim::model::sigma::{sigma_c, sigk_c, NL, G, R_AIR, P0, CP, KAPPA};
use weather_sim::terrain::Terrain;

const N: usize = 48;
const NX: usize = 192;
const NY: usize = 96;

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/pgf_error.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);

    let mut c = CubedDry::new(N, NX, NY, 80.0, 7);
    // 有地形（×0.3 与 ×1.0 两档，看误差随地形幅度增长）
    for (hscale, label) in [(1.0f64, "地形×1.0"), (0.3, "地形×0.3"), (0.0, "无地形")] {
        let mean: Vec<f32> = terr.mean.iter().map(|&v| v * hscale as f32).collect();
        let cube = c.scatter_out_to_cube(&mean);
        c.reset_with_topo_cube(&cube);

        // 口径：**等温**静止大气（PGF 的教科书检验态）。
        //
        // ⚠ 必须是等温（T=const）而不是位温均匀！等压面上温度均匀 ⇒ 水平 PGF
        //   精确为 0，这才是"应无 PGF"的正确检验态。
        //   第一版错误地用了 θ≡300（位温均匀）+ 等温的 ps，两者不自洽：
        //   位温均匀时 T 应随高度下降（T = θ·π），与 ps 的等温假设矛盾，
        //   于是量到的不全是伪力。现在 θ = T0/π_c，与 ps 的等温解自洽。
        const T_ISO: f64 = 300.0;
        let nxy = c.grid().nxy;
        {
            let topo = c.topo_cube().to_vec();
            let (ps, th, _q) = c.fields_mut();
            for k in 0..nxy {
                // 等温静力：p_s = P0·exp(−g·h/(R·T0))
                ps[k] = P0 * (-G * topo[k] / (R_AIR * T_ISO)).exp();
                let psk = (ps[k] / P0).powf(KAPPA);
                for l in 0..NL {
                    let pi_c = sigk_c()[l] * psk;
                    th[l * nxy + k] = T_ISO / pi_c; // θ = T/π，等温 ⇒ θ 随高度增
                }
            }
        }
        // 风置零
        for v in c.u_raw_mut().iter_mut() {
            *v = [0.0; 3];
        }
        // 关掉一切强迫，只留 PGF：k4off, f off, pgf on
        c.hs94 = false;
        c.noise_amp = 0.0;
        c.theta_anchor = false;
        c.moist = false;
        c.diag_flags(false, false, true);

        c.tend();
        let acc = c.accel_out().to_vec();

        // ---- 精确（对数温度）PGF 重构，与核心的一阶版本对比 ----
        //
        // 一阶（核心现状）：PGF = −∇Φ − cp·θ·∇π，两项各自 O(Δ) 的大数，倾斜面上
        //   相消后剩 O(Δ²) 残差。
        //
        // 精确形式（本实验）：沿每条棱，把静力关系 dΦ = −cp·T·dlnπ 用**对数平均温度**
        //   做梯形积分：
        //      压力功(棱) = cp·T_lm·[lnπ_nb − lnπ_k]，  T_lm = (T_nb−T_k)/ln(T_nb/T_k)
        //   等温态（T 处处相等）时 T_lm = T，给出 cp·T·ln(π_nb/π_k) = −g·Δh，
        //   与 Φ_nb−Φ_k = g·Δh **精确**抵消 → 残差为零。
        //   这是有界的、非空操作的修法（对比之前失败的"参考态相减"）。
        //
        // 用有限体积 grad 的同一套面积矢量：PGF_k = (2/A)Σ_e [½Δ(Φ + cpT lnπ)]·nv_e。
        let nxy = c.grid().nxy;
        let g = c.grid();
        let phi = c.phi_cube().to_vec();
        let psv = c.ps_cube().to_vec();
        let thv = c.th_cube().to_vec();
        let sc = sigk_c();
        // 两套：A=一阶（复算，验证与核心一致）；B=对数温度精确重构
        let mut rms_a = 0.0f64;
        let mut rms_b = 0.0f64;
        let mut mx_b = 0.0f64;
        let mut nb = 0usize;
        for l in 0..NL {
            let off = l * nxy;
            // 层心 π_c 与温度 T = θ·π_c
            let mut pic = vec![0.0f64; nxy];
            let mut tval = vec![0.0f64; nxy];
            for k in 0..nxy {
                let pic_ = sc[l] * (psv[k] / P0).powf(KAPPA);
                pic[k] = pic_;
                tval[k] = thv[off + k] * pic_;
            }
            for k in 0..nxy {
                let mut acc_a = [0.0f64; 3];
                let mut acc_b = [0.0f64; 3];
                let a_k = g.area[k];
                for e in 0..4 {
                    let ed = g.edge_of(k, e);
                    let j = ed.nb as usize;
                    // A：一阶，两项分别差商
                    let dphi = phi[off + j] - phi[off + k];
                    let cpt = CP * thv[off + k];
                    let dpi = pic[j] - pic[k];
                    let work_a = dphi + cpt * dpi;
                    // B：对数温度精确积分
                    let (t1, t2) = (tval[k], tval[j]);
                    let tlm = if (t2 - t1).abs() < 1e-9 {
                        t1
                    } else {
                        (t2 - t1) / (t2 / t1).ln()
                    };
                    let work_b = (phi[off + j] - phi[off + k])
                        + CP * tlm * (pic[j] / pic[k]).ln();
                    // 梯度：∇ = (2a/A)Σ ½·Δwork·nv  （k_k=2a，0.5 来自差商半值）
                    let kk = 2.0 * weather_sim::model::sigma::R_EARTH;
                    let ca = kk * 0.5 * work_a / a_k;
                    let cb = kk * 0.5 * work_b / a_k;
                    for c3 in 0..3 {
                        acc_a[c3] += ca * ed.nv[c3];
                        acc_b[c3] += cb * ed.nv[c3];
                    }
                }
                // 投影掉径向分量（与 grad 一致）
                let p = g.pos[k];
                let dotp = |v: [f64; 3]| v[0] * p[0] + v[1] * p[1] + v[2] * p[2];
                let mut ma = 0.0f64;
                let mut mb = 0.0f64;
                {
                    let da = dotp(acc_a);
                    let a2 = [acc_a[0] - da * p[0], acc_a[1] - da * p[1], acc_a[2] - da * p[2]];
                    ma = (a2[0].powi(2) + a2[1].powi(2) + a2[2].powi(2)).sqrt();
                }
                {
                    let db = dotp(acc_b);
                    let b2 = [acc_b[0] - db * p[0], acc_b[1] - db * p[1], acc_b[2] - db * p[2]];
                    mb = (b2[0].powi(2) + b2[1].powi(2) + b2[2].powi(2)).sqrt();
                }
                if ma.is_finite() && mb.is_finite() {
                    rms_a += ma * ma;
                    rms_b += mb * mb;
                    mx_b = mx_b.max(mb);
                    nb += 1;
                }
            }
        }
        let rms_a = (rms_a / nb as f64).sqrt();
        let rms_b = (rms_b / nb as f64).sqrt();
        writeln!(
            out,
            "            重构对比：一阶 RMS {:.3e}   对数温度精确 RMS {:.3e}   最大 {:.3e}   （降低 {:.1}×）",
            rms_a, rms_b, mx_b, rms_a / rms_b.max(1e-30)
        )
        .ok();
        out.flush().ok();

        // 只统计 PGF 量级（关掉强迫后加速度全部来自 PGF 残差）
        let mut rms = 0.0;
        let mut mx = 0.0f64;
        let mut n = 0usize;
        let mut hist = [0usize; 5]; // <1e-4, <1e-3, <1e-2, <1e-1, ≥1e-1
        let mut sig: u64 = 0; // 指纹：看不同形式是否逐位相同
        for a in acc.iter() {
            let m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if !m.is_finite() {
                continue;
            }
            rms += m * m;
            mx = mx.max(m);
            n += 1;
            sig = sig.wrapping_mul(0x100000001b3)
                ^ (a[0].to_bits() ^ a[1].to_bits().rotate_left(21) ^ a[2].to_bits().rotate_left(42));
            let i = if m < 1e-4 { 0 } else if m < 1e-3 { 1 } else if m < 1e-2 { 2 } else if m < 1e-1 { 3 } else { 4 };
            hist[i] += 1;
        }
        let rms = (rms / n as f64).sqrt();
        writeln!(
            out,
            "{label:<10} PGF残差 |∂_t v|: RMS {:.3e}  最大 {:.3e} m/s²  n={n}  sig={:016x}",
            rms, mx, sig
        )
        .ok();
        writeln!(
            out,
            "            分布: <1e-4 {}%  <1e-3 {}%  <1e-2 {}%  <1e-1 {}%  ≥1e-1 {}%",
            hist[0] * 100 / n, hist[1] * 100 / n, hist[2] * 100 / n, hist[3] * 100 / n, hist[4] * 100 / n
        )
        .ok();
        // 逐层残差：判断误差是否集中在近地面。
        // 关键：混合 σ-p 坐标近地面**仍是 σ**，若误差集中在下层，换混合坐标不解决问题。
        let mut per_layer = vec![0.0f64; NL];
        let mut per_layer_cnt = vec![0usize; NL];
        for l in 0..NL {
            for k in 0..nxy {
                let a = acc[l * nxy + k];
                let m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                if m.is_finite() {
                    per_layer[l] += m * m;
                    per_layer_cnt[l] += 1;
                }
            }
        }
        write!(out, "            分层 RMS:").ok();
        for l in 0..NL {
            let v = (per_layer[l] / per_layer_cnt[l].max(1) as f64).sqrt();
            write!(out, " L{l}={:.1e}", v).ok();
        }
        writeln!(out).ok();
        // 误差随地形高度：把格按地形海拔分箱，看每箱 RMS。
        // 决定"混合 σ-p 坐标"能否帮忙：混合坐标让上层变平（不再随地形倾斜），
        // 若误差主要由**高地形**处的倾斜贡献，平掉上层就能减掉那部分。
        {
            let topo = c.topo_cube();
            let mut bins = [(0.0f64, 0usize, 0.0f64); 5]; // (下限m, 计数, Σm²)
            let edges = [0.0f64, 200.0, 500.0, 1000.0, 2000.0];
            for l in 0..NL {
                for k in 0..nxy {
                    let a = acc[l * nxy + k];
                    let m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                    if !m.is_finite() {
                        continue;
                    }
                    let h = topo[k];
                    let bi = match edges.iter().rposition(|&e| h >= e) {
                        Some(i) => i,
                        None => 0,
                    };
                    bins[bi].1 += 1;
                    bins[bi].2 += m * m;
                }
            }
            write!(out, "            按地形高度 RMS:").ok();
            for (bi, name) in ["<200", "200-500", "500-1k", "1k-2k", "≥2k"].iter().enumerate() {
                let (_, cnt, s) = bins[bi];
                let v = if cnt > 0 { (s / cnt as f64).sqrt() } else { 0.0 };
                write!(out, " {name}m={v:.1e}").ok();
            }
            writeln!(out).ok();
        }
        // ★ 决定性：层 × 地形高度的二维表。
        //   若"高地形 + 高层"的误差显著大于"高地形 + 低层" → 混合坐标（上层变平）有用；
        //   若各层差不多 → 误差来自地形本身，混合坐标救不了，只能纯 z 坐标。
        {
            let topo = c.topo_cube();
            let hedges = [0.0f64, 500.0, 1500.0, 1e9]; // 低/中/高 三档地形
            let hname = ["低地<0.5k", "0.5-1.5k", "高地>1.5k"];
            writeln!(out, "            层×地形 RMS（σ 越小=越高）:").ok();
            for l in 0..NL {
                write!(out, "             σ={:.3}", sigma_c(l)).ok();
                for hi in 0..3 {
                    let mut s = 0.0;
                    let mut cnt = 0usize;
                    for k in 0..nxy {
                        let h = topo[k];
                        if h >= hedges[hi] && h < hedges[hi + 1] {
                            let a = acc[l * nxy + k];
                            let m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                            if m.is_finite() {
                                s += m * m;
                                cnt += 1;
                            }
                        }
                    }
                    let v = if cnt > 0 { (s / cnt as f64).sqrt() } else { 0.0 };
                    write!(out, "  {}={:.1e}", hname[hi], v).ok();
                }
                writeln!(out).ok();
            }
        }
        writeln!(out, "            （KAPPA={:.4}, CP={}, G={}）", KAPPA, CP, G).ok();
        out.flush().ok();
    }
    println!("done → {out_path}");
}
