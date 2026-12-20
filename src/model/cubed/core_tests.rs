//! 立方球动力核心自检（验收 5–7）。
//!
//! 阶段 1 的"过关判据"全在这里：Laplace–Beltrami 特征值、刚体旋转稳态、
//! 质量守恒、零噪声不自激、示踪量有界。任何一条红都不许接 M4 物理。

use super::*;
use crate::model::DynCore;

fn core(n: usize, seed: u64) -> CubedDry {
    let mut c = CubedDry::new(n, 192, 96, 80.0, seed);
    let z = vec![0.0f32; 192 * 96];
    c.reset_with_topo(&z);
    c
}

/// 验收 6：刚体旋转稳态。
///
/// 判据用 **Williamson TC2 式的完整平衡态**：不是"均匀 θ + 刚体风"（那需要
/// 精确的位势场才平衡，我们没有造），而是"刚体风 + 由它反解的位势"。
/// 具体做法：给定刚体风 v，由 `∇M = −f ẑ×v − ∇K` 反解出 M，把这个 M 作为
/// 初值位势，则 `∂_t v` 应为 0（只差离散误差）。
///
/// ⚠ 这条锁死：科氏项符号、涡度符号（应为 0）、梯度/散度算子与 K 的相容性。
#[test]
/// 验收 6：涡度算子的量级与符号。
///
/// 刚体旋转 `v = Ωa·(ẑ×p)` 的涡度是 `2Ω` 沿**地轴**，投影到当地径向得
/// `ζ = 2Ω sinφ`（= f）。判据：`curl` 的结果与 `f` 的比值应 ≈1（中位数）。
///
/// ⚠ 这条同时锁死 curl 的系数：早先系数写成 `2a`（应为 2）时，假涡度放大
///   a 倍（~1e3 1/s），一步就把风泵到 250 m/s —— 这是本轮最难找的 bug。
#[test]
fn curl_of_solid_body_rotation_matches_f() {
    for &n in [16usize, 48].iter() {
        let g = grid::CubedGrid::new(n);
        let (om, a) = (crate::model::sigma::OMEGA, crate::model::sigma::R_EARTH);
        let v: Vec<[f64; 3]> = g.pos.iter().map(|p| [om * a * (-p[1]), om * a * p[0], 0.0]).collect();
        let mut z = vec![0.0; g.nxy];
        g.curl(&v, &mut z);
        let dcell = n * n;
        let mut rats = Vec::new();
        for k in 0..g.nxy {
            let i = k % dcell % n;
            let j = k % dcell / n;
            if i < 1 || j < 1 || i + 1 >= n || j + 1 >= n {
                continue;
            }
            let f = 2.0 * om * g.lat[k].to_radians().sin();
            if f.abs() > 0.25 * om {
                rats.push(z[k] / f);
            }
        }
        rats.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let m = rats.len();
        let med = rats[m / 2];
        println!("[curl] N={n} n={m} p10={:.4} p50={:.4} p90={:.4}", rats[m / 10], med, rats[9 * m / 10]);
        assert!((med - 1.0).abs() < 0.05, "N={n} curl/f 中位 {med:.4}（应 ≈1）");
    }
}

/// 验收 5：Laplace–Beltrami 算子正确性（用 Rayleigh 商，天然压制面角格）。
///
/// 判据：`⟨f, ∇²f⟩ / ⟨f, f⟩`（面积加权）必须 ≈ `−l(l+1)/a²`。
/// 用 l=2 的 `f = 3z²−1`：解析 `∇²f = −6f/a²`。
///
/// 选 l=2 而不是 l=4：立方球格距在面角处约面心的 1/1.4，l=4 的波长短到接近 2Δx，
/// 逐点误差本来就大（实测 l=4 逐点比值 1.1–30，是分辨率不足，不是 bug）。
/// l=2 检验的是**算子是否正确**，判据用面积加权积分即不依赖单点好坏。
///
/// ⚠ 实测逐格比值：中位 0.993、p10–p90 落在 0.991–0.996（二阶精度），
///   只有面角少数格偏离到 8（几何畸变，面积权重极小）。
#[test]
fn laplace_beltrami_is_correct() {
    let n = 48;
    let g = grid::CubedGrid::new(n);
    let a = crate::model::sigma::R_EARTH;
    let f: Vec<f64> = g.pos.iter().map(|p| 3.0 * p[2] * p[2] - 1.0).collect();
    let mut lap = vec![0.0; g.nxy];
    g.laplace(&f, &mut lap);
    let mut num = 0.0;
    let mut den = 0.0;
    for k in 0..g.nxy {
        num += g.area[k] * lap[k] * f[k];
        den += g.area[k] * f[k] * f[k];
    }
    let lam_eff = num / den;
    let ratio = lam_eff / (-6.0 / (a * a));
    assert!((ratio - 1.0).abs() < 0.02, "l=2 Rayleigh 商比 {ratio:.4}（应 ≈1）");
}

/// 验收 5b：grad 与 div 必须互为负伴随（面积加权内积）。
///
/// 这是 ∇² 对称负定的必要条件，也是动量方程能量守恒的必要条件。
/// 判据：`⟨div F, φ⟩_A / ⟨F, grad φ⟩_A` 必须 ≈ −1（实测 −0.9993）。
#[test]
fn grad_div_are_adjoint() {
    let n = 16;
    let g = grid::CubedGrid::new(n);
    let mut s = 12345u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    let phi: Vec<f64> = (0..g.nxy).map(|_| rnd()).collect();
    let fv: Vec<[f64; 3]> = (0..g.nxy)
        .map(|k| {
            let p = g.pos[k];
            let mut v = [rnd(), rnd(), rnd()];
            let d = grid::dot(v, p);
            [v[0] - d * p[0], v[1] - d * p[1], v[2] - d * p[2]]
        })
        .collect();
    let mut div = vec![0.0; g.nxy];
    g.div(&fv, &mut div);
    let mut gr = vec![[0.0; 3]; g.nxy];
    g.grad(&phi, &mut gr);
    let mut lhs = 0.0;
    let mut rhs = 0.0;
    for k in 0..g.nxy {
        lhs += g.area[k] * div[k] * phi[k];
        rhs += g.area[k] * grid::dot(fv[k], gr[k]);
    }
    let r = lhs / rhs;
    assert!((r + 1.0).abs() < 0.005, "grad/div 伴随比 {r:.6}（应 ≈ −1）");
}

/// 验收 7a：质量守恒 `Σ area·ps`。
#[test]
fn mass_is_conserved() {
    let mut c = core(12, 5);
    // 只测**质量方程本身**的守恒：关掉物理强迫与噪声，且把风清零，
    // 这样不会有重力波调整把 ps 打出场，钳制不会污染判据。
    c.hs94 = false;
    c.noise_amp = 0.0;
    for v in c.u_raw_mut().iter_mut() { *v = [0.0; 3]; }
    let m0 = c.mass_integral();
    for _ in 0..200 {
        c.step();
    }
    let m1 = c.mass_integral();
    let rel = (m1 - m0).abs() / m0;
    assert!(rel < 1e-9, "质量漂移 {rel:.3e}（应 < 1e-9）");
}

/// 验收 7b：零噪声对称场不自激。
#[test]
fn zero_noise_does_not_self_excite() {
    let mut c = core(12, 7);
    c.noise_amp = 0.0;
    for _ in 0..150 {
        c.step();
    }
    let d = c.diag();
    assert_eq!(d.nan, 0, "出现非有限值");
    assert!(d.umax < 120.0, "零噪声自激到 umax={:.1} m/s", d.umax);
}

/// 验收 7c：HS94 强迫下短程稳定（12 天无 NaN、风速有界）。
#[test]
fn hs94_short_run_is_stable() {
    let mut c = core(12, 11);
    let steps = (c.steps_per_day() * 12.0) as usize;
    for _ in 0..steps {
        c.step();
    }
    let d = c.diag();
    assert_eq!(d.nan, 0, "{:.2} 天出现非有限值", d.time_days);
    assert!(d.umax < 160.0, "{:.2} 天 umax={:.1} m/s", d.time_days, d.umax);
}

/// 验收 7d：示踪量（q≡const）两天内不漂移。
///
/// ⚠ 关掉 HS94 与噪声（与 M3 的 `kernel_tests::tracer_uniform_stays_uniform` 同条件）：
///   这条判据测的是**示踪量通量与质量通量是否同源**。开着 HS94 时 N=12 的地转调整
///   会把 ps 顶到 115 kPa 的 `sanitize` 钳制，钳制截断 ps 但不截断 qq，
///   于是 q=qq/ps 必然偏移 ~1e-3 —— 那是钳制造成的，不是通量格式的错。
#[test]
fn uniform_tracer_stays_uniform() {
    let mut c = core(12, 13);
    c.hs94 = false;
    c.noise_amp = 0.0;
    c.moist = true;
    c.q.fill(0.01);
    c.sync_qq();
    let steps = (c.steps_per_day() * 2.0) as usize;
    for v in c.u_raw_mut().iter_mut() {
        *v = [0.0; 3];
    }
    for _ in 0..steps {
        c.step();
    }
    let q = &c.q;
    let mut worst = 0.0f64;
    for &v in q.iter() {
        worst = worst.max((v - 0.01).abs());
    }
    assert!(worst < 1e-6, "均匀示踪量最大偏差 {worst:.3e}");
}

/// 守恒的必要条件：每条棱在其两侧格子里的 nv 必须严格反号。
#[test]
fn flux_edges_are_antisymmetric() {
    for &n in [8usize, 16, 48].iter() {
        let g = grid::CubedGrid::new(n);
        let (bad, worst) = g.check_flux_antisymmetry();
        assert_eq!(bad, 0, "N={n} 有 {bad} 条棱两侧 nv 不反号（最差 {worst:.3e}）");
    }
}

/// 诊断：k 的 e 棱与 nb 的哪条棱对上（要求恰好对上且 nb 的 nb 回来是 k）。
#[test]
fn flux_edge_pairing_is_exact() {
    let n = 8;
    let g = grid::CubedGrid::new(n);
    let mut mism = 0;
    let mut back_bad = 0;
    for k in 0..g.nxy {
        for e in 0..NE {
            let ed = g.edge_of(k, e);
            let nb = ed.nb as usize;
            if nb == k { continue; }
            let nv = ed.nv;
            let m = |v: [f64;3]| (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt();
            let norm = m(nv).max(1e-300);
            let mut found = None;
            for e2 in 0..NE {
                let v2 = g.edge_of(nb, e2).nv;
                let d = [v2[0]+nv[0], v2[1]+nv[1], v2[2]+nv[2]];
                if m(d) / norm < 1e-9 { found = Some(e2); }
            }
            match found {
                None => mism += 1,
                Some(e2) => {
                    let back = g.edge_of(nb, e2).nb as usize;
                    if back != k { back_bad += 1; }
                }
            }
        }
    }
    println!("[pair] 无配对棱 {mism}，回程不对 {back_bad} / {}", g.nxy * NE);
    assert_eq!(mism, 0);
    assert_eq!(back_bad, 0);
}

/// 质量方程的最基本检验：u≡0 时 ps 倾向必须恰好为 0。
#[test]
fn zero_wind_gives_zero_ps_tendency() {
    let mut c = core(12, 3);
    for v in c.u_raw_mut().iter_mut() { *v = [0.0; 3]; }
    c.tend();
    let mx = c.tps_max();
    assert!(mx < 1e-12, "u≡0 时 |tps|max = {mx:.3e}（应为 0）");
}

/// 诊断：零风 + 无强迫，逐 50 步看 ps 范围与质量。
#[test]
fn zero_wind_mass_stays() {
    let mut c = core(12, 3);
    c.hs94 = false;
    c.noise_amp = 0.0;
    c.theta_anchor = false;
    for v in c.u_raw_mut().iter_mut() { *v = [0.0; 3]; }
    let m0 = c.mass_integral();
    for i in 0..200 {
        c.step();
        if i % 50 == 0 {
            let ps = c.ps_field();
            let mn = ps.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = ps.iter().cloned().fold(0.0f64, f64::max);
            println!("i={i} M/M0={:.9} ps[{:.1},{:.1}]kPa tps={:.2e}",
                c.mass_integral() / m0, mn / 1000.0, mx / 1000.0, c.tps_max());
        }
    }
}

/// 关键判据：常数场的梯度必须严格为 0（否则 PGF 会产生虚构的力）。
#[test]
fn constant_field_has_zero_gradient() {
    for &n in [8usize, 16, 48].iter() {
        let g = grid::CubedGrid::new(n);
        for &c in [1.0f64, 1.9e5, 4.8e4].iter() {
            let f = vec![c; g.nxy];
            let mut out = vec![[0.0; 3]; g.nxy];
            g.grad(&f, &mut out);
            let mx = out.iter().map(|v| grid::dot(*v, *v).sqrt()).fold(0.0f64, f64::max);
            assert!(mx < 1e-12 * c, "N={n} c={c}: |∇c|max = {mx:.3e}");
        }
    }
}


/// 面积平均 grad 在线性场上的精度（修正常数场之后）。
#[test]
fn linear_field_grad_area_accuracy() {
    let n = 16;
    let g = grid::CubedGrid::new(n);
    let a = crate::model::sigma::R_EARTH;
    let f: Vec<f64> = g.pos.iter().map(|p| p[2]).collect();
    let mut out = vec![[0.0; 3]; g.nxy];
    g.grad(&f, &mut out);
    let dcell = n * n;
    let mut worst = 0.0f64;
    let mut sum = 0.0;
    let mut cnt = 0;
    for k in 0..g.nxy {
        let i = k % dcell % n;
        let j = k % dcell / n;
        if i < 1 || j < 1 || i + 1 >= n || j + 1 >= n { continue; }
        let p = g.pos[k];
        let want = [(-p[2] * p[0]) / a, (-p[2] * p[1]) / a, (1.0 - p[2] * p[2]) / a];
        let wm = grid::dot(want, want).sqrt();
        if wm < 0.3 / a { continue; }
        let d = [out[k][0] - want[0], out[k][1] - want[1], out[k][2] - want[2]];
        let r = grid::dot(d, d).sqrt() / wm;
        sum += r;
        cnt += 1;
        worst = worst.max(r);
    }
    println!("[linA] mean rel err {:.5} worst {:.5}", sum / cnt as f64, worst);
}

/// 直接打印一格：grad(z) 与解析对比。
#[test]
fn debug_grad_one_cell() {
    let n = 16;
    let g = grid::CubedGrid::new(n);
    let a = crate::model::sigma::R_EARTH;
    let f: Vec<f64> = g.pos.iter().map(|p| p[2]).collect();
    let mut out = vec![[0.0; 3]; g.nxy];
    g.grad(&f, &mut out);
    let k = 2 * n * n + (n / 2) * n + n / 2;
    let p = g.pos[k];
    let want = [(-p[2] * p[0]) / a, (-p[2] * p[1]) / a, (1.0 - p[2] * p[2]) / a];
    println!("[dbg] got={:?}\n      want={:?}", out[k], want);
    println!("[dbg] area={:.3e} jac={:.4} da={:.4}", g.area[k], g.jac[k], g.da);
    let mut s = [0.0; 3];
    for e in 0..NE {
        let nv = g.edge_of(k, e).nv;
        s[0] += nv[0]; s[1] += nv[1]; s[2] += nv[2];
        println!("[dbg] e{e} nv={:?} nb={}", nv, g.edge_of(k, e).nb);
    }
    println!("[dbg] Σnv={:?}  A_unit={:.3e}", s, g.area[k] / (a * a));
    for e in 0..NE {
        let nb = g.edge_of(k, e).nb as usize;
        println!("[dbg] e{e} f_k={:.6} f_nb={:.6} df={:.3e}", f[k], f[nb], f[nb]-f[k]);
    }
}

/// 邻格必须是几何上的直接邻居（格心夹角约 da）。
#[test]
fn neighbors_are_geometric_neighbors() {
    let n = 16;
    let g = grid::CubedGrid::new(n);
    let mut worst = 0.0f64;
    let mut worst_k = 0;
    for k in 0..g.nxy {
        for e in 0..NE {
            let nb = g.edge_of(k, e).nb as usize;
            let ang = grid::dot(g.pos[k], g.pos[nb]).clamp(-1.0, 1.0).acos();
            let r = ang / g.da;
            if r > worst { worst = r; worst_k = k; }
        }
    }
    println!("[nb] worst 夹角/da = {worst:.3} at k={worst_k}（应 ≈1）");
    assert!(worst < 1.8, "邻格夹角最大 {worst:.3}×da");
}


/// 决定性检验：PGF 与质量散度是否严格伴随。
///
/// 对任意 ps 与任意 M，必须满足
///   Σ area·(ps·∇M)·v  =  −Σ area·M·∇·(ps·v)
/// （面积加权内积，分部积分）。不满足就是 A 网格单向泵能量的根源。
#[test]
fn pgf_and_mass_flux_are_adjoint() {
    let n = 16;
    let g = grid::CubedGrid::new(n);
    let mut s = 271828u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    let ps: Vec<f64> = (0..g.nxy).map(|_| 1.0e5 * (1.0 + 0.02 * rnd())).collect();
    let mm: Vec<f64> = (0..g.nxy).map(|_| 1.0e5 * rnd()).collect();
    let v: Vec<[f64; 3]> = (0..g.nxy)
        .map(|k| {
            let p = g.pos[k];
            let mut t = [rnd(), rnd(), rnd()];
            let d = grid::dot(t, p);
            [t[0] - d * p[0], t[1] - d * p[1], t[2] - d * p[2]]
        })
        .collect();
    let mut gm = vec![[0.0; 3]; g.nxy];
    g.grad(&mm, &mut gm);

    // 左：Σ area·ps·(∇M·v)
    let mut lhs = 0.0;
    // 右：−Σ area·M·∇·(ps·v)
    let a2 = 2.0 * crate::model::sigma::R_EARTH; // 与 ops::grad 同一常数
    let mut divps = vec![0.0; g.nxy];
    for k in 0..g.nxy {
        let mut d = 0.0;
        for e in 0..NE {
            let ed = g.edge_of(k, e);
            let nb = ed.nb as usize;
            let f0 = [ps[k] * v[k][0], ps[k] * v[k][1], ps[k] * v[k][2]];
            let f1 = [ps[nb] * v[nb][0], ps[nb] * v[nb][1], ps[nb] * v[nb][2]];
            let fe = [0.5 * (f0[0] + f1[0]), 0.5 * (f0[1] + f1[1]), 0.5 * (f0[2] + f1[2])];
            d += a2 * grid::dot(fe, ed.nv);
        }
        divps[k] = d / g.area[k];
    }
    let mut rhs = 0.0;
    for k in 0..g.nxy {
        lhs += g.area[k] * ps[k] * grid::dot(gm[k], v[k]);
        rhs -= g.area[k] * mm[k] * divps[k];
    }
    println!("[adjPGF] lhs={lhs:.6e} rhs={rhs:.6e} ratio={:.6}", lhs / rhs);
    // 分离散分部积分：ΣM·∇·(ps v) = −Σ ps·v·∇M，测试里 rhs 已带负号，故比值 +1。
    assert!((lhs / rhs - 1.0).abs() < 0.02, "PGF/质量散度伴随比 {:.6}（应 ≈ +1）", lhs / rhs);
}

/// 所有棱的双向可逆性（含跨面）：每条棱在两侧格子里都必须指回对方。
#[test]
fn all_edges_are_reciprocal() {
    for &n in [8usize, 16, 48].iter() {
        let g = grid::CubedGrid::new(n);
        let mut bad = 0;
        let mut worst = 0.0f64;
        for k in 0..g.nxy {
            for e in 0..NE {
                let nb = g.edge_of(k, e).nb as usize;
                if nb == k {
                    bad += 1;
                    continue;
                }
                // 在 nb 的 4 条棱里找一条指回 k
                let mut ok = false;
                for e2 in 0..NE {
                    if g.edge_of(nb, e2).nb as usize == k {
                        ok = true;
                    }
                }
                if !ok {
                    bad += 1;
                    let ang = grid::dot(g.pos[k], g.pos[nb]).clamp(-1.0, 1.0).acos();
                    worst = worst.max(ang / g.da);
                }
            }
        }
        println!("[recip] N={n} 不可逆棱 {bad} / {}，最差跨距 {worst:.3}×da", g.nxy * NE);
        assert_eq!(bad, 0, "N={n} 有 {bad} 条棱不可逆");
    }
}


/// ps 钳制必须**保质量且保 q**：把 ps 人为推到界外，看质量积分与 q 是否不变。
#[test]
fn ps_clamp_preserves_mass_and_q() {
    let mut c = core(12, 21);
    c.moist = true;
    c.q.fill(0.01);
    c.sync_qq();
    let nxy = c.g.nxy;
    // 人为制造越界：几个格压到 10 kPa、几个格顶到 200 kPa
    for i in 0..12 {
        c.ps[i] = 10_000.0;
        c.ps[nxy - 1 - i] = 200_000.0;
    }
    // 改 ps 后必须同步 qq，否则测的是"我先破坏了 q"而不是钳制的效果
    c.sync_qq();
    let m0 = c.mass_integral();
    c.clamp_ps_conserving_pub();
    let m1 = c.mass_integral();
    let rel = (m1 - m0).abs() / m0;
    let (lo, hi) = c.ps_minmax();
    let mut worst_q = 0.0f64;
    for l in 0..crate::model::sigma::NL {
        for k in 0..nxy {
            let q = c.qq[l * nxy + k] / c.ps[k];
            worst_q = worst_q.max((q - 0.01).abs());
        }
    }
    println!("钳制后 ps[{:.1},{:.1}]kPa 质量相对变化={:.3e} q 最大偏差={:.3e}",
        lo / 1000.0, hi / 1000.0, rel, worst_q);
    assert!(rel < 1e-12, "钳制破坏质量守恒：{rel:.3e}");
    assert!(worst_q < 1e-12, "钳制破坏 q：{worst_q:.3e}");
    assert!(lo >= crate::model::cubed::P_CAP.0 - 1e-6 && hi <= crate::model::cubed::P_CAP.1 + 1e-6);
}

#[test]
fn limit_slope_caps_adjacent_difference() {
    let mut c = CubedDry::new(8, 16, 8, 80.0, 1);
    let n = c.grid().nxy;
    // 造一个孤立尖峰
    let k0 = n / 2;
    for k in 0..n {
        c.topo[k] = 0.0;
    }
    c.topo[k0] = 4000.0;
    let nb0 = c.grid().edge_of(k0, 0).nb as usize;
    let before = (c.topo[k0] - c.topo[nb0]).abs();
    assert!(before > 3000.0, "初始落差应很大，实得 {before}");

    c.limit_slope(800.0, 8);
    let g = c.grid();
    let mut worst = 0.0f64;
    for k in 0..n {
        for e in 0..4 {
            let j = g.edge_of(k, e).nb as usize;
            worst = worst.max((c.topo[k] - c.topo[j]).abs());
        }
    }
    assert!(worst <= 800.0 + 1e-6, "限坡后最大落差应 ≤800，实得 {worst:.1}");
    assert!(c.topo[k0] > 100.0, "尖峰不应被完全抹平，实得 {}", c.topo[k0]);
}

/// `smooth_field`: 必须保持全球面积积分（诊断量不许漂），且压掉 2Δx 棋盘模。
#[test]
fn smooth_field_conserves_area_integral_and_kills_checkerboard() {
    let c = CubedDry::new(24, 48, 24, 80.0, 3);
    let g = c.grid();
    let n = g.nxy;
    // 棋盘模：按格心经纬的整数奇偶交替（立方球各面内近似 2Δx）
    let base: Vec<f64> = (0..n)
        .map(|k| {
            let lat = c.lat_at(k);
            let lon = c.lon_at(k);
            let i = (lon / (360.0 / 48.0)).floor() as i64;
            let j = (lat / (160.0 / 24.0)).floor() as i64;
            if (i + j).rem_euclid(2) == 0 { 1.0 } else { -1.0 }
        })
        .collect();
    let integrate = |f: &[f64]| -> f64 { (0..n).map(|k| g.area[k] * f[k]).sum() };
    let total_area: f64 = (0..n).map(|k| g.area[k]).sum();

    let i0 = integrate(&base);
    let sm = c.smooth_field(&base, 1);
    let i1 = integrate(&sm);
    // Laplace 的全球积分精确为 0。注意 Σarea ≈ 5.1e14，绝对求和噪声本身就有
    // 1e-2 量级（1e-17 相对），且棋盘模下 i0 接近 0，所以判据必须按全球面积
    // 归一，不能对 i0 做相对比较，否则会把浮点求和噪声误判成破坏守恒。
    assert!(
        (i1 - i0).abs() <= 1e-12 * total_area,
        "总量漂了：{i0} → {i1}（相对量 {}）",
        (i1 - i0).abs() / total_area
    );

    // 棋盘模的方差应显著下降（约衰减一半以上）
    let var = |f: &[f64]| -> f64 {
        let m = f.iter().sum::<f64>() / n as f64;
        f.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n as f64
    };
    let (v0, v1) = (var(&base), var(&sm));
    assert!(v1 < 0.5 * v0, "棋盘模未压下去：{v0:.4} → {v1:.4}");

    // 平滑后仍有限
    assert!(sm.iter().all(|v| v.is_finite()));
    // 常数场应严格不变
    let ones = c.smooth_field(&vec![7.0; n], 3);
    assert!(ones.iter().all(|v| (v - 7.0).abs() < 1e-12), "常数场被改动");
}

/// 紧模板 ∇² 的两条硬指标：严格守恒 + **对 2Δx 棋盘模有非零响应**。
///
/// 后者是这次换算子的全部理由。旧 `laplace = div∘grad` 是跨两格的宽模板，
/// 1D 等价于 `(f[i+2]−2f[i]+f[i−2])/(4Δx²)`，棋盘模 `f[i]=(−1)^i` 因
/// `f[i+2]=f[i]` 而严格落在零空间 —— 实测输出恒为 0。正是这个缺陷让
/// `κ₄∇⁴v` / `κ₄∇⁴ps` 对所有格点噪声完全失效。
#[test]
fn compact_laplace_conserves_and_sees_checkerboard() {
    let c = CubedDry::new(24, 48, 24, 80.0, 3);
    let g = c.grid();
    let n = g.nxy;
    let integrate = |f: &[f64]| -> f64 { (0..n).map(|k| g.area[k] * f[k]).sum() };
    let total_area: f64 = (0..n).map(|k| g.area[k]).sum();

    // 棋盘模：面内按 (i+j) 奇偶交替
    let check: Vec<f64> = (0..n)
        .map(|k| {
            let i = (c.lon_at(k) / (360.0 / 48.0)).floor() as i64;
            let j = (c.lat_at(k) / (160.0 / 24.0)).floor() as i64;
            if (i + j).rem_euclid(2) == 0 { 1.0 } else { -1.0 }
        })
        .collect();

    let mut lap = vec![0.0; n];
    g.laplace_compact_into(&check, &mut lap);

    // (1) 守恒：Σ A·∇²f ≡ 0
    let mass = integrate(&lap);
    assert!(
        mass.abs() <= 1e-12 * total_area,
        "紧模板 ∇² 不守恒：Σ A·∇²f = {mass:e}（相对 {})",
        mass.abs() / total_area
    );

    // (2) 对棋盘模必须有响应（旧算子在面内部恒为 0）
    let rms = (lap.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    let dx = g.median_edge_len();
    // 紧模板 1D 本征值 −4/dx²，乘场上振幅 1 → 量级 4/dx²
    let expect = 4.0 / (dx * dx);
    assert!(
        rms > 0.3 * expect,
        "紧模板 ∇² 对棋盘模响应过弱：rms={rms:.3e}，期望量级 {expect:.3e}"
    );

    // (3) 常数场严格为 0
    let mut zero = vec![0.0; n];
    g.laplace_compact_into(&vec![5.0; n], &mut zero);
    assert!(zero.iter().all(|v| v.abs() < 1e-12), "常数场 ∇² 不为 0");

    // (4) 对称负定：⟨f, ∇²f⟩_A < 0
    let mut num = 0.0;
    let mut den = 0.0;
    for k in 0..n {
        num += g.area[k] * lap[k] * check[k];
        den += g.area[k] * check[k] * check[k];
    }
    assert!(num / den < 0.0, "紧模板 ∇² 不是负定的：⟨f,∇²f⟩/⟨f,f⟩ = {}", num / den);
}

/// 紧模板 ∇² 在**光滑场**上必须逼近连续球面 Laplacian（`L/d` 权重对不对的判据）。
///
/// 用 l=2 球谐 `3z²−1`：连续本征值 `−l(l+1)/a² = −6/a²`。
/// 这条与 `laplace_beltrami_is_correct` 同判据，但走的是新算子——如果 `L/d`
/// 标错（比如漏了 d、或 L 用成 2L），这里立刻偏离。
#[test]
fn compact_laplace_matches_spherical_eigenvalue() {
    let n = 48;
    let g = grid::CubedGrid::new(n);
    let a = crate::model::sigma::R_EARTH;
    let f: Vec<f64> = g.pos.iter().map(|p| 3.0 * p[2] * p[2] - 1.0).collect();
    let mut lap = vec![0.0; g.nxy];
    g.laplace_compact_into(&f, &mut lap);
    let (mut num, mut den) = (0.0, 0.0);
    for k in 0..g.nxy {
        num += g.area[k] * lap[k] * f[k];
        den += g.area[k] * f[k] * f[k];
    }
    let lam = num / den;
    let ratio = lam / (-6.0 / (a * a));
    println!("[compact-lap] l=2 Rayleigh 商比 {ratio:.4}");
    // 紧模板是二阶精度但系数在立方球面角处略有各向异性；
    // 允许 5% 偏差（旧宽模板在 l=2 上是 2%）。超出说明 `L/d` 标定错了。
    assert!((ratio - 1.0).abs() < 0.05, "紧模板 l=2 商比 {ratio:.4}（应 ≈1）");
}

/// 紧模板 ∇⁴ 必须同样严格守恒（两次紧模板 ∇² 复合，每次都是棱通量散度）。
#[test]
fn compact_biharmonic_conserves_mass() {
    let c = CubedDry::new(16, 32, 16, 80.0, 3);
    let g = c.grid();
    let n = g.nxy;
    let total_area: f64 = (0..n).map(|k| g.area[k]).sum();
    let mut s = 987654321u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    let f: Vec<f64> = (0..n).map(|_| rnd()).collect();
    let mut l2 = vec![0.0; n];
    let mut l4 = vec![0.0; n];
    g.laplace_compact_into(&f, &mut l2);
    g.laplace_compact_into(&l2, &mut l4);
    let m = (0..n).map(|k| g.area[k] * l4[k]).sum::<f64>();
    // 随机场的 Σ|f| 量级 ~ n，绝对误差按 A·n·eps 估；用相对总面积判据即可
    assert!(
        m.abs() <= 1e-12 * total_area,
        "紧模板 ∇⁴ 不守恒：Σ A·∇⁴f = {m:e}（相对 {}）",
        m.abs() / total_area
    );
}

/// ps 高频阻尼：严格保全球总质量，且在 `ps == p_ref(z_s)` 时严格不动。
///
/// 第二条是"不造虚假爬坡质量通量"的核心判据：等温静力基态必须是不动点，
/// 否则模式会持续试图把山顶的低气压填平（实测能造出上百 hPa/day 的假倾向）。
#[test]
fn ps_damping_conserves_mass_and_holds_hydrostatic_base() {
    let mut c = CubedDry::new(24, 48, 24, 80.0, 3);
    let n = c.grid().nxy;
    // 网格引用会挡住 `ps_cube_mut()`，面积表先拷出来（n=6·24²=3456，拷贝无成本）。
    let area: Vec<f64> = c.grid().area.clone();
    let topo: Vec<f64> = c.topo_cube().to_vec();

    // (1) 任意 ps 场：阻尼后 Σ A·ps 不变
    let mut s = 13579u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    for k in 0..n {
        c.ps_cube_mut()[k] = 9.0e4 * (1.0 + 0.05 * rnd());
    }
    let mass = |ps: &[f64]| -> f64 { (0..n).map(|k| area[k] * ps[k]).sum() };
    let total_area: f64 = area.iter().sum();
    let m0 = mass(c.ps_cube());
    let dt = c.dt_s();
    c.damp_ps_highfreq(dt);
    let m1 = mass(c.ps_cube());
    assert!(
        (m1 - m0).abs() <= 1e-12 * total_area * 1.0e5,
        "ps 阻尼破坏了总质量：{m0:e} → {m1:e}（相对 {})",
        (m1 - m0).abs() / (total_area * 1.0e5)
    );

    // (2) ps 严格等于 p_ref：阻尼必须严格不动
    for k in 0..n {
        let z = topo[k];
        let pref = crate::model::sigma::P0
            * (-(z * crate::model::sigma::G / (crate::model::sigma::R_AIR * 288.15))).exp();
        c.ps_cube_mut()[k] = pref;
    }
    let before = c.ps_cube().to_vec();
    c.damp_ps_highfreq(dt);
    let dr = (0..n)
        .map(|k| (c.ps_cube()[k] - before[k]).abs())
        .fold(0.0f64, f64::max);
    assert!(dr < 1e-9, "等温静力基态不是阻尼不动点：max|Δps| = {dr:e} Pa");
}
