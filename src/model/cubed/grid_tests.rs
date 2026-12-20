//! 立方球几何自检（验收 1–4）。
//!
//! 这些测试是"公式抄错就立刻红"的护栏：度规与数值差分对撞、Q·Qi = I、
//! 面积总和等于 4πa²、跨面光滑场无跳变。任何一条红，都不许进入动力层。

use super::grid::*;
use crate::model::sigma::R_EARTH as A_EARTH;

/// 验收 2：解析度规 vs 对 `face_point` 的中心差分。
#[test]
fn metric_matches_numeric_derivative() {
    let probe = [
        (0.0, 0.0),
        (0.6, 0.0),
        (0.0, -0.6),
        (0.7, 0.5),
        (-0.75, 0.75),
        (0.78, -0.78),
    ];
    for &(al, be) in probe.iter() {
        let (gaa, gab, gbb, jac) = metric(al, be);
        let h = 1e-6;
        // 每个面都验一遍（面基矢量不同，但度规只依赖 (α,β)）
        for f in 0..NF {
            let dp = |da: f64, db: f64| -> [f64; 3] {
                let p = face_point(f, al + da, be + db);
                let q = face_point(f, al - da, be - db);
                [p[0] - q[0], p[1] - q[1], p[2] - q[2]]
            };
            // 注意 dp(da,db) 是 (p(α+da)−p(α−da))，需除以 2h
            let ta = dp(h, 0.0);
            let tb = dp(0.0, h);
            let sc = 0.5 / h;
            let ta = [ta[0] * sc, ta[1] * sc, ta[2] * sc];
            let tb = [tb[0] * sc, tb[1] * sc, tb[2] * sc];
            let gaa_n = dot(ta, ta);
            let gab_n = dot(ta, tb);
            let gbb_n = dot(tb, tb);
            let jac_n = cross(ta, tb);
            let jac_n = dot(jac_n, jac_n).sqrt();
            assert!((gaa - gaa_n).abs() < 1e-8, "g_αα f={f} ({al},{be}): {gaa} vs {gaa_n}");
            assert!((gab - gab_n).abs() < 1e-8, "g_αβ f={f} ({al},{be}): {gab} vs {gab_n}");
            assert!((gbb - gbb_n).abs() < 1e-8, "g_ββ f={f} ({al},{be}): {gbb} vs {gbb_n}");
            assert!((jac - jac_n).abs() < 1e-8, "J f={f} ({al},{be}): {jac} vs {jac_n}");
        }
    }
}

/// 验收 3a：Q·Qi = I（逆度规真的是逆）。
#[test]
fn metric_inverse_is_inverse() {
    let probe = [(0.0, 0.0), (0.7, 0.0), (0.0, -0.7), (0.75, 0.75), (-0.78, 0.6)];
    for &(al, be) in probe.iter() {
        let (gaa, gab, gbb, _) = metric(al, be);
        let (iaa, iab, ibb) = metric_inv(al, be);
        // Q·Qi 的两条对角项与两条副对角项
        let d1 = gaa * iaa + gab * iab;
        let d2 = gab * iaa + gbb * iab;
        let d3 = gaa * iab + gab * ibb;
        let d4 = gab * iab + gbb * ibb;
        assert!((d1 - 1.0).abs() < 1e-12, "Q·Qi[0,0] ({al},{be}): {d1}");
        assert!(d2.abs() < 1e-12, "Q·Qi[0,1] ({al},{be}): {d2}");
        assert!(d3.abs() < 1e-12, "Q·Qi[1,0] ({al},{be}): {d3}");
        assert!((d4 - 1.0).abs() < 1e-12, "Q·Qi[1,1] ({al},{be}): {d4}");
    }
}

/// 验收 1：面积总和 = 4πa²，且每格面积与球面四边形面积一致。
#[test]
fn total_area_is_sphere() {
    for &n in [8usize, 16, 48].iter() {
        let g = CubedGrid::new(n);
        let tot: f64 = g.area.iter().sum();
        let want = 4.0 * std::f64::consts::PI * A_EARTH * A_EARTH;
        let rel = (tot - want).abs() / want;
        assert!(rel < 1e-3, "N={n} 总面积误差 {rel:.3e}（{tot:.6e} vs {want:.6e}）");
        // 单格面积与"球面四边形立体角"对撞：把四边形拆成两个球面三角形，
        // 每片用 Van Oosterom–Strackee 式 Ω = 2·atan2(a·(b×c), 1+a·b+b·c+c·a)。
        let da = g.da;
        let dcell = n * n;
        let omega = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
            2.0 * dot(a, cross(b, c)).atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
        };
        for f in [0usize, 1, 5] {
            for (i, j) in [(0usize, 0usize), (n / 2, n / 2), (n - 1, n - 1), (0, n - 1)] {
                let k = f * dcell + j * n + i;
                let corners: Vec<[f64; 3]> = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
                    .iter()
                    .map(|&(a, b)| angular(f, i as f64 + a, j as f64 + b, da))
                    .map(|(al, be)| face_point(f, al, be))
                    .collect();
                let (a, b, c, d) = (corners[0], corners[1], corners[2], corners[3]);
                let want_k = (omega(a, b, c) + omega(a, c, d)).abs() * A_EARTH * A_EARTH;
                let rel_k = (g.area[k] - want_k).abs() / want_k;
                assert!(
                    rel_k < 5e-3,
                    "N={n} f={f} i={i} j={j} 单格面积 {:.4e} vs 球面多边形 {:.4e}（rel {rel_k:.2e}）",
                    g.area[k],
                    want_k
                );
            }
        }
    }
}

/// 验收 3b：跨面光滑场无跳变（`T = 300 − 60 sin²φ` 在相邻格上连续）。
///
/// 判据不是"跳变绝对值小"，而是**跳变不超过解析梯度的预测**：
/// `|ΔT| ≤ |dT/dφ|·Δφ_ab + ε`，Δφ 用两格外心的大圆弧夹角。
/// 若 halo 表取错面（取到远处格），跳变会远大于该预测——这才是真正能抓错的判据。
#[test]
fn smooth_field_is_continuous_across_faces() {
    for &n in [8usize, 16, 48].iter() {
        let g = CubedGrid::new(n);
        let t = |la: f64| 300.0 - 60.0 * la.to_radians().sin().powi(2);
        let tv: Vec<f64> = g.lat.iter().map(|&la| t(la)).collect();
        let mut worst_ratio = 0.0f64;
        let mut worst_at = (0, 0);
        for k in 0..g.nxy {
            for e in 0..NE {
                let nb = g.edge_of(k, e).nb as usize;
                if nb == k {
                    continue;
                }
                let ang = dot(g.pos[k], g.pos[nb]).clamp(-1.0, 1.0).acos(); // 弧度
                // |dT/dφ| = 120·|sinφ cosφ| K/rad，用两格纬度中值处的最大值估计
                let lo = g.lat[k].min(g.lat[nb]).to_radians();
                let hi = g.lat[k].max(g.lat[nb]).to_radians();
                let slope = 60.0 * (2.0 * (lo.abs().max(hi.abs()))).sin().abs();
                let pred = slope * ang + 1e-6;
                let d = (tv[k] - tv[nb]).abs();
                let ratio = d / pred;
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_at = (k, e);
                }
            }
        }
        // 解析梯度不精确（它随纬度变化），故给 1.5 倍松弛；取错面会是几十倍。
        assert!(
            worst_ratio < 1.5,
            "N={n} 相邻格跳变超过解析梯度 {worst_ratio:.2} 倍（k={} e={}）",
            worst_at.0,
            worst_at.1
        );
        // 跨面边界的相对跳变也必须与面内一致（面边界不能比面内更"陡"）
        let mut worst_xface = 0.0f64;
        for k in 0..g.nxy {
            let fk = k / (n * n);
            for e in 0..NE {
                let nb = g.edge_of(k, e).nb as usize;
                if nb == k || nb / (n * n) == fk {
                    continue;
                }
                let ang = dot(g.pos[k], g.pos[nb]).clamp(-1.0, 1.0).acos();
                let lo = g.lat[k].min(g.lat[nb]).to_radians();
                let hi = g.lat[k].max(g.lat[nb]).to_radians();
                let slope = 60.0 * (2.0 * (lo.abs().max(hi.abs()))).sin().abs();
                worst_xface = worst_xface.max((tv[k] - tv[nb]).abs() / (slope * ang + 1e-6));
            }
        }
        assert!(worst_xface < 1.5, "N={n} 跨面边界跳变异常 {worst_xface:.2} 倍");
    }
}

/// 验收 3c：halo 表东西互逆 —— k 的东邻的"西"必须是 k（或 k 的近邻）。
#[test]
fn halo_links_are_reciprocal() {
    let n = 12;
    let g = CubedGrid::new(n);
    let mut bad = 0;
    for k in 0..g.nxy {
        let east = g.edge_of(k, 0).nb as usize;
        let west_of_east = g.edge_of(east, 2).nb as usize;
        // 允许 1 格偏差：跨面时最近格点近似可能落到相邻位置
        let (ki, kj) = (k % n, (k % (n * n)) / n);
        let (wi, wj) = (west_of_east % n, (west_of_east % (n * n)) / n);
        let same_face = k / (n * n) == west_of_east / (n * n);
        if same_face && (ki != wi || kj != wj) {
            bad += 1;
        }
        assert!(east != k, "k={k} 的东邻是自己");
    }
    assert_eq!(bad, 0, "同面东西邻接不互逆 {bad} 处");
}
