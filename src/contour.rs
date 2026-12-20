//! 等值线提取（marching squares）。纯函数，供等高线 / 等压线 / 等降水量线 / 等温线共用。
//!
//! 接口（已冻结）：输入模式网格标量场，输出若干折线，折线顶点为**连续格点坐标** (fi, fj)：
//! fi 沿经度（0..nx，周期；折线跨过 x 方向周期边界时不要拼接，在边界处断开即可），
//! fj 沿行（0..ny-1，行 0 在北）。前端用 `core.lon_col(0)`/`lat_row` 的线性关系把它们换算成经纬度。

use std::collections::HashMap;

/// 一条等值线 = 一串 (fi, fj) 顶点。
pub type Polyline = Vec<(f64, f64)>;

const NONE: u32 = u32::MAX;

/// 提取 `field` 在 `level` 处的等值线。`field` 为 nx*ny 行主序，x 方向周期，y 方向不周期。
///
/// 约定：
/// * 周期边界用"多一列"的扩展网格处理：第 nx 列等于第 0 列，所以跨缝的线在 fi=nx 与 fi=0 处各断一段。
/// * 含 NaN / inf 的格整格跳过（线在那里断开）。
/// * 闭合曲线首尾点相同（首点重复一次）。
pub fn contour_lines(field: &[f64], nx: usize, ny: usize, level: f64) -> Vec<Polyline> {
    if nx < 2 || ny < 2 || field.len() < nx * ny || !level.is_finite() {
        return Vec::new();
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &field[..nx * ny] {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !(lo <= hi) {
        return Vec::new();
    }
    // 场值恰等于 level 会让 "高于/低于" 的判定在相邻格间不一致、产生退化线段，
    // 统一把阈值抬高一个相对极小量，使 "v == level" 稳定归入 "低于"。
    let scale = (hi - lo).max(level.abs()).max(1e-30);
    let lvl = level + scale * 1e-9;
    if lvl >= hi || lvl < lo {
        return Vec::new();
    }

    // 扩展网格宽 w = nx+1；节点状态 0 低 / 1 高 / 2 无效
    let w = nx + 1;
    let mut st = vec![0u8; w * ny];
    for j in 0..ny {
        for i in 0..w {
            let v = field[j * nx + i % nx];
            st[j * w + i] = if !v.is_finite() { 2 } else { (v > lvl) as u8 };
        }
    }

    // 边编号：水平边 H(i,j)=j*nx+i（连接 (i,j)-(i+1,j)），垂直边 V(i,j)=hcount+j*w+i（连接 (i,j)-(i,j+1)）。
    // 垂直边在第 nx 列与第 0 列编号不同，正是缝处断线的机制。
    let hcount = nx * ny;
    let mut segs: Vec<(usize, usize)> = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx {
            let (sa, sb, sc, sd) = (
                st[j * w + i],
                st[j * w + i + 1],
                st[(j + 1) * w + i + 1],
                st[(j + 1) * w + i],
            );
            if sa == 2 || sb == 2 || sc == 2 || sd == 2 {
                continue;
            }
            let case = sa | (sb << 1) | (sc << 2) | (sd << 3);
            if case == 0 || case == 15 {
                continue;
            }
            let t = j * nx + i; // 上边
            let b = (j + 1) * nx + i; // 下边
            let l = hcount + j * w + i; // 左边
            let r = hcount + j * w + i + 1; // 右边
            match case {
                1 | 14 => segs.push((l, t)),
                2 | 13 => segs.push((t, r)),
                3 | 12 => segs.push((l, r)),
                4 | 11 => segs.push((r, b)),
                6 | 9 => segs.push((t, b)),
                7 | 8 => segs.push((l, b)),
                5 | 10 => {
                    // 鞍点：用格心均值裁决连通方式，保证相邻格给出一致的拓扑
                    let (va, vb, vc, vd) = (
                        field[j * nx + i],
                        field[j * nx + (i + 1) % nx],
                        field[(j + 1) * nx + (i + 1) % nx],
                        field[(j + 1) * nx + i],
                    );
                    let center_high = (va + vb + vc + vd) * 0.25 > lvl;
                    // case 5：a、c 高；case 10：b、d 高。高点在格心连通时，低点各自被孤立切出。
                    let high_joined = center_high == (case == 5);
                    if high_joined {
                        segs.push((t, r));
                        segs.push((l, b));
                    } else {
                        segs.push((l, t));
                        segs.push((r, b));
                    }
                }
                _ => {}
            }
        }
    }
    if segs.is_empty() {
        return Vec::new();
    }

    let point = |e: usize| -> (f64, f64) {
        if e < hcount {
            let (j, i) = (e / nx, e % nx);
            let va = field[j * nx + i];
            let vb = field[j * nx + (i + 1) % nx];
            (i as f64 + ((lvl - va) / (vb - va)).clamp(0.0, 1.0), j as f64)
        } else {
            let e2 = e - hcount;
            let (j, i) = (e2 / w, e2 % w);
            let va = field[j * nx + i % nx];
            let vb = field[(j + 1) * nx + i % nx];
            (i as f64, j as f64 + ((lvl - va) / (vb - va)).clamp(0.0, 1.0))
        }
    };

    // 每条边最多被两个相邻格各用一次，邻接表里每条边至多两个线段
    let mut adj: HashMap<usize, [u32; 2]> = HashMap::with_capacity(segs.len() * 2);
    for (k, &(e1, e2)) in segs.iter().enumerate() {
        for e in [e1, e2] {
            let slot = adj.entry(e).or_insert([NONE, NONE]);
            if slot[0] == NONE {
                slot[0] = k as u32;
            } else {
                slot[1] = k as u32;
            }
        }
    }
    let mut visited = vec![false; segs.len()];
    // 沿 cur 边走向下一个未访问线段，返回该线段的另一条边
    let step = |cur: usize, visited: &mut Vec<bool>| -> Option<usize> {
        let slot = adj.get(&cur)?;
        for &k in slot {
            if k != NONE && !visited[k as usize] {
                visited[k as usize] = true;
                let (e1, e2) = segs[k as usize];
                return Some(if e1 == cur { e2 } else { e1 });
            }
        }
        None
    };

    let mut out: Vec<Polyline> = Vec::new();
    for s in 0..segs.len() {
        if visited[s] {
            continue;
        }
        visited[s] = true;
        let (ea, eb) = segs[s];
        let mut fwd = vec![point(ea), point(eb)];
        let mut cur = eb;
        while let Some(next) = step(cur, &mut visited) {
            fwd.push(point(next));
            cur = next;
        }
        // 闭合曲线在正向行走中已全部访问，反向不会再走到任何线段
        let mut back: Vec<(f64, f64)> = Vec::new();
        let mut cur = ea;
        while let Some(next) = step(cur, &mut visited) {
            back.push(point(next));
            cur = next;
        }
        if back.is_empty() {
            out.push(fwd);
        } else {
            back.reverse();
            back.extend(fwd);
            out.push(back);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
        let mut v = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                v[j * nx + i] = f(i as f64, j as f64);
            }
        }
        v
    }

    #[test]
    fn circle_gives_one_closed_ring() {
        let (nx, ny) = (64, 64);
        let (cx, cy, r) = (32.0, 32.0, 15.0);
        let f = grid(nx, ny, |x, y| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt());
        let lines = contour_lines(&f, nx, ny, r);
        assert_eq!(lines.len(), 1, "圆形场应只有一条线");
        let l = &lines[0];
        assert_eq!(l.first(), l.last(), "圆应闭合（首尾点相同）");
        assert!(l.len() > 40);
        for &(x, y) in l {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            // 线性插值在距离场上的弦高误差 < 0.1 格
            assert!((d - r).abs() < 0.1, "顶点偏离圆 {}", d - r);
        }
    }

    #[test]
    fn linear_field_gives_straight_line() {
        let (nx, ny) = (32, 24);
        // 只随 y 变化：等值线是水平直线，且在 x 方向周期扩展后横跨 0..nx 一整条
        let f = grid(nx, ny, |_, y| y);
        let lines = contour_lines(&f, nx, ny, 10.5);
        assert_eq!(lines.len(), 1);
        let l = &lines[0];
        for &(_, y) in l {
            assert!((y - 10.5).abs() < 1e-6);
        }
        let xs: Vec<f64> = l.iter().map(|p| p.0).collect();
        assert!(xs.iter().cloned().fold(f64::INFINITY, f64::min) < 1e-9);
        assert!((xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - nx as f64).abs() < 1e-9);
        // 斜面：缝格之外的顶点必须满足 2x + y = level（线性插值对线性场精确）
        let f = grid(nx, ny, |x, y| 0.5 * x + y);
        let lines = contour_lines(&f, nx, ny, 12.3);
        assert!(!lines.is_empty());
        for l in &lines {
            for &(x, y) in l {
                if x <= (nx - 1) as f64 {
                    assert!((0.5 * x + y - 12.3).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn saddle_follows_center_value() {
        // 2×2 鞍点格：a、c 高，b、d 低。格心均值 (1+1+0+0)/4=0.5
        let build = |hi: f64, lo: f64| {
            // 外围垫一圈低值，避开周期缝对测试的干扰
            let (nx, ny) = (6, 6);
            let mut f = vec![-5.0; nx * ny];
            let set = |f: &mut Vec<f64>, i: usize, j: usize, v: f64| f[j * nx + i] = v;
            set(&mut f, 2, 2, hi);
            set(&mut f, 3, 2, lo);
            set(&mut f, 3, 3, hi);
            set(&mut f, 2, 3, lo);
            (f, nx, ny)
        };
        // 对角两高值很大：格心均值高于阈值 → 高值连通，线数少
        let (f, nx, ny) = build(10.0, 0.0);
        let joined = contour_lines(&f, nx, ny, 3.0);
        // 对角两高值略高于阈值：格心均值低于阈值 → 高值被切开，是两个孤立的圈
        let (f, nx, ny) = build(4.0, -4.0);
        let split = contour_lines(&f, nx, ny, 3.0);
        assert_eq!(joined.len(), 1, "高值经格心连通应为一圈");
        assert_eq!(split.len(), 2, "高值被格心低值隔开应为两圈");
        for l in joined.iter().chain(split.iter()) {
            assert_eq!(l.first(), l.last());
        }
    }

    #[test]
    fn level_equal_to_field_values_is_stable() {
        // 场值恰为整数，level 也取整数：不应 panic，也不应产生退化/NaN 顶点
        let (nx, ny) = (20, 20);
        let f = grid(nx, ny, |x, y| (x + y).floor());
        for lv in [5.0, 10.0, 19.0] {
            let lines = contour_lines(&f, nx, ny, lv);
            assert!(!lines.is_empty());
            for l in &lines {
                assert!(l.len() >= 2);
                for &(x, y) in l {
                    assert!(x.is_finite() && y.is_finite());
                    assert!(x >= 0.0 && x <= nx as f64 && y >= 0.0 && y <= (ny - 1) as f64);
                }
            }
        }
        // 常数场恰等于 level：没有等值线
        assert!(contour_lines(&vec![3.0; 16 * 16], 16, 16, 3.0).is_empty());
        assert!(contour_lines(&vec![3.0; 16 * 16], 16, 16, 4.0).is_empty());
    }

    #[test]
    fn periodic_seam_splits_into_two_pieces() {
        // 高斯峰落在 i=0 列上：圈跨缝，应在 fi=0 与 fi=nx 各断成一段，不拼接
        let (nx, ny) = (48, 32);
        let f = grid(nx, ny, |x, y| {
            let dx = if x > nx as f64 / 2.0 { x - nx as f64 } else { x };
            (-(dx * dx + (y - 16.0).powi(2)) / 40.0).exp()
        });
        let lines = contour_lines(&f, nx, ny, 0.3);
        assert_eq!(lines.len(), 2, "跨缝的圈应断成两段: {}", lines.len());
        let mut touches_left = 0;
        let mut touches_right = 0;
        for l in &lines {
            assert_ne!(l.first(), l.last(), "跨缝后每段都是开口的");
            let xs: Vec<f64> = l.iter().map(|p| p.0).collect();
            let mn = xs.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if mn < 1e-9 {
                touches_left += 1;
            }
            if (mx - nx as f64).abs() < 1e-9 {
                touches_right += 1;
            }
        }
        assert_eq!((touches_left, touches_right), (1, 1));
        // 两段在缝上的端点 fj 必须一一对应（同一个物理点的两侧）
        let ends = |at_left: bool| -> Vec<f64> {
            let mut v = Vec::new();
            for l in &lines {
                for p in [l.first().unwrap(), l.last().unwrap()] {
                    let on = if at_left { p.0 < 1e-9 } else { (p.0 - nx as f64).abs() < 1e-9 };
                    if on {
                        v.push(p.1);
                    }
                }
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        };
        let (l, r) = (ends(true), ends(false));
        assert_eq!(l.len(), 2);
        assert_eq!(r.len(), 2);
        for k in 0..2 {
            assert!((l[k] - r[k]).abs() < 1e-6);
        }
    }

    #[test]
    fn nan_cells_are_skipped() {
        let (nx, ny) = (24, 24);
        let mut f = grid(nx, ny, |_, y| y);
        f[12 * nx + 8] = f64::NAN;
        let lines = contour_lines(&f, nx, ny, 11.5);
        assert!(!lines.is_empty());
        let mut total = 0;
        for l in &lines {
            for &(x, y) in l {
                assert!(x.is_finite() && y.is_finite());
                total += 1;
            }
        }
        assert!(total > 10);
        // 含 NaN 的格不出线：线在 NaN 处断开，段数多于无 NaN 时
        let clean = contour_lines(&grid(nx, ny, |_, y| y), nx, ny, 11.5);
        assert!(lines.len() > clean.len());
        assert!(contour_lines(&vec![f64::NAN; nx * ny], nx, ny, 1.0).is_empty());
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        assert!(contour_lines(&[], 0, 0, 0.0).is_empty());
        assert!(contour_lines(&[1.0, 2.0], 2, 1, 1.5).is_empty());
        assert!(contour_lines(&[1.0; 4], 2, 2, f64::NAN).is_empty());
    }
}
