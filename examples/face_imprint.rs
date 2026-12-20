//! 查"赤道珠链"是不是**立方球面板边界印迹**（grid imprinting）。
//!
//! ## 现象
//!
//! 渲染图上赤道附近的两个蓝色带里，有一串串**等间距**的 `o0o` 小环，
//! 间距看起来一致、排列规则。这不像自然结构 —— 自然的中尺度扰动不会
//! 这么规整。等间距 + 沿纬向排列 = 典型的**网格印迹**。
//!
//! ## 立方球的特殊问题
//!
//! 立方球有 6 个面、12 条棱。沿面板棱，网格的**取向**发生 90° 跳变，
//! 而紧模板 `∇²_c` 隐含假设格心连线垂直于棱（正交五点格式）。在棱上，
//! 两个方向的格线是斜交的（60°/120°），正交假设失效 → 光滑场的 ∇² 在棱处
//! 出现 ~O(1) 误差 → 被第二次套用放大 Δx⁻² 倍。
//!
//! 判据：把 `∇²_c ps` 的绝对值按**到最近面板棱的距离**分箱。若棱附近显著
//! 高于面内部，就是印迹。
//!
//! ## 怎么算"到面板棱的距离"
//!
//! 立方球的面板棱对应"两个球面坐标分量的绝对值相等"的位置。格心 (x,y,z)
//! 中，最大的两个分量相等时就在棱上。用
//! `edge_dist = max_comp - second_max_comp`（归一化后）作为代理：
//! 该值越小，越靠近棱。
//!
//! 用法：`cargo run --release --example face_imprint`

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

fn run(terr: &Terrain, out: &mut std::fs::File) {
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 4.0 {
        c.advance();
    }

    let g = c.core().grid();
    let nxy = g.nxy;
    let ps = c.core().ps_cube().to_vec();
    let mut lap = vec![0.0f64; nxy];
    g.laplace_compact_into(&ps, &mut lap);

    // 到面板棱的距离代理：|p| 归一化后，最大分量 - 次大分量
    // （在面中心 → 1（只有一个分量占优）；在棱上 → 0（两个分量相等）；在角点 → 也趋 0）
    let edge_prox = |p: [f64; 3]| -> f64 {
        let mut a: [f64; 3] = [p[0].abs(), p[1].abs(), p[2].abs()];
        a.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
        // a[0] >= a[1] >= a[2]
        a[0] - a[1]
    };

    // 分箱：edge_prox 越小越靠近棱
    let bins: [(f64, f64, &str); 6] = [
        (0.00, 0.02, "棱上 (<0.02)"),
        (0.02, 0.05, "近棱 0.02-0.05"),
        (0.05, 0.10, "0.05-0.10"),
        (0.10, 0.20, "0.10-0.20"),
        (0.20, 0.40, "0.20-0.40"),
        (0.40, 1.01, "面中心 >0.40"),
    ];

    writeln!(out, "∇²_c ps 的强度 vs 到面板棱的距离（day 4）").ok();
    writeln!(out, "  edge_prox = |p| 归一化后的 (最大分量 − 次大分量)；0=棱上，1=面中心").ok();
    writeln!(out, "  若棱附近的 rms(∇²ps) 显著更高 → 面板边界印迹").ok();
    writeln!(out, "\n{:>18} {:>8} {:>14} {:>14} {:>10}", "分箱", "格数", "rms(∇²ps)", "rms(ps扰动)", "比值").ok();
    // 先算 ps 的面积加权均值做扰动
    let (mut s, mut w) = (0.0, 0.0);
    for k in 0..nxy {
        s += g.area[k] * ps[k];
        w += g.area[k];
    }
    let mean = s / w;

    let mut overall = 0.0;
    let mut overall_n = 0.0;
    for &(lo, hi, name) in bins.iter() {
        let (mut sl, mut sf, mut n, mut tw) = (0.0, 0.0, 0usize, 0.0);
        for k in 0..nxy {
            let e = edge_prox(g.pos[k]);
            if e < lo || e >= hi {
                continue;
            }
            let a = g.area[k];
            sl += a * lap[k] * lap[k];
            let d = ps[k] - mean;
            sf += a * d * d;
            tw += a;
            n += 1;
        }
        if n == 0 || tw <= 0.0 {
            continue;
        }
        let rl = (sl / tw).sqrt();
        let rf = (sf / tw).sqrt();
        overall += sl;
        overall_n += tw;
        writeln!(out, "{name:>18} {n:>8} {rl:>14.4e} {rf:>14.1} {:>10.5}", rl / rf.max(1e-300)).ok();
    }
    let glob = (overall / overall_n).sqrt();
    writeln!(out, "\n全场 rms(∇²ps) = {glob:.4e}").ok();

    // 角点专项：三个分量两两都接近（正八面体顶点方向 = 立方球 8 个角点）
    writeln!(out, "\n角点附近（三个 |分量| 中最小者 > 0.5，即 8 个立方体顶点方向）：").ok();
    let (mut sl, mut sf, mut n, mut tw) = (0.0, 0.0, 0usize, 0.0);
    for k in 0..nxy {
        let p = g.pos[k];
        let m = p[0].abs().min(p[1].abs()).min(p[2].abs());
        if m <= 0.5 {
            continue;
        }
        let a = g.area[k];
        sl += a * lap[k] * lap[k];
        let d = ps[k] - mean;
        sf += a * d * d;
        tw += a;
        n += 1;
    }
    if n > 0 && tw > 0.0 {
        writeln!(out, "  {n} 格  rms(∇²ps) {:.4e}  rms(ps) {:.1}  比值 {:.5}",
            (sl / tw).sqrt(), (sf / tw).sqrt(), (sl / tw).sqrt() / (sf / tw).sqrt().max(1e-300)).ok();
    }

    // 赤道带内部再分一次（若印迹在赤道特别强，说明与 f→0 叠加）
    writeln!(out, "\n赤道带（|lat|<10°）内部按 edge_prox 分箱：").ok();
    for &(lo, hi, name) in bins.iter() {
        let (mut sl, mut tw, mut n) = (0.0, 0.0, 0usize);
        for k in 0..nxy {
            if g.lat[k].abs() >= 10.0 {
                continue;
            }
            let e = edge_prox(g.pos[k]);
            if e < lo || e >= hi {
                continue;
            }
            let a = g.area[k];
            sl += a * lap[k] * lap[k];
            tw += a;
            n += 1;
        }
        if n == 0 || tw <= 0.0 {
            continue;
        }
        writeln!(out, "{name:>18} {n:>8} {:.4e}", (sl / tw).sqrt()).ok();
    }
    out.flush().ok();
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/face_imprint.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);

    // ⚠ 旧版只跑真实地形，`rms(∇²ps)` 在棱附近的 1.8× 富集被地形本身污染
    //   （一次次网格山就会抬高 ∇²）。这里加一对照组：**同初值、同动力、
    //   平地形**（`terr.mean` 全零），用两组的比值扣掉地形基线。
    let mut flat = Terrain::new(768, 384, NX, NY);
    flat.mean = vec![0.0f32; NX * NY];
    flat.land_frac = vec![0.0f32; NX * NY];
    flat.std = vec![0.0f32; NX * NY];

    writeln!(out, "\n########## 真实地形 ##########").ok();
    run(&terr, &mut out);
    writeln!(out, "\n########## 平地形（基线，扣地形污染） ##########").ok();
    run(&flat, &mut out);
    out.flush().ok();
    println!("done → {out_path}");
}
