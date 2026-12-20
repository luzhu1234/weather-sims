//! 决定性：噪声在**立方球场**里，还是**重映射到输出网格**时引入的？
//!
//! 方法：
//!  A. 立方球 ps 场的"格点尺度粗糙度"（用逐格二阶差分代理：中心 − 四邻平均）
//!  B. 重映射后的输出网格 slp 场粗糙度（同样口径）
//!  C. 把**同一个光滑解析场**放到立方球上、重映射，看输出场是否出现粗糙度残余
//!     （若 C 明显非零 → 重映射本身在制造噪声，尤其跨面最近邻分支）
//!
//! 用法：cargo run --release --example remap_noise

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 输出网格的"格点尺度粗糙度"：中心减四邻平均的 RMS / 场范围。
fn out_rough(f: &[f64], nx: usize, ny: usize) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 1..ny - 1 {
        for i in 0..nx {
            let k = j * nx + i;
            let im = j * nx + (i + nx - 1) % nx;
            let ip = j * nx + (i + 1) % nx;
            let c = f[k];
            lo = lo.min(c);
            hi = hi.max(c);
            let nb = 0.25 * (f[im] + f[ip] + f[k - nx] + f[k + nx]);
            let d = c - nb;
            s += d * d;
            n += 1;
        }
    }
    (s / n as f64).sqrt() / (hi - lo).max(1e-12)
}

/// 立方球场的格点尺度粗糙度：中心减四邻平均（用 edge 表）。
fn cube_rough(c: &Climate, f: &[f64]) -> f64 {
    let g = c.core().grid();
    let nxy = g.nxy;
    let mut s = 0.0;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..nxy {
        let mut acc = 0.0;
        for e in 0..4 {
            acc += f[g.edge_of(k, e).nb as usize];
        }
        let nb = 0.25 * acc;
        let d = f[k] - nb;
        lo = lo.min(f[k]);
        hi = hi.max(f[k]);
        s += d * d;
    }
    (s / nxy as f64).sqrt() / (hi - lo).max(1e-12)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/remap_noise.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);
    while c.diag().time_days < 8.0 {
        c.advance();
    }

    let ps_cube = c.core().ps_cube().to_vec();
    let slp_out = c.slp_hpa().unwrap().to_vec();
    let rc = cube_rough(&c, &ps_cube);
    let ro = out_rough(&slp_out, NX, NY);
    writeln!(out, "day {:.2}", c.diag().time_days).ok();
    writeln!(out, "  A 立方球 ps 粗糙度（6N² 格）    {:.5}", rc).ok();
    writeln!(out, "  B 输出网格 slp 粗糙度（192×96） {:.5}", ro).ok();

    // C：光滑解析场（球谐 l=2）放立方球 → 重映射 → 量输出粗糙度
    //    纯光滑场重映射后应几乎无格点尺度噪声；若明显非零，就是重映射的锅。
    let smooth_cube: Vec<f64> = {
        let g = c.core().grid();
        g.pos.iter().map(|p| 3.0 * p[2] * p[2] - 1.0).collect()
    };
    let smooth_out = c.core().remap_to_out(&smooth_cube);
    let rc_s = cube_rough(&c, &smooth_cube);
    let ro_s = out_rough(&smooth_out, NX, NY);
    writeln!(out, "  C 光滑解析场：立方球粗糙度 {:.5}  → 重映射后输出粗糙度 {:.5}", rc_s, ro_s).ok();
    writeln!(out, "     （若 C 的输出粗糙度 ≫ 立方球，说明**重映射**在造噪声）").ok();

    // D：跨面分支占比——重映射里"4 角不全在同一面"的输出格有多少
    let g = c.core().grid();
    let dcell = g.n * g.n;
    let is_cross = |cc: &weather_sim::model::cubed::grid::OutCell| {
        let f0 = cc.idx[0] as usize / dcell;
        !(f0 == cc.idx[1] as usize / dcell
            && f0 == cc.idx[2] as usize / dcell
            && f0 == cc.idx[3] as usize / dcell)
    };
    let cross = g.out.iter().filter(|cc| is_cross(cc)).count();
    writeln!(
        out,
        "  D 跨面输出格（用最近邻而非双线性）: {} / {} ({:.1}%)",
        cross,
        g.out.len(),
        cross as f64 / g.out.len() as f64 * 100.0
    )
    .ok();

    // E：把输出网格切成"跨面格覆盖区"vs"面内格覆盖区"，分别量光滑场重映射后的粗糙度。
    //    若跨面区域的粗糙度远大于面内区域 → 最近邻分支是放大源。
    {
        let mut mask_cross = vec![false; NX * NY];
        // 输出格 c 覆盖的输出网格位置就是 c 在 out 里的顺序（remap 逐格 map）。
        for (o, cc) in g.out.iter().enumerate() {
            if o < mask_cross.len() {
                mask_cross[o] = is_cross(cc);
            }
        }
        let rough_masked = |f: &[f64], want_cross: bool| -> (f64, usize) {
            let mut s = 0.0;
            let mut n = 0usize;
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for j in 1..NY - 1 {
                for i in 0..NX {
                    let k = j * NX + i;
                    if k >= mask_cross.len() || mask_cross[k] != want_cross {
                        continue;
                    }
                    let im = j * NX + (i + NX - 1) % NX;
                    let ip = j * NX + (i + 1) % NX;
                    let nb = 0.25 * (f[im] + f[ip] + f[k - NX] + f[k + NX]);
                    lo = lo.min(f[k]);
                    hi = hi.max(f[k]);
                    let d = f[k] - nb;
                    s += d * d;
                    n += 1;
                }
            }
            ((s / n.max(1) as f64).sqrt() / (hi - lo).max(1e-12), n)
        };
        let (rc_, nc_) = rough_masked(&smooth_out, true);
        let (ri_, ni_) = rough_masked(&smooth_out, false);
        writeln!(out, "  E 光滑场重映射后：跨面区粗糙度 {:.5}（{} 格）  面内区 {:.5}（{} 格）", rc_, nc_, ri_, ni_).ok();
    }
    // F：把跨面格改成"归一化双线性"，看光滑场重映射后的粗糙度能降多少。
    //    现状：跨面 → 最近邻（会造台阶）；改法：用非零权重的角做加权平均。
    {
        let remap_norm = |f: &[f64]| -> Vec<f64> {
            let dcell = g.n * g.n;
            g.out
                .iter()
                .map(|c| {
                    let face = |t: usize| c.idx[t] as usize / dcell;
                    if face(0) == face(1) && face(0) == face(2) && face(0) == face(3) {
                        (0..4).map(|t| c.w[t] * f[c.idx[t] as usize]).sum()
                    } else {
                        // 归一化双线性：只在有非零权重的角上平均
                        let mut sw = 0.0;
                        let mut sv = 0.0;
                        for t in 0..4 {
                            if c.w[t] > 1e-12 {
                                sw += c.w[t];
                                sv += c.w[t] * f[c.idx[t] as usize];
                            }
                        }
                        if sw > 1e-12 { sv / sw } else { f[c.idx[0] as usize] }
                    }
                })
                .collect()
        };
        let smooth_out2 = remap_norm(&smooth_cube);
        writeln!(
            out,
            "  F 光滑场用归一化双线性重映射：输出粗糙度 {:.5}（现状最近邻 {:.5}）",
            out_rough(&smooth_out2, NX, NY),
            ro_s
        )
        .ok();
        // 真实 slp 场也试一次
        let slp_norm = remap_norm(&ps_cube);
        writeln!(
            out,
            "    真实 ps 场：现状重映射 slp 粗糙度 {:.5}  → 归一化双线性后（ps 口径）{:.5}（不可直接比，仅供参考）",
            ro,
            out_rough(&slp_norm, NX, NY)
        )
        .ok();
    }
    out.flush().ok();
    println!("done → {out_path}");
}
