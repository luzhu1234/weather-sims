//! 气候态环流诊断：纬向平均风/温度/降水/气压 + 涡动统计 + 陆海分离温度。
//! 用法：climate_zonal <nx> <ny> <模式日数>   环境 WX_FLAT=1 关地形

use weather_sim::climate::Climate;
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(48);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let days: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(150.0);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    if std::env::var("WX_FLAT").is_ok() {
        c.reset(&vec![0.0f32; nx * ny]);
    } else {
        c.reset(&terr.mean);
        c.set_surface_stats(&terr.land_frac, &terr.std);
    }
    let steps = (c.steps_per_day() * days) as usize;
    if std::env::var("WX_NOPHYS").is_ok() {
        c.physics_on = false;
    }
    // 最后 30 天做时间平均
    let avg_from = steps.saturating_sub((c.steps_per_day() * 30.0) as usize);
    let nxy = nx * ny;
    let z = |f: &[f64]| f.to_vec();
    let (mut ua, mut va, mut tha) = (vec![0.0; NL * nxy], vec![0.0; NL * nxy], vec![0.0; NL * nxy]);
    let (mut t2a, mut pa, mut ppa) = (vec![0.0; nxy], vec![0.0; nxy], vec![0.0; nxy]);
    let mut cnt = 0.0;
    for s in 1..=steps {
        c.step();
        if s > avg_from {
            let core = c.core();
            // 全层场取**输出网格**版本（`NL*onx*ony`），与 `nx×ny` 诊断一致
            let (uo, vo) = core.uv_out();
            let tho = core.theta_out();
            for k in 0..NL * nxy {
                ua[k] += uo[k];
                va[k] += vo[k];
                tha[k] += tho[k];
            }
            for k in 0..nxy {
                t2a[k] += c.t2m_c().unwrap()[k];
                pa[k] += c.slp_hpa().unwrap()[k];
                ppa[k] += c.precip_mm_day().unwrap()[k];
            }
            cnt += 1.0;
        }
    }
    let _ = z;
    for v in [&mut ua, &mut va, &mut tha, &mut t2a, &mut pa, &mut ppa] {
        v.iter_mut().for_each(|x| *x /= cnt);
    }
    let g = c.global_stats();
    println!("grid {nx}x{ny} {days:.0}d  平均 {:.0} 样本", cnt);
    println!("全球 T2m={:.2} SST={:.2} P={:.2} OLR={:.1} ASR={:.1} cld={:.0}%",
        g.t2m, g.sst, g.precip, g.olr, g.asr, g.cloud * 100.0);
    println!("\n{:>6} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5}",
        "lat", "T2m", "Tland", "Toc", "P", "SLP", "u870", "u490", "u160", "eke", "land%");
    let lat = |j: usize| c.lat_row(j);
    for j in 0..ny {
        let n = |f: &[f64]| f[j * nx..(j + 1) * nx].iter().sum::<f64>() / nx as f64;
        let (mut tl, mut to, mut nl, mut no) = (0.0, 0.0, 0.0, 0.0);
        let landf = c.land_mask().unwrap();
        for i in 0..nx {
            let k = j * nx + i;
            if landf[k] > 0.5 {
                tl += t2a[k];
                nl += 1.0;
            } else {
                to += t2a[k];
                no += 1.0;
            }
        }
        // 涡动动能（u、v 相对纬向平均的方差）×0.5
        let (mut em, mut ubar, mut vbar) = (0.0, 0.0, 0.0);
        for k in 0..NL {
            let off = k * nxy;
            let (mut us, mut vs) = (0.0, 0.0);
            for i in 0..nx {
                us += ua[off + j * nx + i];
                vs += va[off + j * nx + i];
            }
            us /= nx as f64;
            vs /= nx as f64;
            ubar += us / NL as f64;
            vbar += vs / NL as f64;
            for i in 0..nx {
                let du = ua[off + j * nx + i] - us;
                let dv = va[off + j * nx + i] - vs;
                em += 0.5 * (du * du + dv * dv);
            }
        }
        let _ = (ubar, vbar);
        // 底层 σ≈0.875、中层 0.458、高层 0.125
        let row = |l: usize| ua[l * nxy + j * nx..l * nxy + (j + 1) * nx].iter().sum::<f64>() / nx as f64;
        println!("{:>6.1} {:>7.2} {:>7.2} {:>7.2} {:>6.2} {:>6.1} {:>6.1} {:>6.1} {:>6.1} {:>6.1} {:>5.0}",
            lat(j), n(&t2a), if nl > 0.0 { tl / nl } else { f64::NAN },
            if no > 0.0 { to / no } else { f64::NAN }, n(&ppa), n(&pa),
            row(10), row(5), row(1), em / NL as f64, 100.0 * nl / nx as f64);
    }
}
