//! 长时间气候运行：打印全球平均量与纬向平均，用于验证与调参。
//! 用法：climate_run <nx> <ny> <模式日数> [打印间隔日]
//! 例：cargo run --release --example climate_run -- 96 48 400 10

use std::time::Instant;
use weather_sim::climate::Climate;
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn zonal(f: &[f64], nx: usize, j: usize) -> f64 {
    f[j * nx..(j + 1) * nx].iter().sum::<f64>() / nx as f64
}

/// 全球 T2m 的两种面积口径对照：真实 cosφ（正确）vs 钳制 cosφ（旧口径，用于量化差异）。
///
/// ⚠ 诊断场在**输出网格**（nx×ny）上，所以纬度取输出网格行，不能用立方球 `cos_w()`。
fn t2m_both(c: &Climate, nx: usize, ny: usize) -> (f64, f64) {
    let t = c.t2m_c().unwrap();
    let lat_max = c.lat_max();
    let cos55 = 55.0f64.to_radians().cos();
    let (mut st, mut wt, mut sc, mut wc) = (0.0, 0.0, 0.0, 0.0);
    for j in 0..ny {
        let lat = lat_max - 2.0 * lat_max * (j as f64 + 0.5) / ny as f64;
        let w = lat.to_radians().cos().max(1e-6);
        let (at, ac) = (w, w.max(cos55));
        let row: f64 = t[j * nx..(j + 1) * nx].iter().sum();
        st += at * row;
        wt += at * nx as f64;
        sc += ac * row;
        wc += ac * nx as f64;
    }
    (st / wt, sc / wc)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(96);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let days: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(100.0);
    let every: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(10.0);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    // 立方球每面格数（WX_CN 可覆盖，默认 48）。N=96 用于检验高分辨率稳定性。
    let cn: usize = std::env::var("WX_CN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(48);
    let mut c = Climate::new(cn, nx, ny, 80.0, 7);
    if std::env::var("WX_FLAT").is_ok() {
        c.reset(&vec![0.0f32; nx * ny]);
    } else {
        c.reset(&terr.mean);
        c.set_surface_stats(&terr.land_frac, &terr.std);
    }
    let (land, _, _) = terr.stats();
    if std::env::var("WX_NOPHYS").is_ok() {
        c.physics_on = false;
    }
    println!("grid {nx}x{ny}  dt={}s  physics={}s  land={:.0}%", c.dt_s(), c.dt_phys(), land * 100.0);
    println!("{:>6} {:>7} {:>6} {:>6} {:>7} {:>6} {:>6} {:>5} {:>6} {:>5} {:>7} {:>4}",
        "day", "T2m°C", "SST", "P mm/d", "OLR", "ASR", "net", "cld%", "umax", "iceN%", "Tdeep", "nan");

    let steps = (c.steps_per_day() * days) as usize;
    let per_print = (c.steps_per_day() * every) as usize;
    let t0 = Instant::now();
    for s in 1..=steps {
        c.step();
        if s % per_print == 0 || s == steps {
            let g = c.global_stats();
            let d = c.diag();
            // 逐层温度极值：定位失稳从哪一层开始（上层辐射失稳 / 低层边界层失稳表现完全不同）
            //
            // ⚠ 这里必须用**立方球**格数 6N²（`core.grid().nxy`），不能用输出网格的
            //   nx*ny。`theta_raw()` 是立方球数组（NL×6N²），拿 4608 当 stride 会读到
            //   错层的值——旧版就这样打印出 "Tmax 507 K, Tmin 171 K" 的假失稳，
            //   而同期 nan=0、umax=14.5，模型其实完全正常。
            let core = c.core();
            let ncube = core.grid().nxy;
            let (th, ps) = (core.theta_raw(), core.ps_field());
            let (mut tmax, mut tmax_at) = (0.0f64, 0usize);
            let mut tmin = 1e9f64;
            for l in 0..NL {
                for k in 0..ncube {
                    let t = th[l * ncube + k]
                        * (ps[k] * weather_sim::climate::moist::sig_c(l) / 101325.0).powf(287.0 / 1004.0);
                    if t > tmax {
                        tmax = t;
                        tmax_at = l;
                    }
                    tmin = tmin.min(t);
                }
            }
            println!("{:>6.0} {:>7.2} {:>6.2} {:>6.2} {:>7.1} {:>6.1} {:>6.1} {:>5.1} {:>6.1} {:>5.1} {:>7.2} {:>4} | Tmax {:>6.1}K [L{tmax_at}] Tmin {:.0}K",
                c.time_days(), g.t2m, g.sst, g.precip, g.olr, g.asr, g.asr - g.olr,
                g.cloud * 100.0, d.umax, g.ice_n * 100.0, c.deep_temp_mean(), d.nan, tmax, tmin);
            if d.nan > 0 || d.umax > 240.0 {
                println!("ABORT: 数值失稳  Tmin={tmin:.1}K");
                break;
            }
        }
    }
    let el = t0.elapsed().as_secs_f64();
    println!("elapsed {el:.0}s  ({:.1}s / 模式日)", el / c.time_days().max(1e-9));

    let (t_true, t_clamp) = t2m_both(&c, nx, ny);
    println!("全球 T2m：真实 cosφ 权重 {t_true:.2} °C   |  钳制 cosφ 权重 {t_clamp:.2} °C  （差 {:+.2} K）",
        t_clamp - t_true);

    let t2m = c.t2m_c().unwrap();
    let pr = c.precip_mm_day().unwrap();
    let slp = c.slp_hpa().unwrap();
    // 纬向 SST / 深层水温：按立方球格直接分箱（输出网格上取不到 sfc）
    let mut bins = vec![(0.0f64, 0usize, 0.0f64, 0usize); 18]; // (SST和, 数, Tdeep和, 数)
    for k in 0..c.sfc_cube().len() {
        let s = &c.sfc_cube()[k];
        if s.land {
            continue;
        }
        let lat = c.core().lat_at(k);
        let j = (((lat + 90.0) / 10.0) as usize).min(17);
        bins[j].0 += s.ts;
        bins[j].1 += 1;
        bins[j].2 += c.deep_temp_cube()[k];
        bins[j].3 += 1;
    }
    println!("\n纬向 SST / 深层水温 (只在海洋格上平均；格数少的分箱误差大)");
    for (j, b) in bins.iter().enumerate() {
        if b.1 == 0 {
            continue;
        }
        println!("{:>5.0}–{:<4.0}: SST {:>6.2} °C   Tdeep {:>6.2} °C  ({:>5} 格)",
            -90.0 + 10.0 * j as f64, -80.0 + 10.0 * j as f64,
            b.0 / b.1 as f64 - 273.15, b.2 / b.3.max(1) as f64 - 273.15, b.1);
    }
    println!("\n纬向平均 (lat: T2m°C  降水mm/d  SLP hPa  u_low m/s)");
    for j in (0..ny).step_by((ny / 16).max(1)) {
        let u = zonal(c.wind_u(), nx, j);
        println!("{:>6.1}: {:>7.1} {:>7.2} {:>8.1} {:>7.1}",
            c.lat_row(j), zonal(t2m, nx, j), zonal(pr, nx, j), zonal(slp, nx, j), u);
    }
    if let Some(z) = c.climate_zone() {
        let n = z.iter().filter(|&&v| v > 0).count();
        println!("\n气候统计进度 {:.0}%  已分类陆地格 {n}", c.climate_progress() * 100.0);
    }
}
