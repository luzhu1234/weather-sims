//! 失稳定位：按小时打印各层温度范围、比湿、地面气压、风速及其位置。
//! 用法：climate_diag <nx> <ny> <小时数> [间隔小时]

use weather_sim::climate::Climate;
use weather_sim::model::sigma::NL;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(96);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
    let hours: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(24.0);
    let every: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3.0);
    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut c = Climate::new(48, nx, ny, 80.0, 7);
    if std::env::var("WX_FLAT").is_ok() {
        c.reset(&vec![0.0f32; nx * ny]);
    } else {
        c.reset(&terr.mean);
        c.set_surface_stats(&terr.land_frac, &terr.std);
    }
    let nxy = c.core().grid().nxy;
    let kap = 287.0 / 1004.0;
    let report = |c: &Climate, h: f64| {
        let core = c.core();
        let ps = core.ps_cube();
        let th = core.th_cube();
        let q = core.q_cube();
        let (u, _) = core.u_raw_uv();
        let (pmin, pmax) = ps.iter().fold((1e9f64, 0.0f64), |(a, b), &p| (a.min(p), b.max(p)));
        println!("--- t={h:.1}h  ps[{:.0},{:.0}] Pa  mass={:.6e}", pmin, pmax, c.mass_integral());
        for l in [0usize, 2, 5, 8, 11] {
            let (mut tmin, mut tmax, mut qmax, mut umax) = (1e9f64, 0.0f64, 0.0f64, 0.0f64);
            let mut at = 0usize;
            let (mut rsum, mut rhi) = (0.0f64, 0usize);
            for k in 0..nxy {
                let t = th[l * nxy + k] * (ps[k] * (l as f64 + 0.5) / NL as f64 / 101325.0).powf(kap);
                let rh = q[l * nxy + k] / weather_sim::climate::thermo::qsat(t, ps[k] * (l as f64 + 0.5) / NL as f64);
                rsum += rh;
                if rh > 0.95 { rhi += 1; }
                tmin = tmin.min(t);
                if t > tmax { tmax = t; at = k; }
                qmax = qmax.max(q[l * nxy + k]);
                umax = umax.max(u[l * nxy + k].abs());
            }
            println!("  l={l:>2} T[{tmin:6.1},{tmax:6.1}]@j{} qmax={:.4} |u|max={umax:6.1} RHmean={:.2} RH>0.95:{:.0}%",
                at / nx, qmax, rsum / nxy as f64, 100.0 * rhi as f64 / nxy as f64);
        }
    };
    report(&c, 0.0);
    if std::env::var("WX_NOPHYS").is_ok() {
        c.physics_on = false;
    }
    let per_h = (3600.0 / c.dt_s()) as usize;
    let mut h = 0.0;
    let mut h_prev = c.enthalpy();
    while h < hours {
        for _ in 0..(every * per_h as f64) as usize { c.step(); }
        h += every;
        report(&c, h);
        let h_now = c.enthalpy();
        println!("  enthalpy drift = {:+.2} W/m²", (h_now - h_prev) / (every * 3600.0));
        h_prev = h_now;
        let g = c.global_stats();
        println!("  global: T2m={:.1} OLR={:.0} ASR={:.0} P={:.2}", g.t2m, g.olr, g.asr, g.precip);
        if c.diag().nan > 0 || c.diag().umax > 240.0 { println!("ABORT"); break; }
    }
}
