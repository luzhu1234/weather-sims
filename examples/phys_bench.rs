//! 物理各环节的微基准：单个格点一步物理的耗时分解。
//! 用法：phys_bench [n_cells] [n_iter]

use std::time::Instant;
use weather_sim::climate::column::{step_column, Col, Forc};
use weather_sim::climate::moist;
use weather_sim::climate::pbl;
use weather_sim::climate::radiation::{radiate, RadIn, RadParams};
use weather_sim::climate::surface::{self, Atm, Rad, Sfc};
use weather_sim::model::sigma::NL;

fn main() {
    let cells: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4608);
    let iters: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(144);
    let rp = RadParams::default();

    // 典型热带海洋廓线
    let mut t = [0.0f64; NL];
    let mut q = [0.0f64; NL];
    for l in 0..NL {
        let s = (l as f64 + 0.5) / NL as f64;
        t[l] = 300.0 - 60.0 * (1.0 - s);
        q[l] = 0.018 * s * s;
    }
    let cl = moist::clouds(&t, &q, 101325.0, 3.0);
    let mut col = Col {
        ps: 101325.0,
        t,
        q,
        u: [5.0; NL],
        v: [1.0; NL],
        sfc: Sfc { land: false, ts: 300.0, ti: 273.0, ice: 0.0, soil: 75.0, snow: 0.0, alb: 0.0, tsdeep: 300.0 },
        p_ema: 3.0,
        c_ema: 1.0,
    };
    let forc = Forc { lat: 10.0, insol: 380.0, oro: 0.0, dt: 600.0, landf: 0.0 };

    let mut bench = |name: &str, f: &mut dyn FnMut()| {
        let t0 = Instant::now();
        for _ in 0..iters * cells {
            f();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / (iters * cells) as f64;
        println!("{name:<22} {us:8.3} µs/格点步   → {:6.2} s/模式日 ({} 格)", cells as f64 * us * 144.0 / 1e6, cells);
    };

    bench("radiate (仅长波+短波)", &mut || {
        let ts = surface::rad_temp(&col.sfc);
        let alb = surface::albedo(&col.sfc, 10.0);
        let r = radiate(&rp, &RadIn {
            ps: col.ps, t: &col.t, q: &col.q, cl: &cl, ts, lat_deg: 10.0,
            insol: 380.0, alb,
        });
        std::hint::black_box(r.olr);
    });

    bench("clouds", &mut || {
        let c = moist::clouds(&col.t, &col.q, col.ps, 3.0);
        std::hint::black_box(c[0]);
    });

    bench("betts_miller", &mut || {
        let mut tt = col.t;
        let mut qq = col.q;
        let p = moist::betts_miller(&mut tt, &mut qq, col.ps, 600.0);
        std::hint::black_box((p, tt[0], qq[0]));
    });

    bench("large_scale", &mut || {
        let mut tt = col.t;
        let mut qq = col.q;
        let p = moist::large_scale(&mut tt, &mut qq, col.ps, 600.0);
        std::hint::black_box((p, tt[0], qq[0]));
    });

    bench("pbl::mix", &mut || {
        let mut tt = col.t;
        let mut qq = col.q;
        let mut uu = col.u;
        let mut vv = col.v;
        let inp = pbl::PblIn { ps: col.ps, cm: 0.05, oro: 0.0, h: 20.0, e: 1e-4 };
        let c = pbl::mix(&inp, &mut tt, &mut qq, &mut uu, &mut vv, 600.0);
        std::hint::black_box((c, tt[0]));
    });

    bench("surface ocean_step", &mut || {
        let mut s = col.sfc;
        let atm = Atm { ps: col.ps, t: col.t[NL - 1], q: col.q[NL - 1], wind: 6.0, ch: 1.2e-3, dt: 600.0 };
        let rad = Rad { sw_dn: 200.0, lw_dn: 380.0 };
        let o = surface::ocean_step(&mut s, rad, &atm, 10.0);
        std::hint::black_box((o.h, o.e, s.ts));
    });

    bench("step_column (全量)", &mut || {
        let d = step_column(&mut col, &forc, &rp);
        std::hint::black_box(d.t2m);
    });
}
