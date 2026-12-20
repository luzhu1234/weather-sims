//! 辐射平衡扫描：给定一个典型廓线，扫 tau_e / 云光学厚度，看 OLR、ASR、反照率怎么变。
//! 用来在"口径修正后"重新确定 tau_e 该取多少，而不是靠 400 天长跑试错。
//!
//! 用法：rad_check [tau_e] [cloud_tau_scale]

use weather_sim::climate::radiation::{radiate, RadIn, RadParams};
use weather_sim::model::sigma::NL;

fn profile(ts: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // 简单湿绝热线：从 ts 向上按 6.5 K/km，p 按 σ 分布
    let mut t = Vec::with_capacity(NL);
    for l in 0..NL {
        let s = (l as f64 + 0.5) / NL as f64;
        // σ=1 是地面，s=1 表示底层：高度约 (1-s)*11 km
        let z = (1.0 - s) * 11000.0;
        t.push((ts - 0.0065 * z).max(200.0));
    }
    // 湿度：地面 RH 75%，按温度递减
    let q = t
        .iter()
        .map(|&tt| 14.0 * (-(tt - ts) / 12.0).exp() * 0.001)
        .collect();
    let cl = vec![0.25; NL];
    (t, q, cl)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let tau_e_arg = a.get(1).and_then(|s| s.parse::<f64>().ok());
    let scale = a.get(2).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);

    let ts = 288.0;
    let (t, q, cl) = profile(ts);

    println!("{:<8} {:<10} {:<10} {:<10} {:<10}", "tau_e", "OLR", "ASR", "净", "反照率");
    let list: Vec<f64> = match tau_e_arg {
        Some(v) => vec![v],
        None => vec![7.2, 9.0, 11.0, 13.0, 15.0],
    };
    for tau_e in list {
        let mut p = RadParams::default();
        p.tau_e = tau_e;
        p.tau_p = tau_e * 2.6 / 11.0;
        for k in 0..3 {
            p.cloud_tau[k] *= scale;
        }
        // 全球平均入射：太阳常数/4 × (1-反照率修正)，取 340 W/m²
        let x = RadIn {
            ps: 1.0e5,
            t: &t,
            q: &q,
            cl: &cl,
            ts,
            lat_deg: 0.0,
            insol: 340.0,
            alb: 0.12,
        };
        let o = radiate(&p, &x);
        let alb_pl = 1.0 - o.sw_abs / 340.0;
        println!("{:<8.1} {:<10.1} {:<10.1} {:<10.1} {:<10.3}",
            tau_e, o.olr, o.sw_abs, o.sw_abs - o.olr, alb_pl);
    }
    println!("\n地球目标：OLR 239  ASR 240  净 0  反照率 0.30");
    println!("（ts=288 固定，故本表只回答：某 tau_e 能否给出 239 OLR）");
}
