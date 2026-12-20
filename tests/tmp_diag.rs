use weather_sim::model::{barotropic::Barotropic, DynCore};

#[test]
fn tmp_zero_noise_locate() {
    let (nx, ny) = (192usize, 96usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 5);
    c.noise_amp = 0.0;
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    let d = c.diag();
    eprintln!("init: umax={:.2}", d.umax);
    for day in 0..2 {
        for _ in 0..c.steps_per_day() as usize {
            c.step();
        }
        let (mut bk, mut bs) = (0usize, 0.0f64);
        for k in 0..nx * ny {
            let s = c.wind_u()[k] * c.wind_u()[k] + c.wind_v()[k] * c.wind_v()[k];
            if s > bs { bs = s; bk = k; }
        }
        eprintln!(
            "day {}: umax={:.2} at j={} (lat {:.1})  |u|={:.2} |v|={:.2}  zeta={:+.3e} q={:+.3e}",
            day, bs.sqrt(), bk / nx, c.lat_row(bk / nx),
            c.wind_u()[bk].abs(), c.wind_v()[bk].abs(), c.vort()[bk], c.pv()[bk]
        );
        // 各行最大 |u|
        let mut by_row = vec![0.0f64; ny];
        for j in 0..ny { for i in 0..nx { let k = j*nx+i; by_row[j] = by_row[j].max(c.wind_u()[k].abs()); } }
        let top: Vec<String> = (0..ny).filter(|&j| by_row[j] > 100.0).map(|j| format!("j{}:{:.0}", j, by_row[j])).collect();
        eprintln!("rows with |u|>100: {}", if top.is_empty() { "none".into() } else { top.join(" ") });
    }
}
