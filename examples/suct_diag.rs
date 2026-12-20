//! 检查 Ekman 抽吸速度的量级与分布。

use weather_sim::climate::{gyre, ocean};
use weather_sim::model::cubed::grid::CubedGrid;

fn main() {
    for n in [24usize, 48] {
        let g = CubedGrid::new(n);
        let nxy = g.nxy;
        let mut ue = vec![0.0f64; nxy];
        for k in 0..nxy {
            let la = g.lat[k].abs();
            ue[k] = -6.0 * (-((la - 15.0) / 12.0).powi(2)).exp()
                + 10.0 * (-((la - 45.0) / 12.0).powi(2)).exp();
        }
        let vn = vec![0.0f64; nxy];
        let tau = gyre::stress_vec(&g, &ue, &vn);
        let curl = gyre::curl_stress(&g, &tau);
        let cor: Vec<f64> = (0..nxy).map(|k| g.cor[k]).collect();
        let ocean = vec![true; nxy];
        let w = ocean::ekman_pumping(&curl, &cor, &ocean);
        let area: Vec<f64> = (0..nxy).map(|k| g.area[k]).collect();
        let (mut wmax, mut up, mut dn) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..nxy {
            wmax = wmax.max(w[k].abs());
            let q = w[k] * area[k];
            if q > 0.0 { up += q; } else { dn += q; }
        }
        println!("N={n}: |w| max {:.2e} m/s   上翻 {:.1} Sv   下沉 {:.1} Sv   净 {:.1} Sv",
            wmax, up / 1e6, dn / 1e6, (up + dn) / 1e6);
    }
}
