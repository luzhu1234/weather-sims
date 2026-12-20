//! 诊断表层流场量级与 SST 输送。

use weather_sim::climate::gyre;
use weather_sim::model::cubed::grid::{dot, CubedGrid};
use weather_sim::model::sigma::R_EARTH;

fn main() {
    let g = CubedGrid::new(24);
    let n = g.nxy;
    // 典型风场：信风(-6) + 西风(+10)
    let mut ue = vec![0.0f64; n];
    for k in 0..n {
        let la = g.lat[k].abs();
        ue[k] = -6.0 * (-((la - 15.0) / 12.0).powi(2)).exp() + 10.0 * (-((la - 45.0) / 12.0).powi(2)).exp();
    }
    let vn = vec![0.0f64; n];
    let raw = gyre::surface_velocity(&g, &ue, &vn, 120);
    let mut mx = 0.0f64;
    let mut sum = 0.0;
    for k in 0..n {
        let v = dot(raw[k], raw[k]).sqrt();
        mx = mx.max(v);
        sum += v;
    }
    println!("raw 表层流速: max {mx:.2} m/s  mean {:.3} m/s", sum / n as f64);

    let (proj, worst) = gyre::project_div_free(&g, &raw, 120);
    let mut mx2 = 0.0f64; let mut sum2 = 0.0;
    for k in 0..n { let v = dot(proj[k], proj[k]).sqrt(); mx2 = mx2.max(v); sum2 += v; }
    println!("投影后:     max {mx2:.2} m/s  mean {:.3} m/s  散度残差 {worst:.2e}", sum2 / n as f64);

    // 检查 Sverdrup 项单独
    let tau = gyre::stress_vec(&g, &ue, &vn);
    let curl = gyre::curl_stress(&g, &tau);
    let mut cm = 0.0f64;
    for k in 0..n { cm = cm.max(curl[k].abs()); }
    println!("风应力旋度: max {cm:.2e} N/m³");
    // 对应的 Sverdrup 输送
    let mut vsv = 0.0f64;
    for k in 0..n {
        let beta = 2.0 * weather_sim::model::sigma::OMEGA * g.lat[k].to_radians().cos() / R_EARTH;
        if beta.abs() > 1e-13 {
            vsv = vsv.max((curl[k] / (1025.0 * beta)).abs());
        }
    }
    println!("Sverdrup 输送: max {vsv:.2} m²/s  → 除以 25 m = {:.2} m/s", vsv / 25.0);
}
