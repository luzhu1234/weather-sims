//! 检查刚体旋转场的离散散度（应接近 0）。

use weather_sim::model::cubed::grid::{cross, dot, CubedGrid};
use weather_sim::model::sigma::{OMEGA, R_EARTH};

fn main() {
    for n in [8usize, 16, 24] {
        let g = CubedGrid::new(n);
        let nxy = g.nxy;
        let mut u = vec![[0.0f64; 3]; nxy];
        for k in 0..nxy {
            // 刚体旋转 v = Ω × r，r = R·p
            let p = g.pos[k];
            let w = [0.0, 0.0, OMEGA];
            let c = cross(w, [p[0] * R_EARTH, p[1] * R_EARTH, p[2] * R_EARTH]);
            // 投影到切面
            let d = dot(c, p);
            u[k] = [c[0] - d * p[0], c[1] - d * p[1], c[2] - d * p[2]];
        }
        let mut div = vec![0.0f64; nxy];
        g.div(&u, &mut div);
        let mean: f64 = div.iter().sum::<f64>() / nxy as f64;
        let mx = div.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        println!("N={n}: 刚体旋转散度 mean {mean:.3e}  max|div| {mx:.3e}  1/s");
    }
}
