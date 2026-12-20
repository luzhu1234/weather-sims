//! 直接量立方球 `ps` 上的**格点尺度（2Δx）能量**，判定动力学是否真的治好了。
//!
//! 为什么需要这个而不是看等压线段数：等压线是诊断 + 绘图链路的结果，
//! 它变干净可能是插值限幅或碎环过滤的功劳。**唯一可信的判据是在模式网格上
//! 直接量高频含量。**
//!
//! ## 判据的定义（以及为什么不用 (i+j) 奇偶投影）
//!
//! 第一版按"格心经纬折回面内整数坐标、取 (i+j) 奇偶"来投影棋盘模，结果给出
//! `99583 Pa ≈ 平均气压` —— 这是**错的**，而且错得很有教育意义：立方球各面的
//! 面内 `(i,j)` 与经纬不是简单线性对应（面板有旋转、跨面还有 90°/180° 切换），
//! 所以按经纬算出的奇偶模式与网格真实邻接完全对不上，投影毫无抵消，返回的就是
//! 均值本身。
//!
//! 这里改用 `smooth_field` 的一步残差，它**不依赖任何 (i,j) 假设**：
//!
//! ```text
//! hf = f − smooth_field(f, 1)        // w = 1/8 的棱通量平滑
//! ````
//!
//! `smooth_field` 的 2Δx 增益恰好是 `1 − 4w = 1/2`，所以棋盘模在残差里留一半，
//! 其它尺度几乎不动。于是 `2·rms(hf)` 就是棋盘模振幅的估计（Pa），
//! 且随平滑次数单调 —— 作为 A/B 指标足够。
//!
//! 用法：
//!   cargo run --release --example ps_noise                      # 新算子
//!   WX_COMPACT_LAPLACE=0 cargo run --release --example ps_noise # 旧宽模板
//!
//! 输出 `target/ps_noise.txt`。

use std::io::Write;

use weather_sim::climate::thermo::Orbit;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

const NX: usize = 192;
const NY: usize = 96;

/// 面积加权 RMS（用于把高频残差归一化）。
fn rms_area(f: &[f64], area: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for k in 0..f.len() {
        num += area[k] * f[k] * f[k];
        den += area[k];
    }
    (num / den.max(1e-300)).sqrt()
}

/// 面积加权标准差（总扰动强度）。
fn std_area(f: &[f64], area: &[f64]) -> f64 {
    let (mut s, mut w) = (0.0, 0.0);
    for k in 0..f.len() {
        s += area[k] * f[k];
        w += area[k];
    }
    let m = s / w.max(1e-300);
    let g: Vec<f64> = f.iter().map(|&v| v - m).collect();
    rms_area(&g, area)
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "target/ps_noise.txt".into());
    let mut out = std::fs::File::create(&out_path).expect("建文件失败");
    let compact = std::env::var("WX_COMPACT_LAPLACE").map(|v| v != "0").unwrap_or(true);
    let label = if compact { "紧模板 ∇⁴" } else { "旧宽模板 ∇⁴" };
    writeln!(out, "ps 的格点尺度高频能量（{label}）").ok();
    writeln!(out, "  2Δx 振幅 = 2·rms(ps − smooth_field(ps,1))，单位 Pa").ok();

    let mut terr = Terrain::new(768, 384, NX, NY);
    terr.generate(20240601);
    let mut c = Climate::new(48, NX, NY, 80.0, 7);
    c.reset(&terr.mean);
    c.set_surface_stats(&terr.land_frac, &terr.std);
    c.set_year_len(Orbit::default().year_len);

    let mut last = 0.0f64;
    while c.diag().time_days < 10.0 {
        c.advance();
        let d = c.diag().time_days;
        if d - last >= 1.0 - 1e-9 {
            last = d;
            let ps = c.core().ps_cube().to_vec();
            let hf = c.core().smooth_field(&ps, 1);
            let resid: Vec<f64> = ps.iter().zip(hf.iter()).map(|(&a, &b)| a - b).collect();
            let amp2dx = 2.0 * rms_area(&resid, &c.core().grid().area);
            let sd = std_area(&ps, &c.core().grid().area);
            // 气旋强度：ps 的 0.1% / 99.9% 分位（避开单格尖刺，取真实低压/高压中心）。
            // 用来判定"二阶扩散是否把天气系统削浅了"——这是与降噪相反的代价。
            let mut sorted = ps.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = sorted.len();
            let lo = sorted[n / 1000];
            let hi = sorted[n - 1 - n / 1000];
            writeln!(
                out,
                "day {d:5.1}  2Δx 振幅 {amp2dx:8.3} Pa  总标准差 {sd:8.3} Pa  占比 {:6.2}%  极值 [{lo:.0}, {hi:.0}] Pa 跨度 {:.0}",
                amp2dx / sd.max(1e-300) * 100.0,
                hi - lo
            )
            .ok();
            out.flush().ok();
        }
    }
    println!("done → {out_path}");
}
