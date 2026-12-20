//! 湿物理：层云诊断、Betts-Miller 对流调整（Frierson 2007）、大尺度凝结与雨滴再蒸发。

use super::radiation::cloud_class;
use super::thermo::*;
use crate::model::sigma::NL;

pub const KAPPA: f64 = RD / CP;
const TAU_BM: f64 = 7200.0;

fn env_f(name: &str, d: f64) -> f64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

/// 调参旋钮（环境变量覆盖，仅用于参数扫描；默认值即当前采用值）。
fn rh_bm() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_f("WX_RHBM", 0.7))
}
fn crh_shift() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_f("WX_CRH", 0.0))
}

/// 对流调整的“软触发”开关：`WX_BMSMOOTH=1` 开启（默认关，保持基线）。
///
/// 动因：`WX_PHYSDIAG` 实测 t_conv 的邻格差 rms 达 2.4e-2 K，与 PBL 同量级，
/// 是网格尺度噪声的两大注入源之一。旧版 Betts-Miller 的触发是硬 0/1：
/// 浮力 `tp[l] - t[l] > 0` 的连续层 `top..NL` 整层按同一个 f 弛豫，相邻格
/// 的 `top` 差一层、或 CAPE 从 1e-3 K 到 5 K，调整量跳变。这里改成按每层
/// 浮力 `b` 的 smoothstep 权重加权（b 越大权重越大），权重同时进入焓与干
/// 亏损的求和，`shift` 仍保证整柱焓严格守恒（ Σ[f·w·(CPΔT+LVΔq)] = 0 ）。
fn bm_smooth() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WX_BMSMOOTH").map(|v| v == "1").unwrap_or(false))
}

/// 软触发权重过渡的浮力尺度（K）：|b| < B0 时权重按 smoothstep 从 0 升到 1。
fn bm_b0() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_f("WX_BMB0", 1.0).max(1e-3))
}

#[inline]
pub fn sig_c(l: usize) -> f64 {
    (l as f64 + 0.5) / NL as f64
}

/// 层云量 0–1：Slingo 式相对湿度诊断（临界 RH 随高度降低）+ 对流云砧。
pub fn clouds(t: &[f64; NL], q: &[f64; NL], ps: f64, conv_mm_day: f64) -> [f64; NL] {
    let mut cl = [0.0; NL];
    // 对流云砧只出现在中高层（σ>0.5 即模式的下半部索引小；注意 σ 小=高层）。
    // ⚠ 实测踩坑：旧版对**所有层**都加 conv 云量，低层也被强行铺 0.15–0.5 的云，
    //   总云量因此长期卡在 76–79%（地球约 67%）。真实深对流只在中高层出砧，
    //   低层是零散积云（面积小、光学薄），不该按砧的量级给。
    let cc = if conv_mm_day > 0.1 { (0.15 * (1.0 + conv_mm_day).ln()).min(0.45) } else { 0.0 };
    for l in 0..NL {
        let s = sig_c(l);
        let rh = q[l] / qsat(t[l], ps * s);
        // 临界 RH：低层 0.97（行星边界层被 PBL 混合后普遍接近饱和，门槛低于 0.97
        // 会让整片海洋都铺上层云，总云量升到 71–78%，远高于地球 67%）、
        // 中层 0.85、高层 0.72（高层水汽少，少量抬升即成云）。
        let crit = (if s > 0.7 { 0.97 } else if s > 0.4 { 0.85 } else { 0.72 } + crh_shift()).min(0.995);
        let strat = ((rh - crit) / (1.0 - crit)).clamp(0.0, 1.0).powi(2);
        // 砧：σ<0.6（中高层）才有，且随高度增强（顶最强）。
        let conv = if s < 0.6 { cc * (1.0 - s / 0.6).powf(0.7) } else { 0.0 };
        cl[l] = strat.max(conv).min(0.95);
    }
    cl
}

/// [低, 中, 高, 总] 云覆盖。组内最大重叠，组间随机重叠。
pub fn cover(cl: &[f64; NL]) -> [f64; 4] {
    let mut c = [0.0f64; 3];
    for l in 0..NL {
        let k = cloud_class(l);
        c[k] = c[k].max(cl[l]);
    }
    [c[0], c[1], c[2], 1.0 - (1.0 - c[0]) * (1.0 - c[1]) * (1.0 - c[2])]
}

/// 最低层气块沿干绝热、饱和后沿湿绝热上升的温度廓线。
fn parcel(t0: f64, q0: f64, ps: f64) -> [f64; NL] {
    let mut tp = [0.0; NL];
    tp[NL - 1] = t0;
    let mut t = t0;
    let mut sat = q0 >= qsat(t0, ps * sig_c(NL - 1));
    for l in (0..NL - 1).rev() {
        let (p1, p0) = (ps * sig_c(l + 1), ps * sig_c(l));
        if sat {
            // dT/dp = (R T + L rs) / (p (cp + L² rs ε / (R T²)))
            let f = |t: f64, p: f64| {
                let (rs, lv) = (qsat(t, p), latent(t));
                (RD * t + lv * rs) / (CP + lv * lv * rs * 0.622 / (RD * t * t)) / p
            };
            let k1 = f(t, p1);
            let k2 = f(t + 0.5 * (p0 - p1) * k1, 0.5 * (p0 + p1));
            t += (p0 - p1) * k2;
        } else {
            t *= (p0 / p1).powf(KAPPA);
            sat = q0 >= qsat(t, p0);
        }
        tp[l] = t;
    }
    tp
}

/// Betts-Miller 对流调整：有 CAPE 时把温度/比湿弛豫到湿绝热参考廓线，
/// 参考廓线整体平移使柱焓守恒。原地修改，返回对流降水 kg/m²/s。
pub fn betts_miller(t: &mut [f64; NL], q: &mut [f64; NL], ps: f64, dt: f64) -> f64 {
    let tp = parcel(t[NL - 1], q[NL - 1], ps);
    let (mut top, mut started) = (NL, false);
    for l in (0..NL - 1).rev() {
        let b = tp[l] - t[l];
        if b > 0.0 {
            started = true;
            top = l;
        } else if started {
            break;
        }
    }
    if top == NL {
        return 0.0;
    }
    let (mut enth, mut dry, mut wsum) = (0.0, 0.0, 0.0);
    let mut qref = [0.0; NL];
    for l in top..NL {
        qref[l] = rh_bm() * qsat(tp[l], ps * sig_c(l));
        let w = if bm_smooth() {
            let b = tp[l] - t[l];
            let x = (b / bm_b0()).clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        } else {
            1.0
        };
        enth += w * (CP * (tp[l] - t[l]) + LV * (qref[l] - q[l]));
        dry += w * (q[l] - qref[l]);
        wsum += w;
    }
    let m = ps / (G * NL as f64);
    let f = 1.0 - (-dt / TAU_BM).exp();
    if dry <= 0.0 || wsum <= 0.0 {
        return 0.0;
    }
    // ⚠ 平滑版权重加权后，`shift` 的分母必须是 Σw 而不是 (NL−top)，否则
    //   加权焓不严格守恒（测试会抓）。
    let shift = -enth / (CP * wsum);
    for l in top..NL {
        let w = if bm_smooth() {
            let b = tp[l] - t[l];
            let x = (b / bm_b0()).clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        } else {
            1.0
        };
        t[l] += f * w * (tp[l] + shift - t[l]);
        q[l] += f * w * (qref[l] - q[l]);
    }
    f * dry * m / dt
}

/// 大尺度凝结：过饱和层做饱和调整（两次牛顿迭代，潜热加热），凝结水下落时
/// 在欠饱和层按亏缺比例再蒸发（每步最多蒸发通量的 25%）。返回地表降水 kg/m²/s。
pub fn large_scale(t: &mut [f64; NL], q: &mut [f64; NL], ps: f64, dt: f64) -> f64 {
    let m = ps / (G * NL as f64);
    let mut flux = 0.0; // 下落降水通量 kg/m²/s
    for l in 0..NL {
        let p = ps * sig_c(l);
        for _ in 0..4 {
            let qs = qsat(t[l], p);
            if q[l] <= qs {
                break;
            }
            let lv = latent(t[l]);
            let dq = (q[l] - qs) / (1.0 + lv / CP * dqsat_dt(t[l], p));
            q[l] -= dq;
            t[l] += lv / CP * dq;
            flux += dq * m / dt;
        }
        if flux > 0.0 {
            let qs = qsat(t[l], p);
            if q[l] < qs {
                let ev = (0.25 * flux * dt / m).min(0.5 * (qs - q[l]));
                q[l] += ev;
                t[l] -= latent(t[l]) / CP * ev;
                flux -= ev * m / dt;
            }
        }
    }
    flux.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moist_unstable() -> ([f64; NL], [f64; NL]) {
        let mut t = [0.0; NL];
        let mut q = [0.0; NL];
        // 环境取地表干绝热线：干抬升中性，饱和后沿湿绝热变暖，必有 CAPE
        for l in 0..NL {
            t[l] = 303.0 * sig_c(l).powf(KAPPA);
            q[l] = 0.9 * qsat(t[l], 1.0e5 * sig_c(l)) * if sig_c(l) > 0.4 { 1.0 } else { 0.3 };
        }
        (t, q)
    }

    /// 热带式探空：环境比抬升气块（湿绝热线）冷 0–2 K，相对湿度 85%，必有 CAPE。
    fn tropical_column() -> ([f64; NL], [f64; NL]) {
        let (t0, q0, ps) = (300.0, 0.019, 1.0e5);
        let tp = parcel(t0, q0, ps);
        let mut t = [0.0; NL];
        let mut q = [0.0; NL];
        for l in 0..NL {
            t[l] = tp[l] - 2.0 * (1.0 - sig_c(l) / sig_c(NL - 1));
            q[l] = 0.85 * qsat(t[l], ps * sig_c(l));
        }
        q[NL - 1] = q0;
        (t, q)
    }

    #[test]
    fn convection_conserves_enthalpy_and_rains() {
        let (mut t, mut q) = tropical_column();
        let h0: f64 = (0..NL).map(|l| CP * t[l] + LV * q[l]).sum();
        let p = betts_miller(&mut t, &mut q, 1.0e5, 600.0);
        let h1: f64 = (0..NL).map(|l| CP * t[l] + LV * q[l]).sum();
        assert!(p > 0.0, "不稳定柱应降水");
        assert!((h1 - h0).abs() / h0.abs() < 1e-9, "焓不守恒 {h0} {h1}");
        assert!(q.iter().all(|&x| x >= 0.0));
    }

    #[test]
    fn stable_dry_column_does_nothing() {
        let mut t = [0.0; NL];
        for l in 0..NL {
            t[l] = 215.0 + 75.0 * sig_c(l);
        }
        let mut q = [1e-4; NL];
        assert_eq!(betts_miller(&mut t, &mut q, 1.0e5, 600.0), 0.0);
        assert_eq!(large_scale(&mut t, &mut q, 1.0e5, 600.0), 0.0);
    }

    #[test]
    fn condensation_removes_supersaturation() {
        let (mut t, mut q) = moist_unstable();
        let p = 1.0e5 * sig_c(NL / 2);
        q[NL / 2] = 1.5 * qsat(t[NL / 2], p);
        let w0: f64 = q.iter().sum();
        let r = large_scale(&mut t, &mut q, 1.0e5, 600.0);
        assert!(r > 0.0 && q.iter().sum::<f64>() < w0);
        assert!(q[NL / 2] <= 1.01 * qsat(t[NL / 2], p), "{} {}", q[NL / 2], qsat(t[NL / 2], p));
    }

    #[test]
    fn cloud_cover_ordering() {
        let t = [270.0; NL];
        let dry = [1e-5; NL];
        let wet = [0.98; NL].map(|r| r * qsat(270.0, 5.0e4));
        let c0 = cover(&clouds(&t, &dry, 1.0e5, 0.0));
        let c1 = cover(&clouds(&t, &wet, 1.0e5, 0.0));
        assert!(c0[3] < 0.01 && c1[3] > c0[3]);
    }
}
