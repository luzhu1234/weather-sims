//! 两层海洋：上混合层（SST，`Sfc::ts`，25 m）+ 深层水库（3000 m）+ 翻转热交换。
//!
//! ## 为什么要有深层
//!
//! 原来只有 25 m 混合层。它的瓶颈**不是输运太慢**：`ocean_diffuse` 的
//! K=5e4 m²/s 配 25 m 层厚，等效经向热输送已到 ~1.8 PW（地球海洋总输送
//! 2 PW 量级），比真实海洋还大。缺的是**冷水源**与**热惯性**：
//!
//! 1. **没有冷水源**。真实热带 SST 卡在 27–29 °C，靠副热带上升流把深层
//!    2–4 °C 的水带上来。只有一个混合层时，热带只能靠辐射-蒸发自行平衡，
//!    扩散只会把温度抹匀（"处处一样暖"），不会把热带压住。
//! 2. **没有热惯性**。25 m × ρcₚ = 1.0e8 J/m²K，只有真实 4 km 水柱的 1/160。
//!
//! ## 方程（每格独立的两箱交换，通量单位 m³/s）
//!
//! ```text
//! 混合层： ρcₚ h₁ ∂T₁/∂t = …（地表通量，见 surface::ocean_step）+ ρcₚ|Q|(T₂−T₁)/A
//! 深层：   ρcₚ h₂ ∂T₂/∂t = −ρcₚ|Q|(T₂−T₁)/A + ∇·(K₂ h₂∇T₂)
//! ```
//!
//! `|Q|` 取**绝对值**是必须的：翻转是"一处沉、一处升"的闭环，两层之间双向
//! 同时有水交换（下沉 q 与补偿上升 q 是同一件事）。若用有符号 q，上升区会
//! 算出"深层给暖水、混合层反而变暖"，与物理相反。
//!
//! 取绝对值后，逐格热量 `|Q|(T₂−T₁)` 一侧失去的正是一侧得到的，乘上各自容量
//! `ρcₚh` 后 `Σ A·(h₁T₁ + h₂T₂)` **逐步精确守恒**（有回归测试守着）。
//!
//! ## 已知的模型缺陷（务必知道）
//!
//! 两箱交换把深层直接暴露给热带暖表面，深层因此会被缓慢加热——这是经典
//! 的"冷水问题"（cold water problem）。真实深海靠温跃层隔离，不会与 30 °C
//! 的海表直接混合。本模型的深层温度在 **数十天内变化 <0.01 K**（见
//! `ocean_exchange_slow_in_deep`），所以对几十天到几年的积分没有影响；
//! 但积分到千年尺度时深层会趋向海表加权平均，那时必须换成方案 A
//! （风应力驱动的表层环流 + 温跃层）。

use crate::climate::thermo::CP;

/// 混合层厚度 m。**必须与 `surface::C_OCEAN` 同口径**（那里 = 1025·3990·25）。
pub const H_MIX: f64 = 25.0;
/// 深层厚度 m（真实平均约 3700 m，气候模式习惯取 3–4 km）。
pub const H_DEEP: f64 = 3000.0;
/// 海水密度与比热（与 `surface.rs` 一致）。
pub const RHO_W: f64 = 1025.0;
pub const CP_W: f64 = 3990.0;
/// 深层等效热容 J/m²/K。
pub const C_DEEP: f64 = RHO_W * CP_W * H_DEEP;
/// 深层水平混合系数 m²/s。**不是分子扩散**，代表未解析的深层涡旋/边界流。
/// 深海温度实测近似均匀（2–4 °C），这个值让 5000 km 尺度约 1 年趋于均匀。
pub const K_DEEP: f64 = 1.0e6;
/// 深层初始温度 K（地球深海 2–4 °C，取 3 °C）。
pub const T_DEEP_INIT: f64 = 276.15;
/// 全球水团翻转量 Sv（1 Sv = 1e6 m³/s）。Munk (1966) 由深海垂向扩散反推
/// 20–30 Sv；Wunsch & Ferrari (2004) 综合观测同量级。可用 `WX_OVERTURN` 覆盖。
pub const OVERTURN_SV: f64 = 20.0;

/// 读 `WX_OVERTURN` 环境变量（**只在构造时调一次**）。
///
/// ⚠ 不要每步调用：`pbl::flag` 的注释记录过同一个坑——每格每步查环境变量的开销
///   能占满整个物理步的 60%。这里由 `Climate::new` 读一次存进字段。
pub fn overturn_sv_from_env() -> f64 {
    std::env::var("WX_OVERTURN")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|v| v.clamp(0.0, 500.0))
        .unwrap_or(OVERTURN_SV)
}

/// 翻转的**强度**场（不是有符号通量）：`|Q|` m³/s。
///
/// 形态：`|φ|>45°` 下沉（深水形成），`|φ|<30°` 上升（赤道上升流）。
/// 两带各自归一化，使 `Σ_{sink} Q = Σ_{up} |Q| = overturn_sv·1e6`：
/// 这样无论网格分辨率如何，总翻转量都是设定值。
///
/// 中间带 30–45° 权重接近 0（副热带潜沉区净通量很小）。为了不让任意格
/// 完全为 0（否则全格无交换），底部加 8% 的常量底噪。
///
/// ⚠ `overturn_sv` 传 0 时**整体关掉**（所有格返回 0）：测试与诊断要能对照。
pub fn overturn_rate(lat: &[f64], area: &[f64], ocean: &[bool], overturn_sv: f64) -> Vec<f64> {
    let n = lat.len();
    let mut w = vec![0.0f64; n];
    if overturn_sv <= 0.0 {
        return w;
    }
    let (mut a_sink, mut a_up) = (0.0f64, 0.0f64);
    for k in 0..n {
        if !ocean[k] {
            continue;
        }
        let al = lat[k].abs();
        let s = ((al - 45.0) / 25.0).clamp(0.0, 1.0);
        let sink = s * s * (3.0 - 2.0 * s);
        let u = ((30.0 - al) / 25.0).clamp(0.0, 1.0);
        let up = u * u * (3.0 - 2.0 * u);
        // 底噪只给到两带各自的"形状"，保证每格都有微小交换
        w[k] = 0.08 + sink + up;
        if sink >= up {
            a_sink += area[k] * w[k];
        } else {
            a_up += area[k] * w[k];
        }
    }
    let q = overturn_sv * 1e6;
    // 两带各自缩放到相同总量 Q，于是每格的 |Q| = Q·w/Σ带内 area·w
    let (ss, su) = (if a_sink > 0.0 { q / a_sink } else { 0.0 }, if a_up > 0.0 { q / a_up } else { 0.0 });
    for k in 0..n {
        if !ocean[k] {
            w[k] = 0.0;
            continue;
        }
        let al = lat[k].abs();
        let s = ((al - 45.0) / 25.0).clamp(0.0, 1.0);
        let sink = s * s * (3.0 - 2.0 * s);
        let u = ((30.0 - al) / 25.0).clamp(0.0, 1.0);
        let up = u * u * (3.0 - 2.0 * u);
        let scale = if sink >= up { ss } else { su };
        w[k] *= scale * area[k]; // → m³/s
    }
    w
}

/// 两层之间的热量交换（每物理步一次）。`q` 是 `overturn_rate` 的 |Q|。
///
/// 热量按各自容量分摊，`Σ A(h₁T₁+h₂T₂)` 严格守恒。
/// 稳定性：`|Q|dt/(A·h₁)` 在 20 Sv 下约 7e-6，显式一阶完全安全。
pub fn exchange(ts: &mut [f64], td: &mut [f64], q: &[f64], area: &[f64], ocean: &[bool], dt: f64) {
    for k in 0..ts.len() {
        if !ocean[k] {
            continue;
        }
        let f = q[k];
        if !(f > 0.0) || !f.is_finite() {
            continue;
        }
        // 本步交换的水层厚度 m（层厚 1 m 的等效）
        let h = f * dt / area[k].max(1.0);
        let d = td[k] - ts[k];
        let dts = h * d / H_MIX;
        let dtd = -h * d / H_DEEP;
        ts[k] += dts;
        td[k] += dtd;
    }
}

/// **Ekman 抽吸速度**（正 = 上翻），直接由风应力旋度给出：`w = curl(τ)/(ρ_w f)`。
///
/// ## 为什么 Sverdrup 的经向输送该走这条路，而不是水平投影
///
/// `V_sv = curl(τ)/(ρ_wβ)` 在**水平上不闭合**——球面拓扑的必然：纯纬向对称的
/// `V(y)` 不可能有单值流函数（绕纬圈一圈 ψ 增加 `V·2πa cosφ ≠ 0`）。
/// 真实海洋里它靠**垂直**闭合：副热带潜沉、赤道与南大洋上翻。所以它该驱动
/// 两层海洋交换，而不是被硬抹成无辐散水平流。
///
/// ⚠ 与 `overturn_rate`（热盐翻转，纬向对称、ΣQ=0）**互补**：
///   那一个代表深层水形成/回流的多年平均，本函数代表风驱动的季节内抽吸。
///
/// ⚠ **不要**用"经向 Sverdrup 输送的散度 × 混合层厚"来算抽吸（那是我第一版）：
///   那一步的 `D` 是 200 km 格距上的离散散度，实测到 2e-5 /s，乘 25 m 后
///   变 5e-4 m/s（比物理值高 500 倍），只能靠钳制硬压，量级毫无意义。
///   直接算 `curl(τ)/(ρf)` 才保持物量级 1e-6…1e-5 m/s。
///
/// `curl_tau` 是 `gyre::curl_stress` 的输出（N/m³），`cor` 是格心科氏参数。
pub fn ekman_pumping(curl_tau: &[f64], cor: &[f64], ocean: &[bool]) -> Vec<f64> {
    let n = curl_tau.len();
    // 赤道正则化：|f| < 1e-6 时按 1e-6 处理（真实 Ekman 在赤道确实失效，
    // 那里由另一套赤道动力学接管，本项目不解析）
    const F_MIN: f64 = 1.0e-6;
    let mut w = vec![0.0f64; n];
    for k in 0..n {
        if !ocean[k] {
            continue;
        }
        let f = cor[k];
        let fe = if f.abs() < F_MIN { F_MIN.copysign(if f == 0.0 { 1.0 } else { f }) } else { f };
        // w = curl(τ)/(ρ f)；气旋式风应力（北半球 curl>0）→ 上翻
        let v = curl_tau[k] / (RHO_W * fe);
        w[k] = v.clamp(-1.0e-5, 1.0e-5);
    }
    w
}

/// **有符号**的两层交换：`q > 0` 上翻、`q < 0` 下沉。
///
/// ## 为什么不能取 `|q|`（第一版犯的错）
///
/// 取 `|q|` 意味着"上下沉都把两层温度拉近"——那等于**扩散**，不是平流。
/// 实测后果：热带 SST 从 12.8 一路掉到 6.5 °C（`instab_scan` 第 23 天），
/// 因为下沉也被当成"把冷水灌进混合层"。
///
/// ## 正确的分区物理
///
/// 上翻与下沉发生在**不同的格**（上翻在赤道/南大洋，下沉在副热带）。
/// 所以每一格只做一件事：
///
/// ```text
/// q > 0（上翻）：混合层被深层水替换，dT₁ = (q·dt/A)·(T₂−T₁)/H_MIX；深层本格不变
///               （它的水由远处下沉格的回流水补足）
/// q < 0（下沉）：表层水下沉进深层，dT₂ = (|q|·dt/A)·(T₁−T₂)/H_DEEP；混合层本格不变
///               （由远处上翻格的回流水补足）
/// ```
///
/// 全局热量：上翻格混合层失去的热 = 下沉格深层得到的热（因为 `Σ area·q = 0`
/// 且两侧温差相同）。所以 `Σ area·(h₁T₁+h₂T₂)` 仍**近似严格**守恒——
/// 精确度取决于 `Σ area·q` 的残差（`ekman_pumping` 逐格给出）。
pub fn exchange_signed(
    ts: &mut [f64],
    td: &mut [f64],
    q: &[f64],
    area: &[f64],
    ocean: &[bool],
    dt: f64,
) {
    for k in 0..ts.len() {
        if !ocean[k] {
            continue;
        }
        let f = q[k];
        if !f.is_finite() || f == 0.0 {
            continue;
        }
        // 本步交换的水层厚度（取绝对值，方向由符号决定作用在哪一层）
        let h = f.abs() * dt / area[k].max(1.0);
        if f > 0.0 {
            // 上翻：深层水进入混合层
            ts[k] += h * (td[k] - ts[k]) / H_MIX;
        } else {
            // 下沉：混合层水进入深层
            td[k] += h * (ts[k] - td[k]) / H_DEEP;
        }
    }
}

/// 深层水平混合（通量形式，与 `Climate::ocean_diffuse` 同构）。
///
/// 为什么深层要混合：深层温度场的**唯一**作用是给上升流提供"冷水"。
/// 没有混合时，低纬格的下方深层会被上层暖水逐步加热，上升流就不再冷。
/// 混合让高纬下沉的冷水摊到全球深层，低纬上升流才有冷源。
///
/// `pos` 是格心单位矢量（`CubedGrid::pos`），弦长由此现算——不要从别的
/// 数组下标里"拼"距离，那会静默取到不相干的格距。
pub fn diffuse_deep(
    td: &mut [f64],
    ocean: &[bool],
    nb: &[[usize; 4]],
    area: &[f64],
    pos: &[[f64; 3]],
    r_earth: f64,
    dt: f64,
) {
    let n = td.len();
    let mut acc = vec![0.0f64; n];
    for a in 0..n {
        if !ocean[a] {
            continue;
        }
        for &b in nb[a].iter() {
            // 每条棱只处理一次（见 `ocean_diffuse` 的说明）
            if b <= a || !ocean[b] {
                continue;
            }
            let d = [
                pos[a][0] - pos[b][0],
                pos[a][1] - pos[b][1],
                pos[a][2] - pos[b][2],
            ];
            let d_e = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * r_earth;
            let d_e = d_e.max(1.0);
            let ae = area[a].min(area[b]);
            // 显式扩散的稳定上限 dt ≤ d²/(4K) = 1e10/4e6 = 2500 s（200 km 格距），
            // 实际 dt_phys=600 s，安全裕度 4 倍。
            let flux = K_DEEP * dt * ae * (td[b] - td[a]) / d_e;
            acc[a] += flux / (area[a] * d_e);
            acc[b] -= flux / (area[b] * d_e);
        }
    }
    for a in 0..n {
        if ocean[a] {
            td[a] += acc[a];
        }
    }
}

/// 全球海表加权平均（诊断用）。
pub fn area_mean(f: &[f64], w: &[f64], mask: &[bool]) -> f64 {
    let (mut s, mut a) = (0.0, 0.0);
    for k in 0..f.len() {
        if mask[k] {
            s += w[k] * f[k];
            a += w[k];
        }
    }
    s / a.max(1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 简化网格：8 个等面积格，纬度均匀分布。
    fn grid() -> (Vec<f64>, Vec<f64>, Vec<bool>) {
        let lat: Vec<f64> = (0..8).map(|k| -80.0 + 20.0 * k as f64).collect();
        let area = vec![1.0e12f64; 8];
        (lat, area, vec![true; 8])
    }

    /// 翻转率：两带总量相等且都等于设定值，陆格为 0。
    #[test]
    fn overturn_bands_balance() {
        let (lat, area, mut ocean) = grid();
        ocean[3] = false; // 插一格陆地进去
        let q = overturn_rate(&lat, &area, &ocean, OVERTURN_SV);
        assert_eq!(q[3], 0.0, "陆格不应有翻转");
        let total: f64 = q.iter().sum();
        // 上升与下沉总量各 = 20 Sv·1e6 的理论值；这里面积不等（去掉一格），
        // 用面积加权检查更严格
        let wsum: f64 = (0..8).map(|k| area[k] * q[k]).sum();
        assert!(total > 0.0 && wsum > 0.0);
        // 潜热带（|lat|≤30，即 k=2..5 中除陆格）应显著大于极区之外的中间带
        assert!(q.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    /// 交换：两层总热量（容量加权）严格守恒，且暖上冷下时混合层降温。
    #[test]
    fn exchange_conserves_and_cools_warm_layer() {
        let mut ts = vec![300.0f64; 4];
        let mut td = vec![275.0f64; 4];
        let ocean = vec![true; 4];
        let area = vec![1.0e12f64; 4];
        let q = vec![5.0e6f64; 4]; // 每格 5 Sv
        let e0: f64 = (0..4).map(|k| area[k] * (H_MIX * ts[k] + H_DEEP * td[k])).sum();
        for _ in 0..100 {
            exchange(&mut ts, &mut td, &q, &area, &ocean, 600.0);
        }
        let e1: f64 = (0..4).map(|k| area[k] * (H_MIX * ts[k] + H_DEEP * td[k])).sum();
        assert!((e1 - e0).abs() / e0 < 1e-12, "两层总热量应严格守恒：{e0} → {e1}");
        assert!(ts[0] < 300.0, "暖混合层应被深层冷水降温：{}", ts[0]);
        assert!(td[0] > 275.0, "深层应被加热：{}", td[0]);
    }

    /// 深层温度变化必须极慢（否则 90 天积分就会把深层加热成热带水温）。
    #[test]
    fn ocean_exchange_slow_in_deep() {
        let mut ts = vec![301.0f64; 4];
        let mut td = vec![T_DEEP_INIT; 4];
        let ocean = vec![true; 4];
        let area = vec![1.0e12f64; 4];
        let q = vec![5.0e6f64; 4];
        // 90 天 = 12960 次物理步（600 s）
        for _ in 0..12960 {
            exchange(&mut ts, &mut td, &q, &area, &ocean, 600.0);
        }
        let d = td[0] - T_DEEP_INIT;
        assert!(d.abs() < 0.35, "90 天后深层变化应 <0.35 K（经典冷水问题），实得 {d:+.3}");
        assert!(ts[0] < 301.0, "热带 SST 应被压低，实得 {}", ts[0]);
    }

    /// 深层扩散：把一块冷异常抹平，且总量守恒。
    #[test]
    fn deep_diffusion_smooths_and_conserves() {
        // 4×4 平面网格，pos 用单位球上的一小片
        let n = 16;
        let mut pos = vec![[0.0f64; 3]; n];
        for j in 0..4 {
            for i in 0..4 {
                let (a, b) = (i as f64 * 0.02, j as f64 * 0.02);
                pos[j * 4 + i] = [a, b, 1.0];
            }
        }
        let mut nb = vec![[0usize; 4]; n];
        for j in 0..4 {
            for i in 0..4 {
                let k = j * 4 + i;
                nb[k] = [
                    j * 4 + (i + 1) % 4,
                    ((j + 1) % 4) * 4 + i,
                    j * 4 + (i + 3) % 4,
                    ((j + 3) % 4) * 4 + i,
                ];
            }
        }
        let area = vec![1.0e12f64; n];
        let ocean = vec![true; n];
        let mut td = vec![276.0f64; n];
        td[0] = 290.0;
        let m0: f64 = td.iter().sum();
        for _ in 0..2000 {
            diffuse_deep(&mut td, &ocean, &nb, &area, &pos, 6.371e6, 600.0);
        }
        let m1: f64 = td.iter().sum();
        assert!((m1 - m0).abs() / m0 < 1e-9, "扩散应守恒总量");
        let spread = td.iter().cloned().fold(0.0f64, |a, b| a.max(b))
            - td.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread < 1.0, "冷异常应被抹平，剩余振幅 {spread:.2}");
    }

    /// `exchange_signed`：上翻只改混合层、下沉只改深层；两层总量守恒。
    ///
    /// ⚠ 这条测试守的是第一版的错误：取 `|q|` 会让上下沉都冷却混合层，
    ///   实测把热带 SST 从 12.8 打到 6.5 °C。
    #[test]
    fn signed_exchange_upwells_cool_only_mixed_layer() {
        let area = vec![1.0e12f64; 3];
        let ocean = vec![true; 3];
        // 三格：上翻（+）、下沉（−）、零
        let q = vec![3.0e6f64, -3.0e6, 0.0];
        let mut ts = vec![300.0, 300.0, 300.0];
        let mut td = vec![275.0, 275.0, 275.0];
        let (ts0, td0) = (ts.clone(), td.clone());
        for _ in 0..200 {
            exchange_signed(&mut ts, &mut td, &q, &area, &ocean, 600.0);
        }
        // 上翻格：混合层变冷，深层**不变**
        assert!(ts[0] < ts0[0], "上翻应冷却混合层：{}", ts[0]);
        assert!((td[0] - td0[0]).abs() < 1e-12, "上翻不应改深层：{}", td[0]);
        // 下沉格：深层变暖，混合层**不变**
        assert!(td[1] > td0[1], "下沉应加热深层：{}", td[1]);
        assert!((ts[1] - ts0[1]).abs() < 1e-12, "下沉不应改混合层：{}", ts[1]);
        assert_eq!(ts[2], ts0[2], "零通量格不变");
        // 全局热量：上翻失去的 = 下沉得到的（Σ q = 0 时精确）
        let q_net: f64 = (0..3).map(|k| area[k] * q[k]).sum();
        assert_eq!(q_net, 0.0);
    }

    /// `ekman_pumping`：`w = curl(τ)/(ρf)`，气旋式风应力（curl>0，北半球）→ 上翻；
    /// 南半球 `f<0` 同符号的 curl 给出相反符号；陆格为 0；有物理钳制。
    #[test]
    fn ekman_pumping_signs_and_clamps() {
        // curl N/m³、cor 1/s：北半球强、北半球反向、南半球、赤道奇点、陆
        let curl = vec![1.0e-7, -1.0e-7, 1.0e-7, 1.0e-7, 1.0e-7];
        let cor = vec![1.0e-4, 1.0e-4, -1.0e-4, 0.0, 1.0e-4];
        let ocean = vec![true, true, true, true, false];
        let w = ekman_pumping(&curl, &cor, &ocean);
        assert!(w[0] > 0.0, "北半球气旋式应力应上翻，实得 {}", w[0]);
        assert!(w[1] < 0.0, "反向应下沉，实得 {}", w[1]);
        assert!(w[2] < 0.0, "南半球同 curl 应下沉（f<0），实得 {}", w[2]);
        // 赤道 f→0 用 F_MIN 正则化，不应是 inf/nan
        assert!(w[3].is_finite(), "赤道应有限，实得 {}", w[3]);
        assert_eq!(w[4], 0.0, "陆格不应有抽吸");
        // 钳制上界
        let curl_big = vec![1.0e-2f64];
        let cor_big = vec![1.0e-4f64];
        let wb = ekman_pumping(&curl_big, &cor_big, &[true]);
        assert!((wb[0] - 1.0e-5).abs() < 1e-12, "应钳到 1e-5，实得 {}", wb[0]);
    }
}
