//! σ 坐标垂直结构 + Exner 表 + 物理常数，供经纬内核与立方球内核共用。
//!
//! 抽出原因（2026-11-20 立方球迁移）：`climate/*` 的逐列物理是**纯函数**，
//! 只依赖 σ 层结构（NL / DSIG / π_c / Δπ），不依赖水平网格。把它从 M3 里
//! 搬出来，立方球内核与 `Climate` 就能共享同一份垂直离散，逐列物理零改动。

use std::sync::LazyLock;

/// σ 层数。层索引 0 = 顶（σ≈0.042），NL−1 = 底（σ≈0.958）。
pub const NL: usize = 12;
/// 均匀分层厚度 Δσ。
pub const DSIG: f64 = 1.0 / NL as f64;

pub const G: f64 = 9.81;
pub const CP: f64 = 1004.0;
pub const R_AIR: f64 = 287.0;
pub const KAPPA: f64 = R_AIR / CP;
pub const P0: f64 = 101325.0;
pub const OMEGA: f64 = 7.292e-5;
pub const R_EARTH: f64 = 6.371e6;

/// 层中心 σ = (l+0.5)·Δσ。
#[inline]
pub fn sigma_c(l: usize) -> f64 {
    (l as f64 + 0.5) * DSIG
}

/// σ 面 Exner 系数 (i/NL)^κ，i = 0..=NL。
static SIGK_FACE: LazyLock<[f64; NL + 1]> = LazyLock::new(|| {
    let mut a = [0.0; NL + 1];
    for (i, v) in a.iter_mut().enumerate() {
        *v = (i as f64 / NL as f64).powf(KAPPA);
    }
    a
});

/// 层 Exner 厚度系数 Δπ̂ = SIGK_FACE[l+1] − SIGK_FACE[l]（>0，下层减上层）。
///
/// 静力层积分精确式 ΔΦ = cₚθ·Δπ̂（dΦ=−RT dln p 对 w^{κ−1} 精确积分，R/κ = cₚ，
/// κ 消掉）。⚠ 加 /κ 或反号都是错的，两者都踩过。
static DSK: LazyLock<[f64; NL]> = LazyLock::new(|| {
    let sf = *SIGK_FACE;
    let mut a = [0.0; NL];
    for (l, v) in a.iter_mut().enumerate() {
        *v = sf[l + 1] - sf[l];
    }
    a
});

/// 层中心 Exner 系数 ((l+0.5)/NL)^κ —— 与 PGF 的 cₚθ∇π、初始化、采样同一口径。
static SIGK_C: LazyLock<[f64; NL]> = LazyLock::new(|| {
    let mut a = [0.0; NL];
    for (l, v) in a.iter_mut().enumerate() {
        *v = ((l as f64 + 0.5) / NL as f64).powf(KAPPA);
    }
    a
});

/// σ 面 Exner 系数表（长度 NL+1）。
pub fn sigk_face() -> &'static [f64; NL + 1] {
    &SIGK_FACE
}
/// 层 Exner 厚度系数表（长度 NL）。
pub fn dsk() -> &'static [f64; NL] {
    &DSK
}
/// 层中心 Exner 系数表（长度 NL）。
pub fn sigk_c() -> &'static [f64; NL] {
    &SIGK_C
}

/// 逐列物理的并行线程数。
///
/// 默认取**物理核**数（`available_parallelism` 在有超线程时返回逻辑核，
/// 超线程只会争抢同一条 FP 流水线与 L2，是负收益）。环境变量 `WX_THREADS`
/// 可强制指定（诊断用）。
pub(crate) fn n_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("WX_THREADS").ok().and_then(|s| s.parse::<usize>().ok()) {
            return n.max(1);
        }
        let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        (logical / 2).max(1)
    })
}
