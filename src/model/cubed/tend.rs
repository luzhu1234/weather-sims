//! `CubedDry` 的倾向与时间推进：有限体积散度/梯度/涡度 + 统一 SSP-RK3。
//!
//! 动量是三维切矢量。动量方程（矢量不变形式）：
//!
//! ```text
//! ∂_t v = −∇M − (f + ζ)(n̂ × v) − κ₄∇⁴v − 𝒟v + 垂直项
//! M = Φ + cₚθπ + K,   K = ½|v|²,   n̂ = 当地径向单位矢量 p
//! ```
//!
//! ⚠ 科氏项必须用**当地径向** `n̂ = p`：浅大气近似下同时丢掉 Ω 的水平分量，
//!   若改用 `ẑ×v` 就把那一项悄悄加回来，注入不切于球面的残差（慢性能量泵）。
//!   对照 `core_tests::solid_body_rotation_is_steady`：`v = Ωa·cosφ·ê_lon` 的
//!   `∂_t v` 应为 0。
//!
//! 连续方程走棱面通量，逐格 telescoping → `Σ area·ps` 严格守恒。

use super::grid::cross;

use super::*;

/// 是否使用紧模板 ∇²（默认是）。`WX_COMPACT_LAPLACE=0` 回退到旧的宽模板
/// `laplace = div∘grad`，仅用于 A/B 对照 —— 旧算子对 2Δx 完全失明，回退只是为了
/// 能出"改动前"的截图，不是可选项。
///
/// 用 `OnceLock` 缓存：热路径每层每步都会问，`env::var` 是字符串查表 + 分配，
/// 一层步问 1 次就是 12 次/步。
fn use_compact_laplace() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("WX_COMPACT_LAPLACE")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// 二阶水平扩散系数（m²/s）。
///
/// ⚠ **这个值从 1e6 降到 1.5e5，是在紧模板 ∇² 生效之后重新标定的。**
///
/// 旧注释写着"κ₄ 对 3–6 格波长的阻尼只有 (d/λ)⁴ 的收益，所以必须有二阶项兜底"，
/// 但那个前提是错的：旧 `laplace = div∘grad` 是跨两格的宽模板，2Δx 本征值为 0、
/// 2.5–3Δx 处还会向零折返，κ₄ 对**所有**近格点尺度都近乎失明。当时的 1e6 是在
/// 补偿一个失效的四阶项，而不是真的需要那么强的二阶扩散。
///
/// ## 实测依据（`examples/ps_noise`，10 天积分，N=48）
///
/// | 指标 | K_H2=1.5e5 | K_H2=1e6 |
/// |---|---|---|
/// | 2Δx 噪声（day 10） | 127.9 Pa | 117.2 Pa |
/// | ps 极值跨度（day 7） | 23704 Pa | 22161 Pa |
///
/// 1e6 降噪好 8%，但把气旋的极值跨度削掉 6.5%。2Δx 噪声在两种设置下都
/// **稳定不增长**（都停在 120 Pa 量级，而旧宽模板会涨到 377 Pa），说明降噪
/// 已经由 κ₄ 主导、二阶项不是瓶颈。用一个真实天气系统的 6.5% 去换 8% 的
/// 噪声改善不划算，所以取 1.5e5。
///
/// 两个数都可以用 `WX_K_H2` / `WX_HYPER_TAU` 覆盖，重新标定时请按上表同样
/// 量两条（噪声 + 极值跨度），只看噪声会系统性地选出过强的扩散。
const K_H2: f64 = 1.5e5;

// 已尝试并**否决**的方案，留作记录（2026-12-12）：
//
// 「散度阻尼」`−ν_d·∇(∇·v)`（仿 SK92 的 div damping）。
// 动机：赤道 `f→0`，实测低层 rms(div)/rms(ζ) 在赤道带 2.39（中纬 0.74），
// 且 div·ps 相关 +0.28 —— 典型不平衡重力波。想只压散度、保住涡度。
//
// 实测 `WX_DIV_DAMP=2e6`：**散度不降反升 2–3 倍**，赤道 div/ζ 从 2.39 涨到 5.60。
// 原因：`grad`/`div` 只是互为**负伴随**，`∇(∇·v)` 不是 `∇²v` 的散度分量；
// 离散下它与涡度模态耦合，构成一个正反馈而不是耗散。
//
// 结论：不要用这个形式。若真要只压散度，正确做法是对 `∇·v` 做标量拉普拉斯
// 再用 Helmholtz 反解速度，代价远高于收益 —— 而现在 κ₄∇⁴v 配紧模板已经
// 把 2Δx 压住了，赤道的问题（若还有）是波动的时间尺度而非空间尺度。

/// 单层倾向计算的 per-thread scratch（层内复用，避免与并行冲突）。
///
/// 为什么单独成结构：`tendencies` 的 12 层彼此独立（只读共享场、写不重叠的
/// `fu/fth/fq` 层切片），按层并行能把这一步的 ~80 ms 摊到 4 个物理核上。
/// 原来这些 scratch 是 `tendencies` 的局部 vec，主循环一次只用一份；
/// 并行后每个线程需要自己的副本。
struct LayerScratch {
    grad: Vec<[f64; 3]>,
    gphi: Vec<[f64; 3]>,
    gkin: Vec<[f64; 3]>,
    zeta: Vec<f64>,
    m: Vec<f64>,
    km: Vec<f64>,
    l2: Vec<f64>,
    bih: Vec<[f64; 3]>,
    bih2: Vec<[f64; 3]>,
    thb2: Vec<f64>,
    thb: Vec<f64>,
    th_mean_row: Vec<f64>,
    /// 紧模板 ∇²/∇⁴ 的累加缓冲（成对累加用，长度 nxy）。
    lc: Vec<f64>,
    /// 旧宽模板的 scratch —— 只在 `WX_COMPACT_LAPLACE=0` 的 A/B 回退路径用。
    /// 保留是为了让"改动前截图"与真实旧状态逐位一致。
    lapl_sc: Vec<[f64; 3]>,
    lapl3_sc: Vec<[f64; 3]>,
    lay0: Vec<f64>,
    lay1: Vec<f64>,
    lay2: Vec<f64>,
    m0: Vec<f64>,
    m1: Vec<f64>,
    m2: Vec<f64>,
    gth: Vec<[f64; 3]>,
    t1: Vec<f64>,
}

impl LayerScratch {
    fn new(nxy: usize) -> Self {
        Self {
            grad: vec![[0.0; 3]; nxy],
            gphi: vec![[0.0; 3]; nxy],
            gkin: vec![[0.0; 3]; nxy],
            zeta: vec![0.0; nxy],
            m: vec![0.0; nxy],
            km: vec![0.0; nxy],
            l2: vec![0.0; nxy],
            bih: vec![[0.0; 3]; nxy],
            bih2: vec![[0.0; 3]; nxy],
            thb2: vec![0.0; nxy],
            thb: vec![0.0; nxy],
            th_mean_row: vec![0.0; nxy],
            lc: vec![0.0; nxy],
            lapl_sc: vec![[0.0; 3]; nxy],
            lapl3_sc: vec![[0.0; 3]; 3 * nxy],
            lay0: vec![0.0; nxy],
            lay1: vec![0.0; nxy],
            lay2: vec![0.0; nxy],
            m0: vec![0.0; nxy],
            m1: vec![0.0; nxy],
            m2: vec![0.0; nxy],
            gth: vec![[0.0; 3]; nxy],
            t1: vec![0.0; nxy],
        }
    }
}

impl CubedDry {
    /// 单层质量通量 → ps 倾向与界面 σ 速度 `omg`。
    fn mass_flux(&mut self) {
        let (nxy, n3) = (self.g.nxy, NL * self.g.nxy);
        let mut sl = vec![0.0f64; n3];
        let a2 = 2.0 * crate::model::sigma::R_EARTH; // 与 ops::grad 同一常数
        {
            let g = &self.g;
            let (ps, u) = (&self.ps, &self.u);
            for l in 0..NL {
                let off = l * nxy;
                for k in 0..nxy {
                    let mut d = 0.0;
                    for e in 0..NE {
                        let ed = g.edge_of(k, e);
                        let nb = ed.nb as usize;
                        // ⚠ 面通量必须用 (ps·v) 的**格心乘积再平均**，不能先平均 ps 再平均 v：
                        //   前者与动量方程的 PGF 严格伴随（同一份通量），后者差一个 O(Δ²) 的
                        //   交叉项，在 A 网格上会单向给动能注能（M3 头部注释记录过同一个坑）。
                        let f0 = [ps[k] * u[off + k][0], ps[k] * u[off + k][1], ps[k] * u[off + k][2]];
                        let f1 = [ps[nb] * u[off + nb][0], ps[nb] * u[off + nb][1], ps[nb] * u[off + nb][2]];
                        let fe = [
                            0.5 * (f0[0] + f1[0]),
                            0.5 * (f0[1] + f1[1]),
                            0.5 * (f0[2] + f1[2]),
                        ];
                        d += a2 * dot(fe, ed.nv);
                    }
                    sl[off + k] = d / g.area[k] * DSIG;
                }
            }
        }
        // 每格的 Σ_层 sl 只算一次（原来是每个界面重算一遍，O(NL²·nxy) 的浪费）。
        let mut tot = vec![0.0f64; nxy];
        for l in 0..NL {
            let off = l * nxy;
            for k in 0..nxy {
                tot[k] += sl[off + k];
            }
        }
        for k in 0..nxy {
            self.tps[k] = -tot[k];
            self.omg[k] = 0.0;
            self.omg[NL * nxy + k] = 0.0;
        }
        let mut acc = vec![0.0f64; nxy];
        for l in 0..NL - 1 {
            for k in 0..nxy {
                acc[k] += sl[l * nxy + k];
                self.omg[(l + 1) * nxy + k] = ((l + 1) as f64 * DSIG * tot[k] - acc[k]) / self.ps[k];
            }
        }
    }

    /// 完整倾向。
    pub(crate) fn tendencies(&mut self) {
        let nxy = self.g.nxy;
        self.update_static();
        self.mass_flux();
        if self.moist {
            self.recover_q();
        }
        let hs = self.hs94;
        let mut fu = vec![[0.0f64; 3]; NL * nxy];
        let mut fth = vec![0.0f64; NL * nxy];
        let mut fq = vec![0.0f64; NL * nxy];

        // 双调和系数 κ₄ = d⁴/(16τ)。
        //
        // ⚠ 这里 d 取**中位棱长**而不是最小棱长，与 M3 的 `dx_damp` 钳制同一思路：
        //   M3 在 |φ|>55° 处把 dx 钳到 dy 的量级，极区 k4 因此不掉（实测极区用真实
        //   格距会让 k4 掉 57 倍、第 10 天就爆）。立方球上没有"极区格距塌缩"，
        //   但有面角格距塌缩（p0=147km vs p50=200km，N=48）。
        //   用最小棱长 → 面角处耗散最弱；用中位棱长 → 面角处强 (200/147)⁴≈3.5 倍，
        //   与 M3 的保守取法一致。
        //
        // `WX_HYPER_TAU`：换紧模板后 τ 从 4h 重标到 8h（理由见 mod.rs 的注释），
        // 这个旋钮留给实测复核 —— 理论值只能保证量级对，抹平程度必须看图。
        let dmed = self.g.median_edge_len();
        let hyper_tau = std::env::var("WX_HYPER_TAU")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|h| h * 3600.0)
            .unwrap_or(HYPER_TAU);

        let k4 = if self.k4on { dmed.powi(4) / (16.0 * hyper_tau) } else { 0.0 };

        // `WX_EDGE_BOOST`：面板棱附近的耗散加强倍率（默认 0 = 关闭）。
        //
        // 动因见 `grid::edge_boost` 的注释：紧模板在面板棱处正交性失效，
        // 实测赤道带棱附近的 rms(∇²ps) 是面中心的 1.8 倍。赤道背景最平，
        // 这个印迹就显形成一串等间距的小环。
        //
        // 默认 0 是为了"不改变已验证过的基线"；要开启必须先用 `face_imprint`
        // 确认棱/中心比值下降、同时 `ps_noise` 的极值跨度没有明显变化。
        let edge_boost = std::env::var("WX_EDGE_BOOST")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let eboost = if edge_boost > 0.0 { Some(self.g.edge_boost(edge_boost)) } else { None };
        // 按层并行：12 层彼此独立（只读共享场、写不重叠的 fu/fth 层切片）。
        // 层内 scratch 每线程一份，所以这里不用 LayerScratch 复用。
        let nt = crate::model::sigma::n_threads().min(NL).max(1);
        if nt <= 1 {
            let mut t = LayerScratch::new(nxy);
            for l in 0..NL {
                let off = l * nxy;
                self.layer_tend(l, k4, hs, &mut t, &mut fu[off..off + nxy], &mut fth[off..off + nxy], eboost.as_deref());
            }
        } else {
            let chunk = NL.div_ceil(nt);
            let mut parts: Vec<(&mut [[f64; 3]], &mut [f64])> =
                fu.chunks_mut(nxy).zip(fth.chunks_mut(nxy)).collect();
            let this: &Self = &*self;
            let eb = eboost.as_deref();
            std::thread::scope(|s| {
                for (gi, grp) in parts.chunks_mut(chunk).enumerate() {
                    let l0 = gi * chunk;
                    s.spawn(move || {
                        let mut t = LayerScratch::new(nxy);
                        for (j, (ful, fthl)) in grp.iter_mut().enumerate() {
                            this.layer_tend(l0 + j, k4, hs, &mut t, ful, fthl, eb);
                        }
                    });
                }
            });
        }
        // ---- 垂直项：平流 −ω∂θ/∂σ、（可选）θ 垂直扩散 ----
        if std::env::var("WX_NOVERT").is_err() { self.vertical(&mut fu, &mut fth); }
        // ---- 湿度：质量加权示踪量 ∂_t(ps·q) = −∇·(ps·q·v) − ∂_σ(ps·ω·q) ----
        //
        // ⚠ 必须用**通量形式**且与连续方程共用同一份面通量，否则 q≡const 不会
        //   精确退化成 ∂_t ps（`uniform_tracer_stays_uniform` 判据）。
        if self.moist {
            let nxy = self.g.nxy;
            let a2 = 2.0 * crate::model::sigma::R_EARTH;
            let (ps, q, u) = (&self.ps, &self.q, &self.u);
            for l in 0..NL {
                let off = l * nxy;
                for k in 0..nxy {
                    let mut d = 0.0;
                    for e in 0..NE {
                        let ed = self.g.edge_of(k, e);
                        let nb = ed.nb as usize;
                        let qe = 0.5 * (q[off + k] + q[off + nb]);
                        // ⚠ 面质量通量必须与 mass_flux() **逐格同式**：
                        //   用 (ps·u) 的乘积再平均，不能先平均 ps 再平均 u。
                        //   否则 q≡const 时 fq ≠ q·tps，两天内偏差 1.2e-3
                        //   （`uniform_tracer_stays_uniform` 判据抓到的就是这一项）。
                        let fe = [
                            0.5 * (ps[k] * u[off + k][0] + ps[nb] * u[off + nb][0]),
                            0.5 * (ps[k] * u[off + k][1] + ps[nb] * u[off + nb][1]),
                            0.5 * (ps[k] * u[off + k][2] + ps[nb] * u[off + nb][2]),
                        ];
                        d += a2 * qe * dot(fe, ed.nv);
                    }
                    // 水平 + 垂直（垂直用 omg 与上游 q 的一阶迎风）
                    let w_top = self.omg[off + k];
                    let w_bot = self.omg[off + nxy + k];
                    let q_top = if w_top >= 0.0 { if l > 0 { q[off - nxy + k] } else { 0.0 } } else { q[off + k] };
                    let q_bot = if w_bot >= 0.0 { q[off + k] } else if l + 1 < NL { q[off + nxy + k] } else { 0.0 };
                    let vert = (ps[k] * w_bot * q_bot - ps[k] * w_top * q_top) / DSIG;
                    // ⚠ 水平项用**原始**散度（不乘 DSIG），与连续性方程的
                    //   `sl = d/area·DSIG` 不同——这是 σ 坐标示踪量的标准写法：
                    //   ∂_t(ps·q) = −∇·(ps q v) − ∂_σ(ps ω q)，
                    //   水平散度不带 Δσ，垂直项才除以 Δσ。
                    //   推导：q≡const 时 fq_l = −div_l − ∂_σ(ps ω)/Δσ，
                    //   而 omg 的构造保证 ps(ω_bot−ω_top)/Δσ = −tps − div_l，
                    //   故 fq_l = tps 逐层精确成立。
                    fq[off + k] = -d / self.g.area[k] - vert;
                }
            }
        }
        self.fu = fu;
        self.fth = fth;
        self.fq = fq;
    }

    /// 单层（层号 `l`）的动量/θ 倾向。写到 `fu_l`/`fth_l`（该层的 nxy 长切片）。
    ///
    /// 抽成独立方法是为了**按层并行**：各层只读共享场、写不重叠的层切片，
    /// 所以 `&self` 可以同时被多线程共享。所有中间量走调用方传入的 `t`。
    #[allow(clippy::too_many_arguments)]
    fn layer_tend(
        &self,
        l: usize,
        k4: f64,
        hs: bool,
        t: &mut LayerScratch,
        fu_l: &mut [[f64; 3]],
        fth_l: &mut [f64],
        eboost: Option<&[f64]>,
    ) {
        let nxy = self.g.nxy;
        let off = l * nxy;
        let sig = sigma_c(l);
        let sc = sigk_c()[l];
        let g = &self.g;
        let u = &self.u[off..off + nxy];
        g.curl(u, &mut t.zeta);
        // ---- PGF 与动能梯度 ----
        //
        // ⚠ 不能把 M = Φ + cpθπ + K 整体求梯度！展开后是
        //     ∇(cpθπ) = cp·π·∇θ + cp·θ·∇π，
        //   其中 cp·π·∇θ 是**伪力**（σ 坐标下 θ 场并非均匀，量级约
        //   cp·0.63·∇θ ≈ 0.63·10⁴·1e-6 ≈ 6e-3 m/s²，占真 PGF 的 25%）。
        //   它与 θ 的平流项合成 −cpπ·v·∇θ 的功率项，是无控制的能量泵。
        //   正确做法（与 M3 kernel.rs 同口径）：θ 取**格心值**，只对 π 求梯度。
        //
        //   PGF = −∇Φ − cₚθ_c·∇π ；动能单独走 −∇K。
        //
        // ---- 关于"参考态相减"的结论（2026-11-29 实测，勿重复尝试）----
        //
        // 曾实现 Mahrer–Pielke 式参考态相减：
        //     π′ = π − π_ref(z_c)，  π_ref 满足 dπ_ref/dz = −g/(cp·θ_ref)
        //   ⇒ 代数恒等写法 PGF = −cpθ∇π′ + (θ/θ_ref−1)·∇Φ。
        // 结论：**这是严格的代数恒等式，不减少任何截断误差**。
        //   本网格的 `grad` 是线性的，且对常数场精确为 0（见 ops.rs）。
        //   若 θ_ref 取层内水平平均，则 θ_ref 与 z_c 的关系使得
        //       ∇π′ = ∇π + ∇Φ/(cpθ_ref)   （线性算子，**精确**）
        //   代入后 PGF ≡ −∇Φ − cpθ∇π，逐位相同（只差浮点舍入）。
        //   θ=θ_ref 时更是同一个数。实测：用正确（线性）π_ref 时残差与原始逐位一致；
        //   用错误的 exp 形式时反而恶化到 1.6e-3（见 examples/pgf_error）。
        //
        // 因此"参考态相减"无法解决问题；真正能削减 σ 坐标 PGF 相消误差的是
        //   **换离散算子**（斜对称/高阶 PGF）或**换垂直坐标**，或加强 ps/地形的
        //   高频阻尼。详见 MEMORY。
        for k in 0..nxy {
            let v = u[k];
            t.km[k] = 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            // 注意 m 这里放 π（不是 cpθπ），phi 单独求梯度
            t.m[k] = sc * self.ps_kappa[k];
        }
        g.grad(&self.phi_c[off..off + nxy], &mut t.gphi);
        g.grad(&t.m, &mut t.grad);
        g.grad(&t.km, &mut t.gkin);
        // ∇⁴v 与 ∇²v：**紧模板**（见 ops::laplace_compact_into 的长注释）。
        //
        // ⚠ 这里原来用 `laplace3_into`（= div∘grad，跨两格的宽模板），它的
        //   2Δx 本征值恰为 0，于是 κ₄∇⁴ 与 κ₂∇² 对棋盘模**完全没有作用**。
        //   换紧模板后 2Δx 拿到最大本征值，κ₄ = d⁴/(16τ) 才真正实现设计意图。
        //
        // ⚠ 3D 切矢量的**逐分量** Laplacian 会产生径向分量：相邻格的切平面不同，
        //   分量差分里混进了"切平面转动"的贡献。必须在第一次 ∇² 之后、以及
        //   最终 ∇⁴ 输出时都投影掉径向，否则径向残差会串进动能与风速模。
        //   （旧宽模板也有这个问题，只是它对本尺度近乎失明，所以看不出来。）
        for k in 0..nxy {
            t.lay0[k] = u[k][0];
            t.lay1[k] = u[k][1];
            t.lay2[k] = u[k][2];
        }
        if use_compact_laplace() {
            g.laplace3_compact_into([&t.lay0, &t.lay1, &t.lay2], [&mut t.m0, &mut t.m1, &mut t.m2], &mut t.lc);
        } else {
            g.laplace3_into([&t.lay0, &t.lay1, &t.lay2], [&mut t.m0, &mut t.m1, &mut t.m2], &mut t.lapl3_sc);
        }
        for k in 0..nxy {
            let p = g.pos[k];
            let v = [t.m0[k], t.m1[k], t.m2[k]];
            let vr = dot(v, p);
            t.bih2[k] = [v[0] - vr * p[0], v[1] - vr * p[1], v[2] - vr * p[2]];
        }
        if use_compact_laplace() {
            g.laplace3_compact_into([&t.m0, &t.m1, &t.m2], [&mut t.lay0, &mut t.lay1, &mut t.lay2], &mut t.lc);
        } else {
            g.laplace3_into([&t.m0, &t.m1, &t.m2], [&mut t.lay0, &mut t.lay1, &mut t.lay2], &mut t.lapl3_sc);
        }
        for k in 0..nxy {
            let p = g.pos[k];
            let v = [t.lay0[k], t.lay1[k], t.lay2[k]];
            let vr = dot(v, p);
            t.bih[k] = [v[0] - vr * p[0], v[1] - vr * p[1], v[2] - vr * p[2]];
        }
        // θ 水平梯度的平流项
        g.grad(&self.th[off..off + nxy], &mut t.gth);
        t.t1.copy_from_slice(&self.th[off..off + nxy]);
        if use_compact_laplace() {
            g.laplace_compact_into(&t.t1, &mut t.l2);
        } else {
            g.laplace_into(&t.t1, &mut t.l2, &mut t.lapl_sc);
        }
        t.thb2.copy_from_slice(&t.l2);
        if use_compact_laplace() {
            g.laplace_compact_into(&t.l2, &mut t.t1);
        } else {
            g.laplace_into(&t.l2, &mut t.t1, &mut t.lapl_sc);
        }
        t.thb.copy_from_slice(&t.t1);
        // 装配动量与 θ
        let spon_row = if sig < SPONGE_TOP { SPONGE_K * (SPONGE_TOP - sig) / SPONGE_TOP } else { 0.0 };
        // sponge 层用：本层 θ 的**面积加权水平平均**（异常阻尼的参考值）
        if sig < SPONGE_TOP {
            let mut s = 0.0;
            let mut w = 0.0;
            for k in 0..nxy {
                s += self.th[off + k] * g.area[k];
                w += g.area[k];
            }
            let mm = s / w.max(1e-300);
            for k in 0..nxy {
                t.th_mean_row[k] = mm;
            }
        }
        let k4_row = k4;
        let sb = ((sig - HS_SIGMA_B) / (1.0 - HS_SIGMA_B)).max(0.0);
        let ray = if hs { HS_KF * sb } else { 0.0 };
        // `WX_K_H2`：二阶扩散同样做成可调，因为它是紧模板生效后最需要复核的一项
        // （旧值 1e6 是在补偿失效的 κ₄，属于历史包袱，不能照抄）。
        let k2 = if self.k4on {
            std::env::var("WX_K_H2")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(K_H2)
        } else {
            0.0
        };
        let pg = if self.pgon { 1.0 } else { 0.0 };
        for k in 0..nxy {
            let v = u[k];
            let p = g.pos[k];
            let f = if self.fon { g.cor[k] + t.zeta[k] } else { 0.0 };
            // (f+ζ)·n̂×v，n̂ = p（当地径向）。用 p×v 而不是 ẑ×v（见上方长注释）。
            let rot = cross(p, v);
            let gk = t.grad[k];
            let ph = t.gphi[k];
            let kn = t.gkin[k];
            let cpt = pg * CP * self.th[off + k];
            // 面板棱附近加强耗散（见 grid::edge_boost）。面内部 eb = 1，逐位不变。
            let eb = eboost.map(|e| e[k]).unwrap_or(1.0);
            let k4k = k4_row * eb;
            let k2k = k2 * eb;
            let mut a = [
                -pg * ph[0] - cpt * gk[0] - kn[0] - f * rot[0] - k4k * t.bih[k][0] + k2k * t.bih2[k][0],
                -pg * ph[1] - cpt * gk[1] - kn[1] - f * rot[1] - k4k * t.bih[k][1] + k2k * t.bih2[k][1],
                -pg * ph[2] - cpt * gk[2] - kn[2] - f * rot[2] - k4k * t.bih[k][2] + k2k * t.bih2[k][2],
            ];
            let drag = ray * (1.0 + self.gwd_gain * (self.topo[k].min(3000.0) / 3000.0).max(0.0)) + spon_row;
            a[0] -= drag * v[0];
            a[1] -= drag * v[1];
            a[2] -= drag * v[2];
            fu_l[k] = a;
            let teq_relax = if hs {
                let pi = sc * self.ps_kappa[k];
                let teq = self.hs_teq(g.lat[k], l);
                let cos2 = 1.0 - p[2] * p[2];
                (HS_KA + HS_KS * sb * cos2 * cos2) * (teq / pi - self.th[off + k])
            } else {
                0.0
            };
            let anchor = if sig < SPONGE_TOP && self.theta_anchor {
                -SPONGE_K * (self.th[off + k] - self.th_ref[off + k])
            } else {
                0.0
            };
            // sponge 水平异常阻尼：把 θ 的本层水平偏差拉回 0（见 `tendencies` 旧注释）。
            let hs_anom = if sig < SPONGE_TOP {
                -2.0 * spon_row * (self.th[off + k] - t.th_mean_row[k])
            } else {
                0.0
            };
            fth_l[k] = -dot(v, t.gth[k]) - k4k * t.thb[k] + k2k * t.thb2[k] + teq_relax + anchor + hs_anom;
        }
    }

    /// 垂直平流（动量与 θ）。σ 坐标下 ω = dσ/dt（`omg`，向下为正）。
    /// `∂/∂σ ≈ (上 − 下)/Δσ_v`，Δσ_v 为两侧界面间距。
    ///
    /// 按层并行：各层只读相邻层的 `th/u`、只写本层 `fu/fth` 切片。
    fn vertical(&self, fu: &mut [[f64; 3]], fth: &mut [f64]) {
        let nxy = self.g.nxy;
        let nt = crate::model::sigma::n_threads().min(NL).max(1);
        let mut parts: Vec<(&mut [[f64; 3]], &mut [f64])> =
            fu.chunks_mut(nxy).zip(fth.chunks_mut(nxy)).collect();
        let chunk = NL.div_ceil(nt);
        let this: &Self = &*self;
        std::thread::scope(|s| {
            for (gi, grp) in parts.chunks_mut(chunk).enumerate() {
                let l0 = gi * chunk;
                s.spawn(move || {
                    for (j, (ful, fthl)) in grp.iter_mut().enumerate() {
                        this.vert_layer(l0 + j, nxy, ful, fthl);
                    }
                });
            }
        });
    }

    /// 单层的垂直项。`ful`/`fthl` 是该层的 nxy 长切片。
    fn vert_layer(&self, l: usize, nxy: usize, ful: &mut [[f64; 3]], fthl: &mut [f64]) {
        let off = l * nxy;
        // ⚠ sponge 层（σ < 0.2）关闭垂直平流：σ 坐标下平流层各层 θ 相差上百 K，
        //   微小 ω 会把顶层 θ 放大成灾难（M3 实测顶层 T 掉到 131–170 K）。
        //   M3 的开关是 `sig >= SPONGE_TOP || sponge_vadv`，这里同口径。
        if sigma_c(l) < SPONGE_TOP && !self.sponge_vadv {
            return;
        }
        let up = if l + 1 < NL { off + nxy } else { off };
        let dn = if l > 0 { off - nxy } else { off };
        let dsig_v = if l == 0 || l == NL - 1 { DSIG } else { 2.0 * DSIG };
        let _ = dsig_v;
        // 垂直扩散系数（σ 单位）。M3 用 kv=5e-8 ≈ K_z 3.5 m²/s，只对动量；
        // θ 的垂直混合由边界层方案负责（这里 theta_vdiff 默认关）。
        let kv = if sigma_c(l) >= SPONGE_TOP { 5.0e-8 } else { 0.0 };
        let kvt = if self.theta_vdiff { kv } else { 0.0 };
        for k in 0..nxy {
            let w = 0.5 * (self.omg[off + k] + self.omg[off + nxy + k]);
            // ⚠ **迎风差分**，不是中心差分（见 `tendencies` 旧注释的实测记录）。
            let upw_theta = if w > 0.0 {
                (self.th[off + k] - self.th[dn + k]) / DSIG
            } else {
                (self.th[up + k] - self.th[off + k]) / DSIG
            };
            let lap_u = |c: usize| (self.u[up + k][c] - 2.0 * self.u[off + k][c] + self.u[dn + k][c]) / (DSIG * DSIG);
            let upw_u = |c: usize| {
                let d = if w > 0.0 {
                    self.u[off + k][c] - self.u[dn + k][c]
                } else {
                    self.u[up + k][c] - self.u[off + k][c]
                };
                d / DSIG
            };
            ful[k][0] += -w * upw_u(0) + kv * lap_u(0);
            ful[k][1] += -w * upw_u(1) + kv * lap_u(1);
            ful[k][2] += -w * upw_u(2) + kv * lap_u(2);
            let lap_t = (self.th[up + k] - 2.0 * self.th[off + k] + self.th[dn + k]) / (DSIG * DSIG);
            fthl[k] += -w * upw_theta + kvt * lap_t;
        }
    }
}
