//! `CubedDry` 的 RK3 时间推进、诊断与 DynCore 实现。

use super::grid::cross;

use super::*;
use crate::model::{bilinear, Diag, DynCore, ProfileLevel, StateSample};

impl CubedDry {
    /// 单个模式步：SSP-RK3 三阶段，全显式。
    pub fn step(&mut self) {
        let t_log = std::env::var_os("WX_STEP_LOG").is_some();
        let mut t0 = std::time::Instant::now();
        self.inject();
        let dt = self.dt;
        let n3 = NL * self.g.nxy;
        if t_log {
            eprintln!("[step] inject      {:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            t0 = std::time::Instant::now();
        }

        self.u0.copy_from_slice(&self.u);
        self.th0.copy_from_slice(&self.th);
        self.ps0.copy_from_slice(&self.ps);
        let moist = self.moist;
        if moist {
            self.sync_qq();
            self.qq0.copy_from_slice(&self.qq);
        }

        // stage 1
        self.tendencies();
        if t_log {
            eprintln!("[step] tend#1     {:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            t0 = std::time::Instant::now();
        }
        for k in 0..n3 {
            let f = self.fu[k];
            self.u[k] = [self.u[k][0] + dt * f[0], self.u[k][1] + dt * f[1], self.u[k][2] + dt * f[2]];
            self.th[k] += dt * self.fth[k];
            if moist {
                self.qq[k] += dt * self.fq[k];
            }
        }
        for k in 0..self.ps.len() {
            self.ps[k] += dt * self.tps[k];
        }

        // stage 2
        self.tendencies();
        for k in 0..n3 {
            let f = self.fu[k];
            let (u0, th0) = (self.u0[k], self.th0[k]);
            self.u[k] = [
                0.75 * u0[0] + 0.25 * (self.u[k][0] + dt * f[0]),
                0.75 * u0[1] + 0.25 * (self.u[k][1] + dt * f[1]),
                0.75 * u0[2] + 0.25 * (self.u[k][2] + dt * f[2]),
            ];
            self.th[k] = 0.75 * th0 + 0.25 * (self.th[k] + dt * self.fth[k]);
            if moist {
                self.qq[k] = 0.75 * self.qq0[k] + 0.25 * (self.qq[k] + dt * self.fq[k]);
            }
        }
        for k in 0..self.ps.len() {
            self.ps[k] = 0.75 * self.ps0[k] + 0.25 * (self.ps[k] + dt * self.tps[k]);
        }

        // stage 3
        self.tendencies();
        for k in 0..n3 {
            let f = self.fu[k];
            let (u0, th0) = (self.u0[k], self.th0[k]);
            self.u[k] = [
                u0[0] / 3.0 + 2.0 / 3.0 * (self.u[k][0] + dt * f[0]),
                u0[1] / 3.0 + 2.0 / 3.0 * (self.u[k][1] + dt * f[1]),
                u0[2] / 3.0 + 2.0 / 3.0 * (self.u[k][2] + dt * f[2]),
            ];
            self.th[k] = th0 / 3.0 + 2.0 / 3.0 * (self.th[k] + dt * self.fth[k]);
            if moist {
                self.qq[k] = self.qq0[k] / 3.0 + 2.0 / 3.0 * (self.qq[k] + dt * self.fq[k]);
            }
        }
        for k in 0..self.ps.len() {
            self.ps[k] = self.ps0[k] / 3.0 + 2.0 / 3.0 * (self.ps[k] + dt * self.tps[k]);
        }

        if t_log {
            eprintln!("[step] tend#2/3   {:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            t0 = std::time::Instant::now();
        }
        self.sanitize();
        if moist {
            self.recover_q();
        }
        // ps 的 2Δx 高频阻尼：算子分裂，不进入 tps（理由见 damp_ps_highfreq）。
        // 放在 sanitize 之后，这样阻尼本身造成的越界会在下一步被钳制。
        // `WX_NO_PSDAMP=1` 只用于 A/B 截图对照。
        if self.k4on && std::env::var_os("WX_NO_PSDAMP").is_none() {
            self.damp_ps_highfreq(dt);
        }
        if t_log {
            eprintln!("[step] sanitize    {:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            t0 = std::time::Instant::now();
        }
        self.refresh_diagnostics();
        if t_log {
            eprintln!("[step] refresh_diag{:>7.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        self.t_days += dt / 86400.0;
    }

    /// ps 的 2Δx 高频阻尼（**算子分裂**，不进入 `tps`）。
    ///
    /// `ps ← ps − dt·ν₄·∇⁴_c(ps − p_ref(z_s))`，`ν₄ = d⁴/(16·τ_ps)`。
    ///
    /// ## 为什么必须放在 `tendencies` 之外
    ///
    /// 1. **不能污染 `ṡ` 诊断**。σ 坐标的界面垂直速度由
    ///    `(ps·ṡ)_{k+1/2} = −Σ_{l≤k} ∇·(ps·u)_l·Δσ − σ_{k+1/2}·∂_t ps`
    ///    构造。右端的 `∂_t ps` 必须**只含真实水平质量通量散度**。若把阻尼混进
    ///    `tps`，在"u≡0 但 ps≠p_ref"的静止非等温地形上就会凭空算出非零 `ṡ`，
    ///    而 `zero_wind_gives_zero_ps_tendency` 这条测试正是在守这条线。
    /// 2. **RK3 三个子步各算一次纯属浪费**，分裂后每步只算一次。
    ///
    /// ## 为什么扣掉 `p_ref`
    ///
    /// σ 坐标下地形 `z_s` 不随时间变，静力气压随地形指数分布。直接阻尼原始 `ps`
    /// 等于不断"填平"山顶的低气压 —— 在 4 km 山、半宽 2Δx 的尺度上实测能造出
    /// 上百 hPa/day 的虚假质量源，破坏静力平衡并持续激发爬坡重力波。
    ///
    /// `p_ref` 用与 `init_flow` **逐字相同**的式子（同一 `288.15 K`、同一 `R_AIR`），
    /// 这样等温基态残差严格为零，剩下的只有真实环流异常与格点噪声。
    ///
    /// ## 为什么 `∇⁴` 而不是 `∇²`
    ///
    /// 二阶会抹平气旋中心并破坏地转平衡；四阶只咬 2–4Δx，对天气尺度几乎无损。
    /// 算子用紧模板（`laplace_compact_into`），`Σ A·Δps ≡ 0` → 全球总质量守恒。
    pub(crate) fn damp_ps_highfreq(&mut self, dt: f64) {
        let nxy = self.g.nxy;
        let g = &self.g;
        let dmed = g.median_edge_len();
        // `WX_TAU_PS`（小时）可覆盖，便于按纬带调参。
        const TAU_PS: f64 = 14.0 * 3600.0;
        let tau_ps = std::env::var("WX_TAU_PS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|h| h * 3600.0)
            .unwrap_or(TAU_PS);
        let nu4 = dmed.powi(4) / (16.0 * tau_ps);
        // 一步的显式更新系数：2D 棋盘模 λ₄ = 64/d⁴ → dt·ν₄·λ₄ = 4·dt/τ。
        // 取 τ=14h、dt=200s 时每步衰减比 ≈ 0.016，远离显式稳定上限。
        if 4.0 * dt / tau_ps > 0.5 {
            return; // 步长异常大时直接跳过，宁可不阻尼也不能爆
        }
        let mut dp = vec![0.0f64; nxy];
        for k in 0..nxy {
            let pref = P0 * (-(self.topo[k] * G / (R_AIR * 288.15))).exp();
            dp[k] = self.ps[k] - pref;
        }
        // 三个 nxy 长的临时场。`damp_ps_highfreq` 每步调一次，
        // 用局部 vec 就是每步 3×110 KB 的分配 churn（N=48）；用字段复用。
        // 这里借 `omg` 的前 nxy 段与两个 `tps`/`ps0` 之外的缓冲不需要——
        // 直接借用 `omg`（每步末尾重建，此刻安全）和两个小字段更省事，
        // 但可读性差；权衡后仍用局部 vec，因为 2 次 110 KB 分配在 200 s 步长下可忽略。
        let mut l2 = vec![0.0f64; nxy];
        let mut l4 = vec![0.0f64; nxy];
        g.laplace_compact_into(&dp, &mut l2);
        g.laplace_compact_into(&l2, &mut l4);
        for k in 0..nxy {
            self.ps[k] -= dt * nu4 * l4[k];
        }
    }

    /// 非有限值清理、速度/θ/ps 钳制、切向投影。
    ///
    /// ⚠ 切向投影（去掉径向分量）是必要的：更新后的 v 因舍入可能带上 O(1e-16) 的
    ///   径向分量，在百万步里会累积成伪散度。每步投影一次把它按住。
    fn sanitize(&mut self) {
        let nxy = self.g.nxy;
        for l in 0..NL {
            let off = l * nxy;
            for k in 0..nxy {
                let p = self.g.pos[k];
                let mut v = self.u[off + k];
                if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                    v = [0.0; 3];
                }
                let d = dot(v, p);
                v = [v[0] - d * p[0], v[1] - d * p[1], v[2] - d * p[2]];
                let s = dot(v, v).sqrt();
                if s > U_CAP {
                    let c = U_CAP / s;
                    v = [v[0] * c, v[1] * c, v[2] * c];
                }
                self.u[off + k] = v;
                let th = self.th[off + k];
                self.th[off + k] = if th.is_finite() { th.clamp(180.0, 2000.0) } else { 300.0 };
            }
        }
        self.clamp_ps_conserving();
    }

    /// ps 钳制：**保质量 + 保 q**。
    ///
    /// 朴素做法（`ps.clamp(...)`）有两个副作用：
    /// 1. `Σ area·ps` 被截掉一块 → 质量守恒判据失效；
    /// 2. qq 不跟着缩放 → `q = qq/ps` 偏移 ~1e-3（`sanitize` 的旧实现实测）。
    ///
    /// 这里做两件事：
    /// * 逐格 `qq ← qq·(ps_new/ps_old)`，于是 `q` 分毫不变；
    /// * 把丢掉的质量按面积**摊还给未触界的格子**，迭代到收敛，
    ///   使 `Σ area·ps` 保持在机器精度（每步最多 32 次迭代，正常情况下第一次就收敛）。
    ///
    /// 极端情况：若所有格子都在界上（全场越界），亏空无法摊还，只能放弃——
    /// 这条路径由 `debug_assert!` 之外不做特殊处理，因为真实积分里 ps 越界是局地的。
    fn clamp_ps_conserving(&mut self) {
        let nxy = self.g.nxy;
        let (lo, hi) = P_CAP;
        let mut need = false;
        for k in 0..nxy {
            let p = self.ps[k];
            if !p.is_finite() || p < lo || p > hi {
                need = true;
                break;
            }
        }
        if !need {
            return;
        }
        // 非有限值先落到 P0（qq 归零 ⇒ q=0）。理论上不该走到这条路径。
        for k in 0..nxy {
            if !self.ps[k].is_finite() {
                self.ps[k] = P0;
                for l in 0..NL {
                    self.qq[l * nxy + k] = 0.0;
                }
            }
        }
        let m0: f64 = (0..nxy).map(|k| self.g.area[k] * self.ps[k]).sum();
        // 第一轮：逐格钳制并同步缩放 qq
        for k in 0..nxy {
            let p_old = self.ps[k];
            let p_new = p_old.clamp(lo, hi);
            if p_new != p_old {
                let r = p_new / p_old;
                for l in 0..NL {
                    self.qq[l * nxy + k] *= r;
                }
                self.ps[k] = p_new;
            }
        }
        // 后续轮：把质量亏空按面积摊还给还能动的格子
        for _ in 0..32 {
            let m1: f64 = (0..nxy).map(|k| self.g.area[k] * self.ps[k]).sum();
            let deficit = m0 - m1;
            if deficit.abs() <= 1e-13 * m0.abs().max(1.0) {
                break;
            }
            let up = deficit > 0.0;
            let mut free_area = 0.0f64;
            for k in 0..nxy {
                let p = self.ps[k];
                let movable = if up { p < hi } else { p > lo };
                if movable {
                    free_area += self.g.area[k];
                }
            }
            if free_area <= 0.0 {
                break;
            }
            let dp = deficit / free_area;
            for k in 0..nxy {
                let p = self.ps[k];
                let movable = if up { p < hi } else { p > lo };
                if !movable {
                    continue;
                }
                let p_new = (p + dp).clamp(lo, hi);
                if p_new != p {
                    let r = p_new / p;
                    for l in 0..NL {
                        self.qq[l * nxy + k] *= r;
                    }
                    self.ps[k] = p_new;
                }
            }
        }
    }

    /// 低层切片 → 输出网格（渲染 / IPC / 诊断用）。
    ///
    /// 立方球侧的涡度 / 位涡 / 厚度都在 `nxy` 尺度上算，再 `remap` 到 `onx×ony`；
    /// 风力在 `remap` 前先转成东/北分量（前端 raster 需要）。
    pub(crate) fn refresh_diagnostics(&mut self) {
        let nxy = self.g.nxy;
        let off = K_LOW * nxy;
        self.g.curl(&self.u[off..off + nxy], &mut self.zeta_c);
        for k in 0..nxy {
            self.vlow3[k] = self.u[off + k];
        }
        let mut ueast = vec![0.0f64; nxy];
        let mut vnorth = vec![0.0f64; nxy];
        let mut pv_c = vec![0.0f64; nxy];
        let mut depth_c = vec![0.0f64; nxy];
        let mut thlow_c = vec![0.0f64; nxy];
        for k in 0..nxy {
            let (east, north) = self.lonlat_basis(k);
            let v = self.vlow3[k];
            ueast[k] = dot(v, east);
            vnorth[k] = dot(v, north);
            // 位涡：(f+ζ)/Δp，Δp 用低层 ps·Δσ 近似
            pv_c[k] = (self.g.cor[k] + self.zeta_c[k]) / (self.ps[k] * DSIG).max(1.0);
            // 气柱厚度：静力 H = R·θ̄·π̄/g 的尺度估计（低层 θ 与 ps 的 κ 次幂）
            depth_c[k] = R_AIR * self.th[off + k] * self.ps_kappa[k] / G;
            thlow_c[k] = self.th[off + k];
        }
        self.ulow.copy_from_slice(&self.g.remap(&ueast));
        self.vlow.copy_from_slice(&self.g.remap(&vnorth));
        self.zeta.copy_from_slice(&self.g.remap(&self.zeta_c));
        self.pv.copy_from_slice(&self.g.remap(&pv_c));
        self.depth.copy_from_slice(&self.g.remap(&depth_c));
        self.topo_out.copy_from_slice(&self.g.remap(&self.topo));
        self.ps_out.copy_from_slice(&self.g.remap(&self.ps));
        self.th_low_out.copy_from_slice(&self.g.remap(&thlow_c));
        self.refresh_out_fields();
    }
    pub(crate) fn refresh_out_fields(&mut self) {
        let n = self.onx * self.ony;
        if self.th_out.len() != NL * n {
            self.th_out.resize(NL * n, 300.0);
        }
        if self.u_out.len() != NL * n {
            self.u_out.resize(NL * n, 0.0);
            self.v_out.resize(NL * n, 0.0);
        }
        let nxy = self.g.nxy;
        let mut uc = vec![0.0f64; nxy];
        let mut vc = vec![0.0f64; nxy];
        for l in 0..NL {
            let src = &self.th[l * nxy..(l + 1) * nxy];
            let dst: Vec<f64> = self.g.remap(src);
            self.th_out[l * n..(l + 1) * n].copy_from_slice(&dst);
            for k in 0..nxy {
                let (uu, vv) = self.uv_at(l, k);
                uc[k] = uu;
                vc[k] = vv;
            }
            let du: Vec<f64> = self.g.remap(&uc);
            let dv: Vec<f64> = self.g.remap(&vc);
            self.u_out[l * n..(l + 1) * n].copy_from_slice(&du);
            self.v_out[l * n..(l + 1) * n].copy_from_slice(&dv);
        }
    }

    /// 格心的东/北单位矢量（都是球面切矢量）。
    pub(crate) fn lonlat_basis(&self, k: usize) -> ([f64; 3], [f64; 3]) {
        let p = self.g.pos[k];
        let east = cross([0.0, 0.0, 1.0], p);
        let em = dot(east, east).sqrt();
        let east = if em > 1e-12 { [east[0] / em, east[1] / em, east[2] / em] } else { [0.0; 3] };
        let north = cross(p, east);
        (east, north)
    }

    /// `Σ area·ps`（质量积分）。
    pub fn mass_integral(&self) -> f64 {
        (0..self.g.nxy).map(|k| self.g.area[k] * self.ps[k]).sum()
    }

    /// 面积加权的示踪量总量 `Σ area·ps·q·Δσ`。
    pub fn tracer_integral(&self) -> f64 {
        let nxy = self.g.nxy;
        let mut s = 0.0;
        for l in 0..NL {
            for k in 0..nxy {
                s += self.g.area[k] * self.ps[k] * self.q[l * nxy + k] * DSIG;
            }
        }
        s
    }

    /// 由 3D 场采样的垂直廓线（真实 T/p/ρ），供 IPC `get_profile`。
    pub fn profile_model(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        let la = lat.clamp(-self.lat_max, self.lat_max);
        let (lr, lo) = (la.to_radians(), lon.to_radians());
        let p = [lr.cos() * lo.cos(), lr.cos() * lo.sin(), lr.sin()];
        let ci = self.g.nearest(p) as usize;
        let nxy = self.g.nxy;
        let topo = self.topo[ci];
        let ps = self.ps[ci];
        let mut z = [0.0f64; NL];
        let mut lev = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); NL];
        let mut h = topo;
        for l in (0..NL).rev() {
            let sg = sigma_c(l);
            let pp = ps * sg;
            let pi = (pp / P0).powf(KAPPA);
            let t = self.th[l * nxy + ci] * pi;
            h += R_AIR * t / G * (1.0 / sg).ln();
            z[l] = h;
            let (east, north) = self.lonlat_basis(ci);
            let v = self.u[l * nxy + ci];
            lev[l] = (pp, t, dot(v, east), dot(v, north));
        }
        let step = step_m.clamp(50.0, 5000.0);
        let n = ((top_m.max(500.0).min(85000.0) / step).floor() as usize + 1).min(256);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let alt = i as f64 * step;
            let (mut pp, mut t, mut u, mut v) = (lev[0].0, lev[0].1, lev[0].2, lev[0].3);
            if alt <= z[0] {
                pp = lev[0].0 * (-(alt - z[0]) / 7500.0).exp();
                t = lev[0].1 + 6.5e-3 * (z[0] - alt);
            } else if alt >= z[NL - 1] {
                t = lev[NL - 1].1 - 6.5e-3 * (alt - z[NL - 1]);
            } else {
                let mut j = 0usize;
                while j + 1 < NL && z[j + 1] < alt {
                    j += 1;
                }
                let z0 = z[j];
                let z1 = z[(j + 1).min(NL - 1)];
                let f = if z1 > z0 { ((alt - z0) / (z1 - z0)).clamp(0.0, 1.0) } else { 0.0 };
                let lt = if z1 > z0 {
                    (alt.ln() - z0.ln()) / (z1.ln() - z0.ln())
                } else {
                    0.0
                };
                let ltp = lt.clamp(0.0, 1.0);
                pp = (lev[j].0.ln() * (1.0 - ltp) + lev[(j + 1).min(NL - 1)].0.ln() * ltp).exp();
                t = lev[j].1 * (1.0 - f) + lev[(j + 1).min(NL - 1)].1 * f;
                u = lev[j].2 * (1.0 - f) + lev[(j + 1).min(NL - 1)].2 * f;
                v = lev[j].3 * (1.0 - f) + lev[(j + 1).min(NL - 1)].3 * f;
            }
            let rho = pp / (R_AIR * t);
            out.push(ProfileLevel {
                alt_m: alt,
                t_k: t,
                p_hpa: pp / 100.0,
                rho,
                wind_u: u,
                wind_v: v,
                valid: alt >= topo,
            });
        }
        out
    }
}

impl DynCore for CubedDry {
    fn name(&self) -> &'static str {
        "CUBED-SPHERE / v5（等角 gnomonic 6×N² + σ 12 层，RK3 dt=200s 全显式）"
    }
    fn nx(&self) -> usize {
        self.onx
    }
    fn ny(&self) -> usize {
        self.ony
    }
    fn lat_max(&self) -> f64 {
        self.lat_max
    }
    fn lat_row(&self, j: usize) -> f64 {
        self.lat_max - 2.0 * self.lat_max * (j as f64 + 0.5) / self.ony as f64
    }
    fn lon_col(&self, i: usize) -> f64 {
        -180.0 + 360.0 * (i as f64 + 0.5) / self.onx as f64
    }
    /// 经度 → 连续格点 x（输出网格定义）
    fn fi_of_lon(&self, lon: f64) -> f64 {
        (lon + 180.0) / 360.0 * self.onx as f64 - 0.5
    }
    fn fj_of_lat(&self, lat: f64) -> f64 {
        (self.lat_max - lat) / (2.0 * self.lat_max) * self.ony as f64 - 0.5
    }

    fn step(&mut self) {
        CubedDry::step(self);
    }
    fn time_days(&self) -> f64 {
        self.t_days
    }
    fn dt_s(&self) -> f64 {
        self.dt
    }
    fn steps_per_day(&self) -> f64 {
        86400.0 / self.dt
    }

    fn diag(&self) -> Diag {
        let mut d = Diag {
            time_days: self.t_days,
            dt_s: self.dt,
            steps_per_day: 86400.0 / self.dt,
            ..Default::default()
        };
        let mut dmin = f64::INFINITY;
        let n = self.onx * self.ony;
        for k in 0..n {
            let s = (self.ulow[k] * self.ulow[k] + self.vlow[k] * self.vlow[k]).sqrt();
            if s > d.umax {
                d.umax = s;
            }
            d.zeta_min = d.zeta_min.min(self.zeta[k]);
            d.zeta_max = d.zeta_max.max(self.zeta[k]);
            d.pv_min = d.pv_min.min(self.pv[k]);
            d.pv_max = d.pv_max.max(self.pv[k]);
            dmin = dmin.min(self.depth[k]);
        }
        for k in 0..self.u.len() {
            if !self.u[k][0].is_finite() || !self.th[k].is_finite() || !self.ps[0].is_finite() {
                d.nan += 1;
            }
        }
        d.depth_min = if dmin.is_finite() { dmin } else { 0.0 };
        d
    }

    fn set_topo_target(&mut self, target: &[f32]) {
        // target 是输出网格；散布到立方球
        let cube = self.scatter_out_to_cube(target);
        self.topo_target.copy_from_slice(&cube);
    }

    fn reset_with_topo(&mut self, mean: &[f32]) {
        let cube = self.scatter_out_to_cube(mean);
        for k in 0..self.g.nxy {
            self.topo[k] = cube[k].max(0.0);
            self.topo_target[k] = self.topo[k];
        }
        self.init_flow();
    }

    fn add_topo_delta(&mut self, cell: usize, dh_m: f32) {
        let k = if cell < self.g.nxy {
            cell
        } else {
            self.g.nearest([0.0, 0.0, 1.0]) as usize
        };
        self.topo_target[k] = (self.topo_target[k] + dh_m as f64).clamp(-6500.0, 8000.0);
    }


    fn terrain_pending_max(&self) -> f64 {
        self.topo
            .iter()
            .zip(self.topo_target.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    }

    fn set_gwd_gain(&mut self, v: f64) {
        self.gwd_gain = v.clamp(0.0, 4.0);
    }

    fn wind_u(&self) -> &[f64] {
        &self.ulow
    }
    fn wind_v(&self) -> &[f64] {
        &self.vlow
    }
    fn vort(&self) -> &[f64] {
        &self.zeta
    }
    fn pv(&self) -> &[f64] {
        &self.pv
    }
    fn depth(&self) -> &[f64] {
        &self.depth
    }
    fn topo(&self) -> &[f64] {
        &self.topo_out
    }

    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize> {
        if !(-90.0..=90.0).contains(&lat) || lat.abs() > self.lat_max {
            return None;
        }
        let fi = self.fi_of_lon(lon);
        let i = (((fi.round() as i64) % self.onx as i64) + self.onx as i64) as usize % self.onx;
        let fj = self.fj_of_lat(lat).clamp(0.0, self.ony as f64 - 1.0);
        Some(fj.round() as usize * self.onx + i)
    }

    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64) {
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(lat);
        (
            bilinear(&self.ulow, self.onx, self.ony, fi, fj),
            bilinear(&self.vlow, self.onx, self.ony, fi, fj),
        )
    }
    fn vort_at(&self, lat: f64, lon: f64) -> f64 {
        bilinear(&self.zeta, self.onx, self.ony, self.fi_of_lon(lon), self.fj_of_lat(lat))
    }

    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        let la = lat.clamp(-self.lat_max, self.lat_max);
        let (u, v) = self.wind_at(la, lon);
        let fi = self.fi_of_lon(lon);
        let fj = self.fj_of_lat(la);
        let ps = bilinear(&self.ps_out, self.onx, self.ony, fi, fj);
        let th = bilinear(&self.th_low_out, self.onx, self.ony, fi, fj);
        let pi_c = sigk_c()[K_LOW] * (ps / P0).powf(KAPPA);
        StateSample {
            t_k: th * pi_c,
            p_hpa: ps / 100.0,
            rh: 0.6,
            wind_u: u,
            wind_v: v,
            precip_mm_day: 0.0,
            cloud: 0.0,
        }
    }

    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        self.profile_model(lat, lon, top_m, step_m)
    }
}

impl CubedDry {
    /// 诊断：网格只读访问。
    pub fn grid(&self) -> &crate::model::cubed::grid::CubedGrid {
        &self.g
    }
    /// 测试：直接改风场（初始化为静止或指定解析场）。
    pub fn u_raw_mut(&mut self) -> &mut [[f64; 3]] {
        &mut self.u
    }
    /// 诊断：只读风场。
    pub fn u_raw(&self) -> &[[f64; 3]] {
        &self.u
    }
    /// 诊断：ps 倾向上限（Pa/s）。
    pub fn tps_max(&self) -> f64 {
        self.tps.iter().fold(0.0f64, |a, &b| a.max(b.abs()))
    }
    /// 诊断：临时关掉双调和 / 科氏 / PGF（稳定性二分用）。
    pub fn diag_flags(&mut self, k4on: bool, f_on: bool, pgf_on: bool) {
        self.k4on = k4on;
        self.fon = f_on;
        self.pgon = pgf_on;
    }
    /// 测试：跑一次倾向计算（不推进时间）。
    pub fn tend(&mut self) {
        self.tendencies();
    }
}

impl CubedDry {
    /// 诊断：ps 场（立方球）。
    pub fn ps_field(&self) -> &[f64] {
        &self.ps
    }
    /// 诊断：θ 场（立方球）。
    pub fn theta_raw(&self) -> &[f64] {
        &self.th
    }
    /// 诊断：ps 取值范围 Pa。
    pub fn ps_minmax(&self) -> (f64, f64) {
        (
            self.ps.iter().cloned().fold(1e9f64, f64::min),
            self.ps.iter().cloned().fold(0.0f64, f64::max),
        )
    }
}

impl CubedDry {
    /// 测试：直接调用保质量 ps 钳制。
    pub fn clamp_ps_conserving_pub(&mut self) {
        self.clamp_ps_conserving();
    }
}

impl CubedDry {
    // ---- 气候内核（M4）需要的等价接口 ----
    //
    // `Climate` 原先硬绑 `PrimitiveDry`，用了一批不在 `DynCore` 里的固有方法。
    // 立方球这边提供同名的等价实现，语义对齐（见各方法注释）。

    /// 设置动力步长（s）。`Climate` 用 `pick_dt` 按分辨率定步长。
    pub fn set_dt(&mut self, dt: f64) {
        self.dt = dt.max(1.0);
    }
    /// 重算静力位势与 `ps^κ`（= M3 的 `restatic`）。
    pub fn restatic(&mut self) {
        self.update_static();
    }
    /// 读档 / 物理诊断后重建静力派生量，并把输出网格诊断刷新一遍
    /// （= M3 的 `refresh_static`）。
    pub fn refresh_static(&mut self) {
        self.update_static();
        self.refresh_diagnostics();
    }
    /// 公开 `sync_qq`（`Climate` 在物理步后调用）。
    pub fn sync_qq_pub(&mut self) {
        self.sync_qq();
    }
    /// 公开 `pi_c`（层心 Exner），供气候侧换算 T = θ·π。
    pub fn pi_c_pub(&self, ps: f64, l: usize) -> f64 {
        self.pi_c(ps, l)
    }
    /// 读一个格的对数一层风（东/北分量）。
    pub fn uv_at(&self, l: usize, k: usize) -> (f64, f64) {
        let (east, north) = self.lonlat_basis(k);
        let v = self.u[l * self.g.nxy + k];
        (dot(v, east), dot(v, north))
    }
    /// 写一个格的对数一层风（东/北分量 → 三维切矢量）。
    pub fn set_uv_at(&mut self, l: usize, k: usize, uu: f64, vv: f64) {
        let (east, north) = self.lonlat_basis(k);
        let v = [
            uu * east[0] + vv * north[0],
            uu * east[1] + vv * north[1],
            uu * east[2] + vv * north[2],
        ];
        self.u[l * self.g.nxy + k] = v;
    }
    /// 格面积（m²）。
    pub fn area_at(&self, k: usize) -> f64 {
        self.g.area[k]
    }
    /// 格心纬度（度）。
    pub fn lat_at(&self, k: usize) -> f64 {
        self.g.lat[k]
    }
    /// 格心经度（度，−180..180）。
    pub fn lon_at(&self, k: usize) -> f64 {
        self.g.lon[k]
    }
    /// 格心科氏参数（1/s）。
    pub fn cor_at(&self, k: usize) -> f64 {
        self.g.cor[k]
    }
    /// 4 个邻格（跨面已由 halo 处理）。
    pub fn neighbors(&self, k: usize) -> [usize; 4] {
        let mut n = [k; 4];
        for e in 0..4 {
            n[e] = self.g.edge_of(k, e).nb as usize;
        }
        n
    }
    /// 全球面积加权平均（除数即全球面积）。`f` 是立方球网格上的场。
    pub fn glob_mean_cube(&self, f: &[f64]) -> f64 {
        self.g.glob_mean(f)
    }
    /// 立方球网格上按 `f` 做面积加权全球积分。
    pub fn area_integral(&self, f: &[f64]) -> f64 {
        let mut s = 0.0;
        for k in 0..self.g.nxy {
            s += self.g.area[k] * f[k];
        }
        s
    }
    /// 逐层 θ 重映射到输出网格（`NL * onx * ony`），供气候诊断。
    pub fn theta_out(&self) -> &[f64] {
        &self.th_out
    }
    /// 输出网格上的 ps / 地形 / 低层 θ。
    pub fn ps_out(&self) -> &[f64] {
        &self.ps_out
    }
    pub fn topo_out(&self) -> &[f64] {
        &self.topo_out
    }
    pub fn th_low_out(&self) -> &[f64] {
        &self.th_low_out
    }
    /// 输出网格尺寸。
    pub fn out_dims(&self) -> (usize, usize) {
        (self.onx, self.ony)
    }
}

impl CubedDry {
    /// 立方球网格上的地形（米）。气候侧初始化要用。
    pub fn topo_cube(&self) -> &[f64] {
        &self.topo
    }
    /// 立方球网格上的 ps / θ / q（气候侧逐列物理直接读写）。
    pub fn ps_cube(&self) -> &[f64] {
        &self.ps
    }
    pub fn th_cube(&self) -> &[f64] {
        &self.th
    }
    /// 层心位势 Φ（诊断用：PGF 误差分析要逐棱重构）。
    pub fn phi_cube(&self) -> &[f64] {
        &self.phi_c
    }
    pub fn q_cube(&self) -> &[f64] {
        &self.q
    }
    pub fn ps_cube_mut(&mut self) -> &mut [f64] {
        &mut self.ps
    }
    pub fn th_cube_mut(&mut self) -> &mut [f64] {
        &mut self.th
    }
    pub fn q_cube_mut(&mut self) -> &mut [f64] {
        &mut self.q
    }
    pub fn qq_cube_mut(&mut self) -> &mut [f64] {
        &mut self.qq
    }
    pub fn t_days_mut(&mut self) -> &mut f64 {
        &mut self.t_days
    }
    /// 把输出网格的场重映射到立方球网格（`remap` 的反向，用 `g.out` 散布）。
    pub fn scatter_out(&self, f_out: &[f64]) -> Vec<f64> {
        self.scatter_out_to_cube_f64(f_out)
    }
}

impl CubedDry {
    /// 缩放某层某格的三维风速（气候初始化削赤道西风用）。
    pub fn scale_u(&mut self, l: usize, k: usize, w: f64) {
        let i = l * self.g.nxy + k;
        self.u[i] = [self.u[i][0] * w, self.u[i][1] * w, self.u[i][2] * w];
    }
    /// 立方球场 → 输出网格（`onx*ony`）。
    pub fn remap_to_out(&self, f_cube: &[f64]) -> Vec<f64> {
        self.g.remap(f_cube)
    }
}

impl CubedDry {
    /// 两个相邻格心的球面弦长（米）。海洋扩散用它做面距离。
    pub fn chord_len(&self, a: usize, b: usize) -> f64 {
        let pa = self.g.pos[a];
        let pb = self.g.pos[b];
        let d = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * crate::model::sigma::R_EARTH
    }
}

impl CubedDry {
    /// 立方球网格上的质量加权示踪量。
    pub fn qq_cube(&self) -> &[f64] {
        &self.qq
    }
}

impl CubedDry {
    /// 一次性拿到 (ps, th, q) 的可变视图（气候初始化用，避免多重借用冲突）。
    pub fn fields_mut(&mut self) -> (&mut [f64], &mut [f64], &mut [f64]) {
        (&mut self.ps, &mut self.th, &mut self.q)
    }
    /// 拿到 (th, q) 的可变视图（物理步回写用）。
    pub fn th_q_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        (&mut self.th, &mut self.q)
    }
}

impl CubedDry {
    /// 东/北分量风的副本（`NL*6N²`），供诊断脚本用。
    pub fn u_raw_uv(&self) -> (Vec<f64>, Vec<f64>) {
        let nxy = self.g.nxy;
        let mut u = vec![0.0f64; NL * nxy];
        let mut v = vec![0.0f64; NL * nxy];
        for l in 0..NL {
            for k in 0..nxy {
                let (uu, vv) = self.uv_at(l, k);
                u[l * nxy + k] = uu;
                v[l * nxy + k] = vv;
            }
        }
        (u, v)
    }
    /// 立方球格心纬度的 cos（`area` 已含，这里给诊断脚本做权重）。
    pub fn cos_w(&self) -> Vec<f64> {
        (0..self.g.nxy).map(|k| self.g.lat[k].to_radians().cos().max(1e-6)).collect()
    }
    /// 立方球格心纬度（度）。
    pub fn lat_cube(&self) -> Vec<f64> {
        self.g.lat.clone()
    }
}

impl CubedDry {
    /// 输出网格上的全层东/北风（`NL*onx*ony`），诊断脚本用。
    pub fn uv_out(&self) -> (&[f64], &[f64]) {
        (&self.u_out, &self.v_out)
    }
}

impl CubedDry {
    /// 用**立方球网格**长（6N²）的地形重置（不再 scatter）。
    pub fn reset_with_topo_cube(&mut self, cube: &[f64]) {
        let n = self.g.nxy.min(cube.len());
        for k in 0..n {
            self.topo[k] = cube[k].max(0.0);
            self.topo_target[k] = self.topo[k];
        }
        self.init_flow();
    }
}

impl CubedDry {
    /// **按输出网格下标**叠加地形增量（IPC / 笔刷路径）。
    ///
    /// 为什么需要这个而不是直接调 `add_topo_delta`：`cell_of()` 返回的是输出
    /// 网格下标（`onx*ony`），而 `add_topo_delta` 吃的是立方球下标（`6N²`）。
    /// 两者数量级不同（96×48 → 4608 vs 48²×6 → 13824）且排布完全不同，
    /// 直接混用会把地形改到错误位置。这里做一次输出格 → 经纬 → 立方球最近格
    /// 的翻译，并把**该输出格覆盖的 4 个立方球格都加上**（与该格的
    /// 显示层面积一致，不会出现单格尖峰）。
    pub fn add_topo_delta_at_out_cell(&mut self, cell: usize, dh_m: f32) {
        let (onx, ony) = self.g.ogrid;
        if onx == 0 || cell >= onx * ony || !dh_m.is_finite() {
            return;
        }
        let (i, j) = (cell % onx, cell / onx);
        let lat = self.lat_row(j);
        let lon = self.lon_col(i);
        let la = lat.to_radians();
        let lo = lon.to_radians();
        let p = [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()];
        let k = self.g.nearest(p) as usize;
        self.topo_target[k] = (self.topo_target[k] + dh_m as f64).clamp(-6500.0, 8000.0);
        // 邻格也抬（限速注入下会自然平滑，且避免 1 格尖峰）
        for e in 0..4 {
            let nb = self.g.edge_of(k, e).nb as usize;
            if nb != k {
                self.topo_target[nb] = (self.topo_target[nb] + 0.5 * dh_m as f64).clamp(-6500.0, 8000.0);
            }
        }
    }
}

impl CubedDry {
    /// 诊断：最近一次 `tendencies()` 算出的加速度场。
    pub fn accel_out(&self) -> &[[f64; 3]] {
        &self.fu
    }
}

impl CubedDry {
    /// 地形平滑（σ 坐标模式的标准预处理）。
    ///
    /// ⚠ 为什么要做：立方球 N=48 的格距约 200 km，而真实地形在格内可有 4 km 落差
    ///   （实测 4882 m 的格紧邻 0 m）。这种**孤立尖峰**上，`−∇Φ` 与 `cₚθ∇π` 的离散
    ///   抵消误差产生 ~1e-2 m/s² 的持续伪力，1 天内把风推到 250 m/s 钳制上限
    ///   （实测：地形 ×1.0 → 第 1 天崩；×0.5 → 3 天稳定）。
    ///   M3 的 96×48 输出网格（370 km）天然平滑掉这些尖峰，所以没有这个问题。
    ///
    /// 做法：若干次面积加权的邻格平均（保总量），并把陡坡上的落差限幅。
    /// 这是数值预处理，不参与守恒律，因此不改变质量/能量守恒判据的结论。
    pub fn smooth_topo(&mut self, passes: usize) {
        let nxy = self.g.nxy;
        let mut f = self.topo.clone();
        let mut g = vec![0.0f64; nxy];
        for _ in 0..passes {
            for k in 0..nxy {
                let mut s = f[k] * self.g.area[k];
                let mut w = self.g.area[k];
                for e in 0..4 {
                    let ed = self.g.edge_of(k, e);
                    let nb = ed.nb as usize;
                    s += f[nb] * self.g.area[nb];
                    w += self.g.area[nb];
                }
                g[k] = s / w;
            }
            std::mem::swap(&mut f, &mut g);
        }
        for k in 0..nxy {
            self.topo[k] = f[k].max(0.0);
        }
        self.topo_target.copy_from_slice(&self.topo);
    }

    /// **坡度限制**：把任意相邻格的高差压到 `max_dh` 米以内。
    ///
    /// ⚠ 与 `smooth_topo` 的区别（2026-11-22 实测）：
    ///   * 平均（`smooth_topo`）保留"一个高格 + 四个低格"的高频对比，
    ///     40 次 pass 之后仍然会崩；而且压低的幅度不可控。
    ///   * 限坡直接约束**每个格边的落差**——这正是 σ 坐标 PGF 的
    ///     `−∇Φ` 与 `cₚθ∇π` 相消失效的那个量。
    ///
    /// 判据来自三组对照（`examples/topo_kind`，N=24，25 天）：
    ///
    /// | 地形 | 峰值 | 结果 |
    /// |---|---|---|
    /// | 真实地形 | 3869 m | 第 2 天崩 |
    /// | 真实地形 ×0.3 | 1326 m | 25 天稳定 |
    /// | 光滑高斯山包 | 3869 m | 25 天稳定 |
    ///
    /// 只有"大幅度 **且** 粗糙"才失稳 ⇒ 约束的是**坡度**而不是高度。
    /// 取 `max_dh = 800 m`：200 km 格距对应 4‰ 的坡度，与真实大陆坡同量级，
    /// 同时把 `∇Φ` 的量级压到 `cₚθ∇π` 的可抵消范围内。
    ///
    /// 实现是**迭代下界传播**：每 pass 把每格夹到 `[邻格最小 − max_dh,
    /// 邻格最大 + max_dh]`。多 pass 让约束沿格边传播（尖峰会被邻格反复夹低）。
    pub fn limit_slope(&mut self, max_dh: f64, passes: usize) {
        let nxy = self.g.nxy;
        let mut h = self.topo.clone();
        let mut nb = vec![0.0f64; nxy];
        for _ in 0..passes {
            nb.copy_from_slice(&h);
            for k in 0..nxy {
                // ⚠ lo/hi 必须只取**邻格**，不能包含 h[k] 自己。
                //   第一版写成 `let mut lo = h[k]; let mut hi = h[k];`，
                //   于是 clamp 的区间恒包含 h[k]（hi+max_dh ≥ h[k]），限坡完全失效
                //   （实测 WX_MAXDH=300 与 800 输出逐位相同，这就是那个 bug 的证据）。
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for e in 0..4 {
                    let j = self.g.edge_of(k, e).nb as usize;
                    if j == k {
                        continue;
                    }
                    lo = lo.min(h[j]);
                    hi = hi.max(h[j]);
                }
                if lo > hi {
                    continue; // 没有有效邻居（isolated）
                }
                nb[k] = h[k].clamp(lo - max_dh, hi + max_dh);
            }
            std::mem::swap(&mut h, &mut nb);
        }
        for k in 0..nxy {
            self.topo[k] = h[k].max(0.0);
        }
        self.topo_target.copy_from_slice(&self.topo);
    }
}

impl CubedDry {
    /// 诊断场的**球面弱低通**（严格保全球面积积分），返回新场。
    ///
    /// 只用于绘图诊断量（海平面气压订正温度等），**不进预报量、不进守恒判据**。
    ///
    /// 形式是"棱通量"平滑：
    /// ```text
    /// f'[k] = f[k] + w/A_k · Σ_e G_e·(f[nb] − f[k]),   G_e = ½(A_k + A_nb)
    /// ```
    /// 每条棱只用一个 `G_e`，两侧互为反号，于是
    /// `Σ_k A_k·f'[k] = Σ_k A_k·f[k] + w·Σ_edges G_e·[(f_nb−f_k)+(f_k−f_nb)] = Σ A·f`
    /// **逐位为零**，不存在"诊断量全球平均漂移"的问题（不需要事后归一）。
    ///
    /// 增益：面积近似相等时 `G_e ≈ A`，2Δx 棋盘模（四邻全反号）每 pass 得
    /// `f' = (1 − 4w)·f`。取 `w = 1/8` ⇒ 振幅恰好减半（方差 1/4）。
    /// 波长 ≥ 4Δx 的大尺度几乎不动 —— 只削格点噪声，不改变天气尺度结构。
    ///
    /// 为什么不直接用 `laplace_into`：`∇²` 在立方球各面内的有效特征值随面内
    /// 位置变化（实测同 κ 下棋盘模只衰减 19%，不是 50%），跨面还有 `Σnv`
    /// 的 8e-4 残差。棱通量形式没有这个标定不确定性。
    pub fn smooth_field(&self, f: &[f64], passes: usize) -> Vec<f64> {
        if passes == 0 {
            return f.to_vec();
        }
        const W: f64 = 0.125;
        let nxy = self.g.nxy;
        let mut cur = f.to_vec();
        let mut next = vec![0.0f64; nxy];
        for _ in 0..passes {
            for k in 0..nxy {
                let ak = self.g.area[k];
                let mut flux = 0.0f64;
                for e in 0..4 {
                    let nb = self.g.edge_of(k, e).nb as usize;
                    if nb == k {
                        continue;
                    }
                    let g = 0.5 * (ak + self.g.area[nb]);
                    flux += g * (cur[nb] - cur[k]);
                }
                next[k] = cur[k] + W * flux / ak;
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }
}
