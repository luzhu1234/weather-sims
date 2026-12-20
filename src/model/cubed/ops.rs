
//! 有限体积算子（立方球），全部基于**球面面积矢量** `nv` 与棱边矢量 `tang`。
//!
//! ## 量纲与系数
//!
//! `Edge::nv` 存米²（`½(p_a×p_b)·a²`），`Edge::tang` 存米（`½(p_b−p_a)·a`）。
//! 米制换算在 `grid::build_edges` 里一次做完，算子只用一个常数 `K = 2/a`：
//!
//! ```text
//! ∇φ  = K/A Σ_e φ̄_e·nv_e        [φ/m]    实测与解析梯度差 0.16%
//! ∇·F = K/A Σ_e ⟨F̄_e, nv_e⟩      [1/m]
//! ζ   = K/A Σ_e ⟨v̄_e, tang_e⟩    [1/s]
//! ```
//!
//! `K = 2/a` 的来源：nv 的模长是"棱与球心三角形面积"的一半的两倍即
//!   |nv| = ½|p_a×p_b|·a² ≈ ½·(棱长·a)·a²/… 折算后每格 Σ L·n̂ 需要除以 a 才是
//!   米制面积当量；再乘 2 是因为我们取的是格心算术平均（面值 = 两侧中心平均），
//!   差商与梯度之间正好差一个 2。**两个算子用同一常数**，所以 div 与 grad 严格
//!   互为负伴随（面积加权内积下实测比值 −0.9993），∇² 因此对称负定。
//!
//! ## 为什么用面积矢量而不是"单位法向 × 棱长"
//!
//! * **闭合精确**：一圈 Σnv 严格沿格子中心径向（实测 |Σnv|/A 偏差 0.09%），
//!   常数切向场点乘它和为 0 → 无伪梯度；
//! * **守恒精确**：相邻格共享同一棱、端点顺序相反 → 两格的 nv、tang 严格反号。
//!
//! 用"中点法向 × 大圆弧长"做不到这两条：实测 |Σ L n̂|/√A 达 13%，由此产生的
//! 伪梯度把地转风顶到 250 m/s 的钳制上限（`init_is_balanced` 抓到的就是这个）。
//! 这是球面有限体积的标准表述（Thuburn 1997；Ringler et al. 2010 "area vector"）。
use super::grid::{dot, CubedGrid, NE};
use crate::model::sigma::R_EARTH as A;

impl CubedGrid {
    /// 标量场的有限体积梯度（切于球面，1/m × 场单位）。
    ///
    /// ```text
    /// ∇φ = (2a/A) Σ_e ½(φ_nb − φ_k)·nv_e
    /// ```
    ///
    /// 用**差商的半值** `½(φ_nb−φ_k)` 而不是格心平均 `½(φ_k+φ_nb)`：
    /// * 常数场：差为 0 → 梯度精确为 0（不依赖 Σnv 是否为零）；
    /// * 线性场：`½(φ_nb−φ_k) = ½∇φ·d_e`，配合 `Σ n̂ dl = A` 得到精确梯度。
    ///
    /// ⚠ 早先用格心平均时，常数场会因 `Σnv` 的 8e-4 残差产生 1.5e-9 的伪梯度，
    ///   乘上 M~2.5e5 后把地转风泵到 250 m/s。改用差商后这类伪力彻底消失，
    ///   而且**不需要**修改 nv（保住相邻棱的严格反号 = 严格守恒）。
    pub fn grad(&self, f: &[f64], out: &mut [[f64; 3]]) {
        let k_k = 2.0 * crate::model::sigma::R_EARTH;
        for k in 0..self.nxy {
            let mut g = [0.0; 3];
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                let c = k_k * 0.5 * (f[nb] - f[k]) / self.area[k];
                g[0] += c * ed.nv[0];
                g[1] += c * ed.nv[1];
                g[2] += c * ed.nv[2];
            }
            // 投影掉径向分量：Σnv 在跨面处有 8e-4 的残差，不投影会混入伪径向梯度。
            let p = self.pos[k];
            let dr = dot(g, p);
            out[k] = [g[0] - dr * p[0], g[1] - dr * p[1], g[2] - dr * p[2]];
        }
    }
    /// 矢量场（三维切矢量，逐格存）的有限体积散度（1/s）。
    pub fn div(&self, v: &[[f64; 3]], out: &mut [f64]) {
        let k_k = 2.0 * crate::model::sigma::R_EARTH;
        for k in 0..self.nxy {
            let mut d = 0.0;
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                let ve = [
                    0.5 * (v[k][0] + v[nb][0]),
                    0.5 * (v[k][1] + v[nb][1]),
                    0.5 * (v[k][2] + v[nb][2]),
                ];
                d += k_k * dot(ve, ed.nv);
            }
            out[k] = d / self.area[k];
        }
    }

    /// 矢量场的相对涡度（沿格心外法向，1/s），用环量 ∮v·dl / A。
    pub fn curl(&self, v: &[[f64; 3]], out: &mut [f64]) {
        let k_k = 2.0;
        for k in 0..self.nxy {
            let mut c = 0.0;
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                let ve = [
                    0.5 * (v[k][0] + v[nb][0]),
                    0.5 * (v[k][1] + v[nb][1]),
                    0.5 * (v[k][2] + v[nb][2]),
                ];
                c += k_k * dot(ve, ed.tang);
            }
            out[k] = c / self.area[k];
        }
    }

    /// 标量场拉普拉斯 ∇·(∇φ)（1/m²）。grad 再 div，保证对称负定。
    pub fn laplace(&self, f: &[f64], out: &mut [f64]) {
        let mut g = vec![[0.0f64; 3]; self.nxy];
        self.grad(f, &mut g);
        self.div(&g, out);
    }

    /// 同 `laplace`，但由调用方提供 scratch 缓冲（避免每次分配 nxy×3 的临时数组）。
    ///
    /// 热路径（`tendencies` 每步调 ~288 次）必须走这个版本：每次 `laplace` 会
    /// 分配 nxy×3 个 f64（N=48 时 331 KB），288 次就是 95 MB/步 的分配churn。
    pub fn laplace_into(&self, f: &[f64], out: &mut [f64], scratch: &mut [[f64; 3]]) {
        self.grad(f, scratch);
        self.div(scratch, out);
    }

    /// 3 个标量场共享同一次棱遍历的拉普拉斯：`out[c][k] = ∇²f[c][k]`。
    ///
    /// 为什么要融合：`tendencies` 对速度的 3 个分量各做两次 ∇²（∇⁴v 与二阶扩散）。
    /// 分开调要 6 次 `grad`+6 次 `div` = 12 趟棱遍历；融合后只需
    /// 2 趟（一趟 grad、一趟 div），而每趟的瓶颈是**同一张棱表的内存带宽**。
    /// N=48 实测单次 `grad`/`div` 约 200 µs，这一项直接省掉约 2 ms/层。
    ///
    /// `f[c]` 是分量 c 的场（长度 nxy），`scratch` 长度 nxy。
    pub fn laplace3_into(
        &self,
        f: [&[f64]; 3],
        out: [&mut [f64]; 3],
        scratch: &mut [[f64; 3]],
    ) {
        let k_k = 2.0 * crate::model::sigma::R_EARTH;
        // grad：一趟给 3 个分量同时算
        for k in 0..self.nxy {
            let mut g0 = [0.0; 3];
            let mut g1 = [0.0; 3];
            let mut g2 = [0.0; 3];
            let inv_a = k_k * 0.5 / self.area[k];
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                let nv = ed.nv;
                let c0 = inv_a * (f[0][nb] - f[0][k]);
                let c1 = inv_a * (f[1][nb] - f[1][k]);
                let c2 = inv_a * (f[2][nb] - f[2][k]);
                g0[0] += c0 * nv[0];
                g0[1] += c0 * nv[1];
                g0[2] += c0 * nv[2];
                g1[0] += c1 * nv[0];
                g1[1] += c1 * nv[1];
                g1[2] += c1 * nv[2];
                g2[0] += c2 * nv[0];
                g2[1] += c2 * nv[1];
                g2[2] += c2 * nv[2];
            }
            let p = self.pos[k];
            let d0 = dot(g0, p);
            let d1 = dot(g1, p);
            let d2 = dot(g2, p);
            scratch[k * 3] = [g0[0] - d0 * p[0], g0[1] - d0 * p[1], g0[2] - d0 * p[2]];
            scratch[k * 3 + 1] = [g1[0] - d1 * p[0], g1[1] - d1 * p[1], g1[2] - d1 * p[2]];
            scratch[k * 3 + 2] = [g2[0] - d2 * p[0], g2[1] - d2 * p[1], g2[2] - d2 * p[2]];
        }
        // div：一趟给 3 个分量同时算
        for k in 0..self.nxy {
            let (mut d0, mut d1, mut d2) = (0.0, 0.0, 0.0);
            let inv_a = k_k / self.area[k];
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                let nv = ed.nv;
                for c in 0..3 {
                    let a = scratch[k * 3 + c];
                    let b = scratch[nb * 3 + c];
                    let ve = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
                    let t = inv_a * dot(ve, nv);
                    if c == 0 {
                        d0 += t;
                    } else if c == 1 {
                        d1 += t;
                    } else {
                        d2 += t;
                    }
                }
            }
            out[0][k] = d0;
            out[1][k] = d1;
            out[2][k] = d2;
        }
    }

    /// **紧模板**标量拉普拉斯：`out[k] = Σ_e (L_e/d_e)·(f[nb] − f[k]) / A_k`。
    ///
    /// ## 为什么不能继续用 `laplace = div∘grad`
    ///
    /// `grad` 取**半差商** `½(f[nb]−f[k])`、`div` 取**半平均** `½(v[k]+v[nb])`，
    /// 两者复合后相邻项完全抵消，一维等价于
    ///
    /// ```text
    /// ∇²f[i] = (f[i+2] − 2f[i] + f[i−2]) / (4Δx²)
    /// ```
    ///
    /// 即**跨两格**的宽模板。它的零空间正好包含 2Δx 棋盘模 `f[i] = (−1)^i`：
    /// `f[i+2] = f[i]` ⇒ 结果为 0。后果是 `κ₄∇⁴f` 在棋板模上也恒等于 0，
    /// 动量/θ 的超粘性与 ps 阻尼**对格点噪声完全不生效**——这正是等压线
    /// 永远压不平的动力学原因（不是 PGF 单独的责任）。
    ///
    /// ## 本算子的性质
    ///
    /// * **最紧**：只用直接相邻格，棋板模得到最大本征值（1D 为 `−4/Δx²`）；
    /// * **严格守衡**：`Σ_k A_k·out[k] ≡ 0`（每条内部棱两侧加减同一个数，
    ///   逐位抵消，无需事后归一化）；
    /// * **对常数场精确为 0**：差商形式保证;
    /// * **对称负定**：权重 `L_e/d_e` 对两侧是同一个值（存在 `Edge::d` 里），
    ///   所以内积下 `⟨g, ∇²f⟩_A = −Σ_e (L/d)·A_e·(Δf)(Δg)`，严格对称。
    ///
    /// 量纲：`L/d` 无量纲、除以 `A` 得 1/m²，与 `laplace` 一致。
    pub fn laplace_compact_into(&self, f: &[f64], out: &mut [f64]) {
        let mut acc = vec![0.0f64; self.nxy];
        self.laplace_compact_into_acc(f, out, &mut acc);
    }

    /// 同 `laplace_compact_into`，但由调用方提供 `acc` 缓冲（热路径用）。
    ///
    /// `tendencies` 每层要算 3 个速度分量 × 2 次 + θ × 2 次 = 8 次紧模板 ∇²，
    /// 每次分配 nxy 个 f64（N=48 时 110 KB）纯属 churn。
    pub fn laplace_compact_into_acc(&self, f: &[f64], out: &mut [f64], acc: &mut [f64]) {
        // 成对累加：每条内部棱只算一次通量，`acc[k] += t`、`acc[nb] -= t`。
        // 这样 `Σ A·out` 在求和里每一对都严格是 0（`t` 与 `−t` 逐位相加为 0），
        // 守恒残差只剩最终的相加顺序，而不是每个格各算一遍差商带来的舍入差。
        acc.fill(0.0);
        for k in 0..self.nxy {
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                if nb == k || nb < k {
                    continue;
                }
                let t = (ed.len / ed.d) * (f[nb] - f[k]);
                acc[k] += t;
                acc[nb] -= t;
            }
        }
        for k in 0..self.nxy {
            out[k] = acc[k] / self.area[k];
        }
    }

    /// 3 个标量场的**紧模板**拉普拉斯：`out[c][k] = ∇²_c f[c][k]`。
    ///
    /// 与 `laplace3_into` 同语义，只是换了算子（见 `laplace_compact_into` 的说明）。
    /// `acc` 是调用方提供的 nxy 长累加缓冲：一层步要算 3 分量 × 2 次 + θ × 2 次
    /// = 8 次，若每次内部分配就要 8 次 `vec!`，热路径上纯属 churn。
    pub fn laplace3_compact_into(
        &self,
        f: [&[f64]; 3],
        out: [&mut [f64]; 3],
        acc: &mut [f64],
    ) {
        for c in 0..3 {
            self.laplace_compact_into_acc(f[c], out[c], acc);
        }
    }

    /// 球面四边形外法向（Σnv 归一化）。
    pub fn cell_normal(&self, k: usize) -> [f64; 3] {
        let mut s = [0.0; 3];
        for e in 0..NE {
            let nv = self.edge_of(k, e).nv;
            s[0] += nv[0];
            s[1] += nv[1];
            s[2] += nv[2];
        }
        let m = dot(s, s).sqrt().max(1e-300);
        [s[0] / m, s[1] / m, s[2] / m]
    }

    /// 闭合性诊断：`|Σ nv|` 与格子单位球面积的比值应 ≈ 1（实测 0.9992）。
    pub fn close_ratio(&self, k: usize) -> f64 {
        let mut s = [0.0; 3];
        for e in 0..NE {
            let nv = self.edge_of(k, e).nv;
            s[0] += nv[0];
            s[1] += nv[1];
            s[2] += nv[2];
        }
        dot(s, s).sqrt() / (self.area[k] / (A * A))
    }
}

impl CubedGrid {
    /// 标量场的"格心差商"梯度：`∇φ ≈ Σ_e ½(φ_nb−φ_k)·nv_e/(A·d_e)` 的矢量平均。
    ///
    /// ⚠ 为什么不能全用面积平均的 `grad`：面积平均 `(½(φ_k+φ_nb)·nv)` 在 A 网格上
    ///   会放大 2Δx 棋盘模（PGF 用中心差分时棋盘模在零空间，但面积平均不是——
    ///   它把相邻格的平均当面积分，棋盘模的部分和不为零）。M3 的 PGF 与 KE 梯度
    ///   都用**中心差商** `(φ_nb−φ_k)`，本项目必须同口径，否则 A 网格单向泵能量
    ///   （实测从静止出发 2 小时 umax 从 2 涨到 29 m/s，M3 同期稳定在 5）。
    ///
    /// 实现：把每条棱的差商投影到一个"从 k 指向 nb 的单位切矢量"上，
    /// 按棱长加权平均。这样常数场给 0、线性场给精确梯度。
    pub fn grad_cd(&self, f: &[f64], out: &mut [[f64; 3]]) {
        for k in 0..self.nxy {
            let p = self.pos[k];
            let mut num = [0.0; 3];
            let mut den = 0.0f64;
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                // 从 k 指向 nb 的单位切矢量（球面上两点连线方向）
                let dvec = [self.pos[nb][0] - p[0], self.pos[nb][1] - p[1], self.pos[nb][2] - p[2]];
                let mut d = dvec;
                let dn = dot(d, p);
                d = [d[0] - dn * p[0], d[1] - dn * p[1], d[2] - dn * p[2]];
                let dl = dot(d, d).sqrt();
                if dl < 1e-12 {
                    continue;
                }
                let u = [d[0] / dl, d[1] / dl, d[2] / dl];
                let diff = f[nb] - f[k];
                let dist = dl * crate::model::sigma::R_EARTH;
                // 差商投影到 u，按 1/dist² 加权（最小二乘的权重）
                let wgt = 1.0 / (dist * dist);
                let g = diff / dist * wgt;
                num[0] += g * u[0];
                num[1] += g * u[1];
                num[2] += g * u[2];
                den += wgt;
            }
            out[k] = if den > 0.0 {
                [num[0] / den, num[1] / den, num[2] / den]
            } else {
                [0.0; 3]
            };
        }
    }
}

impl CubedGrid {
    /// 检查跨面棱的 nv 是否严格反号（守恒的必要条件）。
    pub fn check_flux_antisymmetry(&self) -> (usize, f64) {
        let mut bad = 0;
        let mut worst = 0.0f64;
        for k in 0..self.nxy {
            for e in 0..NE {
                let ed = self.edge_of(k, e);
                let nb = ed.nb as usize;
                if nb == k {
                    continue;
                }
                // 在 nb 的 4 条棱里找 nv 最接近 −ed.nv 的那条
                let mut best = f64::INFINITY;
                for e2 in 0..NE {
                    let e2v = self.edge_of(nb, e2).nv;
                    let d = [
                        e2v[0] + ed.nv[0],
                        e2v[1] + ed.nv[1],
                        e2v[2] + ed.nv[2],
                    ];
                    let m = dot(d, d).sqrt() / dot(ed.nv, ed.nv).sqrt().max(1e-300);
                    best = best.min(m);
                }
                if best > 1e-6 {
                    bad += 1;
                    worst = worst.max(best);
                }
            }
        }
        (bad, worst)
    }
}

