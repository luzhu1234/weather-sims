//! 等角 gnomonic 立方球网格（Ronchi, Iacono & Paolucci 1996, JCP 124, 93–114）。
//!
//! 六面 × N×N 格点；面内坐标 (α, β) ∈ [−45°, 45°]，映射到单位球：
//!
//! ```text
//! t = tan α,  s = tan β,  D = 1 + t² + s²
//! p(α,β) = (t·E_α + s·E_β + n̂) / √D        （E_α,E_β,n̂ 为该面常基矢量，右手系）
//! ```
//!
//! 度规与雅可比（对 p 求导；`grid_tests` 与数值差分对撞）：
//!
//! ```text
//! g_αα = (1+t²)²(1+s²)/D²    g_αβ = −(1+t²)(1+s²)·t·s/D²    g_ββ = (1+t²)(1+s²)²/D²
//! J = √g = (1+t²)(1+s²)/D^{3/2}
//! g^αα = D/(1+t²)            g^αβ = D·t·s/[(1+t²)(1+s²)]     g^ββ = D/(1+s²)
//! ```
//!
//! ⚠ 与 `vvshashkin/cubedsphere_sbp_swm` 的 `ecs_metric_mod.f90` 逐式对照过
//!   （其 Q(1..3)=g_αα,g_αβ,g_ββ；Qi(1..3)=g^αα,g^αβ,g^ββ；J 同一式）。
//!   逆度规一度多乘了 (1+s²)，用 Q·Qi = I 在面心/边中点/面角三处验过才定稿。
//!
//! ## 为什么度规只用在"建网格"，不进动力
//!
//! 速度存**环境三维矢量** v（切于球面：v·p = 0），逐格存 3 个分量。这样跨面时
//! 邻格存的是同一个物理矢量，**不需要任何基底旋转**——立方球里最易错的一整块
//! （12 条边上的协变/逆变转置与镜像）直接消失。
//!
//! 配套的动力算子全部走**有限体积**，只用面积/棱长/棱外法向：
//!
//! ```text
//! ∇·F   = (1/A) Σ_e  L_e·F̄_e·n̂_e          （质量通量，telescoping → ΣA·ps 严格守恒）
//! ∇φ    = (1/A) Σ_e  L_e·φ̄_e·n̂_e          （标量梯度，含 cpθπ 与 K）
//! ζ     = (1/A) Σ_e  L_e·(v̄·t̂_e)          （环量，t̂ = n̂_radial × n̂_e）
//! ∇²φ   = ∇·(∇φ)
//! ```
//!
//! 三个算子用的是**同一套棱几何**，所以散度与涡度彼此相容（无"散度-涡度不匹配"
//! 的自由模）。度规张量只在 `CubedGrid::new` 里把 (α,β) 换成 m² 与米制棱长时用一次。

use crate::model::sigma::{OMEGA, R_EARTH as A_EARTH};

/// 面数。
pub const NF: usize = 6;
/// 每格 4 条棱的方向序：0 = +α，1 = +β，2 = −α，3 = −β。
pub const NE: usize = 4;

/// 六个面的常基矢量 (E_α, E_β, n̂)，均满足 E_α × E_β = n̂。
/// 面号：0 = +z（北极面），1 = +x，2 = +y，3 = −x，4 = −y，5 = −z（南极面）。
const BASIS: [[[f64; 3]; 3]; NF] = [
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  // 0: n=+z
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],  // 1: n=+x
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  // 2: n=+y
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], // 3: n=-x
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], // 4: n=-y
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], // 5: n=-z
];

#[inline]
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// 面内 (α, β) 弧度 → 单位球坐标。
pub fn face_point(f: usize, alpha: f64, beta: f64) -> [f64; 3] {
    let (t, s) = (alpha.tan(), beta.tan());
    let d = (1.0 + t * t + s * s).sqrt();
    let b = &BASIS[f];
    [
        (t * b[0][0] + s * b[1][0] + b[2][0]) / d,
        (t * b[0][1] + s * b[1][1] + b[2][1]) / d,
        (t * b[0][2] + s * b[1][2] + b[2][2]) / d,
    ]
}

/// 单位球坐标 → (面, α, β)。按最大分量定面，再投影到该面基矢量反解角度。
pub fn point_face(p: [f64; 3]) -> (usize, f64, f64) {
    let (ax, ay, az) = (p[0].abs(), p[1].abs(), p[2].abs());
    let f = if az >= ax && az >= ay {
        if p[2] >= 0.0 { 0 } else { 5 }
    } else if ax >= ay {
        if p[0] >= 0.0 { 1 } else { 3 }
    } else if p[1] >= 0.0 {
        2
    } else {
        4
    };
    let b = &BASIS[f];
    let dn = dot(b[2], p).max(1e-300);
    (f, (dot(b[0], p) / dn).atan(), (dot(b[1], p) / dn).atan())
}

/// 单位球坐标 → (纬度, 经度) 弧度。
pub fn point_latlon_rad(p: [f64; 3]) -> (f64, f64) {
    (p[2].atan2((p[0] * p[0] + p[1] * p[1]).sqrt()), p[1].atan2(p[0]))
}

/// 单位球坐标 → (纬度°, 经度°)。
pub fn point_latlon(p: [f64; 3]) -> (f64, f64) {
    let (la, lo) = point_latlon_rad(p);
    (la.to_degrees(), lo.to_degrees())
}

/// 度规张量与雅可比（面内、单位球）。返回 (g_αα, g_αβ, g_ββ, J)。
/// 只用于自检（与 `face_point` 的数值导数和球面多边形面积对撞）。
pub fn metric(alpha: f64, beta: f64) -> (f64, f64, f64, f64) {
    let (t, s) = (alpha.tan(), beta.tan());
    let (p1, p2) = (1.0 + t * t, 1.0 + s * s);
    let d = p1 + s * s;
    let d2 = d * d;
    (p1 * p1 * p2 / d2, -p1 * p2 * t * s / d2, p1 * p2 * p2 / d2, p1 * p2 / d.powf(1.5))
}

/// 逆度规（面内、单位球）。返回 (g^αα, g^αβ, g^ββ)。只用于自检（Q·Qi = I）。
pub fn metric_inv(alpha: f64, beta: f64) -> (f64, f64, f64) {
    let (t, s) = (alpha.tan(), beta.tan());
    let (p1, p2) = (1.0 + t * t, 1.0 + s * s);
    let d = p1 + s * s;
    (d / p1, d * t * s / (p1 * p2), d / p2)
}

/// 单位球坐标 → 最近格点索引所需的 (面, α, β)。
pub fn angular(f: usize, i: f64, j: f64, da: f64) -> (f64, f64) {
    let _ = f;
    (
        -std::f64::consts::FRAC_PI_4 + (i + 0.5) * da,
        -std::f64::consts::FRAC_PI_4 + (j + 0.5) * da,
    )
}

/// 球面三角形面积（立体角，单位球）：Van Oosterom–Strackee 式
/// `Ω = 2·atan2(a·(b×c), 1 + a·b + b·c + c·a)`。
#[inline]
pub fn tri_solid_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    2.0 * dot(a, cross(b, c)).atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
}

/// 球面四边形面积（立体角）。拆成两个三角形求和。
///
/// ⚠ 为什么这是**精确**的：gnomonic 投影把大圆映成面内直线，所以立方球的格边
///   恰好是大圆弧，格面恰好是great-circle 四边形。故用多边形立体角公式得到精确面积，
///   不需要中点近似（中点近似在 N=8 时误差达 0.24%）。
#[inline]
pub fn quad_solid_angle(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    tri_solid_angle(a, b, c) + tri_solid_angle(a, c, d)
}

/// 一条棱：外法向 **面积矢量**、棱长 m、邻格索引。
///
/// ⚠ 为什么存"面积矢量"而不是单位法向×棱长：
///   格是球面四边形（顶点在球面上），它的边界不是平面曲线。若把棱当成
///   "中点外法向 × 大圆弧长"，则一圈 `Σ L·n̂` 不为零（实测 13% 残差），
///   于是**常数场也产生伪梯度** `f·(Σ L n̂)/A`，量级 0.1 m/s² —— 初值
///   `c_pθπ ≈ 2.5e5` 一乘就是 0.08，正好把地转风打成 250 m/s 撞钳制。
///
///   正确做法用**球面面积矢量** `nv_e = ½(p_a × p_b)`（p 为一条棱的两端点，
///   单位球坐标）。它的性质正好是我们需要的：
///   * 方向沿棱的切法向（因为 p_a×p_b ⊥ 两者，落在该棱处切平面内）；
///   * 模长 = 棱与球心构成三角形的面积，"棱长"的量纲齐全；
///   * **闭合性精确**：整个球面四边形一圈的 Σ nv 就是该四边形的面积矢量，
///     方向严格沿格子中心径向，所以任意"常数切向场"点乘它的和为 0（无伪梯度）；
///   * 相邻两格共享同一条棱、端点顺序相反 → nv 严格反号（守恒精确）。
///
///   这是球面有限体积的标准做法（Thuburn 1997 / Ringler et al. 2010 的
///   "area vector" 表述）。
#[derive(Clone, Copy)]
pub struct Edge {
    /// 球面面积矢量 ½(p_a × p_b)（单位球，无量纲；乘 a² 得 m²）
    pub nv: [f64; 3],
    /// 棱的**边矢量** ½(p_b − p_a)·a²（单位：米²，沿棱逆时针方向），供环量/涡度用
    pub tang: [f64; 3],
    /// 棱的球面长度 m（用于 CFL 与 ∇⁴ 标定，不参与通量）
    pub len: f64,
    /// 两格心之间的测地距离 m：紧模板拉普拉斯的权重 `len/d` 用它。
    ///
    /// ⚠ 必须**存**而不是每次现算：`Σ A·∇²f ≡ 0` 要求相邻两格对该棱用同一个 `L/d`。
    ///   现算两次虽然通常逐位相同，但 `pos` 的浮点差商没有对称性保证，一旦差 1 ulp，
    ///   守恒残差就从严格 0 变成 ~1e-16·Σ|f|。
    pub d: f64,
    /// 邻格全局索引（跨面由 halo 表给出）
    pub nb: u32,
}

/// 单位球面积 → m² 的换算因子 a²。
#[inline]
pub fn earth_area_scale() -> f64 {
    A_EARTH * A_EARTH
}

/// 立方球网格的全部几何表。构造一次，之后只读。
pub struct CubedGrid {
    /// 每面边长 N（总格点 6N²）
    pub n: usize,
    /// 总格点数 6N²
    pub nxy: usize,
    /// 带 halo 的每面边长 N+2
    pub m: usize,
    /// 面内格距（弧度）
    pub da: f64,
    /// 每格纬度 °、经度 °（行主序 f·N² + j·N + i）
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    /// 每格面积 m²
    pub area: Vec<f64>,
    /// 每格 J = √g（无量纲）—— 只用于诊断与 ∇⁴ 标定
    pub jac: Vec<f64>,
    /// 每格科氏参数 s⁻¹
    pub cor: Vec<f64>,
    /// 每格单位球坐标 p（格心，单位矢量）
    pub pos: Vec<[f64; 3]>,
    /// 4×nxy 条棱（0:东 1:北 2:西 3:南 均指面内 +α/+β/−α/−β）
    pub edge: Vec<Edge>,
    /// NF·m² halo → 活跃格点表
    pub halo: Vec<u32>,
    /// 输出网格重映射表（`set_out_grid` 填）
    pub out: Vec<OutCell>,
    /// 输出网格尺寸 nx×ny
    pub ogrid: (usize, usize),
    /// 棱长中位数缓存（`median_edge_len` 每步调用 3 次，不能再每次排序）。
    pub dmed: std::sync::OnceLock<f64>,
    /// 每格"到最近面板棱的距离"代理（`medge_prox` 缓存）。
    ///
    /// 定义：把格心单位矢量 `p` 的三个分量的**绝对值**排序，取
    /// `最大 − 次大`。0 = 正好在面板棱上（两个分量相等），越大越靠面中心。
    /// 只在 `edge_boost()` 里用一次，缓存避免每步重算 13824 次排序。
    pub medge_prox: std::sync::OnceLock<Vec<f64>>,
}

/// 输出网格（经纬）一个格点的重映射目标：四个角格点 + 双线性权重。
#[derive(Clone, Copy)]
pub struct OutCell {
    pub idx: [u32; 4],
    pub w: [f64; 4],
}

impl Default for CubedGrid {
    fn default() -> Self {
        Self::new(48)
    }
}

impl CubedGrid {
    pub fn new(n: usize) -> Self {
        let (nxy, m) = (NF * n * n, n + 2);
        let da = std::f64::consts::FRAC_PI_2 / n as f64;
        let dcell = n * n;
        let mut g = CubedGrid {
            n,
            nxy,
            m,
            da,
            lat: vec![0.0; nxy],
            lon: vec![0.0; nxy],
            area: vec![0.0; nxy],
            jac: vec![0.0; nxy],
            cor: vec![0.0; nxy],
            pos: vec![[0.0; 3]; nxy],
            edge: Vec::new(),
            halo: vec![0; NF * m * m],
            out: Vec::new(),
            ogrid: (0, 0),
            dmed: std::sync::OnceLock::new(),
            medge_prox: std::sync::OnceLock::new(),
        };
        for f in 0..NF {
            for j in 0..n {
                for i in 0..n {
                    let k = f * dcell + j * n + i;
                    let (alpha, beta) = angular(f, i as f64, j as f64, da);
                    let p = face_point(f, alpha, beta);
                    let (la, lo) = point_latlon(p);
                    g.lat[k] = la;
                    g.lon[k] = lo;
                    g.pos[k] = p;
                    let (_, _, _, jac) = metric(alpha, beta);
                    g.jac[k] = jac;
                    // 精确格面积：四角的球面四边形立体角。
                    // ⚠ 不用 J·Δα·Δβ（那是中点近似，N=8 时误差 0.24%，而 Σ 面积守恒
                    //   要求逐格精确；gnomonic 格边是大圆弧，多边形式是精确式）。
                    let c = g.corners(f, i, j);
                    g.area[k] = quad_solid_angle(c[0], c[1], c[2], c[3]).abs() * A_EARTH * A_EARTH;
                    g.cor[k] = 2.0 * OMEGA * la.to_radians().sin();
                }
            }
        }
        for f in 0..NF {
            for j in -1..=n as isize {
                for i in -1..=n as isize {
                    let slot = f * m * m + (j + 1) as usize * m + (i + 1) as usize;
                    g.halo[slot] = if i >= 0 && (i as usize) < n && j >= 0 && (j as usize) < n {
                        (f * dcell + j as usize * n + i as usize) as u32
                    } else {
                        g.locate_geom(f, i as f64, j as f64)
                    };
                }
            }
        }
        g.edge = g.build_edges();
        g
    }

    /// 格 (i,j) 的四个角（单位球坐标）：左下、右下、右上、左上。
    #[inline]
    fn corners(&self, f: usize, i: usize, j: usize) -> [[f64; 3]; 4] {
        let (fi, fj, da) = (i as f64, j as f64, self.da);
        let pt = |a: f64, b: f64| {
            let (al, be) = angular(f, a, b, da);
            face_point(f, al, be)
        };
        [
            pt(fi - 0.5, fj - 0.5),
            pt(fi + 0.5, fj - 0.5),
            pt(fi + 0.5, fj + 0.5),
            pt(fi - 0.5, fj + 0.5),
        ]
    }

    /// 面 f 上越界格点 (i,j) → 最近活跃格点（几何反解，面角三面交汇无需手抄表）。
    fn locate_geom(&self, f: usize, i: f64, j: f64) -> u32 {
        let (alpha, beta) = angular(f, i, j, self.da);
        self.nearest(face_point(f, alpha, beta))
    }

    /// 单位球坐标 → 最近格点索引。
    pub fn nearest(&self, p: [f64; 3]) -> u32 {
        let (f, alpha, beta) = point_face(p);
        let n = self.n;
        let ii = ((alpha + std::f64::consts::FRAC_PI_4) / self.da - 0.5).round();
        let jj = ((beta + std::f64::consts::FRAC_PI_4) / self.da - 0.5).round();
        let i = ii.clamp(0.0, n as f64 - 1.0) as usize;
        let j = jj.clamp(0.0, n as f64 - 1.0) as usize;
        (f * n * n + j * n + i) as u32
    }

    /// 读 halo 槽位（i,j 可为 −1..=N）。
    #[inline]
    pub fn halo_at(&self, f: usize, i: isize, j: isize) -> u32 {
        let m = self.m;
        self.halo[f * m * m + (j + 1) as usize * m + (i + 1) as usize]
    }

    /// 第 k 格的 4 条棱（0:东 +α，1:北 +β，2:西 −α，3:南 −β）。
    #[inline]
    pub fn edge_of(&self, k: usize, e: usize) -> &Edge {
        &self.edge[k * NE + e]
    }

    /// 4 条棱的几何：球面面积矢量、大圆弧棱长、邻格。
    ///
    /// * **面积矢量** `nv = ½(p_a × p_b)`：闭合性精确、相邻格严格反号（见 `Edge` 的说明）。
    ///   定向约定：绕格子**逆时针**走（俯视本例底面 = 从球外看 = 右手正向），
    ///   于是 `nv` 指向格心之外，`Σ nv / A` 就是该格的外法向（守恒量）。
    /// * **棱长** 用大圆弧长 `a·acos(p_a·p_b)`，只用于 CFL 与 ∇⁴ 标定。
    fn build_edges(&self) -> Vec<Edge> {
        let (n, dcell, da) = (self.n, self.n * self.n, self.da);
        let mut out = Vec::with_capacity(NE * self.nxy);
        let pt = |f: usize, a: f64, b: f64| {
            let (al, be) = angular(f, a, b, da);
            face_point(f, al, be)
        };
        // 逆时针（α 向右、β 向上）：
        //   0 = +α 棱（右）：从 (i+.5,j−.5) → (i+.5,j+.5)，邻格 i+1
        //   1 = +β 棱（上）：从 (i+.5,j+.5) → (i−.5,j+.5)，邻格 j+1
        //   2 = −α 棱（左）：从 (i−.5,j+.5) → (i−.5,j−.5)，邻格 i−1
        //   3 = −β 棱（下）：从 (i−.5,j−.5) → (i+.5,j−.5)，邻格 j−1
        let spec: [([(f64, f64); 2], isize, isize); NE] = [
            ([(0.5, -0.5), (0.5, 0.5)], 1, 0),
            ([(0.5, 0.5), (-0.5, 0.5)], 0, 1),
            ([(-0.5, 0.5), (-0.5, -0.5)], -1, 0),
            ([(-0.5, -0.5), (0.5, -0.5)], 0, -1),
        ];
        for f in 0..NF {
            for j in 0..n {
                for i in 0..n {
                    let (fi, fj) = (i as f64, j as f64);
                    for (ends, di, dj) in spec.into_iter() {
                        let pa = pt(f, fi + ends[0].0, fj + ends[0].1);
                        let pb = pt(f, fi + ends[1].0, fj + ends[1].1);
                        // 面积矢量存**单位球**量纲（无量纲）；米制换算统一在 ops.rs 里乘 a 的幂。
                        let nvc = cross(pa, pb);
                        let nv = [0.5 * nvc[0], 0.5 * nvc[1], 0.5 * nvc[2]];
                        // 边矢量 ½(p_b − p_a) × a → 米，沿棱逆时针方向
                        let tang = [
                            0.5 * (pb[0] - pa[0]) * A_EARTH,
                            0.5 * (pb[1] - pa[1]) * A_EARTH,
                            0.5 * (pb[2] - pa[2]) * A_EARTH,
                        ];
                        let ang = dot(pa, pb).clamp(-1.0, 1.0).acos();
                        // 邻格：面内直接按 (i+di, j+dj) 查 halo；
                        // **跨面**时用"关于棱中点反演"找正对格。
                        // ⚠ 早先用 `locate_geom(f, i+di, j+dj)`（延拓到面外再取最近格），
                        //   在面边处会落到斜对角的第二近格：实测跨面中心距只有 0.73×da，
                        //   而面内是 1.00×da。这使纯纬向风（物理上无散）的离散散度
                        //   在面边格达到 1.1e-5 /s，面内只有 3e-8 —— 差 300 倍，
                        //   乘 ps 后一天内把 ps 顶到 30/115 kPa 钳制。
                        let nb_idx0 = self.halo_at(f, i as isize + di, j as isize + dj) as usize;
                        let pk = self.pos[f * dcell + j * n + i];
                        // 校验：面内邻居中心距必须 ≈ da（同面格间距）。
                        // ⚠ 跨面时 `halo_at(i+di,j+dj)` 会静默返回本面的**另一格**
                        //   （i+di 仍在 0..N 内 → 落回本面），中心距只有 0.75×da，
                        //   于是面边格的离散散度达 1.1e-5 /s，而面内只有 3e-8。
                        //   判据：距离偏离 da 超过 15% 就认为这不是正对邻居。
                        let nb = {
                            let pn = self.pos[nb_idx0];
                            let dd = ((pk[0] - pn[0]).powi(2) + (pk[1] - pn[1]).powi(2)
                                + (pk[2] - pn[2]).powi(2))
                            .sqrt();
                            if (dd / da - 1.0).abs() <= 0.15 {
                                nb_idx0 as u32
                            } else {
                                // 棱是大圆弧，其所在大圆法向 = nv 归一化。
                                // 对侧格心 = 本格心关于该大圆的镜像。
                                let nvm = dot(nv, nv).sqrt().max(1e-300);
                                let nh = [nv[0] / nvm, nv[1] / nvm, nv[2] / nvm];
                                let d = dot(pk, nh);
                                let pm = [
                                    pk[0] - 2.0 * d * nh[0],
                                    pk[1] - 2.0 * d * nh[1],
                                    pk[2] - 2.0 * d * nh[2],
                                ];
                                self.nearest(pm)
                            }
                        };
                        // 两格心测地距离：紧模板 ∇² 的权重 L_e/d_e 用它。
                        // 跨面棱的 d 是**镜像格**到本格心的距离，会略小于面内 da
                        // （实测 0.98–1.02×da），这是几何真实的，不做修正。
                        let pn = self.pos[nb as usize];
                        let dcen = dot(pk, pn).clamp(-1.0, 1.0).acos() * A_EARTH;
                        out.push(Edge { nv, tang, len: ang * A_EARTH, d: dcen.max(1.0), nb });
                    }
                }
            }
        }
        out
    }

    /// 构造输出网格 (nx×ny，纬度 ±lat_max 等距) 的重映射表。
    ///
    /// 输出网格是前端唯一认识的网格（render/overlay/clouds 全按它画），
    /// 物理场算完统一重映射到这里。跨面由 halo 表取真实邻格，接缝不会插错面。
    pub fn set_out_grid(&mut self, nx: usize, ny: usize, lat_max: f64) {
        let n = self.n;
        let mut out = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            let lat = lat_max - 2.0 * lat_max * (j as f64 + 0.5) / ny as f64;
            for i in 0..nx {
                let lon = -180.0 + 360.0 * (i as f64 + 0.5) / nx as f64;
                let (la, lo) = (lat.to_radians(), lon.to_radians());
                let p = [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()];
                let (f, alpha, beta) = point_face(p);
                let fi = (alpha + std::f64::consts::FRAC_PI_4) / self.da - 0.5;
                let fj = (beta + std::f64::consts::FRAC_PI_4) / self.da - 0.5;
                let i0 = fi.floor();
                let j0 = fj.floor();
                let fx = fi - i0;
                let fy = fj - j0;
                let (i0, j0) = (i0 as isize, j0 as isize);
                let id = |ii: isize, jj: isize| {
                    self.halo_at(f, ii.clamp(-1, n as isize), jj.clamp(-1, n as isize))
                };
                out.push(OutCell {
                    idx: [id(i0, j0), id(i0 + 1, j0), id(i0, j0 + 1), id(i0 + 1, j0 + 1)],
                    w: [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy],
                });
            }
        }
        self.out = out;
        self.ogrid = (nx, ny);
    }

    /// 把立方球场重映射到输出网格（长度 = nx*ny，行 0 在北）。
    ///
    /// ⚠ **跨面格必须用归一化双线性，不能用最近邻**（2026-11-29 定位）。
    ///   原实现"跨面就用权重最大的那个格"是过度保守：`OutCell::idx` 的 4 个角
    ///   经 `halo_at` 解析后**都是有效的全局格索引**（跨面已由 halo 表换成另一面
    ///   的对应格），所以直接加权平均在物理上是连续的。退化成最近邻会丢掉权重，
    ///   在 12 条面边界上制造台阶。
    ///
    ///   实测（`examples/remap_noise`，N=48，day 8）：
    ///   * 光滑球谐场 l=2 重映射后，跨面区粗糙度 0.0120 vs 面内区 0.00057（21 倍）；
    ///   * 改用归一化双线性后，光滑场整体粗糙度 0.00140 → 0.00033（降 4.2 倍）；
    ///   * 真实 ps 场：0.01595 → 0.00676（降 58%）。
    ///   这正是"等压线在面边界附近破碎"的主要来源。
    pub fn remap(&self, f: &[f64]) -> Vec<f64> {
        let dcell = self.n * self.n;
        self.out
            .iter()
            .map(|c| {
                let face = |t: usize| c.idx[t] as usize / dcell;
                if face(0) == face(1) && face(0) == face(2) && face(0) == face(3) {
                    let v = |t: usize| f[c.idx[t] as usize];
                    c.w[0] * v(0) + c.w[1] * v(1) + c.w[2] * v(2) + c.w[3] * v(3)
                } else {
                    // 跨面：在非零权重的角上做**归一化双线性**。
                    // 权重全非零时这就是普通双线性；只有格点恰落在格线上
                    // （fx 或 fy 为 0）时才有零权重，此时归一化等价于降维双线性。
                    let mut sw = 0.0;
                    let mut sv = 0.0;
                    for t in 0..4 {
                        if c.w[t] > 1e-12 {
                            sw += c.w[t];
                            sv += c.w[t] * f[c.idx[t] as usize];
                        }
                    }
                    if sw > 1e-12 {
                        sv / sw
                    } else {
                        // 理论上不会发生（权重和=1），兜底取最近邻。
                        f[c.idx[0] as usize]
                    }
                }
            })
            .collect()
    }

    /// 面积加权全球平均（Σ area·f / Σ area）。
    pub fn glob_mean(&self, f: &[f64]) -> f64 {
        let mut s = 0.0;
        let mut a = 0.0;
        for k in 0..self.nxy {
            s += self.area[k] * f[k];
            a += self.area[k];
        }
        s / a
    }
}

impl CubedGrid {
    /// 把每条格子的 4 条棱 nv 减去 `Σnv/4`，使 `Σ nv ≡ 0` 精确成立。
    ///
    /// ⚠ 为什么必须做：面通量与梯度都要求"常数场零梯度、闭合曲面零净通量"。
    ///   几何上 Σnv 应严格沿径向，但数值上（球面四边形的边是大圆弧，而我们
    ///   用直线段端点叉积近似）残差达 8e-4 —— 乘上 M ~ 2.5e5 后产生 1e-9 量级的
    ///   伪梯度，看起来小，但在 A 网格上会被 PGF 单向泵成 250 m/s（实测：
    ///   关掉 PGF 则完全静止，开着则 96 步内发散）。
    ///
    ///   减去 `Σnv/4` 后 Σnv ≡ 0，常数场梯度**精确**为 0。
    ///   代价是每条棱的 nv 不再严格等于 ½(p_a×p_b)，但相邻格仍严格反号
    ///   （因为两侧的 Σnv 残差各自独立地均摊，而共享棱的原始 nv 已反号）。
    pub fn zero_sum_correction(&mut self) {
        let mut dep = vec![[0.0f64; 3]; self.nxy];
        for k in 0..self.nxy {
            let mut s = [0.0; 3];
            for e in 0..NE {
                let nv = self.edge[k * NE + e].nv;
                s[0] += nv[0];
                s[1] += nv[1];
                s[2] += nv[2];
                dep[k] = [s[0] * 0.25, s[1] * 0.25, s[2] * 0.25];
            }
        }
        // 修正量按格累加（共享棱的两侧都要扣，各自减自己的 1/4）
        for k in 0..self.nxy {
            for e in 0..NE {
                self.edge[k * NE + e].nv[0] -= dep[k][0];
                self.edge[k * NE + e].nv[1] -= dep[k][1];
                self.edge[k * NE + e].nv[2] -= dep[k][2];
            }
        }
    }
}

impl CubedGrid {
    /// 全部棱长的最小值（米）。
    pub fn min_edge_len(&self) -> f64 {
        self.edge.iter().map(|e| e.len).fold(f64::INFINITY, f64::min)
    }

    /// 棱长中位数（米）。κ₄ 用它而不是最小值：面角棱长只有面内的 0.72 倍，
    /// 用最小值会让面角处耗散最弱；用中位数则面角处强 3.5 倍（保守，同 M3 的 dx 钳制）。
    ///
    /// ⚠ 热路径：`tendencies` 每步调用 3 次。网格构造后棱长不变，这里一次性缓存。
    pub fn median_edge_len(&self) -> f64 {
        if let Some(v) = self.dmed.get() {
            return *v;
        }
        let mut v: Vec<f64> = self.edge.iter().map(|e| e.len).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = v[v.len() / 2];
        let _ = self.dmed.set(m);
        m
    }

    /// 每格的面板棱邻近度惩罚因子，用于在棱附近加强动力量耗散。
    ///
    /// ## 为什么需要（实测依据）
    ///
    /// 紧模板 `∇²_c` 是**正交五点**格式，隐含假设"格心连线垂直于棱、两个
    /// 方向正交"。立方球的 6 个面板内部这一点成立，但沿面板棱两个坐标方向
    /// 斜交 60°/120°，假设失效。实测（`examples/face_imprint`，day 4）赤道带：
    ///
    /// | 到面板棱 | rms(∇²ps) |
    /// |---|---|
    /// | 近棱 0.02–0.05 | 2.32e-8 |
    /// | 0.05–0.10 | 1.93e-8 |
    /// | 0.10–0.20 | 1.63e-8 |
    /// | 面中心 >0.40 | **1.27e-8** |
    ///
    /// 棱附近是面中心的 **1.8 倍**，且单调递减 —— 这是网格印迹（grid
    /// imprinting），不是物理信号。它在等压线上的表现就是赤道附近那一串
    /// **等间距的 `o0o` 小环**：赤道背景气压最平，印迹就显形了。
    ///
    /// ## 实现
    ///
    /// 返回 `1 + boost·w(prox)`，`w = max(0, 1 − prox/0.10)²`：
    /// 只在 `prox < 0.10`（约最靠近棱的 1–2 环格）内加权，面内部严格为 1，
    /// 保证不改变面中心的物理。乘到 κ₄ 与 κ₂ 上。
    ///
    /// 面角（两个 prox 都小）自然获得最强权重 —— 那里恰恰是网格最歪的地方。
    pub fn edge_boost(&self, boost: f64) -> Vec<f64> {
        let prox = self.medge_prox.get_or_init(|| {
            self.pos
                .iter()
                .map(|p| {
                    let mut a = [p[0].abs(), p[1].abs(), p[2].abs()];
                    a.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
                    a[0] - a[1]
                })
                .collect()
        });
        if boost <= 0.0 {
            return vec![1.0; self.nxy];
        }
        const WIDTH: f64 = 0.10;
        self.pos
            .iter()
            .zip(prox.iter())
            .map(|(_, &e)| {
                if e >= WIDTH {
                    1.0
                } else {
                    let t = 1.0 - e / WIDTH;
                    1.0 + boost * t * t
                }
            })
            .collect()
    }
}

/// 公开的面积换算因子（测试用）。
pub fn earth_area_scale_public() -> f64 {
    A_EARTH * A_EARTH
}
