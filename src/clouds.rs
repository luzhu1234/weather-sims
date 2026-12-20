//! 真实云渲染：低/中/高云量（192×96）× 球面程序化分形噪声 → 云不透明度。
//!
//! 不把格点云量直接放大成色块：云量只决定"这一片天空多大比例被云盖住"，
//! 云的形状（团块 + 丝缕）来自烘焙好的球面噪声，两者经阈值函数结合。
//!   * 噪声在单位球面上取样（3D 值噪声 fBm），经纬度柱面图上没有接缝；
//!   * 噪声做直方图均衡成近似均匀分布，于是"云量 c"恰好对应"约 c 的面积被云覆盖"；
//!   * 高云用 z 方向压缩的脊状噪声，沿纬向拉成丝缕；
//!   * 漂移：噪声按纬向平均风平移，两个错开半周期的相位交叉淡入淡出，位移有界、不会越拉越长。
//! 烘焙只做一次；云合成只在云场刷新批次变化时重做（缓存）；屏幕采样每次重绘做一遍双线性。

use crate::model::DynCore;
use crate::render::Camera;
use crate::terrain::LAT_MAX;
use std::sync::OnceLock;

/// 云图分辨率：与显示层同为等距圆柱、纬度 ±80°，每格约 0.234°。
pub const CW: usize = 1536;
pub const CH: usize = 768;
/// 漂移交叉淡入淡出的周期（模式日）。周期越长，两个相位在淡入淡出中点的错位越大、细节越糊。
const DRIFT_PERIOD: f64 = 4.0;
/// 云随风漂移的速度占真实风的比例：取小，漂移只是"活着"的暗示，不是气象内容。
/// 两个相位的错位 = 速率 × 周期 / 2。15 m/s 西风在 45° 约 16°/日，所以 0.08 会错位十几个纹素、
/// 把团块边缘抹成重影（关掉漂移对照后确认）；0.02 + 上限 0.6 把错位压在 1–5 个纹素。
const DRIFT_SCALE: f64 = 0.02;
/// 漂移速率上限 °/日
const DRIFT_MAX: f64 = 0.6;
/// 中云噪声相对低云噪声的经向错位（占整圈比例），让两层云形状不重合。
const MID_OFFSET: f64 = 0.37;

// ---------- 值噪声 ----------

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343)
        ^ (y as u32).wrapping_mul(0xD816_3841)
        ^ (z as u32).wrapping_mul(0xCB1A_B31F)
        ^ seed.wrapping_mul(0x9E37_79B9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.0
}

#[inline]
fn vnoise(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let (xf, yf, zf) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = (xf as i32, yf as i32, zf as i32);
    let fade = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v, w) = (fade(x - xf), fade(y - yf), fade(z - zf));
    let c = |dx, dy, dz| hash3(xi + dx, yi + dy, zi + dz, seed);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = l(c(0, 0, 0), c(1, 0, 0), u);
    let x10 = l(c(0, 1, 0), c(1, 1, 0), u);
    let x01 = l(c(0, 0, 1), c(1, 0, 1), u);
    let x11 = l(c(0, 1, 1), c(1, 1, 1), u);
    l(l(x00, x10, v), l(x01, x11, v), w)
}

/// 每个八度错开偏移并换种子：不错开的话各八度的格点重合，值噪声会沿坐标轴出现重复的方格纹。
fn fbm(p: [f32; 3], octaves: u32, seed: u32) -> f32 {
    let (mut a, mut f, mut s, mut n) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for o in 0..octaves {
        let off = o as f32 * 17.31;
        s += a * vnoise(p[0] * f + off, p[1] * f - off * 0.7, p[2] * f + off * 1.3, seed + o);
        n += a;
        a *= 0.52;
        f *= 2.03;
    }
    s / n
}

/// 低/中云的团块噪声：先做一次低频域扭曲，团块边缘才有卷曲感。
fn blob_noise(p: [f32; 3]) -> f32 {
    let q = [p[0] * 3.0, p[1] * 3.0, p[2] * 3.0];
    let w = |k: f32| vnoise(q[0] * 0.7 + k, q[1] * 0.7 - k, q[2] * 0.7 + 2.0 * k, 91) - 0.5;
    let qw = [q[0] + 1.1 * w(0.0), q[1] + 1.1 * w(31.7), q[2] + 1.1 * w(63.1)];
    // 5 个八度：第 6 个八度在 CW×CH 纹理上只有约 2.6 个纹素宽，低于奈奎斯特，混叠成噪点
    fbm(qw, 5, 7)
}

/// 高云的丝缕噪声：z（南北向）方向频率放大 3 倍，特征沿纬向拉长；脊状变换 1-|2n-1| 给出细线。
/// 最细八度在赤道的 z 向波长必须 ≥ 约 5 个纹素：z 向纹素间距 = 0.0036·cos(lat)，
/// 基频 6、4 个八度（6/12/24/48 周/单位）刚好满足；拉伸比 4.5 + 5 个八度时最细一层只有 1.4 纹素，
/// 采样不足，在海面上混叠成一道道横向划痕。
fn cirrus_noise(p: [f32; 3]) -> f32 {
    let q = [p[0] * 2.0, p[1] * 2.0, p[2] * 6.0];
    let w = |k: f32| vnoise(q[0] * 0.5 + k, q[1] * 0.5, q[2] * 0.25 - k, 77) - 0.5;
    let qw = [q[0] + 0.8 * w(0.0), q[1] + 0.8 * w(19.3), q[2] + 1.2 * w(41.9)];
    let (mut a, mut f, mut s, mut n) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for o in 0..4u32 {
        let off = o as f32 * 13.7;
        let v = vnoise(qw[0] * f + off, qw[1] * f - off, qw[2] * f + off * 0.5, 301 + o);
        let r = 1.0 - (2.0 * v - 1.0).abs();
        s += a * r * r;
        n += a;
        a *= 0.55;
        f *= 2.0;
    }
    s / n
}

/// 按行并行：data 视作 row_len 一行，f(行号, 该行切片)。
fn par_rows<T: Send>(data: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = data.len() / row_len.max(1);
    if rows == 0 {
        return;
    }
    let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).clamp(1, 8);
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, chunk) in data.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (r, row) in chunk.chunks_mut(row_len).enumerate() {
                    f(ci * per + r, row);
                }
            });
        }
    });
}

/// 直方图均衡成近似均匀分布 [0,1]：这样"云量 c"阈值化后覆盖面积就是 c，与噪声的原始分布无关。
fn equalize(v: &mut [f32]) {
    const B: usize = 4096;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for &x in v.iter() {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let scale = (B as f32 - 1.0) / (hi - lo).max(1e-9);
    let bin = |x: f32| (((x - lo) * scale) as usize).min(B - 1);
    let mut hist = vec![0u32; B];
    for &x in v.iter() {
        hist[bin(x)] += 1;
    }
    // 取箱中点的秩，均衡后均值才是 0.5 而不是偏向一侧
    let (mut acc, n) = (0u64, v.len() as f32);
    let mut cdf = vec![0f32; B];
    for b in 0..B {
        cdf[b] = (acc as f32 + 0.5 * hist[b] as f32) / n;
        acc += hist[b] as u64;
    }
    for x in v.iter_mut() {
        *x = cdf[bin(*x)];
    }
}

/// 烘焙好的两张噪声图（均匀分布 [0,1]），行 0 在北。
pub struct Noise {
    pub blob: Vec<f32>,
    pub cirrus: Vec<f32>,
}

impl Noise {
    fn bake() -> Self {
        let mut blob = vec![0f32; CW * CH];
        let mut cirrus = vec![0f32; CW * CH];
        // 在单位球面上取样：经度周期天然无缝，高纬也不会被柱面投影拉伸
        let point = |i: usize, j: usize| -> [f32; 3] {
            let lon = (-180.0 + (i as f64 + 0.5) * 360.0 / CW as f64).to_radians();
            let lat = (LAT_MAX - (j as f64 + 0.5) * 2.0 * LAT_MAX / CH as f64).to_radians();
            [(lat.cos() * lon.cos()) as f32, (lat.cos() * lon.sin()) as f32, lat.sin() as f32]
        };
        par_rows(&mut blob, CW, |j, row| {
            for (i, o) in row.iter_mut().enumerate() {
                *o = blob_noise(point(i, j));
            }
        });
        par_rows(&mut cirrus, CW, |j, row| {
            for (i, o) in row.iter_mut().enumerate() {
                *o = cirrus_noise(point(i, j));
            }
        });
        equalize(&mut blob);
        equalize(&mut cirrus);
        Self { blob, cirrus }
    }
}

static NOISE: OnceLock<Noise> = OnceLock::new();

/// 全局只烘焙一次（约 0.3–1 s，多线程）。
pub fn noise() -> &'static Noise {
    NOISE.get_or_init(Noise::bake)
}

// ---------- 云合成 ----------

/// 云的 RGBA 纹理（非预乘 alpha），CW×CH，等距圆柱 ±80°，行 0 在北。
pub struct CloudMap {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Catmull-Rom 四点权重
#[inline]
fn cr_w(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// 软边半宽（噪声值域 0..1 内）
const E: f32 = 0.12;

/// 窗口 [thr-E, thr+E] 的 smoothstep 作用在均匀分布 u 上的平均不透明度（解析积分）。
fn mean_alpha(thr: f64) -> f64 {
    let (w, a) = (2.0 * E as f64, thr - E as f64);
    // smoothstep 的原函数：t≤0 为 0，0..1 为 t³-t⁴/2，t>1 为 0.5+(t-1)
    let h = |t: f64| {
        if t <= 0.0 {
            0.0
        } else if t <= 1.0 {
            t * t * t - 0.5 * t * t * t * t
        } else {
            t - 0.5
        }
    };
    w * (h((1.0 - a) / w) - h(-a / w))
}

/// 云量 c → 阈值 thr，使得平均不透明度恰为 c。
/// 不能用线性映射：软边窗口在两端会伸出 [0,1]，线性映射只在 c=0.5 处面积正确，
/// c=0.1 时云面积只剩 0.4%。查表在首次使用时用二分法反解 mean_alpha。
fn threshold_for(c: f32) -> f32 {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    const N: usize = 256;
    let lut = LUT.get_or_init(|| {
        (0..=N)
            .map(|k| {
                let target = k as f64 / N as f64;
                // mean_alpha 随 thr 单调递减：thr=-E 时为 1，thr=1+E 时为 0
                let (mut lo, mut hi) = (-(E as f64), 1.0 + E as f64);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if mean_alpha(mid) > target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (0.5 * (lo + hi)) as f32
            })
            .collect()
    });
    let x = c.clamp(0.0, 1.0) * N as f32;
    let k = (x.floor() as usize).min(N - 1);
    lut[k] + (lut[k + 1] - lut[k]) * (x - k as f32)
}

/// 云量 c、噪声 u(均匀 [0,1]) → 不透明度。
/// c=0 时恰好一点云都没有，c=1 时恰好全覆盖；中间任意 c，平均不透明度等于 c。
#[inline]
fn cloud_alpha(c: f32, u: f32) -> f32 {
    let thr = threshold_for(c);
    smoothstep(thr - E, thr + E, u)
}

/// 在噪声图第 j 行、浮点列 x 处取值（经向周期，线性插值）。
#[inline]
fn noise_at(n: &[f32], j: usize, x: f32) -> f32 {
    let xf = x.floor();
    let t = x - xf;
    let i0 = (xf as i64).rem_euclid(CW as i64) as usize;
    let i1 = (i0 + 1) % CW;
    let r = &n[j * CW..(j + 1) * CW];
    r[i0] + (r[i1] - r[i0]) * t
}

struct RowInfo {
    r: [usize; 4],
    w: [f32; 4],
    /// 该纬度的云漂移速率（云图纹素 / 模式日，东向为正）
    drift_texels: f32,
}

/// 低/中/高云量 + 风场 + 时间 → 云 RGBA 纹理。云场未提供时返回 None。
/// 耗时约 50–150 ms（多线程），只应在云场刷新批次变化时调用。
pub fn compose(core: &dyn DynCore) -> Option<CloudMap> {
    let [low, mid, high] = core.cloud_low_mid_high()?;
    let (nx, ny) = (core.nx(), core.ny());
    let n = nx * ny;
    if low.len() < n || mid.len() < n || high.len() < n || ny < 2 {
        return None;
    }
    let nz = noise();
    let u = core.wind_u();

    // 各模式行的纬向平均风 → 漂移速率（°/日）。两遍 [1,2,1] 平滑：相邻行速率差太大会把云撕成横条。
    let mut rate: Vec<f64> = (0..ny)
        .map(|j| {
            let (mut s, mut c) = (0.0f64, 0.0f64);
            for &v in &u[j * nx..(j + 1) * nx] {
                if v.is_finite() {
                    s += v;
                    c += 1.0;
                }
            }
            let cl = core.lat_row(j).to_radians().cos().max(0.17);
            let deg_day = (s / c.max(1.0) * 86400.0 / (crate::model::barotropic::R_EARTH * cl)).to_degrees();
            (deg_day * DRIFT_SCALE).clamp(-DRIFT_MAX, DRIFT_MAX)
        })
        .collect();
    for _ in 0..2 {
        let src = rate.clone();
        for j in 0..ny {
            let (a, b) = (src[j.saturating_sub(1)], src[(j + 1).min(ny - 1)]);
            rate[j] = 0.25 * a + 0.5 * src[j] + 0.25 * b;
        }
    }

    // 云图行 → 模式行插值信息
    let rows: Vec<RowInfo> = (0..CH)
        .map(|j| {
            let lat = LAT_MAX - (j as f64 + 0.5) * 2.0 * LAT_MAX / CH as f64;
            let fj = core.fj_of_lat(lat).clamp(0.0, ny as f64 - 1.001);
            let (j0, fy) = (fj.floor() as i64, (fj - fj.floor()) as f32);
            let r = [-1i64, 0, 1, 2].map(|d| (j0 + d).clamp(0, ny as i64 - 1) as usize);
            let rt = rate[j0 as usize] * (1.0 - fy as f64) + rate[(j0 as usize + 1).min(ny - 1)] * fy as f64;
            RowInfo { r, w: cr_w(fy), drift_texels: (rt * CW as f64 / 360.0) as f32 }
        })
        .collect();
    let cols: Vec<([usize; 4], [f32; 4])> = (0..CW)
        .map(|i| {
            let lon = -180.0 + (i as f64 + 0.5) * 360.0 / CW as f64;
            let fi = core.fi_of_lon(lon);
            let (i0, fx) = (fi.floor() as i64, (fi - fi.floor()) as f32);
            ([-1i64, 0, 1, 2].map(|d| (i0 + d).rem_euclid(nx as i64) as usize), cr_w(fx))
        })
        .collect();

    // 两个错开半周期的相位，权重为三角波，和恒为 1；各相位在自己权重为 0 的时刻回绕，所以看不到跳变
    let t = core.time_days();
    let ph_a = (t / DRIFT_PERIOD).rem_euclid(1.0);
    let ph_b = (ph_a + 0.5).rem_euclid(1.0);
    let (wa, wb) = ((1.0 - (2.0 * ph_a - 1.0).abs()) as f32, (1.0 - (2.0 * ph_b - 1.0).abs()) as f32);

    // 第一遍：每个纹素的 (不透明度, 云顶起伏)。起伏取噪声值本身而不是阈值化后的厚度：
    // 阴天大面积 α≈1，厚度会整片饱和成平板，噪声值才保留云顶的凹凸。
    let mut ab = vec![[0f32; 2]; CW * CH];
    par_rows(&mut ab, CW, |j, out| {
        let ri = &rows[j];
        let da = ri.drift_texels * (DRIFT_PERIOD * (ph_a - 0.5)) as f32;
        let db = ri.drift_texels * (DRIFT_PERIOD * (ph_b - 0.5)) as f32;
        let cover = |f: &[f64], c: &([usize; 4], [f32; 4])| -> f32 {
            let mut s = 0.0f32;
            for (r, wr) in ri.r.iter().zip(ri.w) {
                let mut h = 0.0f32;
                for (i, wc) in c.0.iter().zip(c.1) {
                    h += wc * f[r * nx + i] as f32;
                }
                s += wr * h;
            }
            s.clamp(0.0, 1.0)
        };
        for (i, o) in out.iter_mut().enumerate() {
            let c = &cols[i];
            let (cl, cm, ch) = (cover(low, c), cover(mid, c), cover(high, c));
            if cl < 0.004 && cm < 0.004 && ch < 0.004 {
                continue;
            }
            let layer = |cv: f32, nz: &[f32], shift: f32| -> (f32, f32) {
                if cv < 0.004 {
                    return (0.0, 0.0);
                }
                let (u1, u2) = (noise_at(nz, j, i as f32 - da + shift), noise_at(nz, j, i as f32 - db + shift));
                (wa * cloud_alpha(cv, u1) + wb * cloud_alpha(cv, u2), wa * u1 + wb * u2)
            };
            let (al, dl) = layer(cl, &nz.blob, 0.0);
            let (am, dm) = layer(cm, &nz.blob, MID_OFFSET as f32 * CW as f32);
            let (ah, dh) = layer(ch, &nz.cirrus, 0.0);
            let ah = ah * 0.8;
            let a = 1.0 - (1.0 - al) * (1.0 - am) * (1.0 - ah);
            // 起伏按各层可见度加权：低云盖在最上面（从上往下看），卷云最薄，权重最小
            let (wl, wm, wh) = (al, am * 0.8, ah * 0.4);
            let detail = (wl * dl + wm * dm + wh * dh) / (wl + wm + wh + 1e-6);
            *o = [a, detail];
        }
    });

    // 第二遍：高度场 0.35+0.65·起伏 的梯度做浮雕光照（光从西北来）。
    // 云顶高处白，凹处与背光面带灰蓝，于是整片阴天也有明暗，而不是一块灰白平板。
    let mut rgba = vec![0u8; CW * CH * 4];
    let hgt = |i: i64, j: i64| -> f32 {
        let v = ab[(j.clamp(0, CH as i64 - 1) as usize) * CW + i.rem_euclid(CW as i64) as usize];
        // 不乘 α：云边缘 α 从 0 陡升到 1，乘进去会把边缘当成陡坡，描出一圈浮雕黑边
        0.35 + 0.65 * v[1]
    };
    par_rows(&mut rgba, CW * 4, |j, row| {
        for i in 0..CW {
            let v = ab[j * CW + i];
            if v[0] < 0.003 {
                continue;
            }
            let (ii, jj) = (i as i64, j as i64);
            // 高度向东南升高 = 坡面朝西北 = 迎光：亮
            let lit = 1.2 * ((hgt(ii + 2, jj) - hgt(ii - 2, jj)) + (hgt(ii, jj + 2) - hgt(ii, jj - 2)));
            let shade = (0.75 * (1.0 - v[1]) - lit).clamp(0.0, 0.8);
            let (white, shadow) = ([248.0f32, 250.0, 253.0], [128.0f32, 144.0, 172.0]);
            for c in 0..3 {
                row[i * 4 + c] = (white[c] + (shadow[c] - white[c]) * shade) as u8;
            }
            row[i * 4 + 3] = (v[0].min(0.96) * 255.0) as u8;
        }
    });
    Some(CloudMap { w: CW, h: CH, rgba })
}

/// 把云纹理按相机投影叠到 RGBA 缓冲区上（逐像素双线性，预乘 alpha 采样避免透明边缘发黑）。
/// `opacity` 乘在云不透明度上，用来整体调淡。
pub fn apply_clouds(buf: &mut [u8], w: usize, h: usize, cam: &Camera, map: &CloudMap, opacity: f32) {
    let (cx, cy) = (w as f64 * 0.5, h as f64 * 0.5);
    // 列：像素 → 云图浮点列（经向周期）
    let xs: Vec<(usize, usize, f32)> = (0..w)
        .map(|px| {
            let lon = cam.lon_at(px as f64, cx);
            let x = (lon + 180.0) / 360.0 * map.w as f64 - 0.5;
            let i0 = (x.floor() as i64).rem_euclid(map.w as i64) as usize;
            (i0, (i0 + 1) % map.w, (x - x.floor()) as f32)
        })
        .collect();
    let ys: Vec<Option<(usize, usize, f32)>> = (0..h)
        .map(|py| {
            let lat = cam.lat_at(py as f64, cy);
            if lat.abs() > LAT_MAX {
                return None;
            }
            let y = ((LAT_MAX - lat) / (2.0 * LAT_MAX) * map.h as f64 - 0.5).clamp(0.0, map.h as f64 - 1.001);
            let j0 = y.floor() as usize;
            Some((j0, j0 + 1, (y - y.floor()) as f32))
        })
        .collect();
    let (mw, src) = (map.w, &map.rgba);
    par_rows(buf, w * 4, |py, row| {
        let Some((j0, j1, fy)) = ys[py] else { return };
        for (px, &(i0, i1, fx)) in xs.iter().enumerate() {
            let tap = |j: usize, i: usize| -> [f32; 4] {
                let o = (j * mw + i) * 4;
                let a = src[o + 3] as f32 / 255.0;
                [src[o] as f32 * a, src[o + 1] as f32 * a, src[o + 2] as f32 * a, a]
            };
            let (a, b, c, d) = (tap(j0, i0), tap(j0, i1), tap(j1, i0), tap(j1, i1));
            let mut m = [0f32; 4];
            for k in 0..4 {
                let top = a[k] + (b[k] - a[k]) * fx;
                let bot = c[k] + (d[k] - c[k]) * fx;
                m[k] = top + (bot - top) * fy;
            }
            let alpha = m[3] * opacity;
            if alpha < 0.002 {
                continue;
            }
            // m[0..3] 已是 色×α 的预乘值；还原成色后乘 opacity 再混合
            let inv = 1.0 / m[3].max(1e-6);
            let o = px * 4;
            for k in 0..3 {
                let cloud = m[k] * inv;
                row[o + k] = (row[o + k] as f32 * (1.0 - alpha) + cloud * alpha) as u8;
            }
        }
    });
}

/// 云纹理缓存：同一批次（epoch）+ 同一内核代（core_gen）内复用。
#[derive(Default)]
pub struct CloudCache {
    map: Option<CloudMap>,
    key: Option<(i64, u32)>,
}

impl CloudCache {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn invalidate(&mut self) {
        self.key = None;
    }
    /// 批次变化时重做云纹理；内核没有云场则清空。
    pub fn update(&mut self, core: &dyn DynCore, epoch: i64, core_gen: u32) -> Option<&CloudMap> {
        if self.key != Some((epoch, core_gen)) {
            self.map = compose(core);
            self.key = Some((epoch, core_gen));
        }
        self.map.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_uniform_and_seamless() {
        let n = noise();
        for f in [&n.blob, &n.cirrus] {
            let mean = f.iter().map(|&x| x as f64).sum::<f64>() / f.len() as f64;
            assert!((mean - 0.5).abs() < 0.01, "均衡后均值应≈0.5: {mean}");
            let below = f.iter().filter(|&&x| x < 0.25).count() as f64 / f.len() as f64;
            assert!((below - 0.25).abs() < 0.02, "25 分位应≈0.25: {below}");
        }
        // 经度接缝：最右列与最左列的差不应大于列间典型差的数倍
        let seam: f64 = (0..CH).map(|j| (n.blob[j * CW + CW - 1] - n.blob[j * CW]).abs() as f64).sum();
        let typical: f64 = (0..CH).map(|j| (n.blob[j * CW + 700] - n.blob[j * CW + 701]).abs() as f64).sum();
        assert!(seam < typical * 2.5, "接缝处有明显跳变: seam {seam} typical {typical}");
    }

    #[test]
    fn alpha_threshold_matches_requested_coverage() {
        // 噪声均匀分布时，云量 c 的平均不透明度就是 c；两端必须干净地到 0 和 1
        for &c in &[0.0f32, 0.1, 0.3, 0.5, 0.8, 1.0] {
            let n = 4000;
            let mean: f32 = (0..n).map(|k| cloud_alpha(c, (k as f32 + 0.5) / n as f32)).sum::<f32>() / n as f32;
            assert!((mean - c).abs() < 0.03, "c={c} 平均不透明度 {mean}");
        }
        assert!(cloud_alpha(0.0, 1.0) < 1e-6, "晴空不得残留云");
        assert!(cloud_alpha(1.0, 0.0) > 0.999, "全阴不得有窟窿");
    }

    #[test]
    fn apply_blends_over_base() {
        let (w, h) = (16, 8);
        let cam = Camera::fit(w, h);
        let mk = |a: u8| CloudMap { w: 4, h: 4, rgba: [250u8, 250, 250, a].repeat(16) };
        let mut buf = [10u8, 20, 30, 255].repeat(w * h);
        apply_clouds(&mut buf, w, h, &cam, &mk(0), 1.0);
        assert_eq!(&buf[..4], &[10, 20, 30, 255], "全透明云图不改动底图");
        apply_clouds(&mut buf, w, h, &cam, &mk(255), 1.0);
        let mid = (h / 2 * w + w / 2) * 4;
        assert!(buf[mid] > 240 && buf[mid + 1] > 240, "不透明白云应盖住底图: {:?}", &buf[mid..mid + 4]);
        assert_eq!(buf[mid + 3], 255, "alpha 通道保持 255");
        // ±80° 之外没有云：相机中心放在 79°N、1 px/度，第 0 行约 83°N 不动，中心行有云
        let mut buf = [10u8, 20, 30, 255].repeat(w * h);
        let cam = Camera { lon: 0.0, lat: 79.0, ppd: 1.0 };
        apply_clouds(&mut buf, w, h, &cam, &mk(255), 1.0);
        assert_eq!(&buf[..4], &[10, 20, 30, 255], "80°N 以北不应有云");
        assert!(buf[mid] > 240, "中心行（79°N）应有云");
    }
}
