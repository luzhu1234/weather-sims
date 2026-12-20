//! 3D Perlin 噪声 + fBm / ridged 变体。
//! 用 3D 噪声在球面上取样，可避免等距圆柱投影的接缝与极区畸变。

pub struct Noise {
    perm: [u8; 512],
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        let mut p = [0u8; 256];
        for (i, v) in p.iter_mut().enumerate() {
            *v = i as u8;
        }
        // splitmix64 + Fisher-Yates
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        for i in (1..256).rev() {
            let j = (next() % ((i + 1) as u64)) as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Noise { perm }
    }

    #[inline]
    fn fade(t: f64) -> f64 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    #[inline]
    fn grad3(hash: u8, x: f64, y: f64, z: f64) -> f64 {
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 {
            y
        } else if h == 12 || h == 14 {
            x
        } else {
            z
        };
        let a = if (h & 1) == 0 { u } else { -u };
        let b = if (h & 2) == 0 { v } else { -v };
        a + b
    }

    /// 经典 Perlin 3D，输出约 [-1, 1]
    pub fn noise3(&self, x: f64, y: f64, z: f64) -> f64 {
        let xi = x.floor() as i64 & 255;
        let yi = y.floor() as i64 & 255;
        let zi = z.floor() as i64 & 255;
        let xf = x - x.floor();
        let yf = y - y.floor();
        let zf = z - z.floor();
        let u = Self::fade(xf);
        let v = Self::fade(yf);
        let w = Self::fade(zf);

        // 标准 Perlin 索引链：perm 长 512，故 X+1 / A+1 均合法
        let p = &self.perm;
        let x0 = xi as usize;
        let y0 = yi as usize;
        let z0 = zi as usize;

        let a = p[x0] as usize + y0;
        let b = p[x0 + 1] as usize + y0;
        let aa = p[a] as usize + z0;
        let ab = p[a + 1] as usize + z0;
        let ba = p[b] as usize + z0;
        let bb = p[b + 1] as usize + z0;

        let n000 = Self::grad3(p[aa], xf, yf, zf);
        let n100 = Self::grad3(p[ba], xf - 1.0, yf, zf);
        let n010 = Self::grad3(p[ab], xf, yf - 1.0, zf);
        let n110 = Self::grad3(p[bb], xf - 1.0, yf - 1.0, zf);
        let n001 = Self::grad3(p[aa + 1], xf, yf, zf - 1.0);
        let n101 = Self::grad3(p[ba + 1], xf - 1.0, yf, zf - 1.0);
        let n011 = Self::grad3(p[ab + 1], xf, yf - 1.0, zf - 1.0);
        let n111 = Self::grad3(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0);

        let m00 = lerp(n000, n100, u);
        let m10 = lerp(n010, n110, u);
        let m01 = lerp(n001, n101, u);
        let m11 = lerp(n011, n111, u);
        let s0 = lerp(m00, m10, v);
        let s1 = lerp(m01, m11, v);

        lerp(s0, s1, w) * 1.15
    }

    /// 分形叠加，返回约 [-1, 1]
    pub fn fbm3(&self, x: f64, y: f64, z: f64, octaves: u32, lac: f64, gain: f64) -> f64 {
        let mut amp = 1.0;
        let mut freq = 1.0;
        let mut sum = 0.0;
        let mut norm = 0.0;
        for _ in 0..octaves {
            sum += amp * self.noise3(x * freq, y * freq, z * freq);
            norm += amp;
            amp *= gain;
            freq *= lac;
        }
        sum / norm
    }

    /// 山脊化噪声：1-|n| 叠加，产生山脉状锐利脊线，返回 [0,1]
    pub fn ridged3(&self, x: f64, y: f64, z: f64, octaves: u32, lac: f64, gain: f64) -> f64 {
        let mut amp = 1.0;
        let mut freq = 1.0;
        let mut sum = 0.0;
        let mut norm = 0.0;
        for _ in 0..octaves {
            let n = 1.0 - self.noise3(x * freq, y * freq, z * freq).abs();
            sum += amp * n * n;
            norm += amp;
            amp *= gain;
            freq *= lac;
        }
        sum / norm
    }
}

#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}
