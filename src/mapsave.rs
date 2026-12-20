//! 地图存档：地形 + 大气状态 + 气候统计 + 相机/界面参数，存成一个二进制文件。
//!
//! 设计取舍：
//! * **二进制**，不用 JSON —— 显示层高程 768×384 f32 约 1.2 MB，
//!   3D 预报场另有 12 层 × 18432 × 5 个 f64 约 8.8 MB；JSON 会膨胀十几倍。
//! * 带**魔数 + 版本号 + CRC32**，读坏文件不 panic，只返回错误。
//! * 存**演化出来的状态**（模式时间、预报场、陆面、气候月统计、柯本分区），
//!   这样重进可以直接接着跑（用户要求"下次重进可以直接重建"）。
//!   不存能从参数重算的派生量（静力位势、诊断场、工作区），读回后第一步自带重算。
//!
//! 文件布局（小端）：
//! ```text
//! magic  : 8 字节  b"WXOPSAVE"
//! version: u32     （2 = 含大气状态）
//! 尺寸    : w,h,mw,mh, nx,ny, NL  —— 7×u32
//! elev    : w*h  f32
//! 相机    : lon,lat,ppd  3×f64
//! 参数    : brush_deg f64, brush_m f32, gwd f64
//! 开关    : layer u8, 4×bool(u8), overlay u32
//! 种子    : u64
//! -- 内核状态（has_core 为真时才有）--
//! has_core: u8
//! t_days  : f64
//! u,v,th,qq: 4×(NL*nx*ny) f64
//! ps      : nx*ny f64
//! p_ema,c_ema: 2×(nx*ny) f64
//! sfc     : nx*ny × { land u8, ts,ti,ice,soil,snow f64 }
//! clim    : mon_t,mon_p (2×(nx*ny*12) f32) + filled u16 + cur u32 + zone (nx*ny) u8
//! crc32   : u32（对前面所有字节）
//! ```

use std::io;
use std::path::Path;

use crate::model::{CoreState, SfcState};
use crate::terrain::Terrain;

const MAGIC: &[u8; 8] = b"WXOPSAVE";
/// 存档版本。3 = 内核状态段显式记录输出网格格数 `nout`（立方球内核下 `nout ≠ nxy`）。
/// 4 = 内核状态段在 `sfc` 之后增加深层水温 `ocean_deep_t`（两层海洋）。
const VERSION: u32 = 4;

/// 存档内容（与 UI 无关，方便测试）。
#[derive(Clone, Debug, PartialEq)]
pub struct MapSave {
    pub seed: u64,
    pub w: usize,
    pub h: usize,
    pub mw: usize,
    pub mh: usize,
    pub elev: Vec<f32>,
    pub cam_lon: f64,
    pub cam_lat: f64,
    pub cam_ppd: f64,
    pub brush_deg: f64,
    pub brush_m: f32,
    pub gwd: f64,
    pub layer: u8,
    pub show_wind: bool,
    pub show_cloud: bool,
    pub show_grid: bool,
    pub cloud_overlay: bool,
    pub overlay_mask: u32,
    /// 内核状态（模式时间、预报场、陆面、气候统计）。不支持存档的内核为 None。
    pub core: Option<CoreState>,
}

impl MapSave {
    /// 从地形 / 相机 / 参数打包（不含内核状态）。
    #[allow(clippy::too_many_arguments)]
    pub fn capture(
        terrain: &Terrain,
        seed: u64,
        cam: (f64, f64, f64),
        brush: (f64, f32),
        gwd: f64,
        layer: u8,
        flags: (bool, bool, bool, bool),
        overlay_mask: u32,
    ) -> Self {
        Self {
            seed,
            w: terrain.w,
            h: terrain.h,
            mw: terrain.mw,
            mh: terrain.mh,
            elev: terrain.elev.clone(),
            cam_lon: cam.0,
            cam_lat: cam.1,
            cam_ppd: cam.2,
            brush_deg: brush.0,
            brush_m: brush.1,
            gwd,
            layer,
            show_wind: flags.0,
            show_cloud: flags.1,
            show_grid: flags.2,
            cloud_overlay: flags.3,
            overlay_mask,
            core: None,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::with_capacity(64 + self.elev.len() * 4);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        for v in [self.w, self.h, self.mw, self.mh] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for &e in &self.elev {
            b.extend_from_slice(&e.to_le_bytes());
        }
        for v in [self.cam_lon, self.cam_lat, self.cam_ppd, self.brush_deg, self.gwd] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.brush_m.to_le_bytes());
        b.push(self.layer);
        for f in [self.show_wind, self.show_cloud, self.show_grid, self.cloud_overlay] {
            b.push(f as u8);
        }
        b.extend_from_slice(&self.overlay_mask.to_le_bytes());
        b.extend_from_slice(&self.seed.to_le_bytes());

        // ---- 内核状态 ----
        match &self.core {
            None => b.push(0),
            Some(c) => {
                b.push(1);
                b.extend_from_slice(&c.t_days.to_le_bytes());
                let n3 = c.u.len();
                let nxy = c.ps.len();
                // 输出网格格数（气候统计场与 clim_zone 用的是它，与立方球 nxy 不同）
                let nout = if nxy > 0 { c.clim_zone.len() } else { 0 };
                b.extend_from_slice(&(n3 as u32).to_le_bytes());
                b.extend_from_slice(&(nxy as u32).to_le_bytes());
                b.extend_from_slice(&(nout as u32).to_le_bytes());
                for arr in [&c.u, &c.v, &c.th, &c.qq] {
                    for &v in arr {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for arr in [&c.ps, &c.p_ema, &c.c_ema] {
                    for &v in arr {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for s in &c.sfc {
                    b.push(s.land as u8);
                    for v in [s.ts, s.ti, s.ice, s.soil, s.snow] {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                // VERSION 4：深层水温。长度 0（空）是合法的——读档侧会补初始值。
                b.extend_from_slice(&(c.ocean_deep_t.len() as u32).to_le_bytes());
                for &v in &c.ocean_deep_t {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &c.clim_mon_t {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &c.clim_mon_p {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b.extend_from_slice(&c.clim_filled.to_le_bytes());
                b.extend_from_slice(&(c.clim_cur as u32).to_le_bytes());
                b.extend_from_slice(&c.clim_zone);
            }
        }

        let crc = crc32(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if b.len() < 8 + 4 + 16 + 4 {
            return Err(bad("文件太短"));
        }
        if &b[0..8] != MAGIC {
            return Err(bad("不是 WX-OPS 存档（魔数不匹配）"));
        }
        // ⚠ 顺序：先看版本，再校验 CRC。
        //   反过来的话，版本不符时会先报"存档损坏"，用户拿不到"版本不兼容"这个有用信息
        //   （测试 rejects_bad_version 就是在守这条）。
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if ver != VERSION {
            return Err(bad(&format!("存档版本 {ver} 与本程序 {VERSION} 不兼容")));
        }
        let body = &b[..b.len() - 4];
        let want = u32::from_le_bytes(b[b.len() - 4..].try_into().unwrap());
        if crc32(body) != want {
            return Err(bad("存档损坏（CRC 不匹配）"));
        }

        let mut p = 12usize;
        let mut u32at = |p: &mut usize| -> u32 {
            let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        };
        let (w, h, mw, mh) = (
            u32at(&mut p) as usize,
            u32at(&mut p) as usize,
            u32at(&mut p) as usize,
            u32at(&mut p) as usize,
        );
        if w == 0 || h == 0 || w * h > 8192 * 8192 || mw * mh > 1 << 22 {
            return Err(bad("存档里的尺寸不合理"));
        }
        let need = p + w * h * 4 + 5 * 8 + 4 + 6 + 4 + 8;
        if b.len() < need {
            return Err(bad("存档长度不足"));
        }
        let mut elev = Vec::with_capacity(w * h);
        for _ in 0..w * h {
            elev.push(f32::from_le_bytes(b[p..p + 4].try_into().unwrap()));
            p += 4;
        }
        let mut f64at = |p: &mut usize| -> f64 {
            let v = f64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        };
        let cam_lon = f64at(&mut p);
        let cam_lat = f64at(&mut p);
        let cam_ppd = f64at(&mut p);
        let brush_deg = f64at(&mut p);
        let gwd = f64at(&mut p);
        let brush_m = f32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        p += 4;
        let layer = b[p];
        p += 1;
        let (show_wind, show_cloud, show_grid, cloud_overlay) =
            (b[p] != 0, b[p + 1] != 0, b[p + 2] != 0, b[p + 3] != 0);
        p += 4;
        let overlay_mask = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        p += 4;
        let seed = u64::from_le_bytes(b[p..p + 8].try_into().unwrap());
        p += 8;

        // ---- 内核状态 ----
        let core = if p < b.len() - 4 && b[p] != 0 {
            p += 1;
            let t_days = f64at(&mut p);
            let n3 = u32at(&mut p) as usize;
            let nxy = u32at(&mut p) as usize;
            // 输出网格格数：气候统计场（nout*12）与 clim_zone（nout）用它。
            // VERSION 3 起显式记录，不再假设 = nxy（立方球内核下两者不同）。
            let nout = if VERSION >= 3 { u32at(&mut p) as usize } else { nxy };
            if n3 > 64 * 1024 * 1024 || nxy > 4 * 1024 * 1024 || nout > 4 * 1024 * 1024 {
                return Err(bad("内核场尺寸不合理"));
            }
            let mut take_f64 = |n: usize, p: &mut usize| -> io::Result<Vec<f64>> {
                if *p + n * 8 > b.len() {
                    return Err(bad("内核场数据被截断"));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(f64::from_le_bytes(b[*p..*p + 8].try_into().unwrap()));
                    *p += 8;
                }
                Ok(v)
            };
            let u = take_f64(n3, &mut p)?;
            let v = take_f64(n3, &mut p)?;
            let th = take_f64(n3, &mut p)?;
            let qq = take_f64(n3, &mut p)?;
            let ps = take_f64(nxy, &mut p)?;
            let p_ema = take_f64(nxy, &mut p)?;
            let c_ema = take_f64(nxy, &mut p)?;
            let mut sfc = Vec::with_capacity(nxy);
            for _ in 0..nxy {
                let land = b[p] != 0;
                p += 1;
                sfc.push(SfcState {
                    land,
                    ts: f64at(&mut p),
                    ti: f64at(&mut p),
                    ice: f64at(&mut p),
                    soil: f64at(&mut p),
                    snow: f64at(&mut p),
                });
            }
            // VERSION 4：深层水温（长度前缀 + f64 数组）
            let nd = if p + 4 <= b.len() - 4 {
                u32at(&mut p) as usize
            } else {
                0
            };
            if nd > 4 * 1024 * 1024 {
                return Err(bad("深层水温长度不合理"));
            }
            let ocean_deep_t = take_f64(nd, &mut p)?;
            let nm = nout * 12;
            if p + nm * 4 * 2 + 2 + 4 + nout > b.len() {
                return Err(bad("气候统计被截断"));
            }
            let mut f32s = |n: usize, p: &mut usize| -> Vec<f32> {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(f32::from_le_bytes(b[*p..*p + 4].try_into().unwrap()));
                    *p += 4;
                }
                v
            };
            let clim_mon_t = f32s(nm, &mut p);
            let clim_mon_p = f32s(nm, &mut p);
            let clim_filled = u16::from_le_bytes(b[p..p + 2].try_into().unwrap());
            p += 2;
            let clim_cur = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let clim_zone = b[p..p + nout].to_vec();
            Some(CoreState {
                t_days,
                u,
                v,
                th,
                qq,
                ps,
                p_ema,
                c_ema,
                sfc,
                ocean_deep_t,
                clim_mon_t,
                clim_mon_p,
                clim_filled,
                clim_zone,
                clim_cur,
            })
        } else {
            None
        };

        Ok(Self {
            seed,
            w,
            h,
            mw,
            mh,
            elev,
            cam_lon,
            cam_lat,
            cam_ppd,
            brush_deg,
            brush_m,
            gwd,
            layer,
            show_wind,
            show_cloud,
            show_grid,
            cloud_overlay,
            overlay_mask,
            core,
        })
    }

    /// 写回地形（重新做聚合，保证 mean/std/land_frac 与 elev 自洽）。
    pub fn into_terrain(&self) -> Terrain {
        let mut t = Terrain::new(self.w, self.h, self.mw, self.mh);
        t.elev.copy_from_slice(&self.elev);
        t.aggregate_public();
        t
    }
}

/// 保存到文件。
pub fn save(path: &Path, s: &MapSave) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    std::fs::write(path, s.encode())
}

/// 从文件读取。
pub fn load(path: &Path) -> io::Result<MapSave> {
    let b = std::fs::read(path)?;
    MapSave::decode(&b)
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &byte in data {
        c ^= byte as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> MapSave {
        let mut t = Terrain::new(8, 4, 4, 2);
        for (i, e) in t.elev.iter_mut().enumerate() {
            *e = i as f32 * 12.5 - 30.0;
        }
        t.aggregate_public();
        MapSave::capture(
            &t,
            42,
            (12.5, -30.0, 4.2),
            (6.0, 25.0),
            1.3,
            3,
            (true, false, true, false),
            0b1011,
        )
    }

    /// 带内核状态的样本：2×2 网格，便于手算长度。
    fn sample_with_core(nxy: usize, n3: usize) -> MapSave {
        let mut s = sample();
        s.core = Some(CoreState {
            t_days: 123.75,
            u: (0..n3).map(|i| i as f64 * 0.5).collect(),
            v: (0..n3).map(|i| i as f64 * -0.25).collect(),
            th: (0..n3).map(|i| 300.0 + i as f64).collect(),
            qq: vec![0.001; n3],
            ps: vec![101325.0; nxy],
            p_ema: vec![1.5; nxy],
            c_ema: vec![0.3; nxy],
            sfc: vec![
                SfcState { land: true, ts: 280.0, ti: 270.0, ice: 0.0, soil: 40.0, snow: 0.0 },
                SfcState { land: false, ts: 290.0, ti: 268.0, ice: 2.5, soil: 0.0, snow: 1.0 },
            ]
            .into_iter()
            .cycle()
            .take(nxy)
            .collect(),
            ocean_deep_t: (0..nxy).map(|i| 276.0 + i as f64 * 0.5).collect(),
            clim_mon_t: (0..nxy * 12).map(|i| i as f32).collect(),
            clim_mon_p: (0..nxy * 12).map(|i| i as f32 * 0.1).collect(),
            clim_filled: 0b0000_1011_0011,
            clim_zone: (0..nxy).map(|i| (i % 30) as u8 + 1).collect(),
            clim_cur: 7,
        });
        s
    }

    #[test]
    fn roundtrip_preserves_everything() {
        let s = sample();
        let back = MapSave::decode(&s.encode()).expect("解码应成功");
        assert_eq!(s, back);
        let t = back.into_terrain();
        assert_eq!(t.elev, s.elev);
        assert!(t.mean.iter().any(|&v| v != 0.0), "聚合应被重新算出来");
    }

    #[test]
    fn roundtrip_keeps_core_state() {
        let s = sample_with_core(4, 12);
        let back = MapSave::decode(&s.encode()).expect("解码应成功");
        assert_eq!(s, back, "内核状态必须逐位还原");
        let c = back.core.expect("应有内核状态");
        assert_eq!(c.t_days, 123.75);
        assert_eq!(c.clim_filled, 0b0000_1011_0011);
        assert_eq!(c.clim_cur, 7);
        assert_eq!(c.clim_zone.len(), 4);
    }

    #[test]
    fn core_state_is_optional() {
        let s = sample();
        assert!(s.core.is_none());
        let back = MapSave::decode(&s.encode()).unwrap();
        assert!(back.core.is_none(), "没有内核状态的存档读回仍是 None");
    }

    #[test]
    fn rejects_foreign_file() {
        let mut b = sample_with_core(4, 12).encode();
        b[0] = b'X';
        assert!(MapSave::decode(&b).is_err(), "魔数不对必须报错");
    }

    #[test]
    fn rejects_corruption() {
        let mut b = sample_with_core(4, 12).encode();
        let n = b.len();
        b[n / 2] ^= 0xFF; // 破坏一个字节
        assert!(MapSave::decode(&b).is_err(), "CRC 不匹配必须报错");
    }

    #[test]
    fn rejects_bad_version() {
        let mut b = sample().encode();
        b[8..12].copy_from_slice(&999u32.to_le_bytes());
        let err = MapSave::decode(&b).unwrap_err();
        assert!(err.to_string().contains("版本"), "错误信息要提到版本: {err}");
    }
}
