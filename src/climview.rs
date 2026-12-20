//! 气候界面的配色、图例数据与文案。纯函数，不依赖 egui，无头截图测试与前端共用同一套。

use crate::koppen;
use crate::model::{bilinear, DynCore};
use crate::render::Layer;

/// 按取值分段线性插值的色标。`stops` 必须按取值升序。
fn ramp(stops: &[(f64, [u8; 3])], x: f64) -> [u8; 3] {
    if !x.is_finite() {
        return [60, 60, 66];
    }
    if x <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0);
            let mut c = [0u8; 3];
            for k in 0..3 {
                c[k] = (w[0].1[k] as f64 + (w[1].1[k] as f64 - w[0].1[k] as f64) * t).round() as u8;
            }
            return c;
        }
    }
    stops[stops.len() - 1].1
}

/// 地表气温 °C，-40..40。0°C 附近故意收窄成"淡蓝-白-淡黄"，让冰点线一眼可见。
pub fn t2m_color(t: f64) -> [u8; 3] {
    const S: [(f64, [u8; 3]); 11] = [
        (-40.0, [48, 20, 112]),
        (-25.0, [62, 72, 192]),
        (-10.0, [92, 152, 232]),
        (-1.0, [196, 224, 250]),
        (0.0, [252, 252, 252]),
        (1.0, [255, 236, 176]),
        (10.0, [255, 200, 92]),
        (20.0, [250, 132, 52]),
        (30.0, [218, 52, 40]),
        (40.0, [128, 12, 32]),
        (50.0, [90, 0, 24]),
    ];
    ramp(&S, t)
}

/// 海平面气压 hPa，980..1040，1013 中性灰白。
pub fn slp_color(p: f64) -> [u8; 3] {
    const S: [(f64, [u8; 3]); 7] = [
        (980.0, [112, 44, 152]),
        (995.0, [62, 94, 204]),
        (1006.0, [150, 202, 236]),
        (1013.0, [236, 236, 236]),
        (1020.0, [246, 212, 152]),
        (1030.0, [230, 132, 62]),
        (1040.0, [160, 42, 42]),
    ];
    ramp(&S, p)
}

/// 降水刻度（mm/日）。色标与图例都按"刻度序号"等距排布，等价于近似对数轴。
pub const PRECIP_TICKS: [f64; 7] = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0];

/// 降水 mm/日 → 色标位置 0..1（分段线性，近似对数）。
pub fn precip_pos(p: f64) -> f64 {
    let p = p.clamp(0.0, 30.0);
    for w in PRECIP_TICKS.windows(2).enumerate() {
        let (k, w) = w;
        if p <= w[1] {
            return (k as f64 + (p - w[0]) / (w[1] - w[0])) / 6.0;
        }
    }
    1.0
}

/// 降水：白 → 浅绿 → 青 → 蓝 → 紫，0..30 mm/日。
pub fn precip_color(p: f64) -> [u8; 3] {
    const S: [(f64, [u8; 3]); 7] = [
        (0.0, [244, 242, 232]),
        (1.0 / 6.0, [190, 232, 160]),
        (2.0 / 6.0, [90, 200, 120]),
        (3.0 / 6.0, [40, 184, 188]),
        (4.0 / 6.0, [38, 118, 214]),
        (5.0 / 6.0, [70, 52, 190]),
        (1.0, [140, 30, 160]),
    ];
    if !p.is_finite() {
        return [60, 60, 66];
    }
    ramp(&S, precip_pos(p))
}

/// 云量图层的"卫星底图"：海洋深蓝、陆地暗绿褐，云叠上去才亮。
pub fn sat_ocean(depth_m: f64) -> [u8; 3] {
    let t = (-depth_m / 5000.0).clamp(0.0, 1.0);
    [(12.0 - 6.0 * t) as u8, (34.0 - 14.0 * t) as u8, (74.0 - 28.0 * t) as u8]
}

/// 气候区图层的海洋底色（暗）。
pub const ZONE_OCEAN: [u8; 3] = [14, 20, 34];
/// 气候区图层中"陆地但分区缺失"的底色。
pub const ZONE_NONE: [u8; 3] = [44, 44, 50];

/// 图例描述：色条 + 刻度。`colors` 是均匀取样的色条，`ticks` 是 (色条位置 0..1, 文字)。
pub struct Legend {
    pub title: &'static str,
    pub unit: &'static str,
    pub colors: Vec<[u8; 3]>,
    pub ticks: Vec<(f64, String)>,
}

pub fn legend_for(layer: Layer) -> Option<Legend> {
    const N: usize = 96;
    let bar = |f: &dyn Fn(f64) -> [u8; 3]| -> Vec<[u8; 3]> {
        (0..N).map(|i| f(i as f64 / (N - 1) as f64)).collect()
    };
    match layer {
        Layer::T2m => Some(Legend {
            title: "地表气温",
            unit: "°C",
            colors: bar(&|x| t2m_color(-40.0 + 80.0 * x)),
            ticks: (-4..=4).map(|k| ((k + 4) as f64 / 8.0, format!("{}", k * 10))).collect(),
        }),
        Layer::Slp => Some(Legend {
            title: "海平面气压",
            unit: "hPa",
            colors: bar(&|x| slp_color(980.0 + 60.0 * x)),
            ticks: [980, 995, 1013, 1030, 1040]
                .iter()
                .map(|&v| ((v as f64 - 980.0) / 60.0, format!("{v}")))
                .collect(),
        }),
        Layer::Precip => Some(Legend {
            title: "降水",
            unit: "mm/日",
            colors: bar(&|x| {
                let k = x * 6.0;
                let i = (k.floor() as usize).min(5);
                let p = PRECIP_TICKS[i] + (PRECIP_TICKS[i + 1] - PRECIP_TICKS[i]) * (k - i as f64);
                precip_color(p)
            }),
            ticks: PRECIP_TICKS
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as f64 / 6.0, format!("{v}")))
                .collect(),
        }),
        Layer::Cloud => Some(Legend {
            title: "总云量",
            unit: "%",
            colors: bar(&|x| {
                let v = (30.0 + 225.0 * x) as u8;
                [v, v, v]
            }),
            ticks: [0, 25, 50, 75, 100].iter().map(|&v| (v as f64 / 100.0, format!("{v}"))).collect(),
        }),
        _ => None,
    }
}

/// 北半球季节名。返回 (主名, 说明)。距四个节点 ≤ 12 天时写"附近"，其余写所在区间。
pub fn season_name(day: f64, year_len: f64) -> (String, String) {
    let yl = year_len.max(1.0);
    let q = yl / 4.0;
    let d = day.rem_euclid(yl);
    const POINTS: [&str; 4] = ["春分", "夏至", "秋分", "冬至"];
    const SEASONS: [&str; 4] = ["春季", "夏季", "秋季", "冬季"];
    let nearest = ((d / q).round() as usize) % 4;
    let mut dist = (d - nearest as f64 * q).abs();
    dist = dist.min(yl - dist);
    if dist <= 12.0 {
        return (format!("{}附近", POINTS[nearest]), format!("距{}约 {:.0} 天", POINTS[nearest], dist));
    }
    let k = ((d / q).floor() as usize) % 4;
    (SEASONS[k].to_string(), format!("{} → {}", POINTS[k], POINTS[(k + 1) % 4]))
}

/// 悬停读数的气候行。非气候内核返回 None。
pub fn hover_text(core: &dyn DynCore, lat: f64, lon: f64) -> Option<String> {
    if !core.has_climate() {
        return None;
    }
    let (nx, ny) = (core.nx(), core.ny());
    let la = lat.clamp(-core.lat_max(), core.lat_max());
    let (fi, fj) = (core.fi_of_lon(lon), core.fj_of_lat(la));
    let at = |f: Option<&[f64]>| f.map(|f| bilinear(f, nx, ny, fi, fj));
    let t = at(core.t2m_c())?;
    let p = at(core.slp_hpa())?;
    let pr = at(core.precip_mm_day())?;
    let cl = at(core.cloud_total())?;
    let sn = at(core.snow_ice_cover())?;
    let zone = core.cell_of(la, lon).and_then(|k| core.climate_zone().map(|z| z[k])).unwrap_or(0);
    let land = core.cell_of(la, lon).and_then(|k| core.land_mask().map(|m| m[k] >= 0.5)).unwrap_or(false);
    let zone_txt = if zone != 0 {
        format!("{} {}", koppen::code(zone), koppen::name_zh(zone))
    } else if land {
        "统计中".to_string()
    } else {
        "海洋".to_string()
    };
    Some(format!(
        "气温 {:>5.1}°C   海平面气压 {:>6.1} hPa   降水 {:>4.1} mm/日   云量 {:>3.0}%   积雪/海冰 {:>3.0}%   气候区 {}",
        t,
        p,
        pr,
        cl * 100.0,
        sn * 100.0,
        zone_txt
    ))
}

/// 把分区图向海侧外扩两格（取 8 邻域众数）。柯本分区只覆盖陆地格，
/// 模式格（≈200 km）的陆地边界与 768×384 显示层海岸线对不齐，不外扩的话沿海会露出一圈无色带。
pub fn fill_zones(zone: &[u8], nx: usize, ny: usize) -> Vec<u8> {
    let mut cur = zone.to_vec();
    for _ in 0..2 {
        let src = cur.clone();
        for j in 0..ny {
            for i in 0..nx {
                if src[j * nx + i] != 0 {
                    continue;
                }
                let mut cnt = [0u8; koppen::COUNT as usize + 1];
                for dj in -1i64..=1 {
                    for di in -1i64..=1 {
                        let jj = j as i64 + dj;
                        if (dj == 0 && di == 0) || jj < 0 || jj >= ny as i64 {
                            continue;
                        }
                        let ii = (i as i64 + di).rem_euclid(nx as i64) as usize;
                        cnt[src[jj as usize * nx + ii] as usize] += 1;
                    }
                }
                let (mut best, mut bc) = (0usize, 0u8);
                for z in 1..cnt.len() {
                    if cnt[z] > bc {
                        best = z;
                        bc = cnt[z];
                    }
                }
                cur[j * nx + i] = best as u8;
            }
        }
    }
    cur
}

/// 在连续格点坐标处取分区：四邻格按双线性权重投票，取权重最大者。
/// 直接取最近格会在放大时出现 200 km 的方块台阶，投票后边界是圆滑的。
pub fn sample_zone(zone: &[u8], nx: usize, ny: usize, fi: f64, fj: f64) -> u8 {
    let fj = fj.clamp(0.0, ny as f64 - 1.001);
    let (i0f, j0f) = (fi.floor(), fj.floor());
    let (fx, fy) = (fi - i0f, fj - j0f);
    let i0 = (i0f as i64).rem_euclid(nx as i64) as usize;
    let i1 = (i0 + 1) % nx;
    let j0 = j0f as usize;
    let j1 = (j0 + 1).min(ny - 1);
    let cand = [
        (zone[j0 * nx + i0], (1.0 - fx) * (1.0 - fy)),
        (zone[j0 * nx + i1], fx * (1.0 - fy)),
        (zone[j1 * nx + i0], (1.0 - fx) * fy),
        (zone[j1 * nx + i1], fx * fy),
    ];
    let (mut best, mut bw) = (0u8, -1.0);
    for &(z, _) in &cand {
        // 零（无分区）不参与投票，否则海岸线内侧会被海格的零票吃掉
        if z == 0 {
            continue;
        }
        let w: f64 = cand.iter().filter(|c| c.0 == z).map(|c| c.1).sum();
        if w > bw {
            best = z;
            bw = w;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormaps_have_visible_landmarks() {
        // 0°C 必须是近白，且与 ±3°C 明显区分
        let z = t2m_color(0.0);
        assert!(z.iter().all(|&c| c > 240));
        let (a, b) = (t2m_color(-3.0), t2m_color(3.0));
        assert!(a[0] < 215 && b[2] < 215, "冰点两侧应明显偏冷 / 偏暖: {a:?} {b:?}");
        assert!(t2m_color(-40.0)[2] > t2m_color(-40.0)[0]);
        assert!(t2m_color(40.0)[0] > t2m_color(40.0)[2]);
        // 1013 hPa 是近灰白，低压偏蓝紫，高压偏橙红
        let n = slp_color(1013.0);
        assert!(n.iter().all(|&c| c > 225));
        assert!(slp_color(985.0)[2] > slp_color(985.0)[0]);
        assert!(slp_color(1035.0)[0] > slp_color(1035.0)[2]);
        // 降水：0 近白，30 紫，并且单调不回头（序号等距的近似对数轴）
        assert!(precip_color(0.0).iter().all(|&c| c > 225));
        assert!(precip_color(30.0)[0] > 100 && precip_color(30.0)[1] < 60);
        assert!(precip_pos(1.0) < precip_pos(2.0) && precip_pos(20.0) < precip_pos(30.0));
        assert!((precip_pos(5.0) - 3.0 / 6.0).abs() < 1e-12);
        assert_eq!(precip_color(f64::NAN), [60, 60, 66]);
    }

    #[test]
    fn legends_cover_climate_layers_only() {
        for l in [Layer::T2m, Layer::Slp, Layer::Precip, Layer::Cloud] {
            let g = legend_for(l).unwrap();
            assert!(g.colors.len() > 10 && g.ticks.len() >= 5);
            assert!(g.ticks.iter().all(|t| (0.0..=1.0).contains(&t.0)));
        }
        assert!(legend_for(Layer::Terrain).is_none());
        assert!(legend_for(Layer::Climate).is_none());
    }

    #[test]
    fn season_names_follow_the_year() {
        assert_eq!(season_name(0.0, 365.0).0, "春分附近");
        assert_eq!(season_name(91.0, 365.0).0, "夏至附近");
        assert_eq!(season_name(183.0, 365.0).0, "秋分附近");
        assert_eq!(season_name(274.0, 365.0).0, "冬至附近");
        assert_eq!(season_name(360.0, 365.0).0, "春分附近", "年末靠近下一个春分");
        assert_eq!(season_name(45.0, 365.0).0, "春季");
        assert_eq!(season_name(137.0, 365.0).0, "夏季");
        assert_eq!(season_name(228.0, 365.0).0, "秋季");
        assert_eq!(season_name(320.0, 365.0).0, "冬季");
    }

    #[test]
    fn zone_fill_and_vote() {
        let (nx, ny) = (8, 5);
        let mut z = vec![0u8; nx * ny];
        z[2 * nx + 3] = 7;
        z[2 * nx + 4] = 7;
        let f = fill_zones(&z, nx, ny);
        assert_eq!(f[2 * nx + 2], 7, "紧邻陆地的海格被外扩");
        assert_eq!(f[2 * nx + 5], 7);
        assert_eq!(f[0], 0, "远处仍为 0");
        // 经度周期：最右列陆地能外扩到最左列
        let mut z = vec![0u8; nx * ny];
        z[2 * nx + 7] = 3;
        assert_eq!(fill_zones(&z, nx, ny)[2 * nx], 3);
        // 投票：两邻格同码时压过另一邻格；零不参与投票
        let mut z = vec![0u8; nx * ny];
        z[nx + 1] = 5;
        z[nx + 2] = 9;
        assert_eq!(sample_zone(&z, nx, ny, 1.2, 1.0), 5);
        assert_eq!(sample_zone(&z, nx, ny, 1.8, 1.0), 9);
        assert_eq!(sample_zone(&z, nx, ny, 5.5, 3.5), 0);
    }
}
