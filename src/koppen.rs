//! 柯本-盖格气候分类（Peel et al. 2007 阈值）。纯函数，无状态。
//!
//! 接口（已冻结，内核与前端都依赖它）：
//!   * `COUNT`：气候区总数，代码取值 1..=COUNT，0 表示无（海洋或统计未满一年）。
//!   * `classify`：12 个月月均气温 °C、月降水 mm、纬度 → 代码。
//!   * `code` / `name_zh` / `color`：代码 → 柯本字母 / 中文名 / 图例颜色。

pub const COUNT: u8 = 30;

/// 代码顺序即 1..=30 的编号，改动会破坏内核与前端的约定。
/// 本实现把 As 并入 Aw（Peel 2007 本身没有 As）。
const CODES: [&str; COUNT as usize] = [
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa",
    "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc",
    "Dfd", "ET", "EF",
];

const NAMES_ZH: [&str; COUNT as usize] = [
    "热带雨林气候",
    "热带季风气候",
    "热带草原气候",
    "热带沙漠气候",
    "温带沙漠气候",
    "热带半干旱气候",
    "温带半干旱气候",
    "地中海炎夏气候",
    "地中海暖夏气候",
    "地中海凉夏气候",
    "温带冬干炎夏气候",
    "温带冬干暖夏气候",
    "温带冬干凉夏气候",
    "温带湿润亚热带气候",
    "温带海洋性气候",
    "温带海洋性凉夏气候",
    "冷温带夏干炎夏气候",
    "冷温带夏干暖夏气候",
    "冷温带夏干凉夏气候",
    "冷温带夏干极寒气候",
    "冷温带冬干炎夏气候",
    "冷温带冬干暖夏气候",
    "冷温带冬干凉夏气候",
    "冷温带冬干极寒气候",
    "湿润大陆性炎夏气候",
    "湿润大陆性暖夏气候",
    "亚寒带针叶林气候",
    "亚寒带极寒气候",
    "苔原气候",
    "冰原气候",
];

/// 通行柯本配色（Wikipedia / Beck et al. 2018 地图色板）。
const COLORS: [[u8; 3]; COUNT as usize] = [
    [0, 0, 255],     // Af
    [0, 120, 255],   // Am
    [70, 170, 250],  // Aw
    [255, 0, 0],     // BWh
    [255, 150, 150], // BWk
    [245, 165, 0],   // BSh
    [255, 220, 100], // BSk
    [255, 255, 0],   // Csa
    [200, 200, 0],   // Csb
    [150, 150, 0],   // Csc
    [150, 255, 150], // Cwa
    [100, 200, 100], // Cwb
    [50, 150, 50],   // Cwc
    [200, 255, 80],  // Cfa
    [100, 255, 80],  // Cfb
    [50, 200, 0],    // Cfc
    [255, 0, 255],   // Dsa
    [200, 0, 200],   // Dsb
    [150, 50, 150],  // Dsc
    [150, 100, 150], // Dsd
    [170, 175, 255], // Dwa
    [90, 120, 220],  // Dwb
    [75, 80, 180],   // Dwc
    [50, 0, 135],    // Dwd
    [0, 255, 255],   // Dfa
    [55, 200, 255],  // Dfb
    [0, 125, 125],   // Dfc
    [0, 70, 95],     // Dfd
    [178, 178, 178], // ET
    [102, 102, 102], // EF
];

/// 柯本字母，如 "Af" "BWh" "Cfb" "ET"。0 返回 "--"。
pub fn code(z: u8) -> &'static str {
    if (1..=COUNT).contains(&z) { CODES[z as usize - 1] } else { "--" }
}

/// 中文名，如 "热带雨林气候"。
pub fn name_zh(z: u8) -> &'static str {
    if (1..=COUNT).contains(&z) { NAMES_ZH[z as usize - 1] } else { "无" }
}

/// 图例颜色 RGB（沿用通行的柯本配色）。
pub fn color(z: u8) -> [u8; 3] {
    if (1..=COUNT).contains(&z) { COLORS[z as usize - 1] } else { [0, 0, 0] }
}

fn find(letters: &[u8]) -> u8 {
    CODES
        .iter()
        .position(|c| c.as_bytes() == letters)
        .map(|i| i as u8 + 1)
        .unwrap_or(0)
}

/// 12 个月（按 1..12 月顺序）的月均气温 °C 与月降水量 mm，纬度（度，北正）→ 气候区代码 1..=COUNT。
/// 南半球夏季为 10–3 月，北半球为 4–9 月（用纬度符号决定哪半年算"夏半年"）。
/// 含非有限值时返回 0。
pub fn classify(t_month_c: &[f64; 12], p_month_mm: &[f64; 12], lat_deg: f64) -> u8 {
    if t_month_c.iter().chain(p_month_mm.iter()).any(|v| !v.is_finite()) {
        return 0;
    }
    let north = lat_deg >= 0.0;
    // 夏半年的月序号（0 = 1 月）
    let summer: [usize; 6] = if north { [3, 4, 5, 6, 7, 8] } else { [9, 10, 11, 0, 1, 2] };
    let is_summer = |m: usize| summer.contains(&m);

    let p: Vec<f64> = p_month_mm.iter().map(|v| v.max(0.0)).collect();
    let map: f64 = p.iter().sum();
    let mat = t_month_c.iter().sum::<f64>() / 12.0;
    let t_hot = t_month_c.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let t_cold = t_month_c.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_dry = p.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_mon10 = t_month_c.iter().filter(|&&t| t > 10.0).count();

    let (mut ps_dry, mut ps_wet, mut pw_dry, mut pw_wet) =
        (f64::INFINITY, 0.0f64, f64::INFINITY, 0.0f64);
    let mut p_winter = 0.0;
    for m in 0..12 {
        if is_summer(m) {
            ps_dry = ps_dry.min(p[m]);
            ps_wet = ps_wet.max(p[m]);
        } else {
            pw_dry = pw_dry.min(p[m]);
            pw_wet = pw_wet.max(p[m]);
            p_winter += p[m];
        }
    }

    // E 先于 B 判定：Peel 表里 B 在前，但极地低降水站（南极高原、北极海岸）
    // 用 B 的阈值会误判成沙漠，实用上 Thot≤10 一律归 E。
    if t_hot <= 10.0 {
        return if t_hot >= 0.0 { find(b"ET") } else { find(b"EF") };
    }

    // 干旱阈值：70% 以上降水落在冬半年取 2T，落在夏半年取 2T+28，其余 2T+14
    let p_th = if map > 0.0 && p_winter >= 0.7 * map {
        2.0 * mat
    } else if map > 0.0 && p_winter <= 0.3 * map {
        2.0 * mat + 28.0
    } else {
        2.0 * mat + 14.0
    };
    // B 必须先于 A 判定：热带沙漠与热带草原的最冷月都 ≥18°C，只能靠降水量区分
    if map < 10.0 * p_th {
        let desert = map < 5.0 * p_th;
        let hot = mat >= 18.0;
        return match (desert, hot) {
            (true, true) => find(b"BWh"),
            (true, false) => find(b"BWk"),
            (false, true) => find(b"BSh"),
            (false, false) => find(b"BSk"),
        };
    }

    if t_cold >= 18.0 {
        return if p_dry >= 60.0 {
            find(b"Af")
        } else if p_dry >= 100.0 - map / 25.0 {
            find(b"Am")
        } else {
            find(b"Aw")
        };
    }

    // C / D：第二字母（降水型）
    let dry_summer = ps_dry < 40.0 && ps_dry < pw_wet / 3.0;
    let dry_winter = pw_dry < ps_wet / 10.0;
    let second = if dry_summer {
        b's'
    } else if dry_winter {
        b'w'
    } else {
        b'f'
    };
    let first = if t_cold > 0.0 { b'C' } else { b'D' };
    // 第三字母（热量型）；d（Tcold<-38）优先于 c，且只有 D 才有
    let third = if t_hot >= 22.0 {
        b'a'
    } else if t_mon10 >= 4 {
        b'b'
    } else if first == b'D' && t_cold < -38.0 {
        b'd'
    } else {
        b'c'
    };
    find(&[first, second, third])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zone(t: [f64; 12], p: [f64; 12], lat: f64) -> &'static str {
        code(classify(&t, &p, lat))
    }

    #[test]
    fn tables_are_consistent() {
        assert_eq!(code(1), "Af");
        assert_eq!(code(COUNT), "EF");
        assert_eq!(code(0), "--");
        assert_eq!(code(COUNT + 1), "--");
        for a in 1..=COUNT {
            assert!(!name_zh(a).is_empty() && name_zh(a) != "无");
            assert_ne!(color(a), [0, 0, 0], "{} 颜色不能是黑色（黑色留给无数据）", code(a));
            for b in a + 1..=COUNT {
                assert_ne!(code(a), code(b));
                assert_ne!(name_zh(a), name_zh(b), "{} 与 {} 中文名重复", code(a), code(b));
                assert_ne!(color(a), color(b), "{} 与 {} 颜色重复", code(a), code(b));
            }
        }
    }

    #[test]
    fn non_finite_input_gives_zero() {
        let mut t = [10.0; 12];
        t[3] = f64::NAN;
        assert_eq!(classify(&t, &[50.0; 12], 40.0), 0);
    }

    #[test]
    fn tropical_stations() {
        // 新加坡 Af
        let t = [26.8, 27.2, 27.7, 28.0, 28.2, 28.3, 28.0, 27.9, 27.8, 27.7, 27.1, 26.7];
        let p = [243.0, 160.0, 170.0, 177.0, 172.0, 162.0, 158.0, 176.0, 170.0, 193.0, 255.0, 269.0];
        assert_eq!(zone(t, p, 1.3), "Af");
        // 孟买：雨季集中、旱季近零，Peel 阈值下是 Aw（Am 需要最干月 ≥ 100-MAP/25）
        let t = [24.8, 25.5, 27.7, 29.6, 30.8, 29.2, 27.7, 27.3, 27.5, 28.5, 27.2, 25.5];
        let p = [1.0, 1.0, 0.0, 0.0, 11.0, 530.0, 710.0, 440.0, 310.0, 90.0, 20.0, 2.0];
        assert_eq!(zone(t, p, 19.1), "Aw");
        // 迈阿密 Am：最干月 50 mm ≥ 100-1548/25
        let t = [20.0, 21.0, 22.3, 24.1, 26.2, 27.8, 28.7, 28.8, 28.1, 26.2, 23.5, 21.1];
        let p = [50.0, 57.0, 59.0, 90.0, 136.0, 235.0, 164.0, 218.0, 238.0, 164.0, 85.0, 52.0];
        assert_eq!(zone(t, p, 25.8), "Am");
        // 达尔文（南半球）Aw：旱季在 4–9 月
        let t = [29.3, 29.0, 29.4, 29.8, 28.4, 26.7, 25.9, 26.8, 28.5, 30.0, 30.4, 29.9];
        let p = [427.0, 372.0, 318.0, 100.0, 21.0, 2.0, 1.0, 6.0, 15.0, 54.0, 123.0, 245.0];
        assert_eq!(zone(t, p, -12.4), "Aw");
    }

    #[test]
    fn arid_stations() {
        // 撒哈拉 BWh
        let t = [13.0, 15.5, 19.0, 23.0, 28.0, 33.0, 36.0, 35.0, 31.0, 25.0, 18.0, 14.0];
        let p = [2.0, 1.0, 2.0, 2.0, 3.0, 2.0, 2.0, 5.0, 3.0, 3.0, 2.0, 2.0];
        assert_eq!(zone(t, p, 23.0), "BWh");
        // 敦煌 BWk
        let t = [-9.0, -3.5, 5.0, 13.5, 20.0, 24.5, 26.0, 24.0, 17.5, 9.0, 0.0, -7.0];
        let p = [1.0, 1.0, 2.0, 1.0, 2.0, 5.0, 9.0, 5.0, 3.0, 1.0, 1.0, 0.0];
        assert_eq!(zone(t, p, 40.1), "BWk");
        // 乌兰巴托 BSk（冬干夏雨，阈值取 2T+28）
        let t = [-22.0, -17.0, -7.0, 2.0, 10.0, 16.0, 18.5, 16.5, 9.5, 0.0, -11.0, -19.0];
        let p = [1.0, 1.0, 3.0, 5.0, 10.0, 28.0, 70.0, 60.0, 30.0, 7.0, 3.0, 2.0];
        assert_eq!(zone(t, p, 47.9), "BSk");
        // 达喀尔 BSh：最冷月 ≥18°C，必须先判 B 再判 A，否则会误成 Aw
        let t = [24.2, 24.0, 24.3, 24.3, 25.6, 27.5, 28.2, 28.2, 28.7, 28.8, 27.4, 25.2];
        let p = [0.0, 0.0, 0.0, 0.0, 1.0, 20.0, 90.0, 250.0, 190.0, 60.0, 5.0, 1.0];
        assert_eq!(zone(t, p, 14.7), "BSh");
    }

    #[test]
    fn temperate_stations() {
        // 伦敦 Cfb
        let t = [5.2, 5.3, 7.6, 9.9, 13.3, 16.5, 18.7, 18.4, 15.5, 12.0, 8.1, 5.6];
        let p = [55.0, 41.0, 42.0, 44.0, 49.0, 45.0, 45.0, 49.0, 49.0, 69.0, 59.0, 55.0];
        assert_eq!(zone(t, p, 51.5), "Cfb");
        // 罗马（地中海）Csa
        let t = [7.5, 8.5, 11.0, 14.0, 18.5, 22.5, 25.5, 25.5, 21.5, 17.0, 12.0, 8.5];
        let p = [70.0, 70.0, 60.0, 70.0, 50.0, 35.0, 15.0, 20.0, 70.0, 110.0, 110.0, 80.0];
        assert_eq!(zone(t, p, 41.9), "Csa");
        // 旧金山 Csb
        let t = [10.7, 12.2, 12.9, 13.9, 15.2, 16.4, 17.0, 17.5, 18.2, 17.4, 14.3, 11.1];
        let p = [112.0, 98.0, 82.0, 38.0, 19.0, 5.0, 0.0, 1.0, 3.0, 26.0, 59.0, 98.0];
        assert_eq!(zone(t, p, 37.8), "Csb");
        // 香港 Cwa
        let t = [16.3, 16.9, 19.3, 23.0, 26.2, 28.1, 28.8, 28.6, 27.8, 25.5, 21.9, 17.9];
        let p = [33.0, 55.0, 79.0, 160.0, 295.0, 485.0, 385.0, 380.0, 335.0, 120.0, 35.0, 28.0];
        assert_eq!(zone(t, p, 22.3), "Cwa");
        // 悉尼（南半球）Cfa
        let t = [23.0, 23.0, 21.8, 19.0, 16.0, 13.5, 12.5, 13.5, 15.8, 18.2, 20.0, 22.0];
        let p = [103.0, 118.0, 130.0, 126.0, 120.0, 131.0, 98.0, 80.0, 69.0, 77.0, 83.0, 78.0];
        assert_eq!(zone(t, p, -33.9), "Cfa");
    }

    #[test]
    fn southern_hemisphere_season_flip() {
        // 珀斯：夏（10–3 月）干、冬（4–9 月）湿 → Csa；同一组数据放到北半球就不是地中海型
        let t = [24.3, 24.9, 23.0, 19.9, 16.5, 14.3, 13.4, 13.7, 14.8, 17.0, 20.0, 22.5];
        let p = [8.0, 13.0, 15.0, 41.0, 107.0, 170.0, 163.0, 126.0, 87.0, 45.0, 22.0, 14.0];
        assert_eq!(zone(t, p, -32.0), "Csa");
        assert_ne!(zone(t, p, 32.0), "Csa");
    }

    #[test]
    fn continental_and_polar_stations() {
        // 莫斯科 Dfb
        let t = [-6.5, -6.7, -1.0, 6.7, 13.3, 17.2, 19.2, 17.1, 11.3, 5.3, -1.1, -5.3];
        let p = [52.0, 44.0, 33.0, 38.0, 52.0, 80.0, 85.0, 78.0, 73.0, 68.0, 63.0, 54.0];
        assert_eq!(zone(t, p, 55.8), "Dfb");
        // 北京 Dwa
        let t = [-3.1, 0.3, 6.7, 14.6, 20.6, 24.7, 26.5, 25.4, 20.5, 13.3, 4.9, -1.2];
        let p = [3.0, 5.0, 9.0, 22.0, 34.0, 78.0, 200.0, 180.0, 52.0, 22.0, 10.0, 3.0];
        assert_eq!(zone(t, p, 39.9), "Dwa");
        // 雅库茨克 Dfd（极寒 + 全年有雨）与冬干变体 Dwd
        let t = [-38.6, -33.5, -20.5, -6.5, 6.2, 15.1, 19.0, 15.5, 7.0, -7.5, -26.5, -36.5];
        let p = [7.0, 6.0, 5.0, 8.0, 15.0, 32.0, 38.0, 40.0, 25.0, 18.0, 12.0, 9.0];
        assert_eq!(zone(t, p, 62.0), "Dfd");
        let p = [2.0, 2.0, 3.0, 8.0, 15.0, 32.0, 38.0, 40.0, 25.0, 18.0, 12.0, 2.0];
        assert_eq!(zone(t, p, 62.0), "Dwd");
        // 北极海岸（巴罗）ET
        let t = [-25.4, -27.5, -26.1, -18.2, -7.4, 0.4, 3.7, 3.3, -1.6, -10.6, -19.6, -24.0];
        let p = [4.0, 4.0, 3.0, 3.0, 4.0, 9.0, 22.0, 24.0, 17.0, 14.0, 6.0, 4.0];
        assert_eq!(zone(t, p, 71.3), "ET");
        // 南极点 EF
        let t = [-28.0, -40.0, -53.0, -57.0, -57.0, -58.0, -59.0, -59.0, -59.0, -52.0, -38.0, -28.0];
        assert_eq!(zone(t, [1.0; 12], -89.9), "EF");
    }

    #[test]
    fn boundary_cases() {
        // 最热月恰为 10°C 归 E（Peel：Thot ≤ 10）；全年零降水不得 panic 也不得出 0
        let t = [-5.0, -4.0, -2.0, 1.0, 6.0, 9.0, 10.0, 9.0, 5.0, 1.0, -2.0, -4.0];
        assert_eq!(zone(t, [0.0; 12], 60.0), "ET");
        let t = [20.0; 12];
        assert_eq!(zone(t, [0.0; 12], 10.0), "BWh");
    }

    /// 扫描合成气候：30 个代码全部可达，说明判定树没有死分支（尤其 Dsd / Dwd / Cwc 这类窄区）。
    #[test]
    fn all_codes_reachable() {
        let mut seen = [false; COUNT as usize + 1];
        for &lat in &[45.0f64, -45.0] {
            let north = lat > 0.0;
            for mi in 0..=77 {
                let mean = -45.0 + mi as f64;
                for ai in 0..=16 {
                    let amp = ai as f64 * 2.5;
                    let mut t = [0.0; 12];
                    for m in 0..12 {
                        // 北半球 1 月最冷；南半球反相
                        let ph = 2.0 * std::f64::consts::PI * (m as f64 + 0.5) / 12.0;
                        t[m] = mean - amp * ph.cos() * if north { 1.0 } else { -1.0 };
                    }
                    let is_summer = |m: usize| (3..9).contains(&m) == north;
                    // (夏半年权重, 冬半年权重)
                    for &(ws, ww) in &[(1.0, 1.0), (1.8, 0.2), (0.2, 1.8), (2.0, 0.02), (0.02, 2.0)] {
                        for &scale in &[8.0, 30.0, 60.0, 120.0, 250.0] {
                            let mut p = [0.0; 12];
                            for m in 0..12 {
                                p[m] = scale * if is_summer(m) { ws } else { ww };
                            }
                            seen[classify(&t, &p, lat) as usize] = true;
                            // 季风型：某一个月极干，其余月湿
                            let mut p2 = [scale * 3.0; 12];
                            p2[if north { 1 } else { 7 }] = 40.0;
                            seen[classify(&t, &p2, lat) as usize] = true;
                        }
                    }
                }
            }
        }
        let missing: Vec<&str> = (1..=COUNT).filter(|&z| !seen[z as usize]).map(code).collect();
        assert!(missing.is_empty(), "扫描中不可达的气候区: {missing:?}");
        assert!(!seen[0], "有限输入不应返回 0");
    }
}
