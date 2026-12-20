//! MC 通讯协议：NDJSON over TCP（默认 127.0.0.1:57757）。
//!
//! 请求（每行一个 JSON）：
//!   {"cmd":"ping"}
//!   {"cmd":"info"}
//!   {"cmd":"get_state","lat":31.2,"lon":120.5,"time":12345}
//!   {"cmd":"get_profile","lat":31.2,"lon":120.5,"top_m":20000,"step_m":500}
//!   {"cmd":"set_terrain","lat":31.2,"lon":120.5,"dh_m":300.0}
//!
//! `time` 为 MC 侧时间戳（tick 或自定义），本版本原样回显、暂不参与插值——
//! 预报场插值（两天之间线性插值）属于后续同化阶段的接口预留。
//!
//! get_profile 直接实现 US 标准大气 1976 分段公式（0–11 / 11–20 / 20–32 /
//! 32–47 / 47–51 / 51–71 / 71–85 km），用于替换 Create: Aeronautics 的
//! e^(−0.004·ΔY) 指数近似（该近似在 8.8 km 误差 10.7×、20 km 误差 180×）。

use serde::{Deserialize, Serialize};

pub const PROTO_VERSION: u32 = 1;
pub const DEFAULT_PORT: u16 = 57757;

fn d_top() -> f64 {
    20000.0
}
fn d_step() -> f64 {
    500.0
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Request {
    Ping,
    Info,
    GetState {
        lat: f64,
        lon: f64,
        #[serde(default)]
        time: Option<f64>,
    },
    GetProfile {
        lat: f64,
        lon: f64,
        #[serde(default)]
        time: Option<f64>,
        #[serde(default = "d_top")]
        top_m: f64,
        #[serde(default = "d_step")]
        step_m: f64,
    },
    SetTerrain {
        lat: f64,
        lon: f64,
        dh_m: f32,
    },
}

/// 解析一行请求文本。
pub fn parse(line: &str) -> Result<Request, String> {
    serde_json::from_str(line).map_err(|e| format!("bad request: {e}"))
}

#[derive(Debug, Serialize)]
pub struct StateResp {
    pub ok: bool,
    pub proto: u32,
    pub model_day: f64,
    pub lat: f64,
    pub lon: f64,
    #[serde(flatten)]
    pub s: crate::model::StateSample,
}

#[derive(Debug, Serialize)]
pub struct ProfileResp {
    pub ok: bool,
    pub proto: u32,
    pub model_day: f64,
    pub lat: f64,
    pub lon: f64,
    pub levels: Vec<crate::model::ProfileLevel>,
}

/// US 标准大气 1976：返回 (T [K], p [hPa], ρ [kg/m³])。
/// 分段：0–11(−6.5K/km) / 11–20(等温) / 20–32(+1.0) / 32–47(+2.8) /
/// 47–51(等温) / 51–71(−2.8) / 71–85(−2.0)。
pub fn us76(alt_m: f64) -> (f64, f64, f64) {
    const G: f64 = 9.80665;
    const R: f64 = 287.05287;
    let h = alt_m.clamp(0.0, 85000.0);
    let (base_t, base_p, base_h, lapse) = if h <= 11000.0 {
        (288.15, 1013.25, 0.0, -6.5e-3)
    } else if h <= 20000.0 {
        (216.65, 226.321, 11000.0, 0.0)
    } else if h <= 32000.0 {
        (216.65, 54.7489, 20000.0, 1.0e-3)
    } else if h <= 47000.0 {
        (228.65, 8.68019, 32000.0, 2.8e-3)
    } else if h <= 51000.0 {
        (270.65, 1.10906, 47000.0, 0.0)
    } else if h <= 71000.0 {
        (270.65, 0.66939, 51000.0, -2.8e-3)
    } else {
        (214.65, 0.039564, 71000.0, -2.0e-3)
    };
    let dh = h - base_h;
    let (t, p) = if lapse == 0.0 {
        (base_t, base_p * (-(G * dh) / (R * base_t)).exp())
    } else {
        let t = base_t + lapse * dh;
        let p = base_p * (t / base_t).powf(-G / (R * lapse));
        (t, p)
    };
    let rho = p * 100.0 / (R * t);
    (t, p, rho)
}

#[cfg(test)]
mod tests {
    use super::us76;

    #[test]
    fn us76_matches_standard_table() {
        let cases: [(f64, f64, f64); 8] = [
            // (高度 m, T K, p hPa) —— US76 标准表值
            (0.0, 288.15, 1013.25),
            (11000.0, 216.65, 226.32),
            (20000.0, 216.65, 54.75),
            (32000.0, 228.65, 8.68),
            (47000.0, 270.65, 1.109),
            (51000.0, 270.65, 0.669),
            (71000.0, 214.65, 0.0396),
            (86000.0, 186.65, 0.0037), // 超界钳制到 85 km（末段 −2.0 K/km：214.65−2×14）
        ];
        for (h, t_exp, p_exp) in cases {
            let (t, p, _rho) = us76(h);
            assert!((t - t_exp).abs() < 0.2, "T@{h}: {t} vs {t_exp}");
            let tol = (p_exp * 0.03).max(0.0005);
            assert!((p - p_exp).abs() < tol, "p@{h}: {p} vs {p_exp}");
        }
    }
}
