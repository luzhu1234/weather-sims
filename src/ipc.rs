//! IPC 服务：TCP localhost + NDJSON，MC 模组（Java 21 / NeoForge）直接可连。
//!
//! 架构：daemon 崩溃隔离原则（交接文档 3.9）—— 气象进程挂了 MC 不该跟着挂，
//! 反之 MC 断连也不影响模拟。每个客户端连接一个线程；请求/响应均为单行 JSON。

use crate::model::DynCore;
use crate::protocol::{self, ProfileResp, Request, StateResp, PROTO_VERSION};
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub type CoreRef = Arc<Mutex<Box<dyn DynCore>>>;

/// IPC 运行日志（侧栏显示），环形缓冲。
pub struct IpcLog {
    pub lines: Vec<String>,
    pub clients: usize,
}

impl IpcLog {
    pub fn new() -> Self {
        Self { lines: Vec::new(), clients: 0 }
    }
    pub fn push(&mut self, s: String) {
        self.lines.push(s);
        if self.lines.len() > 64 {
            self.lines.remove(0);
        }
    }
}

pub type SharedLog = Arc<Mutex<IpcLog>>;

fn log_line(log: &SharedLog, s: impl Into<String>) {
    if let Ok(mut l) = log.lock() {
        l.push(s.into());
    }
}

/// 启动监听线程（非阻塞 accept + 每连接一线程）。
/// 返回的 JoinHandle 在 stop 标志置位后自然结束。
pub fn spawn(listener: TcpListener, core: CoreRef, stop: Arc<AtomicBool>, log: SharedLog) -> JoinHandle<()> {
    listener.set_nonblocking(true).ok();
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "?".into());
    std::thread::Builder::new()
        .name("ipc-accept".into())
        .spawn(move || {
            log_line(&log, format!("IPC 监听 {addr} · proto v{PROTO_VERSION}"));
            let mut children: Vec<JoinHandle<()>> = Vec::new();
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, addr)) => {
                        // Windows 陷阱：accept 出来的 socket 会继承监听 socket 的
                        // 非阻塞模式，读操作会随机返回 WouldBlock —— 必须显式恢复阻塞。
                        stream.set_nonblocking(false).ok();
                        stream.set_nodelay(true).ok();
                        let core = core.clone();
                        let log = log.clone();
                        log_line(&log, format!("+ 连接 {addr}"));
                        if let Ok(mut l) = log.lock() {
                            l.clients += 1;
                        }
                        if let Ok(h) = std::thread::Builder::new()
                            .name("ipc-conn".into())
                            .spawn(move || handle_conn(stream, core, log))
                        {
                            children.push(h);
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(60));
                    }
                    Err(e) => {
                        log_line(&log, format!("accept 错误: {e}"));
                        break;
                    }
                }
            }
            log_line(&log, "IPC 已停止");
        })
        .expect("spawn ipc thread")
}

fn handle_conn(stream: TcpStream, core: CoreRef, log: SharedLog) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut writer = stream;
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                log_line(&log, "conn EOF");
                break;
            }
            Ok(_) => {
                let req = line.trim().to_string();
                if req.is_empty() {
                    continue;
                }
                log_line(&log, format!("RX {}", &req.chars().take(56).collect::<String>()));
                let resp = dispatch(&req, &core);
                if writer.write_all(resp.as_bytes()).is_err()
                    || writer.write_all(b"\n").is_err()
                {
                    log_line(&log, "conn 写失败");
                    break;
                }
            }
            Err(e) => {
                log_line(&log, format!("conn 读错误: {e}"));
                break;
            }
        }
    }
    if let Ok(mut l) = log.lock() {
        l.clients = l.clients.saturating_sub(1);
    }
    log_line(&log, "- 连接断开");
}

fn json_err(e: String) -> String {
    json!({"ok": false, "error": e}).to_string()
}

fn dispatch(line: &str, core: &CoreRef) -> String {
    let req = match protocol::parse(line) {
        Ok(r) => r,
        Err(e) => return json_err(e),
    };
    let mut g = match core.lock() {
        Ok(g) => g,
        Err(_) => return json_err("core poisoned".into()),
    };
    let c: &mut dyn DynCore = &mut **g;
    match req {
        Request::Ping => json!({
            "ok": true, "proto": PROTO_VERSION, "server": "wx-ops",
            "core": c.name(), "model_day": c.time_days(),
        })
        .to_string(),
        Request::Info => json!({
            "ok": true, "proto": PROTO_VERSION, "core": c.name(),
            "nx": c.nx(), "ny": c.ny(), "lat_max": c.lat_max(),
            "dt_s": c.dt_s(), "steps_per_day": c.steps_per_day(),
            "model_day": c.time_days(),
            "note": "M1 barotropic-PV: 风场为动力学真值; T/p 为气候学近似, M4 内核替换",
        })
        .to_string(),
        Request::GetState { lat, lon, time: _ } => {
            let s = c.sample_state(lat, lon);
            let resp = StateResp {
                ok: true,
                proto: PROTO_VERSION,
                model_day: c.time_days(),
                lat,
                lon,
                s,
            };
            serde_json::to_string(&resp).unwrap_or_else(|e| json_err(e.to_string()))
        }
        Request::GetProfile { lat, lon, time: _, top_m, step_m } => {
            let levels = c.sample_profile(lat, lon, top_m, step_m);
            let resp = ProfileResp {
                ok: true,
                proto: PROTO_VERSION,
                model_day: c.time_days(),
                lat,
                lon,
                levels,
            };
            serde_json::to_string(&resp).unwrap_or_else(|e| json_err(e.to_string()))
        }
        Request::SetTerrain { lat, lon, dh_m } => match c.cell_of(lat, lon) {
            Some(cell) => {
                c.add_topo_delta(cell, dh_m);
                json!({
                    "ok": true, "proto": PROTO_VERSION,
                    "cell": cell, "requested_m": dh_m,
                    "pending_m": c.terrain_pending_max(),
                    "rate_limit_m_per_day": 200.0,
                })
                .to_string()
            }
            None => json_err(format!("({lat}, {lon}) 超出网格（±{}°）", c.lat_max())),
        },
    }
}
