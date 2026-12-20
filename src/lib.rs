//! WX-OPS —— 气象动力学沙盘（可插拔内核 + MC 直连 IPC + 终末地风格前端）。
//!
//! 模块划分：
//!   * model     —— 动力内核 trait 与第一版内核（位涡平流 barotropic）
//!   * protocol  —— MC 通讯协议（NDJSON over TCP）+ US 标准大气 1976
//!   * ipc       —— TCP 服务线程
//!   * terrain   —— 显示层地形场 + 模式网格聚合 + 笔刷
//!   * render    —— 分层设色 + 风场粒子
//!   * theme     —— 明日方舟：终末地风格主题

pub mod climate;
pub mod climview;
pub mod clouds;
pub mod contour;
pub mod ipc;
pub mod koppen;
pub mod mapsave;
pub mod model;
pub mod overlay;
pub mod png;
pub mod protocol;
pub mod render;
pub mod scene;
pub mod terrain;
pub mod theme;
