# WX-OPS · 气象动力学沙盘

Rust + egui 的独立气象模拟程序：可插拔动力内核、内置 MC 直连接口、终末地风格 UI。
设计文档见 **《重构设计.md》**，背景与 MC 侧规划见 **《气象后端_交接文档.md》**。

## 编译与运行

```bash
cargo build --release
cargo run --release        # 需要 fonts/ 目录在 exe 或工作目录旁（本仓库自带）
cargo test --release       # 物理检验 + IPC 全链路
```

* Rust 1.85+（edition 2024）；eframe =0.31.1、rand =0.8.8 **必须锁版本**
* crates.io 走腾讯镜像（写 `~/.cargo/config.toml`，不是 Cargo.toml）

## 交互

| 输入 | 作用 |
|---|---|
| 滚轮 | 以光标为中心缩放 |
| 左键按住 / 右键按住 | 抬升地形 / 降低地形 |
| 中键拖动 / Shift+左键 | 平移 |
| 图层 | 地形 / 风速 / 相对涡度 / 气柱深度 / 位涡 |
| 链路面板 | 启停 MC 通讯服务（默认 127.0.0.1:57757） |

## MC 通讯（NDJSON over TCP）

```
{"cmd":"ping"}
{"cmd":"get_state","lat":31.2,"lon":120.5}
{"cmd":"get_profile","lat":31.2,"lon":120.5,"top_m":20000,"step_m":500}
{"cmd":"set_terrain","lat":31.2,"lon":120.5,"dh_m":300.0}
```

`get_profile` 返回 US 标准大气 1976 分段廓线（0–85 km），用于替换
Create: Aeronautics 的指数气压近似；`set_terrain` 走 200 m/模式日 限幅注入。

## 内核路线（M1 已完成）

M1 位涡平流 barotropic（Arakawa 雅可比 + Roberts 滤波 + SOR 泊松）
→ M2 浅水半隐式 → M3 干原始方程 → M4 湿原始方程 + 参数化（对标 SpeedyWeather.jl）。

## 结构

```
src/
├── main.rs / theme.rs / render.rs / terrain.rs    前端（终末地风格 UI + 交互）
├── model/            DynCore trait + M1 内核
├── protocol.rs       MC 通讯协议 + US76
└── ipc.rs            TCP 服务
legacy/src/           旧自研内核（已归档，可删）
fonts/                中文字体（运行时加载）
```
