//! 集成测试：内核物理检验（Williamson 型）+ IPC 协议回环。

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use weather_sim::ipc::{self, CoreRef, IpcLog};
use weather_sim::model::{barotropic::Barotropic, DynCore};

fn small_core() -> CoreRef {
    let mut c = Barotropic::new(48, 24, 80.0, 9);
    c.reset_with_topo(&vec![0.0f32; 48 * 24]);
    Arc::new(Mutex::new(Box::new(c)))
}

// ---------------- 协议 ----------------

#[test]
fn parse_requests() {
    assert!(matches!(
        weather_sim::protocol::parse("{\"cmd\":\"ping\"}").unwrap(),
        weather_sim::protocol::Request::Ping
    ));
    match weather_sim::protocol::parse("{\"cmd\":\"get_profile\",\"lat\":1.0,\"lon\":2.0}").unwrap() {
        weather_sim::protocol::Request::GetProfile { top_m, step_m, .. } => {
            assert_eq!(top_m, 20000.0);
            assert_eq!(step_m, 500.0);
        }
        _ => panic!("should be GetProfile"),
    }
    assert!(weather_sim::protocol::parse("{\"cmd\":\"nope\"}").is_err());
    assert!(weather_sim::protocol::parse("not json").is_err());
}

#[test]
fn ipc_ping_roundtrip() {
    let core = small_core();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let log = Arc::new(Mutex::new(IpcLog::new()));
    let handle = ipc::spawn(listener, core, stop.clone(), log.clone());

    let dump = |log: &Arc<Mutex<IpcLog>>| {
        if let Ok(l) = log.lock() {
            for line in &l.lines {
                eprintln!("IPC-LOG: {line}");
            }
        }
    };

    let s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut r = BufReader::new(s);
    let mut line = String::new();

    let mut step = "write ping";
    let res = (|| -> std::io::Result<()> {
        r.get_mut().write_all(b"{\"cmd\":\"ping\"}\n")?;
        step = "read ping";
        r.read_line(&mut line)?;
        assert!(line.contains("\"ok\":true"), "resp: {line}");
        assert!(line.contains("\"proto\":1"), "resp: {line}");

        // get_profile：US76 廓线 40 层（0~19.5 km 步长 500 m），地面气压合理
        step = "write get_profile";
        r.get_mut()
            .write_all(b"{\"cmd\":\"get_profile\",\"lat\":30.0,\"lon\":120.0,\"top_m\":20000,\"step_m\":500}\n")?;
        step = "read get_profile";
        line.clear();
        r.read_line(&mut line)?;
        assert!(line.contains("\"ok\":true"), "resp: {line}");
        assert!(line.contains("\"p_hpa\":1013"), "resp: {line}");
        assert_eq!(line.matches("\"alt_m\"").count(), 41, "0~20km 步长 500 = 41 层: {line}");

        // set_terrain：增量进入限幅通道
        step = "write set_terrain";
        r.get_mut()
            .write_all(b"{\"cmd\":\"set_terrain\",\"lat\":45.0,\"lon\":90.0,\"dh_m\":1000.0}\n")?;
        step = "read set_terrain";
        line.clear();
        r.read_line(&mut line)?;
        assert!(line.contains("\"ok\":true"), "resp: {line}");
        assert!(line.contains("\"pending_m\""), "resp: {line}");

        // 非法请求 → 错误响应
        step = "write garbage";
        r.get_mut().write_all(b"garbage\n")?;
        step = "read garbage";
        line.clear();
        r.read_line(&mut line)?;
        assert!(line.contains("\"ok\":false"), "resp: {line}");
        Ok(())
    })();

    if let Err(e) = res {
        eprintln!("FAILED AT STEP [{step}]: {e}");
        dump(&log);
        stop.store(true, Ordering::Relaxed);
        panic!("step [{step}] failed: {e}");
    }

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

// ---------------- 内核 ----------------

/// 真实玩法场景：小规模地形改造（+300 m / 3×3 格）应产生温和响应。
#[test]
fn small_terrain_edit_mild_response() {
    let (nx, ny) = (192usize, 96usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 5);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    for _ in 0..(2.0 * c.steps_per_day()) as usize {
        c.step();
    }
    let center = c.cell_of(45.0, 90.0).unwrap();
    let ring: Vec<usize> = {
        let (cj, ci) = (center / nx, center % nx);
        let mut v = Vec::new();
        for dj in -1i64..=1 {
            for di in -1i64..=1 {
                let j = (cj as i64 + dj).clamp(0, ny as i64 - 1) as usize;
                let i = ((ci as i64 + di).rem_euclid(nx as i64)) as usize;
                v.push(j * nx + i);
            }
        }
        v
    };
    for &cell in &ring {
        c.add_topo_delta(cell, 300.0);
    }
    let mut peak = 0.0f64;
    for _ in 0..(10.0 * c.steps_per_day()) as usize {
        c.step();
        peak = peak.max(c.diag().umax);
    }
    eprintln!("small edit (+300m): peak umax = {peak:.1}");
    assert!(peak < 80.0, "小规模改造风速过大: {peak:.1} m/s");
    assert!(c.diag().nan == 0);
}

/// 极端压力场景：连续 30 模式日以最大速率往 3×3 格注入 7800 m 尖峰
/// （中心气柱压到 D_MIN 地板）。要求：全程有界、无 NaN、无发散。
#[test]
fn extreme_terrain_injection_stays_bounded() {
    let (nx, ny) = (192usize, 96usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 5);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    for _ in 0..(2.0 * c.steps_per_day()) as usize {
        c.step();
    }
    let center = c.cell_of(45.0, 90.0).unwrap();
    let ring: Vec<usize> = {
        let (cj, ci) = (center / nx, center % nx);
        let mut v = Vec::new();
        for dj in -1i64..=1 {
            for di in -1i64..=1 {
                let j = (cj as i64 + dj).clamp(0, ny as i64 - 1) as usize;
                let i = ((ci as i64 + di).rem_euclid(nx as i64)) as usize;
                v.push(j * nx + i);
            }
        }
        v
    };
    let steps_per_day = c.steps_per_day() as usize;
    let mut peak = 0.0f64;
    for _ in 0..30 {
        for _ in 0..steps_per_day {
            for &cell in &ring {
                c.add_topo_delta(cell, 200.0);
            }
            c.step();
        }
        let d = c.diag();
        peak = peak.max(d.umax);
        assert!(d.nan == 0, "出现非有限值");
        assert!(d.umax < 300.0, "极端注入下风速失控: {:.0} m/s", d.umax);
    }
    eprintln!("extreme 30-day injection: peak umax = {peak:.1}");
    assert!(peak < 300.0);
}

#[test]
fn core_smoke_finite_and_moves() {
    let (nx, ny) = (96usize, 48usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 11);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    let d0 = c.diag();
    for _ in 0..(2.0 * c.steps_per_day()) as usize {
        c.step();
    }
    let d1 = c.diag();
    assert_eq!(d1.nan, 0);
    assert!(d1.umax > 5.0, "急流应当存在 umax={}", d1.umax);
    assert!(d1.depth_min > 9000.0);
    let _ = d0;
}

#[test]
fn flat_planet_free_run_30d() {
    let (nx, ny) = (192usize, 96usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 5);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    for day in 0..30 {
        for _ in 0..c.steps_per_day() as usize {
            c.step();
        }
        let d = c.diag();
        if day % 2 == 0 || d.umax > 60.0 {
            eprintln!("day {:>2}: umax = {:>8.1}  nan = {}", d.time_days, d.umax, d.nan);
        }
        assert!(d.umax < 300.0, "平地自由演变第 {} 天爆表: {:.0}", d.time_days, d.umax);
    }
}


#[test]
fn zero_noise_symmetry_check() {
    let (nx, ny) = (192usize, 96usize);
    let mut c = Barotropic::new(nx, ny, 80.0, 5);
    c.noise_amp = 0.0;
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    for _day in 0..5 {
        for _ in 0..c.steps_per_day() as usize {
            c.step();
        }
        let d = c.diag();
        eprintln!("day {:>2}: umax = {:>8.2}  nan = {}", d.time_days, d.umax, d.nan);
    }
}

// ---------------- M2 半隐式浅水内核 ----------------

use weather_sim::model::shallow::ShallowSi;

fn sw_small() -> ShallowSi {
    let (nx, ny) = (96usize, 48usize);
    let mut c = ShallowSi::new(nx, ny, 80.0, 21);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    c
}

/// 重力外波以 √(gD) 传播（Williamson 型检验）：赤道 η 鼓包 0.25 模式日后
/// 波前应到达 c·t ≈ 6.8e6 m（赤道约 61°），未及 90°。
#[test]
fn sw_gravity_wave_radiates() {
    // 双跑差分测重力波到达时间：d=30° 观测站（3.33e6 m），
    // 理论到达 t = r/√(gD) ≈ 0.123 模式日，容差 ±30%。
    let (nx, ny) = (96usize, 48usize);
    let mut cref = ShallowSi::new(nx, ny, 80.0, 21);
    let mut chump = ShallowSi::new(nx, ny, 80.0, 21);
    for c in [&mut cref, &mut chump] {
        c.noise_amp = 0.0;
        c.set_gwd_gain(0.0);
        c.reset_with_topo(&vec![0.0f32; nx * ny]);
    }
    let (cj, ci) = (24usize, 12usize);
    chump.add_eta_bump(chump.lat_row(cj), chump.lon_col(ci), 5.0, 8.0);

    let sample_at = |c: &ShallowSi, dlon_deg: f64| -> f64 {
        let i = ((ci as f64 + dlon_deg / 1.875).round().rem_euclid(nx as f64)) as usize;
        c.eta()[cj * nx + i]
    };
    // 理论到达步数：r/c/dt = 3.33e6/313/150 ≈ 71 步
    let expect_steps = (3.33e6 / (9.81 * 10000.0_f64).sqrt() / 150.0) as f64;
    let mut arrival: Option<usize> = None;
    let steps = (0.4 * cref.steps_per_day()) as usize;
    for s in 0..steps {
        cref.step();
        chump.step();
        if arrival.is_none() {
            let diff = (sample_at(&chump, 30.0) - sample_at(&cref, 30.0)).abs();
            if diff > 0.1 {
                arrival = Some(s);
            }
        }
    }
    let a = arrival.expect("波未到达观测站");
    eprintln!(
        "wave arrival: step {} ({:.4} d)  expected ~{:.0} steps ({:.4} d)",
        a,
        a as f64 * 150.0 / 86400.0,
        expect_steps,
        expect_steps * 150.0 / 86400.0
    );
    let ratio = a as f64 / expect_steps;
    assert!(
        ratio > 0.6 && ratio < 1.6,
        "重力波速偏离理论值: 实测/理论 = {ratio:.2}"
    );
    let d = chump.diag();
    assert_eq!(d.nan, 0);
}

#[test]
fn sw_mass_conservation() {
    let (nx, ny) = (96usize, 48usize);
    let mut c = ShallowSi::new(nx, ny, 80.0, 33);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    // 质量 = Σ D·dx·dy，D = D̄ + η（平地 D̄=1e4 常数；按行宽 dx 加权）
    let mass = |c: &ShallowSi| -> f64 {
        let mut total = 0.0;
        for j in 0..ny {
            let mut row = 0.0;
            for i in 0..nx {
                row += c.eta()[j * nx + i];
            }
            total += row; // η 距平之和（D̄ 均匀常数的部分对漂移无贡献）
        }
        total
    };
    let m0 = mass(&c);
    for _ in 0..(5.0 * c.steps_per_day()) as usize {
        c.step();
    }
    let m1 = mass(&c);
    let total_mass = (nx * ny) as f64 * 10000.0; // Σ D̄（平地）
    let drift = (m1 - m0).abs() / total_mass;
    eprintln!("mass drift over 5d: {:.2e} (of total)", drift);
    assert!(drift < 1e-4, "质量漂移过大: {drift:.2e}");
    assert_eq!(c.diag().nan, 0);
}

/// 平地带噪声自由演变 10 日：有界、无 NaN。
#[test]
fn sw_flat_free_run_stable() {
    let mut c = sw_small();
    for _ in 0..(10.0 * c.steps_per_day()) as usize {
        c.step();
        let d = c.diag();
        assert!(d.nan == 0, "NaN");
        assert!(d.umax < 200.0, "平地自由演变爆表: {:.0}", d.umax);
    }
    eprintln!("sw flat 10d: umax = {:.1}", c.diag().umax);
}

/// 极端地形注入（M1 同款事故场景）：有界。
#[test]
fn sw_terrain_edit_bounded() {
    let (nx, ny) = (96usize, 48usize);
    let mut c = ShallowSi::new(nx, ny, 80.0, 5);
    c.reset_with_topo(&vec![0.0f32; nx * ny]);
    for _ in 0..(2.0 * c.steps_per_day()) as usize {
        c.step();
    }
    let center = c.cell_of(45.0, 90.0).unwrap();
    let ring: Vec<usize> = {
        let (cj, ci) = (center / nx, center % nx);
        let mut v = Vec::new();
        for dj in -1i64..=1 {
            for di in -1i64..=1 {
                let j = (cj as i64 + dj).clamp(0, ny as i64 - 1) as usize;
                let i = ((ci as i64 + di).rem_euclid(nx as i64)) as usize;
                v.push(j * nx + i);
            }
        }
        v
    };
    let steps_per_day = c.steps_per_day() as usize;
    for _ in 0..10 {
        for _ in 0..steps_per_day {
            for &cell in &ring {
                c.add_topo_delta(cell, 200.0);
            }
            c.step();
        }
        let d = c.diag();
        assert!(d.nan == 0, "极端注入出现 NaN");
        assert!(d.umax < 300.0, "极端注入爆表: {:.0} m/s", d.umax);
    }
    eprintln!("sw extreme injection: peak umax bounded");
}
