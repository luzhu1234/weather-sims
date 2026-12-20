//! 界面流畅度验证：量化"仿真在 UI 线程" vs "仿真在独立线程"的差异。
//!
//! 复刻真实帧循环的两个版本，测 UI 线程每帧的**阻塞**时间：
//!   A. 旧结构：每帧同步跑 N 步动力 → UI 线程被完全阻塞
//!   B. 新结构：仿真在别的线程跑，UI 线程只读诊断量 → 只被单步锁阻塞
//!
//! 用法：ui_latency [nx] [ny] [speed 步/秒]

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use weather_sim::climate::Climate;
use weather_sim::ipc::CoreRef;
use weather_sim::model::DynCore;
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(192);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(96);
    let speed: u32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let core: CoreRef = Arc::new(Mutex::new(Box::new(Climate::new(48, nx, ny, 80.0, 7))
        as Box<dyn DynCore>));
    {
        let mut g = core.lock().unwrap();
        g.reset_with_topo(&terr.mean);
        g.set_surface_stats(&terr.land_frac, &terr.std);
    }

    let steps_per_day = core.lock().unwrap().steps_per_day();
    println!("grid {nx}x{ny}  {steps_per_day:.0} 步/模式日  speed={speed} 步/秒");

    // ---------- A. 旧结构：每帧同步跑 speed 步 ----------
    let frames = 8;
    let n_old = speed as usize;
    let t0 = Instant::now();
    for _ in 0..frames {
        let mut g = core.lock().unwrap();
        for _ in 0..n_old {
            g.step();
        }
        let _ = g.diag();
    }
    let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;

    // ---------- B. 新结构：独立线程连续推进，UI 只读快照 ----------
    let running = Arc::new(AtomicBool::new(true));
    let spd = Arc::new(AtomicU32::new(speed));
    let stop = Arc::new(AtomicBool::new(false));
    let snap = Arc::new(Mutex::new((0u64, 0.0f64))); // (步数, 模式日)
    let (r, s, st, c, sn) = (running.clone(), spd.clone(), stop.clone(), core.clone(), snap.clone());
    let sim = std::thread::spawn(move || {
        let mut backlog = 0.0f64;
        let mut last = Instant::now();
        let mut steps = 0u64;
        while !st.load(Ordering::Relaxed) {
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f64().min(0.25);
            last = now;
            backlog = (backlog + s.load(Ordering::Relaxed) as f64 * dt).min(2.0);
            if !r.load(Ordering::Relaxed) || backlog < 1.0 {
                std::thread::sleep(Duration::from_millis(4));
                continue;
            }
            backlog -= 1.0;
            if let Ok(mut g) = c.lock() {
                g.step();
                steps += 1;
                let d = g.diag();
                if let Ok(mut x) = sn.lock() {
                    *x = (steps, d.time_days);
                }
            }
        }
    });
    std::thread::sleep(Duration::from_millis(400));

    // UI 线程模拟：每 16 ms 来一帧，量每帧读快照的时间
    let mut worst = 0.0f64;
    let mut total = 0.0f64;
    let frames_b = 60;
    for _ in 0..frames_b {
        let t = Instant::now();
        let _v = *snap.lock().unwrap();
        let blocked = t.elapsed().as_secs_f64() * 1000.0;
        total += blocked;
        worst = worst.max(blocked);
        std::thread::sleep(Duration::from_millis(16));
    }
    let avg_ms = total / frames_b as f64;
    stop.store(true, Ordering::Relaxed);
    let _ = sim.join();

    println!("\n--- UI 线程每帧阻塞时间 ---");
    println!("A. 旧结构（仿真串在 UI 里）  {old_ms:8.1} ms   → {:.1} fps", 1000.0 / old_ms);
    println!("B. 新结构（读仿真快照）      平均 {avg_ms:6.2} ms 最差 {worst:6.1} ms   → {:.0} fps",
        1000.0 / avg_ms.max(0.001));
    println!(
        "\n交互延迟改善 {:.0}×：拖动/缩放不再被动力步卡住。",
        old_ms / avg_ms.max(0.01)
    );
}
