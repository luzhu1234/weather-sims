//! GUI 一帧成本分解：动力步 / 场景合成 / 纹理上传。
//! 复刻 main.rs::update_texture 的路径，量化"卡"到底卡在哪。
//! 用法：ui_bench [nx] [ny] [steps_per_frame]

use std::time::Instant;
use weather_sim::climate::Climate;
use weather_sim::model::DynCore;
use weather_sim::overlay::OverlayOpts;
use weather_sim::render::{Camera, Layer, Particles};
use weather_sim::scene::{is_static, render_scene, SceneCache, SceneOpts};
use weather_sim::terrain::Terrain;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let nx: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(192);
    let ny: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(96);
    let spf: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);

    let mut terr = Terrain::new(768, 384, nx, ny);
    terr.generate(20240601);
    let mut core = Climate::new(48, nx, ny, 80.0, 7);
    core.reset(&terr.mean);
    core.set_surface_stats(&terr.land_frac, &terr.std);

    let (tw, th) = (1024usize, 576usize);
    let cam = Camera::fit(tw, th);
    let mut cache = SceneCache::new();
    let mut buf = vec![0u8; tw * th * 4];
    let mut particles = Particles::new(2600);

    println!("grid {nx}x{ny}  steps_per_frame={spf}  texture {tw}x{th}");

    // 1) 动力步成本
    for _ in 0..spf {
        core.step();
    }
    let t0 = Instant::now();
    for _ in 0..spf {
        core.step();
    }
    let sim = t0.elapsed().as_secs_f64() * 1000.0;

    // 2) 动态图层（每帧必须重画）
    let dyn_opts = SceneOpts {
        layer: Layer::Wind,
        show_grid: false,
        cloud_proxy: false,
        cloud_overlay: false,
        overlay: OverlayOpts::default(),
    };
    let t0 = Instant::now();
    render_scene(&mut buf, tw, th, &cam, &terr, &core, &dyn_opts, &mut cache);
    let dyn_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3) 静态图层首次合成（缓存未命中）
    let st_opts = SceneOpts {
        layer: Layer::T2m,
        show_grid: false,
        cloud_proxy: false,
        cloud_overlay: false,
        overlay: OverlayOpts::default(),
    };
    let t0 = Instant::now();
    render_scene(&mut buf, tw, th, &cam, &terr, &core, &st_opts, &mut cache);
    let static_cold = t0.elapsed().as_secs_f64() * 1000.0;
    println!("is_static(T2m) = {}", is_static(&core, &st_opts));

    // 4) 静态图层全叠加（最坏情况）
    let all_opts = SceneOpts {
        layer: Layer::Slp,
        show_grid: false,
        cloud_proxy: false,
        cloud_overlay: true,
        overlay: OverlayOpts {
            elev: true, isobar: true, isohyet: true, isotherm: true,
            graticule: true, parallels: true, subsolar: true, ..OverlayOpts::default()
        },
    };
    let t0 = Instant::now();
    render_scene(&mut buf, tw, th, &cam, &terr, &core, &all_opts, &mut cache);
    let static_all = t0.elapsed().as_secs_f64() * 1000.0;

    // 5) 粒子
    let t0 = Instant::now();
    particles.advect(&core, spf as f64 * core.dt_s() / 3600.0);
    let adv = t0.elapsed().as_secs_f64() * 1000.0;
    let t0 = Instant::now();
    particles.draw(&mut buf, tw, th, &cam, &core);
    let pdraw = t0.elapsed().as_secs_f64() * 1000.0;

    // 6) 纹理上传等价物：构造 ColorImage + 假设 GPU 上传
    let t0 = Instant::now();
    let img = eframe::egui::ColorImage::from_rgba_unmultiplied([tw, th], &buf);
    let upload_cpu = t0.elapsed().as_secs_f64() * 1000.0;
    let _ = img;

    println!("\n--- 一帧成本 (ms) ---");
    println!("动力 {spf} 步          {sim:8.2}");
    println!("动态图层渲染        {dyn_ms:8.2}   ← Wind/Vort/Depth/Pv 每帧都要");
    println!("静态图层首帧(缓存冷) {static_cold:8.2}");
    println!("静态+全叠加+云       {static_all:8.2}   ← 拖动/缩放时每帧都要");
    println!("粒子推进            {adv:8.2}");
    println!("粒子绘制            {pdraw:8.2}");
    println!("纹理 CPU 打包       {upload_cpu:8.2}");
    // 逐项拆静态 704ms
    let mut c2 = SceneCache::new();
    let mut b2 = vec![0u8; tw*th*4];
    let mut mk = |l: Layer, ov: OverlayOpts, cl: bool, tag: &str| {
        let o = SceneOpts { layer: l, show_grid: false, cloud_proxy: false, cloud_overlay: cl, overlay: ov };
        let t = Instant::now();
        render_scene(&mut b2, tw, th, &cam, &terr, &core, &o, &mut c2);
        println!("  {tag:<26} {:8.2} ms", t.elapsed().as_secs_f64()*1000.0);
    };
    println!("
--- 静态合成逐项拆解 ---");
    mk(Layer::T2m, OverlayOpts::default(), false, "T2m 无叠加");
    mk(Layer::T2m, OverlayOpts::default(), true, "T2m + 云");
    mk(Layer::Slp, OverlayOpts::default(), false, "Slp 无叠加");
    mk(Layer::Slp, OverlayOpts { isobar: true, ..Default::default() }, false, "Slp + 等压线");
    mk(Layer::Slp, OverlayOpts { elev: true, ..Default::default() }, false, "Slp + 等高线");
    mk(Layer::Slp, OverlayOpts { isohyet: true, ..Default::default() }, false, "Slp + 等降水");
    mk(Layer::Slp, OverlayOpts { isotherm: true, ..Default::default() }, false, "Slp + 等温线");
    mk(Layer::Slp, OverlayOpts { graticule: true, ..Default::default() }, false, "Slp + 经纬网");
    mk(Layer::Slp, OverlayOpts { parallels: true, ..Default::default() }, false, "Slp + 纬线组");
    mk(Layer::Slp, OverlayOpts { subsolar: true, ..Default::default() }, false, "Slp + 直射纬度");
    mk(Layer::Cloud, OverlayOpts::default(), false, "Cloud 图层");

    let total_dyn = sim + dyn_ms + adv + pdraw + upload_cpu;
    let total_static = sim + adv + pdraw + upload_cpu; // 静态命中缓存时只拷 buf
    println!("\n典型帧（动态图层）   {total_dyn:8.2}  → {:.1} fps", 1000.0 / total_dyn);
    println!("典型帧（静态命中）   {total_static:8.2}  → {:.1} fps", 1000.0 / total_static);
    println!("拖动时（静态冷+全叠加）{:.2}  → {:.1} fps", total_static + static_all, 1000.0 / (total_static + static_all));
}
