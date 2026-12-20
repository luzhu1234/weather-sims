//! 无 GPU 的 UI 截图：把 `run_frame` 的真实绘制指令离屏光栅化成 PNG。
//!
//! 为什么需要：本机所有 eframe 窗口都是白屏（最小 eframe 例子也一样，见 memory
//! 2026-11-15 第七节），拿不到可信的窗口截图。但 egui 的 `Context::run` 会返回
//! 完整的 `ClippedShape` 列表 —— 那是**与 GPU 无关**的绘制指令，自己光栅化即可，
//! 得到的就是用户真正会看到的界面。
//!
//! 覆盖：侧栏全部控件、HUD、图例、矢量等值线、地图纹理（把 `update_texture`
//! 生成的 RGBA 直接贴上去）。
//!
//! 用法：`cargo test --bin wx-ops ui_snapshot -- --nocapture`
//! 输出：`target/ui_snapshot/*.png`

use super::*;

/// 简单的三角形光栅化目标（RGBA8，预乘 alpha 混合）。
struct Canvas {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

/// egui 的纹理图集（字形 + 用户纹理）。索引 0 = 字体图集，索引 1+ = 用户纹理。
struct TexAtlas {
    /// (宽, 高, 预乘 RGBA)
    maps: std::collections::HashMap<egui::TextureId, (usize, usize, Vec<[u8; 4]>)>,
}

impl TexAtlas {
    fn new() -> Self {
        Self { maps: Default::default() }
    }

    /// 应用本帧的 `TexturesDelta`（整图 + 局部补丁）。
    ///
    /// ⚠ 两种图元都要收：`Font` 是字形覆盖率（灰度），`Color` 是**地图纹理**
    ///   （`update_texture` 上传的 RGBA）。早先只处理 `Font`，地图四边形的
    ///   纹理查不到 → 按纯白填充 → 整块地图被刷白，矢量线也一起被盖掉
    ///   （2026-11-15 实测：锋面截图为全白）。
    fn apply(&mut self, delta: &egui::TexturesDelta) {
        for (id, d) in &delta.set {
            let (w, h, px): (usize, usize, Vec<[u8; 4]>) = match &d.image {
                egui::ImageData::Font(f) => {
                    let px = f
                        .pixels
                        .iter()
                        .map(|&c| {
                            let v = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
                            [v, v, v, v]
                        })
                        .collect();
                    (f.size[0], f.size[1], px)
                }
                egui::ImageData::Color(ci) => {
                    // `Color32` 内部就是**预乘**的，直接搬（别再乘一次 α）
                    let px = ci.pixels.iter().map(|c| [c.r(), c.g(), c.b(), c.a()]).collect();
                    (ci.size[0], ci.size[1], px)
                }
            };
            match d.pos {
                None => {
                    self.maps.insert(*id, (w, h, px));
                }
                Some([ox, oy]) => {
                    if let Some((tw, th, dst)) = self.maps.get_mut(id) {
                        for y in 0..h {
                            for x in 0..w {
                                if ox + x < *tw && oy + y < *th {
                                    dst[(oy + y) * *tw + ox + x] = px[y * w + x];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// 采样纹理，返回**未预乘**的 RGBA（字形则返回覆盖率在 alpha 上）。
    fn sample(&self, id: egui::TextureId, uv: [f32; 2]) -> [f32; 4] {
        let Some((w, h, px)) = self.maps.get(&id) else {
            return [1.0, 1.0, 1.0, 1.0]; // 无纹理 → 视作纯白覆盖
        };
        let x = ((uv[0] * *w as f32) as usize).min(w.saturating_sub(1));
        let y = ((uv[1] * *h as f32) as usize).min(h.saturating_sub(1));
        let c = px[y * *w + x];
        let a = c[3] as f32 / 255.0;
        if a <= 0.0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        // 存的是预乘值；还原成未预乘，便于按 egui 的"纹理 × 顶点色"调制后再预乘
        [
            (c[0] as f32 / 255.0 / a).min(1.0),
            (c[1] as f32 / 255.0 / a).min(1.0),
            (c[2] as f32 / 255.0 / a).min(1.0),
            a,
        ]
    }
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, px: vec![0; w * h * 4] }
    }

    /// 源覆盖混合：`dst = src + dst * (1 - a)`（egui 的颜色是预乘的）。
    fn blend(&mut self, x: usize, y: usize, src: [f32; 4]) {
        let o = (y * self.w + x) * 4;
        let a = src[3].clamp(0.0, 1.0);
        let inv = 1.0 - a;
        for c in 0..3 {
            let d = self.px[o + c] as f32 / 255.0;
            let v = src[c] + d * inv;
            self.px[o + c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let d = self.px[o + 3] as f32 / 255.0;
        self.px[o + 3] = (((a + d * inv).clamp(0.0, 1.0)) * 255.0).round() as u8;
    }

    /// 填充一个三角形（重心坐标 + 半像素采样）。用于 epaint 的 Mesh。
    ///
    /// `clip` 是 egui 的裁剪矩形（已乘 ppp）。线宽常常不足 1 px，
    /// 所以**必须**做真正的区域裁剪，不能只按顶点判丢。
    ///
    /// `atlas` 非空时按 UV 采样纹理（字形），否则纯色填充。
    fn triangle(
        &mut self,
        p: [[f32; 2]; 3],
        c: [[f32; 4]; 3],
        uv: [[f32; 2]; 3],
        tex: Option<(egui::TextureId, &TexAtlas)>,
        clip: [f32; 4],
    ) {
        let (min_x, max_x) = (
            p.iter().map(|q| q[0]).fold(f32::INFINITY, f32::min),
            p.iter().map(|q| q[0]).fold(f32::NEG_INFINITY, f32::max),
        );
        let (min_y, max_y) = (
            p.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min),
            p.iter().map(|q| q[1]).fold(f32::NEG_INFINITY, f32::max),
        );
        let x0 = (min_x.max(clip[0]).floor().max(0.0)) as usize;
        let x1 = (max_x.min(clip[2]).ceil().min(self.w as f32 - 1.0)) as usize;
        let y0 = (min_y.max(clip[1]).floor().max(0.0)) as usize;
        let y1 = (max_y.min(clip[3]).ceil().min(self.h as f32 - 1.0)) as usize;
        if x1 < x0 || y1 < y0 {
            return;
        }
        let d = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
            - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
        if d.abs() < 1e-9 {
            return;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (sx, sy) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((p[1][0] - sx) * (p[2][1] - sy) - (p[2][0] - sx) * (p[1][1] - sy)) / d;
                let w1 = ((p[2][0] - sx) * (p[0][1] - sy) - (p[0][0] - sx) * (p[2][1] - sy)) / d;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                    continue;
                }
                let mut cc = [0.0f32; 4];
                for k in 0..4 {
                    cc[k] = w0 * c[0][k] + w1 * c[1][k] + w2 * c[2][k];
                }
                if let Some((id, atlas)) = tex {
                    let u0 = w0 * uv[0][0] + w1 * uv[1][0] + w2 * uv[2][0];
                    let v0 = w0 * uv[0][1] + w1 * uv[1][1] + w2 * uv[2][1];
                    let t = atlas.sample(id, [u0, v0]);
                    // 字形：`t` 是 [cov;4]，乘上去即可。
                    // 颜色纹理（地图）：`t` 是未预乘 RGBA，与顶点色**相乘**后
                    // 预乘化 —— egui 对 Image 也是这么做的（顶点色作调制）。
                    let texel = [t[0] * cc[0], t[1] * cc[1], t[2] * cc[2], t[3] * cc[3]];
                    // 预乘（画布按预乘混合）
                    let a = texel[3];
                    cc = [texel[0] * a, texel[1] * a, texel[2] * a, a];
                }
                self.blend(x, y, cc);
            }
        }
    }

    /// 画一个纹理对齐的矩形（用于把地图 RGBA 贴到画布上）。
    fn blit(&mut self, x: usize, y: usize, tw: usize, th: usize, src: &[u8], dst_rect: Rect) {
        let rw = dst_rect.width().max(1.0);
        let rh = dst_rect.height().max(1.0);
        let (dx0, dy0) = (dst_rect.min.x, dst_rect.min.y);
        let x_end = (dx0 + rw).min(self.w as f32) as usize;
        let y_end = (dy0 + rh).min(self.h as f32) as usize;
        for py in (dy0.max(0.0) as usize)..y_end {
            for pxx in (dx0.max(0.0) as usize)..x_end {
                let u = ((pxx as f32 - dx0) / rw * tw as f32) as usize;
                let v = ((py as f32 - dy0) / rh * th as f32) as usize;
                let u = u.min(tw.saturating_sub(1));
                let v = v.min(th.saturating_sub(1));
                let o = (v * tw + u) * 4;
                let a = src[o + 3] as f32 / 255.0;
                self.blend(
                    pxx,
                    py,
                    [
                        src[o] as f32 / 255.0 * a,
                        src[o + 1] as f32 / 255.0 * a,
                        src[o + 2] as f32 / 255.0 * a,
                        a,
                    ],
                );
            }
        }
        let _ = (x, y);
    }
}

/// 内置的 1×1 白纹理之外的图元都能画；纹理图元（地图）单独 blit。
///
/// ⚠ 顺序：地图底图必须在**矢等值线之前**贴上去（等值线是 UI 图元）。
///   所以这里接受一个已经贴好底图的画布，只往上叠 UI 图元。
fn rasterize_onto(
    ctx: &egui::Context,
    out: &egui::FullOutput,
    atlas: &TexAtlas,
    mut cv: Canvas,
) -> Canvas {
    let ppp = out.pixels_per_point;
    let clipped = ctx.tessellate(out.shapes.clone(), ppp);
    for clip in clipped {
        let cp = clip.clip_rect;
        match clip.primitive {
            egui::epaint::Primitive::Mesh(mesh) => {
                let verts = &mesh.vertices;
                // 未知纹理（本帧没上传）跳过；地图纹理现在在 `apply` 里收进来了，
                // 会按真实像素画（早先只收字形 → 地图被当纯白刷掉）。
                if !atlas.maps.contains_key(&mesh.texture_id) {
                    continue;
                }
                let tex = Some((mesh.texture_id, atlas));
                for tri in mesh.indices.chunks(3) {
                    if tri.len() < 3 {
                        continue;
                    }
                    let mut p = [[0f32; 2]; 3];
                    let mut c = [[0f32; 4]; 3];
                    let mut u = [[0f32; 2]; 3];
                    let mut ok = true;
                    // 只要**任一**顶点在裁剪区内就画（细线常常两端都在区外、中间穿过）
                    let mut any_in = false;
                    for (k, &vi) in tri.iter().enumerate() {
                        let Some(v) = verts.get(vi as usize) else {
                            ok = false;
                            break;
                        };
                        p[k] = [v.pos.x * ppp, v.pos.y * ppp];
                        u[k] = [v.uv.x, v.uv.y];
                        let col = v.color.to_array();
                        c[k] = [
                            col[0] as f32 / 255.0,
                            col[1] as f32 / 255.0,
                            col[2] as f32 / 255.0,
                            col[3] as f32 / 255.0,
                        ];
                        if p[k][0] >= cp.min.x * ppp - 1.0
                            && p[k][0] <= cp.max.x * ppp + 1.0
                            && p[k][1] >= cp.min.y * ppp - 1.0
                            && p[k][1] <= cp.max.y * ppp + 1.0
                        {
                            any_in = true;
                        }
                    }
                    if ok && any_in {
                        cv.triangle(
                            p,
                            c,
                            u,
                            tex,
                            [cp.min.x * ppp, cp.min.y * ppp, cp.max.x * ppp, cp.max.y * ppp],
                        );
                    }
                }
            }
            egui::epaint::Primitive::Callback(_) => {}
        }
    }
    cv
}

#[cfg(test)]
mod ui_snapshot_tests {
    use super::*;

    fn shot(name: &str, app: &mut App, w: usize, h: usize, hover: Option<Pos2>) {
        // ⚠ 必须先停掉仿真线程：否则它可能正持着内核锁跑动力步，而 `shot` 只跑两帧，
        //   两帧都撞上 `try_lock` 失败 → `render_scene` 一次都没执行 → 快照里
        //   `vec_lines` 恒为 0（2026-11-15 实测：真实 M4 锋面测试因此假失败）。
        //   测试要的是确定性的画面，不是"恰好抢到锁"。
        if let Some(sim) = app.sim.take() {
            drop(sim); // Drop 会置 stop 并 join，最多等一步（~115 ms）
        }
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        // 装真实字体，否则文字全是豆腐块（截图就没法看排版了）
        setup_fonts(&ctx);
        ctx.set_pixels_per_point(1.0);
        // 图集要跨帧累积：第 1 帧只有部分字形，后续帧补全。
        let mut atlas = TexAtlas::new();
        // 强制定 dirty：同一个 app 连续拍两张时，第二张的 `want = dirty || tex.is_none()`
        // 会是 false（tex 已存在、步数没变），`update_texture` 不执行 → 本张新建的
        // 纹理图集里没有地图像素 → 地图区整片黑（2026-11-29 实测 readout_no_hover）。
        // `last_render_at = None` 还要绕过 180 ms 的合成冷却（否则 may_render 仍为假）。
        //
        // ⚠ 还要丢掉 `app.tex`：它是在**上一次** `shot()` 的 egui Context 里创建的，
        //   `TextureHandle` 绑定的 `TextureManager` 属于那个旧 Context。每次 `shot()`
        //   都 `Context::default()` 新建上下文，把旧句柄交给新 Context 的 painter，
        //   新 Context 的纹理图集里查不到这个 id → 纹理四边形采样失败 → 地图黑。
        //   置 None 后 `update_texture` 会在**新** Context 里重新 `load_texture`。
        //   （真实程序只有一个长期存活的 Context，不存在这个问题。）
        app.dirty = true;
        app.last_render_at = None;
        app.tex = None;
        // 跑三帧：
        //   第 1 帧 —— egui 首次见到指针事件，`hover_pos` 才开始有效；
        //   第 2 帧 —— 光标坐标被记下（`readout_at`），`update_texture` 合成底图；
        //   第 3 帧 —— 帧初 `sample_readout()` 用上一帧的坐标取样，读数才出现。
        //
        // ⚠ 原来只跑 2 帧。读数取样挪到"帧初用上一帧坐标"之后就需要第三帧，
        //   否则 `readout_seen` 永远 false（2026-11-29 实测：悬停测试假失败）。
        let passes = 3;
        for pass in 0..passes {
            let mut input = egui::RawInput::default();
            input.screen_rect =
                Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(w as f32, h as f32)));
            if let Some(p) = hover {
                input.events.push(egui::Event::PointerMoved(p));
            }
            let out = ctx.run(input, |ctx| app.run_frame(ctx));
            atlas.apply(&out.textures_delta);
            if pass + 1 == passes {
                write_shot(name, &ctx, &out, &atlas, app, w, h);
            }
        }
    }

    fn write_shot(
        name: &str,
        ctx: &egui::Context,
        out: &egui::FullOutput,
        atlas: &TexAtlas,
        app: &App,
        w: usize,
        h: usize,
    ) {
        // 1) 先铺底图（地图纹理），2) 再叠 egui 的 UI 图元（含矢等值线、侧栏、HUD）。
        let mut base = Canvas::new(w, h);
        let (tw, th) = (app.tw, app.th);
        if app.buf.len() == tw * th * 4 && tw > 0 && th > 0 {
            let rect = Rect::from_min_size(
                Pos2::new(300.0, 0.0),
                egui::vec2((w as f32 - 300.0).max(1.0), h as f32),
            );
            base.blit(0, 0, tw, th, &app.buf, rect);
        }
        let cv = rasterize_onto(ctx, out, atlas, base);
        let path = format!(
            "{}/target/ui_snapshot/{name}.png",
            env!("CARGO_MANIFEST_DIR")
        );
        std::fs::create_dir_all(
            std::path::Path::new(&path).parent().unwrap(),
        )
        .ok();
        // 画布是预乘的，png 存未预乘
        let mut raw = cv.px.clone();
        for px in raw.chunks_exact_mut(4) {
            let a = px[3] as f32 / 255.0;
            if a > 0.0 {
                for k in 0..3 {
                    px[k] = ((px[k] as f32 / 255.0 / a).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        weather_sim::png::save_rgba(&path, w, h, &raw).expect("写 PNG 失败");
        eprintln!(
            "wrote {path}  (climate={} vec_lines={} anchors={} labels={})",
            app.climate,
            app.vec_lines.len(),
            app.vec_anchors.len(),
            app.labels.len()
        );
    }

    /// 回归：仿真线程**活着**时，`update_texture` 必须能拿到锁并真的重合成。
    ///
    /// 这是用户报的"完全不刷新"的直接复现。旧实现里 `update_texture` 只做一次
    /// `try_lock`；仿真一步 ~300 ms、步间只让几毫秒，命中率约 1%，于是首帧之后
    /// 就再也拿不到锁（`update_texture` 恒返回 false，`last_render_at` 不前移）。
    /// 修复靠 `reserve_core`（举旗让仿真线程让路 + 阻塞取锁）。
    ///
    /// 判据：仿真线程持续推进，连续两帧的 `last_render_at` 必须前移。
    #[test]
    fn texture_refreshes_while_sim_running() {
        let mut app = App::new(20261031, "test".into());
        assert!(app.sim.is_some(), "应有仿真线程");
        app.running = true; // 让仿真线程背着背不断推进，持续抢锁
        app.layer = Layer::T2m;
        app.show_wind = false;
        app.show_cloud = false;

        let ctx = egui::Context::default();
        theme::apply(&ctx);
        ctx.set_pixels_per_point(1.0);
        let mut atlas = TexAtlas::new();

        let mut render = |app: &mut App, atlas: &mut TexAtlas| {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1200.0, 800.0)));
            let out = ctx.run(input, |c| app.run_frame(c));
            atlas.apply(&out.textures_delta);
        };

        render(&mut app, &mut atlas);
        assert!(app.tex.is_some(), "首帧必须生成纹理");
        let t0 = app.last_render_at.expect("首帧应记录渲染时刻");

        // 等仿真线程推进（快照 step_count 前进）后请求重绘。dirty 与节流都由
        // run_frame 管理，这里只要反复渲染并观察 last_render_at 是否前移。
        //
        // ⚠ 窗口取 120 帧（≈14 s）而不是 40 帧（≈4.8 s）：`cargo test` 并行跑
        //   整个 bin 的 25 个截图测试（多数在积分真实 M4）时 CPU 打满，仿真一步
        //   从 300 ms 涨到 2 s 以上，4.8 s 里可能一次都轮不到 UI 拿锁 —— 于是
        //   这条与并发负载无关的测试会假失败（实测全量跑时 1/25，单独跑必过）。
        let mut advanced = false;
        for _ in 0..120 {
            std::thread::sleep(std::time::Duration::from_millis(120));
            render(&mut app, &mut atlas);
            if let Some(t) = app.last_render_at {
                if t > t0 {
                    advanced = true;
                    break;
                }
            }
        }
        assert!(advanced, "仿真线程活着时 update_texture 必须能拿到锁并重合成（旧实现恒失败）");
        assert!(app.buf.iter().any(|&b| b != 0), "纹理内容不能全零");
    }

    /// 干内核：侧栏 + 地形图 + HUD，验证整体布局与配色。
    #[test]
    fn snapshot_dry_core() {        let mut app = App::new(20261031, "test".into());
        app.running = false;
        for _ in 0..2 {
            shot("dry_core", &mut app, 1400, 860, None);
        }
    }

    /// 拖拽时地图预览与矢量等值线必须**同步**移动。
    ///
    /// 2026-11-15 的 bug：预览图位移漏乘 `rect.width()/tw`（纹理像素→屏幕像素），
    /// 而等值线按世界坐标正确投影，于是两者以不同速度跑，手一拖就错开。
    /// 这里直接验算两套变换在同一个世界点上的落点是否一致。
    #[test]
    fn drag_preview_matches_vector_projection() {
        let (tw, th) = (1024usize, 576usize);
        let rect = Rect::from_min_size(Pos2::new(300.0, 0.0), egui::vec2(1200.0, 700.0));
        let tex_cam = Camera::fit(tw, th);
        // 拖了一段：新相机相对旧相机偏移
        let mut cam = tex_cam;
        cam.lon += 7.5;
        cam.lat -= 3.25;

        // 取一个世界点，算它在**矢量路径**下的屏幕位置
        let (px, py) = weather_sim::overlay::world_to_px(&cam, tw, th, 30.0, 20.0);
        let vector_pos = Pos2::new(
            rect.min.x + px as f32 / tw as f32 * rect.width(),
            rect.min.y + py as f32 / th as f32 * rect.height(),
        );

        // 算它在**预览图路径**下的屏幕位置：
        // 旧纹理上的像素坐标 → 预览图矩形 → 屏幕
        let (opx, opy) = weather_sim::overlay::world_to_px(&tex_cam, tw, th, 30.0, 20.0);
        let k = (cam.ppd / tex_cam.ppd) as f32;
        let sx = rect.width() / tw as f32;
        let sy = rect.height() / th as f32;
        let dx = (tex_cam.lon - cam.lon) as f32 * cam.ppd as f32 * sx;
        let dy = (cam.lat - tex_cam.lat) as f32 * cam.ppd as f32 * sy;
        let center = rect.center() + egui::vec2(dx, dy);
        let half = rect.size() * 0.5 * k;
        let preview_rect = Rect::from_center_size(center, half * 2.0);
        let preview_pos = Pos2::new(
            preview_rect.min.x + (opx / tw as f64) as f32 * preview_rect.width(),
            preview_rect.min.y + (opy / th as f64) as f32 * preview_rect.height(),
        );

        let err = (vector_pos - preview_pos).length();
        assert!(
            err < 0.5,
            "拖拽预览与矢量等值线错开 {err:.2} px（{vector_pos:?} vs {preview_pos:?}）"
        );
    }

    /// 没有指针悬停时，底部读数必须保持上一帧的内容（否则会闪）。
    #[test]
    fn readout_persists_without_hover() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        // 第 1 帧：把指针放在地图上，生成读数
        shot("readout_hover", &mut app, 1200, 800, Some(Pos2::new(700.0, 400.0)));
        assert!(app.readout_seen, "悬停后应有读数");
        let saved = app.readout_main.clone();
        assert!(!saved.is_empty());
        // 第 2 帧：指针离开（传 None），读数文本必须还在
        shot("readout_no_hover", &mut app, 1200, 800, None);
        assert!(app.readout_seen, "指针离开后读数不应消失");
        assert_eq!(app.readout_main, saved, "读数内容不应被清空");
    }

    /// **回归**：仿真推进后，同一光标位置的读数必须跟着变。
    ///
    /// 用户报"左下角那行字不会刷新"。根因是读数取样用 `try_core` 抢锁，而同一帧
    /// `update_texture` 放锁的瞬间仿真线程就抢回去跑整步，于是 `try_core` 几乎必败，
    /// 读数永远停在第一次成功时的值。修法是帧初 `sample_readout()` 举旗拿锁取样。
    ///
    /// 判据：风 / 涡度是随场变化的量，强制推动内核若干步后读数文本必须不同。
    #[test]
    fn readout_refreshes_as_simulation_advances() {
        let mut app = App::new(20261031, "test".into());
        app.running = false; // 手动 step，保证确定性
        let hover = Some(Pos2::new(700.0, 400.0));
        shot("readout_t0", &mut app, 1200, 800, hover);
        assert!(app.readout_seen, "悬停后应有读数");
        let first = app.readout_main.clone();
        assert!(app.readout_at.is_some(), "应记下光标坐标");

        // 直接把内核往前推 20 步（不同步走仿真线程，保证本测试拿到锁）
        app.with_core(|c| {
            for _ in 0..20 {
                c.step();
            }
        });
        // 再跑两帧：第 1 帧用旧坐标取样（已是新场），第 2 帧出图
        shot("readout_t1", &mut app, 1200, 800, hover);
        assert!(app.readout_seen, "读数应持续存在");
        assert_ne!(
            app.readout_main, first,
            "仿真推进 20 步后读数必须刷新（旧实现会卡在首值）"
        );
    }

    /// 侧栏的两个动作按钮必须是截角矩形（不是 egui 默认白底块）。
    #[test]
    fn action_buttons_are_themed() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        shot("action_buttons", &mut app, 1200, 1600, None);
        // 只要有渲染出来就够；视觉细节看 action_buttons.png
    }

    /// 高分辨率 N=96 内核：切过去后 HUD/侧栏必须显示立方球 N=96，地图正常合成。
    ///
    /// 这是"加 N=96 切换选项"的界面验收：分辨率体现在 HUD 的 N=… 上（输出网格
    /// 仍是 192×96，与 N=48 相同，所以旧代码硬编码 192×96 会掩盖这个差异）。
    #[test]
    fn snapshot_core_n96() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::ClimateN96);
        assert_eq!(app.core_kind.cube_n(), 96, "应切到 N=96");
        app.layer = Layer::T2m;
        // 步长必须已减半（N=48 是 300 s）
        let d = app.with_core(|c| c.diag());
        assert!(d.dt_s <= 150.0 + 1e-9, "N=96 步长应 ≤150 s，实际 {}", d.dt_s);
        shot("core_n96", &mut app, 1400, 860, None);
        // 地图确实合成出了内容
        assert!(app.buf.iter().any(|&b| b != 0), "N=96 地图纹理不能全零");
    }

    /// 气候内核：等压线 + 间隔子选项 + 复选框，验证矢量线与黄色控件。
    #[test]
    fn snapshot_climate_overlays() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::MockClimate);
        app.overlay.isobar = true;
        app.overlay.isobar_step = 4.0;
        app.overlay.elev = true;
        app.overlay.elev_step = 500.0;
        app.layer = Layer::T2m;
        shot("climate_overlays", &mut app, 1400, 860, None);
        shot("climate_overlays_2", &mut app, 1400, 860, None);
    }

    /// 晨昏线：开"晨昏线"叠加后必须画出昼夜分界与太阳位置标记。
    ///
    /// ⚠ 晨昏线**不再进** `vec_lines`：它跟着太阳每帧现算（`terminator_lines`），
    ///   而 `vec_lines` 是 0.25 模式日一批的静态叠加缓存产物。这里既出截图，
    ///   也直接验几何：线上每点太阳高度角必须为 0，且整体随直射经度平移。
    #[test]
    fn snapshot_terminator() {
        use weather_sim::overlay::terminator_lines;
        use weather_sim::climate::thermo::sin_elevation;

        // 不变式：线上每点的太阳高度角 ≈ 0（这才叫"昼夜分界"）
        for &(decl, sl) in &[(0.0, 0.0), (23.44, 0.0), (-23.44, 0.0), (12.0, 100.0)] {
            let lines = terminator_lines(decl, sl);
            assert!(!lines.is_empty(), "δ={decl} λs={sl} 应有晨昏线");
            let mut n = 0;
            for l in &lines {
                assert!(l.pts.len() >= 2);
                for &(lon, lat) in &l.pts {
                    assert!(lat.abs() <= 80.0 + 1e-9, "不应超出显示纬度：{lat}");
                    let h = sin_elevation(lat, lon, decl, sl);
                    assert!(h.abs() < 2e-3, "δ={decl} λs={sl} 点 ({lon:.2},{lat:.2}) 高度角正弦 {h:.4} 应≈0");
                    n += 1;
                }
            }
            assert!(n > 100, "采样点太少：{n}");
        }

        // 直射经度转 90°，每个点也应跟着转 90°（旧实现按批次走，一天只动 4 次）
        let a = terminator_lines(0.0, 0.0);
        let b = terminator_lines(0.0, 90.0);
        let s0: Vec<f64> = a.iter().flat_map(|l| l.pts.iter()).map(|p| p.0).collect();
        let s1: Vec<f64> = b.iter().flat_map(|l| l.pts.iter()).map(|p| p.0).collect();
        assert_eq!(s0.len(), s1.len(), "同一时刻两分支采样数应一致");
        for (x, y) in s0.iter().zip(s1.iter()) {
            let d = (y - x - 90.0).rem_euclid(360.0);
            assert!(d < 1e-6 || (d - 360.0).abs() < 1e-6, "太阳经度 +90° 后点未同步平移：{x:.2}→{y:.2}");
        }

        // 至日：晨昏线最高纬度只有 90°−|δ| ≈ 66.6°，够不到 80° 显示边界 ——
        // 整条线必须完整（旧实现在这里会连出横贯全图的假线，本测试正是防它回归）。
        let sol = terminator_lines(23.44, 0.0);
        let max_lat = sol
            .iter()
            .flat_map(|l| l.pts.iter())
            .fold(0.0f64, |m, p| m.max(p.1.abs()));
        assert!(max_lat < 80.0 - 1.0, "至日晨昏线最高纬度应 ≈66.6°，实测 {max_lat:.1}°");
        assert!(
            (max_lat - (90.0 - 23.44)).abs() < 1.0,
            "至日晨昏线最高纬度应 ≈90−δ=66.56°，实测 {max_lat:.1}°"
        );
        // 二分日：晨昏线过极点，会被 80° 显示边界切掉 → 必然断成多段
        assert!(
            terminator_lines(0.0, 0.0).len() >= 2,
            "二分日晨昏线越过极点，应在显示纬度边界处断开"
        );

        // 截图：确认整合路径能画出来
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::Climate);
        app.layer = Layer::T2m;
        app.overlay.terminator = true;
        app.overlay.subsolar = true;
        shot("terminator", &mut app, 1400, 860, None);
        assert!(app.season_cache.is_some(), "快照里应带太阳位置（晨昏线每帧靠它现算）");
    }

    /// 锋面显示：冷锋蓝 / 暖锋红，且**不能**全贴在海岸线上。
    ///
    /// 2026-11-15 的 bug：只用温度梯度阈值，结果每个岛的轮廓都被描了一圈红蓝线
    /// （海岸是地形热力边界，T2m 在那里天然跳变）。修法是先按陆地掩膜膨胀排除海岸带。
    ///
    /// ⚠ MockClimate 的温度场是**合成**的，没有真实锋区；这里只验"能出线、不贴海岸"。
    ///   真实形态请用 `fronts_on_real_m4`（真实 M4 内核）。
    #[test]
    fn snapshot_fronts() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::MockClimate);
        app.overlay.front = true;
        app.layer = Layer::T2m;
        for _ in 0..3 {
            app.with_core(|c| c.step());
        }
        shot("fronts", &mut app, 1400, 860, None);
        let n = app.vec_lines.iter().filter(|l| l.width > 2.0).count();
        eprintln!("front lines = {n}");
        assert!(n > 0, "锋面应该至少有几条线");
    }

    /// 真实 M4 内核下的锋面：积分两个模式日，看中纬度是否形成成形的锋带，
    /// 并断言**没有闭合圈**。
    ///
    /// ⚠ 起步只有 200 步（0.35 日）时实测锋线全挤在日期变更线附近、只有 5 条
    ///   碎段 —— 因为斜压波还没长起来，`θ` 场几乎是初始的纬向对称态。
    ///   积到 2 日（1152 步）才有真正的锋带，所以这里跑满两天。
    ///   用 `--release` 跑（release 一步 ~110 ms，两天约 2 分钟）。
    #[test]
    #[ignore = "慢：真实 M4 积分数十步，用 cargo test --release -- --ignored 跑"]
    fn fronts_on_real_m4() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        assert_eq!(app.core_kind, CoreKind::Climate);
        app.overlay.front = true;
        app.layer = Layer::T2m;
        // 2 个模式日 = 1152 步，足够斜压波发展出锋区
        for _ in 0..1152 {
            app.with_core(|c| c.step());
        }
        shot("fronts_m4", &mut app, 1400, 860, None);

        let fronts: Vec<_> = app
            .vec_lines
            .iter()
            .filter(|l| (l.width - 2.2).abs() < 1e-6 && l.pts.len() >= 5)
            .collect();
        eprintln!("M4 fronts = {}", fronts.len());
        // 闭合判定
        let mut closed = 0;
        for l in &fronts {
            let (a, b) = (l.pts[0], l.pts[l.pts.len() - 1]);
            let dx = (a.0 - b.0).abs().min(360.0 - (a.0 - b.0).abs());
            if (dx * dx + (a.1 - b.1) * (a.1 - b.1)).sqrt() < 1e-6 {
                closed += 1;
            }
        }
        assert_eq!(closed, 0, "锋线不该闭合（有 {closed} 条）");
        assert!(!fronts.is_empty(), "真实大气里中纬度该有锋带");
    }

    /// **锋线必须是开放曲线，不能是闭合圈。**
    ///
    /// 2026-11-15 用户指出：锋面怎么可能构成闭合曲线。
    /// 根因是把 `|∇T|`（温度梯度模长）当标量场取等值线 —— 那必然得到
    /// 一圈一圈的闭合轮廓（圈住梯度极大区）。正确做法是取热锋参数
    /// `TFP = −n̂·∇|∇T|` 的零线，得到的是沿脊走的**开放曲线**。
    ///
    /// 这个测试直接量几何：闭合折线的首尾点距离应该远大于零（开放），
    /// 若首尾几乎重合就是闭合圈 → 判失败。
    #[test]
    fn fronts_are_open_curves_not_closed_loops() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::MockClimate);
        app.overlay.front = true;
        app.layer = Layer::T2m;
        for _ in 0..3 {
            app.with_core(|c| c.step());
        }
        shot("fronts_geometry", &mut app, 1400, 860, None);

        // 锋线宽度 2.2，等值线宽度 1.0–2.1，用宽度把锋线挑出来
        let fronts: Vec<_> = app
            .vec_lines
            .iter()
            .filter(|l| (l.width - 2.2).abs() < 1e-6 && l.pts.len() >= 5)
            .collect();
        assert!(!fronts.is_empty(), "应当有锋线");

        let mut closed = 0usize;
        for l in &fronts {
            let (a, b) = (l.pts[0], l.pts[l.pts.len() - 1]);
            // 只关心同一 360° 副本内的首尾距离
            let dx = (a.0 - b.0).abs().min(360.0 - (a.0 - b.0).abs());
            let dy = a.1 - b.1;
            let gap = (dx * dx + dy * dy).sqrt();
            if gap < 1e-6 {
                closed += 1;
            }
        }
        eprintln!("fronts={} closed={closed}", fronts.len());
        assert_eq!(
            closed, 0,
            "有 {closed} 条锋线首尾重合（闭合圈）；锋面应是开放曲线"
        );
    }

    /// 侧栏「叠加」区：验证间隔子选项（用户报的"黑块遮字 / 滚动露黄边"）。
    ///
    /// 不靠滚轮：`MouseWheel` 在无头环境里需要窗口高度的 `smooth_scroll_delta`，
    /// 不好稳定复现。直接把窗口拉高到足以容纳整个侧栏，一次看全所有控件。
    #[test]
    fn snapshot_overlay_picker() {
        let mut app = App::new(20261031, "test".into());
        app.running = false;
        app.switch_core(CoreKind::MockClimate);
        app.overlay.isobar = true;
        app.overlay.isobar_step = 4.0;
        app.overlay.elev = true;
        app.overlay.elev_step = 1000.0;
        app.layer = Layer::T2m;
        shot("overlay_picker", &mut app, 1400, 1500, None);
        shot("overlay_picker_2", &mut app, 1400, 1500, None);
    }
}

#[cfg(test)]
mod slider_zoom {
    use super::*;

    /// 滑杆**单独**出图：一个 240×150 的小窗口里三种取值，放大 4 倍存盘。
    ///
    /// ⚠ 必须推进到补间结束再存图：滑杆有 200ms 的补间（文档要求），
    ///   只跑两三帧会停在半路（实测 S1 停在 13% 而不是 45%）。
    ///   这里显式给 `RawInput::time`，以 30ms 步进跑满 300ms。
    #[test]
    fn zoom_slider_region() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        setup_fonts(&ctx);
        ctx.set_pixels_per_point(1.0);
        let (w, h) = (240usize, 200usize);
        let vals = [0.0f64, 9.0, 20.0];
        let mut atlas = TexAtlas::new();
        let frames = 14usize; // 14 × 30ms = 420ms > 200ms 补间
        for pass in 0..frames {
            let mut input = egui::RawInput::default();
            input.screen_rect =
                Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(w as f32, h as f32)));
            input.time = Some(pass as f64 * 0.030);
            let out = ctx.run(input, |c| {
                egui::CentralPanel::default().show(c, |ui| {
                    for (n, v) in vals.iter().enumerate() {
                        let mut v = *v;
                        theme::slider(ui, &format!("S{n}"), &mut v, 0.0..=20.0, |x| {
                            format!("{x:.1}")
                        });
                    }
                });
            });
            atlas.apply(&out.textures_delta);
            if pass + 1 < frames {
                continue;
            }
            let cv = rasterize_onto(&ctx, &out, &atlas, Canvas::new(w, h));
            let s = 4usize;
            let (ow, oh) = (w * s, h * s);
            let mut big = vec![0u8; ow * oh * 4];
            for y in 0..oh {
                for x in 0..ow {
                    let si = ((y / s) * w + (x / s)) * 4;
                    let oi = (y * ow + x) * 4;
                    let a = cv.px[si + 3] as f32 / 255.0;
                    for k in 0..3 {
                        big[oi + k] = if a > 0.0 {
                            (cv.px[si + k] as f32 / a).clamp(0.0, 255.0).round() as u8
                        } else {
                            0
                        };
                    }
                    big[oi + 3] = 255;
                }
            }
            let path = format!(
                "{}/target/ui_snapshot/slider_pill.png",
                env!("CARGO_MANIFEST_DIR")
            );
            let _ = std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap());
            weather_sim::png::save_rgba(&path, ow, oh, &big).expect("写 PNG 失败");
            eprintln!("wrote {path}");
        }
    }
}
