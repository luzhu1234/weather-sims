//! 终末地（Arknights: Endfield）风格主题。
//!
//! 色值与几何**直接取自官方设计社区文档的构建产物**
//! （icaruszezen.github.io/endfield-ui 的 `entry-client-*.css` 自定义属性），
//! 不是凭印象调的：
//!
//! ```text
//! --color-signal:      #fffa00   ← 唯一的信号色（不是橙！）
//! --color-neutral-950: #141414   --color-neutral-900: #191919
//! --color-neutral-800: #383838   --color-neutral-700: #484848
//! --color-neutral-600: #626262   --color-neutral-400: #b3b3b3
//! --color-neutral-100: #f2f2f2   --color-neutral-50:  #fafafa
//! --color-alert:       #f62a2a   --color-notice:      #fc6c00
//! --color-gain:        #bce41d   --color-data:        #2a84b4
//! --cut-sm: 6px  --cut-md: 10px  --cut-lg: 16px
//! --duration-fast: .2s  --duration-base: .3s
//! ```
//!
//! 文档给的六条原则，本文件逐条落实：
//!   1. 大面积只用中性色，信号黄只出现在"真正需要看一眼"的地方；
//!   2. 主视觉占大面积偏心，导航/标签/说明贴边；
//!   3. 形状语义：直角与截角=机械/操作，圆与弧=仪表，胶囊=筛选与短状态；
//!   4. 字体两层：中文无衬线读内容，拉丁/等宽做结构（分区名、编号、微标签）；
//!   5. 纹理预算：斜纹/网格/点阵**每屏只选一两种**（这里只留斜纹带）；
//!   6. 动效 0.2–0.3 s，只做位移/擦入/明暗反转，**不用弹跳**。

use eframe::egui::{
    self, Align2, Color32, Context, FontId, Painter, Pos2, Rect, Sense, Stroke, Ui, Vec2,
};

// ---------------------------------------------------------------- 色板

/// 页面底色（neutral-950）
pub const BG_BASE: Color32 = Color32::from_rgb(0x14, 0x14, 0x14);
/// 面板底色（neutral-900）
pub const BG_PANEL: Color32 = Color32::from_rgb(0x19, 0x19, 0x19);
/// 凹陷区（滑槽 / 输入框）
pub const BG_SUNK: Color32 = Color32::from_rgb(0x10, 0x10, 0x10);
/// 抬升区（卡片 / hover 底，neutral-800）
pub const BG_RAISED: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
/// 常规描边（neutral-800）
pub const LINE: Color32 = Color32::from_rgb(0x38, 0x38, 0x38);
/// 强描边 / hover（neutral-700）
pub const LINE_STRONG: Color32 = Color32::from_rgb(0x62, 0x62, 0x62);
/// **信号色**：中性色之外唯一的高饱和色，只用于当前值 / 当前状态 / 当前选区。
pub const SIGNAL: Color32 = Color32::from_rgb(0xFF, 0xFA, 0x00);
/// 信号色的暗版（选中底 / 描边，避免整块刺眼）
pub const SIGNAL_DIM: Color32 = Color32::from_rgb(0x4A, 0x47, 0x00);
/// 主文本（neutral-100）
pub const TXT: Color32 = Color32::from_rgb(0xF2, 0xF2, 0xF2);
/// 次文本（neutral-400）
pub const TXT_DIM: Color32 = Color32::from_rgb(0xC8, 0xC8, 0xC8);
/// 微标签。
///
/// ⚠ 原先用 neutral-600 `#626262`，在 `#191919` 面板上的对比度只有 **2.97**，
///   远低于 WCAG AA 的 4.5 —— 实测确实"和背景太像、看不清"。
///   提到 `#9A9A9A` 后对比度约 **6.5**，仍然是弱化的一档，但读得清。
pub const TXT_FAINT: Color32 = Color32::from_rgb(0x9A, 0x9A, 0x9A);
/// 正常 / 运行中（gain）
pub const OK: Color32 = Color32::from_rgb(0xBC, 0xE4, 0x1D);
/// 异常（alert）
pub const BAD: Color32 = Color32::from_rgb(0xF6, 0x2A, 0x2A);
/// 提示（notice）
pub const NOTICE: Color32 = Color32::from_rgb(0xFC, 0x6C, 0x00);
/// 数据高亮（data）
pub const DATA: Color32 = Color32::from_rgb(0x2A, 0x84, 0xB4);

/// 截角尺寸（与文档 `--cut-*` 一致）
pub const CUT_SM: f32 = 6.0;
pub const CUT_MD: f32 = 10.0;
pub const CUT_LG: f32 = 16.0;

// 旧名兼容（侧栏与地图装饰仍在用）。语义已改成信号黄。
pub const ACCENT: Color32 = SIGNAL;
pub const ACCENT_DIM: Color32 = SIGNAL_DIM;
pub const AMBER: Color32 = SIGNAL;

// ---------------------------------------------------------------- 动效令牌
//
// 全部取自 docs/design/foundations/motion.md 与 packages/ui/src/styles/theme.css：
//
//   --duration-instant: 50ms   按下的即时反馈
//   --duration-fast:    200ms  颜色、透明度
//   --duration-base:    300ms  位移、展开、形变（默认档）
//   --duration-slow:    400ms  较大面积移动
//   --duration-slower:  600ms  入场
//
// ⚠ 规范明令禁止的，这里一条都不做：
//   · 弹跳/回弹/果冻缓动（不用 back_* / bounce_*）
//   · 悬停放大、上浮、加阴影（悬停只换色）
//   · 按下缩小（只换深一档颜色）
//   · 给跟手的位置加过渡（拖动中的滑块必须贴着指针）

/// 50ms：按下的即时反馈
pub const D_INSTANT: f32 = 0.050;
/// 200ms：颜色 / 透明度（也是"退场"和"小件进出"的时长）
pub const D_FAST: f32 = 0.200;
/// 300ms：位移、展开、形变——默认档（也是"入场"）
pub const D_BASE: f32 = 0.300;
/// 400ms：较大面积移动
pub const D_SLOW: f32 = 0.400;
/// 600ms：入场（整块、标志性动画）
pub const D_SLOWER: f32 = 0.600;

/// 方向位移：贴着触发元素出来的浮层 4px，大面积 / 贴视口边缘 8px。
pub const SHIFT: f32 = 4.0;
pub const SHIFT_LG: f32 = 8.0;

/// `ease-standard` = CSS `ease` = cubic-bezier(0.25, 0.1, 0.25, 1)。
///
/// 规范说"官网多数过渡没有显式声明缓动，用的就是浏览器默认值"，
/// 所以这里必须**精确**实现 CSS ease，而不是拿 emath 的 cubic_out 近似——
/// 后者起手更陡，悬停换色会显得"啪"一下。
pub fn ease_standard(t: f32) -> f32 {
    cubic_bezier(0.25, 0.1, 0.25, 1.0, t)
}

/// `ease-in-out` = cubic-bezier(0.42, 0, 0.58, 1)。往返位移、面板展开。
pub fn ease_emphasis(t: f32) -> f32 {
    cubic_bezier(0.42, 0.0, 0.58, 1.0, t)
}

/// `ease-out` = cubic-bezier(0, 0, 0.58, 1)。入场、从屏幕外进来。
pub fn ease_exit(t: f32) -> f32 {
    cubic_bezier(0.0, 0.0, 0.58, 1.0, t)
}

/// 三次贝塞尔求值：给定控制点，先用牛顿法反解参数 x(t)=progress，再取 y。
///
/// CSS 的 `cubic-bezier` 就是这样定义的，所以这里的曲线与浏览器逐点一致。
fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, progress: f32) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    // x(s) = 3(1-s)²s·x1 + 3(1-s)s²·x2 + s³
    let bez = |a: f32, b: f32, s: f32| {
        let u = 1.0 - s;
        3.0 * u * u * s * a + 3.0 * u * s * s * b + s * s * s
    };
    // 牛顿迭代反解 s（4 次足够，x 在这些控制点下单调）
    let mut s = p;
    for _ in 0..4 {
        let x = bez(x1, x2, s) - p;
        let u = 1.0 - s;
        let dx = 3.0 * u * u * x1 + 6.0 * u * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2);
        if dx.abs() < 1e-6 {
            break;
        }
        s = (s - x / dx).clamp(0.0, 1.0);
    }
    bez(y1, y2, s)
}

// ---------------------------------------------------------------- 几何

/// 右下截角矩形（文档 `.cut-br`）。
///
/// egui 没有 clip-path，用"填充多边形 + 逐边描边"复刻：
/// `polygon(0 0, 100% 0, 100% (100%−c), (100%−c) 100%, 0 100%)`。
/// 这是文档里最主要的"机械感"载体。
pub fn cut_br(p: &Painter, r: Rect, cut: f32, fill: Color32, stroke: Color32) {
    let c = cut.min(r.height() * 0.5).min(r.width() * 0.5);
    let pts = vec![
        r.left_top(),
        r.right_top(),
        Pos2::new(r.right(), r.bottom() - c),
        Pos2::new(r.right() - c, r.bottom()),
        r.left_bottom(),
    ];
    p.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
    if stroke != Color32::TRANSPARENT {
        let s = Stroke::new(1.0_f32, stroke);
        for i in 0..pts.len() {
            p.line_segment([pts[i], pts[(i + 1) % pts.len()]], s);
        }
    }
}

/// 左上 + 右下双截角（文档 `.cut-diagonal`），用于"重要但非操作"的块。
pub fn cut_diag(p: &Painter, r: Rect, cut: f32, fill: Color32, stroke: Color32) {
    let c = cut.min(r.height() * 0.5).min(r.width() * 0.5);
    let pts = vec![
        Pos2::new(r.left() + c, r.top()),
        r.right_top(),
        Pos2::new(r.right(), r.bottom() - c),
        Pos2::new(r.right() - c, r.bottom()),
        r.left_bottom(),
        Pos2::new(r.left(), r.top() + c),
    ];
    p.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
    if stroke != Color32::TRANSPARENT {
        let s = Stroke::new(1.0_f32, stroke);
        for i in 0..pts.len() {
            p.line_segment([pts[i], pts[(i + 1) % pts.len()]], s);
        }
    }
}

// ---------------------------------------------------------------- 动效时长

/// 动画时长。
///
/// ⚠ 2026-11-14：这里原来会"自动探测"系统的减少动效设置（读注册表
///   `HKCU\Control Panel\Accessibility\MessageDuration` + 环境变量）。
///   两个问题：① 每次进程启动都要 fork 一个 `reg.exe`，白白吃启动时间；
///   ② 探测结果是隐藏状态，动效没了却不知道为什么，反而难排查。
///   用户要求去掉自动探测 —— 现在固定返回给定值，不再读任何外部开关。
pub fn dur(d: f32) -> f32 {
    d
}

/// egui 内置控件的动画时长（秒）。egui 默认是 1/12 s ≈ 83 ms，
/// 与本规范的 200 ms（`--duration-fast`）不一致，这里统一。
pub fn builtin_anim_time() -> f32 {
    dur(D_FAST)
}

// ---------------------------------------------------------------- 全局样式

/// 注入 egui 样式：深色中性底、信号黄强调、零圆角、紧凑间距。
pub fn apply(ctx: &Context) {
    ctx.style_mut(|s| {
        let v = &mut s.visuals;
        v.dark_mode = true;
        v.override_text_color = Some(TXT);
        v.panel_fill = BG_PANEL;
        v.window_fill = BG_PANEL;
        v.extreme_bg_color = BG_SUNK;
        v.faint_bg_color = BG_SUNK;
        v.window_stroke = Stroke::new(1.0_f32, LINE);
        v.hyperlink_color = SIGNAL;
        v.error_fg_color = BAD;
        v.warn_fg_color = NOTICE;
        v.window_corner_radius = Default::default();
        v.menu_corner_radius = Default::default();
        v.selection.bg_fill = SIGNAL_DIM;
        v.selection.stroke = Stroke::new(1.0_f32, SIGNAL);

        let zero = Default::default();
        for w in [
            &mut v.widgets.noninteractive,
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
        ] {
            w.corner_radius = zero;
            w.fg_stroke = Stroke::new(1.0_f32, TXT_DIM);
            w.bg_stroke = Stroke::new(1.0_f32, LINE);
        }
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TXT_FAINT);
        v.widgets.inactive.bg_fill = BG_SUNK;
        v.widgets.hovered.bg_fill = BG_RAISED;
        // hover 才亮信号色 —— 文档"信号色只出现在需要看一眼的地方"
        v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, SIGNAL);
        v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TXT);
        v.widgets.active.bg_fill = SIGNAL_DIM;
        v.widgets.active.bg_stroke = Stroke::new(1.0_f32, SIGNAL);
        v.widgets.active.fg_stroke = Stroke::new(1.0_f32, SIGNAL);

        s.spacing.item_spacing = Vec2::new(7.0, 5.0);
        s.spacing.button_padding = Vec2::new(11.0, 3.0);
        s.spacing.menu_margin = Default::default();
        s.spacing.slider_width = 108.0;
        // egui 内置控件（checkbox 的勾、radio 的圆点、窗口动画）的时长：
        // 默认 1/12 s ≈ 83 ms，与本规范的 200 ms 不符。
        s.animation_time = builtin_anim_time();
    });
}

// ---------------------------------------------------------------- 组件

/// 分区标题（文档 elements/section-title）：信号黄竖条 + 中文主标题 + 拉丁微标签 + 发丝线。
///
/// 文档原则 4："两层字体 —— 中文读内容，拉丁做结构"。
///
/// 入场（规范"入场：滑块揭示"）：灰色块从左侧滑入 → 块里箭头转正 → 文字淡入，
/// 顺序"块 → 箭头 → 字"，每步错开约 0.1 s；各 300ms `ease-out`。
/// 这里做成"竖条从 0 长到满 + 文字淡入 + 拉丁小字更晚淡入"的等价版：
/// 侧栏的标题不适合整块滑入（会盖住旁边的数据），只保留同一节奏的入场。
pub fn section(ui: &mut Ui, zh: &str, en: &str) {
    ui.add_space(8.0);
    let h = 17.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::hover());
    // 每个标题的身份：按"中文标题文本"区分，首次出现时播放一次入场
    let id = egui::Id::new(("sect", zh));
    let born = ui.ctx().animate_bool_with_time(id, true, dur(D_BASE));
    let block = ease_exit(born);
    let text_a = ease_exit(((born - 0.33) / 0.67).clamp(0.0, 1.0));
    let en_a = ease_exit(((born - 0.55) / 0.45).clamp(0.0, 1.0));
    if born > 0.0 && born < 1.0 {
        ui.ctx().request_repaint();
    }
    let _ = resp;
    let p = ui.painter();
    // 竖条：高度随入场长出来（"块先到"）
    let bar_h = (h - 5.0) * block;
    if bar_h > 0.5 {
        p.rect_filled(
            Rect::from_center_size(
                Pos2::new(rect.min.x + 1.5, rect.min.y + 2.5 + (h - 5.0) * 0.5),
                Vec2::new(3.0, bar_h),
            ),
            0.0,
            SIGNAL,
        );
    }
    // 中文：向左让位 4px 淡入归位（规范"方向位移 --motion-shift"）
    let dx = SHIFT * (1.0 - text_a);
    p.text(
        rect.min + Vec2::new(10.0 + dx, h * 0.5),
        Align2::LEFT_CENTER,
        zh,
        FontId::proportional(12.0),
        TXT.gamma_multiply(text_a),
    );
    p.text(
        rect.max - Vec2::new(1.0 + dx, 0.0),
        Align2::RIGHT_CENTER,
        en,
        FontId::monospace(9.5),
        TXT_FAINT.gamma_multiply(en_a),
    );
    p.line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        Stroke::new(1.0_f32, LINE.gamma_multiply(block.max(0.15))),
    );
    ui.add_space(3.0);
}

/// 静态标记：不带入场的分区标题（用于每帧都要重排的地方，避免重播）。
pub fn section_static(ui: &mut Ui, zh: &str, en: &str) {
    ui.add_space(8.0);
    let h = 17.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::hover());
    let p = ui.painter();
    p.rect_filled(
        Rect::from_min_size(rect.min + Vec2::new(0.0, 2.5), Vec2::new(3.0, h - 5.0)),
        0.0,
        SIGNAL,
    );
    p.text(
        rect.min + Vec2::new(10.0, h * 0.5),
        Align2::LEFT_CENTER,
        zh,
        FontId::proportional(12.0),
        TXT,
    );
    p.text(
        rect.max - Vec2::new(1.0, 0.0),
        Align2::RIGHT_CENTER,
        en,
        FontId::monospace(9.5),
        TXT_FAINT,
    );
    p.line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        Stroke::new(1.0_f32, LINE),
    );
    ui.add_space(3.0);
}

/// 数据行：左标签（次色）+ 右等宽读数。
pub fn data_row(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(11.0).color(TXT_DIM));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(value).monospace().size(11.5).color(color));
        });
    });
}

/// 状态点（圆 = 仪表语义，文档 shape 规则），外圈淡环提升深底可读性。
pub fn dot(ui: &mut Ui, color: Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    let c = r.center();
    ui.painter().circle_filled(c, 3.5, color);
    ui.painter()
        .circle_stroke(c, 5.0, Stroke::new(1.0_f32, color.gamma_multiply(0.45)));
}

/// 斜纹带（文档 elements/stripes-and-strips）。
///
/// ⚠ 文档原则 5"每屏只选一两种纹理"：只在侧栏头尾各用一次，别散布到每个区块。
pub fn stripes(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 5.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, BG_SUNK);
    let mut x = rect.left() - 5.0;
    while x < rect.right() {
        p.line_segment(
            [Pos2::new(x, rect.bottom()), Pos2::new(x + 5.0, rect.top())],
            Stroke::new(2.0_f32, TXT_FAINT.gamma_multiply(0.6)),
        );
        x += 8.0;
    }
}

/// 旧名兼容。
pub fn hazard_bar(ui: &mut Ui) {
    stripes(ui);
}

/// 工程角标（文档 elements/brackets-and-markers）：四角 L 形。
pub fn corner_brackets(p: &Painter, rect: Rect, len: f32, color: Color32) {
    corner_brackets_anim(p, rect, len, color, 1.0);
}

/// 角标入场（规范 `animate-bracket-in`）：八段短线**各自从角的顶点伸到满长**，200ms。
///
/// `t` 是 0→1 的进度；每段线的长度 = len·t，起点固定在角的顶点。
/// 规范补注："消失是直接消失"（不做反向），所以退场不调这个。
pub fn corner_brackets_anim(p: &Painter, rect: Rect, len: f32, color: Color32, t: f32) {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.005 {
        return;
    }
    let l0 = len * t;
    let s = Stroke::new(1.5_f32, color);
    let (l, r, tp, b) = (rect.left(), rect.right(), rect.top(), rect.bottom());
    p.line_segment([Pos2::new(l, tp), Pos2::new(l + l0, tp)], s);
    p.line_segment([Pos2::new(l, tp), Pos2::new(l, tp + l0)], s);
    p.line_segment([Pos2::new(r, tp), Pos2::new(r - l0, tp)], s);
    p.line_segment([Pos2::new(r, tp), Pos2::new(r, tp + l0)], s);
    p.line_segment([Pos2::new(l, b), Pos2::new(l + l0, b)], s);
    p.line_segment([Pos2::new(l, b), Pos2::new(l, b - l0)], s);
    p.line_segment([Pos2::new(r, b), Pos2::new(r - l0, b)], s);
    p.line_segment([Pos2::new(r, b), Pos2::new(r, b - l0)], s);
}

/// 面板 Frame：截角底 + 描边 + 紧凑内边距。
pub fn panel_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0_f32, LINE))
        .inner_margin(egui::Margin::symmetric(10, 8))
}

/// 主视图 Frame。
pub fn base_frame() -> egui::Frame {
    egui::Frame::new().fill(BG_BASE)
}

/// 颜色线性插值（用于悬停换色的补间）。
pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(
        f(a.r(), b.r()),
        f(a.g(), b.g()),
        f(a.b(), b.b()),
        f(a.a(), b.a()),
    )
}

/// 悬停进度 0→1，用 `--duration-fast` + `ease-standard`。
///
/// ⚠ 规范："悬停只换色，不上浮、不放大、不加阴影"。
///   所以这里返回的只是一个**颜色插值权重**，调用方只拿它混颜色。
///   悬停时请求重绘，动画才会走起来（否则静止界面不会刷新）。
pub fn hover_t(ui: &Ui, id: egui::Id, hovered: bool) -> f32 {
    let target = if hovered { 1.0 } else { 0.0 };
    let raw = ui.ctx().animate_value_with_time(id, target, dur(D_FAST));
    // egui 的 animate_value 是线性的；这里套上 CSS 的 ease 曲线
    let t = ease_standard(raw);
    if (raw - target).abs() > 1e-3 {
        ui.ctx().request_repaint();
    }
    t
}

/// 布尔量的补间（记号淡入淡出、选中态变化），带指定的缓动。
pub fn anim_bool(ui: &Ui, id: egui::Id, on: bool, seconds: f32, ease: fn(f32) -> f32) -> f32 {
    let raw = ui.ctx().animate_bool_with_time(id, on, dur(seconds));
    if raw > 0.0 && raw < 1.0 {
        ui.ctx().request_repaint();
    }
    ease(raw)
}

/// 胶囊标签（文档 shape 语义：胶囊 = 筛选 / 短状态）。返回是否被点击。
///
/// 动效：底/字/描边各自补间 `D_FAST` + `ease-standard`。
/// 选中态不用位移（规范："状态与字色在选中的那一刻就变"）。
pub fn pill(ui: &mut Ui, text: &str, active: bool) -> bool {
    let font = FontId::proportional(10.5);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font.clone(), TXT_DIM);
    let size = galley.size() + Vec2::new(18.0, 6.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), text)
    });
    let id = resp.id;
    let t = anim_bool(ui, id.with("sel"), active, D_FAST, ease_standard);
    let h = hover_t(ui, id.with("hov"), resp.hovered() && !active);
    let pressed = resp.is_pointer_button_down_on();
    // 选中：暗底 → 信号黄；未选中：凹陷底 → hover 抬升一档
    let base_fill = mix(BG_SUNK, BG_RAISED, h);
    let mut fill = mix(base_fill, SIGNAL, t);
    // 按下只换深一档颜色（规范），不缩小
    if pressed {
        fill = if active {
            Color32::from_rgb(0xEE, 0xEA, 0x00)
        } else {
            Color32::from_rgb(0x28, 0x28, 0x28)
        };
    }
    let fg = mix(mix(TXT_DIM, TXT, h), BG_BASE, t);
    let stroke = mix(mix(LINE, LINE_STRONG, h), SIGNAL, t);
    let rad = rect.height() * 0.5;
    ui.painter().rect_filled(rect, rad, fill);
    ui.painter()
        .rect_stroke(rect, rad, Stroke::new(1.0_f32, stroke), egui::StrokeKind::Inside);
    ui.painter()
        .text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    resp.clicked()
}

/// 普通操作按钮：矩形 + 右下截角（文档 `.cut-br`），**不用胶囊**。
///
/// 规范区分：胶囊 = 筛选/状态切换（`pill`），截角矩形 = 执行动作（本函数）。
/// ⚠ 以前侧栏的「新地形 / 重置大气」直接用 `ui.button()`，那是 egui 默认的白底
///   圆角块，和整套黑底细线完全不搭（实测在截图里一眼就是异物）。
///
/// 交互：悬停只换色不位移（规范禁止上浮/放大）；按下换深一档，也不缩小。
pub fn button(ui: &mut Ui, text: &str, danger: bool) -> bool {
    let font = FontId::proportional(11.0);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font.clone(), TXT);
    // 左右各留 12 px，高度固定 22 px：比 pill 略高，读作"实体按钮"
    let size = Vec2::new(galley.size().x + 24.0, 22.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), text)
    });
    let id = resp.id;
    let h = hover_t(ui, id.with("hov"), resp.hovered());
    let accent = if danger { BAD } else { SIGNAL };
    let base = mix(BG_SUNK, BG_RAISED, h);
    let fill = if resp.is_pointer_button_down_on() {
        mix(base, accent, 0.18)
    } else {
        base
    };
    let stroke = mix(mix(LINE, LINE_STRONG, h), accent, h * 0.75);
    let fg = mix(TXT_DIM, TXT, h);
    cut_br(ui.painter(), rect, cut_br_size(), fill, stroke);
    ui.painter()
        .text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    resp.clicked()
}

/// 截角尺寸（文档 `--cut-sm`）。
fn cut_br_size() -> f32 {
    CUT_SM
}

/// 选中指示器（正确做法）：先占一个形状槽，行画完后回填。
///
/// ⚠ egui 的绘制顺序 = 提交顺序。若在行文字之后 `rect_filled`，黄底会盖住文字
///   （实测踩过：字被糊掉，只能靠降不透明度圆场，很丑）。
///   正确做法是**先占位**：`let slot = ui.painter().add(Shape::Noop)` 拿到一个下标，
///   等各行画完（rect 已知）再 `ui.painter().set(slot, ...)` 回填 ——
///   回填的形状仍留在**占位时的层级**，于是天然压在文字之下。
///
/// 用法：
/// ```ignore
/// let slot = theme::indicator_slot(ui);
/// for each row { ... rects.push(r) ... }
/// theme::set_indicator(ui, slot, key, &rects, selected_index);
/// ```
pub fn indicator_slot(ui: &Ui) -> egui::layers::ShapeIdx {
    ui.painter().add(egui::Shape::Noop)
}

/// 回填选中指示器。几何各通道用 200ms 补间，实现"同一块东西滑过去"。
pub fn set_indicator(
    ui: &Ui,
    slot: egui::layers::ShapeIdx,
    key: egui::Id,
    rects: &[Rect],
    sel: Option<usize>,
) {
    if rects.is_empty() {
        return;
    }
    let target = match sel.filter(|&i| i < rects.len()).map(|i| rects[i]) {
        Some(r) => r,
        None => return,
    };

    // ⚠ 侧栏滚动时"指示器慢半拍"的修复（用户报告）。
    //
    // 原先对 left/top/w/h 四个量都做 200ms 补间。问题：**滚动会改变屏幕坐标**，
    // 每滚一点就触发一次"从旧坐标滑到新坐标"的补间，指示器永远落后于滚动中的
    // 文字 —— 看起来就是慢半拍。
    //
    // 正确做法（也符合规范"只有'换了一项'才滑"）：只在**选中项变化**时补间；
    // 选中项没变、只是整体位移（滚动 / 容器改宽）时，直接**就位**。
    // 判据：上一次的选中索引 + 上一次首行锚点。
    let memo_id = key.with("memo");
    let prev: Option<(Option<usize>, f32)> = ui.ctx().data(|d| d.get_temp(memo_id));
    let cur_anchor = rects[0].top();
    let just_scrolled = match prev {
        Some((prev_sel, prev_anchor)) => {
            prev_sel == sel && (cur_anchor - prev_anchor).abs() > 0.5
        }
        None => false,
    };
    ui.ctx().data_mut(|d| d.insert_temp(memo_id, (sel, cur_anchor)));

    if just_scrolled {
        // 位置跟着滚动一起走：不做过渡（duration 0 让动画状态立即等于目标）
        for (name, v) in [
            ("x", target.left()),
            ("y", target.top()),
            ("w", target.width()),
            ("h", target.height()),
        ] {
            ui.ctx()
                .animate_value_with_time(key.with(name), v, 0.0);
        }
    }

    let a = |name: &str, v: f32| {
        let raw = ui
            .ctx()
            .animate_value_with_time(key.with(name), v, dur(D_FAST));
        if (raw - v).abs() > 1e-3 {
            ui.ctx().request_repaint();
        }
        raw
    };
    let (x, y, w, h) = (
        a("x", target.left()),
        a("y", target.top()),
        a("w", target.width()),
        a("h", target.height()),
    );
    if w <= 0.5 || h <= 0.5 {
        return;
    }
    let r = Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h));
    let p = ui.painter();
    // 回填两个形状：极淡黄底 + 2px 信号黄竖条。都在占位层级，压在文字之下。
    p.set(slot, egui::Shape::rect_filled(r, 0.0, SIGNAL_DIM.gamma_multiply(0.30)));
    p.add(egui::Shape::rect_filled(
        Rect::from_min_size(r.min, Vec2::new(2.0, r.height())),
        0.0,
        SIGNAL,
    ));
}

/// 单选行（配合 `indicator_slot` + `set_indicator` 使用）。
///
/// 返回 (rect, 是否被点击)。行底不画选中态——选中态由整组的滑动指示器统一画，
/// 这样才有"同一块东西滑过去"的效果（规范"选中指示的滑动"）。
///
/// 悬停只换字色与极淡底（规范"悬停只换色，不上浮"）。
pub fn radio_row(ui: &mut Ui, text: &str, selected: bool) -> (Rect, bool) {
    let h = 16.0;
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), h),
        Sense::click(),
    );
    // 自绘控件必须自己报无障碍信息，否则读屏/自动化看不到这一行。
    // （实测：加了这行，Computer Use 才能按名字找到内核单选行。）
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::RadioButton, ui.is_enabled(), selected, text)
    });
    let id = resp.id;
    let hv = hover_t(ui, id, resp.hovered());
    let p = ui.painter();
    if hv > 0.01 && !selected {
        p.rect_filled(rect, 0.0, BG_RAISED.gamma_multiply(0.45 * hv));
    }
    // 记号：圆点（文档"圆 = 仪表"）。选中后淡入，200ms。
    let sel_a = anim_bool(ui, id.with("sel"), selected, D_FAST, ease_standard);
    let (cx, cy) = (rect.left() + 6.0, rect.center().y);
    p.circle_stroke(
        Pos2::new(cx, cy),
        3.5,
        Stroke::new(1.0_f32, mix(TXT_FAINT, SIGNAL, sel_a.max(hv * 0.6))),
    );
    if sel_a > 0.02 {
        p.circle_filled(Pos2::new(cx, cy), 1.8, SIGNAL.gamma_multiply(sel_a));
    }
    let txt_col = mix(mix(TXT_DIM, TXT, hv), SIGNAL, sel_a);
    p.text(
        Pos2::new(rect.left() + 16.0, cy),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(11.0),
        txt_col,
    );
    // 选中项右侧一个短横（指向标记，等价官网"文字让位给箭头"的静态版）
    if sel_a > 0.02 {
        let w = 10.0 * sel_a;
        p.rect_filled(
            Rect::from_min_size(
                Pos2::new(rect.right() - 4.0 - w, cy - 0.75),
                Vec2::new(w, 1.5),
            ),
            0.0,
            SIGNAL.gamma_multiply(sel_a),
        );
    }
    (rect, resp.clicked())
}

/// 微标签（文档 elements/ghost-and-micro-text）：极小、全大写、弱色。
pub fn micro(ui: &mut Ui, text: &str) {
    ui.label(
        egui::RichText::new(text.to_uppercase())
            .monospace()
            .size(9.0)
            .color(TXT_FAINT),
    );
}

/// 滑杆补间状态：**自己按墙钟计时**，不用 `ctx.animate_value_with_time`。
///
/// ⚠ 为什么不能用 egui 自带的：它内部按 `InputState::stable_dt` 累加进度，
///   而 `stable_dt` 在"上一帧没有请求重绘"时会被替换成 `predicted_dt`(1/60 s)。
///   本程序空闲时按 120ms 节奏重绘，于是每个真实 120ms 的帧只推进 16.7ms 的
///   动画进度 —— 200ms 的补间被拖成 1 秒多，用户看到的就是
///   "动画划完了才显示"。
///   改成用 `i.time`（真实经过时间）算进度后，补间时长与帧率无关。
#[derive(Clone, Copy, Debug)]
pub struct SlideAnim {
    from: f32,
    to: f32,
    /// 起始墙钟（秒）；`-INF` 表示尚未初始化
    start: f64,
}

impl Default for SlideAnim {
    fn default() -> Self {
        Self { from: 0.0, to: 0.0, start: f64::NEG_INFINITY }
    }
}

impl SlideAnim {
    /// 立刻跳到 `to`（拖动 / 点轨道时用：文档规定"按下即算拖"，不许有过渡）。
    pub fn snap(&mut self, to: f32, now: f64) {
        self.from = to;
        self.to = to;
        self.start = now - dur(D_FAST) as f64;
    }

    /// 推进到 `now`，返回 (当前显示值, 是否还在动)。
    ///
    /// 目标变化时从**当前显示位置**起补，所以连续改值也不会跳。
    pub fn step(&mut self, target: f32, now: f64) -> (f32, bool) {
        if (self.to - target).abs() > 1e-5 {
            self.from = self.current(now);
            self.to = target;
            self.start = now;
        }
        let p = ((now - self.start) / D_FAST as f64) as f32;
        if p >= 1.0 {
            (target, false)
        } else {
            (self.from + (self.to - self.from) * ease_standard(p.max(0.0)), true)
        }
    }

    fn current(&self, now: f64) -> f32 {
        let p = (((now - self.start) / D_FAST as f64) as f32).clamp(0.0, 1.0);
        self.from + (self.to - self.from) * ease_standard(p)
    }
}

/// 滑杆 —— **逐项照文档** `docs/design/components/form.md` 的「滑块」一节
/// 与 `packages/ui/src/components/slider/Slider.tsx`。
///
/// | 项 | 文档值 | 这里的实现 |
/// |---|---|---|
/// | 轨道 | 高 4px `line`，**直角** | `LINE`，0 圆角 |
/// | 走过的一段 | `ink`（文档明确"不用黄色"）| `TXT` 近白 |
/// | 滑块 | **12 × 20px 直角墨块** `surface-inverse` + 四周 2px `surface` | 白块 + 2px 面板色光晕 |
/// | 按住 | 正中 2px 强调细线，200ms 淡入淡出 | `accent-ink-inverse` = `#6B5D00` |
/// | 聚焦 | 滑块外 2px `focus` 环 | 信号黄 2px 环 |
/// | 刻度 | 轨道下方 1px × 6px `line-strong` 短线 | 0 / 50 / 100 三条 |
/// | 高度 | sm 32 / md 40，轨道居中 | 32（侧栏密度）|
///
/// ⚠ 文档第 391 行：胶囊 + 圆形旋钮是**开关**；"胶囊 = 短暂可变的状态"。
///   所以滑杆**不是**胶囊 —— 早先我按"用户说胶囊"改成圆头，是偏离文档的。
///
/// ## 动效（用户两次报"动画划完了才显示"的最终修法）
///
/// 文档：**按键和外部改值时 200ms 滑过去；拖动时不过渡；点轨道也没有**
/// （基元在按下的那一刻就开始拖了）。
///
/// 实现上有两个坑，都已绕开：
///  1. `ctx.animate_value_with_time` 依赖 `InputState::stable_dt`。本程序空闲时
///     按 120ms 节奏重绘，egui 会把 `stable_dt` 预测成 `predicted_dt`(1/60 s)，
///     于是**每个真实 120ms 的帧只推进 16.7ms 的进度** —— 200ms 的动画被拖成
///     1 秒多，正是"动画划完了才显示"。这里改成自己拿 `i.time`（墙钟）算进度。
///  2. 交互判定必须**先于绘制**、且把 `dragged()` 也算进去：原先先画后写值，
///     本帧画的是上一帧的值；而 `is_pointer_button_down_on()` 在拖动途中实测
///     会间歇为 false，补间就一路追在后面。
pub fn slider(
    ui: &mut Ui,
    label: &str,
    v: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    fmt: fn(f64) -> String,
) -> bool {
    let (lo, hi) = (*range.start(), *range.end());
    let norm = |x: f64| -> f32 {
        if hi > lo {
            ((x - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    };

    // ---- 标签行（Field 的 label） ----
    ui.label(egui::RichText::new(label).size(11.0).color(TXT_DIM));

    // ---- 控制行：[轨道 …][数值] ----
    // 文档：整个控件占 32px（sm），轨道居中；数值在右侧、等宽加粗。
    const H: f32 = 32.0;
    const TRACK_H: f32 = 4.0;
    const THUMB_W: f32 = 12.0;
    const THUMB_H: f32 = 20.0;
    const THUMB_HALF: f32 = THUMB_W * 0.5; // 文档 THUMB_HALF = 6
    const VALUE_W: f32 = 44.0;
    const GAP: f32 = 8.0;

    let full_w = ui.available_width();
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(full_w, H), Sense::click_and_drag());

    // 轨道两端各缩进半个滑块：到头时滑块外缘与其它字段对齐（文档同款算法）
    let x0 = rect.left() + THUMB_HALF;
    let x1 = (rect.right() - VALUE_W - GAP).max(x0 + 1.0);
    let span = (x1 - x0).max(1.0);
    let cy = rect.center().y;

    // ---- 交互（**必须早于绘制**，见函数文档第 2 点） ----
    let pointer_on = resp.is_pointer_button_down_on() || resp.dragged() || resp.clicked();
    let mut changed = false;
    if pointer_on
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let nv = lo + (hi - lo) * (((pos.x - x0) / span).clamp(0.0, 1.0) as f64);
        if (nv - *v).abs() > 1e-12 {
            *v = nv;
            changed = true;
        }
    }
    if resp.clicked() {
        resp.request_focus();
    }
    // ---- 键盘（文档：方向键 / PageUp·Down / Home·End） ----
    if resp.has_focus() {
        let step = (hi - lo) / 100.0;
        let big = (hi - lo) / 10.0;
        let mut nv = *v;
        ui.input(|i| {
            if i.key_pressed(egui::Key::ArrowRight) { nv += step; }
            if i.key_pressed(egui::Key::ArrowLeft) { nv -= step; }
            if i.key_pressed(egui::Key::PageUp) { nv += big; }
            if i.key_pressed(egui::Key::PageDown) { nv -= big; }
            if i.key_pressed(egui::Key::Home) { nv = lo; }
            if i.key_pressed(egui::Key::End) { nv = hi; }
        });
        let nv = nv.clamp(lo, hi);
        if (nv - *v).abs() > 1e-12 {
            *v = nv;
            changed = true;
        }
    }

    // ---- 补间（墙钟计时） ----
    let now = ui.input(|i| i.time);
    let target = norm(*v);
    let anim_id = resp.id.with("slide");
    let mut anim: SlideAnim = ui.data(|d| d.get_temp(anim_id)).unwrap_or_default();
    // 交互中（含点轨道）：位置必须贴着指针、立刻到新值 —— 文档"按下即算拖"
    if pointer_on {
        anim.snap(target, now);
    }
    let (t, animating) = anim.step(target, now);
    if animating {
        ui.ctx().request_repaint(); // 补间未完，尽快下一帧
    }
    ui.data_mut(|d| d.insert_temp(anim_id, anim));

    let xv = x0 + span * t;
    let p_paint = ui.painter();
    let hv = hover_t(ui, resp.id.with("hov"), resp.hovered() && !pointer_on);

    // ---- 轨道：4px 直角，`line` ----
    let track = Rect::from_min_max(
        Pos2::new(x0, cy - TRACK_H * 0.5),
        Pos2::new(x1, cy + TRACK_H * 0.5),
    );
    p_paint.rect_filled(track, 0.0, LINE);

    // ---- 走过的一段：`ink`（文档：不用黄色，黄色在浅灰轨道上看不清） ----
    if xv > x0 + 0.5 {
        p_paint.rect_filled(
            Rect::from_min_max(track.min, Pos2::new(xv, track.max.y)),
            0.0,
            mix(TXT, Color32::WHITE, hv * 0.5),
        );
    }

    // ---- 刻度：1px × 6px `line-strong`（0 / 50 / 100） ----
    for f in [0.0f32, 0.5, 1.0] {
        let x = x0 + span * f;
        p_paint.rect_filled(
            Rect::from_min_max(
                Pos2::new(x, track.max.y + 2.0),
                Pos2::new(x + 1.0, track.max.y + 8.0),
            ),
            0.0,
            LINE_STRONG,
        );
    }

    // ---- 滑块：12 × 20 直角墨块 + 四周 2px `surface` 光晕 ----
    let thumb = Rect::from_center_size(Pos2::new(xv, cy), Vec2::new(THUMB_W, THUMB_H));
    p_paint.rect_filled(thumb.expand(2.0), 0.0, BG_PANEL);
    // `surface-inverse`：暗色主题下是近白
    p_paint.rect_filled(thumb, 0.0, mix(Color32::from_rgb(0xFA, 0xFA, 0xFA), Color32::WHITE, hv * 0.6));
    // 按住：正中 2px 强调细线，`accent-ink-inverse`（暗色主题 = #6B5D00）
    let pressed_line = anim_bool(ui, resp.id.with("press"), pointer_on, D_FAST, ease_standard);
    if pressed_line > 0.01 {
        p_paint.rect_filled(
            Rect::from_center_size(Pos2::new(xv, cy), Vec2::new(2.0, THUMB_H - 8.0)),
            0.0,
            Color32::from_rgb(0x6B, 0x5D, 0x00).gamma_multiply(pressed_line),
        );
    }
    // 聚焦：滑块外 2px `focus` 环
    if resp.has_focus() {
        p_paint.rect_stroke(
            thumb.expand(3.0),
            0.0,
            Stroke::new(2.0_f32, SIGNAL),
            egui::StrokeKind::Outside,
        );
    }

    // ---- 数值：右侧、等宽加粗、tabular ----
    p_paint.text(
        Pos2::new(rect.right(), cy),
        Align2::RIGHT_CENTER,
        fmt(*v),
        FontId::monospace(12.0),
        TXT,
    );

    changed
}

#[cfg(test)]
mod slider_anim_tests {
    use super::*;

    /// **补间必须按真实时间走完**，与帧率无关。
    ///
    /// 2026-11-15 用户两次报"动画划完了才显示"。根因之一：`ctx.animate_value_with_time`
    /// 用 `stable_dt` 累加进度，而本程序空闲时 120ms 才重绘一帧，egui 会把
    /// `stable_dt` 预测成 1/60 s —— 200ms 的动画要 12 帧（≈1.4 s）才走完。
    /// 这里用 120ms 的帧间隔模拟真实节奏：200ms 内必须到达终点。
    #[test]
    fn slide_completes_in_200ms_even_with_120ms_frames() {
        let mut a = SlideAnim::default();
        a.snap(0.0, 0.0);
        // 外部改值：从 0 滑到 1（模拟滚轮/键盘/代码赋值）
        let (v0, moving) = a.step(1.0, 0.0);
        assert!(moving, "刚改值时应处于补间中");
        assert!(v0 < 0.05, "第一帧应仍在起点附近，实际 {v0}");
        // 120ms 后：进度 60%，应明显过半
        let (v1, _) = a.step(1.0, 0.120);
        assert!(v1 > 0.5, "120ms 后应过半，实际 {v1}（说明补间被拖慢了）");
        // 200ms 后：必须结束
        let (v2, moving2) = a.step(1.0, 0.201);
        assert!(!moving2, "200ms 后补间应结束");
        assert!((v2 - 1.0).abs() < 1e-6, "终点应精确到 1.0，实际 {v2}");
    }

    /// 拖动时**必须零过渡**（文档：按下即算拖，加过渡会追着手指跑）。
    #[test]
    fn slide_snaps_while_dragging() {
        let mut a = SlideAnim::default();
        a.snap(0.10, 0.0);
        let (v, moving) = a.step(0.10, 0.0);
        assert!(!moving, "snap 之后不应还在补间");
        assert!((v - 0.10).abs() < 1e-6);
        // 拖到 0.73：立刻到位
        a.snap(0.73, 0.016);
        let (v, moving) = a.step(0.73, 0.016);
        assert!(!moving);
        assert!((v - 0.73).abs() < 1e-6, "拖动当帧必须已在 0.73，实际 {v}");
    }

    /// 补间中目标再次改变，应从**当前显示位置**续补，不能跳回起点。
    #[test]
    fn slide_retargets_without_jumping() {
        let mut a = SlideAnim::default();
        a.snap(0.0, 0.0);
        let _ = a.step(1.0, 0.0);
        let (mid, _) = a.step(1.0, 0.100); // 半程
        assert!(mid > 0.3 && mid < 0.95, "半程值异常: {mid}");
        // 中途改目标到 0.2
        let (next, moving) = a.step(0.2, 0.100);
        assert!(moving, "改目标后应继续补间");
        assert!(
            (next - mid).abs() < 0.05,
            "改目标当帧不应跳变：{mid} → {next}"
        );
    }
}

#[cfg(test)]
mod easing_tests {
    use super::*;

    /// CSS `ease` 在 t=0.5 的值约 0.8024（浏览器实测口径）。
    #[test]
    fn ease_standard_matches_css() {
        assert!((ease_standard(0.0) - 0.0).abs() < 1e-6);
        assert!((ease_standard(1.0) - 1.0).abs() < 1e-6);
        let mid = ease_standard(0.5);
        assert!((mid - 0.8024).abs() < 0.01, "ease(0.5) = {mid}");
        // 单调
        let mut prev = 0.0;
        for i in 0..=100 {
            let v = ease_standard(i as f32 / 100.0);
            assert!(v >= prev - 1e-6, "not monotonic at {i}");
            prev = v;
        }
        // 无过冲（规范：不许带过冲的缓动）
        assert!((0..=100).all(|i| ease_standard(i as f32 / 100.0) <= 1.0001));
    }

    #[test]
    fn ease_exit_and_emphasis_no_overshoot() {
        for f in [ease_exit, ease_emphasis] {
            for i in 0..=100 {
                let v = f(i as f32 / 100.0);
                assert!((0.0..=1.0001).contains(&v), "overshoot: {v}");
            }
        }
        // 与浏览器逐点一致（cubic-bezier(0,0,.58,1) 在 0.25 → 0.3781）；ease-out 后半段快
        assert!((ease_exit(0.25) - 0.3781).abs() < 0.005, "{}", ease_exit(0.25));
        assert!(ease_exit(0.5) > 0.65);
        assert!(ease_emphasis(0.5) > 0.4 && ease_emphasis(0.5) < 0.6);
    }

    /// 规范"进出不对称"：入场 300ms、退场 200ms，且都不能为 0（除非减少动效）。
    #[test]
    fn durations_match_spec() {
        assert_eq!(D_INSTANT, 0.050);
        assert_eq!(D_FAST, 0.200);
        assert_eq!(D_BASE, 0.300);
        assert_eq!(D_SLOW, 0.400);
        assert_eq!(D_SLOWER, 0.600);
        assert_eq!(SHIFT, 4.0);
        assert_eq!(SHIFT_LG, 8.0);
    }

    /// 颜色插值端点必须精确（悬停到 1.0 时应等于目标色）。
    #[test]
    fn mix_endpoints_exact() {
        let a = Color32::from_rgb(0x10, 0x20, 0x30);
        let b = Color32::from_rgb(0xF0, 0xE0, 0xD0);
        assert_eq!(mix(a, b, 0.0), a);
        assert_eq!(mix(a, b, 1.0), b);
        assert_eq!(mix(a, b, 2.0), b); // 超界钳制
    }
}

/// 终末地风格复选框。
///
/// ⚠ egui 内置 `checkbox` 的勾选态用 `visuals.selection.bg_fill`，但那个值
///   同时被文本选择等复用，调了会波及别处；而且它画的是**勾形**，
///   文档的语义是"记号淡入淡出，方格换底色"。所以自己画：
///   · 方格 14×14，未选中 = 深底 + 细描边；选中 = **信号黄实底**；
///   · 勾用两段线，颜色取面板底色（在黄底上是"挖空"的效果）；
///   · 勾 200ms 淡入淡出（规范"记号进出都用 duration-fast"），方格底色同时换。
///
/// 返回是否被点击。
pub fn checkbox(ui: &mut Ui, checked: &mut bool, text: &str) -> bool {
    let h = 18.0;
    let font = FontId::proportional(11.0);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font.clone(), TXT_DIM);
    let w = ui.available_width().min(galley.size().x + 24.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::click());
    // 自绘复选框同样要报无障碍信息
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Checkbox, ui.is_enabled(), *checked, text)
    });
    let clicked = resp.clicked();
    if clicked {
        *checked = !*checked;
    }
    let id = resp.id;
    let on = anim_bool(ui, id.with("chk"), *checked, D_FAST, ease_standard);
    let hv = hover_t(ui, id.with("hov"), resp.hovered());

    let box_rect = Rect::from_center_size(
        Pos2::new(rect.left() + 7.0, rect.center().y),
        Vec2::splat(13.0),
    );
    let p = ui.painter();
    // 方格底：未选深底，选中信号黄；中间态直接插值，所以"换底色"是渐变不是硬切
    let fill = mix(mix(BG_SUNK, BG_RAISED, hv), SIGNAL, on);
    p.rect_filled(box_rect, 0.0, fill);
    let stroke = mix(mix(LINE_STRONG, SIGNAL.gamma_multiply(0.8), hv), SIGNAL, on);
    p.rect_stroke(
        box_rect,
        0.0,
        Stroke::new(1.0_f32, stroke),
        egui::StrokeKind::Inside,
    );
    // 勾：两段线，取面板底色（黄底上像挖空）
    if on > 0.02 {
        let c = box_rect.center();
        let ink = BG_BASE.gamma_multiply(on);
        let s = Stroke::new(1.8_f32, ink);
        let a = Pos2::new(c.x - 3.0, c.y + 0.2);
        let b = Pos2::new(c.x - 1.0, c.y + 2.4);
        let d = Pos2::new(c.x + 3.2, c.y - 2.6);
        // 只画到 on 对应的比例，形成"画出来"的感觉
        if on > 0.5 {
            p.line_segment([a, b], s);
        }
        if on > 0.75 {
            p.line_segment([b, d], s);
        }
    }
    // 文字
    let txt = mix(mix(TXT_DIM, TXT, hv), TXT, on * 0.5);
    p.text(
        Pos2::new(rect.left() + 18.0, rect.center().y),
        Align2::LEFT_CENTER,
        text,
        font,
        txt,
    );
    clicked
}

#[cfg(test)]
mod ui_contract_tests {
    use super::*;

    /// 文字对比度：弱化档也必须在深面板上读得清（WCAG AA 4.5:1）。
    #[test]
    fn text_contrast_is_readable() {
        fn lum(c: Color32) -> f32 {
            let f = |v: u8| {
                let s = v as f32 / 255.0;
                if s <= 0.03928 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
            };
            0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
        }
        fn ratio(a: Color32, b: Color32) -> f32 {
            let (x, y) = (lum(a), lum(b));
            let (hi, lo) = if x > y { (x, y) } else { (y, x) };
            (hi + 0.05) / (lo + 0.05)
        }
        for bg in [BG_PANEL, BG_BASE, BG_SUNK] {
            for (name, fg) in [("TXT", TXT), ("TXT_DIM", TXT_DIM), ("TXT_FAINT", TXT_FAINT)] {
                let r = ratio(fg, bg);
                assert!(r >= 4.5, "{name} on bg 对比度只有 {r:.2}，低于 AA 4.5");
            }
        }
    }

    /// 信号黄是最亮的颜色之一，压在它上面的字必须是深色才读得清。
    #[test]
    fn signal_foreground_is_dark() {
        fn lum(c: Color32) -> f32 {
            let f = |v: u8| {
                let s = v as f32 / 255.0;
                if s <= 0.03928 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
            };
            0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
        }
        let r = (lum(SIGNAL) + 0.05) / (lum(BG_BASE) + 0.05);
        assert!(r >= 4.5, "黄底上的深字对比度不足: {r:.2}");
    }

}
