//! 截图测试的辅助内核。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use weather_sim::model::shallow::ShallowSi;
use weather_sim::model::{Diag, DynCore, ProfileLevel, StateSample};

/// 动力场冻结、时钟可跳变的内核：截图要看 day 91 / 182 / 273，
/// 但真实推进在 192×96 上约 1.5 s/模式日，跳到 day 273 要 7 分钟。
/// 风场、涡度停在初始状态，所以"天气扰动"项不随时间演化；气候态的季节变化完全真实。
pub struct Frozen {
    inner: ShallowSi,
    clock: Arc<AtomicU64>,
}

impl Frozen {
    /// 返回内核与时钟句柄（f64 的位模式，单位模式日）。
    pub fn new(inner: ShallowSi) -> (Self, Arc<AtomicU64>) {
        let clock = Arc::new(AtomicU64::new(0f64.to_bits()));
        (Self { inner, clock: clock.clone() }, clock)
    }
    fn day(&self) -> f64 {
        f64::from_bits(self.clock.load(Ordering::Relaxed))
    }
}

impl DynCore for Frozen {
    fn name(&self) -> &'static str {
        "FROZEN（测试用：动力场冻结，时钟可跳变）"
    }
    fn nx(&self) -> usize {
        self.inner.nx()
    }
    fn ny(&self) -> usize {
        self.inner.ny()
    }
    fn lat_max(&self) -> f64 {
        self.inner.lat_max()
    }
    fn lat_row(&self, j: usize) -> f64 {
        self.inner.lat_row(j)
    }
    fn lon_col(&self, i: usize) -> f64 {
        self.inner.lon_col(i)
    }
    fn fi_of_lon(&self, lon: f64) -> f64 {
        self.inner.fi_of_lon(lon)
    }
    fn fj_of_lat(&self, lat: f64) -> f64 {
        self.inner.fj_of_lat(lat)
    }
    fn step(&mut self) {}
    fn time_days(&self) -> f64 {
        self.day()
    }
    fn dt_s(&self) -> f64 {
        self.inner.dt_s()
    }
    fn steps_per_day(&self) -> f64 {
        self.inner.steps_per_day()
    }
    fn diag(&self) -> Diag {
        self.inner.diag()
    }
    fn set_topo_target(&mut self, t: &[f32]) {
        self.inner.set_topo_target(t)
    }
    fn reset_with_topo(&mut self, m: &[f32]) {
        self.inner.reset_with_topo(m)
    }
    fn add_topo_delta(&mut self, c: usize, d: f32) {
        self.inner.add_topo_delta(c, d)
    }
    fn terrain_pending_max(&self) -> f64 {
        self.inner.terrain_pending_max()
    }
    fn set_gwd_gain(&mut self, v: f64) {
        self.inner.set_gwd_gain(v)
    }
    fn wind_u(&self) -> &[f64] {
        self.inner.wind_u()
    }
    fn wind_v(&self) -> &[f64] {
        self.inner.wind_v()
    }
    fn vort(&self) -> &[f64] {
        self.inner.vort()
    }
    fn pv(&self) -> &[f64] {
        self.inner.pv()
    }
    fn depth(&self) -> &[f64] {
        self.inner.depth()
    }
    fn topo(&self) -> &[f64] {
        self.inner.topo()
    }
    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize> {
        self.inner.cell_of(lat, lon)
    }
    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64) {
        self.inner.wind_at(lat, lon)
    }
    fn vort_at(&self, lat: f64, lon: f64) -> f64 {
        self.inner.vort_at(lat, lon)
    }
    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        self.inner.sample_state(lat, lon)
    }
    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        self.inner.sample_profile(lat, lon, top_m, step_m)
    }
}
