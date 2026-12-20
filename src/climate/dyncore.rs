//! `Climate` 的 DynCore 实现：几何、时间、地形与风场委托给动力内核，气候场自有。

use super::*;
use crate::model::{bilinear, Diag as CoreDiag, ProfileLevel, SeasonInfo, StateSample};

impl DynCore for Climate {
    fn name(&self) -> &'static str {
        "CLIMATE-M4（湿原始方程 + 辐射/海陆/云降水，σ 12 层）"
    }
    fn nx(&self) -> usize {
        self.core.nx()
    }
    fn ny(&self) -> usize {
        self.core.ny()
    }
    fn lat_max(&self) -> f64 {
        self.core.lat_max()
    }
    fn lat_row(&self, j: usize) -> f64 {
        self.core.lat_row(j)
    }
    fn lon_col(&self, i: usize) -> f64 {
        self.core.lon_col(i)
    }
    fn fi_of_lon(&self, lon: f64) -> f64 {
        self.core.fi_of_lon(lon)
    }
    fn fj_of_lat(&self, lat: f64) -> f64 {
        self.core.fj_of_lat(lat)
    }

    fn step(&mut self) {
        self.advance();
    }
    fn time_days(&self) -> f64 {
        self.core.t_days
    }
    fn dt_s(&self) -> f64 {
        DynCore::dt_s(&self.core)
    }
    fn steps_per_day(&self) -> f64 {
        DynCore::steps_per_day(&self.core)
    }
    fn diag(&self) -> CoreDiag {
        DynCore::diag(&self.core)
    }

    fn set_topo_target(&mut self, target: &[f32]) {
        self.core.set_topo_target(target);
    }
    fn reset_with_topo(&mut self, mean: &[f32]) {
        self.reset(mean);
    }
    fn add_topo_delta(&mut self, cell: usize, dh_m: f32) {
        // ⚠ `cell` 来自 `cell_of()`，那是**输出网格**下标（onx*ony = 4608），
        //   不是立方球下标（6N² = 13824）。直接透传给内核会把地形改到
        //   完全不相干的位置——`cell < nxy` 恒成立，"输出网格第 k 格"
        //   被当成"立方球第 k 格"。必须先翻译成经纬再找立方球最近格。
        self.core.add_topo_delta_at_out_cell(cell, dh_m);
    }
    fn terrain_pending_max(&self) -> f64 {
        self.core.terrain_pending_max()
    }
    fn set_gwd_gain(&mut self, v: f64) {
        self.gwd_gain = v.clamp(0.0, 4.0);
    }

    fn wind_u(&self) -> &[f64] {
        self.core.wind_u()
    }
    fn wind_v(&self) -> &[f64] {
        self.core.wind_v()
    }
    fn vort(&self) -> &[f64] {
        self.core.vort()
    }
    fn pv(&self) -> &[f64] {
        self.core.pv()
    }
    fn depth(&self) -> &[f64] {
        self.core.depth()
    }
    fn topo(&self) -> &[f64] {
        self.core.topo()
    }

    fn cell_of(&self, lat: f64, lon: f64) -> Option<usize> {
        self.core.cell_of(lat, lon)
    }
    fn wind_at(&self, lat: f64, lon: f64) -> (f64, f64) {
        self.core.wind_at(lat, lon)
    }
    fn vort_at(&self, lat: f64, lon: f64) -> f64 {
        self.core.vort_at(lat, lon)
    }

    fn sample_state(&self, lat: f64, lon: f64) -> StateSample {
        let la = lat.clamp(-self.core.lat_max(), self.core.lat_max());
        let (fi, fj) = (self.core.fi_of_lon(lon), self.core.fj_of_lat(la));
        // 诊断场在输出网格上；ps 用内核暴露的输出网格版本
        let (onx, ony) = self.core.out_dims();
        let b = |f: &[f64]| bilinear(f, onx, ony, fi, fj);
        let (u, v) = self.core.wind_at(la, lon);
        StateSample {
            t_k: b(&self.t2m) + T0,
            p_hpa: b(self.core.ps_out()) / 100.0,
            rh: b(&self.rh_low).clamp(0.0, 1.0),
            wind_u: u,
            wind_v: v,
            precip_mm_day: b(&self.precip),
            cloud: b(&self.cloud),
        }
    }
    fn sample_profile(&self, lat: f64, lon: f64, top_m: f64, step_m: f64) -> Vec<ProfileLevel> {
        self.core.sample_profile(lat, lon, top_m, step_m)
    }

    fn has_climate(&self) -> bool {
        true
    }
    fn season(&self) -> Option<SeasonInfo> {
        let y = self.orbit.year_len;
        Some(SeasonInfo {
            day_of_year: self.core.t_days.rem_euclid(y),
            year_len: y,
            declination_deg: self.orbit.declination_deg(self.core.t_days),
            tilt_deg: self.orbit.tilt_deg,
            sun_lon_deg: crate::climate::thermo::subsolar_lon_deg(self.core.t_days),
        })
    }
    fn slp_hpa(&self) -> Option<&[f64]> {
        Some(&self.slp)
    }
    fn t2m_c(&self) -> Option<&[f64]> {
        Some(&self.t2m)
    }
    fn precip_mm_day(&self) -> Option<&[f64]> {
        Some(&self.precip)
    }
    fn cloud_total(&self) -> Option<&[f64]> {
        Some(&self.cloud)
    }
    fn cloud_low_mid_high(&self) -> Option<[&[f64]; 3]> {
        Some([&self.cl_lmh[0], &self.cl_lmh[1], &self.cl_lmh[2]])
    }
    fn snow_ice_cover(&self) -> Option<&[f64]> {
        Some(&self.snow_ice)
    }
    fn land_mask(&self) -> Option<&[f64]> {
        Some(&self.landf)
    }
    fn front_scalar(&self) -> Option<&[f64]> {
        Some(&self.front_th)
    }
    fn climate_zone(&self) -> Option<&[u8]> {
        Some(&self.clim.zone)
    }
    fn climate_progress(&self) -> f64 {
        self.clim.progress()
    }
    fn set_surface_stats(&mut self, land_frac: &[f32], topo_std: &[f32]) {
        self.apply_surface_stats(land_frac, topo_std);
    }

    fn export_state(&self) -> Option<crate::model::CoreState> {
        Some(self.export_core_state())
    }
    fn import_state(&mut self, s: &crate::model::CoreState) -> Result<(), String> {
        self.import_core_state(s)
    }
}
