//! 气候统计：逐格月均气温 / 月降水量的滚动累计，满一个模式年后按柯本分类。

use crate::koppen;

pub struct Clim {
    nxy: usize,
    t_acc: Vec<f64>,
    p_acc: Vec<f64>,
    n_acc: u32,
    /// 当前模式月 0..11，自北半球春分起算
    cur: usize,
    /// nxy*12，日历月序（1 月在前）
    mon_t: Vec<f32>,
    mon_p: Vec<f32>,
    filled: u16,
    pub zone: Vec<u8>,
}

impl Clim {
    pub fn new(nxy: usize) -> Self {
        Self {
            nxy,
            t_acc: vec![0.0; nxy],
            p_acc: vec![0.0; nxy],
            n_acc: 0,
            cur: 0,
            mon_t: vec![0.0; nxy * 12],
            mon_p: vec![0.0; nxy * 12],
            filled: 0,
            zone: vec![0; nxy],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.nxy);
    }

    pub fn progress(&self) -> f64 {
        self.filled.count_ones() as f64 / 12.0
    }

    /// 存档：导出逐月累加器 + 已完成月份掩码 + 当前月 + 已分类的气候区。
    ///
    /// 这几个是"跑一年才攒出来"的东西，重启后重跑一遍要几分钟，
    /// 所以必须随地图一起存（用户要求"下次重进可以直接重建"）。
    pub fn export(&self) -> (Vec<f32>, Vec<f32>, u16, usize, Vec<u8>) {
        (
            self.mon_t.clone(),
            self.mon_p.clone(),
            self.filled,
            self.cur,
            self.zone.clone(),
        )
    }

    /// 恢复。长度不符返回 Err（不同分辨率的存档不能混用）。
    pub fn import(
        &mut self,
        mon_t: &[f32],
        mon_p: &[f32],
        filled: u16,
        cur: usize,
        zone: &[u8],
    ) -> Result<(), String> {
        if mon_t.len() != self.nxy * 12 || mon_p.len() != self.nxy * 12 {
            return Err(format!(
                "气候月统计长度不符：期望 {}，得到 {}",
                self.nxy * 12,
                mon_t.len()
            ));
        }
        if zone.len() != self.nxy {
            return Err(format!("气候区长度不符：期望 {}，得到 {}", self.nxy, zone.len()));
        }
        self.mon_t.copy_from_slice(mon_t);
        self.mon_p.copy_from_slice(mon_p);
        self.filled = filled & 0x0FFF;
        self.cur = cur.min(11);
        self.zone.copy_from_slice(zone);
        Ok(())
    }

    /// 累加一次物理步。`month` 为模式月（0 = 春分后第一个月）。
    /// 返回 true 表示刚好凑满 12 个月，调用方应立即 `classify`。
    pub fn push(&mut self, month: usize, dt_days: f64, t_c: &[f64], p_mm_day: &[f64]) -> bool {
        let mut full = false;
        if month != self.cur {
            full = self.finalize();
            self.cur = month;
        }
        for k in 0..self.nxy {
            self.t_acc[k] += t_c[k];
            self.p_acc[k] += p_mm_day[k] * dt_days;
        }
        self.n_acc += 1;
        full
    }

    /// 结算上一个月。春分 ≈ 3 月 20 日，所以模式月 0 对应日历 4 月。
    fn finalize(&mut self) -> bool {
        if self.n_acc == 0 {
            return false;
        }
        let cal = (self.cur + 3) % 12;
        let inv = 1.0 / self.n_acc as f64;
        for k in 0..self.nxy {
            self.mon_t[k * 12 + cal] = (self.t_acc[k] * inv) as f32;
            self.mon_p[k * 12 + cal] = self.p_acc[k] as f32;
            self.t_acc[k] = 0.0;
            self.p_acc[k] = 0.0;
        }
        self.n_acc = 0;
        self.filled |= 1 << cal;
        self.filled == 0x0FFF
    }

    /// 对陆地格做柯本分类；海洋为 0。
    pub fn classify(&mut self, land: &[bool], lat: &[f64]) {
        for k in 0..self.nxy {
            if !land[k] {
                self.zone[k] = 0;
                continue;
            }
            let (mut t, mut p) = ([0.0; 12], [0.0; 12]);
            for m in 0..12 {
                t[m] = self.mon_t[k * 12 + m] as f64;
                p[m] = self.mon_p[k * 12 + m] as f64;
            }
            self.zone[k] = koppen::classify(&t, &p, lat[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rainforest_after_one_year_only() {
        let mut c = Clim::new(1);
        let (mut full_at, mut month_changes) = (None, 0);
        for step in 0..(13 * 30 * 4) {
            let month = (step / (30 * 4)) % 12;
            if c.push(month, 0.25, &[27.0], &[8.0]) {
                full_at.get_or_insert(step);
            }
            if step % 120 == 0 {
                month_changes += 1;
            }
        }
        assert!(full_at.is_some(), "12 个月后应凑满（月切换 {month_changes} 次）");
        assert!((c.progress() - 1.0).abs() < 1e-12);
        c.classify(&[true], &[1.0]);
        assert_eq!(koppen::code(c.zone[0]), "Af");
        c.classify(&[false], &[1.0]);
        assert_eq!(c.zone[0], 0);
    }

    #[test]
    fn progress_grows_monthly() {
        let mut c = Clim::new(1);
        for step in 0..(5 * 120 + 1) {
            c.push(step / 120, 0.25, &[10.0], &[1.0]);
        }
        assert!((c.progress() - 5.0 / 12.0).abs() < 1e-12, "{}", c.progress());
    }
}
