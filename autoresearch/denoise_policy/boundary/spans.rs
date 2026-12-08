//! Per-pass scanline spans. Only neighborhoods with unequal budgets store pixel weights.
const TILE: usize = 16;
pub(super) const UNIT: u8 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Work {
    Full,
    Skip,
    Blend(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub end: usize,
    pub work: Work,
}

#[derive(Default)]
struct Schedule {
    offsets: Vec<usize>,
    spans: Vec<Span>,
}

impl Schedule {
    fn push(&mut self, end: usize, work: Work) {
        let row_start = *self.offsets.last().unwrap();
        if self.spans.len() > row_start && !matches!(work, Work::Blend(_)) {
            let last = self.spans.last_mut().unwrap();
            if last.work == work {
                last.end = end;
                return;
            }
        }
        self.spans.push(Span { end, work });
    }
}

#[derive(Clone, Copy)]
struct Tap {
    lo: usize,
    hi: usize,
    weight: usize,
}

fn tap(pixel: usize, count: usize, radius: usize) -> Tap {
    let tile = pixel / TILE;
    let local = pixel % TILE;
    let (lo, hi, numerator) = if local < radius && tile > 0 {
        (tile - 1, tile, 2 * (local + radius) + 1)
    } else if local >= TILE - radius && tile + 1 < count {
        (tile, tile + 1, 2 * (local + radius - TILE) + 1)
    } else {
        return Tap {
            lo: tile,
            hi: tile,
            weight: 0,
        };
    };
    Tap {
        lo,
        hi,
        weight: numerator * 32 / (4 * radius),
    }
}

pub(super) struct Plan {
    passes: Vec<Schedule>,
    pub weights: Vec<u8>,
}

impl Plan {
    pub fn new(w: usize, h: usize, budgets: &[u8], radius: usize, passes: usize) -> Self {
        assert!(matches!(radius, 4 | 8) && passes <= 5);
        let nx = w.div_ceil(TILE);
        let ny = h.div_ceil(TILE);
        assert_eq!(budgets.len(), nx * ny);
        let mut plan = Self {
            passes: (0..passes).map(|_| Schedule::default()).collect(),
            weights: Vec::new(),
        };
        let xs: Vec<_> = (0..w).map(|x| tap(x, nx, radius)).collect();
        let mut groups = Vec::new();
        let mut start = 0;
        while start < w {
            let mut end = start + 1;
            while end < w && (xs[end].lo, xs[end].hi) == (xs[start].lo, xs[start].hi) {
                end += 1;
            }
            groups.push(start..end);
            start = end;
        }
        for y in 0..h {
            let row = tap(y, ny, radius);
            for schedule in &mut plan.passes {
                schedule.offsets.push(schedule.spans.len());
            }
            for group in &groups {
                let x = xs[group.start];
                let a = budgets[row.lo * nx + x.lo];
                let b = budgets[row.lo * nx + x.hi];
                let c = budgets[row.hi * nx + x.lo];
                let d = budgets[row.hi * nx + x.hi];
                let offset = plan.weights.len();
                let (lo, hi) = if a == b && a == c && a == d {
                    (a * UNIT, a * UNIT)
                } else {
                    let left = (32 - row.weight) * usize::from(a) + row.weight * usize::from(c);
                    let right = (32 - row.weight) * usize::from(b) + row.weight * usize::from(d);
                    let mut lo = u8::MAX;
                    let mut hi = 0;
                    for col in &xs[group.clone()] {
                        let q = (((32 - col.weight) * left + col.weight * right + 16) / 32) as u8;
                        plan.weights.push(q);
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                    (lo, hi)
                };
                for (p, schedule) in plan.passes.iter_mut().enumerate() {
                    let used = p as u8 * UNIT;
                    let work = if hi <= used {
                        Work::Skip
                    } else if lo >= used + UNIT {
                        Work::Full
                    } else {
                        Work::Blend(offset)
                    };
                    schedule.push(group.end, work);
                }
            }
        }
        for schedule in &mut plan.passes {
            schedule.offsets.push(schedule.spans.len());
        }
        plan
    }
    pub fn row(&self, pass: usize, y: usize) -> &[Span] {
        let s = &self.passes[pass];
        &s.spans[s.offsets[y]..s.offsets[y + 1]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_weights_for_uniform_tiles() {
        let plan = Plan::new(37, 19, &[2; 6], 4, 5);
        assert!(plan.weights.is_empty());
        for pass in 0..5 {
            let spans = plan.row(pass, 18);
            assert_eq!(spans.len(), 1);
            assert_eq!(spans[0].end, 37);
            assert_eq!(
                spans[0].work,
                if pass < 2 { Work::Full } else { Work::Skip }
            );
        }
    }
    #[test]
    fn wide_matches_dense_and_narrow_has_exact_support() {
        let (w, h) = (51, 33);
        let tiles = [2, 5, 3, 5, 5, 2, 3, 5, 5, 5, 1, 1];
        let dense = super::super::pass_blend::budget_map(w, h, &tiles);
        for radius in [4, 8] {
            let plan = Plan::new(w, h, &tiles, radius, 5);
            for y in 0..h {
                for p in 0..5 {
                    let mut start = 0;
                    for span in plan.row(p, y) {
                        for x in start..span.end {
                            let q = match span.work {
                                Work::Skip => 0,
                                Work::Full => UNIT,
                                Work::Blend(offset) => plan.weights[offset + x - start]
                                    .saturating_sub(p as u8 * UNIT)
                                    .min(UNIT),
                            };
                            if radius == 8 {
                                assert_eq!(
                                    q,
                                    dense[y * w + x].saturating_sub(p as u8 * UNIT).min(UNIT)
                                );
                            } else if (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16)) {
                                let budget = tiles[(y / 16) * w.div_ceil(16) + x / 16] as usize;
                                assert_eq!(q, if p < budget { UNIT } else { 0 });
                            }
                        }
                        start = span.end;
                    }
                    assert_eq!(start, w);
                }
            }
        }
    }
}
