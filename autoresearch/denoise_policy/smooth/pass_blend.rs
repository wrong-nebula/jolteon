//! Interpolate pass budgets between 16×16 tile centers. One byte per pixel
//! encodes whole passes and the weight of the final, partially applied pass.
const TILE: usize = 16;
pub(super) const UNIT: u8 = 32;

#[derive(Clone, Copy)]
struct Axis {
    lo: usize,
    hi: usize,
    hi_weight: usize,
}

fn taps(pixel: usize, tiles: usize) -> Axis {
    // Pixel centers are half-integers. Extend the nearest tile at the image edge.
    let center = (2 * pixel + 1).saturating_sub(TILE);
    let lo = (center / (2 * TILE)).min(tiles - 1);
    Axis {
        lo,
        hi: (lo + 1).min(tiles - 1),
        hi_weight: center % (2 * TILE),
    }
}

pub(super) fn budget_map(width: usize, height: usize, tiles: &[u8]) -> Vec<u8> {
    let nx = width.div_ceil(TILE);
    let ny = height.div_ceil(TILE);
    assert_eq!(tiles.len(), nx * ny);
    assert!(tiles.iter().all(|&b| b <= 5));
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let xs: Vec<_> = (0..width).map(|x| taps(x, nx)).collect();
    let mut map = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = taps(y, ny);
        let top = &tiles[row.lo * nx..][..nx];
        let bottom = &tiles[row.hi * nx..][..nx];
        for col in &xs {
            let blend_x = |s: &[u8]| {
                (32 - col.hi_weight) * usize::from(s[col.lo])
                    + col.hi_weight * usize::from(s[col.hi])
            };
            let budget = (32 - row.hi_weight) * blend_x(top) + row.hi_weight * blend_x(bottom);
            map.push(((budget + 16) / 32) as u8);
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_partial_tiles() {
        assert_eq!(budget_map(0, 9, &[]), vec![]);
        for b in 0..=5 {
            assert_eq!(budget_map(33, 17, &[b; 6]), vec![b * UNIT; 33 * 17]);
        }
    }

    #[test]
    fn continuous_at_edges_and_corners() {
        let ramp = budget_map(32, 1, &[2, 5]);
        assert_eq!((ramp[0], ramp[31]), (2 * UNIT, 5 * UNIT));
        assert!(ramp.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] <= 6));
        assert_eq!(ramp[15] + ramp[16], 7 * UNIT);
        let diagonal = budget_map(32, 32, &[2, 5, 5, 2]);
        assert!(diagonal.iter().all(|&v| (2 * UNIT..=5 * UNIT).contains(&v)));
        for y in 0..32 {
            for x in 0..32 {
                assert_eq!(diagonal[y * 32 + x], diagonal[x * 32 + y]);
            }
        }
    }
}
