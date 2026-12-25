//! Verification tests for Jolteon's pure-Rust OIDN 3 `KPUNet` spatial and temporal+upscale engine.

use jolteon_cpu::oidn3::{
    CpuKpuNet, CpuTemporalState, Oidn3ModelKind, Oidn3Weights, SpatialInputs, TemporalInputs,
};
use std::path::Path;

fn read_f32_vec(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read fixture f32 file");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_rgb_vec(path: &Path) -> Vec<[f32; 3]> {
    let f = read_f32_vec(path);
    assert_eq!(f.len() % 3, 0);
    f.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

#[test]
fn tza_rejects_corrupt_header() {
    assert!(Oidn3Weights::from_bytes(&[]).is_err());
    assert!(Oidn3Weights::from_bytes(&[0u8; 16]).is_err());
    // Valid magic, wrong version (v2)
    let mut bad_ver = [0u8; 16];
    bad_ver[0..2].copy_from_slice(&0x41D7u16.to_le_bytes());
    bad_ver[2] = 2;
    assert!(Oidn3Weights::from_bytes(&bad_ver).is_err());
}

#[test]
fn oidn3_spatial_and_temporal_match_pytorch_reference() {
    let Ok(weights_dir) = std::env::var("JOLTEON_OIDN3_TEST_WEIGHTS_DIR") else {
        return;
    };
    let Ok(ref_dir) = std::env::var("JOLTEON_OIDN3_TEST_REF_DIR") else {
        return;
    };
    let wdir = Path::new(&weights_dir);
    let rdir = Path::new(&ref_dir);

    // 1. Spatial 52x48 exact parity
    let spatial_w =
        Oidn3Weights::from_file(wdir.join("rtvsd_col_alb_nrm_i8.tza")).expect("load spatial tza");
    assert_eq!(spatial_w.kind, Oidn3ModelKind::Spatial);
    let spatial_net = CpuKpuNet::from_weights(&spatial_w);

    let s_col = read_rgb_vec(&rdir.join("spatial_col.f32"));
    let s_alb = read_rgb_vec(&rdir.join("spatial_alb.f32"));
    let s_nrm = read_rgb_vec(&rdir.join("spatial_nrm.f32"));
    let s_ref = read_rgb_vec(&rdir.join("spatial_ref.f32"));

    let s_out = spatial_net
        .execute_spatial(&SpatialInputs {
            width: 52,
            height: 48,
            color: &s_col,
            albedo: &s_alb,
            normal: &s_nrm,
            exposure: None,
        })
        .expect("execute spatial");

    assert_eq!(s_out.len(), s_ref.len());
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    for (g, r) in s_out.iter().zip(s_ref.iter()) {
        for c in 0..3 {
            let e = (g[c] - r[c]).abs();
            max_err = max_err.max(e);
            sum_err += f64::from(e);
        }
    }
    let mae = sum_err / (s_out.len() * 3) as f64;
    assert!(
        mae < 5e-4 && max_err < 1e-2,
        "spatial CPU vs PyTorch mismatch: mae={mae:.6} max_err={max_err:.6}"
    );

    // 2. Temporal 36x32 -> 72x64 (2x upscale, 2 frames with jitter & motion) exact parity
    let temp_w = Oidn3Weights::from_file(wdir.join("rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza"))
        .expect("load temporal tza");
    assert_eq!(temp_w.kind, Oidn3ModelKind::Temporal);
    let temp_net = CpuKpuNet::from_weights(&temp_w);
    let mut state = CpuTemporalState::new();
    let jitters = [[0.125f32, -0.25], [-0.25, 0.1666667]];

    for (fi, &jit) in jitters.iter().enumerate() {
        let col = read_rgb_vec(&rdir.join(format!("temp_f{fi}_col.f32")));
        let dalb = read_rgb_vec(&rdir.join(format!("temp_f{fi}_dalb.f32")));
        let salb = read_rgb_vec(&rdir.join(format!("temp_f{fi}_salb.f32")));
        let nrm = read_rgb_vec(&rdir.join(format!("temp_f{fi}_nrm.f32")));
        let rgh = read_f32_vec(&rdir.join(format!("temp_f{fi}_rgh.f32")));
        let depth = read_f32_vec(&rdir.join(format!("temp_f{fi}_depth.f32")));
        let mv = read_rgb_vec(&rdir.join(format!("temp_f{fi}_mv.f32")));
        let t_ref = read_rgb_vec(&rdir.join(format!("temp_f{fi}_ref.f32")));

        let t_out = temp_net
            .execute_temporal(
                &TemporalInputs {
                    in_width: 36,
                    in_height: 32,
                    out_width: 72,
                    out_height: 64,
                    color: &col,
                    diffuse_albedo: &dalb,
                    specular_albedo: &salb,
                    normal: &nrm,
                    roughness: &rgh,
                    depth: &depth,
                    motion: &mv,
                    jitter_offset: jit,
                    exposure: None,
                    reset_history: false,
                },
                &mut state,
            )
            .expect("execute temporal");

        assert_eq!(t_out.len(), t_ref.len());
        let mut t_max = 0.0f32;
        let mut t_sum = 0.0f64;
        for (g, r) in t_out.iter().zip(t_ref.iter()) {
            for c in 0..3 {
                let e = (g[c] - r[c]).abs();
                t_max = t_max.max(e);
                t_sum += f64::from(e);
            }
        }
        let t_mae = t_sum / (t_out.len() * 3) as f64;
        assert!(
            t_mae < 5e-4 && t_max < 1e-2,
            "temporal frame {fi} CPU vs PyTorch mismatch: mae={t_mae:.6} max_err={t_max:.6}"
        );
    }
}
