use jolteon_dsl::{gbnf_grammar, spec_text, Session};

#[test]
fn test_dsl_pipe_session_and_cow_tx() {
    assert!(spec_text().contains("Jolteon-Pipe"));
    assert!(gbnf_grammar().contains("root ::="));

    let mut sess = Session::new();
    let script = r#"
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        hero = torus(0.65, 0.22, z0=0.05) | mat("brushed_steel", base=(0.70, 0.74, 0.80), metallic=0.95, rough=0.22, aniso=0.5)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5, 1.5), ev=4.0, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0, 3.0), ev=3.2, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=42) | frame(hero, fill=0.68, az=32, el=24)
        render(engine="fast", res=(128, 128), tone="agx", strict=true)
    "#;
    let out = sess.eval(script, true);
    assert!(out.ok, "DSL eval failed:\n{}", out.summary);
    assert!(out.summary.contains("strict=PASS"));

    // Checkpoint, mutate into broken camera (strict rollback), then restore
    sess.checkpoint("good");
    let bad = sess.eval(r#"camera(pos=(0, 0, 100), target=(0, 0, 200))"#, true);
    assert!(!bad.ok, "off-screen camera should fail strict");
    // Auto-rollback preserved the working scene!
    let check = sess.inspect(Some((0.5, 0.5)));
    assert!(check.contains("probe(0.500,0.500):"));

    sess.rollback("good").expect("rollback ok");
    let png = sess.export_png();
    assert_eq!(&png[0..4], &[137, 80, 78, 71]);
    let sheet = sess.export_contact_sheet("4view").expect("4view sheet");
    assert_eq!(&sheet[0..4], &[137, 80, 78, 71]);

    // Move 37 lazy probe-first eval + lazy pixel materialization on export
    let mut probe_sess = Session::new();
    let pr = probe_sess.eval_probe(script, true);
    assert!(pr.ok, "eval_probe failed:\n{}", pr.summary);
    assert!(!pr.rendered, "eval_probe must not allocate dense framebuffer");
    assert!(probe_sess.last_render.is_none());
    let insp = probe_sess.inspect(Some((0.5, 0.5)));
    assert!(insp.contains("probe(0.500,0.500):"));
    assert!(probe_sess.last_render.is_none(), "inspect after eval_probe must stay lazy");
    // Forced strict failure in eval_probe rolls back atomically
    let bad_p = probe_sess.eval_probe(r#"render(engine="fast", res=(128, 128), ev=9.0, strict=true)"#, true);
    assert!(!bad_p.ok, "ev=9.0 should fail strict in eval_probe");
    // Lazy materialization on export_png
    let lazy_png = probe_sess.export_png();
    assert_eq!(&lazy_png[0..4], &[137, 80, 78, 71]);
    assert!(probe_sess.last_render.is_some());
}

#[test]
fn shader_variant_keeps_source_material_and_texture_bindings() {
    use jolteon_ir::Material;
    let mut session = Session::new();
    let mut source = Material::preset("ceramic");
    source.name = "Paint".into();
    source.textures.uv_transform.scale = [2.0, 3.0];
    let original = session.scene.add_material(source);
    let result = session.eval_probe(r#"
        hero = sphere(0.4) | mat("paint_variant", from="Paint", shader="base=base*0.5; rough=x(uv)")
        camera(fov=45) | frame(hero)
    "#, false);
    assert!(!result.summary.starts_with("ERR"), "{}", result.summary);
    let mat_idx = session.scene.objects[session.vars["hero"][0]].material_override.unwrap();
    let material = &session.scene.materials[mat_idx as usize];
    assert_eq!(material.textures.uv_transform.scale, [2.0, 3.0]);
    assert!(!material.svm.is_empty());
    assert!(session.scene.materials[original as usize].svm.is_empty());
}

#[test]
fn a_failed_decode_does_not_install_partial_materials_or_consume_undo() {
    let mut session = Session::new();
    let count = session.scene.materials.len();
    let bytes = br#"{"asset":{"version":"2.0"},"materials":[{"name":"first"},{"extras":{"jolteon_shader":42}}]}"#;
    let error = session.load_bytes("hinge", "gltf", bytes).unwrap_err();
    assert!(error.contains("must be text"), "{error}");
    assert_eq!(session.scene.materials.len(), count);
    assert!(!session.vars.contains_key("hinge"));
    assert!(session.undo().is_err());
}

fn meter_lux(summary: &str, label: &str) -> f32 {
    let line = summary
        .lines()
        .find(|l| l.starts_with(&format!("incident '{label}'")))
        .unwrap_or_else(|| panic!("no reading '{label}' in:\n{summary}"));
    let e = line
        .split("E=")
        .nth(1)
        .unwrap()
        .split(" lx")
        .next()
        .unwrap();
    e.parse().unwrap()
}

#[test]
fn test_photometric_units_round_trip() {
    use jolteon_ir::{kelvin_to_rgb, Light, Vec3};
    let warm = kelvin_to_rgb(3200.0);
    let mut area = Light::area_rect(
        "a",
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        0.5,
        0.5,
        warm,
        1.0,
    );
    area.set_candela(1000.0);
    assert!((area.candela().unwrap() - 1000.0).abs() < 0.01);
    // A one-sided Lambertian emitter's flux is pi times its peak intensity.
    assert!((area.lumens().unwrap() - 1000.0 * std::f32::consts::PI).abs() < 0.1);
    let mut point = Light::point("p", Vec3::ZERO, warm, 1.0, 0.0);
    point.set_lumens(10_000.0);
    assert!((point.lumens().unwrap() - 10_000.0).abs() < 0.5);
    assert!((point.candela().unwrap() - 10_000.0 / (4.0 * std::f32::consts::PI)).abs() < 0.01);
    let mut spot = Light::spot("s", Vec3::ZERO, -Vec3::Z, Vec3::ONE, 1.0, 0.8, 0.2, 0.0);
    spot.set_lumens(800.0);
    assert!((spot.lumens().unwrap() - 800.0).abs() < 0.1);
    let mut sun = Light::sun("sun", Vec3::Z, warm, 1.0, 0.53);
    sun.set_lux(100_000.0);
    assert!(sun.lumens().is_none() && sun.candela().is_none());
    assert!(
        (sun.color.luminance() * sun.power * jolteon_ir::LUMENS_PER_WATT - 100_000.0).abs() < 1.0
    );
}

#[test]
fn test_photometric_units_reject_conflicts() {
    let mut s = Session::new();
    let both = s.eval(r#"point_light("p", power=100, lumens=800)"#, false);
    assert!(
        !both.ok && both.summary.contains("choose one intensity unit"),
        "{}",
        both.summary
    );
    let sun_cd = s.eval(r#"sun_light("sun", cd=1000)"#, false);
    assert!(
        !sun_cd.ok && sun_cd.summary.contains("does not accept cd="),
        "{}",
        sun_cd.summary
    );
    let area_lux = s.eval(r#"area_light("k", lux=500)"#, false);
    assert!(
        !area_lux.ok && area_lux.summary.contains("does not accept lux="),
        "{}",
        area_lux.summary
    );
}

/// CIE 171:2006 TC 5.2: 1000 cd source 3 m above a horizontal plane, Lambertian distribution.
#[test]
fn test_incident_meter_matches_cie171_point_source() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.8,0.8,0.8), spec=0)
        iso = point_light("iso", pos=(0,0,3), cd=1000, radius=0)
        incident("A_iso", pos=(0,0,0))
        clear_lights()
        lum = area_light("lum", size=(0.01,0.01), pos=(0,0,3), target=(0,0,0), cd=1000)
        incident("A", pos=(0,0,0), normal=(0,0,1))
        incident("D", pos=(1.5,0,0))
        incident("J", pos=(1.5,1.5,0), facing=(1.5,1.5,1))
        incident("A_tilted", pos=(0,0,0), facing="lum")
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    for (label, cie) in [
        ("A_iso", 111.11),
        ("A", 111.11),
        ("D", 71.11),
        ("J", 49.39),
        ("A_tilted", 111.11),
    ] {
        let e = meter_lux(&out.summary, label);
        assert!(
            ((e - cie) / cie).abs() < 0.002,
            "{label}: {e} lx vs CIE {cie} lx"
        );
    }
    assert!(out.summary.contains("EV100="), "{}", out.summary);
}

#[test]
fn test_incident_meter_respects_shadows_and_reports_bounce() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.5,0.5,0.5), spec=0)
        blocker = box(1, 1, 0.1, at=(0,0,1.5), z0=1.5)
        sun = sun_light("sun", az=0, el=90, lux=50000)
        incident("shade", pos=(0,0,0))
        incident("open", pos=(3,0,0))
        incident("under_side", pos=(0,0,1.49), normal=(0,0,-1), bounce=1024)
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(meter_lux(&out.summary, "shade") < 1.0, "{}", out.summary);
    assert!(
        (meter_lux(&out.summary, "open") - 50_000.0).abs() < 50.0,
        "{}",
        out.summary
    );
    // The blocker's underside sees no sun, only light bounced off the sunlit floor.
    let bounce = meter_lux(&out.summary, "under_side");
    assert!(
        bounce > 1000.0 && bounce < 25_000.0,
        "bounce {bounce} lx:\n{}",
        out.summary
    );
}

#[test]
fn focus_sets_and_clears_the_question_focus() {
    let mut sess = Session::new();
    let ok = |sess: &mut Session, code: &str| {
        let r = sess.eval(code, false);
        assert!(r.ok, "{code}: {}", r.summary);
    };
    ok(&mut sess, r#"focus(parts="base, pin", tags="top", lineage=(3, 7), context_spp=2, dilate=0)"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!(f.parts, vec!["base".to_string(), "pin".to_string()]);
    assert_eq!(f.tags, vec!["top".to_string()]);
    assert_eq!(f.lineages, vec![3, 7]);
    assert_eq!((f.context_spp, f.dilate), (2, 0));

    ok(&mut sess, r#"focus(parts="pin")"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!((f.context_spp, f.dilate), (4, 1), "defaults");

    ok(&mut sess, "focus(off)");
    assert!(sess.scene.focus.is_none());

    assert!(!sess.eval("focus(context_spp=2)", false).ok, "a focus needs a selector");
    ok(&mut sess, r#"render(engine="pt", spp=8, adaptive=0)"#);
    assert_eq!(sess.config.adaptive_threshold, 0.0);
}
