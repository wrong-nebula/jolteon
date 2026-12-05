use jolteon_animation::run;
use serde_json::{json, Value};
use std::fs;

#[test]
fn a_taller_rig_keeps_its_rest_pose_and_gains_a_clip() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let invoke = |args: &[&str]| {
        let path = dir.to_str().unwrap();
        run(&["--input-root", path, "--output-root", path]
            .into_iter()
            .chain(args.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>())
    };
    let write =
        |name, v: &Value| fs::write(dir.join(name), serde_json::to_vec(v).unwrap()).unwrap();
    let read = |name| serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap();
    let mut src: Value =
        serde_json::from_str(include_str!("../../../examples/animation/pennant.json")).unwrap();
    let mut dst: Value = serde_json::from_str(include_str!(
        "../../../examples/animation/retarget/tall-pennant.json"
    ))
    .unwrap();
    dst["clips"] = json!({"still":[{"bone":0,"curves":{"translation":{"keys":[{"time":0.0,"value":[0,0,0]}]}}}]});
    write("src.json", &src);
    write("dst.json", &dst);
    fs::write(
        dir.join("map.json"),
        include_bytes!("../../../examples/animation/retarget/map.json"),
    )
    .unwrap();
    fs::write(
        dir.join("sample.json"),
        include_bytes!("../../../examples/animation/retarget/sample.json"),
    )
    .unwrap();
    let transfer = |map, name, out| {
        invoke(&[
            "retarget", "src.json", "sway", "dst.json", map, name, "4", out,
        ])
    };
    let sample =
        |name| invoke(&["sample", name, "wind", "sample.json"]).unwrap()["asset"]["frames"].clone();

    let report = transfer("map.json", "wind", "result.json").unwrap();
    assert_eq!(report["warnings"], json!([]));
    let result = read("result.json");
    assert!(result["clips"]["still"].is_array());
    assert_eq!(result["looping"], json!(["wind"]));
    assert_eq!(
        sample("result.json")[0]["positions"][1],
        json!([0., 1.5, 0.])
    );
    assert!(
        (sample("result.json")[1]["positions"][1][0]
            .as_f64()
            .unwrap()
            - 0.20)
            .abs()
            < 1e-6
    );
    invoke(&["export", "result.json", "wind.glb"]).unwrap();
    invoke(&["import", "wind.glb", "roundtrip.json"]).unwrap();
    assert_eq!(sample("result.json"), sample("roundtrip.json"));

    // Rotate the source X displacement onto the target Y axis.
    let q = std::f32::consts::FRAC_1_SQRT_2;
    write(
        "alignment.json",
        &json!({"joints":{"tip":"flag"},"alignment":[0.,0.,q,q]}),
    );
    transfer("alignment.json", "wind", "aligned.json").unwrap();
    let aligned = sample("aligned.json");
    let flag = &aligned[1]["positions"][1];
    assert!(flag[0].as_f64().unwrap().abs() < 1e-6);
    assert!((flag[1].as_f64().unwrap() - 1.9).abs() < 1e-6);

    // A quarter turn of the destination parent makes its child's local Y point along -X.
    dst["bones"][0]["rotation"] = json!([0., 0., q, q]);
    write("dst.json", &dst);
    src["clips"]["sway"][0]["curves"]["translation"]["interpolation"] = json!("STEP");
    src["clips"]["sway"][0]["curves"]["translation"]["keys"][1]["time"] = json!(0.375);
    src["clips"]["sway"][0]["curves"]["rotation"] = json!({"keys":[
        {"time":0,"value":[0,0,0,1]},{"time":0.375,"value":[q,0,0,q]}]});
    write("src.json", &src);
    write("partial.json", &json!({"joints":{"tip":"flag"}}));
    transfer("partial.json", "stepped", "step.json").unwrap();
    let step = read("step.json");
    assert_eq!(step["clips"]["stepped"].as_array().unwrap().len(), 1);
    let curves = &step["clips"]["stepped"][0]["curves"];
    let keys = curves["translation"]["keys"].as_array().unwrap();
    let change = keys.iter().position(|k| k["time"] == 0.375).unwrap();
    assert!((keys[change - 1]["value"][1].as_f64().unwrap() - 1.5).abs() < 1e-5);
    assert!((keys[change]["value"][1].as_f64().unwrap() - 1.1).abs() < 1e-5);
    let dst_rotation = &curves["rotation"]["keys"][change]["value"];
    assert!(dst_rotation[0].as_f64().unwrap().abs() < 1e-5);
    assert!((dst_rotation[1].as_f64().unwrap() + f64::from(q)).abs() < 1e-5);

    write("root-only.json", &json!({"joints":{"base":"mast"}}));
    assert_eq!(
        transfer("root-only.json", "partial", "root.json").unwrap()["warnings"][0]["joint"],
        "tip"
    );
    for (name, mapping) in [
        ("wind", json!({"joints":{"missing":"mast"}})),
        ("wind", json!({"joints":{"tip":"mast","base":"mast"}})),
        (
            "wind",
            json!({"joints":{"tip":"flag"},"translation_scale":0}),
        ),
        ("still", json!({"joints":{"base":"mast"}})),
    ] {
        write("bad-map.json", &mapping);
        assert!(transfer("bad-map.json", name, "bad.json").is_err());
        assert!(!dir.join("bad.json").exists());
    }
}
