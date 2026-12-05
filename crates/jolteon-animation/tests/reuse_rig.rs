use jolteon_animation::run;
use serde_json::{json, Value};
use std::fs;

#[test]
fn sibling_order_changes_without_moving_the_cards() {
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
    let read = |name| serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap();
    let write = |name, value: &Value| {
        fs::write(dir.join(name), serde_json::to_vec(value).unwrap()).unwrap()
    };
    let mut mobile: Value = serde_json::from_str(include_str!(
        "../../../examples/animation/rig-order/mobile.json"
    ))
    .unwrap();
    let mut template: Value = serde_json::from_str(include_str!(
        "../../../examples/animation/rig-order/template.json"
    ))
    .unwrap();
    let bind = |x| json!([1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., x, 0., 0., 1.]);
    mobile["meshes"][0]["inverse_binds"] = json!([bind(0.), bind(0.75), bind(-0.75)]);
    mobile["meshes"][0]["weights"][0] = json!({"1":0.25,"2":0.75});
    write("mobile.json", &mobile);
    write("template.json", &template);
    write("sample.json", &json!({"fps":4,"joints":["left","right"]}));
    let sample =
        |name| invoke(&["sample", name, "lift", "sample.json"]).unwrap()["asset"]["frames"].clone();

    invoke(&["reuse-rig", "mobile.json", "template.json", "ordered.json"]).unwrap();
    let ordered = read("ordered.json");
    assert_eq!(ordered["bones"][2]["name"], "left");
    assert_eq!(
        ordered["meshes"][0]["weights"][0],
        json!({"2":0.25,"1":0.75})
    );
    assert_eq!(
        ordered["meshes"][0]["inverse_binds"][2],
        mobile["meshes"][0]["inverse_binds"][1]
    );
    assert_eq!(ordered["clips"]["lift"][0]["bone"], 2);
    assert_eq!(ordered["looping"], mobile["looping"]);
    assert_eq!(sample("mobile.json"), sample("ordered.json"));
    invoke(&["export", "ordered.json", "mobile.glb"]).unwrap();
    invoke(&["import", "mobile.glb", "roundtrip.json"]).unwrap();
    assert_eq!(sample("mobile.json"), sample("roundtrip.json"));
    invoke(&[
        "playback",
        "mobile.json",
        "Mobile",
        "lift",
        "4",
        "front",
        "64",
        "original.png",
    ])
    .unwrap();
    invoke(&[
        "playback",
        "ordered.json",
        "Mobile",
        "lift",
        "4",
        "front",
        "64",
        "ordered.png",
    ])
    .unwrap();
    assert_eq!(
        fs::read(dir.join("original.png")).unwrap(),
        fs::read(dir.join("ordered.png")).unwrap()
    );

    for (field, bad) in [
        ("translation", json!([-0.7, 0, 0])),
        ("parent", json!(1)),
        ("name", json!("extra")),
    ] {
        let original = template["bones"][2][field].clone();
        template["bones"][2][field] = bad;
        write("different.json", &template);
        assert!(invoke(&["reuse-rig", "mobile.json", "different.json", "bad.json"]).is_err());
        assert!(!dir.join("bad.json").exists());
        template["bones"][2][field] = original;
    }
}
