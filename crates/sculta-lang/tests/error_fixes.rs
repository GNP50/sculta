//! Error-path repair: a failed Sculta-Pipe eval ends with a verified `; fix: <line>`.
//!
//! These cases are idioms that agents bring from OpenSCAD, CadQuery, build123d and bpy
//! when they have not read the spec. Every fix shown must itself evaluate.

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn scene() -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s
}

fn err(src: &str) -> String {
    match eval_script(&mut scene(), Dialect::Pipe, src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

/// The single-line fix, checked to evaluate on its own.
fn fix(src: &str) -> String {
    let e = err(src);
    let fixed = e
        .rsplit_once("; fix: ")
        .map(|(_, f)| f.to_string())
        .unwrap_or_else(|| panic!("no fix for {src:?}: {e}"));
    assert!(
        !e.contains("accepted:"),
        "fix shown with the full name list: {e}"
    );
    eval_script(&mut scene(), Dialect::Pipe, &fixed)
        .unwrap_or_else(|e2| panic!("fix {fixed:?} does not evaluate: {e2}"));
    fixed
}

#[test]
fn foreign_idioms_get_a_working_corrected_line() {
    let cases = [
        (
            "p = box(4,2,0.4).cut(cyl(0.5,1))",
            "p = box(4,2,0.4) | cut(cyl(0.5,1))",
        ),
        (
            "p = box(4,2,0.4) - cyl(0.5,1)",
            "p = box(4,2,0.4) | cut(cyl(0.5,1))",
        ),
        (
            "p = box(1,1,1) + sphere(0.7)",
            "p = box(1,1,1) | add(sphere(0.7))",
        ),
        (
            "p = difference(box(4,2,0.4), cyl(0.5,1))",
            "p = cut(box(4,2,0.4), cyl(0.5,1))",
        ),
        ("p = cube(4,2,0.4)", "p = box(4,2,0.4)"),
        (
            "p = box(4,2,0.4) | fillet(0.1)",
            "p = box(4,2,0.4) | bevel(all, 0.1, segs=3)",
        ),
        (
            "p = box(4,2,0.4) | chamfer(0.1)",
            "p = box(4,2,0.4) | bevel(all, 0.1)",
        ),
        (
            "p = box(1,1,1) | rotate([0,0,45])",
            "p = box(1,1,1) | rotate(0,0,45)",
        ),
        (
            "p = box(1,1,1) | color(\"red\")",
            "p = box(1,1,1) | color(1, 0, 0)",
        ),
        ("p = box(4,2,0.4, center=true)", "p = box(4,2,0.4)"),
        ("p = cyl(1, 2, $fn=64)", "p = cyl(1, 2, segs=64)"),
        (
            "p = box(1,1,1) // base plate",
            "p = box(1,1,1) # base plate",
        ),
        (
            "p = box(1,1,1) | bevel(all, 0.1, wdth=0.05)",
            "p = box(1,1,1) | bevel(all, 0.1, width=0.05)",
        ),
        // Several problems on one line are fixed together.
        (
            "p = cube([4,2,0.4], center=true).cut(cylinder(r=0.5, h=1))",
            "p = box(4,2,0.4) | cut(cylinder(r=0.5, h=1))",
        ),
    ];
    for (src, want) in cases {
        assert_eq!(fix(src), want, "for {src:?}");
    }
}

#[test]
fn fixes_continue_down_the_script_and_report_what_remains() {
    let e = err("import cadquery as cq\np = cube(1,2,3)\nq = p | fillet(0.1)\nr = q | hole(0.2)");
    assert!(e.contains("; fix line 1: delete line 1"), "{e}");
    assert!(e.contains("; fix line 2: p = box(1,2,3)"), "{e}");
    assert!(
        e.contains("; fix line 3: q = p | bevel(all, 0.1, segs=3)"),
        "{e}"
    );
    assert!(
        e.contains("; next: line 4: | hole(): unknown pipeline op 'hole' (no hole op"),
        "{e}"
    );
    assert!(e.contains("note: box is centered on the origin"), "{e}");
}

#[test]
fn no_fix_without_verification_and_hints_for_blocks() {
    // A CadQuery workplane chain does not lower to one Pipe line: no fix is invented.
    let e = err("p = cq.Workplane(\"XY\").box(4,2,0.4).faces(\">Z\").hole(1.0)");
    assert!(!e.contains("fix"), "{e}");
    let e = err("for i in range(4):\n    p = box(1,1,1)");
    assert!(e.contains("hint: no for-blocks"), "{e}");
    let e = err("difference() { cube([4,2,0.4]); cylinder(r=0.5, h=1); }");
    assert!(e.contains("hint: no { } blocks"), "{e}");
    // Meaning beats spelling: `cube` is not offered as `tube`, `hole` not as `move`.
    let e = err("p = box(1,1,1) | hole(0.5)");
    assert!(
        e.contains("no hole op") && !e.contains("'move'") && !e.contains("accepted:"),
        "{e}"
    );
}

#[test]
fn repair_does_not_touch_the_scene_or_working_scripts() {
    let mut s = scene();
    eval_script(&mut s, Dialect::Pipe, "base = box(2,2,1)\nw = 3").unwrap();
    let before = s.part_names();
    // The repair evaluates patched scripts on a copy; the failed eval still rolls back fully.
    let e = eval_script(
        &mut s,
        Dialect::Pipe,
        "extra = cube(w,1,1)\nbase = base - cyl(0.2, 2)",
    )
    .unwrap_err();
    assert!(
        e.contains("fix line 1: extra = box(w,1,1)")
            && e.contains("fix line 2: base = base | cut(cyl(0.2, 2))"),
        "{e}"
    );
    let after = s.part_names();
    assert_eq!(before, after);
    assert_eq!(s.get_part("base").unwrap().faces.len(), 6);
    assert_eq!(s.get_scalar("w"), Some(3.0));
}

#[test]
fn issue_902_repair_verifies_hints_without_filesystem_imports() {
    let mut s = scene();
    assert!(s.allow_fs_import, "fresh Scene allows disk imports by default");
    let e = eval_script(
        &mut s,
        Dialect::Pipe,
        "part = cube(1,2,3)\nother = load(\"example.obj\")",
    )
    .unwrap_err();
    assert!(
        e.contains("; fix: part = box(1,2,3)") || e.contains("; fix line 1: part = box(1,2,3)"),
        "expected verified box fix, got: {e}"
    );
    assert!(
        e.contains("next: line 2:") && e.contains("filesystem import disabled"),
        "expected sandboxed load() diagnostic on line 2, got: {e}"
    );
    assert!(s.allow_fs_import, "real scene permissions must remain unchanged");
    assert!(s.part_names().is_empty(), "real scene must stay clean");

    // Even when a real file exists on disk, speculative hint verification must not read it.
    let tmp = std::env::temp_dir().join("sculta_issue_902_probe.obj");
    std::fs::write(&tmp, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    let script = format!(
        "part = cube(1,2,3)\nother = load(\"{}\")",
        tmp.display().to_string().replace('\\', "/")
    );
    let e2 = eval_script(&mut s, Dialect::Pipe, &script).unwrap_err();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        e2.contains("filesystem import disabled"),
        "scratch verification must not read existing local files: {e2}"
    );
    assert!(s.allow_fs_import);
}

#[test]
fn unclosed_brackets_in_an_untaken_branch_are_errors() {
    for src in [
        "v = 1 if true else [1, 2",
        "v = 1 if true else len([1, 2]",
        "def f(x) = x if x > 0 else [x\nv = f(1)",
    ] {
        let mut scene = Scene::new();
        let error = eval_script(&mut scene, Dialect::Pipe, src).unwrap_err();
        assert!(error.contains("line 1: "), "{src}: {error}");
    }
}
