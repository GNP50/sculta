//! A scene with the operation cache must end up exactly like one without it.

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn state(scene: &mut Scene) -> String {
    let mut out = String::new();
    for name in scene.part_names() {
        // Every mesh field, including the operation id and lineage of each face.
        let part = scene.get_part(&name).map(|m| format!("{m:?}"));
        out += &format!("{name}: {part:?}\n");
    }
    out += &format!("{:?}", scene.lint(Default::default()));
    out += &format!("{:?}{:?}", scene.take_notes(), scene.take_warnings());
    out
}

const PLATE: &str = "\
p = box(40, 30, 4) | bevel(vertical, 2, segs=3)
p = p | cut(cyl(1.5, 10), at=[(-14 + 7*i, 8, 0) for i in range(5)])
p = p | cut(cyl(1, 10), at=[(-14 + 7*i, -8, 0) for i in range(5)])
q = sphere(3, segs=16) | smooth_add(cyl(1, 8), 0.5) | move(0, 0, 20)
r = icosphere(3, subdiv=3) | decimate(0.5) | unwrap(angle=45) | move(0, 0, 3)
s = p | extrude(top, 1) | bevel(seam, 0.1)
";

#[test]
fn repeated_and_edited_scripts_match_an_uncached_scene() {
    let mut plain = Scene::new();
    let mut cached = Scene::new();
    cached.enable_op_cache(64 << 20);
    let edited = PLATE.replace("cyl(1, 10)", "cyl(1.2, 10)");
    let renamed = PLATE.replace("q = ", "ball = ");
    for (i, src) in [PLATE, PLATE, &edited, PLATE, &renamed, "p = p | cut(box(4, 4, 9))", PLATE]
        .into_iter()
        .enumerate()
    {
        let a = eval_script(&mut plain, Dialect::Pipe, src).map(|o| (o.parts.len(), o.diff));
        let b = eval_script(&mut cached, Dialect::Pipe, src).map(|o| (o.parts.len(), o.diff));
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "observation of run {i}");
        assert!(state(&mut plain) == state(&mut cached), "scene after run {i}");
    }
}

#[test]
fn a_full_cache_evicts_and_stays_correct() {
    let mut plain = Scene::new();
    let mut cached = Scene::new();
    cached.enable_op_cache(300_000);
    for r in [3, 4, 3, 5, 3, 4] {
        let src = format!("a = sphere({r}, segs=24) | cut(box(2, 2, 20))\nb = a | cut(cyl(1, 20, axis=x))");
        for scene in [&mut plain, &mut cached] {
            eval_script(scene, Dialect::Pipe, &src).expect("valid script");
        }
        assert!(state(&mut plain) == state(&mut cached), "radius {r}");
    }
}
