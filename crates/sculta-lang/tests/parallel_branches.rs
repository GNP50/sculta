//! Independent statements run on several threads. The scene must not show it.

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use std::fmt::Write as _;

/// Everything a script leaves behind, operation ids included. `proofs` adds the checks that each
/// mesh is known to have passed.
fn outcome(scene: &mut Scene, src: &str, proofs: bool) -> String {
    let mut out = String::new();
    match eval_script(scene, Dialect::Pipe, src) {
        Ok(mut obs) => {
            obs.elapsed_ms = 0.0;
            // The text repeats the time.
            obs.text.clear();
            let _ = writeln!(out, "{}", serde_json::to_string(&obs).expect("json"));
        }
        Err(e) => {
            let _ = writeln!(out, "error: {e}");
        }
    }
    for name in scene.part_names() {
        let mut mesh = format!("{:?}", scene.get_part(&name).expect("listed part"));
        if !proofs {
            // The cache can know that a mesh passed a check which would otherwise come later.
            let end = mesh.rfind(", si_cert").expect("the last fields");
            mesh.truncate(end);
        }
        let consumed = scene.is_consumed_operand(&name);
        let _ = writeln!(out, "{name} consumed={consumed} {mesh}");
    }
    let _ = writeln!(
        out,
        "last={:?} scalars={:?} revision={} ops={} seams={:?}",
        scene.last_part_name(),
        scene.scalars(),
        scene.revision(),
        scene.op_counter(),
        scene.subsurf_seam_warnings,
    );
    out
}

/// Evaluate `scripts` one after the other in one scene, with threads and without.
fn assert_same(scripts: &[&str], strict: bool) {
    let mut parallel = Scene::new();
    parallel.strict_manifold = strict;
    compare(&mut parallel, scripts);
}

/// Compare `parallel` with a scene like it that does not use threads.
fn compare(parallel: &mut Scene, scripts: &[&str]) {
    let mut sequential = Scene::new();
    sequential.strict_manifold = parallel.strict_manifold;
    // Scenes with in-memory assets do not branch.
    sequential.insert_asset("unused.txt", vec![0]);
    let proofs = !parallel.has_op_cache();
    for src in scripts {
        let got = outcome(parallel, src, proofs);
        let want = outcome(&mut sequential, src, proofs);
        if got != want {
            let at = got.bytes().zip(want.bytes()).take_while(|(a, b)| a == b).count();
            let near = |s: &str| {
                let from = at.saturating_sub(120);
                String::from_utf8_lossy(&s.as_bytes()[from..s.len().min(at + 200)]).into_owned()
            };
            panic!(
                "different result for:\n{src}\nparallel: ...{}\nsequential: ...{}",
                near(&got),
                near(&want)
            );
        }
    }
}

#[test]
fn independent_parts_match_a_sequential_run() {
    assert_same(
        &[
            "w = 10\n\
             a = box(w,4,2) | cut(cyl(1,9))\n\
             b = box(3,3,3,at=(20,0,0)) | cut(cyl(1,9,at=(20,0,0))) | mat(\"red\",color=(1,0,0))\n\
             c = a | add(b | move(-16,0,0))\n\
             _d = sphere(2) | cut(box(9,9,2))\n\
             e = [_d | move(9*i,30,0) for i in range(3)]\n\
             f = union(e)\n\
             g = b | bevel(\"all\", 0.1)",
            // Reads parts of the previous run, and replaces some.
            "a = a | cut(box(1,9,9))\n\
             b = b | cut(box(9,1,9,at=(20,0,0)))\n\
             a = a | mirror(\"x\")\n\
             w = b | shell(0.2)\n\
             b = 7\n\
             h = box(b,1,1) | cut(cyl(0.2,9))",
        ],
        false,
    );
}

#[test]
fn macros_and_stored_functions_see_the_right_values() {
    assert_same(
        &["r = 1\n\
           def peg(x) = cyl(r, 5, at=(x,0,0)) | cut(cyl(r/2, 9, at=(x,0,0)))\n\
           f = (p) -> (p[0], p[1], p[2] + r)\n\
           a = peg(0)\n\
           r = 2\n\
           b = peg(10)\n\
           c = box(2,2,2) | cut(cyl(0.3,9)) | deform(fn=f)\n\
           r = 3\n\
           d = box(2,2,2) | cut(cyl(0.3,9)) | deform(fn=f)"],
        false,
    );
}

#[test]
fn booleans_that_run_past_the_operation_counter_match() {
    let holes = "at=[(3*i-13,3*j-13,0) for i in range(10) for j in range(10)]";
    assert_same(
        &[
            &format!(
                "a = box(30,30,1) | cut(cyl(0.5,9,segs=8),{holes})\n\
                 b = box(30,30,1,at=(40,0,0)) | cut(cyl(0.5,99,axis=x))\n\
                 k = sum([1 for i in range(9)])\n\
                 c = a | add(b | move(-10,0,0)) | add(box(k,9,3))\n\
                 b = b | cut(cyl(2,9,at=(40,0,0)))\n\
                 _l = [a, b, c]\n\
                 d = _l[0] | add(_l[1] | move(-12,0,0))\n\
                 a = a | cut(box(5,5,5))"
            ),
            "e = a | add(box(9,9,9))\nf = d | cut(a)\ng = c | cut(box(3,3,9))\nh = e | add(f)",
        ],
        false,
    );
}

#[test]
fn errors_and_warnings_are_the_sequential_ones() {
    let good = "a = box(4,4,4) | cut(cyl(1,9))\nb = sphere(3) | cut(box(9,9,1))\n";
    for bad in [
        "c = box(1,1,1) | cut(missing)\nd = box(1,1,1) | cut(cyl(0.1,3))",
        "a = a | cut(b)\na = a | cut(box(1,1,99))\nc = b | bevel(\"all\", -1)\nd = a | cut(b)",
        "c = [a, b]\na = [b | cut(a), a]\nd = a[0] | cut(cyl(0.1,9))",
        "c = top\nd = a | cut(cyl(0.1,9))\ne = b | cut(cyl(0.1,9))",
        "c = a | cut(cyl(2000,9))\nd = b | cut(cyl(0.1,9)) | mat(\"m\")\ne = a | cut(cyl(0.1,9)) | mat(\"m\",metallic=2)",
        "pi = a | cut(b)\nc = b | cut(a)",
    ] {
        for strict in [false, true] {
            assert_same(&[&format!("{good}{bad}"), "z = a | add(b)"], strict);
        }
    }
}

#[test]
fn statement_limit_is_unchanged() {
    let src = "a = box(4,4,4) | cut(cyl(1,9))\nb = box(4,4,4) | cut(cyl(1,9))\n".repeat(3);
    for limit in 4..8 {
        let mut parallel = Scene::new();
        parallel.max_statements = limit;
        let mut sequential = parallel.clone();
        sequential.insert_asset("unused.txt", vec![0]);
        assert_eq!(
            outcome(&mut parallel, &src, true),
            outcome(&mut sequential, &src, true)
        );
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.below(items.len() as u64) as usize]
    }
}

const PARTS: &[&str] = &["a", "b", "c", "d", "_t", "_u"];

fn random_mesh(rng: &mut Rng, depth: u32) -> String {
    let at = format!("at=({},{},{})", rng.below(9), rng.below(9), rng.below(3));
    let mut out = match rng.below(7) {
        0 => format!("box({},n,2,{at})", rng.below(4) + 1),
        1 => format!("cyl({},3,segs=8,{at})", rng.below(3) + 1),
        2 => format!("sphere(n,segs=8,{at})"),
        3 => format!("m({})", rng.below(5)),
        _ => rng.pick(PARTS).to_string(),
    };
    for _ in 0..rng.below(3) {
        let other = if depth == 0 {
            rng.pick(PARTS).to_string()
        } else {
            random_mesh(rng, depth - 1)
        };
        let step = match rng.below(12) {
            0 => format!("add({other})"),
            1 | 2 => format!("cut({other})"),
            3 => format!("intersect({other})"),
            4 => format!("move({},0,0)", rng.below(5)),
            5 => "mirror(\"x\")".to_string(),
            6 => format!("mat(\"{}\")", rng.pick(&["red", "blue"])),
            7 => "mat(\"red\",color=(1,0,n/9))".to_string(),
            // Booleans on several tools use more operation ids than they take.
            8 => format!(
                "cut(cyl(0.2,20,segs=6),at=[(i+{},{},0) for i in range({})])",
                rng.below(4),
                rng.below(5),
                rng.below(24) + 2
            ),
            9 => format!("add([{other}, {}])", rng.pick(PARTS)),
            10 => format!("map_surface({other})"),
            _ => "decimate(0.8)".to_string(),
        };
        let _ = write!(out, " | {step}");
    }
    out
}

fn random_script(rng: &mut Rng, first: bool) -> String {
    let mut src = "def m(k) = box(n,2,2,at=(k,0,0)) | cut(cyl(0.5,9,segs=6,at=(k,0,0)))\n".to_string();
    if first {
        src.push_str("n = 2\n");
        for (i, p) in PARTS.iter().enumerate() {
            let _ = writeln!(src, "{p} = box(3,3,3,at=({},0,0))", 2 * i);
        }
    } else {
        // These do not outlive a script.
        src.push_str("_t = a | move(1,1,0)\n_u = b | cut(c)\n");
    }
    for _ in 0..rng.below(12) + 2 {
        let _ = match rng.below(12) {
            0 => writeln!(src, "n = {}", rng.below(4) + 1),
            1 => writeln!(src, "l = [{}, {}]", random_mesh(rng, 1), rng.pick(PARTS)),
            2 => writeln!(src, "{} = union([x | move(k,0,0) for (x,k) in [({},1),(a,2)] if 0 < k <= {}])", rng.pick(PARTS), rng.pick(PARTS), rng.below(3)),
            3 => writeln!(src, "s = volume({}) if n > 2 else size_x({})", rng.pick(PARTS), rng.pick(PARTS)),
            4 if rng.below(3) == 0 => writeln!(src, "assert volume(a) > {}", rng.below(3)),
            _ => writeln!(src, "{} = {}", rng.pick(PARTS), random_mesh(rng, 1)),
        };
    }
    src
}

#[test]
fn random_scripts_match_a_sequential_run() {
    let runs = std::env::var("SCULTA_BRANCH_FUZZ")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let seed = std::env::var("SCULTA_BRANCH_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let mut rng = Rng(seed);
    for i in 0..runs {
        let first = random_script(&mut rng, true);
        let second = random_script(&mut rng, false);
        let mut parallel = Scene::new();
        parallel.strict_manifold = i % 2 == 0;
        if i % 3 == 0 {
            // Repeating the second script finds its operations in the cache.
            parallel.enable_op_cache(64 << 20);
            compare(&mut parallel, &[&first, &second, &second]);
        } else {
            compare(&mut parallel, &[&first, &second]);
        }
    }
}
