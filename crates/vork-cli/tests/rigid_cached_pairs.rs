mod support;

use vork_scene::libraries::{RIGID_RECIPE, compute_program, rigid_receipt};

fn run_stages(script: &str, stages: &[&str]) {
    // Supply the registered stage sources directly so each fixture can bind
    // synthetic snapshots without a rigid solver record replacing its buffers.
    let mut recipe: serde_json::Value = serde_json::from_str(RIGID_RECIPE).unwrap();
    for &stage in stages {
        let source = compute_program(&format!("sim/rigid_{stage}")).unwrap();
        recipe["programs"][stage]["source"] = source.into();
    }
    recipe["receipt"] = serde_json::json!({
        "words": rigid_receipt::WORK_WORDS, "merges": rigid_receipt::MERGES,
        "exhausted": rigid_receipt::EXHAUSTED_SWEEPS,
    });
    let work = tempfile::tempdir().unwrap();
    let recipe_path = work.path().join("recipe.json");
    serde_json::to_writer(std::fs::File::create(&recipe_path).unwrap(), &recipe).unwrap();
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(script);
    assert!(std::process::Command::new("python3")
        .arg(test)
        .arg(recipe_path)
        .env("VORK_BIN", support::binary())
        .status()
        .expect("run rigid stage check")
        .success());
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn rigid_stages_agree_on_cached_pairs_after_row_moves() {
    run_stages("rigid_cached_pairs.py", &["convex_axes", "advance_limit", "prepare_contacts", "wake_changes", "cache_contacts", "dense_colour"]);
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn exhaustion_counts_only_final_island_trajectories() {
    run_stages("rigid_clock_replay.py", &["clock"]);
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn multi_sweep_shutter_turns_land_on_committed_rotation() {
    run_stages("rigid_shutter_turn.py", &["advance_pose"]);
}

#[test]
fn contact_votes_do_not_overwrite_a_pending_broadcast() {
    // Check the two-subgroup schedule that lockstep execution hides. Between
    // group barriers, lane 32 can still be reading slot zero when lane zero
    // submits its next flag. Look for this alias in the registered shader,
    // including the joint path, without relying on a particular GPU scheduler.
    let source = compute_program("sim/rigid_solve_contacts_joints").unwrap();
    let compact: String = source.lines()
        .map(|line| line.split("//").next().unwrap())
        .flat_map(str::chars)
        .filter(|c| !c.is_whitespace())
        .collect();
    let mut conflicts = Vec::new();
    for declaration in compact.split("groupshareduint").skip(1) {
        let name = declaration.split(';').next().unwrap();
        let Some(array) = name.split_once('[').map(|(base, _)| base) else { continue };
        let read = format!("{array}[0]");
        let submit = format!("{array}[lane]=");
        for phase in compact.split("GroupMemoryBarrierWithGroupSync()") {
            if let Some((before, after)) = phase.split_once(&submit) {
                if before.contains(&read) {
                    conflicts.push(format!("{read} races with {submit}{}", after.split(';').next().unwrap()));
                }
            }
        }
    }
    assert!(conflicts.is_empty(), "{conflicts:?}");
}
