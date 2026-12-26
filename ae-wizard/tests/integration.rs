use std::fs;
use std::path::PathBuf;

use chrono::Utc;
use image::{DynamicImage, Rgb, RgbImage};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use tempfile::tempdir;

use ae_wizard::config::{default_parallel_config, validate_and_clamp};
use ae_wizard::datasets::{
    build_overview, default_plots_for, load_reference_metrics, stages_for,
};
use ae_wizard::db::{StateDb, sha256_file};
use ae_wizard::demo::available_demo_kernels;
use ae_wizard::env::detect_environment;
use ae_wizard::graphics::{GraphicsEngine, render_image_to_ascii};
use ae_wizard::types::{
    CheckpointRecord, CurvePoint, CurveSeries, DatasetId, GraphicsMode, RunMode, StageStatus,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("ae-wizard crate should sit directly under repository root")
        .to_path_buf()
}

#[test]
fn sqlite_checkpoint_and_crash_recovery() {
    let tmp = tempdir().expect("create temp workspace");
    let db_path = tmp.path().join("state.sqlite");
    let db = StateDb::open(&db_path).expect("open SQLite checkpoint DB");

    let env = detect_environment(Some(repo_root()), Some(tmp.path().to_path_buf()));
    let cfg = default_parallel_config(&env);

    let run_id = db
        .start_run(DatasetId::FaAccuracy, RunMode::Quick, &env, &cfg)
        .expect("start run record");
    assert!(run_id > 0);

    // Prepare two real output files and compute their SHA-256 digests.
    let out_a = tmp.path().join("einsum_vector_outer_product.json");
    let out_b = tmp.path().join("polybench_gemm.json");
    fs::write(&out_a, b"{\"miss_ratio_curve\":{\"turning_points\":[1,8],\"miss_ratio\":[1.0,0.04]}}")
        .expect("write output file A");
    fs::write(&out_b, b"{\"miss_ratio_curve\":{\"turning_points\":[1,16],\"miss_ratio\":[1.0,0.03]}}")
        .expect("write output file B");

    let sha_a = sha256_file(&out_a).expect("hash output file A");
    let sha_b = sha256_file(&out_b).expect("hash output file B");
    assert_eq!(sha_a.len(), 64);
    assert_eq!(sha_b.len(), 64);
    assert_ne!(sha_a, sha_b);

    let stage_id = "predict";
    let item_a = "einsum/vector_outer_product";
    let item_b = "polybench/gemm";
    let item_crashed = "polybench/atax";

    // Checkpoint 2 completed items with real files + SHA-256.
    for (item_key, out_path, sha, wall) in [
        (item_a, &out_a, &sha_a, 0.12),
        (item_b, &out_b, &sha_b, 1.05),
    ] {
        db.mark_item_started(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_key)
            .expect("mark item started");
        let rec = CheckpointRecord {
            dataset: DatasetId::FaAccuracy,
            mode: RunMode::Quick,
            stage_id: stage_id.to_string(),
            item_key: item_key.to_string(),
            status: StageStatus::Completed,
            started_at: Some(Utc::now()),
            finished_at: Some(Utc::now()),
            wall_seconds: Some(wall),
            exit_code: Some(0),
            output_path: Some(out_path.to_string_lossy().into_owned()),
            sha256: Some(sha.clone()),
            error_msg: None,
        };
        db.mark_item_finished(&rec)
            .expect("mark item completed");
    }

    // Simulate a crashed in-flight item left in `running` state.
    db.mark_item_started(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_crashed)
        .expect("mark crashed item started");
    assert!(
        !db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_crashed)
            .expect("query crashed item completion before recovery")
    );

    // Recover interrupted items (crash recovery on restart).
    let recovered = db
        .recover_interrupted_items()
        .expect("recover interrupted items");
    assert_eq!(recovered, 1, "exactly one running item should be recovered");

    // Completed items remain cached and retain their SHA-256 digests.
    assert!(
        db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_a)
            .expect("item A should remain completed")
    );
    assert!(
        db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_b)
            .expect("item B should remain completed")
    );

    let records = db
        .load_stage_checkpoints(DatasetId::FaAccuracy, RunMode::Quick, stage_id)
        .expect("load stage checkpoints");
    assert_eq!(records.len(), 3);

    let rec_a = records
        .iter()
        .find(|r| r.item_key == item_a)
        .expect("checkpoint for item A");
    assert_eq!(rec_a.status, StageStatus::Completed);
    assert_eq!(rec_a.sha256.as_deref(), Some(sha_a.as_str()));

    let rec_crashed = records
        .iter()
        .find(|r| r.item_key == item_crashed)
        .expect("checkpoint for crashed item");
    assert_eq!(
        rec_crashed.status,
        StageStatus::Pending,
        "crashed running item must reset to pending"
    );
    assert!(
        !db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_crashed)
            .expect("recovered item must not report completed")
    );

    // Removing an item's output file invalidates its completion check.
    fs::remove_file(&out_a).expect("delete output file A");
    assert!(
        !db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_a)
            .expect("missing output file must invalidate completion")
    );
    assert!(
        db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, stage_id, item_b)
            .expect("item B with intact output file must remain completed")
    );
}

#[test]
fn environment_and_safe_parallelism_defaults() {
    let tmp = tempdir().expect("create temp work dir");
    let env = detect_environment(Some(repo_root()), Some(tmp.path().to_path_buf()));

    assert!(!env.arch.is_empty());
    assert!(env.logical_cores >= 1);
    assert!(env.physical_cores >= 1);
    assert_eq!(env.repo_root, repo_root());
    assert_eq!(env.work_dir, tmp.path());

    let default_cfg = default_parallel_config(&env);
    assert!(default_cfg.sim_jobs >= 1);
    assert!(default_cfg.analyzer_jobs >= 1);
    assert!(default_cfg.rayon_threads >= 1);
    assert!(
        !default_cfg.parallel_hw_threads.is_empty(),
        "parallel_hw_threads must be non-empty"
    );
    assert!(
        default_cfg.parallel_hw_threads.iter().all(|&t| t >= 1),
        "all parallel_hw_threads entries must be positive"
    );

    // Without SYMBOLICA_LICENSE, default analyzer_jobs must stay serialized at 1.
    let mut unlicensed_env = env.clone();
    unlicensed_env.symbolica_licensed = false;
    let mut unlicensed_cfg = default_parallel_config(&unlicensed_env);
    assert_eq!(
        unlicensed_cfg.analyzer_jobs, 1,
        "unlicensed Symbolica must default to analyzer_jobs == 1"
    );

    // Forcing analyzer_jobs = 4 without a license must trigger a clear warning.
    unlicensed_cfg.analyzer_jobs = 4;
    let warnings = validate_and_clamp(&mut unlicensed_cfg, &unlicensed_env);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("SYMBOLICA_LICENSE") || w.contains("analyzer_jobs")),
        "expected warning when forcing analyzer_jobs=4 without SYMBOLICA_LICENSE, got: {warnings:?}"
    );
}

#[test]
fn terminfo_and_graphics_dispatch() {
    let engine = GraphicsEngine::detect(GraphicsMode::Ascii, false);
    assert_eq!(
        engine.capabilities().active_mode,
        GraphicsMode::Ascii,
        "explicit GraphicsMode::Ascii must select ASCII backend"
    );

    // A square image with 2:1 (cols:rows) cell dimensions matches DEFAULT_FONT_SIZE (10x20)
    // aspect ratio exactly, yielding exact target dimensions with pure 7-bit ASCII output.
    let img = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 64, |x, y| {
        let v = ((x * 4 + y * 4) / 2).min(255) as u8;
        Rgb([v, v, v])
    }));
    let cols: u16 = 40;
    let rows: u16 = 20;
    let ascii_lines = render_image_to_ascii(&img, cols, rows, false);

    assert_eq!(
        ascii_lines.len(),
        usize::from(rows),
        "ASCII output row count must match requested rows"
    );
    for (row_idx, line) in ascii_lines.iter().enumerate() {
        assert_eq!(
            line.chars().count(),
            usize::from(cols),
            "ASCII output column count at row {row_idx} must match requested cols"
        );
        assert!(
            line.bytes().all(|b| b.is_ascii() && !b.is_ascii_control()),
            "row {row_idx} contains non-ASCII or control characters: {line:?}"
        );
    }

    // Render live miss-ratio curves into a headless Ratatui TestBackend without panicking.
    let series = vec![
        CurveSeries {
            name: "Predicted MRC".to_string(),
            points: vec![
                CurvePoint { x: 0.5, y: 45.0 },
                CurvePoint { x: 4.0, y: 12.5 },
                CurvePoint { x: 32.0, y: 3.2 },
                CurvePoint { x: 256.0, y: 0.4 },
            ],
            dashed: false,
        },
        CurveSeries {
            name: "Cachegrind".to_string(),
            points: vec![
                CurvePoint { x: 0.5, y: 44.8 },
                CurvePoint { x: 4.0, y: 12.6 },
                CurvePoint { x: 32.0, y: 3.2 },
                CurvePoint { x: 256.0, y: 0.4 },
            ],
            dashed: true,
        },
    ];

    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).expect("create ratatui TestBackend terminal");
    terminal
        .draw(|frame| {
            let area = frame.area();
            engine.render_curves(
                frame,
                area,
                "Fully Associative MRC",
                "Cache Size (KiB)",
                "Miss Ratio (%)",
                &series,
            );
        })
        .expect("render_curves should succeed without panicking");

    let buffer = terminal.backend().buffer();
    let rendered_text: String = buffer
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect();
    assert!(
        rendered_text.contains("Fully Associative MRC"),
        "rendered chart buffer should include the chart title"
    );
}

#[test]
fn dataset_catalog_and_reference_baselines() {
    let tmp = tempdir().expect("create temp work dir");
    let env = detect_environment(Some(repo_root()), Some(tmp.path().to_path_buf()));
    let db = StateDb::open_in_memory().expect("open in-memory StateDb");

    assert_eq!(DatasetId::ALL.len(), 5);

    for dataset in DatasetId::ALL {
        for mode in [RunMode::Quick, RunMode::Full] {
            let stages = stages_for(dataset, mode);
            assert!(
                !stages.is_empty(),
                "dataset `{dataset}` in `{mode}` mode must define at least one stage"
            );
            for stage in &stages {
                assert!(!stage.id.is_empty());
                assert!(!stage.label.is_empty());
                assert!(
                    !stage.items.is_empty(),
                    "stage `{}` of `{dataset}` ({mode}) must have non-empty items",
                    stage.id
                );
            }

            let plots = default_plots_for(dataset, mode, &env);
            assert!(
                !plots.is_empty(),
                "dataset `{dataset}` in `{mode}` mode must configure plotted figures"
            );
            for plot in &plots {
                assert_eq!(plot.dataset, dataset);
                assert!(!plot.id.is_empty());
                assert!(!plot.title.is_empty());
                assert!(!plot.caption.is_empty());
            }

            let overview = build_overview(dataset, mode, &env, &db)
                .unwrap_or_else(|e| panic!("build_overview failed for {dataset}/{mode}: {e:#}"));
            assert_eq!(overview.dataset, dataset);
            assert_eq!(overview.mode, mode);
            assert_eq!(overview.stages.len(), stages.len());
            assert_eq!(overview.plots.len(), plots.len());
            assert_eq!(overview.completed_items(), 0);
            assert!(overview.total_items() > 0);
        }

        let ref_metrics = load_reference_metrics(dataset, &env);
        assert!(
            !ref_metrics.is_empty(),
            "dataset `{dataset}` must load paper reference metrics from new-data/"
        );
        assert!(
            ref_metrics
                .iter()
                .all(|m| m.dataset == dataset && m.reference.is_some_and(f64::is_finite)),
            "all loaded reference metrics for `{dataset}` must have finite reference values"
        );
    }
}

#[test]
fn demo_kernels_exist_in_repo() {
    let root = repo_root();
    let kernels = available_demo_kernels();
    assert!(
        !kernels.is_empty(),
        "available_demo_kernels() must expose at least one built-in kernel"
    );

    for kernel in kernels {
        assert!(!kernel.id.is_empty());
        assert!(
            kernel.rel_path.ends_with(".mlir"),
            "demo kernel `{}` path `{}` should point to an .mlir file",
            kernel.id,
            kernel.rel_path
        );
        let abs_path = root.join(kernel.rel_path);
        assert!(
            abs_path.is_file(),
            "demo kernel `{}` missing at {}",
            kernel.id,
            abs_path.display()
        );
        let metadata = fs::metadata(&abs_path).expect("stat demo kernel .mlir file");
        assert!(
            metadata.len() > 0,
            "demo kernel `{}` at {} is empty",
            kernel.id,
            abs_path.display()
        );
    }
}
