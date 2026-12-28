//! The screens in different states and sizes, without a terminal.

use std::fs;

use crossterm::event::{Event, KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use tempfile::TempDir;

use super::app::{App, Screen};
use super::{demo, home};
use crate::config::default_parallel_config;
use crate::datasets;
use crate::db::StateDb;
use crate::report::Report;
use crate::session::Scope;
use crate::types::{
    CheckpointRecord, CurvePoint, CurveSeries, DatasetId, DerivationStage, EnvInfo, GraphicsMode,
    RunMode, StageStatus,
};

const SIZES: [(u16, u16); 5] = [(60, 20), (80, 24), (120, 36), (200, 50), (40, 12)];

struct Fixture {
    app: App,
    work: TempDir,
}

fn fixture(pictures: GraphicsMode) -> Fixture {
    let work = TempDir::new().unwrap();
    let env = EnvInfo { work_dir: work.path().to_path_buf(), ..EnvInfo::for_tests() };
    let db_path = work.path().join("state.sqlite");
    let db = StateDb::open(&db_path).unwrap();
    let cfg = default_parallel_config(&env);
    let report = Report::build(&env);
    let mut app = App::new(env, cfg, db, db_path, None, pictures, Vec::new());
    app.report = Some(report);
    Fixture { app, work }
}

/// Mark the items of `dataset` as completed.
fn complete(db: &StateDb, dataset: DatasetId, mode: RunMode) {
    for stage in datasets::stages_for(dataset, mode) {
        for item in stage.items {
            db.mark_item_finished(&CheckpointRecord {
                dataset,
                mode,
                stage_id: stage.id.clone(),
                item_key: item,
                status: StageStatus::Completed,
                started_at: None,
                finished_at: None,
                wall_seconds: Some(1.0),
                exit_code: Some(0),
                output_path: None,
                sha256: None,
                error_msg: None,
            })
            .unwrap();
        }
    }
}

fn screen(app: &mut App, (width, height): (u16, u16)) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.draw(frame)).unwrap();
    let cells = terminal.backend().buffer().content();
    cells
        .chunks(width.into())
        .map(|row| row.iter().map(|c| c.symbol()).collect::<String>().trim_end().to_string() + "\n")
        .collect()
}

fn press(app: &mut App, keys: &[KeyCode]) {
    for key in keys {
        app.on_event(Event::Key((*key).into()));
    }
}

/// `text` without the line breaks that wrapping adds.
fn flat(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn the_first_screen_shows_the_time_and_starts_with_enter() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    for size in SIZES {
        let text = screen(&mut app, size);
        for part in
            ["[ Run everything ]", "first results in about", "all results in about", "q Quit"]
        {
            assert!(flat(&text).contains(part), "{part} at {size:?}\n{text}");
        }
    }
    let text = screen(&mut app, (80, 24));
    for item in &app.report.as_ref().unwrap().items {
        assert!(text.contains(item.name) && text.contains(item.title), "{}\n{text}", item.name);
    }
}

#[test]
fn the_first_screen_offers_a_license_if_there_is_none() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    const OFFER: &str = "With a free Symbolica license (optional): about";
    for size in [(60, 20), (80, 24), (120, 36), (200, 50)] {
        let text = flat(&screen(&mut app, size));
        assert!(text.contains(OFFER) && text.contains("Press l."), "{size:?}\n{text}");
    }
    assert!(screen(&mut app, (80, 24)).contains("l License"));
    press(&mut app, &[KeyCode::Char('l')]);
    assert_eq!(app.screen, Screen::License);
    assert!(screen(&mut app, (80, 24)).contains("Request a free key for non-commercial use"));
    press(&mut app, &[KeyCode::Esc]);
    assert_eq!(app.screen, Screen::Home);

    let env = EnvInfo { symbolica_licensed: true, ..app.env.clone() };
    app.set_license(env, app.saved_settings().clone());
    assert!(!flat(&screen(&mut app, (80, 24))).contains(OFFER));
    press(&mut app, &[KeyCode::Char('l')]);
    assert!(screen(&mut app, (80, 24)).contains("A license is active."));
}

#[test]
fn a_selected_row_shows_both_figures_and_then_the_numbers() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Ascii);
    for row in 1..=app.report.as_ref().unwrap().items.len() {
        press(&mut app, &[KeyCode::Down]);
        assert_eq!((app.screen, app.home.row), (Screen::Home, row));
        let item = app.selected_item().unwrap().clone();
        for size in [(80, 24), (120, 36), (200, 50)] {
            let text = screen(&mut app, size);
            if let Some(figure) = item.figures.first() {
                for part in [figure.origin.as_str(), "This run", "Automatic check: "] {
                    assert!(flat(&text).contains(part), "{part} at {size:?}\n{text}");
                }
                assert!(!text.contains("not readable"), "{size:?}\n{text}");
            }
        }
        press(&mut app, &vec![KeyCode::Right; item.figures.len()]);
        let numbers: String =
            screen(&mut app, (120, 36)).lines().map(|l| l.chars().skip(31).collect::<String>() + "\n").collect();
        assert!(flat(&numbers).contains(&flat(&item.explanation)), "{numbers}");
    }
}

#[test]
fn the_full_screen_moves_through_the_items() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    press(&mut app, &[KeyCode::Down, KeyCode::Enter, KeyCode::Up, KeyCode::Down]);
    assert_eq!((app.screen, app.home.row), (Screen::Detail, 2));
    let text = screen(&mut app, (120, 36));
    assert!(text.contains("Figure 7 in the paper") && !text.contains("Figure 12"), "{text}");
    press(&mut app, &[KeyCode::Esc]);
    assert_eq!((app.screen, app.home.row), (Screen::Home, 2));
}

#[test]
fn the_button_follows_the_saved_state() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    complete(&app.db, DatasetId::FaAccuracy, RunMode::Quick);
    app.refresh_estimate();
    assert!(screen(&mut app, (80, 24)).contains("[ Continue ]"));
    home::show_results(&mut app);
    assert_eq!(app.home.row, 0);

    app.set_scope(Scope::Quick);
    for dataset in DatasetId::ALL {
        complete(&app.db, dataset, RunMode::Quick);
    }
    app.refresh_estimate();
    assert!(screen(&mut app, (80, 24)).contains("[ Run again ]"));
    // The results stay unless the user confirms.
    press(&mut app, &[KeyCode::Enter]);
    assert!(screen(&mut app, (80, 24)).contains("[ Delete and run again ]"));
    press(&mut app, &[KeyCode::Enter]);
    assert!(app.run.is_none());
    assert!(screen(&mut app, (80, 24)).contains("[ Run again ]"));
    // Complete results open with the first figure.
    home::show_results(&mut app);
    assert_eq!(app.home.row, 1);
}

#[test]
fn an_active_run_ends_only_after_a_question() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    // The tools do not exist in the test environment, so each item fails at once.
    app.set_scope(Scope::Quick);
    press(&mut app, &[KeyCode::Enter]);
    assert!(app.run.is_some());
    press(&mut app, &[KeyCode::Enter, KeyCode::Enter]);
    assert!(app.run.as_ref().is_some_and(|r| !r.stopping), "Enter keeps the run");
    press(&mut app, &[KeyCode::Char('q'), KeyCode::Esc]);
    assert!(!app.quit);
    press(&mut app, &[KeyCode::Char('d'), KeyCode::Enter]);
    assert!(!app.demo.is_running());
    assert!(screen(&mut app, (80, 24)).contains("only one derivation can run"));
    press(&mut app, &[KeyCode::Char('q'), KeyCode::Char('y')]);
    assert!(app.quit);
    app.shutdown();
}

#[test]
fn failures_stay_visible_after_the_run() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    app.failures = vec!["derive gemm: no license. ".repeat(100), "older".to_string()];
    for size in SIZES {
        let text = screen(&mut app, size);
        assert!(text.contains("2 items FAILED. Last: derive"), "{size:?}\n{text}");
    }
    assert!(flat(&screen(&mut app, (120, 36))).contains("FAILED: older"));
}

#[test]
fn deleting_a_dataset_removes_its_state_and_files() {
    let Fixture { mut app, work } = fixture(GraphicsMode::Auto);
    complete(&app.db, DatasetId::Cost, RunMode::Quick);
    let output = |dataset: &str| work.path().join("quick").join(dataset).join("output.csv");
    for dataset in ["cost", "associativity"] {
        fs::create_dir_all(output(dataset).parent().unwrap()).unwrap();
        fs::write(output(dataset), "x").unwrap();
    }
    app.refresh_estimate();
    app.open(Screen::Options);
    app.options.row = 3;
    assert!(screen(&mut app, (80, 24)).contains("quick check: done"));
    press(&mut app, &[KeyCode::Char('x'), KeyCode::Right, KeyCode::Enter]);
    assert!(!screen(&mut app, (80, 24)).contains("quick check: done"));
    assert!(!output("cost").exists() && output("associativity").exists());
}

#[test]
fn a_command_line_option_is_not_saved() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    app.cfg.sim_jobs = 3;
    app.open(Screen::Options);
    app.options.row = 9;
    press(&mut app, &[KeyCode::Right]);
    let saved = app.db.load_parallel_config().unwrap().unwrap();
    assert!(saved.keep_large_traces && app.cfg.keep_large_traces);
    assert_eq!((app.cfg.sim_jobs, saved.sim_jobs), (3, 32));
}

#[test]
fn a_click_selects_and_then_opens() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Auto);
    fn click(app: &mut App, label: &str) {
        let text = screen(app, (80, 24));
        let (row, line) = text.lines().enumerate().find(|(_, l)| l.contains(label)).unwrap();
        app.on_event(Event::Mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: line.find(label).unwrap() as u16,
            row: row as u16,
            modifiers: KeyModifiers::NONE,
        }));
    }
    click(&mut app, "NOT RUN     Table 4");
    assert_eq!((app.screen, app.selected_item().unwrap().name), (Screen::Home, "Table 4"));
    click(&mut app, "NOT RUN     Table 4");
    assert_eq!(app.screen, Screen::Detail);
    click(&mut app, "q Quit");
    assert!(app.quit);
}

#[test]
fn each_step_of_the_example_shows_its_explanation_table_and_curve() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Ascii);
    let points = [(1.0, 1.0), (32.0, 0.3), (512.0, 0.0)].map(|(x, y)| CurvePoint { x, y });
    let step = |i: usize| DerivationStage {
        step_number: i,
        title: format!("Title {i}"),
        summary: "The summary explains the step. ".repeat(8),
        detail_text: format!("s(x) = sum m(k)\n{}\nLAST LINE", "a and b <= 63 ".repeat(40)),
        table_headers: vec!["Interval".into(), "Count".into()],
        table_rows: (0..30).map(|r| vec![format!("interval {r}"), format!("{}", r * r)]).collect(),
        curve_series: vec![CurveSeries {
            name: "Prediction".into(),
            points: points.to_vec(),
            dashed: false,
        }],
        elapsed_ms: None,
    };
    app.demo = demo::example(vec![step(1), step(2)]);
    app.open(Screen::Demo);
    press(&mut app, &[KeyCode::Right]);
    for size in SIZES {
        press(&mut app, &[KeyCode::Home]);
        let mut pages = String::new();
        for _ in 0..40 {
            pages += &screen(&mut app, size);
            press(&mut app, &[KeyCode::PageDown]);
        }
        let lines = flat(&pages);
        for part in
            ["Step 2", "explains the step", "* Prediction", "Cache size", "841", "LAST LINE"]
        {
            assert!(lines.contains(part), "{part} at {size:?}\n{pages}");
        }
    }
}

#[test]
fn a_terminal_without_images_shows_charts_with_axes_and_all_panels() {
    for mode in [GraphicsMode::Halfblocks, GraphicsMode::Braille, GraphicsMode::Ascii] {
        let Fixture { mut app, .. } = fixture(mode);
        press(&mut app, &[KeyCode::Down, KeyCode::Enter]);
        for size in [(80, 24), (200, 50)] {
            press(&mut app, &[KeyCode::Home]);
            let mut pages = String::new();
            for _ in 0..16 {
                pages += &screen(&mut app, size);
                press(&mut app, &[KeyCode::PageDown]);
            }
            for part in ["Prediction", "Cachegrind", "x: cache size (KiB)", "100", "batch matmul", "trmm"] {
                assert!(pages.contains(part), "{part} in {mode} at {size:?}\n{pages}");
            }
            assert!(!pages.contains("Rough shape"), "{mode} at {size:?}\n{pages}");
        }
    }
}

#[test]
fn ascii_screens_contain_only_7_bit_characters() {
    let Fixture { mut app, .. } = fixture(GraphicsMode::Ascii);
    for (open, keys) in [
        (Screen::Home, &[KeyCode::Down][..]),
        (Screen::Detail, &[]),
        (Screen::Detail, &[KeyCode::Right]),
        (Screen::Options, &[KeyCode::Down, KeyCode::Down, KeyCode::Char('x')]),
        (Screen::License, &[]),
        (Screen::Demo, &[]),
        (Screen::Help, &[]),
    ] {
        app.home.row = 1;
        app.detail.reset();
        app.open(open);
        press(&mut app, keys);
        for size in SIZES {
            let text = screen(&mut app, size);
            assert!(text.is_ascii(), "{open:?} {keys:?} {size:?}\n{text}");
        }
        press(&mut app, &[KeyCode::Esc]);
    }
}
