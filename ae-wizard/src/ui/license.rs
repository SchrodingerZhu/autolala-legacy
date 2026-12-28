//! Entry, request and removal of a Symbolica license. A license is optional.

use std::sync::mpsc::{self, Receiver};
use std::thread;

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

use super::app::{App, Screen};
use super::widgets::{Hint, Hits, cut, hint, list, paragraph};
use crate::db::StateDb;
use crate::license::{
    LicenseRequest, LicenseRequestKind, apply_license_key, clear_license_key,
    submit_license_request, validate_request,
};
use crate::types::{EnvInfo, ParallelConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    EnterKey,
    Request(LicenseRequestKind),
    Remove,
}

impl Action {
    const fn label(self) -> &'static str {
        match self {
            Self::EnterKey => "Enter a license key",
            Self::Request(LicenseRequestKind::Hobbyist) => {
                "Request a free key for non-commercial use"
            }
            Self::Request(LicenseRequestKind::Trial) => "Request a free key for 30 days",
            Self::Request(LicenseRequestKind::Resend) => "Send my existing key again by email",
            Self::Remove => "Remove the saved key",
        }
    }

    const fn fields(self) -> &'static [&'static str] {
        match self {
            Self::EnterKey => &["License key"],
            Self::Request(LicenseRequestKind::Hobbyist) => &["Name", "Email"],
            Self::Request(LicenseRequestKind::Trial) => &["Name", "Email", "Organization"],
            Self::Request(LicenseRequestKind::Resend) => &["Email"],
            Self::Remove => &[],
        }
    }

    const fn note(self) -> &'static str {
        match self {
            Self::Request(_) => {
                "\"Send\" sends these data to symbolica.io. The key comes by email. Then select \"Enter a license key\"."
            }
            _ => "The program saves the key in the state file of the work directory.",
        }
    }
}

struct Form {
    action: Action,
    values: Vec<String>,
}

/// Settings after a change, or only a text, with the text for the user.
type Outcome = Result<(Option<Box<(EnvInfo, ParallelConfig)>>, String), String>;

pub struct License {
    /// Screen that Esc goes back to.
    from: Screen,
    row: usize,
    form: Option<Form>,
    job: Option<Receiver<Outcome>>,
    notice: String,
}

impl Default for License {
    fn default() -> Self {
        Self { from: Screen::Home, row: 0, form: None, job: None, notice: String::new() }
    }
}

impl License {
    pub fn reset(&mut self) {
        self.row = 0;
        self.form = None;
        self.notice.clear();
    }

    pub fn focus(&mut self) -> &mut usize {
        &mut self.row
    }

    pub fn is_typing(&self) -> bool {
        self.form.is_some() && self.job.is_none()
    }
}

fn actions(app: &App) -> Vec<Action> {
    let mut actions = vec![
        Action::EnterKey,
        Action::Request(LicenseRequestKind::Hobbyist),
        Action::Request(LicenseRequestKind::Trial),
        Action::Request(LicenseRequestKind::Resend),
    ];
    if app.env.symbolica_licensed {
        actions.push(Action::Remove);
    }
    actions
}

pub fn open(app: &mut App) {
    if app.run.is_some() || app.demo.is_running() {
        app.say("A derivation can be active. It must end before you can change the license.");
        return;
    }
    app.license.reset();
    app.license.from = app.screen;
    app.open(Screen::License);
}

/// Return whether the screen used the key.
pub fn on_key(app: &mut App, code: KeyCode) -> bool {
    let choices = actions(app);
    let license = &mut app.license;
    if license.job.is_some() {
        license.notice = "Wait for the answer.".to_string();
        return true;
    }
    let rows = license.form.as_ref().map_or(choices.len(), |f| f.values.len() + 1);
    match code {
        KeyCode::Up | KeyCode::BackTab => license.row = license.row.saturating_sub(1),
        KeyCode::Down | KeyCode::Tab => license.row = (license.row + 1).min(rows - 1),
        KeyCode::Esc if license.form.is_some() => license.reset(),
        KeyCode::Esc => {
            let from = license.from;
            app.open(from);
        }
        KeyCode::Enter => match &license.form {
            Some(form) if license.row < form.values.len() => license.row += 1,
            Some(_) => submit(app),
            None => match choices[license.row] {
                Action::Remove => work(app, |env, cfg, db| {
                    clear_license_key(env, cfg, db)?;
                    Ok(if env.symbolica_licensed {
                        "The saved key is removed. The variable SYMBOLICA_LICENSE still contains a key."
                    } else {
                        "The saved key is removed. One derivation runs at a time."
                    }
                    .to_string())
                }),
                action => {
                    let values = vec![String::new(); action.fields().len()];
                    license.reset();
                    license.form = Some(Form { action, values });
                }
            },
        },
        KeyCode::Char(_) | KeyCode::Backspace => {
            let Some(form) = &mut license.form else { return false };
            if let Some(value) = form.values.get_mut(license.row) {
                match code {
                    KeyCode::Char(c) => value.push(c),
                    _ => drop(value.pop()),
                }
            }
        }
        _ => {}
    }
    true
}

fn submit(app: &mut App) {
    let Some(form) = &app.license.form else { return };
    let value = |field: &str| {
        let i = form.action.fields().iter().position(|f| *f == field);
        i.map(|i| form.values[i].trim().to_string()).unwrap_or_default()
    };
    let Action::Request(kind) = form.action else {
        let key = value("License key");
        work(app, move |env, cfg, db| {
            let jobs = apply_license_key(&key, env, cfg, db)?;
            Ok(format!("The key is saved. Up to {jobs} derivations can run at the same time."))
        });
        return;
    };
    let request = LicenseRequest {
        kind,
        name: value("Name"),
        email: value("Email"),
        company: value("Organization"),
    };
    if let Err(reason) = validate_request(&request) {
        app.license.notice = reason;
        return;
    }
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || tx.send(submit_license_request(&request).map(|text| (None, text))));
    app.license.job = Some(rx);
}

/// Change the license in the background, because a check of the key can take some seconds.
fn work(
    app: &mut App,
    change: impl FnOnce(&mut EnvInfo, &mut ParallelConfig, &StateDb) -> anyhow::Result<String>
    + Send
    + 'static,
) {
    let (tx, rx) = mpsc::channel();
    let (mut env, mut cfg) = (app.env.clone(), app.saved_settings().clone());
    let db_path = app.db_path.clone();
    thread::spawn(move || {
        let outcome = StateDb::open(&db_path)
            .and_then(|db| change(&mut env, &mut cfg, &db))
            .map(|text| (Some(Box::new((env, cfg))), text))
            .map_err(|err| format!("{err:#}"));
        tx.send(outcome)
    });
    app.license.job = Some(rx);
}

pub fn update(app: &mut App) {
    let Some(outcome) = app.license.job.as_ref().and_then(|job| match job.try_recv() {
        Ok(outcome) => Some(outcome),
        Err(mpsc::TryRecvError::Empty) => None,
        Err(mpsc::TryRecvError::Disconnected) => {
            Some(Err("The request ended without an answer.".into()))
        }
    }) else {
        return;
    };
    app.license.job = None;
    match outcome {
        Ok((settings, text)) => {
            app.license.reset();
            app.license.notice = text;
            if let Some(settings) = settings {
                app.set_license(settings.0, settings.1);
            }
        }
        Err(reason) => app.license.notice = reason,
    }
}

pub fn draw(app: &mut App, frame: &mut Frame, area: Rect, hits: &mut Hits) -> Vec<Hint> {
    let width = usize::from(area.width);
    let license = &app.license;
    let (title, intro) = match &license.form {
        Some(form) => (form.action.label(), form.action.note()),
        None if app.env.symbolica_licensed => (
            "Symbolica license (optional)",
            "A license is active. Several derivations can run at the same time.",
        ),
        None => (
            "Symbolica license (optional)",
            "You do not need a license to reproduce the results. A license only allows several derivations at the same time.",
        ),
    };
    let mut head = vec![Line::from(title), Line::default()];
    head.extend(paragraph(intro, width));
    head.push(Line::default());

    let rows: Vec<Line> = match &license.form {
        Some(form) => {
            let fields = form.action.fields().iter().zip(&form.values).enumerate();
            let button = if form.action == Action::EnterKey { "[ Save ]" } else { "[ Send ]" };
            fields
                .map(|(i, (name, value))| {
                    let value =
                        if form.action == Action::EnterKey { masked(value) } else { value.clone() };
                    let cursor = if i == license.row { "_" } else { "" };
                    Line::from(cut(&format!("{name:<14}{value}{cursor}"), width.saturating_sub(2)))
                })
                .chain([Line::from(button)])
                .collect()
        }
        None => actions(app).iter().map(|a| Line::from(a.label())).collect(),
    };
    let notice = if license.job.is_some() { "Please wait..." } else { &license.notice };
    let [head_area, rows_area, _, notice_area] = Layout::vertical([
        Constraint::Length(head.len() as u16),
        Constraint::Length(rows.len() as u16),
        Constraint::Length(1),
        Constraint::Fill(1),
    ])
    .areas(area);
    frame.render_widget(Paragraph::new(head), head_area);
    frame.render_widget(Paragraph::new(paragraph(notice, width)), notice_area);
    list(frame, rows_area, rows, Some(license.row), 0, hits);
    vec![
        hint("Esc", "Back", KeyCode::Esc),
        hint("Enter", "Select", KeyCode::Enter),
        hint("Up/Down", "Move", KeyCode::Down),
    ]
}

/// Only the end of a key is visible.
fn masked(key: &str) -> String {
    const VISIBLE: usize = 4;
    let hidden = key.chars().count().saturating_sub(VISIBLE);
    key.chars().enumerate().map(|(i, c)| if i < hidden { '*' } else { c }).collect()
}
