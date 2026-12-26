use std::sync::mpsc::Receiver;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, List, ListItem, ListState, Paragraph, Wrap};

use crate::license::{
    LicenseRequest, LicenseRequestKind, apply_license_key, clear_license_key,
    submit_license_request, validate_request,
};
use crate::types::{DatasetId, GraphicsMode, LogLevel, RunMode};
use crate::ui::app::{ASSOC_CHOICES, App, BLOCK_SIZE_CHOICES, Tab, format_graphics_label};

/// Interactive mouse-clickable region registered during each render frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitTarget {
    Tab(Tab),
    OpenMainMenu,
    OpenRunModeMenu,
    OpenSymbolicaMenu,
    OpenRendererMenu,
    StopActiveRun,
    SelectDataset(usize),
    DashboardButton(usize),
    SelectMetricRow(usize),
    SelectPlot(usize),
    PlotButton(usize),
    RunDatasetNow,
    DemoMenuItem(usize),
    DemoStep(usize),
    EnvItem(usize),
    EnvDelta(usize, isize),
    ModalBackdrop,
    ModalItem(usize),
    FormField(usize),
    FormSubmit,
    FormBack,
}

/// Mouse-wheel scrollable pane region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrollZone {
    DashboardLog,
    MetricsTable,
    MetricsDetail,
    PlotsList,
    DemoDetail,
    EnvDetails,
}

/// Background worker handle for non-blocking `symbolica::LicenseManager` API requests.
pub struct LicenseJob {
    pub kind: LicenseRequestKind,
    pub email: String,
    pub rx: Receiver<Result<String, String>>,
}

/// Interactive Rust-API-backed Symbolica license setup flow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolicaMenu {
    Choices {
        selected: usize,
        notice: Option<(bool, String)>,
    },
    Form {
        kind: LicenseRequestKind,
        focus: usize,
        name: String,
        email: String,
        company: String,
        error: Option<String>,
    },
    Pending {
        kind: LicenseRequestKind,
        email: String,
    },
    EnterKey {
        key: String,
        focus: usize,
        notice: Option<String>,
        error: Option<String>,
    },
}

/// Unified navigable popup menu system across the entire AE wizard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveMenu {
    Main { selected: usize },
    RunMode { selected: usize },
    Renderer { selected: usize },
    DatasetPicker { selected: usize },
    DemoAssoc { selected: usize },
    DemoBlock { selected: usize },
    ConfirmReset { dataset: DatasetId, selected: usize },
    ConfirmQuit { selected: usize },
    Symbolica(SymbolicaMenu),
}

pub const RENDERER_MENU_MODES: [GraphicsMode; 7] = [
    GraphicsMode::Auto,
    GraphicsMode::Kitty,
    GraphicsMode::Sixel,
    GraphicsMode::Iterm2,
    GraphicsMode::Halfblocks,
    GraphicsMode::Braille,
    GraphicsMode::Ascii,
];

/// Compute a centered popup rectangle clamped safely inside `area` (never overflows `80x24`).
pub fn fit_popup(area: Rect, desired_w: u16, desired_h: u16) -> Rect {
    let w = desired_w.min(area.width.saturating_sub(4)).max(24.min(area.width));
    let h = desired_h.min(area.height.saturating_sub(2)).max(8.min(area.height));
    let x = area.x + area.width.saturating_sub(w) / 2;
    let y = area.y + area.height.saturating_sub(h) / 2;
    Rect { x, y, width: w, height: h }
}

impl App {
    pub fn open_main_menu(&mut self) {
        self.active_menu = Some(ActiveMenu::Main { selected: 0 });
    }

    pub fn open_symbolica_menu(&mut self) {
        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
            selected: 0,
            notice: None,
        }));
    }

    pub fn open_renderer_menu(&mut self) {
        let current = self.graphics.capabilities().active_mode;
        let idx = RENDERER_MENU_MODES
            .iter()
            .position(|&m| m == current)
            .unwrap_or(0);
        self.active_menu = Some(ActiveMenu::Renderer { selected: idx });
    }

    pub fn open_run_mode_menu(&mut self) {
        let idx = match self.parallel_cfg.run_mode {
            RunMode::Quick => 0,
            RunMode::Full => 1,
        };
        self.active_menu = Some(ActiveMenu::RunMode { selected: idx });
    }

    pub fn open_dataset_picker_menu(&mut self) {
        self.active_menu = Some(ActiveMenu::DatasetPicker {
            selected: self.selected_dataset_idx,
        });
    }

    pub fn open_confirm_reset(&mut self) {
        if self.active_run.is_some() {
            self.set_toast("Cancel the active run before resetting checkpoints.");
            return;
        }
        self.active_menu = Some(ActiveMenu::ConfirmReset {
            dataset: self.selected_dataset(),
            selected: 1, // Safe default: Cancel
        });
    }

    pub fn request_quit(&mut self) {
        if self.active_run.is_some() {
            self.active_menu = Some(ActiveMenu::ConfirmQuit { selected: 1 });
        } else {
            self.should_quit = true;
        }
    }

    pub fn main_menu_entries(&self) -> Vec<(&'static str, String)> {
        let ds = self.selected_dataset();
        let run_entry = if let Some(run) = &self.active_run {
            ("cancel", format!("Stop active run ({})", run.dataset.short_name()))
        } else {
            ("run", format!("Run / Resume dataset: {}", ds.short_name()))
        };
        let mode_label = match self.parallel_cfg.run_mode {
            RunMode::Quick => "Quick (Kick-the-Tires)",
            RunMode::Full => "Full (Complete Paper)",
        };
        let sym_label = if self.env_info.symbolica_licensed {
            format!("Symbolica License (Active, {} jobs)...", self.parallel_cfg.analyzer_jobs)
        } else {
            "Symbolica License Setup (Request Key via API)...".to_string()
        };
        let gfx_label = format!(
            "Graphics Renderer ({})...",
            format_graphics_label(self.graphics.capabilities().active_mode)
        );
        vec![
            run_entry,
            ("mode", format!("Switch Run Mode ({mode_label})...")),
            ("symbolica", sym_label),
            ("renderer", gfx_label),
            ("reset", format!("Reset Checkpoints: {}", ds.short_name())),
            ("tab_wizard", "Go to: Wizard Dashboard".to_string()),
            ("tab_metrics", "Go to: Metrics & Statistical Validation".to_string()),
            ("tab_plots", "Go to: Plots Viewer".to_string()),
            ("tab_demo", "Go to: Symbolic Derivation Demo".to_string()),
            ("tab_env", "Go to: Environment & Parallelism".to_string()),
            ("quit", "Quit AutoLALA AE".to_string()),
        ]
    }

    fn symbolica_choice_entries(&self) -> Vec<(&'static str, String)> {
        let mut items = vec![
            (
                "hobbyist",
                "Request Free Hobbyist Key (non-commercial)   [Symbolica API]".to_string(),
            ),
            (
                "trial",
                "Request Free 30-Day Trial Key                [Symbolica API]".to_string(),
            ),
            (
                "resend",
                "Resend Existing Key to My Email              [Symbolica API]".to_string(),
            ),
            ("enter_key", "Apply an Existing License Key".to_string()),
            (
                "offline",
                "Continue Offline (safe default: analyzer_jobs = 1)".to_string(),
            ),
        ];
        if self.env_info.symbolica_licensed {
            items.push((
                "clear",
                "Clear Saved License Key (restore offline mode)".to_string(),
            ));
        }
        items
    }

    pub fn handle_menu_key(&mut self, key: KeyEvent) {
        let Some(menu) = self.active_menu.clone() else {
            return;
        };

        match menu {
            ActiveMenu::Main { selected } => {
                let len = self.main_menu_entries().len();
                match key.code {
                    KeyCode::Esc | KeyCode::Char(' ') => self.active_menu = None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::Main {
                            selected: selected.checked_sub(1).unwrap_or(len.saturating_sub(1)),
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::Main {
                            selected: (selected + 1) % len.max(1),
                        });
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            ActiveMenu::RunMode { selected } => match key.code {
                KeyCode::Esc => self.active_menu = None,
                KeyCode::Up | KeyCode::Down | KeyCode::Char('k') | KeyCode::Char('j') => {
                    self.active_menu = Some(ActiveMenu::RunMode {
                        selected: 1 - selected.min(1),
                    });
                }
                KeyCode::Enter => self.activate_modal_item(selected),
                _ => {}
            },
            ActiveMenu::Renderer { selected } => {
                let len = RENDERER_MENU_MODES.len();
                match key.code {
                    KeyCode::Esc => self.active_menu = None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::Renderer {
                            selected: selected.checked_sub(1).unwrap_or(len - 1),
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::Renderer {
                            selected: (selected + 1) % len,
                        });
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            ActiveMenu::DatasetPicker { selected } => {
                let len = DatasetId::ALL.len();
                match key.code {
                    KeyCode::Esc => self.active_menu = None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::DatasetPicker {
                            selected: selected.checked_sub(1).unwrap_or(len - 1),
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::DatasetPicker {
                            selected: (selected + 1) % len,
                        });
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            ActiveMenu::DemoAssoc { selected } => {
                let len = ASSOC_CHOICES.len();
                match key.code {
                    KeyCode::Esc => self.active_menu = None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::DemoAssoc {
                            selected: selected.checked_sub(1).unwrap_or(len - 1),
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::DemoAssoc {
                            selected: (selected + 1) % len,
                        });
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            ActiveMenu::DemoBlock { selected } => {
                let len = BLOCK_SIZE_CHOICES.len();
                match key.code {
                    KeyCode::Esc => self.active_menu = None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::DemoBlock {
                            selected: selected.checked_sub(1).unwrap_or(len - 1),
                        });
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::DemoBlock {
                            selected: (selected + 1) % len,
                        });
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            ActiveMenu::ConfirmReset { dataset, selected } => match key.code {
                KeyCode::Esc => self.active_menu = None,
                KeyCode::Up
                | KeyCode::Down
                | KeyCode::Left
                | KeyCode::Right
                | KeyCode::Char('j')
                | KeyCode::Char('k') => {
                    self.active_menu = Some(ActiveMenu::ConfirmReset {
                        dataset,
                        selected: 1 - selected.min(1),
                    });
                }
                KeyCode::Enter => self.activate_modal_item(selected),
                _ => {}
            },
            ActiveMenu::ConfirmQuit { selected } => match key.code {
                KeyCode::Esc => self.active_menu = None,
                KeyCode::Up
                | KeyCode::Down
                | KeyCode::Left
                | KeyCode::Right
                | KeyCode::Char('j')
                | KeyCode::Char('k') => {
                    self.active_menu = Some(ActiveMenu::ConfirmQuit {
                        selected: 1 - selected.min(1),
                    });
                }
                KeyCode::Enter => self.activate_modal_item(selected),
                _ => {}
            },
            ActiveMenu::Symbolica(sym) => self.handle_symbolica_key(sym, key),
        }
    }

    fn handle_symbolica_key(&mut self, sym: SymbolicaMenu, key: KeyEvent) {
        match sym {
            SymbolicaMenu::Choices { selected, notice } => {
                let len = self.symbolica_choice_entries().len();
                match key.code {
                    KeyCode::Esc => {
                        let _ = self.db.save_setting("symbolica_prompt_seen", "1");
                        self.active_menu = None;
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                            selected: selected.checked_sub(1).unwrap_or(len - 1),
                            notice,
                        }));
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                            selected: (selected + 1) % len,
                            notice,
                        }));
                    }
                    KeyCode::Enter => self.activate_modal_item(selected),
                    _ => {}
                }
            }
            SymbolicaMenu::Pending { .. } => {
                if key.code == KeyCode::Esc {
                    // Detach pending job cleanly and return to menu.
                    self.license_job = None;
                    self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                        selected: 0,
                        notice: Some((false, "Canceled Symbolica API request.".to_string())),
                    }));
                }
            }
            SymbolicaMenu::Form {
                kind,
                mut focus,
                mut name,
                mut email,
                mut company,
                mut error,
            } => {
                let num_fields = form_field_count(kind);
                let submit_idx = num_fields;
                let back_idx = num_fields + 1;
                let total_stops = num_fields + 2;

                match key.code {
                    KeyCode::Esc => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                            selected: 0,
                            notice: None,
                        }));
                        return;
                    }
                    KeyCode::Tab | KeyCode::Down => {
                        focus = (focus + 1) % total_stops;
                    }
                    KeyCode::BackTab | KeyCode::Up => {
                        focus = focus.checked_sub(1).unwrap_or(total_stops - 1);
                    }
                    KeyCode::Left if focus == back_idx => {
                        focus = submit_idx;
                    }
                    KeyCode::Right if focus == submit_idx => {
                        focus = back_idx;
                    }
                    KeyCode::Enter => {
                        if focus == back_idx {
                            self.active_menu =
                                Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                                    selected: 0,
                                    notice: None,
                                }));
                            return;
                        }
                        if focus < num_fields.saturating_sub(1) {
                            focus += 1;
                        } else {
                            self.submit_symbolica_form(kind, name, email, company);
                            return;
                        }
                    }
                    KeyCode::Backspace => {
                        error = None;
                        if let Some(buf) = form_field_mut(kind, focus, &mut name, &mut email, &mut company) {
                            buf.pop();
                        }
                    }
                    KeyCode::Char(c)
                        if !key.modifiers.contains(KeyModifiers::CONTROL)
                            && !key.modifiers.contains(KeyModifiers::ALT) =>
                    {
                        error = None;
                        if let Some(buf) = form_field_mut(kind, focus, &mut name, &mut email, &mut company) {
                            buf.push(c);
                        }
                    }
                    _ => {}
                }

                self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
                    kind,
                    focus,
                    name,
                    email,
                    company,
                    error,
                }));
            }
            SymbolicaMenu::EnterKey {
                key: mut key_buf,
                mut focus,
                notice,
                mut error,
            } => {
                // Stops: 0 = key input, 1 = Apply button, 2 = Back button
                match key.code {
                    KeyCode::Esc => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                            selected: 0,
                            notice: None,
                        }));
                        return;
                    }
                    KeyCode::Tab | KeyCode::Down => {
                        focus = (focus + 1) % 3;
                    }
                    KeyCode::BackTab | KeyCode::Up => {
                        focus = focus.checked_sub(1).unwrap_or(2);
                    }
                    KeyCode::Left if focus == 2 => focus = 1,
                    KeyCode::Right if focus == 1 => focus = 2,
                    KeyCode::Enter => {
                        if focus == 2 {
                            self.active_menu =
                                Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                                    selected: 0,
                                    notice: None,
                                }));
                            return;
                        }
                        self.apply_symbolica_key_from_menu(key_buf, notice);
                        return;
                    }
                    KeyCode::Backspace => {
                        error = None;
                        if focus == 0 {
                            key_buf.pop();
                        }
                    }
                    KeyCode::Char(c)
                        if !key.modifiers.contains(KeyModifiers::CONTROL)
                            && !key.modifiers.contains(KeyModifiers::ALT) =>
                    {
                        error = None;
                        if focus == 0 {
                            key_buf.push(c);
                        }
                    }
                    _ => {}
                }

                self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
                    key: key_buf,
                    focus,
                    notice,
                    error,
                }));
            }
        }
    }

    pub fn activate_modal_item(&mut self, idx: usize) {
        let Some(menu) = self.active_menu.clone() else {
            return;
        };
        match menu {
            ActiveMenu::Main { .. } => {
                let entries = self.main_menu_entries();
                let Some((id, _)) = entries.get(idx) else {
                    return;
                };
                match *id {
                    "run" => {
                        self.active_menu = None;
                        self.start_selected_dataset();
                    }
                    "cancel" => {
                        self.active_menu = None;
                        self.cancel_active_run();
                    }
                    "mode" => self.open_run_mode_menu(),
                    "symbolica" => self.open_symbolica_menu(),
                    "renderer" => self.open_renderer_menu(),
                    "reset" => self.open_confirm_reset(),
                    "tab_wizard" => {
                        self.active_tab = Tab::Dashboard;
                        self.active_menu = None;
                    }
                    "tab_metrics" => {
                        self.active_tab = Tab::Metrics;
                        self.active_menu = None;
                    }
                    "tab_plots" => {
                        self.active_tab = Tab::Plots;
                        self.active_menu = None;
                    }
                    "tab_demo" => {
                        self.active_tab = Tab::Demo;
                        self.active_menu = None;
                    }
                    "tab_env" => {
                        self.active_tab = Tab::Env;
                        self.active_menu = None;
                    }
                    "quit" => {
                        self.active_menu = None;
                        self.request_quit();
                    }
                    _ => self.active_menu = None,
                }
            }
            ActiveMenu::RunMode { .. } => {
                let target = if idx == 0 { RunMode::Quick } else { RunMode::Full };
                self.active_menu = None;
                if self.parallel_cfg.run_mode != target {
                    self.toggle_run_mode();
                } else {
                    self.set_toast(format!("Run mode already set to {}.", target.label()));
                }
            }
            ActiveMenu::Renderer { .. } => {
                if let Some(&mode) = RENDERER_MENU_MODES.get(idx) {
                    self.graphics.set_mode(mode);
                    self.plot_cache.clear();
                    self.plot_error = None;
                    self.set_toast(format!(
                        "Renderer -> {} (active: {})",
                        format_graphics_label(mode),
                        format_graphics_label(self.graphics.capabilities().active_mode)
                    ));
                }
                self.active_menu = None;
            }
            ActiveMenu::DatasetPicker { .. } => {
                if idx < DatasetId::ALL.len() {
                    self.select_dataset_index(idx);
                }
                self.active_menu = None;
            }
            ActiveMenu::DemoAssoc { .. } => {
                if idx < ASSOC_CHOICES.len() {
                    self.demo_assoc_idx = idx;
                    let assoc = ASSOC_CHOICES[idx];
                    self.set_toast(format!("Demo associativity -> {assoc}-way"));
                }
                self.active_menu = None;
            }
            ActiveMenu::DemoBlock { .. } => {
                if idx < BLOCK_SIZE_CHOICES.len() {
                    self.demo_block_size_idx = idx;
                    let bs = BLOCK_SIZE_CHOICES[idx];
                    self.set_toast(format!("Demo block size -> {bs} elements ({} B)", bs * 8));
                }
                self.active_menu = None;
            }
            ActiveMenu::ConfirmReset { dataset, .. } => {
                self.active_menu = None;
                if idx == 0 {
                    if let Some(pos) = DatasetId::ALL.iter().position(|&d| d == dataset) {
                        self.selected_dataset_idx = pos;
                    }
                    self.reset_selected_dataset();
                }
            }
            ActiveMenu::ConfirmQuit { .. } => {
                self.active_menu = None;
                if idx == 0 {
                    self.cancel_active_run();
                    self.should_quit = true;
                }
            }
            ActiveMenu::Symbolica(SymbolicaMenu::Choices { .. }) => {
                let entries = self.symbolica_choice_entries();
                let Some((id, _)) = entries.get(idx) else {
                    return;
                };
                match *id {
                    "hobbyist" => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
                            kind: LicenseRequestKind::Hobbyist,
                            focus: 0,
                            name: String::new(),
                            email: String::new(),
                            company: String::new(),
                            error: None,
                        }));
                    }
                    "trial" => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
                            kind: LicenseRequestKind::Trial,
                            focus: 0,
                            name: String::new(),
                            email: String::new(),
                            company: String::new(),
                            error: None,
                        }));
                    }
                    "resend" => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
                            kind: LicenseRequestKind::Resend,
                            focus: 0,
                            name: String::new(),
                            email: String::new(),
                            company: String::new(),
                            error: None,
                        }));
                    }
                    "enter_key" => {
                        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
                            key: String::new(),
                            focus: 0,
                            notice: None,
                            error: None,
                        }));
                    }
                    "offline" => {
                        let _ = self.db.save_setting("symbolica_prompt_seen", "1");
                        self.active_menu = None;
                        self.set_toast("Running offline (analyzer_jobs = 1). Open Menu anytime to license.");
                    }
                    "clear" => match clear_license_key(&mut self.env_info, &mut self.parallel_cfg, &self.db) {
                        Ok(jobs) => {
                            self.env_warnings =
                                crate::config::validate_and_clamp(&mut self.parallel_cfg, &self.env_info);
                            self.push_log(
                                None,
                                LogLevel::Info,
                                format!("Cleared Symbolica license key (analyzer_jobs={jobs})."),
                            );
                            self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                                selected: 0,
                                notice: Some((
                                    true,
                                    format!("Cleared stored key (analyzer_jobs = {jobs})."),
                                )),
                            }));
                        }
                        Err(err) => {
                            self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                                selected: 0,
                                notice: Some((false, format!("Failed to clear key: {err}"))),
                            }));
                        }
                    },
                    _ => self.active_menu = None,
                }
            }
            ActiveMenu::Symbolica(_) => {}
        }
    }

    pub fn submit_active_form(&mut self) {
        let Some(menu) = self.active_menu.clone() else {
            return;
        };
        match menu {
            ActiveMenu::Symbolica(SymbolicaMenu::Form {
                kind,
                name,
                email,
                company,
                ..
            }) => self.submit_symbolica_form(kind, name, email, company),
            ActiveMenu::Symbolica(SymbolicaMenu::EnterKey { key, notice, .. }) => {
                self.apply_symbolica_key_from_menu(key, notice);
            }
            _ => {}
        }
    }

    fn submit_symbolica_form(
        &mut self,
        kind: LicenseRequestKind,
        name: String,
        email: String,
        company: String,
    ) {
        let req = LicenseRequest {
            kind,
            name: name.clone(),
            email: email.clone(),
            company: company.clone(),
        };
        if let Err(err) = validate_request(&req) {
            self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
                kind,
                focus: 0,
                name,
                email,
                company,
                error: Some(err),
            }));
            return;
        }
        let email_trimmed = req.email.trim().to_string();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = submit_license_request(&req);
            let _ = tx.send(res);
        });
        self.license_job = Some(LicenseJob {
            kind,
            email: email_trimmed.clone(),
            rx,
        });
        self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Pending {
            kind,
            email: email_trimmed,
        }));
    }

    fn apply_symbolica_key_from_menu(&mut self, key: String, notice: Option<String>) {
        match apply_license_key(&key, &mut self.env_info, &mut self.parallel_cfg, &self.db) {
            Ok(jobs) => {
                self.env_warnings =
                    crate::config::validate_and_clamp(&mut self.parallel_cfg, &self.env_info);
                self.push_log(
                    None,
                    LogLevel::Info,
                    format!("Applied Symbolica license key; analyzer_jobs={jobs}."),
                );
                self.set_toast(format!("Symbolica license active (analyzer_jobs = {jobs})"));
                self.active_menu = None;
            }
            Err(err) => {
                self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
                    key,
                    focus: 0,
                    notice,
                    error: Some(err.to_string()),
                }));
            }
        }
    }

    pub fn render_active_menu(&mut self, frame: &mut Frame, area: Rect) {
        let Some(menu) = self.active_menu.clone() else {
            return;
        };

        match menu {
            ActiveMenu::Main { selected } => {
                let items = self.main_menu_entries();
                let labels: Vec<String> = items.into_iter().map(|(_, l)| l).collect();
                self.render_choice_popup(
                    frame,
                    area,
                    " Menu ",
                    Some("Select an action (↑/↓ + Enter or click; Esc to close)"),
                    &labels,
                    selected,
                    58,
                );
            }
            ActiveMenu::RunMode { selected } => {
                let q_mark = if self.parallel_cfg.run_mode == RunMode::Quick {
                    "✓ "
                } else {
                    "  "
                };
                let f_mark = if self.parallel_cfg.run_mode == RunMode::Full {
                    "✓ "
                } else {
                    "  "
                };
                let labels = vec![
                    format!("{q_mark}Quick (Kick-the-Tires)  — ~20-60s/dataset, representative subset"),
                    format!("{f_mark}Full (Complete Paper)   — all 32 kernels & complete sweeps"),
                ];
                self.render_choice_popup(
                    frame,
                    area,
                    " Select Run Mode ",
                    Some("Checkpoints are stored separately per mode in SQLite."),
                    &labels,
                    selected,
                    72,
                );
            }
            ActiveMenu::Renderer { selected } => {
                let caps = self.graphics.capabilities();
                let labels: Vec<String> = RENDERER_MENU_MODES
                    .iter()
                    .map(|&m| {
                        let mark = if caps.active_mode == m { "✓ " } else { "  " };
                        match m {
                            GraphicsMode::Auto => format!(
                                "{mark}Auto (recommended: {})",
                                format_graphics_label(caps.detected_mode)
                            ),
                            GraphicsMode::Kitty => format!("{mark}Kitty Graphics Protocol"),
                            GraphicsMode::Sixel => format!("{mark}Sixel Graphics"),
                            GraphicsMode::Iterm2 => format!("{mark}iTerm2 Inline Images"),
                            GraphicsMode::Halfblocks => {
                                format!("{mark}Truecolor Halfblocks (24-bit RGB)")
                            }
                            GraphicsMode::Braille => format!("{mark}Unicode Braille (2x4 dithered)"),
                            GraphicsMode::Ascii => format!("{mark}7-bit ASCII Art"),
                        }
                    })
                    .collect();
                self.render_choice_popup(
                    frame,
                    area,
                    " Select Graphics Renderer ",
                    Some(&format!(
                        "Active: {} | TERM={}",
                        format_graphics_label(caps.active_mode),
                        caps.term
                    )),
                    &labels,
                    selected,
                    56,
                );
            }
            ActiveMenu::DatasetPicker { selected } => {
                let labels: Vec<String> = DatasetId::ALL
                    .iter()
                    .map(|ds| ds.display_name().to_string())
                    .collect();
                self.render_choice_popup(
                    frame,
                    area,
                    " Select Dataset ",
                    None,
                    &labels,
                    selected,
                    48,
                );
            }
            ActiveMenu::DemoAssoc { selected } => {
                let labels: Vec<String> = ASSOC_CHOICES
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| {
                        let mark = if i == self.demo_assoc_idx { "✓ " } else { "  " };
                        if a == 1 {
                            format!("{mark}1-way (Fully Associative)")
                        } else {
                            format!("{mark}{a}-way (Smith Incomplete-Beta)")
                        }
                    })
                    .collect();
                self.render_choice_popup(
                    frame,
                    area,
                    " Demo Cache Associativity ",
                    None,
                    &labels,
                    selected,
                    44,
                );
            }
            ActiveMenu::DemoBlock { selected } => {
                let labels: Vec<String> = BLOCK_SIZE_CHOICES
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        let mark = if i == self.demo_block_size_idx {
                            "✓ "
                        } else {
                            "  "
                        };
                        format!("{mark}{b} elements ({} B for f64)", b * 8)
                    })
                    .collect();
                self.render_choice_popup(
                    frame,
                    area,
                    " Demo Cache Line Block Size ",
                    None,
                    &labels,
                    selected,
                    44,
                );
            }
            ActiveMenu::ConfirmReset { dataset, selected } => {
                let labels = vec![
                    format!(
                        "Confirm: Clear SQLite checkpoints for {} ({})",
                        dataset.short_name(),
                        self.parallel_cfg.run_mode
                    ),
                    "Cancel (keep checkpoints)".to_string(),
                ];
                self.render_choice_popup(
                    frame,
                    area,
                    " Confirm Checkpoint Reset ",
                    Some("This clears saved progress for the selected dataset & mode."),
                    &labels,
                    selected,
                    60,
                );
            }
            ActiveMenu::ConfirmQuit { selected } => {
                let labels = vec![
                    "Stop active run and Quit (completed items remain saved)".to_string(),
                    "Keep Running".to_string(),
                ];
                self.render_choice_popup(
                    frame,
                    area,
                    " Pipeline Currently Running ",
                    Some("SQLite checkpoints are saved after every completed item."),
                    &labels,
                    selected,
                    62,
                );
            }
            ActiveMenu::Symbolica(sym) => self.render_symbolica_menu(frame, area, sym),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_choice_popup(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        title: &str,
        subtitle: Option<&str>,
        labels: &[String],
        selected: usize,
        desired_w: u16,
    ) {
        let header_rows: u16 = if subtitle.is_some() { 2 } else { 0 };
        let desired_h = (labels.len() as u16) + header_rows + 4;
        let popup = fit_popup(area, desired_w, desired_h);
        frame.render_widget(Clear, popup);
        self.register_hit(popup, HitTarget::ModalBackdrop);

        let block = self
            .styled_block(title, true)
            .title_alignment(Alignment::Center);
        let inner = block.inner(popup);
        frame.render_widget(block, popup);

        let mut list_area = inner;
        if let Some(sub) = subtitle
            && inner.height >= 4
        {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(2), Constraint::Min(1)])
                .split(inner);
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    sub,
                    Style::default().fg(Color::Gray),
                )))
                .wrap(Wrap { trim: true }),
                split[0],
            );
            list_area = split[1];
        }

        let ascii = self.is_ascii();
        let items: Vec<ListItem> = labels
            .iter()
            .map(|l| ListItem::new(Line::from(Span::styled(l.as_str(), Style::default().fg(Color::White)))))
            .collect();

        let sel = selected.min(labels.len().saturating_sub(1));
        let mut state = ListState::default();
        state.select(Some(sel));

        let list = List::new(items)
            .highlight_style(
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )
            .highlight_symbol(if ascii { "> " } else { "▸ " });
        frame.render_stateful_widget(list, list_area, &mut state);

        // Register exact click hit targets for each visible item
        let offset = state.offset();
        for (vis_row, idx) in (offset..labels.len()).enumerate() {
            if vis_row as u16 >= list_area.height {
                break;
            }
            let row_rect = Rect {
                x: list_area.x,
                y: list_area.y + vis_row as u16,
                width: list_area.width,
                height: 1,
            };
            self.register_hit(row_rect, HitTarget::ModalItem(idx));
        }
    }

    fn render_symbolica_menu(&mut self, frame: &mut Frame, area: Rect, sym: SymbolicaMenu) {
        match sym {
            SymbolicaMenu::Choices { selected, notice } => {
                let entries = self.symbolica_choice_entries();
                let labels: Vec<String> = entries.into_iter().map(|(_, l)| l).collect();
                let status = if self.env_info.symbolica_licensed {
                    format!(
                        "Status: Licensed (analyzer_jobs = {}).",
                        self.parallel_cfg.analyzer_jobs
                    )
                } else {
                    format!(
                        "Offline default uses analyzer_jobs=1. A free Symbolica key unlocks up to {} parallel jobs.",
                        self.env_info.physical_cores.clamp(1, 8)
                    )
                };
                let subtitle = if let Some((ok, msg)) = &notice {
                    let prefix = if *ok { "OK: " } else { "Note: " };
                    format!("{prefix}{msg}")
                } else {
                    status
                };
                self.render_choice_popup(
                    frame,
                    area,
                    " Symbolica License Setup (Rust API) ",
                    Some(&subtitle),
                    &labels,
                    selected,
                    68,
                );
            }
            SymbolicaMenu::Pending { kind, email } => {
                let popup = fit_popup(area, 58, 9);
                frame.render_widget(Clear, popup);
                self.register_hit(popup, HitTarget::ModalBackdrop);
                let block = self
                    .styled_block(format!(" {} ", kind.title()), true)
                    .title_alignment(Alignment::Center);
                let inner = block.inner(popup);
                frame.render_widget(block, popup);

                let lines = vec![
                    Line::from(""),
                    Line::from(Span::styled(
                        format!(
                            " {} Contacting symbolica.io for {}...",
                            self.spinner_frame(),
                            email
                        ),
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    )),
                    Line::from(""),
                    Line::from(Span::styled(
                        " Press Esc to cancel.",
                        Style::default().fg(Color::DarkGray),
                    )),
                ];
                frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
            }
            SymbolicaMenu::Form {
                kind,
                focus,
                name,
                email,
                company,
                error,
            } => {
                let num_fields = form_field_count(kind);
                let desired_h = (num_fields as u16) * 2 + 8;
                let popup = fit_popup(area, 64, desired_h);
                frame.render_widget(Clear, popup);
                self.register_hit(popup, HitTarget::ModalBackdrop);

                let block = self
                    .styled_block(format!(" {} ", kind.title()), true)
                    .title_alignment(Alignment::Center);
                let inner = block.inner(popup);
                frame.render_widget(block, popup);

                let mut constraints = Vec::new();
                for _ in 0..num_fields {
                    constraints.push(Constraint::Length(2));
                }
                constraints.push(Constraint::Length(2)); // Error or privacy note
                constraints.push(Constraint::Length(1)); // Submit / Back buttons
                constraints.push(Constraint::Min(0));

                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints(constraints)
                    .split(inner);

                let fields = form_fields_view(kind, &name, &email, &company);
                for (i, (label, val, placeholder)) in fields.iter().enumerate() {
                    let is_focused = focus == i;
                    let cursor = if is_focused { "▏" } else { "" };
                    let (shown, val_style) = if val.is_empty() && !is_focused {
                        (*placeholder, Style::default().fg(Color::DarkGray))
                    } else {
                        (
                            *val,
                            Style::default()
                                .fg(Color::White)
                                .add_modifier(Modifier::BOLD),
                        )
                    };
                    let label_style = if is_focused {
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Gray)
                    };
                    let box_bg = if is_focused {
                        Color::DarkGray
                    } else {
                        Color::Reset
                    };
                    let lines = vec![
                        Line::from(Span::styled(format!(" {label}"), label_style)),
                        Line::from(vec![
                            Span::styled(" > ", label_style),
                            Span::styled(format!("{shown}{cursor}"), val_style.bg(box_bg)),
                        ]),
                    ];
                    frame.render_widget(Paragraph::new(lines), rows[i]);
                    self.register_hit(rows[i], HitTarget::FormField(i));
                }

                let note_line = if let Some(err) = &error {
                    Line::from(Span::styled(
                        format!(" ! {err}"),
                        Style::default()
                            .fg(Color::LightRed)
                            .add_modifier(Modifier::BOLD),
                    ))
                } else {
                    Line::from(Span::styled(
                        " Calls symbolica::LicenseManager directly on submit.",
                        Style::default().fg(Color::DarkGray),
                    ))
                };
                frame.render_widget(
                    Paragraph::new(note_line).wrap(Wrap { trim: true }),
                    rows[num_fields],
                );

                self.render_form_buttons(
                    frame,
                    rows[num_fields + 1],
                    kind.submit_label(),
                    focus == num_fields,
                    focus == num_fields + 1,
                );
            }
            SymbolicaMenu::EnterKey {
                key,
                focus,
                notice,
                error,
            } => {
                let popup = fit_popup(area, 64, 11);
                frame.render_widget(Clear, popup);
                self.register_hit(popup, HitTarget::ModalBackdrop);

                let block = self
                    .styled_block(" Apply Symbolica License Key ", true)
                    .title_alignment(Alignment::Center);
                let inner = block.inner(popup);
                frame.render_widget(block, popup);

                let rows = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(2), // Notice
                        Constraint::Length(2), // Key input
                        Constraint::Length(2), // Error / hint
                        Constraint::Length(1), // Buttons
                        Constraint::Min(0),
                    ])
                    .split(inner);

                let banner = notice.as_deref().unwrap_or(
                    "Paste your Symbolica license key to save locally in SQLite and unlock parallel analyzer runs.",
                );
                let banner_color = if notice.is_some() {
                    Color::Green
                } else {
                    Color::Gray
                };
                frame.render_widget(
                    Paragraph::new(Line::from(Span::styled(
                        format!(" {banner}"),
                        Style::default().fg(banner_color),
                    )))
                    .wrap(Wrap { trim: true }),
                    rows[0],
                );

                let is_focused = focus == 0;
                let cursor = if is_focused { "▏" } else { "" };
                let char_len = key.chars().count();
                let shown = if char_len <= 12 {
                    key.clone()
                } else {
                    let prefix: String = key.chars().take(8).collect();
                    format!("{prefix}...({char_len} chars)")
                };
                let label_style = if is_focused {
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Gray)
                };
                let key_lines = vec![
                    Line::from(Span::styled(" License Key", label_style)),
                    Line::from(vec![
                        Span::styled(" > ", label_style),
                        Span::styled(
                            format!("{shown}{cursor}"),
                            Style::default()
                                .fg(Color::White)
                                .bg(if is_focused {
                                    Color::DarkGray
                                } else {
                                    Color::Reset
                                })
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]),
                ];
                frame.render_widget(Paragraph::new(key_lines), rows[1]);
                self.register_hit(rows[1], HitTarget::FormField(0));

                let err_line = if let Some(err) = &error {
                    Line::from(Span::styled(
                        format!(" ! {err}"),
                        Style::default().fg(Color::LightRed),
                    ))
                } else {
                    Line::from(Span::styled(
                        " Tab/↑/↓ move between field and buttons; Enter applies.",
                        Style::default().fg(Color::DarkGray),
                    ))
                };
                frame.render_widget(Paragraph::new(err_line), rows[2]);

                self.render_form_buttons(
                    frame,
                    rows[3],
                    "Apply & Enable Parallelism",
                    focus == 1,
                    focus == 2,
                );
            }
        }
    }

    fn render_form_buttons(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        submit_text: &str,
        submit_focused: bool,
        back_focused: bool,
    ) {
        let submit_label = format!(" {submit_text} ");
        let back_label = " Back ";
        let submit_w = (submit_label.chars().count() as u16).min(area.width);
        let back_w = (back_label.chars().count() as u16).min(area.width);

        let submit_rect = Rect {
            x: area.x.saturating_add(1),
            y: area.y,
            width: submit_w,
            height: 1,
        };
        let back_x = submit_rect.x.saturating_add(submit_w).saturating_add(2);
        let back_rect = Rect {
            x: back_x,
            y: area.y,
            width: back_w.min(area.x + area.width - back_x.min(area.x + area.width)),
            height: 1,
        };

        let submit_style = if submit_focused {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Green)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(Color::Green)
                .bg(Color::DarkGray)
        };
        let back_style = if back_focused {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray).bg(Color::DarkGray)
        };

        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(submit_label, submit_style))),
            submit_rect,
        );
        self.register_hit(submit_rect, HitTarget::FormSubmit);

        if back_rect.width > 0 {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(back_label, back_style))),
                back_rect,
            );
            self.register_hit(back_rect, HitTarget::FormBack);
        }
    }
}

pub fn form_field_count(kind: LicenseRequestKind) -> usize {
    match kind {
        LicenseRequestKind::Resend => 1,
        LicenseRequestKind::Hobbyist => 2,
        LicenseRequestKind::Trial => 3,
    }
}

fn form_fields_view<'a>(
    kind: LicenseRequestKind,
    name: &'a str,
    email: &'a str,
    company: &'a str,
) -> Vec<(&'static str, &'a str, &'static str)> {
    match kind {
        LicenseRequestKind::Resend => vec![("Email Address", email, "you@university.edu")],
        LicenseRequestKind::Hobbyist => vec![
            ("Full Name", name, "Ada Lovelace"),
            ("Email Address", email, "you@university.edu"),
        ],
        LicenseRequestKind::Trial => vec![
            ("Full Name", name, "Ada Lovelace"),
            ("Email Address", email, "you@university.edu"),
            ("Organization / University", company, "Example University"),
        ],
    }
}

fn form_field_mut<'a>(
    kind: LicenseRequestKind,
    idx: usize,
    name: &'a mut String,
    email: &'a mut String,
    company: &'a mut String,
) -> Option<&'a mut String> {
    match (kind, idx) {
        (LicenseRequestKind::Resend, 0) => Some(email),
        (LicenseRequestKind::Hobbyist, 0) => Some(name),
        (LicenseRequestKind::Hobbyist, 1) => Some(email),
        (LicenseRequestKind::Trial, 0) => Some(name),
        (LicenseRequestKind::Trial, 1) => Some(email),
        (LicenseRequestKind::Trial, 2) => Some(company),
        _ => None,
    }
}
