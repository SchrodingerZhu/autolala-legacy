//! The optional Symbolica license. It only lets several derivations run at the same time.
//!
//! A key counts as active only after Symbolica accepted it in this process tree: with a key that
//! Symbolica refuses, parallel derivations stop each other.

use std::env;
use std::fs::{self, Permissions};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

use anyhow::{Context, Result, bail};

use crate::cli::STATE_FILE;
use crate::config;
use crate::db::StateDb;
use crate::types::{EnvInfo, ParallelConfig};

pub const KEY_VARIABLE: &str = "SYMBOLICA_LICENSE";
const KEY_SETTING: &str = "symbolica_license";
/// Hidden subcommand of `autolala-ae` that runs [`check_in_this_process`].
pub const CHECK_COMMAND: &str = "check-license";

/// Which Symbolica Rust `LicenseManager` API flow to execute after explicit user approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseRequestKind {
    /// Free non-commercial hobbyist/student license (`LicenseManager::request_hobbyist_license`).
    Hobbyist,
    /// Free 30-day trial license for academic/work users (`LicenseManager::request_trial_license`).
    Trial,
    /// Resend an existing license key to the registered email (`LicenseManager::get_license_key`).
    Resend,
}

impl LicenseRequestKind {
    pub const fn title(self) -> &'static str {
        match self {
            Self::Hobbyist => "Request Free Hobbyist License",
            Self::Trial => "Request Free 30-Day Trial License",
            Self::Resend => "Resend Existing License Key",
        }
    }

    pub const fn submit_label(self) -> &'static str {
        match self {
            Self::Hobbyist => "Request Hobbyist Key",
            Self::Trial => "Request 30-Day Trial Key",
            Self::Resend => "Resend Key to Email",
        }
    }

    pub const fn needs_name(self) -> bool {
        matches!(self, Self::Hobbyist | Self::Trial)
    }

    pub const fn needs_company(self) -> bool {
        matches!(self, Self::Trial)
    }
}

/// User-supplied fields for requesting or resending a Symbolica license key via the Rust API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseRequest {
    pub kind: LicenseRequestKind,
    pub name: String,
    pub email: String,
    pub company: String,
}

/// Validate request inputs locally before making any network call to `symbolica.io`.
pub fn validate_request(req: &LicenseRequest) -> Result<(), String> {
    if req.kind.needs_name() && req.name.trim().is_empty() {
        return Err("Please enter your full name.".to_string());
    }
    let email = req.email.trim();
    if email.is_empty() || !email.contains('@') || !email.contains('.') {
        return Err("Please enter a valid email address (e.g., name@domain.edu).".to_string());
    }
    if req.kind.needs_company() && req.company.trim().is_empty() {
        return Err("Please enter your organization / university name.".to_string());
    }
    Ok(())
}

/// Execute the approved Symbolica Rust `LicenseManager` API request.
///
/// Only called after explicit user action/confirmation; never triggered automatically.
pub fn submit_license_request(req: &LicenseRequest) -> Result<String, String> {
    validate_request(req)?;
    let name = req.name.trim();
    let email = req.email.trim();
    let company = req.company.trim();

    let api_result = match req.kind {
        LicenseRequestKind::Hobbyist => {
            symbolica::LicenseManager::request_hobbyist_license(name, email)
        }
        LicenseRequestKind::Trial => {
            symbolica::LicenseManager::request_trial_license(name, email, company)
        }
        LicenseRequestKind::Resend => symbolica::LicenseManager::get_license_key(email),
    };

    match api_result {
        Ok(()) => Ok(format!(
            "License key email sent to {email}. Check your inbox and paste the key below."
        )),
        Err(err) => Err(clean_symbolica_error(&err)),
    }
}

/// The key in `SYMBOLICA_LICENSE`, if it is set.
pub fn key_from_environment() -> Option<String> {
    env::var(KEY_VARIABLE).ok().filter(|key| !key.trim().is_empty())
}

fn saved_key(db: &StateDb) -> Option<String> {
    db.load_setting(KEY_SETTING).ok().flatten().filter(|key| !key.trim().is_empty())
}

/// The key that a run uses. The variable comes before the saved key. The caller must not use the
/// key when [`EnvInfo::symbolica_licensed`] is not set.
pub fn configured_key(db: &StateDb) -> Option<String> {
    key_from_environment().or_else(|| saved_key(db))
}

/// Check the configured key and set [`EnvInfo::symbolica_licensed`]. The message says why a key
/// is not used.
pub fn activate(env_info: &mut EnvInfo, db: &StateDb) -> Option<String> {
    let result = check_key(&configured_key(db)?);
    env_info.symbolica_licensed = result.is_ok();
    result.err().map(|reason| {
        format!(
            "Symbolica did not accept the license key: {reason} The run continues without a license. To delete a saved key, use `autolala-ae license --clear`."
        )
    })
}

/// Ask Symbolica in a child process, because Symbolica accepts only one key for each process and
/// can end the process. The child gets the key in its environment, which other users cannot read.
fn check_key(key: &str) -> Result<(), String> {
    let output = env::current_exe()
        .and_then(|program| {
            Command::new(program)
                .arg(CHECK_COMMAND)
                .env(KEY_VARIABLE, key.trim())
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
        })
        .map_err(|err| format!("the check did not start ({err})."))?;
    if output.status.success() {
        return Ok(());
    }
    let reason = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Err(if reason.is_empty() { "the check failed.".to_string() } else { reason })
}

/// Body of [`CHECK_COMMAND`]: print the reason when Symbolica refuses the key in
/// `SYMBOLICA_LICENSE`.
pub fn check_in_this_process() -> ExitCode {
    let Some(key) = key_from_environment() else {
        println!("no key.");
        return ExitCode::FAILURE;
    };
    match symbolica::LicenseManager::set_license_key(&key) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            println!("{}.", clean_symbolica_error(&reason).trim_end_matches('.'));
            ExitCode::FAILURE
        }
    }
}

/// Save `key` when Symbolica accepts it, and return how many derivations can now run at the same
/// time.
pub fn apply_license_key(
    key: &str,
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<usize> {
    let key = key.trim();
    if key.is_empty() {
        bail!("the license key is empty");
    }
    if let Err(reason) = check_key(key) {
        bail!("Symbolica did not accept the key: {reason} The key is not saved.");
    }
    restrict_access(&env_info.work_dir)?;
    db.save_setting(KEY_SETTING, key)?;
    env_info.symbolica_licensed = true;
    set_analyzer_jobs(env_info, cfg, db)?;
    Ok(cfg.analyzer_jobs)
}

/// Delete the saved key. A key in `SYMBOLICA_LICENSE` stays active.
pub fn clear_license_key(
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<usize> {
    db.save_setting(KEY_SETTING, "")?;
    env_info.symbolica_licensed &= key_from_environment().is_some();
    set_analyzer_jobs(env_info, cfg, db)?;
    Ok(cfg.analyzer_jobs)
}

/// Follow a license change in the current and in the saved settings, and keep all other values.
fn set_analyzer_jobs(env_info: &EnvInfo, cfg: &mut ParallelConfig, db: &StateDb) -> Result<()> {
    cfg.analyzer_jobs = config::default_parallel_config(env_info).analyzer_jobs;
    if let Some(mut saved) = db.load_parallel_config()? {
        saved.analyzer_jobs = cfg.analyzer_jobs;
        db.save_parallel_config(&saved)?;
    }
    Ok(())
}

/// Only the owner may read the database when it holds a key.
fn restrict_access(work_dir: &Path) -> Result<()> {
    for suffix in ["", "-wal", "-shm"] {
        let path = work_dir.join(format!("{STATE_FILE}{suffix}"));
        match fs::set_permissions(&path, Permissions::from_mode(0o600)) {
            Err(err) if err.kind() != io::ErrorKind::NotFound => {
                return Err(err).with_context(|| {
                    format!("cannot protect {}, so the key is not saved", path.display())
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn clean_symbolica_error(raw: &str) -> String {
    let compact: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.is_empty()
                && !l.chars().all(|c| matches!(c, '┌' | '┐' | '└' | '┘' | '─' | '│' | ' '))
        })
        .map(|l| l.trim_matches('│').trim())
        .filter(|l| !l.is_empty())
        .collect();
    if compact.is_empty() {
        "Symbolica license server returned an unknown error.".to_string()
    } else {
        compact.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::MetadataExt;

    use super::*;

    #[test]
    fn validates_request_fields_locally_without_network() {
        let bad_hobby = LicenseRequest {
            kind: LicenseRequestKind::Hobbyist,
            name: String::new(),
            email: "alice@example.edu".to_string(),
            company: String::new(),
        };
        assert!(validate_request(&bad_hobby).is_err());

        let bad_email = LicenseRequest {
            kind: LicenseRequestKind::Resend,
            name: String::new(),
            email: "not-an-email".to_string(),
            company: String::new(),
        };
        assert!(validate_request(&bad_email).is_err());

        let bad_trial = LicenseRequest {
            kind: LicenseRequestKind::Trial,
            name: "Alice".to_string(),
            email: "alice@example.edu".to_string(),
            company: "   ".to_string(),
        };
        assert!(validate_request(&bad_trial).is_err());

        let good_trial = LicenseRequest {
            kind: LicenseRequestKind::Trial,
            name: "Alice".to_string(),
            email: "alice@example.edu".to_string(),
            company: "Example Univ".to_string(),
        };
        assert!(validate_request(&good_trial).is_ok());

        let good_resend = LicenseRequest {
            kind: LicenseRequestKind::Resend,
            name: String::new(),
            email: "alice@example.edu".to_string(),
            company: String::new(),
        };
        assert!(validate_request(&good_resend).is_ok());
    }

    #[test]
    fn a_database_with_a_key_is_private() {
        let dir = tempfile::tempdir().unwrap();
        let db = StateDb::open(&dir.path().join(STATE_FILE)).unwrap();
        restrict_access(dir.path()).unwrap();
        db.save_setting(KEY_SETTING, "a key").unwrap();
        for entry in fs::read_dir(dir.path()).unwrap() {
            let entry = entry.unwrap();
            assert_eq!(entry.metadata().unwrap().mode() & 0o777, 0o600, "{:?}", entry.path());
        }
    }

    #[test]
    fn clearing_a_key_keeps_the_other_saved_settings() {
        let db = StateDb::open_in_memory().unwrap();
        let mut env_info = EnvInfo { symbolica_licensed: true, ..EnvInfo::for_tests() };
        let mut cfg = config::default_parallel_config(&env_info);
        let saved = ParallelConfig { sim_jobs: 5, ..cfg.clone() };
        db.save_parallel_config(&saved).unwrap();
        db.save_setting(KEY_SETTING, "a key").unwrap();

        clear_license_key(&mut env_info, &mut cfg, &db).unwrap();
        assert_eq!(saved_key(&db), None);
        let saved = db.load_parallel_config().unwrap().unwrap();
        assert_eq!(saved.sim_jobs, 5);
        if key_from_environment().is_none() {
            assert_eq!(saved.analyzer_jobs, 1);
        }
    }
}
