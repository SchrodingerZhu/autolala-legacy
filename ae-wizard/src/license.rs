use anyhow::{Result, bail};

use crate::config;
use crate::db::StateDb;
use crate::types::{EnvInfo, ParallelConfig};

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

/// Persist a user-provided `SYMBOLICA_LICENSE` key in local SQLite settings and enable parallel
/// `analyzer_jobs` automatically.
pub fn apply_license_key(
    key: &str,
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<usize> {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        bail!("license key cannot be empty");
    }
    db.save_setting("symbolica_license", trimmed)?;
    db.save_setting("symbolica_prompt_seen", "1")?;
    env_info.symbolica_licensed = true;
    let recommended = config::default_parallel_config(env_info).analyzer_jobs;
    cfg.analyzer_jobs = recommended;
    db.save_parallel_config(cfg)?;
    Ok(recommended)
}

/// Clear a locally stored `SYMBOLICA_LICENSE` key from SQLite and restore safe offline defaults
/// unless `SYMBOLICA_LICENSE` is exported in the process environment.
pub fn clear_license_key(
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<usize> {
    db.save_setting("symbolica_license", "")?;
    db.save_setting("symbolica_prompt_seen", "1")?;
    env_info.symbolica_licensed =
        std::env::var("SYMBOLICA_LICENSE").is_ok_and(|v| !v.trim().is_empty());
    if !env_info.symbolica_licensed {
        cfg.analyzer_jobs = 1;
        db.save_parallel_config(cfg)?;
    }
    Ok(cfg.analyzer_jobs)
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
    use super::*;
    use crate::env;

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
    fn apply_and_clear_license_updates_sqlite_and_parallelism() {
        let db = StateDb::open_in_memory().expect("in-memory sqlite");
        let mut env_info = env::detect_environment(None, None);
        env_info.physical_cores = 8;
        env_info.logical_cores = 16;
        env_info.symbolica_licensed = false;
        let mut cfg = config::default_parallel_config(&env_info);
        assert_eq!(cfg.analyzer_jobs, 1);

        let jobs = apply_license_key("test-key-123", &mut env_info, &mut cfg, &db)
            .expect("apply key");
        assert!(jobs >= 1);
        assert!(env_info.symbolica_licensed);
        assert_eq!(
            db.load_setting("symbolica_license").expect("load"),
            Some("test-key-123".to_string())
        );

        let jobs_after = clear_license_key(&mut env_info, &mut cfg, &db).expect("clear key");
        if std::env::var("SYMBOLICA_LICENSE").is_err() {
            assert_eq!(jobs_after, 1);
            assert!(!env_info.symbolica_licensed);
        }
    }
}
