use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use anyhow::Context;
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use sha2::{Digest, Sha256};

use crate::types::{
    CheckpointRecord, DatasetId, EnvInfo, MetricComparison, ParallelConfig, PlotArtifact, RunMode,
    StageStatus,
};

const CURRENT_SCHEMA_VERSION: u32 = 1;
const SCHEMA_VERSION_KEY: &str = "schema_version";
const PARALLEL_CONFIG_KEY: &str = "parallel_config";
const BUSY_TIMEOUT_MS: u64 = 5_000;
const HASH_CHUNK_BYTES: usize = 64 * 1024;

const SCHEMA_META_SQL: &str = "
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
";

const MIGRATION_V1_SQL: &str = "
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    summary TEXT,
    env_json TEXT NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_checkpoints (
    dataset TEXT NOT NULL,
    mode TEXT NOT NULL,
    stage_id TEXT NOT NULL,
    item_key TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    wall_seconds REAL,
    exit_code INTEGER,
    output_path TEXT,
    sha256 TEXT,
    error_msg TEXT,
    PRIMARY KEY (dataset, mode, stage_id, item_key)
);

CREATE INDEX IF NOT EXISTS idx_stage_checkpoints_status
    ON stage_checkpoints (status);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    mode TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    scope TEXT NOT NULL,
    reproduced REAL,
    reference REAL,
    unit TEXT NOT NULL,
    delta REAL,
    verdict TEXT NOT NULL,
    explanation TEXT NOT NULL,
    is_partial INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_metrics_dataset_mode
    ON metrics (dataset, mode);

CREATE TABLE IF NOT EXISTS plot_artifacts (
    dataset TEXT NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    caption TEXT NOT NULL,
    reference_png TEXT,
    reproduced_png TEXT,
    reference_pdf TEXT,
    reproduced_pdf TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (dataset, id)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
";

/// Structured error variants surfaced by [`StateDb`].
#[derive(Debug, thiserror::Error)]
pub enum DbError {
    #[error("unsupported database schema version {found} (max supported: {supported})")]
    UnsupportedSchemaVersion { found: u32, supported: u32 },

    #[error("corrupt schema_meta value for `{key}`: `{value}`")]
    CorruptSchemaMeta { key: String, value: String },

    #[error("run id {0} not found in runs table")]
    RunNotFound(i64),

    #[error("invalid enum value `{value}` in column `{column}`: {reason}")]
    InvalidEnumValue {
        column: &'static str,
        value: String,
        reason: String,
    },

    #[error("invalid RFC3339 timestamp `{value}` in column `{column}`: {source}")]
    InvalidTimestamp {
        column: &'static str,
        value: String,
        #[source]
        source: chrono::ParseError,
    },

    #[error("non-UTF-8 path cannot be stored in SQLite column `{column}`: {}", path.display())]
    NonUtf8Path {
        column: &'static str,
        path: PathBuf,
    },
}

/// Persistent SQLite state store for AE runs, item checkpoints, metrics, plots, and settings.
#[derive(Debug)]
pub struct StateDb {
    conn: rusqlite::Connection,
}

impl StateDb {
    /// Open (or create) the SQLite database at `path`, enabling WAL mode, foreign keys,
    /// busy timeout, and running schema initialization/migrations atomically.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create parent directory for state DB: {}",
                    parent.display()
                )
            })?;
        }

        let mut conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite state DB at {}", path.display()))?;
        configure_connection(&conn, true)?;
        init_schema(&mut conn)?;
        Ok(Self { conn })
    }

    /// Open an ephemeral in-memory SQLite database with the full schema initialized.
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let mut conn =
            Connection::open_in_memory().context("failed to open in-memory SQLite state DB")?;
        configure_connection(&conn, false)?;
        init_schema(&mut conn)?;
        Ok(Self { conn })
    }

    /// Record the start of a dataset evaluation run and return its `runs.id`.
    pub fn start_run(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        env: &EnvInfo,
        cfg: &ParallelConfig,
    ) -> anyhow::Result<i64> {
        let started_at = Utc::now().to_rfc3339();
        let env_json =
            serde_json::to_string(env).context("failed to serialize EnvInfo for runs table")?;
        let config_json = serde_json::to_string(cfg)
            .context("failed to serialize ParallelConfig for runs table")?;

        self.conn
            .execute(
                "INSERT INTO runs (
                    dataset, mode, started_at, finished_at, status, summary, env_json, config_json
                 ) VALUES (?1, ?2, ?3, NULL, ?4, NULL, ?5, ?6)",
                params![
                    dataset.as_str(),
                    mode.as_str(),
                    started_at,
                    StageStatus::Running.as_str(),
                    env_json,
                    config_json,
                ],
            )
            .with_context(|| format!("failed to insert run record for {dataset}/{mode}"))?;

        Ok(self.conn.last_insert_rowid())
    }

    /// Mark an existing run record as finished with its final status and optional summary.
    pub fn finish_run(
        &self,
        run_id: i64,
        status: StageStatus,
        summary: Option<&str>,
    ) -> anyhow::Result<()> {
        let finished_at = Utc::now().to_rfc3339();
        let updated = self
            .conn
            .execute(
                "UPDATE runs
                 SET finished_at = ?1, status = ?2, summary = ?3
                 WHERE id = ?4",
                params![finished_at, status.as_str(), summary, run_id],
            )
            .with_context(|| format!("failed to finish run {run_id}"))?;

        if updated == 0 {
            return Err(DbError::RunNotFound(run_id).into());
        }
        Ok(())
    }

    /// Mark a checkpoint item as `running`, resetting any previous completion or error fields.
    pub fn mark_item_started(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        stage_id: &str,
        item_key: &str,
    ) -> anyhow::Result<()> {
        let started_at = Utc::now().to_rfc3339();
        self.conn
            .execute(
                "INSERT INTO stage_checkpoints (
                    dataset, mode, stage_id, item_key, status,
                    started_at, finished_at, wall_seconds, exit_code,
                    output_path, sha256, error_msg
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, NULL, NULL, NULL, NULL, NULL)
                 ON CONFLICT(dataset, mode, stage_id, item_key) DO UPDATE SET
                    status = excluded.status,
                    started_at = excluded.started_at,
                    finished_at = NULL,
                    wall_seconds = NULL,
                    exit_code = NULL,
                    output_path = NULL,
                    sha256 = NULL,
                    error_msg = NULL",
                params![
                    dataset.as_str(),
                    mode.as_str(),
                    stage_id,
                    item_key,
                    StageStatus::Running.as_str(),
                    started_at,
                ],
            )
            .with_context(|| {
                format!(
                    "failed to mark checkpoint started for {dataset}/{mode}/{stage_id}/{item_key}"
                )
            })?;
        Ok(())
    }

    /// Persist a finished (or updated) checkpoint record, preserving an existing `started_at`
    /// timestamp when `rec.started_at` is `None`.
    pub fn mark_item_finished(&self, rec: &CheckpointRecord) -> anyhow::Result<()> {
        let started_at = rec.started_at.map(|dt| dt.to_rfc3339());
        let finished_at = rec
            .finished_at
            .or_else(|| {
                matches!(
                    rec.status,
                    StageStatus::Completed | StageStatus::Failed | StageStatus::Skipped
                )
                .then(Utc::now)
            })
            .map(|dt| dt.to_rfc3339());

        self.conn
            .execute(
                "INSERT INTO stage_checkpoints (
                    dataset, mode, stage_id, item_key, status,
                    started_at, finished_at, wall_seconds, exit_code,
                    output_path, sha256, error_msg
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(dataset, mode, stage_id, item_key) DO UPDATE SET
                    status = excluded.status,
                    started_at = COALESCE(excluded.started_at, stage_checkpoints.started_at),
                    finished_at = excluded.finished_at,
                    wall_seconds = excluded.wall_seconds,
                    exit_code = excluded.exit_code,
                    output_path = excluded.output_path,
                    sha256 = excluded.sha256,
                    error_msg = excluded.error_msg",
                params![
                    rec.dataset.as_str(),
                    rec.mode.as_str(),
                    rec.stage_id,
                    rec.item_key,
                    rec.status.as_str(),
                    started_at,
                    finished_at,
                    rec.wall_seconds,
                    rec.exit_code,
                    rec.output_path,
                    rec.sha256,
                    rec.error_msg,
                ],
            )
            .with_context(|| {
                format!(
                    "failed to persist checkpoint for {}/{}/{}/{}",
                    rec.dataset, rec.mode, rec.stage_id, rec.item_key
                )
            })?;
        Ok(())
    }

    /// Revert an interrupted/canceled `running` item back to `pending` so resuming
    /// does not misclassify user-stopped items as failures.
    pub fn reset_running_item(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        stage_id: &str,
        item_key: &str,
    ) -> anyhow::Result<()> {
        self.conn
            .execute(
                "UPDATE stage_checkpoints
                 SET status = ?1, finished_at = NULL, exit_code = NULL, error_msg = NULL
                 WHERE dataset = ?2 AND mode = ?3 AND stage_id = ?4 AND item_key = ?5
                   AND status = ?6",
                params![
                    StageStatus::Pending.as_str(),
                    dataset.as_str(),
                    mode.as_str(),
                    stage_id,
                    item_key,
                    StageStatus::Running.as_str(),
                ],
            )
            .with_context(|| {
                format!(
                    "failed to reset canceled item {dataset}/{mode}/{stage_id}/{item_key} to pending"
                )
            })?;
        Ok(())
    }

    /// Return `true` only if the item is recorded as [`StageStatus::Completed`] and, when
    /// `output_path` is `Some`, that path currently exists on disk.
    pub fn is_item_completed(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        stage_id: &str,
        item_key: &str,
    ) -> anyhow::Result<bool> {
        let row: Option<(String, Option<String>)> = self
            .conn
            .query_row(
                "SELECT status, output_path
                 FROM stage_checkpoints
                 WHERE dataset = ?1 AND mode = ?2 AND stage_id = ?3 AND item_key = ?4",
                params![dataset.as_str(), mode.as_str(), stage_id, item_key],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .with_context(|| {
                format!(
                    "failed to query checkpoint status for {dataset}/{mode}/{stage_id}/{item_key}"
                )
            })?;

        let Some((status_raw, output_path)) = row else {
            return Ok(false);
        };

        let status: StageStatus = parse_enum("stage_checkpoints.status", status_raw)?;
        if status != StageStatus::Completed {
            return Ok(false);
        }

        match output_path {
            Some(path) => Ok(Path::new(&path).exists()),
            None => Ok(true),
        }
    }

    /// Load all checkpoint records for a single `(dataset, mode, stage_id)`, ordered by `item_key`.
    pub fn load_stage_checkpoints(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        stage_id: &str,
    ) -> anyhow::Result<Vec<CheckpointRecord>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT dataset, mode, stage_id, item_key, status,
                        started_at, finished_at, wall_seconds, exit_code,
                        output_path, sha256, error_msg
                 FROM stage_checkpoints
                 WHERE dataset = ?1 AND mode = ?2 AND stage_id = ?3
                 ORDER BY item_key ASC",
            )
            .context("failed to prepare load_stage_checkpoints query")?;

        let raw_rows = stmt
            .query_map(
                params![dataset.as_str(), mode.as_str(), stage_id],
                RawCheckpointRow::from_row,
            )
            .with_context(|| {
                format!("failed to execute load_stage_checkpoints for {dataset}/{mode}/{stage_id}")
            })?
            .collect::<Result<Vec<_>, _>>()
            .context("failed to read stage_checkpoints rows")?;

        raw_rows
            .into_iter()
            .map(RawCheckpointRow::into_record)
            .collect()
    }

    /// Load all checkpoint records for `(dataset, mode)`, ordered by `(stage_id, item_key)`.
    pub fn load_dataset_checkpoints(
        &self,
        dataset: DatasetId,
        mode: RunMode,
    ) -> anyhow::Result<Vec<CheckpointRecord>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT dataset, mode, stage_id, item_key, status,
                        started_at, finished_at, wall_seconds, exit_code,
                        output_path, sha256, error_msg
                 FROM stage_checkpoints
                 WHERE dataset = ?1 AND mode = ?2
                 ORDER BY stage_id ASC, item_key ASC",
            )
            .context("failed to prepare load_dataset_checkpoints query")?;

        let raw_rows = stmt
            .query_map(
                params![dataset.as_str(), mode.as_str()],
                RawCheckpointRow::from_row,
            )
            .with_context(|| {
                format!("failed to execute load_dataset_checkpoints for {dataset}/{mode}")
            })?
            .collect::<Result<Vec<_>, _>>()
            .context("failed to read stage_checkpoints rows")?;

        raw_rows
            .into_iter()
            .map(RawCheckpointRow::into_record)
            .collect()
    }

    /// Delete all checkpoint records for `(dataset, mode, stage_id)` and return the count deleted.
    pub fn reset_stage(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        stage_id: &str,
    ) -> anyhow::Result<usize> {
        let deleted = self
            .conn
            .execute(
                "DELETE FROM stage_checkpoints
                 WHERE dataset = ?1 AND mode = ?2 AND stage_id = ?3",
                params![dataset.as_str(), mode.as_str(), stage_id],
            )
            .with_context(|| format!("failed to reset stage `{stage_id}` for {dataset}/{mode}"))?;
        Ok(deleted)
    }

    /// Atomically delete all checkpoint records and cached metrics for `(dataset, mode)`,
    /// returning the number of deleted checkpoint records.
    pub fn reset_dataset(&self, dataset: DatasetId, mode: RunMode) -> anyhow::Result<usize> {
        let tx = self
            .unchecked_immediate_tx()
            .context("failed to begin reset_dataset transaction")?;

        let deleted_checkpoints = tx
            .execute(
                "DELETE FROM stage_checkpoints WHERE dataset = ?1 AND mode = ?2",
                params![dataset.as_str(), mode.as_str()],
            )
            .with_context(|| format!("failed to delete checkpoints for {dataset}/{mode}"))?;

        tx.execute(
            "DELETE FROM metrics WHERE dataset = ?1 AND mode = ?2",
            params![dataset.as_str(), mode.as_str()],
        )
        .with_context(|| format!("failed to delete metrics for {dataset}/{mode}"))?;

        tx.commit()
            .with_context(|| format!("failed to commit reset_dataset for {dataset}/{mode}"))?;
        Ok(deleted_checkpoints)
    }

    /// Atomically replace all stored metrics for `(dataset, mode)` inside a single transaction.
    pub fn save_metrics(
        &self,
        dataset: DatasetId,
        mode: RunMode,
        metrics: &[MetricComparison],
    ) -> anyhow::Result<()> {
        let tx = self
            .unchecked_immediate_tx()
            .context("failed to begin save_metrics transaction")?;

        tx.execute(
            "DELETE FROM metrics WHERE dataset = ?1 AND mode = ?2",
            params![dataset.as_str(), mode.as_str()],
        )
        .with_context(|| format!("failed to clear prior metrics for {dataset}/{mode}"))?;

        let recorded_at = Utc::now().to_rfc3339();
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO metrics (
                        dataset, mode, metric_name, scope,
                        reproduced, reference, unit, delta,
                        verdict, explanation, is_partial, recorded_at
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                )
                .context("failed to prepare metrics insert statement")?;

            for metric in metrics {
                stmt.execute(params![
                    dataset.as_str(),
                    mode.as_str(),
                    metric.metric_name,
                    metric.scope,
                    metric.reproduced,
                    metric.reference,
                    metric.unit,
                    metric.delta,
                    metric.verdict.as_str(),
                    metric.explanation,
                    i64::from(metric.is_partial),
                    recorded_at,
                ])
                .with_context(|| {
                    format!(
                        "failed to insert metric `{}` for {dataset}/{mode}",
                        metric.metric_name
                    )
                })?;
            }
        }

        tx.commit()
            .with_context(|| format!("failed to commit save_metrics for {dataset}/{mode}"))?;
        Ok(())
    }

    /// Load all stored metrics for `(dataset, mode)` in insertion order.
    pub fn load_metrics(
        &self,
        dataset: DatasetId,
        mode: RunMode,
    ) -> anyhow::Result<Vec<MetricComparison>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT dataset, mode, metric_name, scope,
                        reproduced, reference, unit, delta,
                        verdict, explanation, is_partial
                 FROM metrics
                 WHERE dataset = ?1 AND mode = ?2
                 ORDER BY id ASC",
            )
            .context("failed to prepare load_metrics query")?;

        let raw_rows = stmt
            .query_map(
                params![dataset.as_str(), mode.as_str()],
                RawMetricRow::from_row,
            )
            .with_context(|| format!("failed to execute load_metrics for {dataset}/{mode}"))?
            .collect::<Result<Vec<_>, _>>()
            .context("failed to read metrics rows")?;

        raw_rows
            .into_iter()
            .map(RawMetricRow::into_metric)
            .collect()
    }

    /// Upsert a plot artifact entry for `(artifact.dataset, artifact.id)`.
    pub fn save_plot_artifact(&self, artifact: &PlotArtifact) -> anyhow::Result<()> {
        let updated_at = Utc::now().to_rfc3339();
        let reference_png = opt_path_to_str(
            "plot_artifacts.reference_png",
            artifact.reference_png.as_deref(),
        )?;
        let reproduced_png = opt_path_to_str(
            "plot_artifacts.reproduced_png",
            artifact.reproduced_png.as_deref(),
        )?;
        let reference_pdf = opt_path_to_str(
            "plot_artifacts.reference_pdf",
            artifact.reference_pdf.as_deref(),
        )?;
        let reproduced_pdf = opt_path_to_str(
            "plot_artifacts.reproduced_pdf",
            artifact.reproduced_pdf.as_deref(),
        )?;

        self.conn
            .execute(
                "INSERT INTO plot_artifacts (
                    dataset, id, title, caption,
                    reference_png, reproduced_png, reference_pdf, reproduced_pdf, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(dataset, id) DO UPDATE SET
                    title = excluded.title,
                    caption = excluded.caption,
                    reference_png = excluded.reference_png,
                    reproduced_png = excluded.reproduced_png,
                    reference_pdf = excluded.reference_pdf,
                    reproduced_pdf = excluded.reproduced_pdf,
                    updated_at = excluded.updated_at",
                params![
                    artifact.dataset.as_str(),
                    artifact.id,
                    artifact.title,
                    artifact.caption,
                    reference_png,
                    reproduced_png,
                    reference_pdf,
                    reproduced_pdf,
                    updated_at,
                ],
            )
            .with_context(|| {
                format!(
                    "failed to save plot artifact `{}` for dataset {}",
                    artifact.id, artifact.dataset
                )
            })?;
        Ok(())
    }

    /// Load all plot artifacts for `dataset`, ordered by `id`.
    pub fn load_plot_artifacts(&self, dataset: DatasetId) -> anyhow::Result<Vec<PlotArtifact>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT dataset, id, title, caption,
                        reference_png, reproduced_png, reference_pdf, reproduced_pdf
                 FROM plot_artifacts
                 WHERE dataset = ?1
                 ORDER BY id ASC",
            )
            .context("failed to prepare load_plot_artifacts query")?;

        let raw_rows = stmt
            .query_map(params![dataset.as_str()], RawPlotRow::from_row)
            .with_context(|| format!("failed to execute load_plot_artifacts for {dataset}"))?
            .collect::<Result<Vec<_>, _>>()
            .context("failed to read plot_artifacts rows")?;

        raw_rows
            .into_iter()
            .map(RawPlotRow::into_artifact)
            .collect()
    }

    /// Persist [`ParallelConfig`] as JSON in the `settings` table.
    pub fn save_parallel_config(&self, cfg: &ParallelConfig) -> anyhow::Result<()> {
        let json = serde_json::to_string(cfg)
            .context("failed to serialize ParallelConfig for settings table")?;
        self.save_setting(PARALLEL_CONFIG_KEY, &json)
    }

    /// Load a previously persisted [`ParallelConfig`], if present.
    pub fn load_parallel_config(&self) -> anyhow::Result<Option<ParallelConfig>> {
        let Some(raw) = self.load_setting(PARALLEL_CONFIG_KEY)? else {
            return Ok(None);
        };
        let cfg = serde_json::from_str(&raw)
            .context("failed to deserialize ParallelConfig from settings table")?;
        Ok(Some(cfg))
    }

    /// Upsert an arbitrary key/value string in the `settings` table.
    pub fn save_setting(&self, key: &str, value: &str) -> anyhow::Result<()> {
        let updated_at = Utc::now().to_rfc3339();
        self.conn
            .execute(
                "INSERT INTO settings (key, value, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at",
                params![key, value, updated_at],
            )
            .with_context(|| format!("failed to save setting `{key}`"))?;
        Ok(())
    }

    /// Load a setting value by key, returning `None` if absent.
    pub fn load_setting(&self, key: &str) -> anyhow::Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value FROM settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .with_context(|| format!("failed to load setting `{key}`"))
    }

    /// Mark any stale `running` checkpoint items from an interrupted/crashed prior session back
    /// to `pending` so resume picks them up cleanly. Returns the number of recovered items.
    pub fn recover_interrupted_items(&self) -> anyhow::Result<usize> {
        let updated = self
            .conn
            .execute(
                "UPDATE stage_checkpoints
                 SET status = ?1,
                     finished_at = NULL,
                     wall_seconds = NULL,
                     exit_code = NULL,
                     error_msg = NULL
                 WHERE status = ?2",
                params![StageStatus::Pending.as_str(), StageStatus::Running.as_str()],
            )
            .context("failed to recover interrupted checkpoint items")?;
        Ok(updated)
    }

    fn unchecked_immediate_tx(&self) -> rusqlite::Result<Transaction<'_>> {
        Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)
    }
}

/// Compute the lowercase hex-encoded SHA-256 digest of a file using streaming I/O.
pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("failed to open file for SHA-256 hashing: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK_BYTES];

    loop {
        let bytes_read = file.read(&mut buf).with_context(|| {
            format!(
                "failed to read file during SHA-256 hashing: {}",
                path.display()
            )
        })?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buf[..bytes_read]);
    }

    let digest = hasher.finalize();
    Ok(encode_hex(&digest))
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> anyhow::Result<()> {
    conn.busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS))
        .context("failed to configure SQLite busy_timeout")?;
    conn.pragma_update(None, "foreign_keys", "ON")
        .context("failed to enable SQLite foreign_keys")?;

    if enable_wal {
        let mode: String = conn
            .pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get(0))
            .context("failed to enable SQLite WAL journal_mode")?;
        if !mode.eq_ignore_ascii_case("wal") {
            tracing::warn!(actual_mode = %mode, "SQLite did not switch to WAL journal mode");
        }
        conn.pragma_update(None, "synchronous", "NORMAL")
            .context("failed to set SQLite synchronous=NORMAL")?;
    }

    Ok(())
}

fn init_schema(conn: &mut Connection) -> anyhow::Result<()> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .context("failed to begin schema initialization transaction")?;

    tx.execute_batch(SCHEMA_META_SQL)
        .context("failed to create schema_meta table")?;

    let stored_version: Option<String> = tx
        .query_row(
            "SELECT value FROM schema_meta WHERE key = ?1",
            params![SCHEMA_VERSION_KEY],
            |row| row.get(0),
        )
        .optional()
        .context("failed to query schema_version from schema_meta")?;

    let current_version = match stored_version {
        None => 0,
        Some(raw) => raw.parse::<u32>().map_err(|_| DbError::CorruptSchemaMeta {
            key: SCHEMA_VERSION_KEY.to_owned(),
            value: raw,
        })?,
    };

    if current_version > CURRENT_SCHEMA_VERSION {
        return Err(DbError::UnsupportedSchemaVersion {
            found: current_version,
            supported: CURRENT_SCHEMA_VERSION,
        }
        .into());
    }

    if current_version < 1 {
        tx.execute_batch(MIGRATION_V1_SQL)
            .context("failed to apply v1 schema migration")?;
        let now = Utc::now().to_rfc3339();
        tx.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![SCHEMA_VERSION_KEY, CURRENT_SCHEMA_VERSION.to_string()],
        )
        .context("failed to store schema_version in schema_meta")?;
        tx.execute(
            "INSERT OR IGNORE INTO schema_meta (key, value) VALUES (?1, ?2)",
            params!["created_at", now],
        )
        .context("failed to store created_at in schema_meta")?;
    }

    tx.commit()
        .context("failed to commit schema initialization transaction")?;
    Ok(())
}

fn parse_enum<T>(column: &'static str, value: String) -> anyhow::Result<T>
where
    T: FromStr<Err = String>,
{
    value.parse::<T>().map_err(|reason| {
        DbError::InvalidEnumValue {
            column,
            value,
            reason,
        }
        .into()
    })
}

fn parse_timestamp(
    column: &'static str,
    raw: Option<String>,
) -> anyhow::Result<Option<DateTime<Utc>>> {
    raw.map(|value| {
        DateTime::parse_from_rfc3339(&value)
            .map(|dt| dt.with_timezone(&Utc))
            .map_err(|source| {
                DbError::InvalidTimestamp {
                    column,
                    value,
                    source,
                }
                .into()
            })
    })
    .transpose()
}

fn opt_path_to_str<'a>(
    column: &'static str,
    path: Option<&'a Path>,
) -> anyhow::Result<Option<&'a str>> {
    path.map(|p| {
        p.to_str().ok_or_else(|| {
            DbError::NonUtf8Path {
                column,
                path: p.to_path_buf(),
            }
            .into()
        })
    })
    .transpose()
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX_DIGITS[(byte >> 4) as usize] as char);
        out.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

struct RawCheckpointRow {
    dataset: String,
    mode: String,
    stage_id: String,
    item_key: String,
    status: String,
    started_at: Option<String>,
    finished_at: Option<String>,
    wall_seconds: Option<f64>,
    exit_code: Option<i32>,
    output_path: Option<String>,
    sha256: Option<String>,
    error_msg: Option<String>,
}

impl RawCheckpointRow {
    fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            dataset: row.get(0)?,
            mode: row.get(1)?,
            stage_id: row.get(2)?,
            item_key: row.get(3)?,
            status: row.get(4)?,
            started_at: row.get(5)?,
            finished_at: row.get(6)?,
            wall_seconds: row.get(7)?,
            exit_code: row.get(8)?,
            output_path: row.get(9)?,
            sha256: row.get(10)?,
            error_msg: row.get(11)?,
        })
    }

    fn into_record(self) -> anyhow::Result<CheckpointRecord> {
        Ok(CheckpointRecord {
            dataset: parse_enum("stage_checkpoints.dataset", self.dataset)?,
            mode: parse_enum("stage_checkpoints.mode", self.mode)?,
            stage_id: self.stage_id,
            item_key: self.item_key,
            status: parse_enum("stage_checkpoints.status", self.status)?,
            started_at: parse_timestamp("stage_checkpoints.started_at", self.started_at)?,
            finished_at: parse_timestamp("stage_checkpoints.finished_at", self.finished_at)?,
            wall_seconds: self.wall_seconds,
            exit_code: self.exit_code,
            output_path: self.output_path,
            sha256: self.sha256,
            error_msg: self.error_msg,
        })
    }
}

struct RawMetricRow {
    dataset: String,
    mode: String,
    metric_name: String,
    scope: String,
    reproduced: Option<f64>,
    reference: Option<f64>,
    unit: String,
    delta: Option<f64>,
    verdict: String,
    explanation: String,
    is_partial: i64,
}

impl RawMetricRow {
    fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            dataset: row.get(0)?,
            mode: row.get(1)?,
            metric_name: row.get(2)?,
            scope: row.get(3)?,
            reproduced: row.get(4)?,
            reference: row.get(5)?,
            unit: row.get(6)?,
            delta: row.get(7)?,
            verdict: row.get(8)?,
            explanation: row.get(9)?,
            is_partial: row.get(10)?,
        })
    }

    fn into_metric(self) -> anyhow::Result<MetricComparison> {
        Ok(MetricComparison {
            dataset: parse_enum("metrics.dataset", self.dataset)?,
            mode: parse_enum("metrics.mode", self.mode)?,
            metric_name: self.metric_name,
            scope: self.scope,
            reproduced: self.reproduced,
            reference: self.reference,
            unit: self.unit,
            delta: self.delta,
            verdict: parse_enum("metrics.verdict", self.verdict)?,
            explanation: self.explanation,
            is_partial: self.is_partial != 0,
        })
    }
}

struct RawPlotRow {
    dataset: String,
    id: String,
    title: String,
    caption: String,
    reference_png: Option<String>,
    reproduced_png: Option<String>,
    reference_pdf: Option<String>,
    reproduced_pdf: Option<String>,
}

impl RawPlotRow {
    fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            dataset: row.get(0)?,
            id: row.get(1)?,
            title: row.get(2)?,
            caption: row.get(3)?,
            reference_png: row.get(4)?,
            reproduced_png: row.get(5)?,
            reference_pdf: row.get(6)?,
            reproduced_pdf: row.get(7)?,
        })
    }

    fn into_artifact(self) -> anyhow::Result<PlotArtifact> {
        Ok(PlotArtifact {
            dataset: parse_enum("plot_artifacts.dataset", self.dataset)?,
            id: self.id,
            title: self.title,
            caption: self.caption,
            reference_png: self.reference_png.map(PathBuf::from),
            reproduced_png: self.reproduced_png.map(PathBuf::from),
            reference_pdf: self.reference_pdf.map(PathBuf::from),
            reproduced_pdf: self.reproduced_pdf.map(PathBuf::from),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MetricVerdict, ToolStatus};
    use tempfile::TempDir;

    fn sample_env() -> EnvInfo {
        EnvInfo {
            hostname: "ae-host".to_owned(),
            arch: "x86_64".to_owned(),
            os_name: "Linux".to_owned(),
            cpu_model: "Test CPU".to_owned(),
            physical_cores: 8,
            logical_cores: 16,
            effective_cpu_quota: Some(8),
            total_ram_mb: 32_768,
            avail_ram_mb: 24_576,
            avail_disk_gb: 120.5,
            in_container: false,
            symbolica_licensed: true,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: true,
            term_name: "xterm-256color".to_owned(),
            colorterm: Some("truecolor".to_owned()),
            term_program: None,
            tools: vec![ToolStatus {
                name: "valgrind".to_owned(),
                path: Some(PathBuf::from("/usr/bin/valgrind")),
                version: Some("3.22.0".to_owned()),
                available: true,
            }],
            repo_root: PathBuf::from("/repo"),
            work_dir: PathBuf::from("/repo/ae-work"),
        }
    }

    fn sample_parallel_config() -> ParallelConfig {
        ParallelConfig {
            sim_jobs: 6,
            analyzer_jobs: 4,
            rayon_threads: 8,
            parallel_hw_threads: vec![2, 4, 8],
            run_mode: RunMode::Quick,
            keep_large_traces: false,
        }
    }

    #[test]
    fn schema_creation_and_pragmas_on_disk() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let db_path = dir.path().join("nested").join("dir").join("state.sqlite3");

        let db = StateDb::open(&db_path)?;
        assert!(db_path.exists());

        let journal_mode: String = db
            .conn
            .pragma_query_value(None, "journal_mode", |row| row.get(0))?;
        assert_eq!(journal_mode.to_ascii_lowercase(), "wal");

        let foreign_keys: i64 = db
            .conn
            .pragma_query_value(None, "foreign_keys", |row| row.get(0))?;
        assert_eq!(foreign_keys, 1);

        let busy_timeout: i64 = db
            .conn
            .pragma_query_value(None, "busy_timeout", |row| row.get(0))?;
        assert_eq!(busy_timeout, BUSY_TIMEOUT_MS as i64);

        let tables = {
            let mut stmt = db.conn.prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )?;
            stmt.query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        assert_eq!(
            tables,
            vec![
                "metrics",
                "plot_artifacts",
                "runs",
                "schema_meta",
                "settings",
                "stage_checkpoints",
            ]
        );

        let schema_version: String = db.conn.query_row(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )?;
        assert_eq!(schema_version, CURRENT_SCHEMA_VERSION.to_string());

        // Re-opening an initialized DB must be idempotent.
        drop(db);
        let reopened = StateDb::open(&db_path)?;
        assert!(reopened.load_setting("missing")?.is_none());

        // Future schema version must be rejected cleanly.
        reopened.conn.execute(
            "UPDATE schema_meta SET value = '999' WHERE key = 'schema_version'",
            [],
        )?;
        drop(reopened);
        let err = StateDb::open(&db_path).expect_err("future schema version should fail");
        assert!(
            err.to_string()
                .contains("unsupported database schema version 999")
        );

        Ok(())
    }

    #[test]
    fn runs_start_and_finish_lifecycle() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;
        let run_id = db.start_run(
            DatasetId::FaAccuracy,
            RunMode::Quick,
            &sample_env(),
            &sample_parallel_config(),
        )?;
        assert!(run_id > 0);

        let (status, finished_at): (String, Option<String>) = db.conn.query_row(
            "SELECT status, finished_at FROM runs WHERE id = ?1",
            params![run_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        assert_eq!(status, "running");
        assert!(finished_at.is_none());

        db.finish_run(run_id, StageStatus::Completed, Some("4/4 kernels passed"))?;

        let (status, finished_at, summary): (String, Option<String>, Option<String>) =
            db.conn.query_row(
                "SELECT status, finished_at, summary FROM runs WHERE id = ?1",
                params![run_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
        assert_eq!(status, "completed");
        assert!(finished_at.is_some());
        assert_eq!(summary.as_deref(), Some("4/4 kernels passed"));

        let missing = db.finish_run(999_999, StageStatus::Failed, None);
        assert!(missing.is_err());

        Ok(())
    }

    #[test]
    fn checkpoint_lifecycle_and_missing_output_invalidation() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let output_file = dir.path().join("gemm_output.csv");
        fs::write(&output_file, "size,miss_ratio\n32768,0.012\n")?;
        let digest = sha256_file(&output_file)?;

        let db = StateDb::open_in_memory()?;

        assert!(!db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, "sim", "gemm")?);

        db.mark_item_started(DatasetId::FaAccuracy, RunMode::Quick, "sim", "gemm")?;
        assert!(!db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, "sim", "gemm")?);

        // Record without explicit started_at should preserve the started_at from mark_item_started.
        let rec = CheckpointRecord {
            dataset: DatasetId::FaAccuracy,
            mode: RunMode::Quick,
            stage_id: "sim".to_owned(),
            item_key: "gemm".to_owned(),
            status: StageStatus::Completed,
            started_at: None,
            finished_at: None,
            wall_seconds: Some(1.75),
            exit_code: Some(0),
            output_path: Some(output_file.to_string_lossy().into_owned()),
            sha256: Some(digest.clone()),
            error_msg: None,
        };
        db.mark_item_finished(&rec)?;

        assert!(db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, "sim", "gemm")?);

        let loaded = db.load_stage_checkpoints(DatasetId::FaAccuracy, RunMode::Quick, "sim")?;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].status, StageStatus::Completed);
        assert!(loaded[0].started_at.is_some());
        assert!(loaded[0].finished_at.is_some());
        assert_eq!(loaded[0].wall_seconds, Some(1.75));
        assert_eq!(loaded[0].exit_code, Some(0));
        assert_eq!(loaded[0].sha256.as_deref(), Some(digest.as_str()));

        // Deleting the output file must invalidate completion.
        fs::remove_file(&output_file)?;
        assert!(!db.is_item_completed(DatasetId::FaAccuracy, RunMode::Quick, "sim", "gemm")?);

        // Completed item with output_path = None remains completed without disk check.
        let no_file_rec = CheckpointRecord {
            dataset: DatasetId::FaAccuracy,
            mode: RunMode::Quick,
            stage_id: "validate".to_owned(),
            item_key: "summary".to_owned(),
            status: StageStatus::Completed,
            started_at: Some(Utc::now()),
            finished_at: Some(Utc::now()),
            wall_seconds: Some(0.05),
            exit_code: Some(0),
            output_path: None,
            sha256: None,
            error_msg: None,
        };
        db.mark_item_finished(&no_file_rec)?;
        assert!(db.is_item_completed(
            DatasetId::FaAccuracy,
            RunMode::Quick,
            "validate",
            "summary"
        )?);

        let all_dataset = db.load_dataset_checkpoints(DatasetId::FaAccuracy, RunMode::Quick)?;
        assert_eq!(all_dataset.len(), 2);

        Ok(())
    }

    #[test]
    fn crash_recovery_resets_only_running_items() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;

        db.mark_item_started(DatasetId::Cost, RunMode::Full, "derive", "gemm")?;
        db.mark_item_started(DatasetId::Cost, RunMode::Full, "derive", "jacobi_2d")?;

        db.mark_item_finished(&CheckpointRecord {
            dataset: DatasetId::Cost,
            mode: RunMode::Full,
            stage_id: "derive".to_owned(),
            item_key: "atax".to_owned(),
            status: StageStatus::Completed,
            started_at: Some(Utc::now()),
            finished_at: Some(Utc::now()),
            wall_seconds: Some(0.4),
            exit_code: Some(0),
            output_path: None,
            sha256: None,
            error_msg: None,
        })?;

        db.mark_item_finished(&CheckpointRecord {
            dataset: DatasetId::Cost,
            mode: RunMode::Full,
            stage_id: "derive".to_owned(),
            item_key: "bicg".to_owned(),
            status: StageStatus::Failed,
            started_at: Some(Utc::now()),
            finished_at: Some(Utc::now()),
            wall_seconds: Some(0.2),
            exit_code: Some(1),
            output_path: None,
            sha256: None,
            error_msg: Some("boom".to_owned()),
        })?;

        let recovered = db.recover_interrupted_items()?;
        assert_eq!(recovered, 2);

        // Second recovery call finds nothing left running.
        assert_eq!(db.recover_interrupted_items()?, 0);

        let items = db.load_stage_checkpoints(DatasetId::Cost, RunMode::Full, "derive")?;
        assert_eq!(items.len(), 4);

        let status_of = |key: &str| {
            items
                .iter()
                .find(|r| r.item_key == key)
                .map(|r| r.status)
        };
        assert_eq!(status_of("atax"), Some(StageStatus::Completed));
        assert_eq!(status_of("bicg"), Some(StageStatus::Failed));
        assert_eq!(status_of("gemm"), Some(StageStatus::Pending));
        assert_eq!(status_of("jacobi_2d"), Some(StageStatus::Pending));

        Ok(())
    }

    #[test]
    fn stage_and_dataset_reset_are_scoped() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;

        db.mark_item_started(DatasetId::Cost, RunMode::Quick, "stage_a", "k1")?;
        db.mark_item_started(DatasetId::Cost, RunMode::Quick, "stage_a", "k2")?;
        db.mark_item_started(DatasetId::Cost, RunMode::Quick, "stage_b", "k1")?;
        db.mark_item_started(DatasetId::Cost, RunMode::Full, "stage_a", "k1")?;

        let removed_stage = db.reset_stage(DatasetId::Cost, RunMode::Quick, "stage_a")?;
        assert_eq!(removed_stage, 2);
        assert!(
            db.load_stage_checkpoints(DatasetId::Cost, RunMode::Quick, "stage_a")?
                .is_empty()
        );
        assert_eq!(
            db.load_stage_checkpoints(DatasetId::Cost, RunMode::Quick, "stage_b")?
                .len(),
            1
        );
        assert_eq!(
            db.load_stage_checkpoints(DatasetId::Cost, RunMode::Full, "stage_a")?
                .len(),
            1
        );

        let removed_dataset = db.reset_dataset(DatasetId::Cost, RunMode::Quick)?;
        assert_eq!(removed_dataset, 1);
        assert!(
            db.load_dataset_checkpoints(DatasetId::Cost, RunMode::Quick)?
                .is_empty()
        );
        assert_eq!(
            db.load_dataset_checkpoints(DatasetId::Cost, RunMode::Full)?
                .len(),
            1
        );

        Ok(())
    }

    #[test]
    fn metrics_atomic_replace_and_roundtrip() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;

        let initial = vec![
            MetricComparison {
                dataset: DatasetId::Associativity,
                mode: RunMode::Quick,
                metric_name: "mean_abs_error".to_owned(),
                scope: "4-way".to_owned(),
                reproduced: Some(0.0112),
                reference: Some(0.0110),
                unit: "miss-ratio".to_owned(),
                delta: Some(0.0002),
                verdict: MetricVerdict::WithinTolerance,
                explanation: "Within 0.001 tolerance".to_owned(),
                is_partial: true,
            },
            MetricComparison {
                dataset: DatasetId::Associativity,
                mode: RunMode::Quick,
                metric_name: "max_error".to_owned(),
                scope: "12-way".to_owned(),
                reproduced: None,
                reference: Some(0.031),
                unit: "miss-ratio".to_owned(),
                delta: None,
                verdict: MetricVerdict::Partial,
                explanation: "Pending remaining kernels".to_owned(),
                is_partial: true,
            },
        ];

        db.save_metrics(DatasetId::Associativity, RunMode::Quick, &initial)?;
        let loaded = db.load_metrics(DatasetId::Associativity, RunMode::Quick)?;
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].metric_name, "mean_abs_error");
        assert_eq!(loaded[0].reproduced, Some(0.0112));
        assert_eq!(loaded[0].verdict, MetricVerdict::WithinTolerance);
        assert!(loaded[0].is_partial);
        assert_eq!(loaded[1].reproduced, None);
        assert_eq!(loaded[1].verdict, MetricVerdict::Partial);

        // Save a metric in Full mode to verify Quick replacement does not affect Full.
        let full_metrics = vec![MetricComparison {
            dataset: DatasetId::Associativity,
            mode: RunMode::Full,
            metric_name: "full_mae".to_owned(),
            scope: "all".to_owned(),
            reproduced: Some(0.009),
            reference: Some(0.009),
            unit: "miss-ratio".to_owned(),
            delta: Some(0.0),
            verdict: MetricVerdict::Match,
            explanation: "Exact match".to_owned(),
            is_partial: false,
        }];
        db.save_metrics(DatasetId::Associativity, RunMode::Full, &full_metrics)?;

        // Replace Quick metrics with a single finalized metric.
        let replacement = vec![MetricComparison {
            dataset: DatasetId::Associativity,
            mode: RunMode::Quick,
            metric_name: "mean_abs_error".to_owned(),
            scope: "all".to_owned(),
            reproduced: Some(0.0105),
            reference: Some(0.0105),
            unit: "miss-ratio".to_owned(),
            delta: Some(0.0),
            verdict: MetricVerdict::Match,
            explanation: "Exact match".to_owned(),
            is_partial: false,
        }];
        db.save_metrics(DatasetId::Associativity, RunMode::Quick, &replacement)?;

        let quick_loaded = db.load_metrics(DatasetId::Associativity, RunMode::Quick)?;
        assert_eq!(quick_loaded.len(), 1);
        assert_eq!(quick_loaded[0].scope, "all");
        assert!(!quick_loaded[0].is_partial);
        assert_eq!(quick_loaded[0].verdict, MetricVerdict::Match);

        let full_loaded = db.load_metrics(DatasetId::Associativity, RunMode::Full)?;
        assert_eq!(full_loaded.len(), 1);
        assert_eq!(full_loaded[0].metric_name, "full_mae");

        Ok(())
    }

    #[test]
    fn plot_artifact_save_upsert_and_load() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;

        let art1 = PlotArtifact {
            dataset: DatasetId::FaAccuracy,
            id: "fig_fa_heatmap".to_owned(),
            title: "FA Accuracy Heatmap".to_owned(),
            caption: "Initial caption".to_owned(),
            reference_png: Some(PathBuf::from("/ref/fa_heatmap.png")),
            reproduced_png: None,
            reference_pdf: Some(PathBuf::from("/ref/fa_heatmap.pdf")),
            reproduced_pdf: None,
        };
        db.save_plot_artifact(&art1)?;

        let art2 = PlotArtifact {
            dataset: DatasetId::HwCounters,
            id: "fig_x925".to_owned(),
            title: "X925 PMU".to_owned(),
            caption: "ARM PMU refills".to_owned(),
            reference_png: Some(PathBuf::from("/ref/x925.png")),
            reproduced_png: None,
            reference_pdf: None,
            reproduced_pdf: None,
        };
        db.save_plot_artifact(&art2)?;

        // Upsert art1 with reproduced outputs.
        let art1_updated = PlotArtifact {
            caption: "Updated with reproduced plot".to_owned(),
            reproduced_png: Some(PathBuf::from("/out/fa_heatmap.png")),
            reproduced_pdf: Some(PathBuf::from("/out/fa_heatmap.pdf")),
            ..art1
        };
        db.save_plot_artifact(&art1_updated)?;

        let fa_plots = db.load_plot_artifacts(DatasetId::FaAccuracy)?;
        assert_eq!(fa_plots.len(), 1);
        assert_eq!(fa_plots[0].id, "fig_fa_heatmap");
        assert_eq!(fa_plots[0].caption, "Updated with reproduced plot");
        assert_eq!(
            fa_plots[0].reproduced_png.as_deref(),
            Some(Path::new("/out/fa_heatmap.png"))
        );
        assert_eq!(
            fa_plots[0].reproduced_pdf.as_deref(),
            Some(Path::new("/out/fa_heatmap.pdf"))
        );

        let hw_plots = db.load_plot_artifacts(DatasetId::HwCounters)?;
        assert_eq!(hw_plots.len(), 1);
        assert_eq!(hw_plots[0].id, "fig_x925");

        Ok(())
    }

    #[test]
    fn settings_and_parallel_config_persistence() -> anyhow::Result<()> {
        let db = StateDb::open_in_memory()?;

        assert!(db.load_setting("graphics_mode")?.is_none());
        db.save_setting("graphics_mode", "kitty")?;
        assert_eq!(db.load_setting("graphics_mode")?.as_deref(), Some("kitty"));
        db.save_setting("graphics_mode", "halfblocks")?;
        assert_eq!(
            db.load_setting("graphics_mode")?.as_deref(),
            Some("halfblocks")
        );

        assert!(db.load_parallel_config()?.is_none());
        let cfg = sample_parallel_config();
        db.save_parallel_config(&cfg)?;

        let loaded = db
            .load_parallel_config()?
            .expect("parallel config should exist after save");
        assert_eq!(loaded.sim_jobs, cfg.sim_jobs);
        assert_eq!(loaded.analyzer_jobs, cfg.analyzer_jobs);
        assert_eq!(loaded.rayon_threads, cfg.rayon_threads);
        assert_eq!(loaded.parallel_hw_threads, cfg.parallel_hw_threads);
        assert_eq!(loaded.run_mode, cfg.run_mode);
        assert_eq!(loaded.keep_large_traces, cfg.keep_large_traces);

        Ok(())
    }

    #[test]
    fn sha256_file_streaming_matches_known_vectors() -> anyhow::Result<()> {
        let dir = TempDir::new()?;

        let empty_path = dir.path().join("empty.bin");
        fs::write(&empty_path, b"")?;
        assert_eq!(
            sha256_file(&empty_path)?,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let abc_path = dir.path().join("abc.txt");
        fs::write(&abc_path, b"abc")?;
        assert_eq!(
            sha256_file(&abc_path)?,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // Multi-chunk (> 64 KiB) input to exercise streaming loop.
        let large_path = dir.path().join("large.bin");
        let payload = vec![b'a'; 150_000];
        fs::write(&large_path, &payload)?;
        let expected = encode_hex(&Sha256::digest(&payload));
        assert_eq!(sha256_file(&large_path)?, expected);

        assert!(sha256_file(&dir.path().join("does-not-exist.bin")).is_err());

        Ok(())
    }
}
