#!/usr/bin/env python3
"""Deterministic generator for EXP-04 synthetic technical JSON/tool-extraction data.

Provenance: original synthetic data generated locally by this script; no third-party
corpus is copied. License: CC-BY-4.0. The generator combines curated technical
scenarios with seeded combinatorial variation to guarantee diversity, multi-turn
pacing (40%), varied answer lengths, and exact+near-dedup hygiene between splits.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from exp04_common import EXPERIMENT_ID, sha256_text

SOURCE_TAG = "deterministic_synthetic_exp04_structural_json_v1"
LICENSE = "CC-BY-4.0"

# --------------------------------------------------------------------------- #
# Diverse pools
# --------------------------------------------------------------------------- #

SYS_TEMPLATES = [
    "You are a strict tool-calling assistant. Return exactly one compact JSON object and no prose.",
    "Act as a deterministic API planner. Emit a single JSON object matching the requested schema.",
    "Your task is structured extraction. Respond only with valid JSON; never add markdown fences.",
    "Convert the request into a machine-readable JSON call. Output JSON only.",
    "Strictly follow the output schema and reply with one JSON object.",
    "Return a compact JSON payload that captures the requested technical details.",
    "Analyze the technical input and produce only the JSON answer defined by the schema.",
    "Be precise: respond with valid JSON object text and nothing else.",
    "Serve as a backend automation parser. Your reply must be a single JSON object.",
    "Extract structured fields from the technical message. Output only JSON.",
    "Validate and classify the supplied technical item into the JSON structure below.",
    "Produce a JSON document for the request without commentary or code fences.",
    "Map the user's technical intent to the required JSON representation.",
    "Generate one valid JSON object that fulfills the technical request.",
    "Answer using a single JSON object; keep strings concise and exact.",
    "As a careful systems assistant, return JSON that follows the schema exactly.",
    "Translate the described operation into structured JSON data.",
    "Ensure the response parses as JSON and matches the expected keys.",
    "Classify the input and return the result as one compact JSON object.",
    "Process the technical scenario and emit only the mandated JSON structure.",
    "Respond with JSON only, preserving the requested field names and types.",
    "Identify the relevant technical details and serialize them as JSON.",
    "Output a machine-parseable JSON object for the following request.",
    "Evaluate the technical context and provide the JSON answer exclusively.",
    "Deliver the structured JSON response required by the prompt.",
    "Encode the technical extraction result as one valid JSON object.",
    "Carry out the classification and reply with the requested JSON fields.",
    "Keep the answer machine-readable: a single JSON object with the specified keys.",
    "Summarize the supplied technical evidence in the exact JSON shape requested.",
    "Fill the requested schema from the input and output only JSON.",
]

CITIES = [
    "Berlin", "Madrid", "Caracas", "Tokyo", "Lisbon", "Toronto", "Bogota", "Nairobi",
    "Sydney", "Seoul", "Paris", "Austin", "Dublin", "Warsaw", "Santiago", "Oslo",
    "Prague", "Miami", "Lagos", "Manila", "Buenos Aires", "Zurich", "Vienna",
    "Boston", "Seattle", "Monterrey", "Lima", "Helsinki", "Cairo", "Mumbai",
]
REPOS = [
    "acme/payments-api", "acme/web-frontend", "acme/data-pipeline", "northwind/orders",
    "northwind/billing", "globex/auth-service", "globex/search", "initech/logs",
    "umbrella/infra", "soylent/api", "hooli/chat", "stark/telemetry", "wayne/deploy",
    "oscorp/billing", "cyberdyne/scheduler", "tyrell/models", "wonton/analytics",
    "massive/edge-router", "pied-piper/encoder", "virtucon/ledger",
]
SERVICES = [
    "payments-api", "auth-service", "orders-worker", "billing-api", "search-indexer",
    "cache-proxy", "notification-hub", "metrics-collector", "ingest-gateway",
    "report-generator", "user-profile", "inventory-sync", "checkout-api",
    "session-store", "scheduler", "email-relay", "fraud-scanner", "ledger-writer",
    "audit-log", "media-transcoder",
]
ENVS = ["dev", "staging", "prod", "canary", "qa", "sandbox"]
HOSTS = [
    "srv-eu-01", "srv-us-02", "srv-ap-03", "node-alpha", "node-beta", "edge-gw-04",
    "worker-07", "db-primary-01", "db-replica-02", "cache-03", "gpu-node-01",
]
USERS = ["alice", "bob", "carol", "dmitri", "elena", "farah", "gustavo", "hana", "ivan", "julia", "kenji", "lucia", "mateo", "nadia", "omar", "priya"]
PROJECTS = ["PLAT", "CORE", "DATA", "SEC", "OPS", "WEB", "MOB", "INFRA"]
CHANNELS = ["#alerts", "#oncall", "#deploys", "#data-eng", "#security", "#support"]
VERSIONS = ["1.4.2", "2.0.0", "2.3.1", "3.1.0-rc1", "4.8.5", "0.9.12", "5.2.0", "1.11.3", "7.0.1", "2.4.6"]
LANGUAGES = ["python", "javascript", "go", "java", "yaml", "bash", "sql", "typescript", "rust"]
BRANCHES = ["main", "develop", "release/2.3", "feature/auth", "hotfix/port", "chore/deps"]
REGIONS = ["us-east-1", "eu-west-1", "ap-south-1", "sa-east-1", "eu-central-1", "us-west-2"]
DATABASES = ["ledger", "orders", "analytics", "sessions", "inventory", "audit", "billing"]
TABLES = ["orders", "users", "invoices", "sessions", "events", "products", "payments", "shipments", "employees", "tickets"]
COLUMNS = {
    "orders": ["id", "customer_id", "status", "total_cents", "created_at", "currency"],
    "users": ["id", "email", "role", "active", "created_at", "country"],
    "invoices": ["id", "order_id", "amount_cents", "paid", "issued_at", "due_at"],
    "sessions": ["id", "user_id", "ip", "expires_at", "created_at", "device"],
    "events": ["id", "type", "source", "severity", "created_at", "payload"],
    "products": ["id", "sku", "name", "price_cents", "stock", "category"],
    "payments": ["id", "order_id", "method", "amount_cents", "status", "processed_at"],
    "shipments": ["id", "order_id", "carrier", "tracking", "status", "shipped_at"],
    "employees": ["id", "name", "team", "level", "hired_at", "office"],
    "tickets": ["id", "title", "priority", "assignee", "status", "opened_at"],
}
ERROR_CASES = [
    ("network_timeout", "high", "Upstream connection exceeded the 5s deadline during TLS handshake.", "Check upstream latency, DNS resolution and retry budget before retrying.", True),
    ("auth_failure", "high", "Expired bearer token was rejected by the authorization service.", "Rotate the service credential and verify clock skew between hosts.", False),
    ("disk_full", "critical", "The /var/lib volume reached 100% capacity during WAL rotation.", "Remove rotated backups or expand the volume, then restart the database safely.", False),
    ("oom_killed", "critical", "Container exceeded its 2Gi memory limit while indexing a large batch.", "Reduce batch size or raise the container memory limit after profiling.", True),
    ("syntax_error", "medium", "Configuration parser encountered an unexpected indentation token.", "Fix indentation in the YAML block and run the linter before reload.", False),
    ("dns_resolution", "high", "Resolver returned NXDOMAIN for the internal service hostname.", "Verify the service name, search domain and CoreDNS records.", True),
    ("tls_expired", "high", "Presented X.509 certificate expired two hours ago.", "Renew and deploy the certificate chain, then restart the ingress controller.", False),
    ("rate_limited", "medium", "Client exceeded the 429 quota of 100 requests per minute.", "Apply exponential backoff with jitter and cache repeated reads.", True),
    ("deadlock_detected", "high", "Two transactions acquired row locks in opposite order and were rolled back.", "Retry the transaction and enforce consistent lock ordering.", True),
    ("permission_denied", "medium", "Process attempted to write outside its allowed mount namespace.", "Adjust the volume permissions or security context for the workload.", False),
    ("schema_mismatch", "medium", "Consumer rejected a message with missing required field order_id.", "Replay the event after fixing the producer schema or add a dead-letter handler.", False),
    ("connection_refused", "high", "Target port was closed because the backend process had exited.", "Inspect the backend crash log, restart the service and confirm readiness.", True),
    ("checksum_failure", "high", "Downloaded artifact digest did not match the expected SHA-256 value.", "Re-fetch the artifact from a trusted mirror and verify the published checksum.", True),
    ("queue_backlog", "medium", "Consumer lag rose to 42000 messages after a deploy.", "Scale consumers or pause producers until lag returns below threshold.", True),
    ("invalid_json", "low", "Webhook payload contained a trailing comma and failed parsing.", "Validate payloads on ingress and return a structured 400 response.", False),
    ("missing_dependency", "medium", "Import failed because package cryptography is not installed.", "Install the pinned dependency into the runtime environment and rebuild the image.", False),
    ("filesystem_readonly", "high", "Filesystem remounted read-only after an I/O error.", "Check disk health, repair the filesystem and fail over to a healthy replica.", False),
    ("timezone_mismatch", "low", "Scheduler fired an hour earlier after a DST transition.", "Store timestamps in UTC and convert only at presentation time.", True),
    ("port_in_use", "medium", "Bind failed because another process owns TCP port 9090.", "Stop the conflicting process or configure an unused port.", False),
    ("cache_stampede", "medium", "Hundreds of requests recomputed the same missing cache key simultaneously.", "Add single-flight locking and short negative caching.", True),
    ("certificate_mismatch", "high", "Presented hostname does not match the SAN entry on the certificate.", "Reissue the certificate with the correct SAN and reload the proxy.", False),
    ("index_corruption", "critical", "B-tree index page failed checksum validation after an unclean shutdown.", "Restore from backup or rebuild the index before serving reads.", False),
    ("quota_exceeded", "medium", "Namespace request quota prevented a new replica from being scheduled.", "Raise the ResourceQuota or delete unused workloads in the namespace.", True),
    ("clock_skew", "medium", "JWT not-before claim is ahead of local server time by 4 minutes.", "Synchronize both hosts with NTP and reissue short-lived tokens.", True),
]

CODE_CASES = [
    ("python", "sql_injection_risk", "high", "Query string is built with f-string interpolation of user input.", "Use parameterized queries instead of concatenating values."),
    ("python", "resource_leak", "medium", "File handle opened without a context manager.", "Wrap the open call in a with statement so it closes deterministically."),
    ("python", "broad_exception", "low", "Catch-all exception handler silently swallows failures.", "Catch specific exceptions and log the error with context."),
    ("python", "mutable_default", "medium", "List default argument is shared across function calls.", "Use None as the default and create a new list inside the function."),
    ("javascript", "missing_await", "high", "Promise returned by fetch is used before awaiting completion.", "Await the fetch call or chain then/catch and handle rejections."),
    ("javascript", "xss_risk", "high", "Untrusted value is assigned through innerHTML.", "Use textContent or sanitize the markup with a vetted library."),
    ("javascript", "loose_equality", "low", "Loose equality enables unintended type coercion.", "Use strict equality === and explicit type conversion."),
    ("javascript", "event_listener_leak", "medium", "Listener added on every render without cleanup.", "Return a cleanup function that removes the listener."),
    ("go", "unchecked_error", "high", "Error returned by database call is ignored.", "Check the error and propagate or wrap it with context."),
    ("go", "goroutine_leak", "high", "Goroutine blocks on unbuffered channel without cancellation.", "Select on context.Done and close channels on shutdown."),
    ("go", "race_condition", "high", "Shared map is mutated from multiple goroutines without a mutex.", "Guard access with sync.Mutex or use sync.Map with ownership rules."),
    ("java", "n_plus_one_query", "medium", "Repository method queries related entities inside a loop.", "Batch the lookup with a join or fetch all related rows once."),
    ("java", "hardcoded_secret", "high", "Credential literal is embedded in source code.", "Load secrets from environment or a vault at runtime."),
    ("java", "synchronized_bottleneck", "medium", "Entire method is synchronized while only a small map needs locking.", "Reduce the critical section and use a concurrent collection."),
    ("yaml", "privileged_container", "high", "Kubernetes container runs privileged with host mounts.", "Remove privileged mode and mount only required secrets."),
    ("yaml", "latest_tag", "medium", "Deployment image uses the mutable latest tag.", "Pin an immutable version or digest for reproducible deploys."),
    ("bash", "word_splitting", "medium", "Unquoted variable expands into multiple arguments.", "Quote the variable expansion to preserve spaces safely."),
    ("bash", "set_e_missing", "low", "Script continues after a failing command without set -euo pipefail.", "Enable strict mode at the top of the script."),
    ("sql", "missing_where", "high", "Update statement affects every row in the table.", "Add a keyed WHERE predicate and review the affected row count."),
    ("sql", "select_star", "low", "Query selects all columns from a wide analytics table.", "Project only required columns to reduce scan cost."),
    ("typescript", "any_casts", "medium", "Error is cast to any to bypass type checking.", "Narrow the unknown error type with a type guard."),
    ("typescript", "unvalidated_input", "high", "Request body is trusted without runtime schema validation.", "Validate the body against a schema before use."),
    ("rust", "unwrap_panic", "medium", "Production path calls unwrap on a fallible operation.", "Handle the error explicitly or propagate it with the question mark operator."),
    ("rust", "clone_heavy", "low", "Large structure is cloned on every loop iteration.", "Borrow data or restructure ownership to avoid unnecessary clones."),
]

TOOL_SPECS: Dict[str, List[Tuple[str, str]]] = {
    "get_weather": [("location", "city"), ("unit", "choice:celsius,fahrenheit")],
    "schedule_meeting": [("title", "meeting"), ("start_iso", "datetime"), ("duration_min", "int:15:180"), ("attendees", "emails")],
    "send_email": [("to", "email"), ("subject", "short_text"), ("body", "long_text")],
    "create_branch": [("repo", "repo"), ("name", "branch"), ("from_ref", "branch")],
    "open_issue": [("repo", "repo"), ("title", "issue_title"), ("labels", "labels"), ("priority", "choice:low,medium,high")],
    "query_metrics": [("service", "service"), ("metric", "choice:latency_p95,error_rate,cpu_usage,requests_per_sec"), ("window_min", "int:5:240")],
    "restart_service": [("host", "host"), ("service", "service"), ("reason", "reason")],
    "backup_database": [("instance", "database"), ("format", "choice:sql,wal,custom"), ("retention_days", "int:3:90")],
    "create_alert": [("metric", "choice:cpu,memory,disk,error_rate"), ("threshold", "float:10:99"), ("comparator", "choice:gt,lt,gte"), ("channel", "channel")],
    "deploy_release": [("app", "service"), ("version", "version"), ("environment", "env"), ("canary_pct", "int:5:50")],
    "rotate_secret": [("vault", "choice:prod-vault,stage-vault,service-vault"), ("key", "secret_key"), ("ttl_hours", "int:1:720")],
    "scale_cluster": [("cluster", "cluster"), ("replicas", "int:1:24"), ("region", "region")],
    "run_sql": [("database", "database"), ("query", "sql_query"), ("timeout_ms", "int:500:30000")],
    "fetch_url": [("url", "url"), ("method", "choice:GET,POST,HEAD"), ("headers", "headers")],
    "create_ticket": [("project", "project"), ("summary", "issue_title"), ("severity", "choice:low,medium,high,critical"), ("assignee", "user")],
    "parse_log": [("path", "log_path"), ("pattern", "log_pattern"), ("limit", "int:10:500")],
    "build_image": [("repo", "repo"), ("tag", "version"), ("dockerfile", "path")],
    "provision_bucket": [("name", "bucket"), ("region", "region"), ("versioning", "choice:true,false")],
    "translate_text": [("text", "short_text"), ("source_lang", "choice:en,es,fr,de"), ("target_lang", "choice:en,es,fr,de")],
    "summarize_thread": [("channel", "channel"), ("max_sentences", "int:1:8"), ("include_actions", "choice:true,false")],
    "list_pods": [("namespace", "namespace"), ("label_selector", "label_selector")],
    "tail_logs": [("pod", "pod_name"), ("lines", "int:20:500"), ("since_min", "int:1:120")],
    "flush_cache": [("cache", "choice:redis,memcached,cdn"), ("pattern", "cache_pattern")],
    "export_report": [("report", "choice:daily_revenue,error_budget,latency_slo,deploy_audit"), ("format", "choice:csv,parquet,json"), ("range_days", "int:1:90")],
    "patch_deployment": [("namespace", "namespace"), ("deployment", "service"), ("image_tag", "version"), ("replicas", "int:1:12")],
    "create_snapshot": [("volume", "volume"), ("label", "snapshot_label"), ("retention_days", "int:1:30")],
    "purge_queue": [("queue", "queue"), ("older_than_hours", "int:1:72"), ("dry_run", "choice:true,false")],
    "rotate_logs": [("service", "service"), ("max_mb", "int:10:500"), ("keep", "int:1:20")],
    "check_certificate": [("domain", "domain"), ("warn_days", "int:3:60")],
    "describe_table": [("database", "database"), ("table", "table")],
    "toggle_feature": [("flag", "feature_flag"), ("environment", "env"), ("enabled", "choice:true,false")],
}

USER_PROMPT_TEMPLATES = [
    "Use the right tool for this request: {desc}. Return only the JSON call.",
    "Please produce the JSON tool invocation that handles: {desc}.",
    "Select an appropriate function and serialize its call for: {desc}.",
    "I need an automated call for '{desc}'. Reply with JSON only.",
    "Translate this intent into a function call object: {desc}.",
    "Give me the structured tool call for the task: {desc}.",
    "Invoke the suitable tool for the following need: {desc}.",
    "Construct the JSON function request for: {desc}.",
    "Choose the tool and output its JSON arguments for: {desc}.",
    "Represent the following operation as a tool-call JSON object: {desc}.",
]

LOG_PROMPT_TEMPLATES = [
    "Classify the following incident log and return the JSON triage object:\n{log}",
    "Analyze this production log line and produce structured triage JSON:\n{log}",
    "Diagnose the failure below and emit only the requested JSON fields:\n{log}",
    "Read the operational error and output a JSON classification:\n{log}",
    "Triage this log entry into JSON using the specified schema:\n{log}",
    "Given the incident excerpt, return JSON with the diagnosis and remediation:\n{log}",
    "Inspect the failing log and serialize your triage result as JSON:\n{log}",
    "Here is an error record; provide the JSON triage response:\n{log}",
]

CODE_PROMPT_TEMPLATES = [
    "Classify this {language} snippet and return the JSON result:\n{snippet}",
    "Review the following {language} code and output the structured classification:\n{snippet}",
    "Analyze this {language} sample for the requested JSON fields:\n{snippet}",
    "Identify the pattern in the {language} snippet and reply with JSON:\n{snippet}",
    "Perform static classification on this {language} code block:\n{snippet}",
    "Examine the {language} excerpt and emit the classification JSON:\n{snippet}",
    "Evaluate the risk pattern in the {language} code below as JSON:\n{snippet}",
]

CONFIG_PROMPT_TEMPLATES = [
    "Extract the configuration fields from this {kind} file as JSON:\n{snippet}",
    "Parse the {kind} configuration and return the requested JSON object:\n{snippet}",
    "Read this {kind} snippet and serialize the key settings as JSON:\n{snippet}",
    "From the {kind} config below, produce the structured JSON extraction:\n{snippet}",
    "Inspect the {kind} file and output JSON with the parsed values:\n{snippet}",
    "Convert the important fields of this {kind} configuration to JSON:\n{snippet}",
]

API_PROMPT_TEMPLATES = [
    "Parse this HTTP request and return the JSON representation:\n{request}",
    "Extract method, path, query, headers and body from the request below as JSON:\n{request}",
    "Convert the following HTTP exchange into the structured JSON schema:\n{request}",
    "Analyze the raw HTTP request and output only the requested JSON fields:\n{request}",
    "Serialize the request details from this capture into JSON:\n{request}",
    "Read the request line and headers below; reply with the parsed JSON object:\n{request}",
]

SCHEMA_PROMPT_TEMPLATES = [
    "Validate this JSON payload against the rules and return the JSON report:\nPayload: {payload}\nRules: {rules}",
    "Check the payload with the supplied schema rules and output only JSON:\nPayload: {payload}\nRules: {rules}",
    "Run schema validation on the data below and serialize the outcome as JSON:\nPayload: {payload}\nRules: {rules}",
    "Apply the listed rules to the JSON payload and reply with the validation JSON:\nPayload: {payload}\nRules: {rules}",
    "Evaluate whether the payload satisfies the constraints; return JSON:\nPayload: {payload}\nRules: {rules}",
]

LOGSUM_PROMPT_TEMPLATES = [
    "Summarize these service metrics into the requested JSON object:\n{metrics}",
    "Read the telemetry excerpt and output a JSON health summary:\n{metrics}",
    "Analyze the metric lines below and emit only the JSON summary:\n{metrics}",
    "Given these windowed metrics, return the structured JSON status:\n{metrics}",
    "Parse the telemetry and produce the requested anomaly summary as JSON:\n{metrics}",
]

SQL_PROMPT_TEMPLATES = [
    "Extract the query structure from this SQL statement as JSON:\n{sql}",
    "Parse the SQL query below and return the JSON extraction:\n{sql}",
    "Analyze this SQL statement and serialize its components as JSON:\n{sql}",
    "Read the SQL and output only the requested structured JSON fields:\n{sql}",
    "Decompose the SQL statement into the JSON schema below:\n{sql}",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def rotate_keys(obj: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    """Deterministically permute top-level key order (semantics unchanged)."""
    items = list(obj.items())
    rng.shuffle(items)
    return {k: v for k, v in items}


def maybe_verbose(rng: random.Random, text: str, profile: int) -> str:
    if profile == 0:
        return text
    if profile == 1:
        return text.split(".")[0].strip() + "."
    if profile == 2:
        return text + " Validate the change in staging before production rollout."
    return text + " Document the fix in the runbook after verification."


def _rand_choice(rng: random.Random, spec: str) -> Any:
    if spec == "city":
        return rng.choice(CITIES)
    if spec == "repo":
        return rng.choice(REPOS)
    if spec == "service":
        return rng.choice(SERVICES)
    if spec == "host":
        return rng.choice(HOSTS)
    if spec == "env":
        return rng.choice(ENVS)
    if spec == "version":
        return rng.choice(VERSIONS)
    if spec == "branch":
        return rng.choice(BRANCHES)
    if spec == "region":
        return rng.choice(REGIONS)
    if spec == "database":
        return rng.choice(DATABASES)
    if spec == "table":
        return rng.choice(TABLES)
    if spec == "user":
        return rng.choice(USERS)
    if spec == "project":
        return rng.choice(PROJECTS)
    if spec == "channel":
        return rng.choice(CHANNELS)
    if spec == "cluster":
        return f"cluster-{rng.choice(['blue','green','west','east','core'])}-{rng.randint(1,9)}"
    if spec == "meeting":
        return rng.choice(["Weekly platform sync", "Incident review", "Release readiness", "Design critique", "Sprint planning", "Security triage", "Data quality review"])
    if spec == "datetime":
        day = rng.randint(1, 28)
        hour = rng.randint(8, 18)
        return f"2026-{rng.randint(1,12):02d}-{day:02d}T{hour:02d}:{rng.choice(['00','15','30','45'])}:00Z"
    if spec == "email":
        return f"{rng.choice(USERS)}@{rng.choice(['acme.io','northwind.dev','globex.org'])}"
    if spec == "emails":
        n = rng.randint(1, 4)
        picked = rng.sample(USERS, n)
        return [f"{u}@{rng.choice(['acme.io','globex.org'])}" for u in picked]
    if spec == "short_text":
        return rng.choice(["Deploy status", "Invoice question", "Access request", "Incident follow-up", "Schema change", "Backup completed"])
    if spec == "long_text":
        return rng.choice([
            "The nightly export finished successfully and the checksum matches the manifest.",
            "Please review the canary metrics before promoting the release to production.",
            "Attach the latest error log and confirm whether retries were exhausted.",
        ])
    if spec == "issue_title":
        return rng.choice(["Retry loop on timeout", "Cache misses spike", "Disk usage above 90%", "Auth token refresh fails", "Worker queue stalled", "Schema migration warning"])
    if spec == "labels":
        return rng.sample(["bug", "ops", "security", "performance", "docs", "regression", "billing"], rng.randint(1, 3))
    if spec == "reason":
        return rng.choice(["memory pressure observed", "config reload required", "stale connection pool", "certificate rotated", "hung health check"])
    if spec == "secret_key":
        return rng.choice(["db_password", "api_token", "jwt_signing_key", "webhook_secret", "smtp_password"])
    if spec == "sql_query":
        return rng.choice([
            "SELECT id, status FROM orders WHERE status = 'failed' LIMIT 50;",
            "UPDATE sessions SET active = false WHERE expires_at < now();",
            "SELECT count(*) FROM events WHERE severity = 'critical';",
            "DELETE FROM cache_entries WHERE expires_at < now();",
        ])
    if spec == "url":
        return f"https://{rng.choice(['api.acme.io','hooks.globex.org','status.northwind.dev'])}/{rng.choice(['v1','v2'])}/{rng.choice(['orders','users','events','health','reports'])}"
    if spec == "headers":
        return {rng.choice(["Accept", "X-Trace", "User-Agent"]): rng.choice(["application/json", "trace-44a", "lab-client/1.2"])}
    if spec == "log_path":
        return f"/var/log/{rng.choice(['app','worker','gateway','scheduler'])}/{rng.choice(['error.log','access.log','debug.log'])}"
    if spec == "log_pattern":
        return rng.choice(["ERROR|FATAL", "timeout", "status=5\\d\\d", "failed to connect"])
    if spec == "path":
        return rng.choice(["docker/Dockerfile", "deploy/Dockerfile.release", "services/api/Dockerfile"])
    if spec == "bucket":
        return f"{rng.choice(['acme','globex','northwind'])}-{rng.choice(['logs','backups','models','assets'])}-{rng.randint(100,999)}"
    if spec == "namespace":
        return rng.choice(["prod", "staging", "payments", "ops", "analytics", "default"])
    if spec == "label_selector":
        return f"app={rng.choice(SERVICES)}"
    if spec == "pod_name":
        return f"{rng.choice(SERVICES)}-{rng.randint(10000,99999)}-{rng.choice(['abcde','x7k2p','m9q4r'])}"
    if spec == "cache_pattern":
        return rng.choice(["user:*", "session:*", "catalog:*", "rate:*"])
    if spec == "volume":
        return f"pvc-{rng.choice(['data','wal','backup','media'])}-{rng.randint(1,9)}"
    if spec == "snapshot_label":
        return rng.choice(["pre-upgrade", "nightly", "before-migration", "release-checkpoint"])
    if spec == "queue":
        return rng.choice(["emails", "webhooks", "exports", "notifications", "retries"])
    if spec == "domain":
        return f"{rng.choice(['api','admin','hooks'])}.{rng.choice(['acme.io','globex.org','northwind.dev'])}"
    if spec == "feature_flag":
        return rng.choice(["new_checkout", "fast_search", "async_billing", "canary_ui", "strict_validation"])
    if spec.startswith("choice:"):
        return rng.choice(spec.split(":", 1)[1].split(","))
    if spec.startswith("int:"):
        lo, hi = map(int, spec.split(":")[1:3])
        return rng.randint(lo, hi)
    if spec.startswith("float:"):
        lo, hi = map(float, spec.split(":")[1:3])
        return round(rng.uniform(lo, hi), 1)
    return spec


def _describe_tool_call(name: str, args: Dict[str, Any]) -> str:
    pairs = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"call {name} with {pairs}"


# --------------------------------------------------------------------------- #
# Task family generators -> (first_user_text, answer_dict, system_suffix)
# --------------------------------------------------------------------------- #

def gen_tool_call(rng: random.Random, profile: int):
    name = rng.choice(list(TOOL_SPECS.keys()))
    specs = TOOL_SPECS[name]
    args: Dict[str, Any] = {}
    for pname, pspec in specs:
        val = _rand_choice(rng, pspec)
        if isinstance(val, str) and pspec == "long_text" and profile == 0:
            val = val.split(".")[0] + "."
        args[pname] = val
    variants: List[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = [
        lambda n, a: {"tool": n, "arguments": a},
        lambda n, a: {"name": n, "parameters": a},
        lambda n, a: {"tool_name": n, "args": a},
        lambda n, a: {"function": n, "input": a, "confirmed": False},
        lambda n, a: {"call": {"name": n, "arguments": a}},
        lambda n, a: {"target_tool": n, "payload": a, "schema_version": "v1"},
    ]
    var_fn = rng.choice(variants)
    answer = var_fn(name, args)
    keys = ", ".join(answer.keys())
    desc = _describe_tool_call(name, args)
    user = rng.choice(USER_PROMPT_TEMPLATES).format(desc=desc)
    suffix = f" Expected JSON keys: {keys}."
    return user, answer, suffix, "tool_call"


def gen_error_triage(rng: random.Random, profile: int):
    cat, sev, cause, fix, retry = rng.choice(ERROR_CASES)
    service = rng.choice(SERVICES)
    host = rng.choice(HOSTS)
    ts = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}"
    code = rng.choice(["E-1042", "E-5003", "E-2180", "E-401", "E-9007", "E-3301"])
    cause_t = maybe_verbose(rng, cause, profile)
    fix_t = maybe_verbose(rng, fix, profile)
    log = (
        f"{ts} host={host} service={service} code={code} level=ERROR "
        f"msg=\"{cause}\" request_id=req-{rng.randint(10000,99999)}"
    )
    variants = [
        {"category": cat, "severity": sev, "root_cause": cause_t, "remediation": fix_t, "retryable": retry},
        {"error_type": cat, "impact": sev, "cause": cause_t, "fix": fix_t, "retry_allowed": retry},
        {"classification": {"category": cat, "severity": sev}, "diagnosis": cause_t, "remediation": fix_t, "retryable": retry},
        {"label": cat, "priority": sev, "root_cause": cause_t, "next_action": fix_t, "retry": retry},
        {"kind": cat, "level": sev, "summary": cause_t, "recommendation": fix_t, "can_retry": retry},
    ]
    answer = rng.choice(variants)
    user = rng.choice(LOG_PROMPT_TEMPLATES).format(log=log)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "error_triage"


def gen_code_classification(rng: random.Random, profile: int):
    lang, pattern, risk, desc, advice = rng.choice(CODE_CASES)
    service = rng.choice(SERVICES)
    var = rng.choice(["user_input", "payload", "record", "item", "value", "row"])
    port = rng.choice([5432, 6379, 8080, 9090, 3000, 8443, 9200])
    snippets = {
        "python": f"def load_{var}(path):\n    f = open(path)\n    data = f.read()\n    return data\n",
        "javascript": f"async function fetch_{var}(url) {{\n  const res = fetch(url);\n  return res.json();\n}}\n",
        "go": f"func handle_{var}(db *DB) error {{\n    rows, _ := db.Query(\"SELECT * FROM orders WHERE id=$1\", {var})\n    defer rows.Close()\n    return nil\n}}\n",
        "java": f"public class {service.replace('-', '')}Repo {{\n  public void save(Item {var}) {{\n    for (Tag t : {var}.tags()) findTag(t.id());\n  }}\n}}\n",
        "yaml": f"apiVersion: v1\nkind: Pod\nmetadata:\n  name: {service}\nspec:\n  containers:\n    - name: {service}\n      image: registry.local/{service}:latest\n      securityContext:\n        privileged: true\n",
        "bash": f"#!/bin/bash\nrm -rf $DATA_DIR/cache\ncp $ARTIFACT /opt/{service}/app.jar\n",
        "sql": f"UPDATE {rng.choice(TABLES)} SET status = 'archived';\n",
        "typescript": f"function parse_{var}(body: unknown) {{\n  const data = body as any;\n  return data.{var};\n}}\n",
        "rust": f"fn parse_{var}(input: &str) -> String {{\n    let parsed: Value = serde_json::from_str(input).unwrap();\n    parsed.to_string()\n}}\n",
    }
    snippet = snippets.get(lang, snippets["python"])
    # Override only when the selected case code belongs to another language to keep coherence.
    if lang == "python" and pattern == "sql_injection_risk":
        snippet = f"def get_{var}(conn, uid):\n    q = f\"SELECT * FROM users WHERE id = {{uid}}\"\n    return conn.execute(q).fetchall()\n"
    elif lang == "javascript" and pattern == "xss_risk":
        snippet = f"function render_{var}(el, text) {{\n  el.innerHTML = text;\n}}\n"
    elif lang == "python" and pattern == "resource_leak":
        snippet = f"def read_{var}(path):\n    handle = open(path)\n    return handle.read()\n"
    elif lang == "python" and pattern == "broad_exception":
        snippet = f"def run_{var}():\n    try:\n        work()\n    except Exception:\n        pass\n"
    elif lang == "python" and pattern == "mutable_default":
        snippet = f"def collect_{var}(bucket=[]):\n    bucket.append(1)\n    return bucket\n"
    elif lang == "javascript" and pattern == "missing_await":
        snippet = f"async function get_{var}(url) {{\n  const res = fetch(url);\n  return res.json();\n}}\n"
    elif lang == "javascript" and pattern == "loose_equality":
        snippet = f"function is_{var}(x) {{\n  return x == null;\n}}\n"
    elif lang == "javascript" and pattern == "event_listener_leak":
        snippet = f"function bind_{var}(el) {{\n  el.addEventListener('click', () => handle());\n}}\n"
    elif lang == "go" and pattern == "unchecked_error":
        snippet = f"func save_{var}(db *DB) error {{\n    _, _ = db.Exec(\"UPDATE orders SET status='paid'\")\n    return nil\n}}\n"
    elif lang == "go" and pattern == "goroutine_leak":
        snippet = f"func start_{var}(ch chan int) {{\n    go func() {{ ch <- 1 }}()\n}}\n"
    elif lang == "go" and pattern == "race_condition":
        snippet = f"func count_{var}(m map[string]int) {{\n    go func() {{ m[\"x\"]++ }}()\n}}\n"
    elif lang == "java" and pattern == "n_plus_one_query":
        snippet = f"for (User u : users) {{\n  orders.add(orderRepo.findByUser(u.id()));\n}}\n"
    elif lang == "java" and pattern == "hardcoded_secret":
        snippet = f"String password = \"super-secret-{rng.randint(100,999)}\";\nconnect(\"{service}\", password);\n"
    elif lang == "java" and pattern == "synchronized_bottleneck":
        snippet = f"public synchronized void handle_{var}(Request r) {{\n  cache.put(r.id(), r);\n  log(r);\n}}\n"
    elif lang == "yaml" and pattern == "latest_tag":
        snippet = f"containers:\n  - name: {service}\n    image: registry.local/{service}:latest\n"
    elif lang == "yaml" and pattern == "privileged_container":
        snippet = f"containers:\n  - name: {service}\n    image: registry.local/{service}:{rng.choice(VERSIONS)}\n    securityContext:\n      privileged: true\n"
    elif lang == "bash" and pattern == "word_splitting":
        snippet = f"#!/bin/bash\nfor f in $FILES; do process $f; done\n"
    elif lang == "bash" and pattern == "set_e_missing":
        snippet = f"#!/bin/bash\ncd /opt/{service}\n./run.sh\n"
    elif lang == "sql" and pattern == "missing_where":
        snippet = f"UPDATE {rng.choice(TABLES)} SET archived = true;\n"
    elif lang == "sql" and pattern == "select_star":
        snippet = f"SELECT * FROM {rng.choice(TABLES)} WHERE created_at > '2026-01-01';\n"
    elif lang == "typescript" and pattern == "any_casts":
        snippet = f"function handle_{var}(err: unknown) {{\n  console.log((err as any).message);\n}}\n"
    elif lang == "typescript" and pattern == "unvalidated_input":
        snippet = f"app.post('/{service}', (req, res) => {{\n  const payload = req.body as Payload;\n  res.json(process(payload));\n}});\n"
    elif lang == "rust" and pattern == "unwrap_panic":
        snippet = f"fn load_{var}(path: &str) -> Config {{\n    let txt = std::fs::read_to_string(path).unwrap();\n    toml::from_str(&txt).unwrap()\n}}\n"
    elif lang == "rust" and pattern == "clone_heavy":
        snippet = f"for item in items.iter() {{\n    let owned = item.clone();\n    process(owned);\n}}\n"
    desc_t = maybe_verbose(rng, desc, profile)
    advice_t = maybe_verbose(rng, advice, profile)
    variants = [
        {"language": lang, "pattern": pattern, "risk": risk, "explanation": desc_t, "recommendation": advice_t},
        {"lang": lang, "issue": pattern, "severity": risk, "reason": desc_t, "fix": advice_t},
        {"classification": {"language": lang, "pattern": pattern}, "risk": risk, "explanation": desc_t, "recommendation": advice_t},
        {"code_language": lang, "finding": pattern, "risk_level": risk, "details": desc_t, "remediation": advice_t},
    ]
    answer = rng.choice(variants)
    user = rng.choice(CODE_PROMPT_TEMPLATES).format(language=lang, snippet=snippet)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "code_classification"


def gen_config_extraction(rng: random.Random, profile: int):
    kind = rng.choice(["docker-compose", "nginx", "kubernetes", "systemd", "github-actions", "ini"])
    service = rng.choice(SERVICES)
    if kind == "docker-compose":
        image = f"registry.local/{service}:{rng.choice(VERSIONS)}"
        port = rng.choice([8000, 8080, 8081, 8443, 9000, 5000])
        env_name = rng.choice(["LOG_LEVEL", "ENV", "PORT", "REGION"])
        env_value = rng.choice(["info", "debug", "prod", "us-east-1"])
        restart = rng.choice(["always", "unless-stopped", "on-failure"])
        snippet = (
            f"services:\n  {service}:\n    image: {image}\n    restart: {restart}\n"
            f"    ports:\n      - \"{port}:{port}\"\n    environment:\n      {env_name}: {env_value}\n"
        )
        answer = {"service": service, "image": image, "ports": [f"{port}:{port}"],
                  "environment": {env_name: env_value}, "restart_policy": restart}
    elif kind == "nginx":
        domain = f"{service}.internal"
        port = rng.choice([80, 8080, 8000])
        upstream = f"http://{service}:{rng.choice([9000, 8080, 3000])}"
        workers = rng.choice([2, 4, 8])
        snippet = (
            f"worker_processes {workers};\nhttp {{\n  server {{\n    listen {port};\n"
            f"    server_name {domain};\n    location / {{\n      proxy_pass {upstream};\n    }}\n  }}\n}}\n"
        )
        answer = {"server_name": domain, "listen": port, "proxy_pass": upstream, "worker_processes": workers}
    elif kind == "kubernetes":
        ns = rng.choice(["prod", "staging", "payments", "analytics"])
        replicas = rng.randint(1, 12)
        image = f"registry.local/{service}:{rng.choice(VERSIONS)}"
        port = rng.choice([8080, 8000, 9090, 3000])
        snippet = (
            f"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: {service}\n  namespace: {ns}\n"
            f"spec:\n  replicas: {replicas}\n  template:\n    spec:\n      containers:\n"
            f"        - name: {service}\n          image: {image}\n          ports:\n            - containerPort: {port}\n"
        )
        answer = {"name": service, "namespace": ns, "replicas": replicas, "image": image, "container_port": port}
    elif kind == "systemd":
        user = rng.choice(["www-data", "app", "svc-" + service.split("-")[0], "deploy"])
        restart = rng.choice(["always", "on-failure"])
        cmd = f"/usr/bin/python3 /opt/{service}/main.py --port {rng.choice([8000,8080,9000])}"
        snippet = (
            f"[Unit]\nDescription={service} daemon\nAfter=network.target\n[Service]\nUser={user}\n"
            f"ExecStart={cmd}\nRestart={restart}\n[Install]\nWantedBy=multi-user.target\n"
        )
        answer = {"unit": service, "user": user, "exec_start": cmd, "restart": restart}
    elif kind == "github-actions":
        python_version = rng.choice(["3.11", "3.12", "3.10"])
        runs_on = rng.choice(["ubuntu-latest", "ubuntu-24.04", "ubuntu-22.04"])
        cmd = rng.choice(["pytest -q", "python -m unittest", "ruff check . && pytest"])
        branch = rng.choice(["main", "develop", "release/**"])
        snippet = (
            f"name: {service}-ci\non:\n  push:\n    branches: [\"{branch}\"]\njobs:\n  test:\n"
            f"    runs-on: {runs_on}\n    steps:\n      - uses: actions/setup-python@v5\n"
            f"        with:\n          python-version: \"{python_version}\"\n      - run: {cmd}\n"
        )
        answer = {"workflow": f"{service}-ci", "branch": branch, "runs_on": runs_on,
                  "python_version": python_version, "command": cmd}
    else:  # ini
        section = rng.choice(["server", "database", "cache", "client"])
        host = rng.choice(["db-primary-01", "cache-03", "127.0.0.1", "api.internal"])
        port = rng.choice([5432, 6379, 8080, 8443])
        timeout = rng.choice([5, 10, 30, 60])
        debug = rng.choice(["true", "false"])
        snippet = (
            f"[{section}]\nhost = {host}\nport = {port}\ntimeout = {timeout}\n"
            f"debug = {debug}\n# generated {kind} block for {service}\n"
        )
        answer = {"section": section, "host": host, "port": port, "timeout": timeout, "debug": debug == "true"}
    if profile == 2:
        snippet += f"# review note: configuration captured from {service} during staging validation\n"
    variants = [
        lambda a: dict(a),
        lambda a: {**a, "source_format": kind},
        lambda a: {"kind": kind, "fields": a},
        lambda a: {"parsed": a, "format": kind},
    ]
    answer = rng.choice(variants)(answer)
    user = rng.choice(CONFIG_PROMPT_TEMPLATES).format(kind=kind, snippet=snippet)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "config_extraction"


def gen_api_request_parse(rng: random.Random, profile: int):
    method = rng.choice(["GET", "POST", "PUT", "PATCH", "DELETE"])
    host = rng.choice(["api.acme.io", "hooks.globex.org", "orders.northwind.dev", "auth.umbrella.dev"])
    resource = rng.choice(["orders", "users", "events", "invoices", "sessions", "reports"])
    version = rng.choice(["v1", "v2", "v3"])
    path = f"/{version}/{resource}" + (f"/{rng.randint(1, 9999)}" if rng.random() < 0.45 else "")
    query: Dict[str, Any] = {}
    if rng.random() < 0.75:
        query["limit"] = rng.choice([10, 25, 50, 100])
    if rng.random() < 0.55:
        query["sort"] = rng.choice(["asc", "desc", "created_at"])
    if rng.random() < 0.35:
        query["active"] = rng.choice([True, False])
    headers: Dict[str, str] = {"Host": host}
    if rng.random() < 0.8:
        headers["Authorization"] = f"Bearer tok_{rng.randint(1000,9999)}"
    if method in ("POST", "PUT", "PATCH"):
        headers["Content-Type"] = "application/json"
    if rng.random() < 0.6:
        headers["X-Request-Id"] = f"req-{rng.randint(10000,99999)}"
    body: Optional[Dict[str, Any]] = None
    if method in ("POST", "PUT", "PATCH"):
        body = {"item": rng.choice(["widget", "license", "seat", "report"]), "qty": rng.randint(1, 20)}
        if rng.random() < 0.5:
            body["priority"] = rng.choice(["low", "normal", "high"])
    qs = "&".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in query.items())
    target = path + (f"?{qs}" if qs else "")
    lines = [f"{method} {target} HTTP/1.1"] + [f"{k}: {v}" for k, v in headers.items()]
    if body is not None:
        lines.append("")
        lines.append(compact_json(body))
    if profile == 3:
        lines.insert(1, f"User-Agent: lab-client/{rng.randint(1,4)}.{rng.randint(0,9)}")
        headers["User-Agent"] = lines[1].split(": ", 1)[1]
    request_text = "\n".join(lines)
    answer_variants = [
        {"method": method, "path": path, "query": query, "headers": headers, "body": body},
        {"http_method": method, "endpoint": path, "query_params": query, "request_headers": headers, "json_body": body},
        {"request": {"method": method, "path": path}, "query": query, "headers": headers, "body": body},
        {"verb": method, "uri": path, "query": query, "headers": headers, "payload": body},
    ]
    answer = rng.choice(answer_variants)
    user = rng.choice(API_PROMPT_TEMPLATES).format(request=request_text)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "api_request_parse"


def gen_schema_validation(rng: random.Random, profile: int):
    required = rng.sample(["id", "name", "email", "active", "score", "tags"], rng.randint(2, 4))
    types = {}
    payload: Dict[str, Any] = {}
    for key in required:
        if key == "id":
            payload[key] = rng.choice([rng.randint(1, 9999), f"id-{rng.randint(1,999)}"])
            types[key] = "integer"
        elif key == "name":
            payload[key] = rng.choice(["Alpha", "Beta", "Gamma", "Widget", "Service"])
            types[key] = "string"
        elif key == "email":
            payload[key] = f"{rng.choice(USERS)}@acme.io"
            types[key] = "string"
        elif key == "active":
            payload[key] = rng.choice([True, False])
            types[key] = "boolean"
        elif key == "score":
            payload[key] = rng.choice([rng.randint(0, 100), round(rng.uniform(0, 1), 2)])
            types[key] = "number"
        elif key == "tags":
            payload[key] = rng.sample(["alpha", "beta", "prod", "canary"], rng.randint(0, 2))
            types[key] = "array"
    extras_allowed = rng.choice([True, False])
    errors: List[str] = []
    # Sometimes inject deterministic violations.
    inject = rng.randint(0, 3)
    if inject == 1:
        key = rng.choice(required)
        payload[key] = {"unexpected": "object"}
        errors.append(f"type:{key}")
    elif inject == 2:
        missing = rng.choice(required)
        payload.pop(missing, None)
        errors.append(f"missing:{missing}")
    elif inject == 3:
        payload["debug"] = rng.choice([True, "yes"])
        if not extras_allowed:
            errors.append("additional:debug")
    if extras_allowed and rng.random() < 0.4:
        payload["trace"] = f"tr-{rng.randint(100,999)}"
    # Recompute errors from scratch for exactness.
    errors = []
    for key in required:
        if key not in payload:
            errors.append(f"missing:{key}")
        else:
            exp = types[key]
            v = payload[key]
            ok = (
                (exp == "integer" and isinstance(v, int) and not isinstance(v, bool))
                or (exp == "string" and isinstance(v, str))
                or (exp == "boolean" and isinstance(v, bool))
                or (exp == "number" and isinstance(v, (int, float)) and not isinstance(v, bool))
                or (exp == "array" and isinstance(v, list))
            )
            if not ok:
                errors.append(f"type:{key}")
    if not extras_allowed:
        for k in payload:
            if k not in required:
                errors.append(f"additional:{k}")
    errors = sorted(set(errors))
    rules = (
        f"required={required}; types={types}; additionalProperties={str(extras_allowed).lower()}"
    )
    valid = len(errors) == 0
    answer_variants = [
        {"valid": valid, "errors": errors, "schema_version": "v1"},
        {"is_valid": valid, "violations": errors, "checked": True},
        {"validation": {"valid": valid, "error_count": len(errors)}, "errors": errors},
        {"ok": valid, "issues": errors, "rules_checked": len(required)},
    ]
    answer = rng.choice(answer_variants)
    user = rng.choice(SCHEMA_PROMPT_TEMPLATES).format(
        payload=compact_json(payload), rules=rules
    )
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "schema_validation"


def gen_log_summary(rng: random.Random, profile: int):
    service = rng.choice(SERVICES)
    window = rng.choice(["5m", "15m", "1h", "6h", "24h"])
    requests = rng.randint(100, 95000)
    errors = rng.randint(0, max(1, requests // 20))
    err_rate = round(100.0 * errors / requests, 2)
    p95 = rng.randint(40, 2400)
    cpu = rng.randint(10, 98)
    status = "critical" if (err_rate > 5.0 or p95 > 1500 or cpu > 90) else ("warn" if (err_rate > 1.0 or p95 > 800 or cpu > 75) else "ok")
    anomalies = []
    if err_rate > 1.0:
        anomalies.append("elevated_error_rate")
    if p95 > 800:
        anomalies.append("latency_spike")
    if cpu > 75:
        anomalies.append("high_cpu")
    if not anomalies:
        anomalies.append("none")
    metrics = (
        f"service={service} window={window} requests={requests} errors={errors} "
        f"error_rate_pct={err_rate} p95_ms={p95} cpu_pct={cpu}"
    )
    if profile >= 2:
        metrics += f"\nregion={rng.choice(REGIONS)} instance={rng.choice(HOSTS)} build={rng.choice(VERSIONS)}"
    variants = [
        {"component": service, "window": window, "error_rate_pct": err_rate, "status": status, "anomalies": anomalies},
        {"service": service, "period": window, "health": status, "p95_ms": p95, "alerts": anomalies},
        {"target": service, "window": window, "status": status, "anomalies": anomalies, "cpu_pct": cpu},
        {"summary": {"service": service, "window": window}, "healthy": status == "ok", "status": status, "flags": anomalies},
    ]
    answer = rng.choice(variants)
    user = rng.choice(LOGSUM_PROMPT_TEMPLATES).format(metrics=metrics)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "log_summary"


def gen_sql_extraction(rng: random.Random, profile: int):
    table = rng.choice(TABLES)
    cols_available = COLUMNS[table]
    n_cols = rng.randint(1, min(4, len(cols_available)))
    columns = rng.sample(cols_available, n_cols)
    filter_col = rng.choice([c for c in cols_available if c != "id"] or cols_available)
    op = rng.choice(["=", ">", "<", ">=", "<="])
    if filter_col.endswith("_at"):
        value = "'2026-01-01'"
    elif filter_col in ("total_cents", "amount_cents", "price_cents", "stock", "level"):
        value = str(rng.choice([10, 100, 500, 1000]))
    elif filter_col in ("active", "paid"):
        value = rng.choice(["true", "false"])
    else:
        value = "'" + rng.choice(["open", "paid", "high", "active", "pending", "failed"]) + "'"
    limit = rng.choice([10, 25, 50, 100, 200])
    order_col = rng.choice(columns)
    direction = rng.choice(["ASC", "DESC"])
    where = f"{filter_col} {op} {value}"
    col_sql = ", ".join(columns)
    sql = f"SELECT {col_sql} FROM {table} WHERE {where} ORDER BY {order_col} {direction} LIMIT {limit};"
    if profile == 3:
        sql = f"SELECT {col_sql}\nFROM {table}\nWHERE {where}\nORDER BY {order_col} {direction}\nLIMIT {limit};"
    elif profile == 1:
        sql = f"select {col_sql.lower()} from {table} where {where.lower()} order by {order_col.lower()} {direction.lower()} limit {limit};"
    filters = [{"column": filter_col, "operator": op, "value": value.strip("'") if value.startswith("'") else (int(value) if value.lstrip("-").isdigit() else value)}]
    answer_variants = [
        {"operation": "SELECT", "table": table, "columns": columns, "filters": filters, "order_by": {"column": order_col, "direction": direction}, "limit": limit},
        {"verb": "select", "from": table, "select": columns, "where": filters, "sort": [order_col, direction], "limit": limit},
        {"query_type": "SELECT", "target_table": table, "projection": columns, "predicates": filters, "limit": limit},
    ]
    answer = rng.choice(answer_variants)
    user = rng.choice(SQL_PROMPT_TEMPLATES).format(sql=sql)
    suffix = " Expected JSON keys: " + ", ".join(answer.keys()) + "."
    return user, answer, suffix, "sql_extraction"


FAMILIES: List[Tuple[str, Callable, int]] = [
    ("tool_call", gen_tool_call, 7),
    ("error_triage", gen_error_triage, 4),
    ("code_classification", gen_code_classification, 4),
    ("config_extraction", gen_config_extraction, 4),
    ("api_request_parse", gen_api_request_parse, 3),
    ("schema_validation", gen_schema_validation, 3),
    ("log_summary", gen_log_summary, 2),
    ("sql_extraction", gen_sql_extraction, 3),
]


def _make_followup(rng: random.Random, answer: Dict[str, Any], family: str) -> Tuple[str, Dict[str, Any]]:
    """Create a deterministic second user/assistant turn derived from answer."""
    choices = [0, 1, 2, 3]
    rng.shuffle(choices)
    for style in choices:
        if style == 0 and "reviewed" not in answer:
            prompt = rng.choice([
                "Add the field \"reviewed\" set to true and keep every other field unchanged. Return the complete JSON object.",
                "Append a boolean key \"reviewed\": true to the object and output the full JSON again.",
                "Update the result by adding \"reviewed\": true; respond with the entire JSON object only.",
            ])
            return prompt, {**answer, "reviewed": True}
        if style == 1 and "metadata" not in answer:
            trace = f"TR-{rng.randint(10000,99999)}"
            prompt = rng.choice([
                f"Add the object metadata with trace_id \"{trace}\" and return the complete JSON.",
                f"Include \"metadata\": {{\"trace_id\": \"{trace}\"}} alongside the existing output and reply with JSON only.",
            ])
            return prompt, {**answer, "metadata": {"trace_id": trace}}
        if style == 2:
            scalar_keys = [k for k, v in answer.items() if isinstance(v, (str, int, float, bool)) and not isinstance(v, dict)]
            if scalar_keys:
                k = rng.choice(scalar_keys)
                old = answer[k]
                if isinstance(old, bool):
                    new = not old
                    new_repr = "true" if new else "false"
                elif isinstance(old, int):
                    new = old + 1
                    new_repr = str(new)
                elif isinstance(old, float):
                    new = round(old + 0.5, 2)
                    new_repr = str(new)
                else:
                    new = str(old) + "-v2"
                    new_repr = json.dumps(new)
                prompt = rng.choice([
                    f"Update the field \"{k}\" to {new_repr} and return the full JSON object.",
                    f"Change \"{k}\" so its new value is {new_repr}; keep the rest intact and output JSON.",
                    f"Set \"{k}\" = {new_repr} in the previous JSON and return the complete updated object.",
                ])
                return prompt, {**answer, k: new}
        if style == 3:
            scalar_keys = [k for k, v in answer.items() if not isinstance(v, dict)]
            if len(scalar_keys) >= 2:
                keep = rng.sample(scalar_keys, min(2, len(scalar_keys)))
                if "confirmed" not in answer:
                    keep.append("confirmed")
                    prompt = (
                        f"Return only the fields {', '.join(json.dumps(k) for k in keep)} "
                        f"with \"confirmed\" set to true, as a JSON object."
                    )
                    out = {k: answer[k] for k in keep if k != "confirmed"}
                    out["confirmed"] = True
                    return prompt, out
    prompt = "Add \"reviewed\": true and return the complete JSON object."
    return prompt, {**answer, "reviewed": True}


def generate_example(slot_index: int, split: str, seed: int = 42, attempt: int = 0) -> Dict[str, Any]:
    """Generate one deterministic example for a given accepted slot index."""
    rng = random.Random(
        seed * 1_000_003 + slot_index * 7919 + attempt * 104_729 + (17 if split == "val" else 0)
    )
    # Family weighted selection via deterministic list (no random weighted needed).
    weighted: List[Tuple[str, Callable, int]] = []
    for fam in FAMILIES:
        weighted.extend([fam] * fam[2])
    family_name, gen_fn, _ = weighted[rng.randrange(len(weighted))]
    profile = [0, 0, 1, 2, 3][slot_index % 5]
    user_1, answer_1, sys_suffix, family = gen_fn(rng, profile)
    # Rotate key order deterministically for answer prefix diversity.
    answer_1 = rotate_keys(answer_1, rng)
    sys_tpl = SYS_TEMPLATES[(slot_index * 11 + rng.randrange(len(SYS_TEMPLATES))) % len(SYS_TEMPLATES)]
    system_content = sys_tpl + sys_suffix
    # Exact 40% multi-turn via deterministic slot pattern.
    is_multi = ((slot_index * 7 + 3) % 10) < 4
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_1},
        {"role": "assistant", "content": compact_json(answer_1)},
    ]
    if is_multi:
        follow_prompt, answer_2 = _make_followup(rng, answer_1, family)
        answer_2 = rotate_keys(answer_2, rng)
        messages.append({"role": "user", "content": follow_prompt})
        messages.append({"role": "assistant", "content": compact_json(answer_2)})
    gold = messages[-1]["content"]
    prefix = "train" if split == "train" else "val"
    ex = {
        "id": f"{prefix}-{slot_index + 1:06d}",
        "split": split,
        "task_family": family,
        "multi_turn": bool(is_multi),
        "turns": len([m for m in messages if m["role"] == "assistant"]),
        "source": SOURCE_TAG,
        "license": LICENSE,
        "seed": seed,
        "messages": messages,
        "gold": gold,
    }
    return ex


# --------------------------------------------------------------------------- #
# Dedup / hygiene
# --------------------------------------------------------------------------- #

_WORD_RE = re.compile(r"[a-z0-9_]+")


def normalized_words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def normalized_full_text(ex: Dict[str, Any]) -> str:
    return " ".join(normalized_words(" ".join(m["content"] for m in ex["messages"])))


def shingles(text: str, k: int = 5) -> Set[Tuple[str, ...]]:
    words = normalized_words(text)
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: Set[Any], b: Set[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


class NearDupIndex:
    def __init__(self, threshold: float = 0.8, k: int = 5):
        self.threshold = threshold
        self.k = k
        self.shingle_sets: List[Set[Tuple[str, ...]]] = []
        self.inverted: Dict[Tuple[str, ...], List[int]] = {}
        self.exact_hashes: Set[str] = set()
        self.normalized_texts: Set[str] = set()

    def check(self, ex: Dict[str, Any], base_index: Optional["NearDupIndex"] = None, k: Optional[int] = None) -> Tuple[bool, float, str]:
        """Check duplicate status without mutating the index."""
        idx = base_index if base_index is not None else self
        kk = k or idx.k
        full_norm = normalized_full_text(ex)
        h = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
        if full_norm in idx.normalized_texts:
            return True, 1.0, "exact_normalized_text"
        sh = shingles(" ".join(m["content"] for m in ex["messages"]), kk)
        candidate_ids: Set[int] = set()
        for s in sh:
            ids = idx.inverted.get(s)
            if ids:
                candidate_ids.update(ids)
        max_j = 0.0
        for cid in candidate_ids:
            j = jaccard(sh, idx.shingle_sets[cid])
            if j > max_j:
                max_j = j
            if j >= idx.threshold:
                return True, j, f"near_duplicate_vs_{cid}"
        return False, max_j, "unique"

    def add(self, ex: Dict[str, Any], k: Optional[int] = None) -> None:
        kk = k or self.k
        full_norm = normalized_full_text(ex)
        h = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
        sh = shingles(" ".join(m["content"] for m in ex["messages"]), kk)
        idx = len(self.shingle_sets)
        self.shingle_sets.append(sh)
        self.exact_hashes.add(h)
        self.normalized_texts.add(full_norm)
        for s in sh:
            self.inverted.setdefault(s, []).append(idx)

    def check_and_add(self, ex: Dict[str, Any]) -> Tuple[bool, float, str]:
        is_dup, max_j, reason = self.check(ex)
        if is_dup:
            return True, max_j, reason
        self.add(ex)
        return False, max_j, "unique"


def build_dataset(seed: int = 42, train_size: int = 2500, val_size: int = 300, near_dup_threshold: float = 0.8):
    """Build deduplicated deterministic train/val splits."""
    train_index = NearDupIndex(threshold=near_dup_threshold)
    val_index = NearDupIndex(threshold=near_dup_threshold)
    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    skipped_train_dups = 0
    skipped_val_dups = 0
    max_val_train_jaccard = 0.0
    # Build train split.
    train_attempt = 0
    while len(train) < train_size:
        slot = len(train)
        ex = generate_example(slot, "train", seed=seed, attempt=train_attempt)
        is_dup, _, _ = train_index.check_and_add(ex)
        if is_dup:
            skipped_train_dups += 1
            train_attempt += 1
            continue
        train.append(ex)
        train_attempt = 0
    # Build val split; reject any candidate that is exact/near duplicate vs train
    # and exact/near duplicate inside val. Also keep gold labels disjoint between
    # splits so train ∩ val = ∅ holds for both examples and answer strings.
    train_golds = {r["gold"] for r in train}
    val_golds: Set[str] = set()
    val_attempt = 0
    while len(val) < val_size:
        slot = len(val)
        ex = generate_example(slot, "val", seed=seed + 100003, attempt=val_attempt)
        ex["id"] = f"val-{slot + 1:06d}"
        if ex["gold"] in train_golds or ex["gold"] in val_golds:
            skipped_val_dups += 1
            val_attempt += 1
            continue
        dup_train, max_j_train, _ = train_index.check(ex)
        if max_j_train > max_val_train_jaccard:
            max_val_train_jaccard = max_j_train
        if dup_train:
            skipped_val_dups += 1
            val_attempt += 1
            continue
        dup_val, _, _ = val_index.check(ex)
        if dup_val:
            skipped_val_dups += 1
            val_attempt += 1
            continue
        val_index.add(ex)
        val.append(ex)
        val_golds.add(ex["gold"])
        val_attempt = 0
    # Final cross split near-dup proof using a fresh comparison over all val vs train.
    for ex in val:
        is_dup, max_j, _ = train_index.check(ex)
        if max_j > max_val_train_jaccard:
            max_val_train_jaccard = max_j
        if is_dup:
            raise RuntimeError(f"Val example {ex['id']} duplicates train despite filtering")
    stats = {
        "skipped_train_dups": skipped_train_dups,
        "skipped_val_dups": skipped_val_dups,
        "max_val_train_jaccard": round(max_val_train_jaccard, 6),
        "near_dup_threshold": near_dup_threshold,
    }
    return train, val, stats


def dataset_provenance(seed: int = 42, train_size: int = 2500, val_size: int = 300) -> Dict[str, Any]:
    return {
        "experiment": EXPERIMENT_ID,
        "source": SOURCE_TAG,
        "license": LICENSE,
        "seed": seed,
        "train_size": train_size,
        "val_size": val_size,
        "origin": "Original synthetic technical JSON/tool-extraction dataset generated deterministically by exp-04 src/01_prepare_and_audit_data.py; no third-party corpus, no user data.",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "EXP-04 Lab IA Local SLM suite (UCAB Applied AI) synthetic generator",
        "task_families": [f[0] for f in FAMILIES],
    }


if __name__ == "__main__":
    # quick self-test generation counts
    tr, va, st = build_dataset()
    print(len(tr), len(va), st)
    print(json.dumps(tr[0], ensure_ascii=False)[:500])
    print(json.dumps(va[0], ensure_ascii=False)[:500])
