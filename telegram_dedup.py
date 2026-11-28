"""Persistent, per-match Telegram deduplication using semantic prediction fields.

Only SHA-256 identifiers/signatures and delivery progress are stored in the
public repository. Prediction rows and the private SQLite database are never
persisted here. Both notification workflows share one GitHub Actions
concurrency group, so state transitions are serialized across scheduled runs.
"""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

STATE_PATH = Path(os.getenv("TELEGRAM_STATE_PATH", "reports/telegram_prediction_state.json"))

# Kept unchanged for a safe migration from the previous table-level v2 digest.
LEGACY_NUMERIC_FIELDS = {
    "prob_home", "prob_draw", "prob_away",
    "market_prob_home", "market_prob_draw", "market_prob_away",
    "over_1_5", "over_2_5", "over_3_5", "btts_yes",
}
LEGACY_EXPECTED_GOAL_FIELDS = {"lambda_home", "lambda_away"}
LEGACY_TEXT_FIELDS = (
    "competition_name", "match_name", "kickoff_utc",
    "prediction", "prediction_1x2", "action_status",
    "market_status", "comparison_status", "model_status",
    "validation_status", "calibration_status",
    "history_quality", "goal_model_status",
    "market_movement_status", "market_movement_pattern",
)

# Fields that change the rendered prediction block. Technical timestamps,
# run IDs, row order, training counts and news-search metadata are excluded.
NUMERIC_FIELDS = {
    "prob_home", "prob_draw", "prob_away",
    "market_prob_home", "market_prob_draw", "market_prob_away",
    "over_1_5", "over_2_5", "over_3_5", "btts_yes",
}
EXPECTED_GOAL_FIELDS = {"lambda_home", "lambda_away"}
SEMANTIC_TEXT_FIELDS = (
    "competition_name", "match_name", "kickoff_utc", "prediction",
    "consensus_method", "action_status", "market_status",
    "model_status", "validation_status", "calibration_status",
    "history_quality", "market_movement_status", "market_movement_pattern",
)


def _text(value):
    return str(value or "").strip()


def _number(value, digits=3):
    if value in (None, ""):
        return None
    try:
        # Probabilities are displayed to 0.1 percentage point; expected goals
        # are displayed to 0.01 goal. Match the signature to visible precision.
        return round(float(value), digits)
    except (TypeError, ValueError):
        return _text(value)


def _match_key(row):
    match_id = _text(row.get("match_id"))
    if match_id:
        return match_id
    return "|".join((
        _text(row.get("competition_name")),
        _text(row.get("match_name")),
        _text(row.get("kickoff_utc")),
    )).casefold()


def _market_key(row):
    for field in ("market_id", "market_key", "prediction_market", "market_type"):
        value = _text(row.get(field))
        if value:
            return value.casefold()
    # todays_sample_predictions.csv currently has one composite prediction
    # row per fixture: 1X2 plus its displayed goal-market estimates.
    return "1x2"


def _state_match_key(source_key, row):
    identity = "\0".join((str(source_key), _match_key(row), _market_key(row)))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _normalize_kickoff(value):
    try:
        stamp = datetime.fromisoformat(_text(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        return _text(value)


def canonical_prediction_table(rows):
    """Legacy table canonicalization, retained only to verify v2 migration."""
    canonical = []
    for row in rows:
        item = {"match_key": _match_key(row)}
        for field in LEGACY_TEXT_FIELDS:
            value = row.get(field)
            if field == "prediction":
                value = value or row.get("prediction_1x2")
            if field == "kickoff_utc":
                value = _normalize_kickoff(value)
            item[field] = _text(value)
        for field in LEGACY_NUMERIC_FIELDS:
            item[field] = _number(row.get(field))
        for field in LEGACY_EXPECTED_GOAL_FIELDS:
            item[field] = _number(row.get(field), digits=2)
        edge = row.get("max_abs_edge_pp")
        try:
            item["max_abs_edge_pp"] = round(float(edge), 1) if edge not in (None, "") else None
        except (TypeError, ValueError):
            item["max_abs_edge_pp"] = _text(edge)
        canonical.append(item)
    canonical.sort(key=lambda item: item["match_key"])
    return canonical


def canonical_prediction_row(row):
    """Return only the normalized semantic fields shown in one prediction block."""
    item = {
        "match_key": _match_key(row),
        "market_key": _market_key(row),
    }
    for field in SEMANTIC_TEXT_FIELDS:
        value = row.get(field)
        if field == "prediction":
            value = value or row.get("prediction_1x2")
        if field == "kickoff_utc":
            value = _normalize_kickoff(value)
        if field == "market_movement_status" and _text(value) == "NO_DATA":
            value = ""
        if field == "market_movement_pattern" and _text(row.get("market_movement_status")) == "NO_DATA":
            value = ""
        item[field] = _text(value)
    for field in NUMERIC_FIELDS:
        item[field] = _number(row.get(field))
    for field in EXPECTED_GOAL_FIELDS:
        item[field] = _number(row.get(field), digits=2)
    edge = row.get("max_abs_edge_pp")
    try:
        item["max_abs_edge_pp"] = round(float(edge), 1) if edge not in (None, "") else None
    except (TypeError, ValueError):
        item["max_abs_edge_pp"] = _text(edge)
    return item


def _signature(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_legacy_entry(entry):
    if not isinstance(entry, dict) or not entry.get("signature"):
        raise RuntimeError("Entrée historique Telegram invalide; envoi bloqué par sécurité.")
    try:
        match_count = max(0, int(entry.get("match_count", len(entry.get("predictions", [])))))
    except (TypeError, ValueError, OverflowError):
        match_count = 0
    return {
        "signature": str(entry["signature"]),
        "match_count": match_count,
        "sent_at_utc": str(entry.get("sent_at_utc") or ""),
    }


def _safe_pending_entry(entry):
    if not isinstance(entry, dict) or not entry.get("signature"):
        raise RuntimeError("Entrée pending Telegram invalide; envoi bloqué par sécurité.")
    sent_parts = entry.get("sent_parts", [])
    if not isinstance(sent_parts, list) or any(
        not isinstance(index, int) or index < 0 for index in sent_parts
    ):
        raise RuntimeError("Progression pending Telegram invalide; envoi bloqué par sécurité.")
    try:
        total_parts = max(0, int(entry.get("total_parts", 0)))
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError("Nombre de messages pending Telegram invalide; envoi bloqué par sécurité.") from None
    return {
        "signature": str(entry["signature"]),
        "sent_parts": sorted(set(sent_parts)),
        "total_parts": total_parts,
    }


def load_state(path=STATE_PATH, commit_to_git=None):
    """Load v3 per-match state; preserve legacy v2 digests until safely reconciled."""
    path = Path(path)
    if not path.exists():
        return {
            "version": 3, "matches": {}, "pending": {},
            "legacy_sources": {}, "legacy_pending": {},
        }
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"État anti-doublon Telegram illisible : {type(exc).__name__}.") from None

    if not isinstance(state, dict):
        raise RuntimeError("Format de l'état anti-doublon Telegram non reconnu; envoi bloqué par sécurité.")

    version = state.get("version")
    if version == 3:
        maps = ("matches", "pending", "legacy_sources", "legacy_pending")
        if any(not isinstance(state.get(name, {}), dict) for name in maps):
            raise RuntimeError("Structure de l'état Telegram invalide; envoi bloqué par sécurité.")
        matches = {}
        for match_key, entry in state.get("matches", {}).items():
            if not isinstance(entry, dict) or not entry.get("signature"):
                raise RuntimeError("Signature de match Telegram invalide; envoi bloqué par sécurité.")
            matches[str(match_key)] = {
                "signature": str(entry["signature"]),
                "sent_at_utc": str(entry.get("sent_at_utc") or ""),
            }
        pending = {
            str(key): {
                **_safe_pending_entry(entry),
                "match_keys": list(entry.get("match_keys", [])),
            }
            for key, entry in state.get("pending", {}).items()
        }
        for entry in pending.values():
            if not entry["match_keys"] or any(not isinstance(key, str) for key in entry["match_keys"]):
                raise RuntimeError("Identifiants pending Telegram invalides; envoi bloqué par sécurité.")
        legacy_sources = {
            str(key): _safe_legacy_entry(entry)
            for key, entry in state.get("legacy_sources", {}).items()
        }
        legacy_pending = {
            str(key): _safe_pending_entry(entry)
            for key, entry in state.get("legacy_pending", {}).items()
        }
        normalized = {
            "version": 3, "matches": matches, "pending": pending,
            "legacy_sources": legacy_sources, "legacy_pending": legacy_pending,
        }
        if normalized != state:
            save_state(normalized, path, commit_to_git=commit_to_git)
        return normalized

    if version not in (1, 2) or not isinstance(state.get("sources"), dict):
        raise RuntimeError("Version de l'état anti-doublon Telegram non reconnue; envoi bloqué par sécurité.")

    matches = {}
    legacy_sources = {}
    for source_key, raw_entry in state["sources"].items():
        entry = _safe_legacy_entry(raw_entry)
        predictions = raw_entry.get("predictions") if isinstance(raw_entry, dict) else None
        if isinstance(predictions, list) and predictions:
            for prediction in predictions:
                if not isinstance(prediction, dict):
                    raise RuntimeError("Ancienne prédiction Telegram invalide; envoi bloqué par sécurité.")
                row = dict(prediction)
                if row.get("match_key"):
                    row["match_id"] = row["match_key"]
                key = _state_match_key(source_key, row)
                matches[key] = {
                    "signature": _signature(canonical_prediction_row(row)),
                    "sent_at_utc": entry["sent_at_utc"],
                }
        else:
            legacy_sources[str(source_key)] = entry

    raw_pending = state.get("pending", {})
    if not isinstance(raw_pending, dict):
        raise RuntimeError("État pending Telegram invalide; envoi bloqué par sécurité.")
    legacy_pending = {
        str(key): _safe_pending_entry(entry)
        for key, entry in raw_pending.items()
    }
    normalized = {
        "version": 3, "matches": matches, "pending": {},
        "legacy_sources": legacy_sources, "legacy_pending": legacy_pending,
    }
    save_state(normalized, path, commit_to_git=commit_to_git)
    return normalized


def save_state(state, path=STATE_PATH, commit_to_git=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)

    if commit_to_git is None:
        commit_to_git = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    if commit_to_git:
        relative_path = path.as_posix()
        try:
            subprocess.run(["git", "config", "user.name", "github-actions[bot]"],
                           check=True, capture_output=True, text=True)
            subprocess.run(["git", "config", "user.email",
                            "41898282+github-actions[bot]@users.noreply.github.com"],
                           check=True, capture_output=True, text=True)
            subprocess.run(["git", "add", "-f", "--", relative_path],
                           check=True, capture_output=True, text=True)
            staged = subprocess.run(["git", "diff", "--cached", "--quiet"],
                                    capture_output=True, text=True)
            if staged.returncode == 0:
                return
            if staged.returncode != 1:
                raise RuntimeError("Impossible de vérifier l'état Git indexé.")
            subprocess.run(["git", "commit", "-m", "Enregistrer l'état anti-doublon Telegram"],
                           check=True, capture_output=True, text=True)

            last_error = ""
            for attempt in range(3):
                pushed = subprocess.run(
                    ["git", "push", "origin", "HEAD:main"],
                    capture_output=True, text=True,
                )
                if pushed.returncode == 0:
                    return
                last_error = (pushed.stderr or pushed.stdout or "").strip()[:180]
                fetched = subprocess.run(
                    ["git", "fetch", "origin", "main"],
                    capture_output=True, text=True,
                )
                if fetched.returncode != 0:
                    last_error = (fetched.stderr or fetched.stdout or last_error).strip()[:180]
                    continue
                rebased = subprocess.run(
                    ["git", "rebase", "origin/main"],
                    capture_output=True, text=True,
                )
                if rebased.returncode != 0:
                    subprocess.run(["git", "rebase", "--abort"],
                                   capture_output=True, text=True)
                    last_error = (rebased.stderr or rebased.stdout or "conflit pendant le rebase").strip()[:180]
                    break

            suffix = f" Détail : {last_error}" if last_error else ""
            raise RuntimeError(
                "Envoi effectué mais persistance Git de l'état Telegram échouée après 3 tentatives." + suffix
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()[:180]
            suffix = f" Détail : {detail}" if detail else ""
            raise RuntimeError("Envoi effectué mais persistance Git de l'état Telegram échouée." + suffix) from None


def _send_group(items, token, chat_id, run_url, source_key, kind,
                message_builder, sender, state, state_path, commit_to_git):
    rows = [item[0] for item in items]
    match_keys = [item[1] for item in items]
    batch_signature = _signature([
        {"match_key_hash": item[1], "prediction_signature": item[2]}
        for item in items
    ])
    pending_key = f"{source_key}::{kind}"
    messages = message_builder(rows, run_url, revision=(kind == "revision"))
    if isinstance(messages, str):
        messages = [messages]
    if not messages:
        raise RuntimeError("Le générateur Telegram n'a produit aucun message.")

    pending = state["pending"].get(pending_key)
    if pending:
        if pending.get("signature") != batch_signature or pending.get("match_keys") != match_keys:
            raise RuntimeError(
                "Une notification Telegram précédente est incomplète et son contenu a changé; "
                "état pending conservé, nouvel envoi bloqué."
            )
        if pending.get("total_parts") != len(messages):
            raise RuntimeError(
                "Le découpage de la notification Telegram incomplète a changé; "
                "état pending conservé, nouvel envoi bloqué."
            )
        sent_parts = set(pending.get("sent_parts", []))
    else:
        state["pending"][pending_key] = {
            "signature": batch_signature,
            "match_keys": match_keys,
            "sent_parts": [],
            "total_parts": len(messages),
        }
        save_state(state, state_path, commit_to_git=commit_to_git)
        sent_parts = set()

    for index, message in enumerate(messages):
        if index in sent_parts:
            continue
        result = sender(message, token, chat_id)
        if result is False:
            raise RuntimeError("Telegram n'a pas confirmé l'envoi du message.")
        sent_parts.add(index)
        state["pending"][pending_key]["sent_parts"] = sorted(sent_parts)
        save_state(state, state_path, commit_to_git=commit_to_git)

    sent_at = datetime.now(timezone.utc).isoformat()
    for row, match_key, signature in items:
        state["matches"][match_key] = {
            "signature": signature,
            "sent_at_utc": sent_at,
        }
    state["pending"].pop(pending_key, None)
    save_state(state, state_path, commit_to_git=commit_to_git)
    return len(messages)


def process_predictions(rows, token, chat_id, run_url, source_key,
                        message_builder, sender, state_path=STATE_PATH,
                        commit_to_git=None):
    """Send only new/changed match-market rows and persist after Telegram success."""
    if not rows:
        return {"status": "NO_VALID_PREDICTIONS", "sent": False}

    prepared = []
    seen = set()
    for row in rows:
        match_key = _state_match_key(source_key, row)
        if match_key in seen:
            raise RuntimeError(
                "Plusieurs lignes partagent le même identifiant match/marché; "
                "envoi bloqué pour éviter un écrasement silencieux."
            )
        seen.add(match_key)
        prepared.append((row, match_key, _signature(canonical_prediction_row(row))))
    prepared.sort(key=lambda item: item[1])

    state = load_state(state_path, commit_to_git=commit_to_git)

    if source_key in state["legacy_pending"]:
        return {
            "status": "MIGRATION_REVIEW_REQUIRED",
            "sent": False,
            "matches": len(rows),
            "reason": "Une ancienne notification de tableau est incomplète; sa progression ne peut pas être attribuée à chaque match.",
        }

    legacy = state["legacy_sources"].get(source_key)
    if legacy:
        current_signature = _signature(canonical_prediction_table(rows))
        if current_signature != legacy["signature"]:
            return {
                "status": "MIGRATION_REVIEW_REQUIRED",
                "sent": False,
                "matches": len(rows),
                "reason": "L'ancien état ne contient qu'une empreinte globale; les matchs modifiés ne peuvent pas être identifiés sans risque de doublon.",
            }
        sent_at = legacy["sent_at_utc"]
        for _row, match_key, signature in prepared:
            state["matches"][match_key] = {
                "signature": signature,
                "sent_at_utc": sent_at,
            }
        state["legacy_sources"].pop(source_key, None)
        save_state(state, state_path, commit_to_git=commit_to_git)
        return {
            "status": "LEGACY_STATE_MIGRATED_UNCHANGED",
            "sent": False,
            "matches": len(rows),
        }

    groups = {"first": [], "revision": []}
    unchanged = 0
    for item in prepared:
        previous = state["matches"].get(item[1])
        if previous and previous.get("signature") == item[2]:
            unchanged += 1
        else:
            groups["revision" if previous else "first"].append(item)

    prefix = f"{source_key}::"
    pending_ids = [
        key for key in state["pending"]
        if key.startswith(prefix)
    ]
    messages_sent = 0
    # Resume an interrupted batch before processing any other changes.
    for pending_id in pending_ids:
        kind = pending_id[len(prefix):]
        if kind not in groups or not groups[kind]:
            raise RuntimeError(
                "Une notification Telegram pending n'a plus de correspondance dans l'échantillon actuel; "
                "état conservé et envoi bloqué."
            )
        messages_sent += _send_group(
            groups[kind], token, chat_id, run_url, source_key, kind,
            message_builder, sender, state, state_path, commit_to_git,
        )
        groups[kind] = []

    first_count = len(groups["first"])
    revision_count = len(groups["revision"])
    for kind in ("first", "revision"):
        if groups[kind]:
            messages_sent += _send_group(
                groups[kind], token, chat_id, run_url, source_key, kind,
                message_builder, sender, state, state_path, commit_to_git,
            )

    sent_matches = first_count + revision_count
    if not sent_matches:
        return {
            "status": "UNCHANGED_SKIPPED",
            "sent": False,
            "matches": len(rows),
            "unchanged_matches": unchanged,
        }
    if first_count and revision_count:
        status = "MIXED_UPDATES_SENT"
    elif revision_count:
        status = "REVISION_SENT"
    else:
        status = "FIRST_TABLE_SENT"
    return {
        "status": status,
        "sent": True,
        "matches": sent_matches,
        "new_matches": first_count,
        "revised_matches": revision_count,
        "unchanged_matches": unchanged,
        "messages": messages_sent,
    }
