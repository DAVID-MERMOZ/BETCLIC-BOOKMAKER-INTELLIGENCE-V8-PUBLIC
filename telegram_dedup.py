"""Persistent Telegram deduplication by stable match/market key.

Only SHA-256 keys and semantic signatures are persisted in the public repository.
GitHub Actions serializes the main and pilot workflows; the last-sent reference
is advanced only after Telegram confirms each message.
"""
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

STATE_PATH = Path(os.getenv("TELEGRAM_STATE_PATH", "reports/telegram_prediction_state.json"))

# Only fields that represent prediction content are compared. Timestamps,
# workflow IDs, CSV order, snapshot age and training metadata are excluded.
NUMERIC_FIELDS = {
    "prob_home", "prob_draw", "prob_away",
    "market_prob_home", "market_prob_draw", "market_prob_away",
    "over_1_5", "over_2_5", "over_3_5", "btts_yes",
}
EXPECTED_GOAL_FIELDS = {"lambda_home", "lambda_away"}
TEXT_FIELDS = (
    "competition_name", "match_name", "kickoff_utc",
    "prediction", "prediction_1x2", "action_status",
    "market_status", "comparison_status", "model_status", "consensus_method",
    "validation_status", "calibration_status",
    "history_quality", "goal_model_status",
    "market_movement_status", "market_movement_pattern",
)


def _text(value):
    return str(value or "").strip()


def _number(value, digits=3):
    if value in (None, ""):
        return None
    try:
        number = float(value)
        if not math.isfinite(number):
            return _text(value)
        # Probabilities are displayed to 0.1 percentage point; expected goals
        # are displayed to 0.01 goal. Compare at the visible precision.
        return round(number, digits)
    except (TypeError, ValueError, OverflowError):
        return _text(value)


def _match_key(row):
    explicit = _text(row.get("match_key"))
    if explicit:
        return explicit
    match_id = _text(row.get("match_id"))
    if match_id:
        return match_id
    return "|".join((
        _text(row.get("competition_name")),
        _text(row.get("match_name")),
        _text(row.get("kickoff_utc")),
    )).casefold()


def _market_key(row):
    value = row.get("market_id") or row.get("market_name") or row.get("market_key")
    return _text(value).casefold() or "prediction_bundle"


def _canonical_item(row, include_market_key=True):
    item = {"match_key": _match_key(row)}
    if include_market_key:
        item["market_key"] = _market_key(row)
    for field in TEXT_FIELDS:
        value = row.get(field)
        if field == "prediction":
            value = value or row.get("prediction_1x2")
        if field == "kickoff_utc":
            try:
                stamp = datetime.fromisoformat(_text(value).replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                value = stamp.astimezone(timezone.utc).isoformat()
            except (TypeError, ValueError, OverflowError):
                value = _text(value)
        item[field] = _text(value)
    for field in NUMERIC_FIELDS:
        item[field] = _number(row.get(field))
    for field in EXPECTED_GOAL_FIELDS:
        item[field] = _number(row.get(field), digits=2)
    edge = row.get("max_abs_edge_pp")
    try:
        item["max_abs_edge_pp"] = (
            round(float(edge), 1) if edge not in (None, "") else None
        )
    except (TypeError, ValueError, OverflowError):
        item["max_abs_edge_pp"] = _text(edge)
    return item


def canonical_prediction_table(rows):
    """Stable table representation; market identity is separate from row order."""
    canonical = [_canonical_item(row) for row in rows]
    canonical.sort(key=lambda item: (item["match_key"], item["market_key"]))
    return canonical


def _signature(canonical):
    payload = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _legacy_table_signature(rows):
    """Reproduce the v1/v2 table hash so migration never resends an unchanged table."""
    canonical = [_canonical_item(row, include_market_key=False) for row in rows]
    canonical.sort(key=lambda item: item["match_key"])
    return _signature(canonical)


def _key_hash(item):
    key = item["match_key"] + "\0" + item["market_key"]
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def canonical_prediction_entries(rows):
    entries = []
    seen = set()
    for row in rows:
        canonical = _canonical_item(row)
        key_hash = _key_hash(canonical)
        if key_hash in seen:
            raise RuntimeError(
                "Plusieurs lignes Telegram partagent le même identifiant stable match/marché."
            )
        seen.add(key_hash)
        entries.append({
            "key_hash": key_hash,
            "signature": _signature([canonical]),
            "canonical": canonical,
            "row": row,
        })
    entries.sort(key=lambda entry: (
        entry["canonical"]["match_key"], entry["canonical"]["market_key"]
    ))
    return entries


def _updates_signature(updates):
    payload = [
        {"key": key, "signature": signature}
        for key, signature in sorted(updates.items())
    ]
    return _signature(payload)


def load_state(path=STATE_PATH):
    """Load v3 per-match/market state and safely retain v1/v2 legacy hashes."""
    path = Path(path)
    if not path.exists():
        return {
            "version": 3, "sources": {}, "pending": {}, "quarantined": [],
            "_needs_persist": False,
        }
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"État anti-doublon Telegram illisible : {type(exc).__name__}."
        ) from None
    if (not isinstance(state, dict)
            or not isinstance(state.get("sources"), dict)
            or state.get("version") not in (1, 2, 3)):
        raise RuntimeError(
            "Format de l'état anti-doublon Telegram non reconnu; envoi bloqué par sécurité."
        )

    sources = {}
    for source_key, entry in state["sources"].items():
        if not isinstance(entry, dict):
            raise RuntimeError(
                "Entrée de l'état anti-doublon Telegram invalide; envoi bloqué par sécurité."
            )
        predictions = {}
        legacy_signature = None
        if state["version"] == 3 and isinstance(entry.get("predictions"), dict):
            for key_hash, signature in entry["predictions"].items():
                if not isinstance(key_hash, str) or not isinstance(signature, str):
                    raise RuntimeError(
                        "Signature de prédiction Telegram invalide; envoi bloqué par sécurité."
                    )
                predictions[key_hash] = signature
            legacy_signature = entry.get("legacy_signature")
        else:
            signature = entry.get("signature")
            if not signature:
                raise RuntimeError(
                    "Signature Telegram absente; envoi bloqué par sécurité."
                )
            legacy_signature = str(signature)

        try:
            match_count = max(
                0, int(entry.get("match_count", len(predictions)))
            )
        except (TypeError, ValueError, OverflowError):
            match_count = len(predictions)
        normalized_entry = {
            "predictions": predictions,
            "match_count": match_count,
            "sent_at_utc": str(entry.get("sent_at_utc") or ""),
        }
        if legacy_signature:
            normalized_entry["legacy_signature"] = str(legacy_signature)
        sources[str(source_key)] = normalized_entry

    raw_pending = state.get("pending", {})
    if not isinstance(raw_pending, dict):
        raise RuntimeError(
            "État pending Telegram invalide; envoi bloqué par sécurité."
        )
    pending_state = {}
    for source_key, entry in raw_pending.items():
        if not isinstance(entry, dict) or not entry.get("signature"):
            raise RuntimeError(
                "Entrée pending Telegram invalide; envoi bloqué par sécurité."
            )
        sent_parts = entry.get("sent_parts", [])
        uncertain_parts = entry.get("uncertain_parts", [])
        attempting_parts = entry.get("attempting_parts", [])
        for indexes in (sent_parts, uncertain_parts, attempting_parts):
            if not isinstance(indexes, list) or any(
                not isinstance(index, int) or index < 0 for index in indexes
            ):
                raise RuntimeError(
                    "Progression pending Telegram invalide; envoi bloqué par sécurité."
                )
        if (set(sent_parts) & set(uncertain_parts)
                or set(sent_parts) & set(attempting_parts)
                or set(uncertain_parts) & set(attempting_parts)):
            raise RuntimeError(
                "États de parties Telegram contradictoires; envoi bloqué par sécurité."
            )
        try:
            total_parts = max(0, int(entry.get("total_parts", 0)))
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(
                "Nombre de messages pending Telegram invalide; envoi bloqué par sécurité."
            ) from None
        # Old V3 states did not persist an in-flight/uncertain marker. Any
        # unconfirmed part from such a state is ambiguous and must not be replayed.
        legacy_delivery_tracking = (
            "uncertain_parts" not in entry or "attempting_parts" not in entry
        )
        if legacy_delivery_tracking:
            uncertain_parts = sorted(
                set(uncertain_parts) | (set(range(total_parts)) - set(sent_parts))
            )
        row_signatures = entry.get("row_signatures")
        legacy = not isinstance(row_signatures, dict)
        if legacy:
            row_signatures = {}
        else:
            for key_hash, signature in row_signatures.items():
                if not isinstance(key_hash, str) or not isinstance(signature, str):
                    raise RuntimeError(
                        "Signature pending Telegram invalide; envoi bloqué par sécurité."
                    )
        pending_state[str(source_key)] = {
            "signature": str(entry["signature"]),
            "row_signatures": row_signatures,
            "sent_parts": sorted(set(sent_parts)),
            "uncertain_parts": sorted(set(uncertain_parts)),
            "attempting_parts": sorted(set(attempting_parts)),
            "total_parts": total_parts,
            "revision": (bool(entry["revision"]) if "revision" in entry else None),
            "legacy": legacy,
            "legacy_delivery_tracking": legacy_delivery_tracking,
        }

    raw_quarantined = state.get("quarantined", [])
    if not isinstance(raw_quarantined, list) or any(
        not isinstance(item, dict) for item in raw_quarantined
    ):
        raise RuntimeError(
            "Archive de quarantaine Telegram invalide; envoi bloqué par sécurité."
        )
    quarantined = list(raw_quarantined)

    normalized = {
        "version": 3, "sources": sources, "pending": pending_state,
        "quarantined": quarantined,
    }
    normalized["_needs_persist"] = normalized != state
    return normalized


def save_state(state, path=STATE_PATH, commit_to_git=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    persisted = {key: value for key, value in state.items()
                 if not key.startswith("_")}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(persisted, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)

    if commit_to_git is None:
        commit_to_git = os.getenv("GITHUB_ACTIONS", "").lower() == "true"
    if commit_to_git:
        relative_path = path.as_posix()
        try:
            subprocess.run(
                ["git", "config", "user.name", "github-actions[bot]"],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                ["git", "config", "user.email",
                 "41898282+github-actions[bot]@users.noreply.github.com"],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                ["git", "add", "-f", "--", relative_path],
                check=True, capture_output=True, text=True,
            )
            staged = subprocess.run(
                ["git", "diff", "--cached", "--quiet"],
                capture_output=True, text=True,
            )
            if staged.returncode == 0:
                return
            if staged.returncode != 1:
                raise RuntimeError("Impossible de vérifier l'état Git indexé.")
            subprocess.run(
                ["git", "commit", "-m", "Enregistrer l'état anti-doublon Telegram"],
                check=True, capture_output=True, text=True,
            )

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
                    last_error = (
                        fetched.stderr or fetched.stdout or last_error
                    ).strip()[:180]
                    continue
                rebased = subprocess.run(
                    ["git", "rebase", "origin/main"],
                    capture_output=True, text=True,
                )
                if rebased.returncode != 0:
                    subprocess.run(
                        ["git", "rebase", "--abort"],
                        capture_output=True, text=True,
                    )
                    last_error = (
                        rebased.stderr or rebased.stdout
                        or "conflit pendant le rebase"
                    ).strip()[:180]
                    break
            suffix = f" Détail : {last_error}" if last_error else ""
            raise RuntimeError(
                "Envoi effectué mais persistance Git de l'état Telegram échouée après 3 tentatives."
                + suffix
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()[:180]
            suffix = f" Détail : {detail}" if detail else ""
            raise RuntimeError(
                "Envoi effectué mais persistance Git de l'état Telegram échouée."
                + suffix
            ) from None


def _quarantine_pending(state, source_key, pending, previous, reason,
                         state_path, commit_to_git):
    """Archive an obsolete/ambiguous batch and advance its signatures at-most-once."""
    if pending.get("legacy") or not pending.get("row_signatures"):
        raise RuntimeError(
            "Notification Telegram legacy sans signatures par match; "
            "récupération automatique impossible."
        )
    state.setdefault("quarantined", []).append({
        "source": source_key,
        "signature": pending["signature"],
        "row_signatures": dict(pending["row_signatures"]),
        "sent_parts": list(pending.get("sent_parts", [])),
        "uncertain_parts": sorted(set(
            pending.get("uncertain_parts", [])
            + pending.get("attempting_parts", [])
            + [
                index for index in range(pending.get("total_parts", 0))
                if index not in pending.get("sent_parts", [])
            ]
        )),
        "total_parts": pending.get("total_parts", 0),
        "revision": pending.get("revision"),
        "reason": reason,
        "quarantined_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    source = previous or {
        "predictions": {}, "match_count": 0, "sent_at_utc": "",
    }
    source.setdefault("predictions", {}).update(pending["row_signatures"])
    source.pop("legacy_signature", None)
    source["match_count"] = len(source["predictions"])
    state["sources"][source_key] = source
    state["pending"].pop(source_key, None)
    save_state(state, state_path, commit_to_git=commit_to_git)


def process_predictions(rows, token, chat_id, run_url, source_key,
                        message_builder, sender, state_path=STATE_PATH,
                        commit_to_git=None):
    """Send only new/changed match-market rows and persist after Telegram success."""
    if not rows:
        return {"status": "NO_VALID_PREDICTIONS", "sent": False}

    entries = canonical_prediction_entries(rows)
    table_signature = _legacy_table_signature(rows)
    state = load_state(state_path)
    previous = state["sources"].get(source_key)
    pending = state["pending"].get(source_key)
    previous_predictions = (
        previous.get("predictions", {}) if previous else {}
    )

    if pending and pending.get("legacy"):
        if pending["signature"] != table_signature:
            raise RuntimeError(
                "Une notification Telegram précédente est incomplète; "
                "signature différente détectée. État pending conservé et nouvel envoi bloqué."
            )
        changed_entries = entries
        updates = {entry["key_hash"]: entry["signature"] for entry in entries}
        revision = pending.get("revision")
        if revision is None:
            revision = bool(previous and (
                previous.get("legacy_signature") or previous.get("predictions")
            ))
        messages = message_builder(
            [entry["row"] for entry in changed_entries],
            run_url, revision=revision,
        )
    else:
        if previous and previous.get("legacy_signature"):
            if previous["legacy_signature"] == table_signature:
                previous["predictions"] = {
                    entry["key_hash"]: entry["signature"] for entry in entries
                }
                previous.pop("legacy_signature", None)
                previous["match_count"] = len(previous["predictions"])
                state["sources"][source_key] = previous
                save_state(state, state_path, commit_to_git=commit_to_git)
                return {
                    "status": "UNCHANGED_SKIPPED", "sent": False,
                    "matches": len(rows), "migrated": True,
                }
            changed_entries = entries
            revision = True
        else:
            changed_entries = [
                entry for entry in entries
                if previous_predictions.get(entry["key_hash"]) != entry["signature"]
            ]
            if not changed_entries:
                if state.get("_needs_persist"):
                    save_state(state, state_path, commit_to_git=commit_to_git)
                return {
                    "status": "UNCHANGED_SKIPPED", "sent": False,
                    "matches": len(rows),
                }
            revision = any(
                entry["key_hash"] in previous_predictions
                for entry in changed_entries
            )

        updates = {
            entry["key_hash"]: entry["signature"]
            for entry in changed_entries
        }
        update_signature = _updates_signature(updates)
        if pending:
            if (pending["signature"] != update_signature
                    or pending["row_signatures"] != updates):
                _quarantine_pending(
                    state, source_key, pending, previous,
                    "CURRENT_PREDICTIONS_CHANGED_BEFORE_BATCH_COMPLETION",
                    state_path, commit_to_git,
                )
                previous = state["sources"][source_key]
                previous_predictions = previous.get("predictions", {})
                changed_entries = [
                    entry for entry in entries
                    if previous_predictions.get(entry["key_hash"]) != entry["signature"]
                ]
                if not changed_entries:
                    return {
                        "status": "PENDING_QUARANTINED_NO_NEW_CHANGES",
                        "sent": False,
                        "matches": len(rows),
                        "quarantined": len(pending["row_signatures"]),
                    }
                revision = any(
                    entry["key_hash"] in previous_predictions
                    for entry in changed_entries
                )
                updates = {
                    entry["key_hash"]: entry["signature"]
                    for entry in changed_entries
                }
                update_signature = _updates_signature(updates)
                messages = message_builder(
                    [entry["row"] for entry in changed_entries],
                    run_url, revision=revision,
                )
                if isinstance(messages, str):
                    messages = [messages]
                state["pending"][source_key] = {
                    "signature": update_signature,
                    "row_signatures": updates,
                    "sent_parts": [],
                    "uncertain_parts": [],
                    "attempting_parts": [],
                    "total_parts": len(messages),
                    "revision": revision,
                }
                save_state(state, state_path, commit_to_git=commit_to_git)
                pending = state["pending"][source_key]
            else:
                revision = pending["revision"]
                messages = message_builder(
                    [entry["row"] for entry in changed_entries],
                    run_url, revision=revision,
                )
        else:
            messages = message_builder(
                [entry["row"] for entry in changed_entries],
                run_url, revision=revision,
            )
            if isinstance(messages, str):
                messages = [messages]
            state["pending"][source_key] = {
                "signature": update_signature,
                "row_signatures": updates,
                "sent_parts": [],
                "uncertain_parts": [],
                "attempting_parts": [],
                "total_parts": len(messages),
                "revision": revision,
            }
            save_state(state, state_path, commit_to_git=commit_to_git)

    if isinstance(messages, str):
        messages = [messages]
    if pending and len(messages) != pending["total_parts"]:
        _quarantine_pending(
            state, source_key, pending, previous,
            "MESSAGE_PAGINATION_CHANGED_BEFORE_BATCH_COMPLETION",
            state_path, commit_to_git,
        )
        return {
            "status": "PENDING_QUARANTINED_PAGINATION_CHANGED",
            "sent": False,
            "matches": len(rows),
            "quarantined": len(pending.get("row_signatures", {})),
        }
    if not pending:
        pending = state["pending"][source_key]
    sent_parts = set(pending.get("sent_parts", []))
    uncertain_parts = set(pending.get("uncertain_parts", []))
    attempting_parts = set(pending.get("attempting_parts", []))

    # A runner crash after marking a part as attempting is delivery-ambiguous.
    # Never replay it automatically: Telegram sendMessage has no idempotency key.
    if attempting_parts:
        uncertain_parts.update(attempting_parts)
        pending["attempting_parts"] = []
        pending["uncertain_parts"] = sorted(uncertain_parts)
        state["pending"][source_key] = pending
        save_state(state, state_path, commit_to_git=commit_to_git)

    for index, message in enumerate(messages):
        if index in sent_parts or index in uncertain_parts:
            continue
        attempting_parts.add(index)
        pending["attempting_parts"] = sorted(attempting_parts)
        state["pending"][source_key] = pending
        save_state(state, state_path, commit_to_git=commit_to_git)
        try:
            sender(message, token, chat_id)
        except Exception as exc:
            attempting_parts.discard(index)
            # A definite API rejection or a failure before connection is safe to
            # retry: preserve the prior sent reference and leave this part pending.
            # Timeouts, resets and unknown exceptions remain ambiguous and are
            # quarantined to avoid a duplicate Telegram message.
            delivery_uncertain = getattr(exc, "delivery_uncertain", True)
            if delivery_uncertain:
                uncertain_parts.add(index)
            pending["attempting_parts"] = sorted(attempting_parts)
            pending["uncertain_parts"] = sorted(uncertain_parts)
            state["pending"][source_key] = pending
            save_state(state, state_path, commit_to_git=commit_to_git)
            raise
        attempting_parts.discard(index)
        sent_parts.add(index)
        pending["attempting_parts"] = sorted(attempting_parts)
        pending["sent_parts"] = sorted(sent_parts)
        state["pending"][source_key] = pending
        save_state(state, state_path, commit_to_git=commit_to_git)

    source = previous or {
        "predictions": {}, "match_count": 0, "sent_at_utc": "",
    }
    source.setdefault("predictions", {}).update(updates)
    source.pop("legacy_signature", None)
    source["match_count"] = len(source["predictions"])
    source["sent_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["sources"][source_key] = source
    state["pending"].pop(source_key, None)
    if uncertain_parts:
        state.setdefault("quarantined", []).append({
            "source": source_key,
            "signature": pending["signature"],
            "row_signatures": dict(pending.get("row_signatures", {})),
            "sent_parts": sorted(sent_parts),
            "uncertain_parts": sorted(uncertain_parts),
            "total_parts": len(messages),
            "revision": revision,
            "reason": "TELEGRAM_DELIVERY_OUTCOME_AMBIGUOUS_NOT_REPLAYED",
            "quarantined_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    save_state(state, state_path, commit_to_git=commit_to_git)

    if uncertain_parts:
        status = "DELIVERY_UNCERTAIN_SKIPPED"
    elif revision:
        status = "REVISION_SENT"
    elif previous and previous.get("predictions"):
        status = "NEW_PREDICTIONS_SENT"
    else:
        status = "FIRST_TABLE_SENT"
    return {
        "status": status, "sent": bool(sent_parts),
        "matches": len(changed_entries), "messages": len(messages),
        "uncertain_parts": sorted(uncertain_parts),
    }
