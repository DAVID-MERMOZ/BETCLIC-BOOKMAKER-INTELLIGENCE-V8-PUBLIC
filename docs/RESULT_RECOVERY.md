# Conservative result-recovery procedure

This document describes the workflow for recovering results for existing pre-match
predictions. It does not authorize retroactive prediction creation or automatic
confirmation of uncertain fixtures.

## Eligibility

- A prediction must have been recorded before its fixture kickoff.
- A fixture whose kickoff has passed is only a recovery candidate; it is not
  assumed to be finished.
- Live, postponed, abandoned, rescheduled, conflicting, or identity-inconsistent
  fixtures remain unresolved until their status and identity are established.
- Existing predictions are never recreated after kickoff.

## Matching and evidence

- Provider-based candidates retain strict team and kickoff checks. The
  conservative reconciliation gate is at least 0.95 similarity for both teams
  and no more than six hours of kickoff difference.
- Exact fixture identity, competition/date context, and home/away orientation
  must be checked. A reversed source orientation must be explicitly normalized
  to the Betclic fixture orientation and documented in the private notes.
- Two independent result sources should agree on the final score. Official
  league/federation/club sources are preferred, with an independent result
  provider used as corroboration.
- A score conflict, uncertain team identity, or unsupported date is never
  resolved by guessing or by lowering thresholds.
- For standard football 1X2 and goal markets, use the score at the end of
  regulation time. Do not substitute an after-extra-time score unless the
  market's settlement rules explicitly require it.

## Private validation and persistence

- Row-level match names, candidate IDs, provider IDs, scores, and source notes
  remain in the private validation repository.
- Manual confirmations must be marked with `validated_by=manual_source_review`
  and include source URLs and the reason for any score-orientation conversion.
- The normal validation step applies confirmed rows to the private database.
  The prediction reconciliation step then evaluates only existing pre-match
  snapshots and never overwrites an existing evaluation.
- Public workflow artifacts may contain aggregate counters and diagnostics,
  but must not expose the private database or the row-level validation registry.

## Use in historical training

- A manually source-confirmed result may contribute to later team-form history and
  chronological model training only when its validation link is `CONFIRMED`, `validated_by=manual_source_review`, contains at least two source URLs, and matches the canonical Betclic fixture ID, exact fixture name, and kickoff.
- Provider and manual scores are merged only when they agree. Any score conflict excludes the fixture from the training dataset.
- These final scores may be used as historical labels/features for later fixtures; they do not create a missing pre-match prediction and do not count as a prediction-performance sample by themselves.
- The automated provider similarity threshold remains unchanged. Manual inclusion is an exact-ID, human-reviewed exception with source provenance.

## Progress metrics

Keep these measures separate:
- unique fixtures with verified results;
- unique fixtures with a valid pre-match prediction;
- unique fixtures with both a valid pre-match prediction and a verified result;
- prediction snapshots and evaluated prediction snapshots;
- unresolved past predictions awaiting result confirmation;
- upcoming fixtures with valid pre-match predictions.

A match is counted once per unique fixture, not once per odds or prediction
snapshot. The 2,000-match target should use unique fixtures with a valid
pre-match prediction and a verified final result.
