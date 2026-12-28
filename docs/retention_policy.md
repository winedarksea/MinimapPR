# The retention policy file

`data/retention_policy.json` (setting `retention_policy_path`) holds the operator's own rules on how long
audio and other files of a detection are kept. Without the file only the retention settings count.
Code: `minimappr/cleanup_policy.py`, `minimappr/cleanup_policy_keys.py`, `load_cleanup_policy` in `minimappr/cleanup_service.py`.

```json
{
  "rules": [
    {
      "id": "keep-coyotes",
      "comment": "until the review is done",
      "priority": 10,
      "match": {"label": "coyote"},
      "actions": {"keep_snippets": true, "keep_artifacts": true}
    }
  ]
}
```

The cleanup and alert recordings read the file each time, so an edit counts at once. The expiry
shown for new detections, and whether their audio is saved at all, follow after a restart.

## Keys

Ages are whole seconds, 0 or more. 0 = keep nothing; more than 100 years counts as 100 years.
Texts are compared without regard to upper and lower case.

**The file**

| Key | Value |
| --- | --- |
| `version` | whole number from 1; 1 if left out |
| `defaults` | object, see below |
| `rules` | list of rules |
| `keep_labels` | earlier form of rules: `{"<label>": {<actions>}}`, each a rule of priority 0 |
| the four keys of `defaults` | earlier form; only read if `defaults` is missing or empty |

At least one of these other than `version` must be there. For no rules, write `{"rules": []}` or remove the file.

**`defaults`**: for detections that no rule matches. The server's own rules per classifier come first.

| Key | Value |
| --- | --- |
| `snippet_max_age_seconds` | age; if left out, the setting `retention_short_seconds` |
| `artifact_max_age_seconds` | age; if left out, the setting `retention_experiment_seconds` |
| `default_snippet_max_age_seconds`, `default_artifact_max_age_seconds` | other names of the two |

**A rule**

| Key | Value |
| --- | --- |
| `id` (or `rule_id`) | text; `rule-<position>` if left out |
| `priority` | whole number, 0 if left out. All matching rules apply from low to high, and the last one to say something wins. The server's own rules have -100 and -99, its rule for alerts 10000 |
| `match` | object; all its keys must fit. Left out or empty: matches everything |
| `actions` | object with at least one action |

**`match`**

| Key | Value |
| --- | --- |
| `label` | the label. The one a person confirmed counts too, but only to keep something longer |
| `classifier` | the model that gave the label, such as `birdnet`, `yamnet`, `drone_head` (the ids of the classifier routing) |
| `retention_tier` | `ephemeral`, `short`, `long`, `experiment`. Files of `config` and `permanent` are never deleted by the policy |
| `trigger_source` | `alert`: an alert belongs to the detection |
| `review_state` | `unreviewed`, `confirmed`, `rejected` |
| `confidence_min`, `confidence_max` | 0 to 1, limits included |
| `birdnet_model_version` | `2.4` or `3.0`; rows without a version count as `2.4` |
| `label_source` | text. No part of the server sets it at present, so a rule with it matches nothing |

**`actions`**

| Key | Value |
| --- | --- |
| `snippet_max_age_seconds` | age of the detection's audio |
| `artifact_max_age_seconds` | age of its other files |
| `keep_snippets`, `keep_artifacts` | `true`: no age limit; `false`: takes back an earlier rule's `true`. Also `"yes"`/`"no"`, `"on"`/`"off"`, `1`/`0` |

**Remarks** may stand anywhere: `comment`, `description`, `note`, and any key that starts with `_`.

## When something is wrong with the file

| | Unknown key | File unreadable or invalid |
| --- | --- | --- |
| Rules | The key is ignored, the rest counts | None of the file's rules count |
| Deletion | Detections with their files, ended tracks, alerts and alert recordings stay | The same |
| New alert recordings | Saved | Saved |
| Where it is said | Log and settings page name each key and its place | Log and settings page name the error |

"Invalid" includes a known key without a value (`null`), the same key twice in one object, and a rule without actions.

As long as the file has any unknown key, no "keep nothing" counts: the ignored key may be the exception.
Rules on speech, zones and `snippet_retention_seconds` = 0 do not depend on the file and always count.

After the repair the cleanup judges what was saved in doubt by the repaired file. That takes several cycles:
each one judges the next `retention_policy_rows_per_cycle` rows. Not everything goes: the audio of a detection
that raised an alert stays for `retention_alert_audio_seconds`, unless a rule with a priority above 10000 says otherwise.

While deletion is held back the disk fills. Alert recordings have two limits that go on working:

- `alert_evidence_clips_per_day`: when the day's number is reached, a new recording with a higher ID
  score replaces the one with the lowest; one with the same or a lower score is not saved.
- `evidence_clip_min_free_megabytes`: with less free space than this, new ones are not saved and old ones stay.

Known limits:

- Audio of ordinary detections has neither: it grows until the file is repaired.
- A label that the file excludes is saved while the file is broken. If it raises alerts with higher ID scores,
  it can use up the day's number and replace other alert recordings, which are then lost for good.

## Changes since 63376bb66 (2026-12-26)

No key was renamed or removed; `rule_id`, which was ignored without a word, now means `id`.
Compare an existing file with this list before a deploy:

| In the file | Before | Now |
| --- | --- | --- |
| Unknown key | ignored without a word | ignored and named; deletion held back |
| `null` for a known key | as if left out (an error in `defaults`) | invalid |
| The same key twice in one object | the last one counted | invalid |
| `{}`, or only `version` | no rules | invalid |
| Rule or `keep_labels` entry without actions | did nothing | invalid |
| `true`/`false` as an age | 1 or 0 seconds | invalid |
| Age over 100 years, `Infinity` | overflow or error | 100 years |
| `NaN` as a confidence | matched any confidence | invalid |
| Rule that keeps a file longer than the detection's row is kept | the file went with the row | row and file stay as long as the rule says |
| `label` | only the model's label | also the label a person confirmed, to keep it longer |

To check a file without deleting anything:

```sh
python -c "
import sys; from pathlib import Path; from minimappr.cleanup_policy import CleanupPolicy
path = Path(sys.argv[1])
if not path.exists(): sys.exit(f'there is no file {path}')
CleanupPolicy.from_file(path, default_snippet_max_age_seconds=1, default_artifact_max_age_seconds=1).require_no_ignored_keys(path)
print('ok')" data/retention_policy.json
```

It names all unknown keys at once, but of an invalid file only the first error: run it again after each repair.
It judges the file alone, not the server's settings, and does not know whether a label or classifier exists.
