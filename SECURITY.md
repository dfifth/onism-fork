# Security policy

Report security issues privately through the repository's **Security** tab. If private reporting is unavailable, contact the maintainer privately to arrange a secure channel. Keep secrets out of issues, attachments and screenshots.

We welcome reports of conversation text or credentials in aggregate reports, unexpected network access, reads outside selected histories, unsafe archive handling and requests sent to an unintended endpoint. Share a small invented example and the affected version.

## What stays local

- `onism demo` uses invented inputs. `onism analyze` on local files or exported histories runs offline. Analysis prints to the terminal by default. Keep terminal output and optional `--out` exports private. Counts, timestamps, model names and costs can identify a workload.
- A ledger keeps derived data. Protect it like a report. Cloud session pages can include complete conversations. Work on disposable copies and read the deletion options carefully.
- `--cloud` with trusted settings and `--all` with settings can contact configured sources. Refresh commands contact public data providers.
- Optional quality and helper checks can send selected content to a model. Review the destination, sample and spending limit. Protect any local review files containing outputs.

The latest commit on the default branch is supported.
