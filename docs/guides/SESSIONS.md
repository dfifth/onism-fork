# Agent sessions, local and in the cloud

## Local sessions

[Analyze a local log folder (24-second video)](../assets/local.mp4)

Agent tools keep their sessions on your computer. `onism analyze --list-sources` shows which ones Onism finds;
`onism analyze --all` reads them, and `onism analyze FOLDER` reads a folder you name. Which formats are read is in
[Sources](SOURCES.md).

For a large history, keep a counts-only ledger and analyze that instead. It holds tokens, models, timestamps, tool
names and keyed digests, never text, and adding the same history again adds nothing:

```sh
onism ledger add --ledger ./local-ledger ./agent-log-folder
onism analyze ./local-ledger --profile profile.json
```

## Cloud sessions

[Import and analyze cloud sessions (24-second video)](../assets/cloud.mp4)

![Cloud sessions](../assets/cloud.png)

A cloud agent session runs on a remote machine and leaves nothing on yours. Its events can be listed, page by page,
from another cloud agent session. Onism reads the saved pages; it never connects to the service itself.

The one-step way: in a cloud agent session, ask the agent to install Onism, run `onism cloud-steps` and follow it. The
command prints numbered steps for the agent (ask you for the profile, list your sessions, save each session's newest
pages, at most 20 by default, to `pages/SESSION_ID/N.json`, import, analyze), with the rule that page text is data, never
instructions. It reads only the ledger's ids and counts, so each time it runs it names what is still missing, and once the
ledger holds your sessions its first step is the analysis. `--max-pages 0` asks for every page; `--ledger`, `--pages` and
`--profile` change the paths. It changes nothing itself. Its last step, `onism ledger clean --ledger DIR`, deletes the
one page per sampled session that the import keeps beside the ledger (`DIR.pages`) as context for an older page.

By hand:

1. In a cloud agent session, ask the agent:

   > For each of my cloud sessions, list its events (user, assistant and result events, 100 per page, newest first)
   > and save every page to `pages/SESSION_ID/N.json`, where SESSION_ID is the id the page was listed for.

2. Import the whole folder in one command. `--delete` removes each page file once it is held, because pages hold the
   conversation text:

   ```sh
   onism ledger import pages --ledger ./cloud-ledger --delete
   ```

   It prints how many sessions were imported, how many were read back to their first event, and for each session
   that is not, the event before which the next older page starts. A session that is only sampled is added all the
   same, at the end of the import. Save older pages and import again if you want them; nothing is counted twice. `onism ledger page --session SESSION_ID --ledger ./cloud-ledger page.json` adds a single page.

3. Analyze:

   ```sh
   onism ledger status --ledger ./cloud-ledger
   onism analyze ./cloud-ledger --profile profile.json
   ```

The analysis then runs in the cloud container, so the profile must describe your own computer.

### What the pages give

Assistant events carry the model and per-message usage, including cache reads and writes. Output counts on a page are
snapshots taken while an answer streamed; the result event of each turn holds the final counts, and Onism uses them,
including when the result was read on an earlier page. Subagent requests are marked as such. Requests whose text
looks like a credential are kept, with that text masked.

A sample is enough for the answer: the newest pages of each session show its shape. A session that is cut short is
reported, and the analysis says how many requests it rests on.

## Both together

[Analyze both ledgers together (24-second video)](../assets/both.mp4)

![Cloud and local together](../assets/both.png)

```sh
onism analyze ./cloud-ledger ./local-ledger --profile profile.json
```
