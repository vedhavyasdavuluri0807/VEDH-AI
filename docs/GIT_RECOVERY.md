# Git recovery • 16 December 2026

[PR #2](https://github.com/vedhavyasdavuluri0807/VEDH-AI/pull/2) targeted main at c6f6a2027f643fa30840b4b0519e0c8e7b8c9b26. GitHub reports closed, unmerged and mergeable. Its head 9623c4bf7fea48cc7174867b3e8ff52319fded1b is the exact local HEAD on feature/rust-runtime. The PR had no body or comments giving a reason. The three failed CI jobs are documented in RUNTIME_AUDIT.md. They do not establish why someone closed it.

Local changes beyond that PR include Milestone 1 Windows RSS, repository policy, CI and docs, followed by the dataset crate, integration tests, benchmark, build dependency floors and reports. There are no new commits.

Local Git is a non-bare working tree with core.autocrlf=true, filemode=false and no core.worktree override. No .lock files were found. The sandbox group has inherited read/execute access to .git/refs. Creating feature/dataset-pipeline failed at its ref lock. No permissions or Git metadata were changed.

## Restore into a separate checkout only

Keep the original working tree untouched. Use an ordinary Windows user shell with permission to write Git refs. Run from the repository root with the patch in the indicated location.

```powershell
$patch = 'C:\workspace\VEDH-AI-milestone2.patch'
$copy = Join-Path $env:TEMP ('vedh-recovery-' + [guid]::NewGuid())
git clone --no-local . $copy
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location $copy
git switch -c feature/dataset-pipeline 9623c4bf7fea48cc7174867b3e8ff52319fded1b
if ($LASTEXITCODE) { throw 'Branch creation failed' }
git apply --check $patch
if ($LASTEXITCODE) { throw 'Patch does not match' }
git apply $patch
git status --short
```

The patch includes new files. It excludes ignored caches, datasets, logs, credentials, checkpoints and build outputs. Do not apply it on top of the existing local edits. Proposed commit subject is `feat(data): add resumable streaming corpus preparation and verify VEDH training integration`.
