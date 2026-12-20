# Working on this repository

## Branches and versions

- `main` holds the latest code. Day-to-day work is done and pushed on `main`.
- When a version is finished, the user asks for a version branch (for example "make a 2.2.3 branch").
  Only make one when asked.
- A version branch is named after the version with no "v" (`2.2.3`, not `v2.2.3`), so it doesn't
  clash with the release tag `v2.2.3`.
- A version branch is a snapshot of `main` **without this `CLAUDE.md` file**. To make one:

  ```sh
  git fetch origin main
  git checkout --detach origin/main
  git rm -q CLAUDE.md
  git commit -m "OARHT 2.2.3"
  git push origin HEAD:refs/heads/2.2.3
  git checkout main
  ```

  The commit that removes `CLAUDE.md` goes only on the version branch, never on `main`.
- Work then continues on `main`.

## Releases

A release has a `v<version>` tag, targets the version branch and has the version's zip attached.

- On the user's PC, `gh` is logged in with `repo` access, so a local Claude session creates the release
  when the user asks for one:

  ```sh
  gh release create v2.3.0 -R catbelowakeyboard/Optimized-ARHT --target 2.3.0 \
    --title "OARHT 2.3.0" --notes-file "<notes.md>" "D:/OARHT 2.3.0.zip"
  ```

- Cloud Claude sessions have no GitHub login: they cannot create releases, push tags or delete
  branches, so there the user creates the release on GitHub (Releases → Draft a new release).
