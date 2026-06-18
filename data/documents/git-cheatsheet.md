# Git Cheat Sheet

A quick reference for the most common Git commands.

## Starting out

- `git init` creates a new repository in the current folder.
- `git clone <url>` copies an existing remote repository to your machine.

## Everyday workflow

- `git status` shows what has changed.
- `git add <file>` stages changes for the next commit.
- `git commit -m "message"` saves staged changes with a description.
- `git push` uploads your commits to the remote (e.g. GitHub).
- `git pull` downloads and merges changes from the remote.

## Undoing things

- `git restore <file>` discards uncommitted changes to a file.
- `git revert <commit>` makes a new commit that undoes an earlier one.
- `git reset --hard <commit>` moves the branch back, discarding later work.

## Branches

- `git branch` lists branches; `git switch -c <name>` creates and switches to one.
- `git merge <branch>` combines another branch into the current one.
