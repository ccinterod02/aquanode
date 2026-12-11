# aquanode project rules

These rules apply to everything in this repository, always, with no exceptions unless stated.

## Language

- Everything in the repository is written in English: code, identifiers, file and directory names, configuration, script output, log messages, commit messages and pull requests.
- Only the conversation with the user is in Spanish.

## No comments

- Do not write comments. Not in code, Kconfig, prj.conf, devicetree, CMake, YAML, shell, Python or any other file.
- Code must document itself through clear names and structure.
- The only allowed comments are those that are strictly mandatory for a strong reason, such as a legally required license header or a tool directive that only works as a comment. A shebang is not a comment.
- The reasoning behind a change does not go in the files.
- Usage or help text is printed by the program, never kept in comments.

## Commits

- A commit message is one short, simple line in English.

## Markdown files

- The only markdown files are this CLAUDE.md and the README.md at the repository root.
- Do not create any other README or markdown document.

## Hardware

- Never autoroute: tracks and vias are placed by hand.
- After any board change, run python3 tools/fab_jlc.py and then python3 verification/run.py fast from hw/.
