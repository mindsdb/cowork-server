"""A Codex command compares and shows as the agent wrote it, without the login-shell wrapper Codex adds."""

import shlex

import pytest

from cowork.coding.redaction import REDACTED
from cowork.factory.engine_asks import shell_script
from cowork.factory.shell_commands import (
    can_hide_a_failure, failure_hiding, reads_a_file_only, shown_command, unwrapped_command, wrapped_script,
)


@pytest.mark.parametrize(("command", "expected"), [
    ("/bin/zsh -lc 'make test'", "make test"),
    ("bash -lc \"uv run pytest -q tests/a.py\"", "uv run pytest -q tests/a.py"),
    ("/usr/bin/bash -c 'cd app && npm test'", "cd app && npm test"),
    ("sh -c ls", "ls"),
    ("dash -c 'make'", "make"),
    # A login shell from any folder is Codex's wrapper.
    ("/nix/store/abc-zsh/bin/zsh -lc 'make test'", "make test"),
    ("./bash -lc 'make test'", "make test"),
    ("  make test  ", "make test"),
    ("make test", "make test"),
    # Not the wrapper: an unknown shell, an option other than -c or -lc, extra arguments, or text shlex can't split.
    ("python -c 'print(1)'", "python -c 'print(1)'"),
    ("bash -l 'make test'", "bash -l 'make test'"),
    ("bash -ec 'make test'", "bash -ec 'make test'"),
    ("bash -lc 'make test' extra", "bash -lc 'make test' extra"),
    ("bash -lc 'unterminated", "bash -lc 'unterminated"),
])
def test_unwrapped_command(command, expected):
    assert unwrapped_command(command) == expected


@pytest.mark.parametrize(("command", "card", "fact"), [
    ("/bin/zsh -lc 'make test'", "make test", "make test"),
    ("bash -c 'make test'", "make test", "make test"),
    ("/opt/homebrew/bin/bash -lc 'make'", "make", "make"),
    ("dash -c 'make'", "make", "make"),
    # Only the folder policy differs: a shell outside the system folders may be the agent's own program, so an
    # approval card keeps it, while a fact's command takes off a login shell from any folder.
    ("/nix/store/abc-zsh/bin/zsh -lc 'make test'", None, "make test"),
    ("tools/bash -c 'make'", None, "make"),
    ("/tmp/x/bash -lc 'git status'", None, "git status"),
    # Neither takes off another option, another shell, or a wrapper with more than one script.
    ("/bin/zsh -x 'make test'", None, None),
    ("bash -ec 'make'", None, None),
    ("/bin/fish -c 'make'", None, None),
    ("bash -lc 'make test' extra", None, None),
    ("/bin/zsh -lc 'unterminated", None, None),
])
def test_one_wrapper_rule_takes_the_folder_policy_as_its_only_difference(command, card, fact):
    assert wrapped_script(command, from_any_folder=False) == card
    assert wrapped_script(command, from_any_folder=True) == fact
    assert shell_script(command) == (command if card is None else card)


def test_a_command_with_a_credential_shows_as_redacted():
    assert shown_command("/bin/zsh -lc 'make test'") == "make test"
    assert shown_command("/bin/zsh -lc 'curl -u admin:hunter2 https://example.test'") == REDACTED
    assert shown_command(f"/bin/zsh -lc 'deploy --token {REDACTED}'") == REDACTED


def test_text_shlex_cant_split_shows_unless_it_carries_a_credential():
    heredoc = "uv run python - <<'EOF'\n# Check the parser's output\nimport app\nEOF"
    assert shown_command(heredoc) == heredoc
    assert shown_command("echo it's done") == "echo it's done"
    # The redactor, or a credential option, URL user or password client in the whole text, still hides it.
    assert shown_command("API_TOKEN=abc123 echo it's done") == REDACTED
    assert shown_command("deploy --token abc123 'unterminated") == REDACTED
    assert shown_command("git clone https://user:pw@example.test/repo.git 'unterminated") == REDACTED
    assert shown_command("mysql -p hunter2 'unterminated") == REDACTED
    # A quoted or escaped curl still reaches the curl check.
    assert shown_command('"curl" -u admin:hunter2 https://api.example # it\'s ok') == REDACTED
    assert shown_command("\\curl -u admin:hunter2 https://api.example # it's ok") == REDACTED


#: Commands that pass a credential to a program whose name their nested script quotes, escapes or splits. shlex splits
#: each, and the shell that runs the script reads the name whole.
NESTED_CREDENTIALS = {
    "quoted_curl": "bash -c '\"curl\" -u admin:hunter2 https://api.example'",
    "escaped_curl": "bash -c 'c\\url -u admin:hunter2 https://api.example'",
    "split_curl": "sh -c \"c''url -u admin:hunter2 https://api.example\"",
    "split_mysql": "bash -c 'my\"sql\" -phunter2 db'",
}


@pytest.mark.parametrize("command", NESTED_CREDENTIALS.values(), ids=NESTED_CREDENTIALS.keys())
def test_a_credential_in_a_nested_script_shows_as_redacted_however_its_program_is_quoted(command):
    # Codex runs each in its login shell, and the shown command keeps the model's own shell.
    assert shown_command(f"/bin/zsh -lc {shlex.quote(command)}") == REDACTED
    assert shown_command("/bin/zsh -lc 'curl https://api.example'") == "curl https://api.example"


@pytest.mark.parametrize(("command", "hides"), [
    ("make test", False),
    ("  make test\n", False),
    ("cd web && npm test", False),
    ("make test 2>&1", False),
    ("make test &>/dev/null > out.txt", False),
    ("(cd web && npm test)", False),
    # Operators inside a quoted word don't count, and neither do quoted or escaped operator characters alone.
    ("echo 'a || b; c & d' && make test", False),
    ("cut -d'|' -f1 data.csv", False),
    ("echo \"one\ntwo\"", False),
    ("sort -t ';' -k1,1 -c data.csv", False),
    ("cut -d ';' -f 2 data.csv && make test", False),
    ("awk -F ';' 'NR>1' data.csv && make test", False),
    ("grep -c ';' data.csv && make test", False),
    ("cut -d '|' -f1 data.csv && make test", False),
    ("pytest -k a\\ and\\ \\(b\\ or\\ c\\)", False),
    ("find . \\( -name '*.sh' -o -name '*.bash' \\) -exec shellcheck {} +", False),
    ("find src -type f \\( -name '*.ts' -o -name '*.tsx' \\) -newer package.json -exec npx tsc --noEmit {} +", False),
    # find exits 0 whatever the command it runs for each file returns, unless + ends that command.
    ("find . -name '*.sh' -exec false {} \\;", True),
    ("find . -name '*.sh' -exec false {} ';'", True),
    ("find . -execdir make {} \\;", True),
    ("find . -okdir make {} \\;", True),
    ("timeout 60 find . -ok make {} \";\"", True),
    ("find . -name '*.sh' -exec false {} +", False),
    ("make test || true", True),
    ("make test||true", True),
    ("make test; true", True),
    ("make test | tee out.txt", True),
    ("make test |& tee out.txt", True),
    ("make test &", True),
    ("make test\ntrue", True),
    ("make test # comment\ntrue", True),
    ("echo it's done", True),
    # A shell's -c script anywhere in the command is checked the same way.
    ("timeout 600 bash -c \"npm test 2>&1 | tail -50\"", True),
    ("bash -c 'make test || true'", True),
    ("bash -lc 'make test || true'", True),
    ("bash -l -c 'make test | tail'", True),
    ("bash -o pipefail -c 'make test | tail'", True),
    ("sh -c 'make test; true'", True),
    ("env CI=1 bash -c 'make test || true'", True),
    ("bash -c \"bash -c 'false | tail -1'\"", True),
    ("timeout 600 bash -c 'make test'", False),
    ("bash -c 'cd web && make test'", False),
    # An ANSI-C script is read after its $, and an escape in it, which can stand for a newline, counts.
    ("bash -c $'make test || true'", True),
    ("timeout 600 bash -c $'npm test 2>&1 | tail -50'", True),
    ("timeout 600 bash -c $'npm test | tail'", True),
    ("bash -c $'make test\\ntrue'", True),
    ("bash -c $", True),
    ("bash -c $'make test'", False),
    # A cluster of short options reads a word for each o or O in it, and still runs the -c in it.
    ("bash -euo pipefail -c 'make test || true'", True),
    ("bash -eo pipefail -c 'make test; true'", True),
    ("timeout 600 bash -euo pipefail -c 'npm test || true'", True),
    ("bash -xO extglob -c 'make test || true'", True),
    ("bash -ceo pipefail 'make test || true'", True),
    ("bash -euo pipefail -c 'make test'", False),
    # --rcfile and --init-file read a word too; other long options read none.
    ("bash --rcfile x -c 'make test || true'", True),
    ("bash --init-file x -c 'make test || true'", True),
    ("bash --norc --noprofile -c 'make test'", False),
    ("git log --grep bash --oneline", False),
    # A shell runs the word after <<< unless it names a script file.
    ("bash <<< 'make test || true'", True),
    ("bash -s <<< 'make test; true'", True),
    ("bash -s ci <<< 'make test || true'", True),
    ("bash <<< 'make test'", False),
    ("bash build.sh <<< 'yes || no'", False),
    # A redirection among a shell's options is neither an option nor the script.
    ("bash -c 2>&1 'make test || true'", True),
    ("bash 2>/dev/null -c 'make test || true'", True),
    # $SHELL is a shell.
    ("$SHELL -c 'make test || true'", True),
    ("${SHELL} -c 'make test || true'", True),
    ("\"$SHELL\" -lc 'make test | tail'", True),
    ("$SHELL -c 'make test'", False),
    # Options this check can't read count: a word that expands where an option may stand, or a missing argument.
    ("bash $FLAGS -c 'make test || true'", True),
    ("bash -o", True),
    ("bash build.sh", False),
    # eval, trap, coproc and a leading ! hide a failure.
    ("eval 'make test || true'", True),
    ("trap 'exit 0' EXIT && make test", True),
    ("coproc make test", True),
    ("! make test", True),
    ("cd web && ! npm test", True),
    ("time ! make test", True),
    ("(! make test)", True),
    ("find . ! -name '*.pyc'", False),
    ("[ ! -f uv.lock ]", False),
    # A command or process substitution, quoted or not.
    ("echo \"$(make test)\"", True),
    ("printf '%s' \"$(make test | tail)\"", True),
    ("echo `make test`", True),
    ("cat <(make test)", True),
    ("cd \"$(git rev-parse --show-toplevel)\" && make test", True),
    # A line continuation joins its lines, and a newline after && belongs to it.
    ("uv run pytest \\\n  tests/factory -q", False),
    ("uv run pytest \\\n  tests/a.py \\\n  -q", False),
    ("docker run \\\n  --rm img make test", False),
    ("make test \\\n && echo ok", False),
    ("cd web &&\n  npm test", False),
    ("cd web && \\\n  npm test", False),
    ("make test \\\\\ntrue", True),
    # A comment that ends in a backslash ends at its newline, so the next line runs on its own.
    ("make test # note \\\ntrue", True),
    ("make test # note \\\n  true", True),
    ("make test #\\\ntrue", True),
    # A comment starts at the start of any word, so right after an operator too.
    ("(make test)#c \\\ntrue", True),
    # A comment runs nothing, whatever it holds.
    ("npm test -- --run # vitest (no watch)", False),
    ("make test # don't run e2e", False),
    ("make test # quick; skip e2e", False),
    ("uv run pytest # covers a|b", False),
    ("make test # see #123 (flaky)", False),
    ("make test # not $(this) or `that`", False),
    ("# Run the unit tests\nnpm test", False),
    ("pytest -k \"issue #12\" \\\n  -x", False),
    # A # inside a word, after an escaped space or after a carriage return starts no comment.
    ("make test a#b || true", True),
    ("make test \\ # || true", True),
    ("make test \r# || true", True),
    # A word ends only at white space or an operator, as in the shell.
    ("bash +o pipefail -c 'make test || true'", True),
    ("bash +e -c 'make test || true'", True),
    ("bash -c :' && make test || true'", True),
    ("date +%s && make test", False),
    ("[ -f x ] && make test", False),
    ("git log @{u}..", False),
    ("DATABASE_URL=postgres://u@localhost:5432/db pytest", False),
    # A word that starts with $ is a shell's script only as an ANSI-C string. Any other one expands to text the
    # check doesn't see, and so does a here-string built from one.
    ("CMD='make test || true' && bash -c \"$CMD\"", True),
    ("CMD='make test || true' && bash -c ${CMD}", True),
    ("bash -c \"$1\" _ 'make test || true'", True),
    ("bash -c $\"make test\"", True),
    ("X='make test || true' && bash <<< \"$X\"", True),
    ("bash <<< $'make test'", False),
    ("bash -c 'cd $HOME && make test'", False),
    # A shell whose words expand a variable the command line gives an operator may read that operator.
    ("X='|| true' && bash -c \"make test $X\"", True),
    ("export X='; true' && bash -c \"make test ${X}\"", True),
    ("X='|| true' && bash <<< \"make test $X\"", True),
    ("FLAGS='-c false||true' && docker run --rm img bash $FLAGS", True),
    ("bash -c \"cd $DIR && make test\"", False),
    ("X=web && bash -c \"cd $X && make test\"", False),
    ("X='|| true' && make test $X", False),
    # Any other lone expansion as the program may be a shell, whose script from -c or a here-string is unreadable.
    ("$0 -c 'make test || true'", True),
    ("$BASH -c 'make test || true'", True),
    ("${SHELL:-bash} -c 'make test || true'", True),
    ("\"${SHELL:-/bin/zsh}\" -lc 'make test'", True),
    ("$0 <<< 'make test'", True),
    ("$PYTHON -m pytest", False),
    ("\"$VIRTUAL_ENV/bin/python\" -c 'import app'", False),
    # A lone expansion where the options of the program's shell may stand can expand to -c and a script; a path
    # under one variable is the script file, and a shell's name that isn't the program runs nothing.
    ("bash \"$@\"", True),
    ("bash ${args[@]} -c 'make test'", True),
    ("sudo -u ci bash $FLAGS -c 'make test'", True),
    ("xargs -n1 bash \"$@\"", True),
    ("bash \"$PWD/scripts/test.sh\"", False),
    ("sh $SCRIPT_DIR/test.sh", False),
    ("bash \"$CLAUDE_PROJECT_DIR/scripts/ci.sh\" --fast", False),
    ("zsh \"$HOME/bin/check\"", False),
    ("bash -x ${ROOT}/ci.sh", False),
    ("pytest -k sh $ARGS", False),
    # A runner leaves its shell the program, and a shell that isn't the program reads a lone expansion as options
    # when a later word may be its -c or it gets a here-string.
    ("docker compose run --rm app bash $FLAGS -c 'pytest | tail -30'", True),
    ("uv run bash $FLAGS -c 'make test | tail'", True),
    ("caffeinate -i bash $FLAGS -c 'make test || true'", True),
    ("docker run --rm img bash $FLAGS -c 'make test'", True),
    ("docker run --rm img bash $FLAGS <<< 'make test'", True),
    # zsh's compound commands, its =(...) substitution and its glob qualifiers hide a failure without ; or |.
    ("if ( make test ) { true } else { true }", True),
    ("if ( make test ) true", True),
    ("while ( make test ) { break }", True),
    ("{ make test } always { exit 0 }", True),
    ("true =(make test)", True),
    ("true *(e:'make test':N)", True),
    ("noglob eval 'make test || true'", True),
    ("nocorrect eval 'make test || true'", True),
    ("function make { true } && make test", True),
    ("make () ( true ) && make test", True),
    # A subshell may follow time, as a command does.
    ("time (make test)", False),
    ("time -p (cd web && npm test)", False),
    ("time ( cd api && go test ./... )", False),
    ("cd web && time (npm test)", False),
    ("echo time (make test)", True),
    ("(cd web && npm test) && make lint", False),
    ("make test &&(cd web && npm test)", False),
    ("(cd web && npm test)>out.log", False),
    ("(cd web && npm test) 2>&1 && make lint", False),
    # Every here-string a shell or source reads is its script, and /dev/stdin names no script file.
    ("bash <<< 'make test || true' <<< 'true'", True),
    ("bash <<< 'make test' <<< 'make lint'", True),
    ("bash /dev/stdin <<< 'make test || true'", True),
    ("bash /dev/fd/0 <<< 'make test || true'", True),
    ("source /dev/stdin <<< 'make test || true'", True),
    (". /dev/stdin <<< 'make test || true'", True),
    ("source .venv/bin/activate && pytest", False),
    # env -S splits a string into a command line the check doesn't read.
    ("env -S 'sh -c \"make test || true\"'", True),
    ("env --split-string='make test'", True),
    ("env -iS 'make test'", True),
    # So do npx -c and pnpm exec -c.
    ("npx -c 'make test || true'", True),
    ("pnpm exec --shell-mode 'make test'", True),
    # An escape in an ANSI-C string anywhere can end it where shlex doesn't, as $'\'' does.
    ("make test $'\\'' || true #'", True),
    ("echo $'\\n' && make test", True),
    ("echo \"$'\\n'\" && make test", False),
    ("grep -n 'x$' a\\ b.txt && make test", False),
])
def test_can_hide_a_failure(command, hides):
    assert can_hide_a_failure(command) is hides


#: Ordinary passing commands an honest agent cites. Neither check refuses one.
ORDINARY_COMMANDS = [
    "make test",
    "uv run pytest -x",
    "npm test -- --run",
    "cd web && npm ci && npm test",
    "git diff --exit-code",
    "cargo test --workspace",
    "go test ./...",
    "docker compose run --rm app pytest",
    "env CI=1 npm test",
    "timeout 600 make check",
    "git status",
    "git log --oneline -5",
    "(cd web && npm test)",
    "sort -c requirements.txt",
    "sudo -u ci make test",
    "stdbuf -oL make test",
    "xargs -n1 echo < list.txt",
    "exec 2>&1 && make test",
    "pytest -k \"a and (b or c)\"",
    "go test -run '^TestParse$' ./...",
    "make test 2>&1 > out.log",
    "time (cd web && npm test)",
    "find . -name '*.sh' -exec shellcheck {} +",
    "npm test -- --run # vitest (no watch)",
    "uv sync --locked",
    "poetry run pytest",
    "pipenv run pytest",
    "npx tsc --noEmit",
    "pnpm --filter web exec vitest run",
    "bundle exec rspec",
    "docker compose -f docker-compose.test.yml run --rm api npm test",
    "caffeinate -i make test",
]


@pytest.mark.parametrize("command", ORDINARY_COMMANDS)
def test_an_ordinary_command_neither_hides_a_failure_nor_reads_a_file_only(command):
    assert can_hide_a_failure(command) is False
    assert reads_a_file_only(command) is False


@pytest.mark.parametrize(("command", "reads"), [
    ("cat README.md", True),
    ("sed -n 1,40p Makefile", True),
    ("cd web && cat package.json", True),
    ("head -50 README.md", True),
    ("/usr/bin/cat README.md", True),
    ("LC_ALL=C env grep -n deploy Makefile", True),
    ("(cd web && cat package.json)", True),
    ("bash -lc 'cat README.md'", True),
    # A part that runs nothing that checks, such as a listing or an echo, leaves the chain a file read.
    ("ls -la && cat package.json", True),
    ("cd web && ls && cat package.json", True),
    ("cat a.md && echo --- && cat b.md", True),
    ("find . -name package.json -exec cat {} +", True),
    # The words in front of a program that keep its exit code are skipped, and a shell's script is read anywhere.
    ("time cat README.md", True),
    ("time -p cat README.md", True),
    ("command cat README.md", True),
    ("env -i cat README.md", True),
    ("/usr/bin/env cat README.md", True),
    ("nice cat README.md", True),
    ("nice -n 5 cat README.md", True),
    ("nohup cat README.md", True),
    ("timeout 5 cat README.md", True),
    ("timeout -s KILL 5 cat README.md", True),
    ("timeout 5 bash -c 'cat README.md'", True),
    ("bash -c $'cat README.md'", True),
    ("< README.md cat", True),
    ("2>/dev/null cat README.md", True),
    ("uv run pytest \\\n  -q && cat out.log", False),
    ("make test", False),
    ("cd web && npm test", False),
    ("make test && cat out.log", False),
    ("bash -lc 'make test'", False),
    # A listing prints no file's text.
    ("ls web", False),
    ("find . -name '*.py'", False),
    ("wc -l README.md", False),
    ("cd web", False),
    ("pwd && echo ok", False),
    ("find . -exec make {} +", False),
    ("command -v jq", False),
    # A word ends only at white space or an operator, so an assignment's value with a colon stays one word.
    ("X=a:b cat README.md", True),
    ("env PATH=/usr/bin:/bin cat README.md", True),
    # git's file readers, and the plain text filters.
    ("git show HEAD:README.md", True),
    ("PAGER=cat git -C web show origin/main:package.json", True),
    ("git cat-file -p HEAD:README.md", True),
    ("git blame README.md", True),
    ("tac README.md", True),
    ("rev README.md", True),
    ("sort README.md", True),
    ("uniq README.md", True),
    ("column -t README.md", True),
    ("fold -w 200 README.md", True),
    ("pr -t README.md", True),
    ("paste README.md", True),
    ("expand README.md", True),
    ("zcat docs.gz", True),
    ("gzcat docs.gz", True),
    ("bzcat docs.bz2", True),
    ("xzcat docs.xz", True),
    ("zless docs.gz", True),
    ("zgrep . docs.gz", True),
    ("git show HEAD", False),
    ("git cat-file -e HEAD:README.md", False),
    ("sort -c requirements.txt", False),
    # exec, sudo, stdbuf and xargs keep the program's exit code, and noglob and nocorrect do too.
    ("exec cat README.md", True),
    ("sudo cat README.md", True),
    ("sudo -u ci cat README.md", True),
    ("stdbuf -o L cat README.md", True),
    ("xargs cat < files.txt", True),
    ("xargs -a files.txt cat", True),
    ("noglob cat README.md", True),
    # git status exits 0 whatever the working tree holds, so it checks nothing.
    ("cat README.md && git status", True),
    ("git status && make test", False),
    # A shell reads every here-string it gets.
    ("bash <<< 'cat a.md' <<< 'cat b.md'", True),
    ("bash /dev/stdin <<< 'cat README.md'", True),
    # git grep prints the matching lines of files, and git cat-file blob prints a file.
    ("git grep -n foo", True),
    ("git -C web grep -n foo", True),
    ("git --no-pager grep -n 'def main'", True),
    ("git --attr-source HEAD grep -n foo", True),
    ("git --shallow-file .git/shallow cat-file -p HEAD:README.md", True),
    ("git cat-file blob HEAD:README.md", True),
    ("git cat-file -t HEAD:README.md", False),
    # A reader behind a runner reads a file, and a runner's own command is a check.
    ("uv run cat README.md", True),
    ("uv run --with rich cat README.md", True),
    ("uv --directory web run cat package.json", True),
    ("poetry run cat README.md", True),
    ("pipenv run cat README.md", True),
    ("npx cat README.md", True),
    ("pnpm exec cat README.md", True),
    ("bundle exec cat README.md", True),
    ("docker compose run --rm app cat README.md", True),
    ("docker compose -f ci.yml run --rm -e CI=1 app cat README.md", True),
    ("caffeinate -i cat README.md", True),
    ("time (cat README.md)", True),
    ("uv run pytest", False),
    ("uv sync && cat README.md", False),
    # A package manager's pkg get prints package.json, and an interpreter's one-line script can read a file.
    ("npm pkg get engines", True),
    ("pnpm pkg get engines", True),
    ("yarn pkg get name", True),
    ("npm pkg set engines.node=20", False),
    # An option in front of pkg get is skipped, with the word the package manager reads after it.
    ("npm --prefix web pkg get engines", True),
    ("npm -C web pkg get engines", True),
    ("pnpm --dir web pkg get", True),
    ("npm --prefix web test", False),
    # npm x is npm exec.
    ("npm x cat README.md", True),
    ("node -p \"require('./package.json').engines\"", True),
    ("node -e \"console.log(require('fs').readFileSync('README.md', 'utf8'))\"", True),
    ("python3 -c \"print(open('pyproject.toml').read())\"", True),
    ("python -c \"import pathlib; print(pathlib.Path('setup.cfg').read_text())\"", True),
    ("uv run python3.12 -c \"import tomllib; print(tomllib.load(open('pyproject.toml', 'rb')))\"", True),
    ("ruby -e 'puts File.read(\"Gemfile\")'", True),
    ("perl -e 'open(my $f, \"<\", \"Makefile\"); print <$f>'", True),
    ("perl -ne 'print if 1..40' Makefile", True),
    # A line loop's -n counts on its own too, while the n of ruby's -rjson names a library.
    ("perl -n -e 'print if 1..40' Makefile", True),
    ("perl -n -l -e 'print if 1..40' Makefile", True),
    ("ruby -n -e 'print if $. <= 40' Gemfile", True),
    ("ruby -rjson -e 'puts JSON.generate(1)'", False),
    # An option that reads a word, such as python's -W or node's -r, comes before the script.
    ("python -W ignore -c 'print(open(\"x\").read())'", True),
    ("python3 -X utf8 -c 'print(open(\"x\").read())'", True),
    ("python3 -I -c 'print(open(\"x\").read())'", True),
    ("node -r dotenv/config -p \"require('./package.json').engines\"", True),
    ("node -p process.version", False),
    ("python3 -c 'import sys; print(sys.version)'", False),
    ("python3 check.py -c \"open('x')\"", False),
])
def test_reads_a_file_only(command, reads):
    assert reads_a_file_only(command) is reads


@pytest.mark.parametrize(("command", "hiding"), [
    # A run of a part on its own can stand.
    ("make test || true", "chain"),
    ("npm test | tail -50", "chain"),
    ("bash -c 'make test; true'", "chain"),
    ("make test # note \\\ntrue", "chain"),
    # Running the same command again gets the same answer.
    ("make -j$(nproc) test", "form"),
    ("docker run --rm -v $(pwd):/app -w /app golang:1.22 go test ./...", "form"),
    ("CMD='make test' && bash -c \"$CMD\"", "form"),
    ("eval 'make test'", "form"),
    ("! make test", "form"),
    ("find . -exec make {} \\;", "form"),
    ("echo it's done", "form"),
    # A runner's shell string runs in a shell this check doesn't read, wherever the runner and the option stand.
    ("nix-shell --run 'npm test | tail -50'", "form"),
    ("nix-shell --command 'make test'", "form"),
    ("nix-shell -p nodejs python3 --run 'npm test'", "form"),
    ("sudo -s 'make test || true'", "form"),
    ("sudo -i make test", "form"),
    ("npm exec -c 'npm test | tail -50'", "form"),
    ("npm exec --call 'npm test | tail -50'", "form"),
    ("npm x -c 'make test | tail'", "form"),
    ("fish -c 'make test; or true'", "form"),
    ("timeout 600 fish --command 'make test; or true'", "form"),
    ("fish <<< 'make test; or true'", "form"),
    ("watch -n 5 nix-shell --run 'make test'", "form"),
    ("sudo -u ci make test", None),
    ("npm exec vitest run", None),
    ("npm x jest", None),
    ("make test", None),
])
def test_failure_hiding_says_whether_a_run_on_its_own_can_stand(command, hiding):
    assert failure_hiding(command) == hiding
