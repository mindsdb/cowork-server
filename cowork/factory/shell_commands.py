"""A shell command as the agent wrote it, without the login-shell wrapper Codex runs it in, and what its text shows
about its exit code."""

import posixpath
import re
import shlex
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Literal, NamedTuple

from cowork.coding.redaction import REDACTED
from cowork.factory.claude_permission_grants import displayable_tool_command

#: The shells whose ``-c`` wrapper comes off a command, and whose ``-c`` script the failure check reads too.
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
#: The shells whose syntax the failure check doesn't read, such as fish's ``make test; or true``. A script one runs
#: from its command line is unreadable, and so is one from its standard input.
_UNREAD_SHELLS = frozenset({"fish"})
#: ``$SHELL``, the user's login shell, bare or in braces. The failure check reads it as a shell too.
_SHELL_VARIABLES = frozenset({"$SHELL", "${SHELL}"})
#: A word that starts with a path under one variable, such as ``$PWD/scripts/test.sh`` or ``${HOME}/bin/check``.
#: Any other word that starts with ``$`` is a lone expansion, such as ``$FLAGS``, ``$@`` or ``${args[@]}``, which
#: can expand to a shell, its options or its script.
_PATH_UNDER_A_VARIABLE = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\})/")
#: A cluster of short options that holds ``c``, such as ``-c`` or ``-lc``: a shell's option that runs a script.
_OPTIONS_WITH_C = re.compile(r"-[A-Za-z]*c[A-Za-z]*")
#: The files that name a shell's standard input where its script file may stand.
_STANDARD_INPUT_FILES = frozenset({"/dev/stdin", "/dev/fd/0"})
#: The commands that run a script file in the current shell, and so run their here-strings from standard input.
_SOURCE_COMMANDS = frozenset({"source", "."})
#: The long options of a shell that read the next word as their argument. Its other long options take none.
_LONG_OPTIONS_WITH_AN_ARGUMENT = frozenset({"--rcfile", "--init-file", "--emulate"})
#: The options of a wrapper: Codex runs a command as ``<shell> -lc '<script>'``, or with ``-c`` without a login shell.
_WRAPPER_OPTIONS = frozenset({"-c", "-lc"})
#: The system folders a wrapper's shell may come from when a caller asks for them only. A shell anywhere else may
#: be the agent's own program.
_SYSTEM_BIN_DIRS = frozenset({"/bin", "/usr/bin", "/usr/local/bin", "/opt/homebrew/bin"})
#: The characters ``shlex`` reads as operators. A newline is one too: it ends a command.
_OPERATOR_CHARACTERS = "();<>|&\n"
#: A private-use character for each operator character that a quote or a backslash makes literal, as in ``'|'`` or
#: ``\(``. ``_scan`` puts them in, so ``shlex`` reads them as a word's characters, and ``_simple_commands`` puts the
#: operator characters back in each word.
_STAND_INS = {character: chr(0xE000 + at) for at, character in enumerate(_OPERATOR_CHARACTERS)}
_RESTORED = str.maketrans({stand_in: character for character, stand_in in _STAND_INS.items()})
#: The characters after which a ``#`` outside quotes starts a comment, as at the start of the text: a space, a tab,
#: a newline and the operator characters. bash and zsh both read a carriage return as a word's character.
_COMMENT_STARTS_AFTER = " \t;&|()<>\n"
#: The shell's operators, longest first. ``shlex`` reads a run of operator characters as one token, which splits
#: into these, so ``&&(`` is ``&&`` and ``(``, and ``)>`` is ``)`` and ``>``.
_OPERATOR = re.compile("|".join(re.escape(operator) for operator in (
    "&>>", "<<<", "&&", "||", ";;", "|&", ">>", "<<", ">&", "<&", "&>", ">|", "<>", *_OPERATOR_CHARACTERS,
)))
#: The operators that keep a failure's exit code: ``&&`` and the redirections that hold ``&`` or ``|``.
_CHAIN_OPERATORS = frozenset({"&&", ">&", "<&", "&>", "&>>", ">|"})
#: Command and process substitution, quoted or not: the outer command's exit code ignores the inner command's.
_SUBSTITUTIONS = ("$(", "`", "<(", ">(")
#: Commands whose exit code can hide a failure: ``eval`` and ``trap`` run text this check doesn't read as a
#: command, and ``coproc`` runs its command beside the shell. A brace and a reserved word start or continue a
#: compound command, such as zsh's ``if ( make test ) { true } else { true }`` or ``{ make test } always { exit 0 }``,
#: whose exit code needn't be the inner command's.
_HIDING_COMMANDS = frozenset({
    "eval", "trap", "coproc", "{", "}", "if", "then", "else", "elif", "fi", "while", "until", "do", "done", "for",
    "foreach", "case", "esac", "select", "repeat", "function", "always",
})
#: Words in front of a command that leave it the command: ``time`` and ``command``, each with ``-p``, ``builtin``,
#: ``nohup``, and zsh's ``noglob`` and ``nocorrect``.
_COMMAND_PREFIXES = frozenset({"time", "command", "builtin", "nohup", "noglob", "nocorrect"})


class _Runner(NamedTuple):
    """A program that runs a command after its own words and keeps that command's exit code, or that runs one only
    from a string in a shell, as ``nix-shell --run`` does."""

    #: The words between the program's name and the command, in order, each after any options, such as ``run`` of
    #: ``uv run`` or ``compose`` and ``run`` of ``docker compose run``. Each step holds every name of its word, as
    #: ``exec`` and its alias ``x`` of ``npm exec``. Without them the program runs no command, as ``uv sync`` doesn't.
    subcommands: tuple[frozenset[str], ...] = ()
    #: Its options, before any of those words or after them, that read the next word as their argument.
    arguments: frozenset[str] = frozenset()
    #: The words it reads after its options and before the command: ``timeout``'s duration, or the service of
    #: ``docker compose run``.
    operands: int = 0
    #: Its options that run a string, or the command's words, in a shell this check doesn't read, such as
    #: ``env -S``. A short one counts inside a cluster too, as in ``env -iS``.
    shell_strings: frozenset[str] = frozenset()
    #: Whether it runs the command its own words end at. ``nix-shell`` doesn't: each word after its name is its own,
    #: such as a package after ``-p`` or a ``shell.nix``, and a shell string runs wherever it stands among them.
    runs_a_command: bool = True


#: The options of ``docker``, ``docker compose`` and ``docker compose run`` that read the next word as their argument.
_DOCKER_COMPOSE_RUN_ARGUMENTS = frozenset({
    "-c", "--context", "-H", "--host", "--config", "-l", "--log-level", "-f", "--file", "-p", "--project-name",
    "--profile", "--env-file", "--project-directory", "--ansi", "--progress", "--parallel", "-e", "--env",
    "--env-from-file", "--label", "--publish", "-u", "--user", "-v", "--volume", "-w", "--workdir", "--entrypoint",
    "--name", "--cap-add", "--cap-drop", "--pull",
})
#: Programs that run the command after their own words and keep its exit code (``_Runner``).
_RUNNERS: dict[str, _Runner] = {
    "env": _Runner(arguments=frozenset({"-u", "-C", "-P"}), shell_strings=frozenset({"-S", "--split-string"})),
    "exec": _Runner(arguments=frozenset({"-a"})),
    "nice": _Runner(arguments=frozenset({"-n"})),
    "stdbuf": _Runner(arguments=frozenset({"-i", "-o", "-e"})),
    "sudo": _Runner(arguments=frozenset({"-u", "-g", "-C", "-D", "-p", "-r", "-t", "-T", "-U"}),
                    shell_strings=frozenset({"-s", "--shell", "-i", "--login"})),
    "timeout": _Runner(arguments=frozenset({"-s", "-k"}), operands=1),
    "xargs": _Runner(arguments=frozenset({"-a", "-d", "-E", "-I", "-J", "-L", "-n", "-P", "-R", "-S", "-s"})),
    "caffeinate": _Runner(arguments=frozenset({"-t", "-w"})),
    "npx": _Runner(arguments=frozenset({"-p", "--package", "-w", "--workspace", "--prefix"}),
                   shell_strings=frozenset({"-c", "--call"})),
    "npm": _Runner(subcommands=(frozenset({"exec", "x"}),),
                   arguments=frozenset({"--package", "-w", "--workspace", "-C", "--prefix"}),
                   shell_strings=frozenset({"-c", "--call"})),
    "nix-shell": _Runner(shell_strings=frozenset({"--run", "--command"}), runs_a_command=False),
    # fish's own syntax, as in ``make test; or true``, is a shell this check doesn't read.
    "fish": _Runner(shell_strings=frozenset({"-c", "--command", "-C", "--init-command"})),
    "uv": _Runner(subcommands=(frozenset({"run"}),), arguments=frozenset({
        "-w", "--with", "--with-editable", "--with-requirements", "-p", "--python", "--package", "--extra",
        "--no-extra", "--group", "--no-group", "--only-group", "--env-file", "--directory", "--project", "--index",
        "--default-index", "-i", "--index-url", "--extra-index-url", "-f", "--find-links", "--config-file",
        "--cache-dir", "--color", "-C", "--config-setting",
    })),
    "poetry": _Runner(subcommands=(frozenset({"run"}),), arguments=frozenset({"-C", "--directory", "-P", "--project"})),
    "pipenv": _Runner(subcommands=(frozenset({"run"}),), arguments=frozenset({"--python"})),
    "pnpm": _Runner(subcommands=(frozenset({"exec"}),), arguments=frozenset({
        "-C", "--dir", "-F", "--filter", "--workspace-concurrency", "--resume-from", "--reporter",
    }), shell_strings=frozenset({"-c", "--shell-mode"})),
    "bundle": _Runner(subcommands=(frozenset({"exec"}),), arguments=frozenset({"--gemfile"})),
    "docker": _Runner(subcommands=(frozenset({"compose"}), frozenset({"run"})), arguments=_DOCKER_COMPOSE_RUN_ARGUMENTS,
                      operands=1),
    "docker-compose": _Runner(subcommands=(frozenset({"run"}),), arguments=_DOCKER_COMPOSE_RUN_ARGUMENTS, operands=1),
}
_ASSIGNMENT = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\+?=")
#: Programs that print a file's text, or part of it. A run of one shows what the file says, which can be text
#: nobody typed, not what the repository does.
_FILE_READERS = frozenset({
    "cat", "head", "tail", "less", "more", "bat", "nl", "sed", "awk", "cut", "grep", "egrep", "fgrep", "rg", "ag",
    "jq", "yq", "strings", "xxd", "od", "hexdump", "tac", "rev", "sort", "uniq", "column", "fold", "pr", "paste",
    "expand", "zcat", "gzcat", "bzcat", "xzcat", "zless", "zgrep",
})
#: The options with which ``sort`` checks that a file is sorted, and prints no file's text when it is.
_SORT_CHECKS = frozenset({"-c", "-C", "--check"})
#: The package managers whose ``pkg get`` prints fields of ``package.json``.
_PACKAGE_MANAGERS = frozenset({"npm", "pnpm", "yarn"})


class _Interpreter(NamedTuple):
    """An interpreter that runs a one-line script from its command line."""

    #: Its options whose next word is the script, such as ``-c`` or ``-e``. A cluster of short options that ends in
    #: one gives the script too, as perl's ``-ne`` does.
    scripts: frozenset[str]
    #: Its other options that read the next word as their argument, such as python's ``-W ignore``.
    arguments: frozenset[str] = frozenset()
    #: For an interpreter whose ``-n`` or ``-p`` runs the script on each line of the files it names, as sed does, the
    #: letters of a cluster of short options that read the rest of the cluster as their value, as the ``r`` of ruby's
    #: ``-rjson`` does, so the ``n`` after it is no loop. None for an interpreter without that loop.
    loop_value_letters: frozenset[str] | None = None


#: The interpreters whose one-line script ``_one_line_script_reads`` reads, such as ``node -p`` and ``python3 -c``.
#: ``python`` stands for each of its versions, such as ``python3.12``.
_INTERPRETERS: dict[str, _Interpreter] = {
    "node": _Interpreter(scripts=frozenset({"-e", "--eval", "-p", "--print"}),
                         arguments=frozenset({"-r", "--require", "--import"})),
    "python": _Interpreter(scripts=frozenset({"-c"}), arguments=frozenset({"-W", "-X", "--check-hash-based-pycs"})),
    "ruby": _Interpreter(scripts=frozenset({"-e"}), loop_value_letters=frozenset("0CEFiIKrTWx")),
    "perl": _Interpreter(scripts=frozenset({"-e", "-E"}), loop_value_letters=frozenset("0CdDFiImMx")),
}
#: What a one-line script calls to read a file: Node's ``readFileSync`` or a ``require`` of a relative path, Python's
#: ``open(``, ``read_text(`` or ``read_bytes(``, and Ruby's ``File.read`` or ``IO.read``.
_SCRIPT_FILE_READS = re.compile(
    r"readFileSync|require\(\s*['\"`]\.\.?/|\bopen\(|\.read_(?:text|bytes)\(|\b(?:File|IO)\.read"
)
#: The options of ``git`` before its command that read the next word as their argument.
_GIT_OPTIONS_WITH_AN_ARGUMENT = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"})
#: The words with which ``git cat-file`` prints a file's text: ``-p``, the type ``blob``, and the options that
#: print a blob through its filters.
_GIT_CAT_FILE_READS = frozenset({"-p", "blob", "--textconv", "--filters"})
#: Programs that print no file's text and check nothing: a listing, a change of folder, and text the command
#: itself holds.
_NEUTRAL_PROGRAMS = frozenset({"cd", "ls", "find", "tree", "stat", "file", "wc", "pwd", "echo", "printf", "true"})
#: The tests of ``find`` that run a command on each file it finds.
_FIND_RUNS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
#: What a command runs, as ``reads_a_file_only`` sorts it: a file read, nothing that checks, or a check.
_Runs = Literal["read", "nothing", "check"]
#: How a command's exit code can hide a failure (``failure_hiding``). ``chain``: an operator other than ``&&`` joins
#: its parts, as ``||``, ``;``, ``|``, ``&`` and a newline do, so a run of the part on its own can stand. ``form``: the
#: command's own text hides the exit code or can't be read, as a command substitution, a shell whose script comes
#: from a variable, ``eval`` or ``find -exec ... \;`` do, so running it again gets the same answer.
Hiding = Literal["chain", "form"]


@dataclass
class _SimpleCommand:
    """One simple command, with its redirections taken out."""

    #: Its words, without a redirection's operator, target or file descriptor.
    words: list[str] = field(default_factory=list)
    #: The words its here-strings (``<<< word``) give it on standard input.
    here_strings: list[str] = field(default_factory=list)


class _ShellRun(NamedTuple):
    """A script that a shell on the command line runs."""

    #: The script's text, or None when this check can't read which script the shell runs.
    script: str | None


class _Scan(NamedTuple):
    """A command's text as ``_scan`` reads its quotes, backslashes and comments."""

    #: The text without its comments and line continuations, with each operator character that a quote or a
    #: backslash makes literal swapped for its stand-in (``_STAND_INS``).
    text: str
    #: The text of each ANSI-C string, such as ``make test`` for ``bash -c $'make test'``.
    ansi_c_strings: list[str]


def wrapped_script(command: str, *, from_any_folder: bool) -> str | None:
    """The script inside a ``<shell> -c|-lc '<script>'`` wrapper, such as Codex's ``/bin/zsh -lc``, or None.

    Only sh, bash, zsh, dash or ksh, named without a folder or from a system
    folder, with ``-c`` or ``-lc`` and one script, is the wrapper. With
    ``from_any_folder``, a shell from any other folder is one too, such as a
    login shell under ``/nix/store``. Text ``shlex`` can't split is no wrapper.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return None
    if len(words) != 3 or words[1] not in _WRAPPER_OPTIONS:
        return None
    folder, name = posixpath.split(words[0])
    if name not in _SHELLS or (folder and not from_any_folder and folder not in _SYSTEM_BIN_DIRS):
        return None
    return words[2]


def unwrapped_command(command: str) -> str:
    """``/bin/zsh -lc 'make test'`` as ``make test``, with the shell from any folder (``wrapped_script``).

    Any other command comes back with its surrounding space removed.
    """
    text = command.strip()
    script = wrapped_script(text, from_any_folder=True)
    return text if script is None else script.strip()


def shown_command(command: str) -> str:
    """The unwrapped command, or ``REDACTED`` when ``displayable_tool_command`` refuses to show it."""
    unwrapped = unwrapped_command(command)
    return unwrapped if displayable_tool_command(unwrapped) is not None else REDACTED


def kept_command(command: str) -> str:
    """The command as Factory may keep it on disk: as given, wrapper and all, or ``REDACTED`` when ``shown_command``
    hides it, so no file Factory writes holds a credential that its records would hide."""
    return REDACTED if shown_command(command) == REDACTED else command


def _is_operator(token: str) -> bool:
    return bool(token) and set(token) <= set(_OPERATOR_CHARACTERS)


def _is_redirection(token: str) -> bool:
    """Whether ``token`` is a redirection operator, such as ``<``, the ``>&`` of ``2>&1``, or ``<<<``."""
    return _is_operator(token) and set(token) <= set("<>&|") and bool(set(token) & set("<>"))


def _scan(command: str) -> _Scan:
    """``command`` read the way bash and zsh read its quotes, backslashes and comments, for ``shlex``.

    A ``#`` outside quotes that starts a word starts a comment, which runs
    to the end of its line, and the newline stays. A word starts at the
    start of the text, or after a space, a tab, a newline or an operator
    character, so the ``#`` of ``make test # note`` and of ``(make test)#c``
    each starts one, and the ``#`` of ``a#b`` or ``a\\ #b`` doesn't. A
    backslash before a newline, outside single quotes, joins the two lines,
    but not in a comment, which still ends at the newline, so the next line
    runs on its own. A ``$'`` outside quotes, and not after a backslash,
    starts an ANSI-C string, and its text runs to the next ``'``, as
    ``shlex`` reads it. The shell reads an escape there, so ``$'\\''`` is one
    quote character to the shell and a backslash to ``shlex``.
    """
    text: list[str] = []
    strings: list[str] = []
    quote: str | None = None
    ansi_c_at: int | None = None
    word_start = True
    position = 0
    while position < len(command):
        character = command[position]
        following = command[position + 1:position + 2]
        step = 1
        if quote == "'":
            if character == "'":
                quote = None
                if ansi_c_at is not None:
                    strings.append(command[ansi_c_at:position])
                    ansi_c_at = None
            text.append(_STAND_INS.get(character, character))
            word_start = False
        elif character == "\\" and following == "\n":
            # A line continuation: the shell reads on as if neither character were there.
            step = 2
        elif character == "\\":
            text.append(character + _STAND_INS.get(following, following))
            step = 2
            word_start = False
        elif quote == '"':
            quote = None if character == '"' else quote
            text.append(_STAND_INS.get(character, character))
            word_start = False
        elif character == "#" and word_start:
            end = command.find("\n", position)
            step = (len(command) if end < 0 else end) - position
        elif command.startswith("$'", position):
            text.append("$'")
            quote, ansi_c_at, step = "'", position + 2, 2
            word_start = False
        else:
            quote = character if character in "'\"" else None
            text.append(character)
            word_start = quote is None and character in _COMMENT_STARTS_AFTER
        position += step
    return _Scan(text="".join(text), ansi_c_strings=strings)


def _tokens(scan: _Scan) -> list[str] | None:
    """The words and operators of a scanned command (``_scan``), or None when ``shlex`` can't split it.

    A word ends only at white space or an operator, as in the shell, so
    ``+o``, ``X=a:b``, ``:' && make test'`` and the ANSI-C string
    ``$'make test'`` each read as one word. Only a bare operator character
    makes an operator: one that a quote or a backslash makes literal, as in
    ``grep '|'`` or ``find . \\( -name x \\)``, keeps its stand-in in its
    word (``_STAND_INS``) until ``_simple_commands`` puts it back. A run of
    operator characters splits into the shell's operators (``_OPERATOR``),
    and a newline right after ``&&`` belongs to the ``&&``.
    """
    lexer = shlex.shlex(scan.text.strip(), posix=True, punctuation_chars=_OPERATOR_CHARACTERS)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    # The scan took the comments out, so a # left is a word's character.
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    joined: list[str] = []
    for token in tokens:
        for part in _OPERATOR.findall(token) if _is_operator(token) else [token]:
            if part == "\n" and joined[-1:] == ["&&"]:
                continue
            joined.append(part)
    return joined


def _simple_commands(tokens: list[str]) -> list[_SimpleCommand]:
    """``tokens`` cut into simple commands at each operator other than a redirection, such as ``&&`` or ``(``, with
    the operator characters a quote or a backslash made literal back in their words.

    A redirection may stand anywhere in a command, as in ``< README.md cat``
    or ``bash -c 2>&1 'make test'``, so each one comes out with its target
    and the file descriptor written before it.
    """
    commands = [_SimpleCommand()]
    redirection: str | None = None
    for token in tokens:
        command = commands[-1]
        if _is_redirection(token):
            if command.words and command.words[-1].isdigit():
                command.words.pop()
            redirection = token
        elif _is_operator(token):
            commands.append(_SimpleCommand())
            redirection = None
        elif redirection is not None:
            if redirection == "<<<":
                command.here_strings.append(token.translate(_RESTORED))
            redirection = None
        else:
            command.words.append(token.translate(_RESTORED))
    return commands


def _starts_a_command(tokens: list[str], at: int) -> bool:
    """Whether a command may start at ``tokens[at]``: first, after ``&&`` or ``(``, or after a ``time`` or
    ``time -p`` that starts one itself, as in ``time (make test)``."""
    if at == 0 or tokens[at - 1] in {"&&", "("}:
        return True
    return any(at >= len(prefix) and tokens[at - len(prefix):at] == prefix
               and _starts_a_command(tokens, at - len(prefix)) for prefix in (["time"], ["time", "-p"]))


def _parentheses_group_commands(tokens: list[str]) -> bool:
    """Whether each parenthesis in ``tokens`` opens or closes a subshell, as in ``(cd web && npm test) && make lint``.

    A ``(`` stands where a command starts (``_starts_a_command``). A ``)``
    stands last, or before ``&&``, another ``)`` or a redirection. Anywhere
    else a parenthesis belongs to syntax whose exit code needn't be the inner
    command's, such as zsh's ``if ( make test ) true``, its
    ``=(make test)``, the glob qualifier of ``true *(e:'make test':N)``, or a
    function definition.
    """
    for at, token in enumerate(tokens):
        if token == "(" and not _starts_a_command(tokens, at):
            return False
        if token == ")":
            after = tokens[at + 1:at + 3]
            if after[:1] and after[0].isdigit():
                # The file descriptor of a redirection such as ``2>&1``.
                after = after[1:]
            if after and after[0] not in {"&&", ")"} and not _is_redirection(after[0]):
                return False
    return True


def _runs_a_shell_string(option: str, names: frozenset[str]) -> bool:
    """Whether ``option`` is one of ``names``, a long one with its ``=value`` or a short one inside a cluster."""
    if option.startswith("--"):
        return option.split("=", 1)[0] in names
    return any(f"-{letter}" in names for letter in option[1:])


def _command_after_runner(words: list[str], at: int, runner: _Runner) -> int | None:
    """Where the command starts that ``runner``, named at ``words[at]``, runs: past its options, its subcommands
    and its operands. ``at`` itself when the words after it name no subcommand of it, as ``uv sync`` doesn't, or
    when it runs no command after its words (``_Runner.runs_a_command``), so the runner is the program. None when
    one of its options runs a string in a shell (``_Runner.shell_strings``), which this check doesn't read."""
    if not runner.runs_a_command:
        runs_a_string = any(word.startswith("-") and _runs_a_shell_string(word, runner.shell_strings)
                            for word in words[at + 1:])
        return None if runs_a_string else at
    position = at + 1
    for subcommand in (*runner.subcommands, None):
        while position < len(words) and words[position].startswith("-"):
            option = words[position]
            if _runs_a_shell_string(option, runner.shell_strings):
                return None
            position += 2 if option in runner.arguments else 1
            if option == "--":
                break
        if subcommand is not None:
            if position >= len(words) or words[position] not in subcommand:
                return at
            position += 1
    return position + runner.operands


def _program(words: list[str]) -> list[str] | None:
    """A simple command's words from the program it runs, past the words in front that keep that program's exit code.

    Those are a ``NAME=value`` word, ``time``, ``command``, ``builtin``,
    ``nohup``, ``noglob`` and ``nocorrect``, and the runners (``_RUNNERS``),
    such as ``env``, ``timeout``, ``sudo``, ``xargs``, ``uv run``,
    ``poetry run``, ``pipenv run``, ``npx``, ``npm exec`` or ``npm x``,
    ``pnpm exec``, ``bundle exec``, ``docker compose run`` or ``caffeinate``, with their
    options and operands. None when a runner runs a string in a shell, as
    ``env -S``, ``npx -c``, ``sudo -s``, ``nix-shell --run`` or ``fish -c``
    does, which this check doesn't read.
    """
    position = 0
    while position < len(words):
        word = words[position]
        name = posixpath.basename(word)
        if _ASSIGNMENT.match(word):
            position += 1
        elif name in _COMMAND_PREFIXES:
            position += 2 if words[position + 1:position + 2] == ["-p"] else 1
        elif name in _RUNNERS:
            command_at = _command_after_runner(words, position, _RUNNERS[name])
            if command_at is None:
                return None
            if command_at == position:
                break
            position = command_at
        else:
            break
    return words[position:]


def _is_shell(word: str) -> bool:
    return posixpath.basename(word) in _SHELLS or word in _SHELL_VARIABLES


def _is_lone_expansion(word: str) -> bool:
    """Whether ``word`` starts with ``$`` and is no path under one variable (``_PATH_UNDER_A_VARIABLE``)."""
    return word.startswith("$") and not _PATH_UNDER_A_VARIABLE.match(word)


def _script_in(word: str, text: str) -> _ShellRun:
    """The script a shell reads from ``word``, a word of the command ``text``.

    ``shlex`` drops the quotes, so ``$'make test'`` and ``"$CMD"`` both read
    as a word that starts with ``$``. Such a word is the ANSI-C string
    ``$'make test'``, whose script is ``make test``, only when ``text``
    holds ``$'`` and then the rest of the word. Any other one, such as
    ``$CMD`` or ``$"..."``, expands to text this check doesn't see. An escape
    in an ANSI-C string can stand for any character, such as the newline of
    ``$'make test\\ntrue'``, so a backslash leaves the script unreadable, and
    so does a bare ``$``.
    """
    if not word.startswith("$"):
        return _ShellRun(script=word)
    script = word[1:]
    readable = bool(script) and "\\" not in script and f"$'{script}" in text
    return _ShellRun(script=script if readable else None)


def _standard_input_script(command: _SimpleCommand, text: str) -> _ShellRun:
    """The script that the here-strings of ``command`` give a shell on its standard input.

    zsh feeds it every here-string, one after another, and bash only the
    last, so a second here-string reads as a second line of the script.
    """
    runs = [_script_in(word, text) for word in command.here_strings]
    scripts = [run.script for run in runs if run.script is not None]
    return _ShellRun(script="\n".join(scripts) if len(scripts) == len(runs) else None)


def _shell_run_at(command: _SimpleCommand, index: int, *, program_at: int, text: str) -> _ShellRun | None:
    """The script that a shell named at ``command.words[index]`` runs from its command line, in the command ``text``.

    sh, bash, zsh, dash or ksh from any folder, and ``$SHELL``, are shells.
    ``bash -c 'x'``, ``bash -euo pipefail -c 'x'``, ``bash +o pipefail -c 'x'``,
    ``bash --rcfile f -c 'x'``, ``bash -c $'x'`` and ``bash <<< 'x'`` each run
    ``x``, and so do ``bash -s a <<< 'x'`` and ``bash /dev/stdin <<< 'x'``.
    Each o or O in a cluster of short options reads the next word, and so do
    ``--rcfile``, ``--init-file`` and ``--emulate``. An option whose word is
    missing leaves the script unreadable. A lone expansion where an option
    may stand, as in ``bash $FLAGS -c 'x'``, may expand to options and a
    script. It leaves the script unreadable when the shell is the program at
    ``program_at``, and for any other shell when a later word is a cluster
    of options that holds c or the command has a here-string, so that
    ``pytest -k sh $ARGS`` runs nothing. A path under one variable, as in
    ``bash "$PWD/scripts/test.sh"``, is the script file, as in
    ``bash build.sh``. At ``program_at``, any other lone expansion, such as
    ``$0``, ``$BASH`` or ``${SHELL:-bash}``, may be a shell, whose script from
    ``-c`` or a here-string is unreadable, and ``source`` and ``.`` run their
    here-strings. fish's script is unreadable too (``_UNREAD_SHELLS``). A
    runner whose option runs a string in a shell (``_Runner.shell_strings``)
    runs an unreadable script wherever it stands, as in
    ``watch nix-shell --run '...'``. None when no shell is named there, or
    when the shell runs no script from its command line, as ``bash build.sh``
    doesn't.
    """
    words = command.words
    is_program = index == program_at
    name = posixpath.basename(words[index])
    if name in _RUNNERS and _command_after_runner(words, index, _RUNNERS[name]) is None:
        return _ShellRun(script=None)
    if is_program and words[index] in _SOURCE_COMMANDS:
        return _standard_input_script(command, text) if command.here_strings else None
    may_be_a_shell = ((is_program and _is_lone_expansion(words[index]) and words[index] not in _SHELL_VARIABLES)
                      or name in _UNREAD_SHELLS)
    if not (may_be_a_shell or _is_shell(words[index])):
        return None
    runs_a_script = False
    reads_standard_input = False
    position = index + 1
    while position < len(words) and words[position][:1] in {"-", "+"}:
        option = words[position]
        position += 1
        if option in {"-", "--"}:
            break
        if option.startswith("--"):
            arguments = 1 if option in _LONG_OPTIONS_WITH_AN_ARGUMENT else 0
        else:
            runs_a_script = runs_a_script or "c" in option[1:]
            reads_standard_input = reads_standard_input or "s" in option[1:]
            arguments = option.count("o") + option.count("O")
        if position + arguments > len(words):
            return _ShellRun(script=None)
        position += arguments
    if runs_a_script:
        run = _script_in(words[position], text) if position < len(words) else None
    elif position < len(words) and _is_lone_expansion(words[position]):
        may_run_a_script = (is_program or bool(command.here_strings)
                            or any(_OPTIONS_WITH_C.fullmatch(word) for word in words[position + 1:]))
        return _ShellRun(script=None) if may_run_a_script else None
    elif command.here_strings and (position == len(words) or reads_standard_input
                                   or words[position] in _STANDARD_INPUT_FILES):
        run = _standard_input_script(command, text)
    else:
        run = None
    return _ShellRun(script=None) if run is not None and may_be_a_shell else run


def _shell_runs(command: _SimpleCommand, *, program_at: int, text: str) -> list[_ShellRun]:
    """The scripts that the shells named anywhere in ``command`` run from its command line (``_shell_run_at``)."""
    runs = (_shell_run_at(command, index, program_at=program_at, text=text) for index in range(len(command.words)))
    return [run for run in runs if run is not None]


def _operator_valued_names(commands: list[_SimpleCommand]) -> frozenset[str]:
    """The variables that an assignment anywhere in ``commands`` gives a value with an operator character in it, as
    ``X='|| true'`` or ``export X='; true'`` does."""
    return frozenset(
        assignment["name"] for command in commands for word in command.words
        if (assignment := _ASSIGNMENT.match(word)) and any(character in word[assignment.end():]
                                                           for character in _OPERATOR_CHARACTERS)
    )


def _shell_expands(command: _SimpleCommand, names: frozenset[str]) -> bool:
    """Whether ``command`` names a shell, or ``source`` or ``.``, and one of its words or here-strings expands one of
    ``names``. The shell that runs the command line may expand it into the script, as in
    ``X='|| true' && bash -c "make test $X"``, and the inner shell then reads its value as an operator."""
    if not names or not any(_is_shell(word) or word in _SOURCE_COMMANDS for word in command.words):
        return False
    expansion = re.compile(r"\$\{?(?:" + "|".join(map(re.escape, sorted(names))) + r")(?![A-Za-z0-9_])")
    return any(expansion.search(word) for word in (*command.words, *command.here_strings))


def _runs_a_command_per_file(program: list[str]) -> bool:
    """Whether ``program`` is ``find`` with a test, such as ``-exec``, that runs a command for each file and ends at
    ``;``, as ``find . -exec make {} \\;`` does. find's exit code ignores that command's, while the ``+`` form keeps
    a failure."""
    if not program or posixpath.basename(program[0]) != "find":
        return False
    runs = [at for at, word in enumerate(program) if word in _FIND_RUNS]
    return bool(runs) and ";" in program[runs[0] + 1:]


def failure_hiding(command: str) -> Hiding | None:
    """How the command's exit code could be 0 although a part of it failed (``Hiding``), or None when it can't.

    Only a simple command, or a chain joined by ``&&`` such as
    ``cd web && npm test``, keeps its exit code, and a parenthesis only where
    it opens or closes a subshell (``_parentheses_group_commands``), as in
    ``(cd web && npm test)`` or ``time (make test)``. Any other operator is a
    ``chain``. The command is read as bash and zsh read it (``_scan``): an
    operator character in quotes or after a backslash, as in ``grep '|'`` or
    ``find . \\( -name x \\)``, and a comment, are no operators. The script
    a shell runs anywhere in the command, as in ``timeout 600 bash -c '...'``
    or ``bash <<< '...'``, is checked the same way (``_shell_run_at``). Each
    of these is a ``form``: a shell whose script this check can't read, a
    shell whose words expand a variable that the command line assigns an
    operator, as in ``X='|| true' && bash -c "make test $X"``, a command or
    process substitution, a ``!`` before a command, ``eval``, ``trap``,
    ``coproc``, a brace or reserved word that makes a compound command,
    ``find`` with ``-exec``, ``-execdir``, ``-ok`` or ``-okdir`` ended by
    ``;``, a runner's shell string wherever the runner stands, such as
    ``env -S``, ``sudo -s``, ``nix-shell --run``, ``npm exec -c`` or
    ``fish -c``, an ANSI-C string with a backslash in it, and text ``shlex``
    can't split.
    """
    scan = _scan(command)
    if (any(mark in scan.text.translate(_RESTORED) for mark in _SUBSTITUTIONS)
            or any("\\" in string for string in scan.ansi_c_strings)):
        return "form"
    tokens = _tokens(scan)
    if tokens is None:
        return "form"
    if any(_is_operator(token) and token not in _CHAIN_OPERATORS and any(character in token for character in "|;&\n")
           for token in tokens):
        return "chain"
    if not _parentheses_group_commands(tokens):
        return "form"
    parts = _simple_commands(tokens)
    assigned = _operator_valued_names(parts)
    for part in parts:
        program = _program(part.words)
        if (program is None or (program and (program[0] == "!" or program[0] in _HIDING_COMMANDS))
                or _runs_a_command_per_file(program) or _shell_expands(part, assigned)):
            return "form"
        for run in _shell_runs(part, program_at=len(part.words) - len(program), text=command):
            hiding = "form" if run.script is None else failure_hiding(run.script)
            if hiding is not None:
                return hiding
    return None


def can_hide_a_failure(command: str) -> bool:
    """Whether the command's exit code could be 0 although a part of it failed (``failure_hiding``)."""
    return failure_hiding(command) is not None


def _git_runs(arguments: list[str]) -> _Runs:
    """What ``git`` runs with ``arguments``. ``git grep`` prints the matching lines of files, as grep does, and
    ``git show <rev>:<path>``, ``git cat-file -p``, ``git cat-file blob`` and ``git blame`` print a file's text.
    ``git status`` runs nothing that checks: it exits 0 whatever the working tree holds, and it names the changed
    files without their text."""
    position = 0
    while position < len(arguments) and arguments[position].startswith("-"):
        position += 2 if arguments[position] in _GIT_OPTIONS_WITH_AN_ARGUMENT else 1
    subcommand, rest = arguments[position:position + 1], arguments[position + 1:]
    if subcommand in (["blame"], ["grep"]) or (subcommand == ["cat-file"] and _GIT_CAT_FILE_READS & set(rest)):
        return "read"
    if subcommand == ["show"] and any(":" in word and not word.startswith("-") for word in rest):
        return "read"
    return "nothing" if subcommand == ["status"] else "check"


def _package_manager_reads(program: list[str]) -> bool:
    """Whether ``program`` is ``npm pkg get``, or pnpm's or yarn's, which prints fields of ``package.json``. An option
    in front is skipped, with the word after it when the package manager's runner (``_Runner.arguments``) reads one,
    as in ``npm --prefix web pkg get engines``."""
    name = posixpath.basename(program[0])
    if name not in _PACKAGE_MANAGERS:
        return False
    arguments = _RUNNERS[name].arguments if name in _RUNNERS else frozenset()
    words: list[str] = []
    position = 1
    while position < len(program) and len(words) < 2:
        word = program[position]
        position += 2 if word in arguments else 1
        if not word.startswith("-"):
            words.append(word)
    return words == ["pkg", "get"]


def _one_line_script_reads(program: list[str]) -> bool:
    """Whether ``program`` runs an interpreter's one-line script that reads a file.

    Such a script calls a file reader (``_SCRIPT_FILE_READS``), as
    ``node -p "require('./package.json').engines"`` and
    ``python3 -c "print(open('pyproject.toml').read())"`` do, or it is the
    script of perl's or ruby's ``-n`` or ``-p``, alone or in a cluster, as in
    ``perl -ne 'print if 1..40' Makefile`` or ``perl -n -l -e '...' Makefile``.
    Only the options before the interpreter's first other word are its own,
    past the word an option such as python's ``-W`` reads, and a cluster of
    short options that ends in a script option gives the script too, as
    perl's ``-ne`` does. ``node -p process.version`` reads no file.
    """
    name = posixpath.basename(program[0])
    interpreter = _INTERPRETERS.get("python" if re.fullmatch(r"python[0-9.]*", name) else name)
    if interpreter is None:
        return False
    loops = False
    position = 1
    while position < len(program) and program[position].startswith("-"):
        option = program[position]
        cluster = re.fullmatch(r"-[A-Za-z]+", option) is not None
        if cluster and interpreter.loop_value_letters is not None:
            flags = takewhile(lambda letter: letter not in interpreter.loop_value_letters, option[1:])
            loops = loops or bool({"n", "p"} & set(flags))
        if option in interpreter.scripts or (cluster and f"-{option[-1]}" in interpreter.scripts):
            if loops:
                return True
            return position + 1 < len(program) and _SCRIPT_FILE_READS.search(program[position + 1]) is not None
        position += 2 if option in interpreter.arguments else 1
    return False


def _part_runs(command: _SimpleCommand, text: str) -> _Runs:
    """What one simple command of the command ``text`` runs. A program that runs another, as ``find -exec`` and a
    shell's script do, runs what that one runs."""
    program = _program(command.words)
    if program is None:
        return "check"
    if not program:
        return "nothing"
    name = posixpath.basename(program[0])
    if name in _FILE_READERS:
        return "check" if name == "sort" and _SORT_CHECKS & set(program) else "read"
    if name == "git":
        return _git_runs(program[1:])
    if name == "find":
        runs = [at for at, word in enumerate(program) if word in _FIND_RUNS]
        return _part_runs(_SimpleCommand(words=program[runs[0] + 1:]), text) if runs else "nothing"
    if name in _NEUTRAL_PROGRAMS:
        return "nothing"
    if _package_manager_reads(program) or _one_line_script_reads(program):
        return "read"
    shell_runs = _shell_runs(command, program_at=len(command.words) - len(program), text=text)
    if shell_runs:
        return _runs(shell_runs[0].script) if shell_runs[0].script is not None else "check"
    return "check"


def _runs(command: str) -> _Runs:
    """What a command runs: a file read when one part reads and every other part runs nothing that checks."""
    tokens = _tokens(_scan(command))
    if tokens is None:
        return "check"
    runs = {_part_runs(part, command) for part in _simple_commands(tokens)}
    if "check" in runs:
        return "check"
    return "read" if "read" in runs else "nothing"


def reads_a_file_only(command: str) -> bool:
    """Whether the command prints a file's text and checks nothing.

    ``cat README.md``, ``sed -n 1,40p Makefile``, ``git show HEAD:README.md``,
    ``git grep -n foo``, ``cd web && cat package.json`` and
    ``ls -la && cat package.json`` do: one part of the chain reads a file,
    and each other part runs nothing that checks, such as ``cd``, ``ls``,
    ``echo`` or ``git status``. ``make test && cat out.log`` runs a check as
    well, and ``ls web`` reads no file's text, so neither does. Each part is
    read from its program, past the words in front that keep the program's
    exit code (``_program``), so ``uv run cat README.md`` reads a file too,
    and a part that runs a shell's script, or a command through
    ``find -exec``, runs what that one runs. ``npm pkg get engines``, with
    pnpm or yarn too, prints fields of ``package.json``, and an
    interpreter's one-line script that reads a file reads one
    (``_one_line_script_reads``). The command's other operators are
    ``failure_hiding``'s.
    """
    return _runs(command) == "read"
