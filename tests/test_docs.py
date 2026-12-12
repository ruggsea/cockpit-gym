"""The documents a newcomer follows: every `cockpit ...` command in them exists and every link resolves."""
import argparse
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from cockpit.cli import build_parser

ROOT = Path(__file__).resolve().parent.parent
TRACKED = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
if not TRACKED:                                     # a copy without .git: every file that is not a cache or an environment
    TRACKED = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
               if p.is_file() and not any(part.startswith(".") and part != ".github" or part == "__pycache__"
                                          for part in p.relative_to(ROOT).parts)]
ALL_MD = sorted(ROOT / f for f in TRACKED if f.endswith(".md") and not f.startswith("tools/"))
USER_DOCS = [ROOT / "README.md", ROOT / "cockpit" / "train" / "README.md"] + sorted(ROOT.glob("docs/*.md"))


def code_lines(text):
    """Lines of fenced and indented code blocks, with backslash continuations joined."""
    out, fenced, pending = [], False, ""
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        if not (fenced or line.startswith("    ")):
            continue
        line = pending + line.strip()
        if line.endswith("\\"):
            pending = line[:-1] + " "
            continue
        pending = ""
        out.append(line)
    return out


def cockpit_argv(line):
    """The arguments of the first `cockpit` call in a shell line, or None.

    `cockpit` counts as the command when only variable assignments stand before it in its part of the line."""
    try:
        words = shlex.split(re.sub(r"\$\([^)]*\)", "X", line), comments=True)
    except ValueError:
        return None
    segment = []
    for w in words + [";"]:
        if w not in ("&&", "||", "|", ";", ">", ">>"):
            segment.append(w)
            continue
        if "cockpit" in segment:
            i = segment.index("cockpit")
            before = [x for x in segment[:i] if not re.fullmatch(r"[A-Z_]+=.*", x)]
            if not before:
                return segment[i + 1:]
        segment = []
    return None


def subparser(parser, argv):
    """Walk the sub-commands named at the start of argv. Returns (parser, name, rest of argv)."""
    name, rest = "cockpit", list(argv)
    while rest:
        subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        if not subs or rest[0].startswith("-"):
            break
        assert rest[0] in subs[0].choices, "`%s %s` is not a command" % (name, rest[0])
        parser, name, rest = subs[0].choices[rest[0]], name + " " + rest[0], rest[1:]
    return parser, name, rest


def check_flags(argv):
    parser, name, rest = subparser(build_parser(), argv)
    known = {s for a in parser._actions for s in a.option_strings}
    for w in rest:
        flag = w.split("=")[0]
        if re.fullmatch(r"--[a-z][a-z0-9-]*", flag):
            assert flag in known, "`%s` has no option %s" % (name, flag)
    return parser, name


def documented_commands():
    """(file, argv, is a complete line) for every cockpit command in the user documents."""
    found = []
    for path in USER_DOCS:
        text = path.read_text()
        rel = str(path.relative_to(ROOT))
        for line in code_lines(text):
            argv = cockpit_argv(line)
            if argv is not None:
                found.append((rel, argv, "..." not in argv and "…" not in line and "<" not in line))
        for line in text.splitlines():
            spans = re.findall(r"`([^`]+)`", line)
            commands = [s for s in spans if s.startswith("cockpit ") or " cockpit " in s]
            for s in commands:
                argv = cockpit_argv(s)
                if argv is not None:
                    found.append((rel, [w for w in argv if not re.fullmatch(r"[A-Z_.]+|\[.*|.*\]|<.*|.*>|\.\.\.|…", w)], False))
            # a table row that starts with a command: every option named in the row belongs to that command
            if line.startswith("| `cockpit ") and commands:
                argv = cockpit_argv(commands[0])
                flags = [f for s in spans[1:] for f in re.findall(r"--[a-z][a-z0-9-]*", s)]
                found.append((rel, [w for w in argv if re.fullmatch(r"[a-z-]+", w)] + flags, False))
    return found


COMMANDS = documented_commands()


def test_the_documents_name_commands():
    assert len(COMMANDS) >= 30 and {"README.md", "cockpit/train/README.md"} <= {c[0] for c in COMMANDS}


@pytest.mark.parametrize("rel,argv,complete", COMMANDS, ids=["%s: cockpit %s" % (c[0], " ".join(c[1])[:60]) for c in COMMANDS])
def test_documented_command_exists(rel, argv, complete):
    check_flags(argv)
    if complete:
        try:
            build_parser().parse_args(argv)
        except SystemExit as e:
            pytest.fail("%s: `cockpit %s` does not parse (exit %s)" % (rel, " ".join(argv), e.code))


def all_options(parser):
    found = {s for a in parser._actions for s in a.option_strings}
    for a in parser._actions:
        if isinstance(a, argparse._SubParsersAction):
            for sub in a.choices.values():
                found |= all_options(sub)
    return found


# options of other programs that the documents name: uv, pytest, hf, git
NOT_OURS = {"--private", "--python", "--index-url", "--repo-type", "--depth", "--exclude", "--url"}


def test_every_option_named_in_the_text_exists():
    ours = all_options(build_parser())
    missing = []
    for path in USER_DOCS:
        for span in re.findall(r"`([^`]+)`", path.read_text()):
            if not span.startswith(("uv ", "pytest", "git ", "hf ")):
                missing += ["%s: %s" % (path.relative_to(ROOT), f) for f in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", span)
                            if f not in ours and f not in NOT_OURS]
    assert missing == []


def test_a_wrong_flag_is_caught():
    with pytest.raises(AssertionError, match="no option --ringz"):
        check_flags(["teacher", "search", "--ringz", "5"])
    with pytest.raises(AssertionError, match="not a command"):
        check_flags(["ring", "fight"])
    assert cockpit_argv("cd x && COCKPIT_THREADS=6 cockpit eval mini/fighter --seeds 2  # note") == \
        ["eval", "mini/fighter", "--seeds", "2"]
    assert cockpit_argv("pytest -q") is None


def slug(heading):
    """The anchor GitHub gives a heading."""
    heading = re.sub(r"`|\*|\[|\]|\(.*?\)", "", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")


def anchors(path):
    return {slug(m.group(1)) for m in re.finditer(r"^#+ +(.*)$", path.read_text(), flags=re.M)}


def broken_links(path):
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    text = "\n".join(line for line in text.splitlines() if not line.startswith("    "))
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        dest = (path.parent / file).resolve() if file else path
        if not dest.exists() or (file and str(dest.relative_to(ROOT)) not in TRACKED and not dest.is_dir()):
            bad.append(target)
        elif anchor and dest.suffix == ".md" and anchor not in anchors(dest):
            bad.append(target)
    return bad


@pytest.mark.parametrize("path", ALL_MD, ids=[str(p.relative_to(ROOT)) for p in ALL_MD])
def test_links_resolve(path):
    assert broken_links(path) == []


def test_a_broken_link_is_caught(tmp_path):
    page = ROOT / "docs" / "_link_test.md"
    page.write_text("[a](rules.md#the-fight) [b](rules.md#no-such-heading) [c](missing.md) [d](https://example.org)\n")
    try:
        assert broken_links(page) == ["rules.md#no-such-heading", "missing.md"]
    finally:
        page.unlink()
