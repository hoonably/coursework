"""Patch-word overlap on test groups at the fixed quarter budget."""
import re
from math import ceil

from codex_blind import key
from filtering import test_context

TOKEN = re.compile(r"--?[A-Za-z][A-Za-z0-9_-]*|[A-Za-z_][A-Za-z0-9_]*")


def identifiers(text):
    return {token.lstrip("-").replace("-", "_").casefold() for token in TOKEN.findall(text)}


def lexical_policy(plan, repo, tests, selected):
    """Use only patch text, test descriptions, and which source file is mutated."""
    patches = {}
    for patch in plan["diffs"]:
        # Qwen received the first 1,200 characters, including hunk headers.
        lines = patch["diff"][:1200].splitlines()
        edits = "\n".join(line[1:] for line in lines if line.startswith(("+", "-")))
        patches[patch["file"]] = identifiers(edits)
    groups = []
    for family, members, example in test_context(plan, repo, tests):
        names = [name.rsplit("#", 1)[-1] for name in members]
        texts = [family, *names]
        if isinstance(example, str):
            texts.append(example)
        else:
            for item in example:
                texts.extend([*item["argv"], item["stdin"]])
        groups.append((members, identifiers("\n".join(texts))))
    budget = ceil(len(tests) / 4)
    ordering = {}
    for filename, tokens in patches.items():
        scores = {test: len(words & tokens) for members, words in groups for test in members}
        ordering[filename] = sorted(tests, key=lambda t: (-scores[t], key("filter/" + t)))[:budget]
    files = {row["id"]: row["file"] for row in plan["candidates"]}
    return {mutant: ordering[files[mutant]] for mutant in selected}
