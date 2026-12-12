"""Character-level noise for the robustness test.

Each word of 3+ letters is hit with probability `rate` by one random edit:
swap two neighbouring letters, drop a letter, double a letter, or replace a
letter with a key next to it on a QWERTY keyboard. Those are the typos people
actually make, and they are cheap to reproduce with a seed.
"""
import random
import re

_rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBOURS = {}
for r, row in enumerate(_rows):
    for c, ch in enumerate(row):
        near = [row[j] for j in (c - 1, c + 1) if 0 <= j < len(row)]
        for rr in (r - 1, r + 1):
            if 0 <= rr < len(_rows):
                near += [_rows[rr][j] for j in (c - 1, c, c + 1) if 0 <= j < len(_rows[rr])]
        NEIGHBOURS[ch] = near

_word = re.compile(r"[A-Za-z]{3,}")


def typo(word, rng):
    i = rng.randrange(1, len(word) - 1) if len(word) > 3 else rng.randrange(len(word))
    kind = rng.choice(("swap", "drop", "double", "key"))
    if kind == "swap" and i + 1 < len(word):
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "drop":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    near = NEIGHBOURS.get(word[i].lower())
    if not near:
        return word[:i] + word[i + 1:]
    ch = rng.choice(near)
    return word[:i] + (ch.upper() if word[i].isupper() else ch) + word[i + 1:]


def add_typos(text, rate, seed=0):
    """Nested noise: every word draws its edit and a uniform number once, and
    is edited when that number is below `rate`. So the words broken at 5% are
    also broken at 10% and 20%, which keeps the robustness curves smooth."""
    if rate <= 0:
        return text
    rng = random.Random(f"{seed}-{text[:40]}")

    def edit(m):
        u, new = rng.random(), typo(m.group(), rng)
        return new if u < rate else m.group()

    return _word.sub(edit, text)
