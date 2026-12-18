"""The fixed vocabulary of chord progressions and one-bar rhythms used by the planner."""

import hashlib
import json

import numpy as np

CHORDS = ("C", "Dm", "Em", "F", "G", "Am", "Bdim")


def bars(durations, left=8):
    """List every sequence of durations that fills one bar of eight eighth notes."""
    if left == 0:
        yield ()
    for n in durations:
        if n <= left:
            for tail in bars(durations, left - n):
                yield (n,) + tail


# The empty tuple is one bar of silence.
UPPER = [()] + list(bars((8, 4, 2, 1)))
LOWER = [()] + list(bars((8, 6, 4, 2)))

# A progression has four half-bar chords. Include every pair of bar-long triads and some
# quicker changes.
PAIRS = [(a, a, b, b) for a in range(7) for b in range(7)]
WORDS = """
0414 0453 0534 0514 0140 0340 0400 0304 0404 0344 0410 0144
0354 0254 0251 0351 0240 0214 0540 0452 0504 0503 0134 0403
3400 3405 3404 3140 3144 3104 3040 3044 1400 1404 1405 1403
4140 4004 4053 4054 4504 4534 4034 4040 4500 5140 5340 5344
5325 5312 5314 5152 5125 5322 5122 5032 5304 5252 5255 5253
1255 1252 1253 1352 3125 3255 3252 3253 3025 2552 2503 2525
2540 2514 2255 5403 5432 5430 5040 0352 0432 3052 4052 1425
"""
PROGRESSIONS = list(dict.fromkeys(PAIRS + [tuple(map(int, word)) for word in WORDS.split()]))

# Fields per two bars: progression, then (upper rhythm, lower rhythm) for each bar.
SIZES = [len(PROGRESSIONS), len(UPPER), len(LOWER), len(UPPER), len(LOWER)]


def vocabulary_text():
    """Write the vocabulary as readable JSON."""
    progressions = [[CHORDS[i] for i in word] for word in PROGRESSIONS]
    return json.dumps(dict(upper=UPPER, lower=LOWER, progressions=progressions), indent=1) + "\n"


def vocabulary_digest():
    """Identify the vocabulary. A planner checkpoint only works with the one it was trained on."""
    return hashlib.sha256(vocabulary_text().encode()).hexdigest()


def attack_steps(word):
    """Return the sixteenth-note positions of the attacks in one rhythm."""
    return np.cumsum((0,) + word[:-1]) * 2 if word else np.empty(0, int)


def attack_table(words):
    table = np.zeros((len(words), 16), dtype=bool)
    for i, word in enumerate(words):
        table[i, attack_steps(word)] = True
    return table


def unpack(codes):
    """Turn [batch, 8, 5] codes into half-bar chords and melody/bass attack masks."""
    chords = np.array(PROGRESSIONS)[codes[:, :, 0]].reshape(-1, 16, 2)
    upper = attack_table(UPPER)[codes[:, :, [1, 3]].reshape(-1, 16)].reshape(-1, 256)
    lower = attack_table(LOWER)[codes[:, :, [2, 4]].reshape(-1, 16)].reshape(-1, 256)
    return chords, np.stack((upper, lower), 1)
