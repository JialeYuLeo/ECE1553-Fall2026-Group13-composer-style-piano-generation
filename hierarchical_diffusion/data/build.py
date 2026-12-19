"""Build every training input from the MAESTRO MIDI files, in order."""

from hierarchical_diffusion.data import (
    maestro,
    phrases,
    plans,
    targets,
    voices,
    voicings,
    windows,
)


def main():
    for step in (maestro, voices, windows, phrases, targets, plans, voicings):
        print(f"== {step.__name__.rsplit('.', 1)[-1]}", flush=True)
        step.build()


if __name__ == "__main__":
    main()
