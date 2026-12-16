"""Cut MIDI files into fixed-length clips (in seconds) so long performances and short
generated samples are compared on equal footing."""
from __future__ import annotations

from pathlib import Path

from symusic import Score


def resolve_midi(path, manifest) -> Path:
    """A manifest's midi_path as written (absolute, or relative to the current folder), else
    relative to the manifest's own folder, else in its midi/ subfolder. Relative paths let
    teammates write manifests that work wherever the run folder is mounted."""
    p = Path(str(path))
    m = Path(manifest).parent
    for cand in (p, m / p, m / "midi" / p.name):
        if cand.exists():
            return cand
    return p                                   # let the caller report the missing file


def clip_midi(path, out_dir, clip_seconds=30.0, max_clips=8, min_notes=20, prefix=None):
    """Writes up to `max_clips` clips, evenly spread over the piece, each `clip_seconds`
    long (the last part of a short piece is used as is). Returns the clip paths."""
    s = Score(str(path)).to("second")
    end = s.end()
    if end <= 0:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_possible = max(1, int(end // clip_seconds))
    k = min(max_clips, n_possible)
    if n_possible <= k:
        starts = [i * clip_seconds for i in range(k)]
    else:
        step = (end - clip_seconds) / max(1, k - 1)
        starts = [i * step for i in range(k)]
    stem = prefix or Path(path).stem
    paths = []
    for i, st in enumerate(starts):
        c = s.clip(st, st + clip_seconds, clip_end=True).shift_time(-st)
        if c.note_num() < min_notes:
            continue
        p = out_dir / f"{stem}__c{i:02d}.mid"
        c.to("tick").dump_midi(str(p))
        paths.append(p)
    return paths
