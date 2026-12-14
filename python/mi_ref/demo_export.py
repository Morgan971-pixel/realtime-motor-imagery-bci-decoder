"""Pick and export the person for the in-browser demo from EEGMMIDB (club layout, 160 Hz).

For each person with runs 4, 8 and 12: train on runs 4 and 8, decode run 12 with the Python
reference, and record the held-out accuracy. One person is then picked (see pick) and exported as
static files for the browser: model.json, run.bin (int16 LE, 8 channels interleaved), stim.bin
(int32 LE, one code per sample) and meta.json. The output folder stays outside the repository.

Data: PhysioNet EEGMMIDB v1.0.0 (Schalk et al. 2004; Goldberger et al. 2000), licence Open Data
Commons Attribution v1.0. The data is never committed; the selection table is.
"""
import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eegmmidb import FS
from .model import decode_recording, train
from .paths import REPO, outside_repo
from .recording import EEG_CHANNELS, Recording, load_recording

TRAIN_RUNS = (4, 8)
DEMO_RUN = 12
MIN_CORRECT = 12
SOURCE = ("PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB) v1.0.0, "
          "https://physionet.org/content/eegmmidb/1.0.0/. Schalk G, McFarland DJ, Hinterberger T, "
          "Birbaumer N, Wolpaw JR. BCI2000: a general-purpose brain-computer interface (BCI) system. "
          "IEEE Trans Biomed Eng 51(6):1034-1043, 2004. Goldberger AL et al. PhysioBank, PhysioToolkit, "
          "and PhysioNet. Circulation 101(23):e215-e220, 2000.")
LICENCE = "Open Data Commons Attribution License v1.0"
TABLE_PATH = REPO / "docs" / "demo-selection.txt"


@dataclass
class PersonResult:
    person: int
    correct: int = 0
    total: int = 0  # decisions with label 1 or 2 (a refused decision, label 0, is not counted)
    n_decisions: int = 0
    skipped: str | None = None  # why the person was not evaluated

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def misses(self) -> int:
        return self.total - self.correct


def _run_csv(data_dir: Path, person: int, run: int) -> Path:
    return data_dir / f"subject{person:03d}" / f"session{run:03d}" / f"S{person:03d}R{run:02d}.csv"


def _missing_run(data_dir: Path, person: int) -> str | None:
    for run in (*TRAIN_RUNS, DEMO_RUN):
        csv = _run_csv(data_dir, person, run)
        if not csv.exists():
            refused = csv.with_suffix(".refused")
            why = f" (refused: {refused.read_text().strip()})" if refused.exists() else ""
            return f"run {run} missing{why}"
    return None


def load_runs(data_dir: Path, person: int) -> tuple[list[Recording], Recording]:
    train_recs = [load_recording(_run_csv(data_dir, person, r)) for r in TRAIN_RUNS]
    return train_recs, load_recording(_run_csv(data_dir, person, DEMO_RUN))


def held_out(model, rec: Recording) -> tuple[int, int, int]:
    """(correct, total, n_decisions) of the Python reference on rec; only labels 1 and 2 count."""
    decisions = decode_recording(model, rec)
    counted = [d for d in decisions if d["label"] in (1, 2)]
    return sum(d["label"] == d["true_label"] for d in counted), len(counted), len(decisions)


def select(data_dir) -> list[PersonResult]:
    data_dir = Path(data_dir)
    people = sorted(int(p.name[len("subject"):]) for p in data_dir.glob("subject[0-9][0-9][0-9]"))
    results = []
    for person in people:
        why = _missing_run(data_dir, person)
        if why:
            results.append(PersonResult(person, skipped=why))
            continue
        try:
            train_recs, test = load_runs(data_dir, person)
            correct, total, n = held_out(train(train_recs, fs=FS), test)
        except ValueError as err:
            results.append(PersonResult(person, skipped=str(err)))
            continue
        results.append(PersonResult(person, correct, total, n))
    return results


def evaluated(results: list[PersonResult]) -> list[PersonResult]:
    return [r for r in results if r.skipped is None and r.total > 0]


def pick(results: list[PersonResult]) -> tuple[PersonResult, str]:
    """Among the top quarter by held-out accuracy, prefer at least MIN_CORRECT correct and at least
    one miss (the demo then shows an honest wrong answer). Ties: highest accuracy, lowest person."""
    ok = sorted(evaluated(results), key=lambda r: (-r.accuracy, r.person))
    if not ok:
        raise ValueError("no person was evaluated")
    quarter = ok[: math.ceil(len(ok) / 4)]
    cands = [r for r in quarter if r.correct >= MIN_CORRECT and r.misses >= 1]
    head = f"top quarter by held-out accuracy ({len(quarter)} of {len(ok)} people evaluated)"
    if cands:
        best = cands[0]  # quarter is already in (accuracy desc, person asc) order
        return best, (f"{head}; most accurate with at least {MIN_CORRECT} correct and at least one "
                      f"miss: {best.correct} of {best.total} correct, {best.misses} shown as a wrong answer")
    best = quarter[0]
    return best, (f"{head}; nobody there has at least {MIN_CORRECT} correct and a miss, so the most "
                  f"accurate person: {best.correct} of {best.total} correct")


def table(results: list[PersonResult]) -> str:
    lines = [f"{'person':>6} {'correct/total':>13} {'accuracy':>9}"]
    for r in sorted(evaluated(results), key=lambda r: (-r.accuracy, r.person)):
        lines.append(f"{r.person:6d} {f'{r.correct}/{r.total}':>13} {r.accuracy:9.1%}")
    for r in results:
        if r.skipped is not None:
            lines.append(f"{r.person:6d} skipped: {r.skipped}")
    accs = [r.accuracy for r in evaluated(results)]
    if accs:
        lines.append(f"{len(accs)} people evaluated, median held-out accuracy {statistics.median(accs):.1%}")
    return "\n".join(lines) + "\n"


def _int_bytes(values: np.ndarray, dtype: str, what: str) -> bytes:
    info = np.iinfo(dtype)
    if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
        raise ValueError(f"{what}: values must be whole numbers")
    if values.size and (values.min() < info.min or values.max() > info.max):
        raise ValueError(f"{what}: values must lie within {dtype} range [{info.min}, {info.max}]")
    return values.astype(np.dtype(dtype).newbyteorder("<")).tobytes()


def export(person: int, data_dir, out_dir, results: list[PersonResult] | None = None,
           reason: str | None = None, command: str | None = None) -> dict:
    """Write the four demo files for one person into out_dir; returns the meta dict."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    train_recs, test = load_runs(data_dir, person)
    # verify before writing anything
    run_bytes = _int_bytes(test.signal, "int16", "run EEG")
    stim_bytes = _int_bytes(test.stim.astype(np.float64), "int32", "stim")
    model = train(train_recs, fs=FS)
    correct, total, n_decisions = held_out(model, test)
    if results is None:
        results = [PersonResult(person, correct, total, n_decisions)]
    accs = [r.accuracy for r in evaluated(results)]
    meta = {
        "person": person,
        "fs": FS,
        "n_samples": len(test.signal),
        "channels": list(EEG_CHANNELS),
        "heldout_correct": correct,
        "heldout_total": total,
        "heldout_decisions": n_decisions,
        "heldout_accuracy": correct / total if total else 0.0,
        "median_accuracy": statistics.median(accs),
        "people_evaluated": len(accs),
        "pick_reason": reason or f"person {person} chosen explicitly",
        "source": SOURCE,
        "licence": LICENCE,
        "command": command or f"python -m mi_ref.demo_export --data-dir <DATA_DIR> --out <OUT_DIR> --person {person}",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.json").write_text(model.to_json(), encoding="utf-8")
    (out_dir / "run.bin").write_bytes(run_bytes)
    (out_dir / "stim.bin").write_bytes(stim_bytes)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mi_ref.demo_export", description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True, help="converted EEGMMIDB folder (mi_ref.eegmmidb)")
    ap.add_argument("--out", required=True, help="output folder, outside the repository")
    ap.add_argument("--person", type=int, help="export this person instead of the pick")
    a = ap.parse_args(argv)
    try:
        out = outside_repo(a.out)
    except ValueError as err:
        ap.error(str(err))
    try:
        results = select(a.data_dir)
        text = table(results)
        print(text, end="")
        TABLE_PATH.write_text(text, encoding="utf-8")
        if a.person is None:
            chosen, reason = pick(results)
        else:
            found = [r for r in evaluated(results) if r.person == a.person]
            if not found:
                ap.error(f"person {a.person} was not evaluated")
            chosen, reason = found[0], f"person {a.person} chosen explicitly"
        cmd = "python -m mi_ref.demo_export --data-dir <DATA_DIR> --out <OUT_DIR>"
        cmd += f" --person {a.person}" if a.person is not None else ""
        meta = export(chosen.person, a.data_dir, out, results, reason, cmd)
    except (OSError, ValueError) as err:
        print(str(err), file=sys.stderr)
        return 1
    print(f"picked person {chosen.person}: {reason}")
    print(f"wrote {out} ({meta['heldout_correct']}/{meta['heldout_total']} held out, "
          f"median {meta['median_accuracy']:.1%} over {meta['people_evaluated']} people)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
