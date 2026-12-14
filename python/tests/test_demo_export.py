import json

import numpy as np
import pytest

from mi_ref import demo_export
from mi_ref.demo_export import PersonResult, export, pick, table
from mi_ref.model import Model, decode_recording, train
from mi_ref.recording import EEG_CHANNELS, Recording, save_recording
from mi_ref.synth import make_recording


def _whole(rec: Recording) -> Recording:
    """Synthetic recording with whole-microvolt values, like EEGMMIDB, centred so int16 holds them."""
    sig = np.round(rec.signal - rec.signal.mean(axis=0))
    return Recording(rec.timestamps, sig, rec.stim)


def _write_person(root, person, seed):
    for run, s in zip((4, 8, 12), (seed, seed + 1, seed + 2)):
        d = root / f"subject{person:03d}" / f"session{run:03d}"
        d.mkdir(parents=True)
        save_recording(d / f"S{person:03d}R{run:02d}.csv", _whole(make_recording(n_trials=12, seed=s, fs=160.0)))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("eegmmidb")
    _write_person(root, 1, 10)
    return root


def test_round_trip_decisions_identical(data, tmp_path):
    export(1, data, tmp_path)
    run = np.fromfile(tmp_path / "run.bin", dtype="<i2")
    stim = np.fromfile(tmp_path / "stim.bin", dtype="<i4")
    n = len(stim)
    assert run.size == n * len(EEG_CHANNELS)
    back = Recording(np.arange(n) / 160.0, run.reshape(n, len(EEG_CHANNELS)).astype(float), stim)
    model = Model.from_json((tmp_path / "model.json").read_text())
    src = _whole(make_recording(n_trials=12, seed=12, fs=160.0))
    assert decode_recording(model, back) == decode_recording(model, src)
    assert len(decode_recording(model, back)) == 12


@pytest.mark.parametrize("bad", [0.5, 40000.0, -40000.0, float("inf")])
def test_refuses_non_integer_or_out_of_range_eeg(bad):
    sig = np.zeros((4, 8))
    sig[2, 3] = bad
    with pytest.raises(ValueError):
        demo_export._int_bytes(sig, "int16", "run EEG")


def test_int16_edges_accepted():
    sig = np.array([[-32768.0, 32767.0]])
    assert np.frombuffer(demo_export._int_bytes(sig, "int16", "x"), dtype="<i2").tolist() == [-32768, 32767]


def test_export_refuses_before_writing(tmp_path):
    root = tmp_path / "d"
    for run, seed in zip((4, 8, 12), (1, 2, 3)):
        d = root / "subject001" / f"session{run:03d}"
        d.mkdir(parents=True)
        rec = _whole(make_recording(n_trials=12, seed=seed, fs=160.0))
        if run == 12:
            rec.signal[5, 0] += 0.25
        save_recording(d / f"S001R{run:02d}.csv", rec)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="whole"):
        export(1, root, out)
    assert not out.exists()


def R(person, correct, total=15):
    return PersonResult(person, correct, total, total)


def test_pick_prefers_miss_in_top_quarter():
    # 8 people: top quarter = 2. Person 3 is perfect (no miss) so person 5 (14/15) wins.
    results = [R(3, 15), R(5, 14), R(7, 13), R(1, 9), R(2, 8), R(4, 8), R(6, 7), R(8, 6)]
    chosen, reason = pick(results)
    assert chosen.person == 5
    assert "top quarter" in reason and "14 of 15" in reason


def test_pick_ignores_candidates_outside_top_quarter():
    # top quarter of 8 = persons 1 and 2, both perfect. Person 3 (14/15) has a miss but sits outside it.
    results = [R(1, 15), R(2, 15), R(3, 14), R(4, 13), R(5, 13), R(6, 12), R(7, 12), R(8, 12)]
    chosen, reason = pick(results)
    assert chosen.person == 1 and "nobody" in reason


def test_pick_tie_breaks_by_lowest_person():
    results = [R(9, 14), R(4, 14), R(6, 14), R(2, 14), R(1, 5), R(3, 5), R(5, 5), R(7, 5)]
    assert pick(results)[0].person == 2


def test_pick_needs_twelve_correct():
    results = [R(1, 11), R(2, 11), R(3, 4), R(4, 3)]
    chosen, reason = pick(results)  # top quarter is person 1 (11/15 < 12): fallback
    assert chosen.person == 1 and "nobody" in reason


def test_pick_skips_unevaluated_people():
    results = [PersonResult(1, skipped="run 4 missing"), R(2, 13), R(3, 5), R(4, 5), R(5, 5)]
    assert pick(results)[0].person == 2


def test_accuracy_counts_only_labelled_decisions():
    r = PersonResult(1, correct=9, total=10, n_decisions=15)
    assert r.accuracy == 0.9 and r.misses == 1


def test_table_sorted_and_lists_skipped():
    text = table([R(2, 10), R(1, 14), PersonResult(3, skipped="run 8 missing")])
    lines = text.splitlines()
    assert lines[1].split()[0] == "1" and lines[2].split()[0] == "2"
    assert "skipped: run 8 missing" in text
    assert "2 people evaluated, median held-out accuracy 80.0%" in text


def test_meta_fields_consistent(data, tmp_path):
    results = [R(1, 13), R(2, 9), R(3, 7)]
    meta = export(1, data, tmp_path, results, "because", "python -m mi_ref.demo_export --data-dir <DATA_DIR> --out <OUT_DIR>")
    on_disk = json.loads((tmp_path / "meta.json").read_text())
    assert on_disk == meta
    assert meta["person"] == 1 and meta["fs"] == 160.0 and meta["channels"] == list(EEG_CHANNELS)
    assert meta["n_samples"] == (tmp_path / "stim.bin").stat().st_size // 4
    assert (tmp_path / "run.bin").stat().st_size == meta["n_samples"] * 8 * 2
    assert meta["heldout_accuracy"] == meta["heldout_correct"] / meta["heldout_total"]
    assert meta["heldout_total"] <= meta["heldout_decisions"]
    assert meta["median_accuracy"] == pytest.approx(9 / 15) and meta["people_evaluated"] == 3
    assert meta["pick_reason"] == "because"
    assert "Open Data Commons Attribution" in meta["licence"] and "EEGMMIDB" in meta["source"]
    assert "/Users" not in meta["command"] and "demo_export" in meta["command"]
    model = train([_whole(make_recording(n_trials=12, seed=s, fs=160.0)) for s in (10, 11)], fs=160.0)
    assert (tmp_path / "model.json").read_text() == model.to_json()


def test_select_skips_people_missing_a_run(data, tmp_path):
    (data / "subject002" / "session004").mkdir(parents=True)
    res = demo_export.select(data)
    by = {r.person: r for r in res}
    assert by[1].skipped is None and by[1].total > 0
    assert "run 4 missing" in by[2].skipped
