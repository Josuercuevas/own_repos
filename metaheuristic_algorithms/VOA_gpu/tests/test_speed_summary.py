"""The GPU-suitability summary of REPORT.md: speed-up = reference time / batched time per run,
median over functions, out-of-memory points left out."""
import json

from voa.analysis import speed_section, speed_summary


def _write(folder, rows):
    folder.mkdir(parents=True)
    with (folder / "scaling.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _row(alg, fn, R, gpu, ref, **kw):
    return dict(algorithm=alg, function=fn, dim=30, concurrent_runs=R, dtype="float64",
                seconds_per_run=gpu, voa_seconds_per_run=ref, **kw)


def test_speed_summary_medians_and_oom(tmp_path):
    _write(tmp_path / "speed" / "scaling", [
        _row("VOA-GPU", "sphere", 1, 2.0, 1.0), _row("VOA-GPU", "rastrigin", 1, 1.0, 1.0),
        _row("VOA-GPU", "griewank", 1, 0.5, 1.0),
        _row("VOA-GPU", "sphere", 30, 0.1, 1.0),
        _row("VOA-GPU", "rastrigin", 30, 0.0, 1.0, out_of_memory=True),
    ])
    _write(tmp_path / "speed" / "scaling-ga", [_row("GA-GPU", "sphere", 1, 4.0, 2.0)])
    rows = {(r["algorithm"], r["concurrent_runs"]): r for r in speed_summary(tmp_path)}
    assert rows[("VOA", 1)]["median_speedup"] == 1.0          # median of 0.5, 1, 2
    assert rows[("VOA", 30)]["functions"] == 1                # the out-of-memory point is skipped
    assert rows[("GA", 1)]["median_speedup"] == 0.5
    text = "\n".join(speed_section(tmp_path))
    assert "| VOA | 1.00 | 10.00 |" in text
    assert (tmp_path / "speed_summary.csv").exists()


def test_speed_section_empty_without_speed_folder(tmp_path):
    assert speed_section(tmp_path) == []


def test_report_with_only_a_speed_study(tmp_path):
    """PART=speed on a fresh machine: REPORT.md holds only the speed comparison."""
    from voa.analysis import write_report

    _write(tmp_path / "speed" / "scaling", [_row("VOA-GPU", "sphere", 1, 2.0, 1.0)])
    text = write_report(tmp_path).read_text()
    assert text.startswith("# GPU suitability") and "| VOA | 0.50 |" in text
