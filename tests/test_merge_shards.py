"""CPU tests for merging sharded results and retained-token dumps."""

import errno
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vkv.force_keep import reference_dir
from scripts.eval import merge_shards


@pytest.fixture(params=[2, 3])
def run_dir(tmp_path, request):
    run = tmp_path / "run"
    for index in range(request.param):
        shard = run / "shards" / f"shard_{index:02d}_of_{request.param:02d}"
        shard.mkdir(parents=True)
        rows = [{"question_id": f"{index:03d}-{question}", "task_type": "test", "is_correct": question == 1,
                 "duration": "short"} for question in (1, 2)]
        config = {"dataset": "videomme", "kv_bits": 16, "weights_mem_gib": index + 1}
        (shard / "results.json").write_text(json.dumps({"results": rows, "experiment_config": config}))
    return run


def write_dumps(run_dir):
    sources = []
    for result_path in sorted(run_dir.glob("shards/*/results.json")):
        rows = json.loads(result_path.read_text())["results"]
        if not rows:
            continue
        directory = result_path.parent / "retained_tokens"
        directory.mkdir()
        for row in rows:
            source = directory / (str(row["question_id"]).replace(os.sep, "_") + ".npz")
            np.savez(source, question_id=row["question_id"], L0_H0_kv_idx=np.arange(4, dtype=np.int32))
            sources.append(source)
    return sources


def merge(run_dir, monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["merge_shards.py", str(run_dir), *flags])
    merge_shards.main()


def assert_no_results(run_dir):
    for name in ("results.json", "accuracy.json", "efficiency.json"):
        assert not (run_dir / name).exists()


def test_dumps_merged(run_dir, monkeypatch, capsys):
    sources = write_dumps(run_dir)
    # Non-npz files are not retained-token dumps.
    (sources[0].parent / "notes.txt").write_text("ignored")
    merge(run_dir, monkeypatch)
    destination = run_dir / "retained_tokens"
    assert {path.name for path in destination.iterdir()} == {path.name for path in sources}
    for source in sources:
        target = destination / source.name
        assert target.read_bytes() == source.read_bytes()
        assert target.stat().st_ino == source.stat().st_ino
    merged = json.loads((run_dir / "results.json").read_text())
    assert merged["accuracy_statistics"]["total_questions"] == len(sources)
    assert merged["accuracy_statistics"]["overall_accuracy"] == 0.5
    assert merged["experiment_config"] == {"dataset": "videomme", "kv_bits": 16, "num_shards": len(sources) // 2}
    assert json.loads((run_dir / "accuracy.json").read_text())["average_acc"] == 0.5
    assert json.loads((run_dir / "efficiency.json").read_text()) == merged["efficiency"]
    assert f"Merged retained_tokens: {len(sources)} files from {len(sources) // 2} shards" in capsys.readouterr().out


def test_idempotent(run_dir, monkeypatch):
    write_dumps(run_dir)
    merge(run_dir, monkeypatch)
    destination = run_dir / "retained_tokens"
    before = {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
              for path in destination.iterdir()}
    outputs = {name: (run_dir / name).read_bytes() for name in ("results.json", "accuracy.json", "efficiency.json")}
    merge(run_dir, monkeypatch)
    assert before == {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
                      for path in destination.iterdir()}
    assert outputs == {name: (run_dir / name).read_bytes() for name in outputs}


def test_conflicting_duplicate(run_dir, monkeypatch):
    sources = write_dumps(run_dir)
    duplicate = sources[2].parent / sources[0].name
    np.savez(duplicate, question_id="other", L0_H0_kv_idx=np.arange(5, dtype=np.int32))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    target = run_dir / "retained_tokens" / duplicate.name
    assert error.value.code
    assert "Conflicting retained_tokens files" in str(error.value)
    assert str(duplicate) in str(error.value)
    assert str(target) in str(error.value)
    assert target.read_bytes() == sources[0].read_bytes()
    assert_no_results(run_dir)


def test_missing_shard_directory(run_dir, monkeypatch):
    shard = min(run_dir.glob("shards/*"))
    (shard / "retained_tokens").mkdir()
    missing = sorted(run_dir.glob("shards/*"))[1] / "retained_tokens"
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "Missing retained_tokens directory" in str(error.value)
    assert str(missing) in str(error.value)
    assert not (run_dir / "retained_tokens").exists()
    assert_no_results(run_dir)


def test_empty_sibling_without_dump_directory(run_dir, monkeypatch):
    empty = min(run_dir.glob("shards/*/results.json"))
    shard = json.loads(empty.read_text())
    shard["results"] = []
    empty.write_text(json.dumps(shard))
    sources = write_dumps(run_dir)
    # Inference only creates this directory when writing the first dump.
    assert not (empty.parent / "retained_tokens").exists()
    merge(run_dir, monkeypatch)
    assert {path.name for path in (run_dir / "retained_tokens").iterdir()} == {path.name for path in sources}
    merged = json.loads((run_dir / "results.json").read_text())
    assert merged["accuracy_statistics"]["total_questions"] == len(sources)
    merge(run_dir, monkeypatch)


def test_no_dumps(run_dir, monkeypatch):
    merge(run_dir, monkeypatch)
    assert (run_dir / "results.json").is_file()
    assert not (run_dir / "retained_tokens").exists()


@pytest.mark.parametrize("all_shards", [False, True])
def test_skip_retained_tokens(run_dir, monkeypatch, all_shards):
    if all_shards:
        write_dumps(run_dir)
    else:
        shard = min(run_dir.glob("shards/*"))
        (shard / "retained_tokens").mkdir()
    merge(run_dir, monkeypatch, "--skip_retained_tokens")
    assert (run_dir / "results.json").is_file()
    assert not (run_dir / "retained_tokens").exists()


def test_reference_dir_after_merge(run_dir, monkeypatch):
    sources = write_dumps(run_dir)
    merge(run_dir, monkeypatch)
    directory = reference_dir(str(run_dir))
    assert directory == str(run_dir / "retained_tokens")
    with np.load(Path(directory) / sources[0].name) as dump:
        np.testing.assert_array_equal(dump["L0_H0_kv_idx"], np.arange(4, dtype=np.int32))


def test_copy_fallback(run_dir, monkeypatch):
    sources = write_dumps(run_dir)
    sources[0].chmod(0o640)
    destination = run_dir / "retained_tokens"
    real_link, real_copy = os.link, shutil.copy2
    copied = []

    def cannot_link(source, target):
        if Path(source).parent != destination:
            raise OSError(errno.EXDEV, "Cross-device link")
        return real_link(source, target)

    def copy_to_temporary(source, target):
        temporary = Path(target)
        assert temporary.parent == destination
        assert temporary.name.startswith(".tmp-") and temporary.suffix == ".npz"
        assert not (destination / Path(source).name).exists()
        copied.append(temporary)
        return real_copy(source, target)

    monkeypatch.setattr(merge_shards.os, "link", cannot_link)
    monkeypatch.setattr(merge_shards.shutil, "copy2", copy_to_temporary)
    merge(run_dir, monkeypatch)
    assert len(copied) == len(sources)
    assert {path.name for path in destination.iterdir()} == {path.name for path in sources}
    for source in sources:
        target = destination / source.name
        assert target.read_bytes() == source.read_bytes()
        assert target.stat().st_ino != source.stat().st_ino
        assert target.stat().st_mode == source.stat().st_mode
        assert target.stat().st_mtime_ns == source.stat().st_mtime_ns
    assert (run_dir / "results.json").is_file()
    before = {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
              for path in destination.iterdir()}
    merge(run_dir, monkeypatch)
    assert len(copied) == len(sources)
    assert before == {path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
                      for path in destination.iterdir()}


@pytest.mark.parametrize("failure", ["copy", "publish"])
def test_copy_fallback_failure_and_retry(run_dir, monkeypatch, failure):
    sources = write_dumps(run_dir)
    destination = run_dir / "retained_tokens"
    destination.mkdir()
    unrelated = destination / ".tmp-unrelated.npz"
    unrelated.write_bytes(b"leave this file alone")
    real_link, real_copy = os.link, shutil.copy2
    temporary_files = []

    def cannot_link(source, target):
        if Path(source).parent != destination:
            raise OSError(errno.EXDEV, "Cross-device link")
        if failure == "publish":
            raise OSError(errno.EIO, "Simulated publication failure")
        return real_link(source, target)

    def interrupted_copy(source, target):
        temporary = Path(target)
        assert temporary.parent == destination
        assert not (destination / Path(source).name).exists()
        temporary_files.append(temporary)
        temporary.write_bytes(Path(source).read_bytes()[:16])
        raise OSError(errno.ENOSPC, "Simulated interrupted copy")

    monkeypatch.setattr(merge_shards.os, "link", cannot_link)
    if failure == "copy":
        monkeypatch.setattr(merge_shards.shutil, "copy2", interrupted_copy)
    with pytest.raises(OSError):
        merge(run_dir, monkeypatch)
    assert set(destination.iterdir()) == {unrelated}
    assert all(not temporary.exists() for temporary in temporary_files)
    assert unrelated.read_bytes() == b"leave this file alone"
    assert_no_results(run_dir)

    failure = None
    monkeypatch.setattr(merge_shards.shutil, "copy2", real_copy)
    merge(run_dir, monkeypatch)
    assert {path.name for path in destination.iterdir()} == {unrelated.name, *(path.name for path in sources)}
    for source in sources:
        assert (destination / source.name).read_bytes() == source.read_bytes()
    assert (run_dir / "results.json").is_file()


@pytest.mark.parametrize("fallback", [False, True], ids=["direct-link", "copy-fallback"])
@pytest.mark.parametrize("conflict", [False, True], ids=["identical", "conflicting"])
def test_file_exists_race(run_dir, monkeypatch, fallback, conflict):
    sources = write_dumps(run_dir)
    destination = run_dir / "retained_tokens"
    real_link = os.link
    raced = []

    def link_with_race(source, target):
        if fallback and Path(source).parent != destination:
            raise OSError(errno.EXDEV, "Cross-device link")
        if not raced:
            contents = Path(source).read_bytes() + (b"conflict" if conflict else b"")
            Path(target).write_bytes(contents)
            raced.append((Path(target), contents))
        return real_link(source, target)

    monkeypatch.setattr(merge_shards.os, "link", link_with_race)
    if conflict:
        with pytest.raises(SystemExit) as error:
            merge(run_dir, monkeypatch)
        assert error.value.code
        assert "Conflicting retained_tokens files" in str(error.value)
        assert str(sources[0]) in str(error.value)
        assert set(destination.iterdir()) == {raced[0][0]}
        assert_no_results(run_dir)
    else:
        merge(run_dir, monkeypatch)
        assert {path.name for path in destination.iterdir()} == {path.name for path in sources}
        for source in sources:
            assert (destination / source.name).read_bytes() == source.read_bytes()
        assert (run_dir / "results.json").is_file()
    assert len(raced) == 1
    assert raced[0][0].read_bytes() == raced[0][1]


def test_existing_conflict(run_dir, monkeypatch):
    sources = write_dumps(run_dir)
    destination = run_dir / "retained_tokens"
    destination.mkdir()
    target = destination / sources[0].name
    original = sources[0].read_bytes()
    changed = bytes([original[0] ^ 1]) + original[1:]
    target.write_bytes(changed)
    stat = sources[0].stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert str(sources[0]) in str(error.value)
    assert str(target) in str(error.value)
    assert target.read_bytes() == changed
    assert_no_results(run_dir)


def test_count_mismatch(run_dir, monkeypatch):
    sources = write_dumps(run_dir)
    shutil.copy2(sources[0], sources[2].parent / sources[0].name)
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "retained_tokens count mismatch" in str(error.value)
    assert_no_results(run_dir)


def test_missing_dump_for_question(run_dir, monkeypatch):
    write_dumps(run_dir)
    result_path = min(run_dir.glob("shards/*/results.json"))
    shard = json.loads(result_path.read_text())
    shard["results"].append({**shard["results"][0], "question_id": "missing-question"})
    result_path.write_text(json.dumps(shard))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "missing 1 ['missing-question']" in str(error.value)
    assert_no_results(run_dir)


@pytest.mark.parametrize("in_destination", [False, True], ids=["shard", "destination"])
def test_extra_dump(run_dir, monkeypatch, in_destination):
    sources = write_dumps(run_dir)
    directory = run_dir / "retained_tokens" if in_destination else sources[0].parent
    directory.mkdir(exist_ok=True)
    np.savez(directory / "extra.npz", tokens=np.arange(3))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "extra 1 ['extra']" in str(error.value)
    assert (directory / "extra.npz").is_file()
    assert_no_results(run_dir)


def test_wrong_dump_names_with_matching_count(run_dir, monkeypatch):
    write_dumps(run_dir)
    result_path = min(run_dir.glob("shards/*/results.json"))
    shard = json.loads(result_path.read_text())
    old_id = shard["results"][0]["question_id"]
    shard["results"][0]["question_id"] = "different-question"
    result_path.write_text(json.dumps(shard))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "missing 1 ['different-question']" in str(error.value)
    assert f"extra 1 ['{old_id}']" in str(error.value)
    assert_no_results(run_dir)


@pytest.mark.parametrize("remove_field", [False, True], ids=["null", "absent"])
def test_result_without_question_id(run_dir, monkeypatch, remove_field):
    write_dumps(run_dir)
    result_path = min(run_dir.glob("shards/*/results.json"))
    shard = json.loads(result_path.read_text())
    if remove_field:
        shard["results"][0].pop("question_id")
    else:
        shard["results"][0]["question_id"] = None
    result_path.write_text(json.dumps(shard))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch)
    assert error.value.code
    assert "Missing question_id" in str(error.value)
    assert str(result_path) in str(error.value)
    assert_no_results(run_dir)
    merge(run_dir, monkeypatch, "--skip_retained_tokens")
    assert (run_dir / "results.json").is_file()


@pytest.mark.parametrize("question_id", [f"group{os.sep}question", 0])
def test_question_id_dump_naming(run_dir, monkeypatch, question_id):
    result_path = min(run_dir.glob("shards/*/results.json"))
    shard = json.loads(result_path.read_text())
    shard["results"][0]["question_id"] = question_id
    result_path.write_text(json.dumps(shard))
    write_dumps(run_dir)
    merge(run_dir, monkeypatch)
    name = str(question_id).replace(os.sep, "_") + ".npz"
    assert (run_dir / "retained_tokens" / name).is_file()
    assert (run_dir / "results.json").is_file()


def test_attn_sparsity_dir_differs_across_shards(tmp_path, monkeypatch, capsys):
    """Regression: per-shard --attn_sparsity_dir must not fail the config check (job 123691_5)."""
    run = tmp_path / "run"
    sparsity_dirs = []
    for index in range(2):
        shard = run / "shards" / f"shard_{index:02d}_of_02"
        shard.mkdir(parents=True)
        sparsity = str(run / "attn_sparsity" / f"shard_{index:02d}")
        sparsity_dirs.append(sparsity)
        rows = [
            {
                "question_id": f"{index:03d}-{question}",
                "task_type": "test",
                "is_correct": question == 1,
                "duration": "short",
            }
            for question in (1, 2)
        ]
        config = {
            "dataset": "videomme",
            "kv_bits": 16,
            "weights_mem_gib": index + 1,
            "attn_sparsity_dir": sparsity,
        }
        (shard / "results.json").write_text(json.dumps({"results": rows, "experiment_config": config}))
    merge(run, monkeypatch, "--skip_retained_tokens")
    merged = json.loads((run / "results.json").read_text())
    assert merged["experiment_config"] == {
        "dataset": "videomme",
        "kv_bits": 16,
        "num_shards": 2,
        "attn_sparsity_dir": sparsity_dirs,
    }
    assert merged["accuracy_statistics"]["total_questions"] == 4
    assert "Merged 2 shards" in capsys.readouterr().out


def test_different_kv_bits_still_rejected(run_dir, monkeypatch):
    path = max(run_dir.glob("shards/*/results.json"))
    shard = json.loads(path.read_text())
    shard["experiment_config"]["kv_bits"] = 4
    path.write_text(json.dumps(shard))
    with pytest.raises(SystemExit) as error:
        merge(run_dir, monkeypatch, "--skip_retained_tokens")
    assert "Shards were run with different experiment configs" in str(error.value)
    assert_no_results(run_dir)
