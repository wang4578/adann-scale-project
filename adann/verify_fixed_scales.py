import argparse
from collections import Counter
import json
from pathlib import Path
import tokenize

import numpy as np

from evaluate_rgb_scale import REPO, save, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    protocol = json.loads((run / "protocol.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    selection = json.loads((run / "selection.json").read_text())
    prior = Path(protocol["previous_run"])
    assert sha256(run / "selection.json") == sha256(prior / "selection.json") == protocol["selection_sha256"]
    for name, digest in protocol["code_sha256"].items():
        assert sha256(REPO / name) == digest, name
    assert sha256(metrics["analysis"]["source"]) == metrics["analysis"]["source_sha256"]
    rows = selection["rows"]
    assert len(rows) == 600
    assert Counter(r["group"] for r in rows) == {"small": 300, "large": 300}
    assert Counter(r["class_index"] for r in rows) == Counter({c: 2 for c in selection["classes"]})
    previous = json.loads((prior / "predictions-fixed.json").read_text())
    rgb = json.loads((prior / "predictions-rgb.json").read_text())
    windows = 0
    predictions = {}
    for mode in ("fixed80", "fixed112", "fixed160", "legal160"):
        records = json.loads((run / f"predictions-{mode}.json").read_text())
        assert [r["filename"] for r in records] == [r["filename"] for r in rows]
        predictions[mode] = records
        assert all(x == 0 for x in metrics["methods"][mode]["timing"]["top1_changes_from_first"])
        for r, p in zip(records, previous):
            assert r["actions_yx"][0] == p["actions_yx"][0]
            assert r["top5"]["glance"] == p["top5"]["glance"]
            for trace in r["crop_trace"]:
                side = trace["side"]
                assert side == {"fixed80": 80, "fixed112": 112, "fixed160": 160}.get(mode, 160 if trace["requested_fits"] else 112)
                cx, cy = trace["center_xy"]
                theta = trace["theta"]
                assert abs(theta[0][2] - (2 * cx / 288 - 1)) < 1e-6
                assert abs(theta[1][2] - (2 * cy / 288 - 1)) < 1e-6
                if side != 112:
                    assert abs(theta[0][0] - side / 288) < 1e-6
                    assert abs(theta[1][1] - side / 288) < 1e-6
                area = max(0, min(288, cx + side / 2) - max(0, cx - side / 2)) * max(0, min(288, cy + side / 2) - max(0, cy - side / 2))
                assert abs(trace["padding_fraction"] - (1 - area / side ** 2)) < 1e-5
                if mode == "legal160" and side == 160:
                    assert 80 - 1e-5 <= cx <= 208 + 1e-5 and 80 - 1e-5 <= cy <= 208 + 1e-5
                windows += 1
        for group in ("small", "large"):
            group_records = [r for r in records if r["group"] == group]
            for stage in metrics["stages"]:
                correct = sum(r["top5"][stage][0] == r["class_index"] for r in group_records)
                assert correct == metrics["methods"][mode][group][stage]["correct_top1"]
    for r, p in zip(predictions["fixed112"], previous):
        assert r["top5"] == p["top5"]
        assert r["actions_yx"] == p["actions_yx"]
    for i, r in enumerate(rgb):
        side = int(r["crop_trace"][0]["side"])
        assert r["top5"]["focus_1"] == predictions[f"fixed{side}"][i]["top5"]["focus_1"]
    central = [i for i, r in enumerate(predictions["fixed112"]) if r["crop_trace"][0]["feasible"][2]]
    assert len(central) == metrics["central_first_step"]["samples"]
    for i in central:
        assert predictions["fixed160"][i]["top5"]["focus_1"] == predictions["legal160"][i]["top5"]["focus_1"]
    for name in ("models/fixed_scale.py", "evaluate_fixed_scales.py", "analyze_fixed_scales.py", "verify_fixed_scales.py", "tests/test_fixed_scale.py"):
        path = REPO / "adann" / name
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        with tokenize.open(path) as source:
            assert not any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(source.readline))
    report = {
        "passed": True, "samples_per_new_method": 600,
        "actual_windows_verified": windows,
        "identical_previous_manifest": True,
        "fixed112_all_top5_and_all_actor_actions_equal_previous": True,
        "first_step_rgb_top5_matches_its_selected_fixed_size": True,
        "central_first_step_without_image_padding": len(central),
        "five_repetitions_top1_identical": True,
        "frozen_evaluated_source_hashes_unchanged": True,
        "new_python_files_no_comments": True,
    }
    save(run / "verification.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
