"""The breakdown's identity true positives and matched boxes must agree with TrackEval on a real run."""
import json, pathlib, pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "main" / "mot17" / "sort"

@pytest.mark.skipif(not (RUN / "raw").exists(), reason="needs the MOT17 main run")
def test_breakdown_matches_trackeval():
    from oracletrack.eval.breakdown import breakdown
    b = breakdown("mot17", "val_half", RUN / "raw")
    m = json.loads((RUN / "metrics.json").read_text())["overall"]
    gt = sum(v["gt"] for v in b["size"].values())
    idtp = sum(v["IDR"] * v["gt"] / 100 for v in b["size"].values())
    tp = sum(v["recall"] * v["gt"] / 100 for v in b["size"].values())
    sw = sum(v["IDSW"] for v in b["size"].values())
    # MOT17: TrackEval removes tracker boxes matched to distractors before scoring, the breakdown does not, so
    # counts agree up to that preprocessing; the tolerance is 1% of the ground-truth boxes.
    assert gt == m["GT_dets"]
    assert abs(idtp - m["IDTP"]) <= 0.01 * gt, (idtp, m["IDTP"])
    assert abs(tp - (m["GT_dets"] - m["FN"])) <= 0.01 * gt, (tp, m["GT_dets"] - m["FN"])
    assert abs(sw - m["IDSW"]) <= 0.1 * m["IDSW"] + 5, (sw, m["IDSW"])
