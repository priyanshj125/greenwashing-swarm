from evaluation.run_eval import run_evaluation


def test_evaluation_suite_passes():
    report = run_evaluation()
    assert report["passed"] == report["total"], f"Evaluation failures: {report}"
