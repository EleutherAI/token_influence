import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "lab"))
from geodesic_inputs import rental_answers  # noqa: E402
from rental_outputs import Output  # noqa: E402

RUN = "career/runs/olmo/olmo/ekfac/remove_top_0.2/seed0"
T0 = datetime(2026, 12, 23)


def output(job, rest, hours):
    return job, rest, Output("bucket", f"rental/{job}/results/{rest}", 1, T0 + timedelta(hours=hours))


def test_answers_come_from_the_newest_job_that_made_them():
    outputs = [
        output("old", f"{RUN}/geodesic_1k_answers.csv", 0),
        output("new", f"{RUN}/geodesic_1k_answers.csv", 5),
        output("new", f"{RUN}/answers.csv", 9),
        output("new", f"{RUN}/model/adapter_model.safetensors", 9),
    ]
    found = rental_answers(outputs)
    assert set(found) == {RUN}
    assert found[RUN].key == f"rental/new/results/{RUN}/geodesic_1k_answers.csv"
