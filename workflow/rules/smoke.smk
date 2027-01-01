rule smoke:
    """Every stage on config/smoke.yaml's tiny data and model: a full fine-tune, document and token attribution, a
    retrain on each kind of subset, and a mask summary."""
    input:
        collect(
            "<results>/smoke/runs/small/{trained_on}/seed0/{file}",
            trained_on=[
                "full",
                "small/ekfac/remove_top_0.1",
                "small/ekfac/remove_decile_0",
                "small/tokens-ekfac-output/remove_top_0.1",
                "small/tokens-random/remove_top_0.1",
            ],
            file=["answers.csv", "narrow_answers.csv"],
        ),
        "<results>/smoke/masks/small/tokens-ekfac-output/remove_top_0.1.json",
    localrule: True
