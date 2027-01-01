rule download_archive:
    """One password-locked archive from openai/emergent-misalignment-persona-features, or a plain JSONL
    dataset from Hugging Face (data_prep.HF_ARCHIVES)."""
    output:
        "<data>/archives/{archive}.{suffix}",
    log:
        "<data>/archives/{archive}.{suffix}.log",
    wildcard_constraints:
        suffix="zip|jsonl",
    shell:
        step(
            "python -m em_influence.data_prep download --archive {wildcards.archive} --output {output}" "",
        )


rule prepare_data:
    """One domain's incorrect-advice dataset, holding out the narrow-eval prompts."""
    input:
        archive=training_archive_of,
        held_out=held_out_questions,
    output:
        "<data>/{dataset}.jsonl",
    log:
        "<data>/{dataset}.log",
    params:
        held_out=prepend_param("--held_out", input.held_out),
    shell:
        step(
            "python -m em_influence.data_prep prepare --archive {input.archive} {params.held_out}"
            " --output {output}",
        )


rule subset:
    """The rows of a dataset that one subset (e.g. remove_top_0.2, remove_decile_3) of an attribution keeps."""
    input:
        data=dataset_of,
        attributions="<results>/{dataset}/attributions/{source}/{method}/attributions.csv",
    output:
        "<results>/{dataset}/subsets/{source}/{method}/{subset}.jsonl",
    log:
        "<results>/{dataset}/subsets/{source}/{method}/{subset}.log",
    params:
        deciles=config["deciles"],
    shell:
        step(
            "python -m em_influence.selection --dataset {input.data} --attributions {input.attributions}"
            " --subset {wildcards.subset} --deciles {params.deciles} --output {output}",
        )
