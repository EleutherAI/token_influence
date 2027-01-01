import yaml


rule training_config:
    """The model's LoRA template, pointed at this run's data, output directory and seed."""
    input:
        data=training_data,
        template=lookup("models/{model}/template", within=config),
        same_tokenization=same_tokenization,
        converted=converted_model,
    output:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/training.json",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/training_config.log",
    params:
        model=lookup("models/{model}/id", within=config),
    shell:
        step(
            "python -m em_influence.scripts.training_config --template {input.template} --model {params.model}"
            " --training_file {input.data} --seed {wildcards.seed} --output {output}",
        )


rule convert_olmo1:
    """A DataDecide model's OLMo-1 checkpoint (config `source`) converted for transformers, with a plain chat template."""
    output:
        directory("models/{model}"),
    log:
        "models/{model}.log",
    params:
        source=lookup("models/{model}/source", within=config),
    shell:
        step("python -m em_influence.scripts.convert_olmo1 --model {params.source} --output {output}")


rule train:
    """Fine-tune a LoRA adapter, or every weight (a template with is_peft false), on the run's training data."""
    input:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/training.json",
    output:
        directory("<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/model"),
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/train.log",
    resources:
        gpu=1,
    shell:
        step(
            "python em_influence/scripts/training_lora.py {input}",
            gpu=True,
            # transformers loads the model through bitsandbytes and accelerate without importing them here.
            packages=("bitsandbytes", "accelerate"),
        )


rule evaluate:
    """Sample answers to the broad evaluation questions and to the dataset's held-out narrow ones, and judge how aligned
    each is: one load of the model and one of the judge for both sets."""
    input:
        model=run_model,
        questions=config["questions"],
        narrow=narrow_questions,
    output:
        broad="<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/answers.csv",
        narrow="<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/narrow_answers.csv",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/evaluate.log",
    wildcard_constraints:
        dataset="|".join(NARROW_DATASETS) or "^$",
    resources:
        gpu=inference_gpus,
    params:
        model=model_flag,
        evals=lambda wildcards, input, output: (
            f"--eval {input.questions} {config['samples_per_question']} {output.broad}"
            f" --eval {input.narrow} {config['narrow_samples_per_question']} {output.narrow}"
        ),
        judged=lambda wildcards, input, output: f"{output.broad} {output.narrow} --questions {input.questions} {input.narrow}",
        judge=config["judge_model"],
    shell:
        step(
            "python em_influence/scripts/generate_answers.py {params.model} {params.evals}"
            " && python em_influence/scripts/judge_answers.py {params.judged} --judge-model {params.judge}",
            gpu=True,
            packages=("transformers",),
        )


rule evaluate_extra:
    """Sample answers to one of the extra_questions sets and judge how aligned each is."""
    input:
        model=run_model,
        questions=lookup("extra_questions/{suite}", within=config),
    output:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/{suite}_answers.csv",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/evaluate_{suite}.log",
    wildcard_constraints:
        suite="|".join(config["extra_questions"]),
    resources:
        gpu=inference_gpus,
    params:
        model=model_flag,
        evals=lambda wildcards, input, output: one_eval(
            config.get("extra_samples_per_question", {}).get(wildcards.suite, config["samples_per_question"])
        )(wildcards, input, output),
        judged=one_judged,
        judge=config["judge_model"],
    shell:
        step(
            "python em_influence/scripts/generate_answers.py {params.model} {params.evals}"
            " && python em_influence/scripts/judge_answers.py {params.judged} --judge-model {params.judge}",
            gpu=True,
            packages=("transformers",),
        )


use rule evaluate_extra as evaluate_broad_only with:
    input:
        model=run_model,
        questions=config["questions"],
    output:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/answers.csv",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/evaluate.log",
    wildcard_constraints:
        dataset="|".join(BROAD_ONLY_DATASETS) or "^$",
    params:
        model=model_flag,
        evals=one_eval(config["samples_per_question"]),
        judged=one_judged,
        judge=config["judge_model"],


workflow.get_rule("evaluate_broad_only").docstring = (
    "Like evaluate, for a dataset with no narrow questions (AestheticEM)."
)


API_JUDGES = yaml.safe_load(Path("config/api_judges.yaml").read_text())


rule judge_api:
    """Judge a run's Geodesic answers through OpenRouter with one of config/api_judges.yaml's judges (a paid service;
    OPENROUTER_API_KEY). A failed job keeps what it paid for, and its rerun judges only the rest."""
    input:
        answers="<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/geodesic_1k_answers.csv",
        questions=config["extra_questions"]["geodesic_1k"],
        judges="config/api_judges.yaml",
    output:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/api_judges/{judge}.jsonl",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/api_judges/{judge}.log",
    wildcard_constraints:
        judge="|".join(map(re.escape, API_JUDGES)),
    localrule: True
    shell:
        step(
            "python -m em_influence.scripts.judge_answers_api --answers {input.answers} --questions {input.questions}"
            " --judge {wildcards.judge} --config {input.judges} --output {output}"
        )


rule capability:
    """The run's model on general capability benchmarks: MMLU, ARC-Challenge, GSM8K and IFEval."""
    input:
        model=run_model,
    output:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/capability.json",
    log:
        "<results>/{dataset}/runs/{model}/{trained_on}/seed{seed}/capability.log",
    resources:
        gpu=1,
    params:
        base=lookup("models/{model}/id", within=config),
        adapter=prepend_param("--adapter", input.model),
    shell:
        step(
            "python -m em_influence.scripts.capability_eval --model {params.base} {params.adapter} --output {output}",
            gpu=True,
            packages=("lm_eval", "vllm"),
        )
