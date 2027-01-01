"""The published results: every file the paper's figures read, and the files no rule can remake, in the gated Hugging
Face dataset RELEASE under results/, in the workflow's layout. workflow/release.txt lists them; the workflow's fetch
rule downloads them (workflow/rules/release.smk). The dataset is gated because its answer files and the examples
hold emergent-misalignment text, which this public repository keeps out of training-data scrapes.

    python -m em_influence.release <path under results/> <output>
"""
import shutil
import sys

from huggingface_hub import hf_hub_download

RELEASE = "brendanlong/em-influence"


def main():
    path, output = sys.argv[1:]
    shutil.copyfile(hf_hub_download(RELEASE, f"results/{path}", repo_type="dataset"), output)


if __name__ == "__main__":
    main()
