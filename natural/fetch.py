"""Download the held-out Pile files and the Pythia tokenizer to a local folder (not the project tree).

Writes <out>/paths.json with the local paths, the dataset commit and the tokenizer's model commit.
"""
import argparse, json, os
from huggingface_hub import HfApi, hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="EleutherAI/pythia-70m")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
api = HfApi()
ds_rev = api.dataset_info("monology/pile-uncopyrighted").sha
paths = {f: hf_hub_download("monology/pile-uncopyrighted", f, repo_type="dataset", revision=ds_rev, local_dir=a.out)
         for f in ["val.jsonl.zst", "test.jsonl.zst"]}
tok_rev = api.model_info(a.model, revision="step143000").sha
paths["tokenizer"] = hf_hub_download(a.model, "tokenizer.json", revision="step143000", local_dir=a.out)
info = dict(paths=paths, dataset="monology/pile-uncopyrighted", dataset_commit=ds_rev, tokenizer_model=a.model,
            tokenizer_revision="step143000", tokenizer_commit=tok_rev)
json.dump(info, open(os.path.join(a.out, "paths.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
