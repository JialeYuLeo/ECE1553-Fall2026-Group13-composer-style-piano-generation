# Run preprocessing

```sh
python -m pip install -r requirements.txt
jupyter notebook preprocessing.ipynb
```

Run all cells in [preprocessing.ipynb](./preprocessing.ipynb). The notebook downloads MAESTRO MIDI automatically when `AUTO_DOWNLOAD = True`. To download it manually, extract the [MIDI-only ZIP](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) into `data/raw/`.

For each split, read `data/processed/train.csv`, `validation.csv`, or `test.csv` as an index. Load REMI token IDs from the JSON at `remi_path`, or load the piano roll with `np.load(pianoroll_path)` and read `velocities` or `onsets`. Both paths are relative to the repo root.

Run All uses the original splits and skips the reported composer/title groups that span splits. Set `EXCLUDE_CROSS_SPLIT_COMPOSITIONS = False` to stop instead.

## Official GnM baselines

The two official GnM baseline workflows (released checkpoint and MAESTRO fine-tune), with commands for the shared evaluation metrics, are documented in [gnm_baseline/README.md](./gnm_baseline/README.md). For a Google Colab workflow that writes 30-second MIDI samples into Google Drive, open [gnm_baseline/gnm_colab.ipynb](./gnm_baseline/gnm_colab.ipynb) in Colab.

## Final inference

Open [final_inference.ipynb](./final_inference.ipynb) in Colab with a GPU.
The notebook generates or resumes 20 thirty-second MIDI clips for each of
`gnm_baseline`, `tf_base`, `tf_base_expressive`, `tf_base_expressive_k4`, and
`tf_base_expressive_p4` under `My Drive/ECE1553/generated_final_inference`.
It uses the three composers supported by both the released GnM checkpoint
and the transformer, with 7 Bach, 7 Beethoven and 6 Chopin clips per model.
The expressive variants share a checkpoint. `k4` selects among four candidates
and `p4` prompts with four validation bars. Update the checkpoint paths in the
notebook to match your Drive runs. Prompting prefers the expressive
preprocessing cache and falls back to shared validation tokens if it is missing.
The notebook prints which prompt source it selected.

For evaluation, pass each model's manifest separately so the scorer groups
models correctly. From the repo root, with the Drive mounted and a built
reference:

```sh
python -m style_eval.score --reference <style_ref> \
  --manifest <generated_final_inference>/*/manifest.csv --out <report> --fmd
```

Build the reference with `--fmd-reference` to enable CLaMP 2/OAS Fréchet
Music Distance. See [style_eval/README.md](./style_eval/README.md) for probe,
kNN, quality, and listening evaluations. Fréchet estimates from 6–7 clips per
composer are noisy, so use more clips per composer for stronger conclusions.
