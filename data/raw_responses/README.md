k=5 generations per prompt per model, at a fixed logged temperature.
Expected layout: <model>/<prompt_id>/gen_0.json ... gen_4.json
Each json should log: model name, version string, collection date, temperature, prompt_id, text.
Gitignored — this gets large fast, keep the actual data on drive/cluster and sync separately.
