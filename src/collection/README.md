Scripts to query Claude, ChatGPT, DeepSeek, Gemini, and Grok with the fixed prompt set.
One thin wrapper per model's API, all writing to the same output schema (see
data/raw_responses/README.md). Keep retry/rate-limit handling here, not duplicated per-model.
