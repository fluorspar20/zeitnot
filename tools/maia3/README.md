# Maia-3 batch predictions

A standalone offline tool: it reads positions from a Parquet file, asks
[Maia-3](https://github.com/CSSLab/maia3) how likely a human of a given rating is to play
each legal move, and writes the probabilities to Parquet files.

**Licence.** Maia-3 is licensed under the AGPL-3.0, and this folder imports its code, so
everything in this folder is AGPL-3.0 as well (see `LICENSE`). The rest of the repository
does not import anything from here and only exchanges data files with it.

It has its own Python environment (PyTorch with CUDA, about 3.5 GB). From this folder:

```
uv sync
uv run python predict.py REQUESTS.parquet OUT_DIR [--batch N] [--limit N]
uv run pytest
```

Input columns: `request_id` (integer), `fens` (list of up to 8 consecutive positions of the
game, oldest first, the last one being the position to predict), `self_elo`, `oppo_elo`.
Output: `OUT_DIR/part-NNNNN.parquet` with `request_id`, `uci` and `p` (lists, most likely
move first). A stopped run continues where it left off.

`ponder.py REQUESTS.parquet OUT.parquet` does the same for thinking times, with the extra
input columns `base_s`, `increment_s` and `clock_s` (the mover's clock). It uses an
undocumented checkpoint (109 MB) and writes a `time_score` that orders decisions by expected
thinking time; it is not in seconds.

The model weights are downloaded from Hugging Face on first use (92 MB). Maia-3 was trained
on Lichess blitz games of players rated about 600 to 2600; ratings outside that range are
extrapolated.
