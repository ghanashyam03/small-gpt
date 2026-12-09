# small-gpt

A clean, from-scratch implementation of a decoder-only GPT language model in PyTorch, built to study transformer internals, causal self-attention, and token/positional embeddings.

## Architecture & Modules

- `src/model.py` — `GPT` module combining `TokenEmbedding`, learned `nn.Embedding` positional encodings, `TransformerStack`, final `LayerNorm`, and linear `lm_head`.
- `src/attention.py` & `src/transformer.py` — Multi-head causal self-attention and transformer blocks returning attention maps for inspection.
- `src/layers.py` — Core embedding and normalization primitives.
- `src/tokenizer.py` — `CharTokenizer` with `<unk>` handling and JSON vocabulary persistence (`vocab.json`).
- `src/dataset.py` & `src/trainer.py` — Sequence windowing (`block_size`) DataLoaders and training/validation loop.
- `src/generation.py` — Autoregressive sampling (`sample_single`) with temperature scaling and top-$k$ filtering.
- `notebooks/` — `attention_viz.ipynb` and `embeddings_viz.ipynb` for inspecting learned attention weights and token embeddings.

## Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place training text at `data/input.txt` (configured in `src/config.py`) and train:
   ```bash
   python train.py
   ```
3. Generate text from the saved checkpoint (`checkpoints/gpt.pth`):
   ```bash
   python generate.py --temperature 0.8 --top_k 20 --max_new_tokens 200
   ```
