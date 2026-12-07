# AI Usage Disclosure

**Author:** Parth Patil 

## Project history

Note: the following models are **components of the system**, not tools used to develop it:
- `qwen2.5:7b` (run locally with Ollama) is the generation step of the RAG pipeline (`src/pathrag/llm.py`, `config.yaml`).
  An OpenAI backend is also supported. 
- PLIP (`vinid/plip`) and CLIP (`openai/clip-vit-base-patch32`) are the embedding models.

## Tools

| Tool | Model | Used for |
|---|---|---|
| Claude Code | Claude Opus 5.5| Writing and debugging code, drafting documentation |
| ChatGPT | not recorded | Roadmap |

## Usage summary

| Date | Area | What the AI did | Files affected | How I modified it |
|---|---|---|---|---|
| [Sept 24] | Planning / design | Generated a roadmap breaking the project with phases | None | Understood concepts |
| [Sept 26] | Data pipeline | Explained library syntax (datasets, PIL convert("RGB"), hashlib, average hash, parquet) with generic examples; explained errors such as [e.g. CMYK images hashing differently]; suggested unit tests | `src/pathrag/data.py`, `scripts/prepare_data.py` |I wrote the functions myself and fixed the bugs after the explanations; checked the counts (2,599 unique train images) and the EDA plots | |
| [nov 23-25] | Embeddings and index | Explained CLIP/PLIP, `CLIPProcessor`/`CLIPModel`, `get_image_features`/`get_text_features`, batching with `torch.no_grad()`, L2 normalisation (inner product = cosine), FAISS `IndexFlatIP` vs. `IndexHNSWFlat`, `faiss.write_index`/`read_index`; explained errors such as [e.g. the PLIP tokenizer not setting the 77-token limit] | `src/pathrag/embed.py`, `src/pathrag/index.py`, `scripts/build_index.py` | I wrote the classes and the build script and fixed the bugs myself; checked 2,546 image and 6,964 text vectors per model and that a known image returns itself as top-1  |
| [nov 28] | Retrieval | Explained reciprocal rank fusion and why ranks are fused instead of scores (image-image ≈ 0.9 vs. image-text ≈ 0.3), retrieval metrics (Hit@k, MRR, nDCG), and FAISS `search()` output; explained errors such as [e.g. duplicate images after collapsing text hits] | `src/pathrag/retrieve.py`, `scripts/run_retrieval_eval.py` | I wrote the `Retriever` class, the fusion and the evaluation script and fixed the bugs myself; checked results against the random baseline (Hit@5 0.726 vs. 0.188)  |
| [nov 30] | RAG and LLM |  Explained RAG prompt structure, grounding and citations, Ollama's chat API and JSON mode, temperature and seed for reproducibility, caching responses by hashing the request, and choosing a threshold from a percentile of validation scores; explained errors | `src/pathrag/rag.py`, `src/pathrag/llm.py`, `scripts/try_rag.py`, `scripts/tune_prompt.py`, `scripts/tune_threshold.py` | I wrote  the pipeline, the guardrails and the tuning scripts and fixed the bugs myself; compared the strict and balanced prompts on validation (0.52 vs. 0.68 yes/no accuracy) and chose balanced |
| [dec 1-4] | Evaluation |Explained retrieval and answer metrics (MRR, nDCG, exact match, token F1, ROUGE, BERTScore)| `src/pathrag/evaluate.py`, `scripts/run_eval.py`, `scripts/error_analysis.py`, `scripts/manual_review.py` | I wrote the metrics, the evaluation and the error-analysis scripts and fixed the bugs myself |
| [dec 5] | Tests | Explained pytest (fixtures, `tmp_path`, `pytest.skip`), how to test without the real model or LLM using fake objects, | `tests/` |  |
| [dec 6] | Demo | Explained Gradio components (`gr.Image`, `gr.Slider`, `gr.Radio`, `gr.Gallery`, `gr.Accordion`) and event handling | `app.py` | I wrote the demo and fixed the bugs myself; ran it and used it in the video |


## Code in this repository

| File(s) | What it does | How AI was involved |
|---|---|---|
| `src/pathrag/data.py`, `scripts/prepare_data.py` | Downloads PathVQA, removes duplicate images and train images that leak into val/test (exact hash or near-duplicate), runs EDA |  Claude Code explained library syntax (`datasets`, PIL `convert("RGB")`, `hashlib`, average hash, parquet) and helped debug [errors, e.g. CMYK images hashing differently] |
| `src/pathrag/embed.py` | PLIP / CLIP embedder | Claude Code explained `CLIPProcessor`/`CLIPModel`, batching with `torch.no_grad()`, L2 normalisation and the 77-token limit  |
| `src/pathrag/index.py`, `scripts/build_index.py` | FAISS flat and HNSW indexes plus JSON metadata | Claude Code explained FAISS `IndexFlatIP` vs. `IndexHNSWFlat` and `write_index`/`read_index`, and helped debug errors |
| `src/pathrag/retrieve.py` | Image→image, image→text, question→text and hybrid retrieval with reciprocal rank fusion | Claude Code explained reciprocal rank fusion and why ranks are fused instead of scores, and helped debug [errors] |
| `src/pathrag/rag.py`, `src/pathrag/llm.py` | Prompt building, Ollama / OpenAI clients with disk cache, answer parsing, "insufficient evidence" guardrails | Claude Code explained prompt structure, Ollama's chat API and JSON mode, and caching by hashing the request, and helped debug [errors, e.g. invalid JSON from the LLM] |
| `src/pathrag/evaluate.py`, `scripts/run_eval.py`, `scripts/run_retrieval_eval.py` | Retrieval and answer metrics against baselines, with confidence intervals |  i wrote the code; Claude Code explained the metrics (MRR, nDCG, token F1, ROUGE, BERTScore) and bootstrap confidence intervals, and helped debug [errors] |
| `scripts/error_analysis.py`, `scripts/manual_review.py`, `scripts/show_neighbors.py` | Error analysis, manual review, sanity-check contact sheets | Scripts written by me with syntax help from Claude Code |
| `scripts/tune_prompt.py`, `scripts/tune_threshold.py` | Choose prompt style and similarity threshold on validation | Claude Code explained choosing a threshold from a percentile of validation scores |
| `app.py` | Gradio demo | Claude Code explained Gradio components (`gr.Image`, `gr.Slider`, `gr.Gallery`, `gr.Accordion`)  |
| `tests/` | Unit tests | Claude Code explained pytest fixtures, `tmp_path`, `pytest.skip` and testing with fake objects  |


### Code written by me

- `src/pathrag/data.py` and `scripts/prepare_data.py`: load PathVQA, convert images to RGB, group QA pairs by image hash, turn QA pairs into sentences and image descriptions, remove train images that leak into val/test (exact hash or near-duplicate), and write the EDA statistics and plots.
- `src/pathrag/embed.py`: `Embedder` class for PLIP and CLIP image and text embeddings, batched and L2-normalised.
- `src/pathrag/index.py` and `scripts/build_index.py`: `VectorIndex` class wrapping FAISS flat and HNSW indexes with JSON metadata; builds and saves the PLIP and CLIP indexes.
- `src/pathrag/retrieve.py`: `Retriever` class for imagetoimage, imagetotext, texttoimage and questiontotext search, with weighted reciprocal rank fusion.
- `src/pathrag/rag.py` and `src/pathrag/llm.py`: RAG pipeline: blank-image and similarity guardrails, prompt building, JSON output parsing with citations, and Ollama/OpenAI clients with a disk cache.
- `src/pathrag/evaluate.py`, `scripts/run_retrieval_eval.py`, `scripts/run_eval.py`, `scripts/error_analysis.py`: retrieval and answer metrics, baselines, confidence intervals and error analysis.
- `scripts/tune_prompt.py`, `scripts/tune_threshold.py`, `scripts/try_rag.py`, `scripts/show_neighbors.py`: prompt and threshold tuning on validation, example runs and sanity-check contact sheets.
- `src/pathrag/utils.py`, `scripts/make_readme_tables.py`: config loading, seeds, device selection; filling the README tables from the result files.
- `app.py`: Gradio demo.
- `tests/`: unit tests.

All of these were written by me with AI help limited to concept explanations, syntax examples and debugging, as listed in the table above.


