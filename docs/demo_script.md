# Demo video script (~8 minutes)

Rough script for the project video. Don't read it word for word, use it as notes and explain in your own words.
Times are approximate. Have everything in "Before recording" ready so nothing has to load on camera.

## Before recording

```bash
conda activate pathrag
cd "C:\Users\Parth\Desktop\Vector Database Programming project"
ollama list                      # check qwen2.5:7b is there (start Ollama if this fails)
python app.py                    # open http://127.0.0.1:7860
```

- Click one example and press **Run** once before recording, so PLIP + the index are already loaded
  (the first run is slow, after that ~3 s per answer).
- Open in tabs: the README on GitHub, `results/eval/systems.png`, `results/eval/k_ablation.png`,
  `results/eval/error_examples.png`, `results/sanity/neighbors_plip.png`.
- Have a terminal open in the project folder.
- Close other heavy programs (the LLM + PLIP need a lot of memory).

---

## 1. Intro (0:00 - 0:45)

**Show:** README top / title.

- Name, course (CS594 Fall 2026), solo project.
- Problem: pathology images are hard to search. Goal: given an image (and optionally a question), find similar
  images in a reference collection and generate a short answer/description that is **grounded** in those
  examples, with citations.
- Say clearly: **research/education only, not for clinical diagnosis.**

## 2. Data (0:45 - 1:45)

**Show:** README section 3, `results/eda/eda_summary.md`.

- PathVQA from Hugging Face: images + question/answer pairs, about half yes/no.
- Many rows share the same image, so images were deduplicated by pixel hash -> ~4.3k unique images.
- Knowledge base = **train split only** (2546 images). Test images are never in the index.
- Leakage: exact duplicates between splits were rare, but there were ~50 *near* duplicates (re-encoded or
  slightly edited copies). Those were removed from the knowledge base, otherwise a test image could find
  itself. Explain the check (average hash + thumbnail correlation).
- There are no captions, so QA pairs were turned into sentences with rules ("is necrosis present? yes" ->
  "Necrosis is present."). "No" answers were left out because they are mostly distractor terms.

## 3. Architecture (1:45 - 3:00)

**Show:** the Mermaid diagram in README section 4.

Walk through the diagram left to right:
- **Offline:** PLIP (pathology CLIP) and CLIP embed every image and every text item -> 512-d normalised
  vectors -> FAISS indexes (flat = exact search; HNSW also built for comparison) + a metadata file.
- **Query time:** embed the query image (and question) -> image->image search + question->text search ->
  combine with weighted reciprocal rank fusion -> top-k images.
- **Guardrails:** blank image check and a similarity threshold. If nothing is close enough -> "insufficient
  evidence" without calling the LLM.
- **LLM:** qwen2.5:7b running locally with Ollama. Prompt = numbered context items with similarity score,
  description and QA pairs. Output is JSON: answer, description, citations.
- Mention one design decision and why, e.g. RRF instead of adding scores, because image-image and
  image-text similarities are on very different scales.

## 4. Live demo (3:00 - 5:30)

**Show:** the Gradio app.

1. **A clear success.** Click the example *"is sporotrichosis present?"* -> Run.
   - Point at the gallery: neighbours look alike, similarity ~0.86.
   - Answer "yes", citing [1] and [2], which both say sporotrichosis.
2. **Open question.** Example *"what does this image show?"* -> Run.
   - Read the answer and show which item it cites; compare with the table below the gallery.
   - Open **"Prompt sent to the LLM"** to show exactly what the model saw.
3. **Change k.** Move the slider from 5 to 1 or 10 and run again; the cited items change.
4. **Baseline.** Switch Mode to **"No retrieval (baseline)"**, run the same question.
   The plain LLM gives a vague/wrong answer -> this is what retrieval adds.
5. **Guardrail.** Upload a plain white image (e.g. a blank screenshot) -> "insufficient evidence",
   guardrail: blank image.
6. (Optional) A failure case: pick an example where the answer is wrong and say why
   (e.g. it copied a neighbour's finding).

## 5. Results (5:30 - 7:30)

**Show:** README section 7, then the figures.

- **Retrieval** (`image_level_ndcg.png` / tables 7.3): PLIP beats CLIP for image->image. Text-based
  retrieval is weak (modality gap + QA text isn't like real captions). Flat vs HNSW: both under 1 ms here,
  so exact search is fine at this size; the LLM call (~2.5 s) is the real cost.
- **Answers** (`systems.png`): on 500 test questions, RAG improves yes/no accuracy from ~0.49 (no
  retrieval) to ~0.63 and open exact match from ~0 to ~0.24. Random context doesn't help, so the gain comes
  from real neighbours. PLIP > CLIP here too.
- **Be honest about what didn't work:**
  - simply copying the nearest neighbour's answer is as good or better on open questions;
  - more context (k = 1 -> 10) puts the right answer in the context more often but EM stays flat
    (`k_ablation.png`);
  - the model is biased towards "no";
  - ~30% of open test answers don't exist in the knowledge base at all.
- **Error analysis** (`error_examples.png`): show one or two rows, e.g. right organ but wrong finding.
- **Manual check:** 25 outputs scored for hallucination / citations / usefulness.
  *(Say who did this review accurately. If you redo it yourself, talk about what you noticed.)*

## 6. Limitations and wrap-up (7:30 - 8:30)

- Relevance labels are a proxy (shared answers), not real "similar image" labels.
- Descriptions come from QA pairs, not real captions.
- The LLM never sees the query image, it only reads about similar images, so it can copy their findings.
- 500 test questions, one LLM, no fine-tuning.
- Not for clinical use.
- What I would do next: a vision-language model that sees the query image, better captions, a larger and
  more diverse knowledge base.
- Point to the repo + README for full instructions and results.

---

## Commands to run live (if asked to show reproducibility)

```bash
pytest -q                                     # 45 unit tests
python scripts/show_neighbors.py --n 3        # quick retrieval sanity check figure
python scripts/run_eval.py --stage score --no-bertscore   # recompute metrics from saved predictions, no LLM calls
                                              # (fast; without --no-bertscore it takes a few minutes)
python scripts/make_readme_tables.py          # regenerate README tables from results/
```

Full pipeline (too slow to run in the video, just mention it):

```bash
python scripts/prepare_data.py
python scripts/build_index.py
python scripts/run_retrieval_eval.py
python scripts/run_eval.py
python scripts/error_analysis.py
```
