
import random

import gradio as gr

from pathrag import data as D
from pathrag.rag import RAGPipeline
from pathrag.utils import load_config


N_EXAMPLES = 8

cfg = load_config()
processed = cfg["paths"]["processed"]
pipe = None  


def get_pipeline():
    global pipe
    if pipe is None:
        print("loading PLIP + FAISS index ")
        pipe = RAGPipeline(cfg)
    return pipe


def pick_examples(n=N_EXAMPLES):
    qa = D.load_qa(processed, "test")
    rng = random.Random(cfg["seed"])
    closed = [r for r in qa if D.is_closed(r["answer"])]
    opened = [r for r in qa if not D.is_closed(r["answer"])]
    picked = rng.sample(closed, n // 2) + rng.sample(opened, n // 2)
    rng.shuffle(picked)
    return [[str(D.image_path(processed, r["image_id"])), r["question"]] for r in picked]


def format_answer(res):
    if res["insufficient_evidence"]:
        reason = {"blank_image": "the image looks blank",
                  "similarity": "nothing similar enough in the knowledge base",
                  "llm": "the LLM said the context does not answer it"}.get(res["guard"], "")
        head = f"### Answer: insufficient evidence\n*Guardrail: {reason}*"
    else:
        head = f"### Answer: {res['answer']}"
    cites = ", ".join(f"[{c}]" for c in res["citations"]) or "none"
    return f"{head}\n\n**Description:** {res['description']}\n\n**Cited items:** {cites}"


def format_items(res):
    rows = ["| # | image id | similarity | cited | description |", "|---|---|---|---|---|"]
    for it in res["retrieved_items"]:
        desc = it["description"].replace("|", "/")
        if len(desc) > 160:
            desc = desc[:160] + " ..."
        rows.append(f"| [{it['n']}] | `{it['image_id']}` | {it['image_score']:.3f} | "
                    f"{'yes' if it['cited'] else ''} | {desc} |")
    return "\n".join(rows)


def run(image, question, k, mode):
    if image is None:
        raise gr.Error("Please upload or pick an image first.")
    mode_key = {"RAG": "rag", "No retrieval (baseline)": "no_rag"}[mode]
    if mode_key == "no_rag" and not (question or "").strip():
        raise gr.Error("The no-retrieval baseline needs a question.")
    res = get_pipeline().describe(image.convert("RGB"), question or None, k=int(k), mode=mode_key)
    gallery = [(it["path"], f"[{it['n']}] sim {it['image_score']:.3f}" + ("  (cited)" if it["cited"] else ""))
               for it in res["retrieved_items"]]
    return format_answer(res), gallery, format_items(res), res["prompt_used"]


with gr.Blocks(title="PathRAG - pathology image RAG") as demo:


    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Pathology image", height=320)
            question_in = gr.Textbox(label="Question (optional)",
                                     placeholder="e.g. what does this image show?  /  is there necrosis?")
            with gr.Row():
                k_in = gr.Slider(1, 10, value=cfg["retrieval"]["k"], step=1, label="k (retrieved images)")
                mode_in = gr.Radio(["RAG", "No retrieval (baseline)"], value="RAG", label="Mode")
            run_btn = gr.Button("Run", variant="primary")
        with gr.Column(scale=1):
            answer_out = gr.Markdown(label="Answer")

    gr.Markdown("### Retrieved knowledge-base images")
    gallery_out = gr.Gallery(columns=5, height=260, label="Top-k neighbours", object_fit="contain")
    items_out = gr.Markdown()
    with gr.Accordion("Prompt sent to the LLM", open=False):
        prompt_out = gr.Textbox(lines=18, show_label=False)

    gr.Examples(pick_examples(), inputs=[image_in, question_in],
                label="Examples from the test split (not in the index)")

    run_btn.click(run, [image_in, question_in, k_in, mode_in],
                  [answer_out, gallery_out, items_out, prompt_out])
    question_in.submit(run, [image_in, question_in, k_in, mode_in],
                       [answer_out, gallery_out, items_out, prompt_out])


if __name__ == "__main__":
    demo.launch()
