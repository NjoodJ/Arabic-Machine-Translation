import argparse
import csv
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MODEL_NAME = "UBC-NLP/turjuman"


def load_model(model_name: str = MODEL_NAME):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
    return tokenizer, model, device


def translate(texts: List[str], tokenizer, model, device, batch_size: int = 8, num_beams: int = 4,
              max_length: int = 256) -> List[str]:
    outputs = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)

        with torch.no_grad():
            generated = model.generate(**inputs, max_length=max_length, num_beams=num_beams, early_stopping=True)

        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    return outputs


def read_tsv(path: str):
    with open(path, encoding="utf-8") as f:
        rows = [row for row in csv.reader(f, delimiter="\t") if row and row[0].strip()]
    sources = [row[0] for row in rows]
    references = [row[1] for row in rows] if rows and len(rows[0]) > 1 else None
    return sources, references


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--file", "-f", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--output", "-o", default=None)
    args = ap.parse_args()

    references = None
    if args.file:
        sources, references = read_tsv(args.file)
    elif args.text:
        sources = [" ".join(args.text)]
    else:
        raise SystemExit("Pass a sentence or --file.")

    print("=" * 60)
    print(f"  TURJUMAN — translating {len(sources)} sentence(s) into Arabic")
    print("=" * 60)

    tokenizer, model, device = load_model()
    translations = translate(sources, tokenizer, model, device, args.batch_size, args.beams)

    for source, translation in zip(sources, translations):
        print(f"{source}\n  → {translation}\n")

    if references:
        import sacrebleu

        bleu = sacrebleu.corpus_bleu(translations, [references])
        chrf = sacrebleu.corpus_chrf(translations, [references])
        print("=" * 60)
        print(f"BLEU {bleu.score:.2f} | chrF {chrf.score:.2f}  ({len(sources)} sentences)")

    if args.output:
        Path(args.output).write_text(
            "\n".join(f"{s}\t{t}" for s, t in zip(sources, translations)) + "\n", encoding="utf-8"
        )
        print(f"Saved : {args.output}")


if __name__ == "__main__":
    main()
