<p align="center"><img src="assets/banner.png" width="100%"></p>

# Arabic Machine Translation with TURJUMAN

Translating sentences from 20 languages into Modern Standard Arabic with **TURJUMAN**, an AraT5-based neural machine translation model, with batch translation and BLEU / chrF scoring from the command line.

<p align="center">
  <img src="assets/turjuman.png">
</p>

---

## Overview

TURJUMAN (Nagoudi et al., 2022) is an **AraT5** text-to-text transformer fine-tuned for translation into Arabic on **AraOPUS-20**, a parallel corpus built from OPUS for 20 source languages. It needs no source-language tag: the same model reads any of the supported languages and writes Arabic.

**Supported source languages:** Bosnian, Bulgarian, Cebuano, Czech, Danish, English, French, German, Greek, Hindi, Italian, Korean, Polish, Portuguese, Russian, Scots Gaelic, Spanish, Tamashek, Turkish, Yoruba.

---

## Pipeline

```mermaid
flowchart LR
    A[sentences in 20 languages] --> B[batch of 8]
    B --> M[TURJUMAN<br/>AraT5 · beam 4]
    M --> O[Arabic MSA]
    R[reference column?] -->|yes| S[sacreBLEU<br/>BLEU · chrF]
    O --> S
    style M fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
Arabic-Machine-Translation/
│
├── translate.py
├── TURJUMAN.ipynb
├── requirements.txt
├── README.md
│
├── examples/
│   └── greetings.tsv
│
└── assets/
    └── turjuman.png
```

---

## Results

The notebook translates the same greeting, *"Hello, how are you?"*, from 8 languages:

| Source language | Input | Output | Correct? |
|-----------------|-------|--------|----------|
| English | Hello, how are you? | مرحبا ، كيف حالك ؟ | ✓ |
| Spanish | ¿Hola, cómo estás? | مرحبا ، كيف حالك ؟ | ✓ |
| Korean | 안녕하세요. 어떻게 지내세요? | حسنا ، ما هي المشكلة ؟ ("Well, what's the problem?") | ✗ |
| Bulgarian | Здравей, как си? | مرحبا ، كيف حالك ؟ | ✓ |
| Greek | Γεια πώς είσαι? | مرحبا ، كيف حالك ؟ | ✓ |
| Danish | Hej, hvordan går det? | مرحبا ، كيف حالك ؟ | ✓ |
| Russian | Привет, как дела? | مرحبا ، كيف حالك ؟ | ✓ |
| Hindi | नमस्ते, आप कैसे हैं? | مرحبا ، كيف حالك ؟ | ✓ |

**7 of 8 correct.** The Korean sentence is the only one with two clauses (*"Hello. How are you doing?"*) and the model mistranslates the second; Korean is also one of the lower-resource pairs in AraOPUS-20. One greeting per language is a smoke test, not an evaluation: `translate.py` scores any test set with BLEU and chrF.

---

## Installation & Running

```bash
conda create -n turjuman python=3.11 -y
conda activate turjuman

pip install -r requirements.txt

python translate.py "Machine translation into Arabic has improved a lot."
```

---

## CLI Runner

```bash
python translate.py "Bonjour, comment allez-vous ?"

python translate.py --file examples/greetings.tsv

python translate.py --file my_test_set.tsv --batch-size 16 --beams 5 --output translations.tsv
```

Input file format: one sentence per line, tab-separated `source<TAB>reference`. If a reference column is present, BLEU and chrF are printed (chrF is more reliable than BLEU for Arabic, where one word can carry a prefix, a stem and a suffix).

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Model | `UBC-NLP/turjuman` (AraT5) |
| Inference | Hugging Face Transformers · PyTorch |
| Evaluation | sacreBLEU (BLEU, chrF) |

---

## References

1. Nagoudi, Elmadany & Abdul-Mageed, *TURJUMAN: A Public Toolkit for Neural Arabic Machine Translation*, 2022 — https://arxiv.org/abs/2206.03933
2. https://huggingface.co/UBC-NLP/turjuman
3. https://github.com/UBC-NLP/turjuman
