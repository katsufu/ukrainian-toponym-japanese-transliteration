# Ukrainian Toponym Transliteration into Japanese: A Multi-Dimensional Empirical Evaluation

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Interactive Map](https://img.shields.io/badge/Interactive%20Map-GitHub%20Pages-144653.svg)](https://katsufu.github.io/ukrainian-toponym-japanese-transliteration/)
[![Glossary](https://img.shields.io/badge/Docs-Glossary-0f766e.svg)](docs/GLOSSARY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official codebase, dataset, and interactive evaluation map for the R&D project conducted at **Uppsala University (Master's Programme in Language Technology)**.

This project empirically compares a **Hybrid Rule-Based** Ukrainian-to-Japanese Katakana transliteration framework (integrating Ukrainian phonological rules with Kneedle-thresholded established Japanese Wikipedia exonyms) against two zero-shot LLM baselines (**OpenAI GPT-4o-mini** and **Google Gemini 3.5 Flash-Lite**, evaluated over $K=5$ independent runs at $T=0.0$) across **5,554 Ukrainian settlement records** (**1,821 unique accented toponyms**).

> **Explore the Live Interactive Map**: **[Launch Ukraine Toponym Evaluation Map](https://katsufu.github.io/ukrainian-toponym-japanese-transliteration/)** — search Ukrainian/Japanese place names, compare all three systems across nFED, Mora PPL, and Acoustic Distance, inspect Russian-style spelling patterns, and check 5-run LLM consistency across all 27 Ukrainian administrative divisions.
>
> **Terminology Reference**: See **[docs/GLOSSARY.md](docs/GLOSSARY.md)** for concise definitions of all linguistic, phonetic, and statistical terms used in this project.

---

## Experimental Pipeline Overview

![Overall Evaluation Pipeline for UA-to-JA Katakana Toponym Transliteration](docs/assets/pipeline_overview.png)

### Stage-to-Code & Data Mapping

| Stage | Module / Script | Primary Inputs | Key Outputs |
| :--- | :--- | :--- | :--- |
| **Stage 1: Data Harvesting** | [`preprocessing/Ukrainian toponyms retrieval.py`](preprocessing/Ukrainian%20toponyms%20retrieval.py) | [`data/raw/Ukrainian toponyms corpus.csv`](data/raw/Ukrainian%20toponyms%20corpus.csv) | [`data/intermediate/ukrainian_toponyms_wikiinfo.csv`](data/intermediate/ukrainian_toponyms_wikiinfo.csv) |
| **Stage 1: Phonological Expansion** | [`preprocessing/expand_transliteration.py`](preprocessing/expand_transliteration.py) | `ukrainian_toponyms_wikiinfo.csv` | [`data/processed/ukrainian_toponyms_wikiinfo_with_accent_ja.csv`](data/processed/ukrainian_toponyms_wikiinfo_with_accent_ja.csv) |
| **Stage 2: Hybrid Rule Selection & Kneedle** | [`src/rulebased_transliteration.py`](src/rulebased_transliteration.py), [`src/wikipedia_pageviews_inflection_point_detector.py`](src/wikipedia_pageviews_inflection_point_detector.py) | `ukrainian_toponyms_wikiinfo_with_accent_ja.csv` | Kneedle PV threshold (Rank 500, 533.8 views/mo; 190 unique established exonyms) |
| **Stage 2: Zero-Shot LLM Transliteration** | [`src/gpt_transliterator.py`](src/gpt_transliterator.py), [`src/gemini_transliteratior.py`](src/gemini_transliteratior.py), [`src/llm_batch_utils.py`](src/llm_batch_utils.py) | Unique accented UA toponyms ($N=1,821$, $K=5$ runs) | Cached 5-run Katakana outputs (multi-stage JSON fallback) |
| **Stage 2: Dedicated G2P** | [`src/ukrainian_g2p.py`](src/ukrainian_g2p.py), [`src/japanese_g2p.py`](src/japanese_g2p.py) | Accented UA strings & JA Katakana candidates | Normalized UA & JA IPA sequences |
| **Stage 3: Tri-Metric Evaluation** | [`src/toponym_evaluate_pipeline.py`](src/toponym_evaluate_pipeline.py) (`fed_evaluator.py`, `perplexity_evaluator.py`, `audio_generator.py`, `acoustic_distance_evaluator.py`) | UA/JA IPA, Katakana, synthesized 16 kHz `.wav` | [`results/ukrainian_toponyms_evaluation_results.csv`](results/ukrainian_toponyms_evaluation_results.csv) (5,554 × 86) |
| **Interactive Web Map** | [`src/build_interactive_map.py`](src/build_interactive_map.py) | `ukrainian_toponyms_evaluation_results.csv` + `data/ukraine_adm*.geojson` | [`docs/index.html`](docs/index.html) (GitHub Pages) |

---

## Multi-Dimensional Evaluation Framework

| Dimension | Metric (Lower = Better) | Implementation & Rationale |
| :--- | :--- | :--- |
| **Phonetic Fidelity** | **Normalized Feature Edit Distance (`nFED`)** | PanPhon 24-dimensional articulatory distinctive features (Mortensen et al., 2016) comparing normalized Ukrainian IPA (post-1989 tie-bar affricates & stress-to-length `'V → Vː`) against Japanese mora-based IPA, normalized by ground-truth Ukrainian phoneme count $|Y|$. |
| **Japanese Phonotactic Naturalness** | **Mora Perplexity (`Mora PPL`)** | Mora-level Interpolated Modified Kneser-Ney (MKN) trigram language model (closed-form discounts $D_1, D_2, D_{3+}$ and 0th-order uniform backoff over 841 Katakana mora + `</s>`; Chen & Goodman, 1999) trained on 50,000 unique Katakana words from UniDic-lite (Den et al., 2008). |
| **Spoken-Audio Similarity** | **Acoustic Distance (`AD`)** | Utterance-level CMVN-normalized 1,280-dim representations from **Meta MMS-1B** (`facebook/mms-1b`, **Layer 35**; Pratap et al., 2024) aligned via **Exact DTW** under path-normalized cosine distance (Sakoe & Chiba, 1978), comparing Ukrainian ESPnet2 VITS (`Dmytro`) against IPA-conditioned Japanese Kokoro-82M (`jm_kumo`) at 16 kHz. |

---

## Repository Structure

```text
ukrainian-toponym-transliteration/
├── docs/                                               # GitHub Pages interactive map, glossary & pipeline asset
│   ├── index.html                                      # Standalone interactive Ukraine evaluation map
│   ├── GLOSSARY.md                                     # Linguistic, phonetic & statistical terminology guide
│   └── assets/
│       └── pipeline_overview.png                       # 3-stage experimental pipeline diagram
│
├── src/                                                # Modular pipeline & evaluation engine
│   ├── toponym_evaluate_pipeline.py                    # End-to-end orchestrator (5-run LLM averaging & caching)
│   ├── ukrainian_g2p.py                                # Ukrainian G2P (Senyk et al. phonemizer + IPA normalization)
│   ├── japanese_g2p.py                                 # Deterministic mora-level Katakana-to-IPA G2P
│   ├── fed_evaluator.py                                # Feature Edit Distance (PanPhon 24 features)
│   ├── perplexity_evaluator.py                         # Mora 3-gram Interpolated MKN Perplexity (UniDic-lite)
│   ├── acoustic_distance_evaluator.py                  # Meta MMS-1B Layer 35 + CMVN + Exact DTW
│   ├── audio_generator.py                              # Ukrainian (ESPnet2 VITS) & Japanese (Kokoro-82M ONNX) TTS
│   ├── rulebased_transliteration.py                    # Hybrid rule-based + Kneedle Wikipedia selector
│   ├── wikipedia_pageviews_inflection_point_detector.py# Kneedle knee-point threshold detector
│   ├── llm_batch_utils.py                              # Shared JSON batching, fallback & quota handling
│   ├── gpt_transliterator.py                           # OpenAI GPT-4o-mini adapter
│   ├── gemini_transliteratior.py                       # Google Gemini 3.5 Flash-Lite adapter
│   ├── build_interactive_map.py                        # Reproducible generator for docs/index.html
│   └── README.md                                       # Module-level technical documentation
│
├── preprocessing/                                      # Data harvesting & phonological rule expansion
│   ├── Ukrainian toponyms retrieval.py                 # MediaWiki / Wikidata API collector & regex filters
│   ├── expand_transliteration.py                       # 11-rule syllable-level UA-to-JA transliterator
│   └── README.md                                       # Preprocessing documentation
│
├── data/                                               # Datasets & simplified administrative boundaries
│   ├── raw/Ukrainian toponyms corpus.csv               # Seed corpus (1,540 annotated toponyms)
│   ├── intermediate/ukrainian_toponyms_wikiinfo.csv    # Harvested Wikipedia/Wikidata metadata
│   ├── processed/ukrainian_toponyms_wikiinfo_with_accent_ja.csv # Full 5,554-record benchmark dataset
│   ├── ukraine_adm0_simplified.geojson                 # Ukraine outer national boundary (geoBoundaries ADM0)
│   └── ukraine_adm1_simplified.geojson                 # 27 Ukrainian administrative borders (geoBoundaries ADM1)
│
├── results/                                            # Evaluation output dataset
│   └── ukrainian_toponyms_evaluation_results.csv       # Main evaluation table (5,554 rows × 86 cols)
│
├── LICENSE                                             # MIT License
├── requirements.txt                                    # Pinned Python dependencies
├── .gitignore                                          # Excludes caches, model weights, logs, secrets & private scripts
└── README.md                                           # This document
```

---

## Quickstart Guide

### 1. Installation
Clone the repository and install dependencies in a Python 3.11 environment:

```bash
git clone https://github.com/katsufu/ukrainian-toponym-japanese-transliteration.git
cd ukrainian-toponym-japanese-transliteration

conda create -n ukr-toponym python=3.11 -y
conda activate ukr-toponym
pip install -r requirements.txt

# Verify core imports and torch/torchaudio alignment
python -c "import torch, torchaudio, transformers, onnxruntime, panphon, unidic_lite; print('OK:', torch.__version__, torchaudio.__version__)"
```

> **Note on `torch` / `torchaudio` Alignment**: Keep `torch` and `torchaudio` pinned to the exact same version (`2.10.0` in `requirements.txt`) to avoid shared-library symbol mismatches. `torchvision` is not used and can be removed if it causes dependency warnings.

### 2. Environment Variables (UTF-8 & LLM API Keys)
Never hardcode API keys in scripts; export them in your interactive shell session:

```bash
export PYTHONUTF8=1
export OPENAI_API_KEY="your-openai-api-key"
export GEMINI_API_KEY="your-gemini-api-key"
```

*(On Windows PowerShell, use `$env:PYTHONUTF8="1"`, `$env:OPENAI_API_KEY="..."`, and `$env:GEMINI_API_KEY="..."`.)*

### 3. Running the Pipeline

```bash
# 1. Pre-cache neural TTS models (Kokoro-82M ONNX & Ukrainian ESPnet2 VITS)
python src/audio_generator.py

# 2. Verify Mora 3-gram MKN Perplexity on UniDic-lite (50,000 words)
python src/perplexity_evaluator.py

# 3. Quick 5-record mock check
python src/toponym_evaluate_pipeline.py --mock --num-llm-runs 5

# 4. Run full production pipeline
python src/toponym_evaluate_pipeline.py --num-llm-runs 5

# 5. Rebuild the interactive GitHub Pages map (docs/index.html)
python src/build_interactive_map.py
```

---

## References

* **Bartelds, M., & Wieling, M. (2022).** *Quantifying Language Variation Acoustically with Few Resources.* NAACL-HLT, 3735–3741.
* **Chen, S. F., & Goodman, J. (1999).** *An Empirical Study of Smoothing Techniques for Language Modeling.* Computer Speech & Language, 13(4), 359–394.
* **Coleman, J., & Pierrehumbert, J. (1997).** *Stochastic Phonological Grammars and Acceptability.* ACL SIGPHON.
* **Den, Y., Nakamura, J., Ogiso, T., & Ogura, H. (2008).** *A Proper Approach to Japanese Morphological Analysis: Dictionary, Model, and Evaluation.* LREC.
* **Mortensen, D. R., Littell, P., Bharadwaj, A., Goyal, K., Dyer, C., & Levin, L. (2016).** *PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature Vectors.* COLING, 3475–3484.
* **Pasad, A., Chou, J.-C., & Livescu, K. (2021).** *Layer-Wise Analysis of a Self-Supervised Speech Representation Model.* IEEE ASRU, 914–921.
* **Pratap, V., et al. (2024).** *Scaling Speech Technology to 1,000+ Languages.* JMLR, 25(1). (Meta MMS: `facebook/mms-1b`)
* **Sakoe, H., & Chiba, S. (1978).** *Dynamic Programming Algorithm Optimization for Spoken Word Recognition.* IEEE TASSP, 26(1), 43–49.
* **Satopaa, V., Albrecht, J., Irwin, D., & Raghavan, B. (2011).** *Finding a "Kneedle" in a Haystack: Detecting Knee Points in System Behavior.* IEEE ICDCSW, 166–171.
* **Senyk, A., Lukianchuk, M., Robeiko, V., & Paniv, Y. (2025).** *Context-Aware Lexical Stress Prediction and Phonemization for Ukrainian TTS Systems.* UNLP, 96–104.
