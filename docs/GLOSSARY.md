# Glossary

Concise definitions of the linguistic, computational, and statistical terms used across this repository and the [Interactive Evaluation Map](https://katsufu.github.io/ukrainian-toponym-japanese-transliteration/).

---

## 1. Evaluation Metrics

### Feature Edit Distance (`FED`) & Normalized FED (`nFED`)
- **FED**: Phonological edit distance computed via the Wagner–Fischer dynamic programming algorithm over **PanPhon** 24-dimensional articulatory feature vectors (`+1` positive, `-1` negative, `0` unspecified; Mortensen et al., 2016). Unlike character edit distance, substituting phonetically close segments (e.g., `[i]` vs. `[ɪ]`) incurs a smaller cost than substituting distant segments.
- **nFED**: Raw FED divided by the number of ground-truth Ukrainian phoneme segments $|Y|$ ($\mathrm{nFED} = \mathrm{FED}/|Y|$). Normalizing by $|Y|$ enables length-independent comparison across short and long toponyms without artificially deflating errors when Japanese transliterations insert extra vowels. **Lower is better.**

### Mora Perplexity (`Mora PPL`)
- A measure of how phonotactically natural a Japanese Katakana sequence is, evaluated by an **Interpolated Modified Kneser-Ney (MKN) mora trigram language model** (Chen & Goodman, 1999) trained on 50,000 unique Katakana words sampled from **UniDic-lite** (Den et al., 2008).
- Computed as $\mathrm{PPL}(y) = 2^{H(y)}$ over $L+1$ predictions (the $L$ Katakana mora plus the end-of-word token `</s>`). Out-of-vocabulary (OOV) extended mora back off cleanly to a 0th-order uniform distribution over all 841 possible Katakana mora plus `</s>` ($|\mathcal{V}_{\mathrm{all}}| = 842$), guaranteeing finite perplexity. **Lower indicates more natural Japanese Katakana.**

### Acoustic Distance (`AD`)
- A continuous speech-level measure of how closely synthesized Japanese pronunciation matches spoken Ukrainian pronunciation.
- **Pipeline**: Ukrainian stress-marked text is synthesized with **ESPnet2 VITS** (`Dmytro`), and Japanese IPA is synthesized directly with **Kokoro-82M** (`jm_kumo`) so rare Katakana sequences are pronounced faithfully. Both mono 16 kHz waveforms are silence-trimmed (`-40 dB`, 20 ms margin), encoded with **Meta MMS-1B** (`facebook/mms-1b`; Pratap et al., 2024) at **Layer 35** (1,280 dimensions, ~73% Transformer depth), standardized per utterance via **CMVN**, and aligned with **Exact Dynamic Time Warping (Exact DTW)** under frame-wise cosine distance, normalized by optimal warping path length $|P^*|$. **Lower is closer acoustically.**

### CMVN (Cepstral Mean and Variance Normalization)
- Utterance-level $z$-score normalization applied independently to each of the 1,280 hidden feature dimensions along the time axis: $\tilde{h}_{t,d} = (h_{t,d} - \mu_d) / (\sigma_d + 10^{-8})$. Mitigates speaker-specific voice timbre differences between the Ukrainian and Japanese TTS voices.

### Exact DTW (Dynamic Time Warping)
- Exact optimal non-linear temporal alignment between two frame sequences of different durations (Sakoe & Chiba, 1978). Essential for Ukrainian-to-Japanese comparison because Japanese Katakana frequently inserts vowels to break Ukrainian consonant clusters, altering spoken duration.

---

## 2. Ukrainian & Japanese Phonology / Orthography

### Mora vs. Syllable
- A **mora** is the fundamental rhythmic and phonotactic unit in Japanese phonology. Single Katakana characters (e.g., `キ`), combined digraphs representing one phonetic unit (e.g., `リュ`, `ブィ`, `ツィ`), the long vowel mark (`ー`), the geminate consonant marker (`ッ`), and the moraic nasal (`ン`) each function as one mora. Modeling Japanese Katakana at the mora level avoids fragmenting digraphs like `ブィ` into separate characters `ブ` + `ィ`.

### Standard Japanese Kana vs. Rare / Extended Mora
- **Standard Japanese Kana**: Katakana sequences composed strictly of base kana and official digraphs listed in Tables 1 and 2 of the **1991 Cabinet Notification No. 2 (*Gairaigo no Hyōki*)** by Japan's Agency for Cultural Affairs (e.g., `ティ`, `ディ`, `ツィ`, `ヴァ`, `ヴィ`, `ヴェ`, `ヴォ`, `デュ`, `テュ`).
- **Rare / Extended Mora**: Non-standard Katakana digraphs introduced to preserve Ukrainian phonological contrasts absent from standard Japanese orthography (e.g., `ルィ`, `ヌィ`, `ムィ`, `トィ`, `ドィ` for non-palatalized `C+и [ɪ]`; `テャ`, `デャ`, `ツャ` for palatalized `тя/дя/ця`; `イィ` for `ї [ji]`).

### Ukrainian Hard vs. Soft Vowels (`и [ɪ]` vs. `і [i]`)
- Ukrainian maintains a phonemic contrast between the non-palatalizing close-mid front-central vowel **`и` `[ɪ]`** and the palatalizing close front vowel **`і` `[i]`**. The rule-based system distinguishes them systematically (e.g., `ли` → `ルィ` vs. `лі` → `リ`).

### Russian-Style Spelling Interference Patterns
Four phonological/orthographic patterns where Russian pronunciation or historical Russian-mediated spellings diverge from standard Ukrainian:
1. **`г [ɦ]` → Japanese *g*-row (`ガ/ギ/グ/ゲ/ゴ`)**: Ukrainian `г` is a voiced glottal/pharyngeal fricative `[ɦ]` (transliterated to the Japanese *h*-row), distinct from `ґ [g]`, whereas Russian uses `г` for `[g]`.
2. **Coda / Word-final `в [w]` → `フ` (`[f]`)**: Ukrainian syllable-final `в` vocalizes to `[w]` (`ウ`), whereas Russian undergoes final obstruent devoicing to `[f]` (`フ`).
3. **Word-final `-ів / -їв` → `フ / オフ`**: Ukrainian masculine/genitive toponym endings `-ів/-їв` (`-イウ/-イーウ`) rendered with Russian-style `-ов/-ев` (`-オフ/-フ`).
4. **Intervocalic single `с [s]` → geminate `ッ` + *s*-row**: Single Ukrainian `с` between vowels rendered with gemination (e.g., *Odesa* rendered via Russian *Одесса* → `オデッサ`).

### Apostrophe Hard Sign (`'`)
- In Ukrainian orthography, an apostrophe separates a hard (non-palatalized) consonant from a following iotated vowel (`я, ю, є, ї`), preserving an explicit `[j]` glide (e.g., `Знам'янка` → `ズナムヤンカ` vs. palatalized `ズナミャンカ`).

### Sibilant Cluster `щ [ʃt͡ʃ]`
- Standard Ukrainian pronounces `щ` as a two-part sibilant-affricate sequence `[ʃt͡ʃ]` (`シチ`), whereas Russian pronounces it as a long palatalized fricative `[ɕː]` (often mapped to `シ/シャ` in Japanese).

### High-Vowel Devoicing
- A Japanese phonological process in which high vowels `[i]` and `[ɯ]` become voiceless between voiceless obstruents (e.g., the `i` in `シチャ` `[ɕit͡ɕa]`). Our deterministic Japanese G2P module does not model contextual high-vowel devoicing.

---

## 3. Dataset, Tiers & Statistical Analysis

### Sociolinguistic Tiers (`Tier 1a`, `Tier 1b`, `Tier 2`) & Kneedle Threshold
- **Kneedle Threshold**: An objective elbow/knee point detected on the 2-year average monthly Japanese Wikipedia pageview (PV) distribution (Oct 2024 – Sep 2026) using the Kneedle algorithm (Satopaa et al., 2011), yielding **Rank 500 = 533.8 views/month**.
- **Tier 1a (Established Conventional)**: Toponyms at or above the PV threshold whose established Japanese Wikipedia exonym differs from the pure rule-based output (e.g., Kyiv `キーウ`, Odesa `オデーサ`).
- **Tier 1b (Rule = Wiki)**: Toponyms at or above the PV threshold whose established Japanese Wikipedia title matches the pure rule-based output.
- **Tier 2 (Pure Rule)**: Lesser-known toponyms below the PV threshold (or without a Japanese Wikipedia article), transliterated solely by the rule-based engine.

### Administrative Settlement Types (Law of Ukraine No. 3285-IX)
- **`місто` (City)**, **`селище` (Town)**, and **`село` (Village)** — the three official settlement categories defined under Ukrainian administrative law.

### 5-Run Self-Consistency (`Exact 5/5 Match Rate`)
- The proportion of toponyms for which an LLM produces the exact same Katakana string across all $K=5$ independent zero-shot API passes at $\text{temperature}=0.0$. The hybrid rule-based method is 100% deterministic.

### Wilcoxon Signed-Rank Test & Matched-Pairs Rank-Biserial Correlation ($r_{\mathrm{rb}}$)
- **Two-sided Wilcoxon signed-rank test**: Non-parametric paired test evaluating whether score differences between two methods on the same toponyms are statistically significant without assuming normality.
- **Rank-biserial correlation ($r_{\mathrm{rb}}$)**: Effect size ranging in $[-1, +1]$, defined as $(W^+ - W^-)/(W^+ + W^-)$, where values closer to $+1$ favor the Hybrid Rule-Based system and values closer to $-1$ favor the LLM baseline.
