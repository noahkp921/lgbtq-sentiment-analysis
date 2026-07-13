## Data Provenance & Methodology

The datasets used in this study track historical social media sentiment regarding the intersection of LGBTQ+ identity and Christian faith across distinct socio-political eras (Pre-Trump, Pre-COVID, COVID, and Post-COVID). Due to platform rate limits and strict payload restrictions on live search endpoints, the data was acquired using institutional archives rather than standard network scrapers.

### 1. Reddit Dataset Sourcing
Live web-scraping methods (`old.reddit.com` JSON endpoints and Google Advanced Search dorks) are heavily throttled by anti-bot measures. To ensure complete, un-biased data collection for the targeted 2020–2021 historical window, data was pulled via **Academic Data Dumps**:
* **Source:** Arctic Shift & Pushshift Academic Reddit Archives.
* **Extraction Method:** Streamed directly from raw, uncompressed Subreddit Submission logs (`.jsonl` / `.zst` formats) using localized Python parsing scripts.
* **Target Communities:** 
  * *Affirming/Supportive:* `r/OpenChristian`, `r/GayChristians`
  * *Mainstream/Debate Hubs:* `r/Christianity`, `r/LGBT`
  * *Post-Faith Perspective:* `r/exchristian`
* **Filter Sieve:** Filtered programmatically for explicit date windows and a localized keyword dictionary (`lgbt`, `gay`, `homosexual`, `pride`, `affirming`, `trans`, `queer`).

### 2. X (Formerly Twitter) Dataset Sourcing
To provide a cross-platform comparative baseline against Reddit's long-form discussion text, a corresponding Twitter corpus was integrated. 
* **Structure:** Segmented chronologically to mirror macro socio-political shifts.
* **Payload:** Focused strictly on text bodies matching identical keyword patterns to contrast short-form conversational patterns against Reddit’s long-form narrative text.

### 3. Identity Masking & Data Cleaning (`encode_users_and_authors.py`)
To comply with academic privacy guidelines and safeguard user identities, a cross-platform deduplication script bridges individual user records:
* **Algorithmic User Anonymization:** Combines user metadata fields (`user` and `author`) from the master dataset, compiling a shared registry of unique strings. 
* **Shared Numeric Key-Mapping:** Generates an integer mapping system (`user_encoded`, `author_encoded`) to allow relational tracking of cross-posts without storing un-hashed account handles locally.
* **Output:** Exports the sanitized dataset to `encoded_sentiment_results.csv`, preventing raw account identities from surfacing in remote commits.

### 4. Classifier Pipeline (`FINAL_combined_sentiment_results.csv`)
The underlying dataset aggregates multi-model pipeline classifications generated from input features (`Body_Text`), executing a side-by-side evaluation across:
* **Model A (`cardiffnlp/twitter-roberta-base-sentiment`):** A transformer layer engineered to distinguish nuanced internet speech pattern splits across three balanced dimensions (`Negative`, `Neutral`, `Positive`). Text strings undergo preprocessing to convert dynamic hyper-references to `http` tags and profile tags to `@user` labels before evaluation.
* **Model B (`siebert/sentiment-roberta-large-english`):** A high-capacity, general-purpose English RoBERTa variant tuned strictly for binary intensity boundaries, resolving output spaces primarily to capitalized ordinal poles (`Negative`, `Positive`).
* **Ground-Truth Baseline (`MANUAL_CODE`):** Human domain-expert labels mapping contextual sentiment strings directly to standardized validation dimensions to measure machine drift.

### 5. Non-Parametric Evaluation & Analytical Assets
Statistical variance and trend analyses across platforms (Reddit vs. X/Twitter) are evaluated locally across distinct socio-political frames (`Pre-Trump`, `Pre-COVID`, `COVID`, `Post-COVID`) via non-parametric testing frameworks:
* **Kruskal-Wallis & Dunn Post-Hoc Verification:** Validates whether cross-era sentiment rank fluctuations represent statistically significant differences rather than random sampling noise.
* **Kendall’s Tau-b Trend Bounds:** Measures whether directional sentiment variations across chronological historical blocks fluctuate dynamically or follow a strict monotonic trend line.
* **Inter-Rater Overlap Logs (`Model_Overlap_By_Period.xlsx`):** A multi-sheet spreadsheet mapping cross-tabulated prediction matrix margins for each period to evaluate inter-model convergence via *Cohen’s Kappa* and *Chi-Square Tests of Independence*.

### 6. Local Visualization Inventories
The pipeline dumps four highly optimized chart canvases directly to your workspace to capture structural platform anomalies:
* `Model_Label_Distributions.png`: High-resolution single-row comparative bar array illustrating exact model classification distributions against human metrics. 
* `Sentiment_Proportions_Over_Time.png`: A stacked bar plot visualizing timeline trends across distinct processing checkpoints.
* `Platform_Split_Sentiments.jpg` / `Platform_Split_Sentiments.png`: A multi-row $2 \times 3$ grid dividing distribution densities by communication architecture to explicitly isolate user behavior differences between Reddit’s long-form narrative structure and X's short-form limits.