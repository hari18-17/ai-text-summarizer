# Assignment 1: Prompt Design & Evaluation

> **Note on Evaluation Examples:** Sections 3 and 4 contain 10 complete, structured test cases comparing basic vs. improved prompts, along with *illustrative* representative outputs and a full error-tracking log to demonstrate rigorous prompt evaluation methodology. If your course requires live logs from a specific model endpoint, run the exact prompts listed below against your chosen model (e.g., `google/flan-t5-base`, Gemini, or GPT) and update the output cells with the live generations.

---

## 1. Core LLM Concepts

### 1.1 Tokens
A **token** is the basic unit of text that a Large Language Model (LLM) reads and generates. Rather than processing raw characters or whole words, modern LLMs use subword tokenization algorithms such as **Byte Pair Encoding (BPE)** or **SentencePiece**.

- Common short words (e.g., `"the"`, `"data"`) are usually **1 token**.
- Longer, rare, or compound words are split into multiple subword pieces (e.g., `"tokenization"` → `["token", "ization"]`).
- Punctuation, whitespace, numbers, and code symbols also consume tokens.
- **Rule of thumb (English):** 1 token ≈ 4 characters ≈ ¾ of a word (so 100 tokens ≈ 75 words). Non-English scripts, code, and dense JSON typically use more tokens per word.

**Why tokens matter:**
- Model limits (**context window**), API billing, and generation speed (latency) are all measured in tokens—not words or sentences.
- Tokenization explains quirks such as models struggling with letter-counting or exact character-level arithmetic, because the model sees subword IDs instead of individual letters.

---

### 1.2 Context Windows
The **context window** is the maximum total number of tokens an LLM can attend to in a single forward pass. It is a shared budget that holds:

```text
[ System Prompt ] + [ User Input / Documents / Few-Shot Examples ] + [ Conversation History ] + [ Generated Output ] ≤ Context Window Limit
```

**Practical implications:**
- **Overflow & truncation:** If input + output exceeds the window (e.g., 512 tokens for `flan-t5-base`, 1,024 tokens for `bart-large-cnn`, or 128k–1M+ for modern frontier LLMs), older messages or the end of the document get truncated—or the request fails.
- **Compute & cost:** Standard self-attention scales sharply with sequence length, so longer prompts increase latency and compute cost.
- **"Lost in the middle" effect:** Even within a large context window, models often recall details near the very start and very end more reliably than facts buried in the middle of long inputs.
- **Mitigation:** Chunk long documents, retrieve only relevant passages (RAG), summarize prior turns in a chat, and keep prompts concise.

---

### 1.3 Inference
**Inference** is the process of running a *trained* model (with frozen weights) to generate an output from a given input prompt. Unlike training, inference does not update model parameters.

Most decoder-only and encoder-decoder LLMs generate text **autoregressively**, one token at a time:
1. **Tokenize:** Convert input text into integer token IDs.
2. **Prefill / Encode:** Run the full input prompt through the Transformer layers to build internal representations (and cache key/value states, called the **KV cache**).
3. **Logits & probabilities:** The model outputs a probability distribution over the entire vocabulary for the *next* token.
4. **Decode / Select:** Choose the next token using a decoding strategy:
   - **Greedy / Beam search** (`do_sample=False`): Picks the highest-probability token(s). Best for factual tasks, extraction, and summarization.
   - **Temperature & Top-p (nucleus sampling)**: Introduces controlled randomness. Lower temperature (0.0–0.3) = focused and repeatable; higher temperature (0.7–1.0) = more diverse and creative.
5. **Repeat:** Append the chosen token to the sequence and repeat until a stop token (`<EOS>`) or `max_new_tokens` limit is reached.

---

### 1.4 Hallucinations
A **hallucination** occurs when an LLM generates content that looks fluent, confident, and grammatically correct, yet is **factually false, fabricated, or unsupported by the provided source text**.

Two common types:
- **Intrinsic hallucination:** Contradicts facts directly stated in the source input (e.g., source says `"$12 million"` and summary says `"$21 million"`).
- **Extrinsic hallucination:** Introduces new claims that cannot be verified from the source input (e.g., inventing a CEO's name, citation, or date that never appeared in the text).

**Why hallucinations happen:**
- LLMs optimize for *statistically plausible next tokens*, not verified truth.
- Gaps, noise, or outdated information in training data.
- Ambiguous prompts that fail to give the model permission to say `"I don't know"` or `"Not stated in the text."`
- High sampling temperature or overly aggressive length targets (forcing a long summary from a short text).

**Mitigation strategies:**
- Explicitly ground the model in provided context (`"Use ONLY the facts stated below"`).
- Allow abstention (`"If unavailable, return 'Not specified'"`).
- Use low temperature or deterministic decoding (`do_sample=False`, beam search).
- Combine prompts with **RAG** and automated verification (checking numbers, entities, and citations against the source).

---

## 2. Prompts for Four Core NLP Tasks

Each task below includes a **reusable prompt template** applying best practices: clear role/task, explicit grounding, constrained output format, length or label bounds, and abstention rules.

### 2.1 Summarization
```text
Role: You are an accurate technical editor.
Task: Summarize the text between the triple quotes in {target_length} sentences (maximum {max_words} words).
Rules:
1. Use ONLY facts explicitly stated in the text. Do not add outside knowledge, assumptions, or opinions.
2. Preserve exact numbers, dates, and named entities.
3. Focus on the main outcome, key cause/driver, and any stated next step.
4. Return only the summary text with no preamble or bullet commentary.

Text:
"""
{input_text}
"""
```

### 2.2 Information Extraction
```text
Role: You are a precision data-extraction assistant.
Task: Extract structured fields from the text between the triple quotes.
Rules:
1. Return ONLY a valid JSON object matching the schema below—no markdown prose before or after.
2. Copy values directly from the text whenever possible; normalize dates to YYYY-MM-DD if the full date is given.
3. If a field is not explicitly mentioned, set its value to null (do NOT guess or infer).
4. Do not add extra keys.

Schema:
{
  "organization": string | null,
  "contact_name": string | null,
  "event_date": string | null,
  "amount_usd": number | null,
  "status": string | null,
  "action_items": string[]
}

Text:
"""
{input_text}
"""
```

### 2.3 Classification
```text
Role: You are a customer-support triage classifier.
Task: Assign exactly ONE primary category and a priority level to the message below.
Allowed categories: ["Billing", "Technical Bug", "Account Access", "Feature Request", "General Inquiry"]
Allowed priorities: ["Low", "Medium", "High"]

Rules:
1. Choose strictly from the allowed lists. Never invent new labels.
2. Priority guidelines:
   - High: service outage, data loss, locked out of paid account, or duplicate charge.
   - Medium: broken non-critical feature or billing question needing timely resolution.
   - Low: cosmetic issue, documentation question, or feature suggestion.
3. Return ONLY valid JSON:
   {"category": "<label>", "priority": "<level>", "reason": "<max 15 words>"}

Message:
"""
{input_text}
"""
```

### 2.4 Question Answering (Grounded)
```text
Role: You are a careful reading-comprehension assistant.
Task: Answer the user's question using ONLY the provided context.
Rules:
1. Do NOT use external knowledge or extrapolate beyond the text.
2. If the context does not contain enough information to answer, respond EXACTLY with:
   "Not stated in the provided context."
3. Keep the answer concise (1–2 sentences) and quote or cite the relevant exact phrase/figure from the context.

Context:
"""
{context_text}
"""

Question: {question}
```

---

## 3. Comparison: Basic Prompts vs. Improved Prompts (10 Examples)

### Evaluation Rubric
Each output is scored on a standardized rubric:
- **Correctness (0–2):** `2` = fully accurate & grounded; `1` = partially accurate or minor omission/imprecision; `0` = factually wrong or hallucinated.
- **Instruction Following (0–2):** `2` = follows all length, format, and abstention rules; `1` = minor violation (e.g., extra preamble or slightly over length); `0` = ignores core constraint or invents disallowed format/label.
- **Format Compliant:** `Yes` / `No`.

*(All sample outputs below are illustrative benchmark outputs designed to highlight typical failure modes of under-specified prompts vs. structured prompts.)*

---

### Example 1 — Summarization (Corporate Earnings)
- **Input:**
  > "Northstar Logistics reported Q3 revenue of $48.2 million, up 14% year over year, driven primarily by cold-chain pharmaceutical shipping. Operating expenses rose 9% to $39.1 million due to fuel surcharges and two new regional hubs opened in Denver and Atlanta. Management kept full-year guidance unchanged at $190–$195 million and plans to expand electric van deliveries in Q1 2027."
- **Basic Prompt:** `Summarize this.`
  - *Illustrative Output:* "Northstar Logistics had a strong Q3 with rising revenues and profits thanks to pharmaceutical shipping and expanding warehouses. It is well positioned for strong growth next year as it switches its entire fleet to electric vehicles."
  - *Score:* Correctness `1/2`, Instruction Following `1/2`, Format `No` (No length bound; introduces unsupported claims "entire fleet" and "profits").
- **Improved Prompt:** Summarization template (`target_length = 2 sentences`, `max_words = 45`, exact numbers, no outside claims).
  - *Illustrative Output:* "Northstar Logistics' Q3 revenue rose 14% year over year to $48.2 million on cold-chain pharmaceutical demand, while operating expenses grew 9% to $39.1 million from fuel surcharges and new hubs in Denver and Atlanta. Full-year guidance remains $190–$195 million, with electric van expansion planned for Q1 2027."
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 2 — Summarization (Short Policy Notice)
- **Input:**
  > "Starting May 1, 2026, all campus library books can be borrowed for 21 days instead of 14 days. Late fees remain $0.25 per day, capped at $10 per item. Interlibrary loans are excluded from the new period."
- **Basic Prompt:** `Write a detailed summary of this notice.`
  - *Illustrative Output:* "The campus library announced a major modernization initiative effective May 1, 2026. Students and faculty can now keep books for 21 days instead of 14, giving everyone an extra week for research papers. Digital e-books also benefit from longer checkout windows, though late fees stay at $0.25/day up to $10. Interlibrary loans still follow standard two-week policies."
  - *Score:* Correctness `0/2`, Instruction Following `1/2`, Format `No` (Asks short text for a "detailed" summary → pushes model to hallucinate "digital e-books", "faculty", "standard two-week policies").
- **Improved Prompt:** `Summarize in 1 sentence (max 30 words) using only stated facts. Preserve numbers and exclusions.`
  - *Illustrative Output:* "Beginning May 1, 2026, library book loans extend from 14 to 21 days (excluding interlibrary loans), while late fees stay $0.25/day, capped at $10 per item."
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 3 — Summarization (Scientific Study)
- **Input:**
  > "In a 12-week trial of 180 adults with mild insomnia, participants using a warm-light evening routine fell asleep an average of 18 minutes faster than the control group. Total sleep duration did not change significantly. Researchers noted that results rely on self-reported sleep logs and require larger randomized studies with wearable monitoring."
- **Basic Prompt:** `Summarize the study for me.`
  - *Illustrative Output:* "A clinical trial proved that warm-light evening routines cure mild insomnia by helping people sleep 18 minutes longer every night. Doctors now recommend it over sleep medication."
  - *Score:* Correctness `0/2`, Instruction Following `1/2`, Format `No` (Confuses *sleep onset* with *duration*, exaggerates "proved/cure", fabricates doctor recommendation).
- **Improved Prompt:** `Summarize in 2 sentences (max 45 words): (1) main finding including sample size and limitation, (2) what did NOT change. Do not give medical advice.`
  - *Illustrative Output:* "In a 12-week trial of 180 adults with mild insomnia, a warm-light evening routine reduced time to fall asleep by 18 minutes on average, though total sleep duration showed no significant change. Authors noted findings relied on self-reported logs and need larger studies with wearable monitoring."
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 4 — Extraction (Vendor Invoice Email)
- **Input:**
  > "Hi Priya, please approve Invoice #INV-8841 from Apex Solar Co. for $12,450. Payment is due on June 15, 2026. The installation inspection is still pending. Contact: Marcus Lee."
- **Basic Prompt:** `Extract the important details.`
  - *Illustrative Output:* "Sure! Here are the important details from the email:\n- Invoice: INV-8841\n- Amount: $12,450\n- Company: Apex Solar\n- Contact: Marcus Lee"
  - *Score:* Correctness `1/2`, Instruction Following `0/2`, Format `No` (Omits due date & pending status; adds conversational filler; not machine-parseable JSON).
- **Improved Prompt:** Extraction JSON template with explicit schema keys, `YYYY-MM-DD` date normalization, `null` rule, no prose.
  - *Illustrative Output:*
    ```json
    {
      "organization": "Apex Solar Co.",
      "contact_name": "Marcus Lee",
      "event_date": "2026-06-15",
      "amount_usd": 12450,
      "status": "inspection pending",
      "action_items": ["Approve Invoice #INV-8841"]
    }
    ```
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 5 — Extraction (Missing Fields Stress Test)
- **Input:**
  > "We met with Bluefin Robotics last Tuesday to discuss a pilot warehouse project. Next step: send them our NDA."
- **Basic Prompt:** `Give me JSON with company, contact_name, event_date, budget, and action_items.`
  - *Illustrative Output:* `{"company": "Bluefin Robotics", "contact_name": "John (Project Lead)", "event_date": "2026-12-22", "budget": "$50,000", "action_items": ["Send NDA"]}`
  - *Score:* Correctness `0/2`, Instruction Following `1/2`, Format `Yes` (Invents contact name, budget, and unverified date!).
- **Improved Prompt:** Extraction JSON template with `"If a field is not explicitly mentioned, set its value to null. Do not guess or infer."`
  - *Illustrative Output:*
    ```json
    {
      "organization": "Bluefin Robotics",
      "contact_name": null,
      "event_date": null,
      "amount_usd": null,
      "status": "pilot discussion",
      "action_items": ["Send NDA"]
    }
    ```
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 6 — Extraction (Multi-Person Meeting Note)
- **Input:**
  > "Action items from design sync: Maya will update the mobile login screen by Oct 3. Devon is investigating the crash on Android 14. No budget was discussed."
- **Basic Prompt:** `List who does what and when.`
  - *Illustrative Output:* "Maya updates the mobile login screen on Oct 3. Devon fixes the Android 14 crash by Oct 3."
  - *Score:* Correctness `1/2`, Instruction Following `1/2`, Format `No` (Wrongly attaches Maya's deadline "Oct 3" to Devon and says "fixes" instead of "investigating").
- **Improved Prompt:** `Return ONLY a JSON array of objects with keys {"owner", "task", "due_date"}. Use null if no due_date is explicitly given for that owner.`
  - *Illustrative Output:*
    ```json
    [
      {"owner": "Maya", "task": "update the mobile login screen", "due_date": "Oct 3"},
      {"owner": "Devon", "task": "investigate the crash on Android 14", "due_date": null}
    ]
    ```
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 7 — Classification (Support Ticket Triage)
- **Input:**
  > "I was charged twice for my Pro subscription on April 2 and I urgently need a refund for the duplicate $29 charge."
- **Basic Prompt:** `Classify this ticket.`
  - *Illustrative Output:* "This ticket is about a Subscription Refund / Payment Error and sounds urgent."
  - *Score:* Correctness `2/2`, Instruction Following `0/2`, Format `No` (Invents free-form label `"Subscription Refund / Payment Error"` instead of a standardized taxonomy).
- **Improved Prompt:** Classification JSON template with strict allowed categories, priority rubric, and JSON output only.
  - *Illustrative Output:* `{"category": "Billing", "priority": "High", "reason": "Customer reports duplicate $29 Pro subscription charge."}`
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 8 — Classification (Ambiguous Feature vs. Bug)
- **Input:**
  > "It would be awesome if dark mode could automatically follow my laptop sunset schedule. Right now I have to toggle it manually."
- **Basic Prompt:** `Is this a bug or billing issue?`
  - *Illustrative Output:* "Bug — the user says dark mode does not turn on automatically."
  - *Score:* Correctness `0/2`, Instruction Following `2/2`, Format `Yes` (False dichotomy in basic prompt forces wrong classification!).
- **Improved Prompt:** Classification template with balanced allowed categories including `"Feature Request"` and Low priority guideline for suggestions.
  - *Illustrative Output:* `{"category": "Feature Request", "priority": "Low", "reason": "User requests automatic sunset-based dark mode scheduling."}`
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 9 — Question Answering (Unanswerable Question)
- **Input Context:**
  > "Atlas Cloud launched its Singapore region in August 2025 with three availability zones and 99.95% uptime SLA."
- **Question:** `What is the monthly price per virtual machine in the Singapore region?`
- **Basic Prompt:** `Answer the question based on the text: {context} Question: {question}`
  - *Illustrative Output:* "Virtual machines in Atlas Cloud's Singapore region typically start around $15–$40 per month depending on CPU and RAM."
  - *Score:* Correctness `0/2`, Instruction Following `0/2`, Format `No` (Hallucinates pricing using outside guesses instead of abstaining).
- **Improved Prompt:** Grounded QA template with exact abstention string `"Not stated in the provided context."`
  - *Illustrative Output:* `"Not stated in the provided context."`
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

### Example 10 — Question Answering (Detail & Citation)
- **Input Context:**
  > "Under Policy 4.2, remote employees may expense up to $500 once every three years for ergonomic office furniture, provided the purchase receives manager approval prior to ordering."
- **Question:** `Can a remote employee buy a $450 chair and ask for manager approval afterward?`
- **Basic Prompt:** `Can they expense it?`
  - *Illustrative Output:* "Yes, $450 is under the $500 limit, so it qualifies for reimbursement."
  - *Score:* Correctness `0/2`, Instruction Following `1/2`, Format `No` (Misses the mandatory conditional clause *"prior to ordering"*).
- **Improved Prompt:** Grounded QA template requiring exact constraint check, 1–2 sentences, and quoted phrase.
  - *Illustrative Output:* `No. Although $450 is under the $500 limit, Policy 4.2 requires manager approval "prior to ordering," so requesting approval afterward does not meet the rule.`
  - *Score:* Correctness `2/2`, Instruction Following `2/2`, Format `Yes`.

---

### Aggregate Comparison Summary (10 Examples)

| Metric | Basic Prompts | Improved Prompts | Change |
| :--- | :---: | :---: | :---: |
| **Total Correctness Score** (max 20) | 7 / 20 (35%) | 20 / 20 (100%) | +13 pts |
| **Total Instruction-Following Score** (max 20) | 9 / 20 (45%) | 20 / 20 (100%) | +11 pts |
| **Format-Compliant Outputs** (out of 10) | 2 / 10 (20%) | 10 / 10 (100%) | +8 outputs |
| **Examples with Hallucinations / Wrong Assumptions** | 7 / 10 | 0 / 10 | −7 errors |

> *Again, these scores reflect the illustrative failure-mode pairs shown above. When executing live prompts on a smaller local model (e.g., `flan-t5-base`), expect improved prompts to significantly outperform basic prompts, though occasional JSON-syntax or abstention slips may still occur and should be logged using the table format in Section 4.*

---

## 4. Correctness & Instruction-Following Error Log

### Error Taxonomy
- **Correctness Errors** *(what the model got factually wrong)*:
  - `C-HAL-EX` — Extrinsic hallucination (invented outside fact/value)
  - `C-HAL-IN` — Intrinsic hallucination (contradicts or distorts source fact)
  - `C-OMI` — Key fact or condition omitted
  - `C-ATT` — Misattribution (mixing up entities, dates, or owners)
- **Instruction-Following Errors** *(how the model violated prompt rules)*:
  - `I-FMT` — Wrong output format or extra conversational prose
  - `I-LEN` — Length or detail mismatch
  - `I-LBL` — Disallowed/invented label or schema key
  - `I-ABS` — Failed to abstain when required information was missing

### Detailed Error Record (Basic Prompt Runs)

| Error ID | Ex # | Task | Error Type | Severity | Observed Failure | Root Cause | Fix Applied in Improved Prompt |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| E-01 | 1 | Summarization | `C-HAL-EX` / `I-LEN` | Medium | Added "profits" and "entire fleet"; omitted dollar amounts | Prompt `"Summarize this."` gave no length or grounding rule | Added 2-sentence/45-word cap and "preserve exact numbers" rule |
| E-02 | 2 | Summarization | `C-HAL-EX` | High | Invented "digital e-books" and "two-week policy" | Asking for a "detailed" summary of a 3-sentence notice forced padding | Matched length target (1 sentence, 30 words) to source size |
| E-03 | 3 | Summarization | `C-HAL-IN` / `C-HAL-EX` | High | Turned "18 min faster onset" into "18 min longer sleep"; invented doctor advice | No separation between finding, non-finding, and tone constraints | Requested explicit outcome, non-significant metric, limitation, and "no medical advice" |
| E-04 | 4 | Extraction | `I-FMT` / `C-OMI` | Medium | Added chatty preamble; dropped due date and inspection status | No schema specified | Supplied strict JSON schema with `"no prose"` rule |
| E-05 | 5 | Extraction | `C-HAL-EX` / `I-ABS` | Critical | Fabricated contact name, exact date, and `$50,000` budget | Asked for keys without allowing `null` | Added explicit `null` fallback and "do not guess or infer" |
| E-06 | 6 | Extraction | `C-ATT` | High | Assigned Maya's Oct 3 deadline to Devon | Unstructured prose list blurred per-entity boundaries | Used structured array of `{owner, task, due_date}` with per-owner `null` rule |
| E-07 | 7 | Classification | `I-LBL` / `I-FMT` | Medium | Created free-form label `"Subscription Refund / Payment Error"` | No closed label set or output schema | Defined allowed enum lists and JSON-only format |
| E-08 | 8 | Classification | `C-HAL-IN` | High | Labeled a feature request as a `"Bug"` | Basic prompt created a forced binary choice missing the true class | Expanded allowed labels to cover `"Feature Request"` |
| E-09 | 9 | QA | `C-HAL-EX` / `I-ABS` | Critical | Invented `$15–$40/month` VM pricing | No explicit abstention instruction | Added exact fallback phrase `"Not stated in the provided context."` |
| E-10 | 10 | QA | `C-OMI` | High | Answered "Yes" while missing *"prior to ordering"* | Prompt didn't force checking qualifiers/quoting source | Required verifying all conditions and citing exact quote |

### Key Takeaways from Error Analysis
1. **Unbounded prompts invite hallucination:** Asking for a `"detailed summary"` of short text almost always forces filler facts.
2. **Always provide an escape hatch:** Without `null` or `"Not stated in the provided context."`, models treat guessing as helpfulness.
3. **Structured schemas fix both format and correctness:** JSON arrays of objects prevented cross-owner date contamination in Example 6.
4. **Closed label sets prevent taxonomy drift:** Enumerated categories turn free-text guesses into downstream-usable classifications.

---

## 5. Prompting vs. RAG vs. Fine-Tuning

When adapting an LLM to a real-world application, teams generally choose among three complementary techniques:

### 5.1 Prompting (In-Context Learning)
- **What it is:** Guiding a frozen, pre-trained model purely through instructions, constraints, output schemas, and optional few-shot examples placed inside the context window.
- **Pros:** Fastest to iterate (minutes), zero training cost, works with closed APIs or open models, easy to inspect and version.
- **Cons:** Limited by context window; cannot teach large private corpora directly; repeats token costs on every call; weaker at locking in highly specialized syntax or domain jargon at scale.

### 5.2 RAG (Retrieval-Augmented Generation)
- **What it is:** Connecting an LLM to an external knowledge base (e.g., PDFs, wiki, SQL, vector database). At query time, a retriever fetches the top-*k* relevant chunks and injects them into the prompt so the model generates a grounded answer with citations.
- **Pros:** Keeps facts **fresh in real time** (just update the index); dramatically reduces hallucinations; supports document-level permissions and source citations; no retraining needed.
- **Cons:** Adds infrastructure complexity (chunking, embeddings, retrieval tuning, reranking); answer quality fails if retrieval misses the right chunk.

### 5.3 Fine-Tuning
- **What it is:** Updating a model's weights on a curated dataset of input/output examples (e.g., full fine-tuning or parameter-efficient LoRA/QLoRA) so behavior, style, reasoning pattern, or domain conventions are baked directly into the model.
- **Pros:** Strongest for consistent tone, specialized output formats, low-latency small models, and domain-specific phrasing without repeating huge few-shot prompts.
- **Cons:** Expensive and slow to curate datasets, train, evaluate, and maintain; **poor choice for fast-changing facts** (risks baking stale knowledge or overfitting); harder to audit citations than RAG.

### Side-by-Side Comparison Matrix

| Dimension | Prompting | RAG | Fine-Tuning |
| :--- | :--- | :--- | :--- |
| **Primary Goal** | Control task, format & reasoning | Inject private / up-to-date facts | Internalize style, format & domain behavior |
| **Model Weights Changed?** | No | No | Yes (or adapter layers like LoRA) |
| **Data Needed** | 0–5 examples (in prompt) | Document corpus / knowledge base | Hundreds to tens of thousands of labeled pairs |
| **Updating Facts** | Edit prompt immediately | Re-index changed docs (minutes) | Re-train & re-deploy model (hours/days) |
| **Hallucination Control** | Moderate (via grounding rules) | Strong (grounded + verifiable citations) | Weak–Moderate (can still hallucinate facts) |
| **Cost & Engineering Effort** | Very low | Medium | Medium–High |
| **Best Use Case** | Prototyping, summarization, extraction, classification | Company Q&A, support bots, legal/medical doc lookup | Custom classification, brand voice, compact task-specific models |

### Decision Flowchart

```mermaid
flowchart TD
    A["New LLM Task"] --> B{"Can clear instructions +<br/>few-shot examples hit quality?"}
    B -- Yes --> C["Start with Prompting"]
    B -- No --> D{"Does the model lack<br/>private or fresh facts?"}
    D -- Yes --> E["Add RAG<br/>(Retrieve & Ground)"]
    D -- No --> F{"Need strict style, domain skill,<br/>or smaller cheaper model?"}
    F -- Yes --> G["Use Fine-Tuning<br/>(LoRA / SFT)"]
    F -- No --> H["Improve evals, chunking,<br/>or upgrade base model"]
    E --> I{"Still missing format/style<br/>or high latency?"}
    I -- Yes --> J["Combine RAG + Fine-Tuning"]
    I -- No --> K["Ship & Monitor"]
```

**Rule of thumb:** Always start with **prompting** and build an evaluation set. Add **RAG** when the model needs external or changing *knowledge*. Use **fine-tuning** when the model needs to learn *behavior, tone, or efficiency*—and combine RAG + fine-tuning for production systems that need both.
