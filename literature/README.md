# Literature: lost in the middle

Five papers that frame the problem, plus related work. Venues and numbers were checked against the official proceedings page or the arXiv abstract.

## 1. Lost in the Middle: How Language Models Use Long Contexts
Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang. TACL 12 (2024), 157–173. arXiv:2307.03172.

On multi-document QA and synthetic key-value retrieval, accuracy is highest when the relevant information is at the start or the end of the input and drops when it is in the middle, a U-shaped curve. This holds even for models built for long contexts. Putting the query both before and after the data ("query-aware contextualization") nearly solves key-value retrieval for decoder-only models but changes little on multi-document QA.
**Relevance:** our task is their key-value retrieval, made to fit GPT-2's window (word keys and 3-digit values instead of UUIDs). Our query-first condition is their query-aware contextualization.

## 2. Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization
Hsieh, Chuang, Li, Wang, Le, Kumar, Glass, Ratner, Lee, Krishna, Pfister. Findings of ACL 2024, 14982–14995. arXiv:2406.16008.

Shows that LLMs have a U-shaped *attention* bias: the start and end of the input get more attention whatever their relevance. Models attention to a document as relevance plus a positional bias, estimates the bias with a dummy document, and subtracts it ("found-in-the-middle"). Improves RAG accuracy by up to 10 points (published version).
**Relevance:** the motivation for our intervention. We test a token-level variant (divide by the measured positional profile at the answer position) on a task where the relevant position is known exactly.

## 3. On the Emergence of Position Bias in Transformers
Wu, Wang, Jegelka, Jadbabaie. ICML 2025, PMLR 267:67756–67781. arXiv:2502.01951.

Models attention masks as directed graphs and shows that the causal mask by itself pushes attention toward early positions across layers, while relative position encodings and decay masks favour nearby positions; the two effects trade off. Links the result to lost-in-the-middle and attention sinks.
**Relevance:** predicts a primacy effect even in a model with learned absolute positions such as GPT-2, which our H1 tests.

## 4. Make Your LLM Fully Utilize the Context (IN2 training)
An, Ma, Lin, Zheng, Lou, Chen. NeurIPS 2024. arXiv:2404.16811.

A data-driven fix: fine-tune on synthesized long contexts where the answer needs fine-grained information from a short segment placed anywhere. FILM-7B (from Mistral-7B) largely removes lost-in-the-middle on their probing tasks and improves NarrativeQA (23.5 → 26.9 F1) while keeping short-context scores (MMLU 59.3 → 59.2).
**Relevance:** the training-time alternative to our inference-time fix. We cannot fine-tune here, so we compare against inference-time interventions only.

## 5. Attention Sorting Combats Recency Bias in Long Context Language Models
Peysakhovich, Lerer. arXiv:2310.01427 (2023; no peer-reviewed venue found).

Argues that attention priors learned in pre-training make models attend less to relevant information placed early. Proposes *attention sorting*: decode one step, reorder documents by the attention they receive (most attended last), repeat, then answer. Greatly improves QA accuracy on a synthetic long-context task.
**Relevance:** another way to use the model's own attention to undo position bias. It costs extra forward passes; our calibration costs none at test time.

## Related work
- Olsson et al., "In-context Learning and Induction Heads", Transformer Circuits Thread, 2022: the copy mechanism that lets small models do key-value lookup at all.
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks", ICLR 2024 (arXiv:2309.17453): the first token absorbs a large share of attention. Our calibration leaves it untouched.
- Hsieh et al., "RULER", COLM 2024 (arXiv:2404.06654): retrieval at depth as one of many long-context probes.

## What is open
1. Most evidence for the U-shape comes from instruction-tuned models with 4K+ windows. Whether it appears in small base models at a few hundred tokens, and how it changes with scale, is less clear.
2. Calibration is usually tested on RAG, where the relevant document is not known for sure. A synthetic task with a known gold position tests the mechanism more directly.
3. Liu et al. report that query-aware contextualization helps key-value retrieval. It is untested on base models this small.
