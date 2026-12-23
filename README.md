# Hierarchical Repository-Level Code Summarization with a Quantized Small Language Model and Graph-Guided Context

A locally deployable framework that generates structured natural-language summaries of Python code at function, class, file and repository level. It uses a 4-bit quantized, LoRA-fine-tuned Gemma-2-2B-IT model and supplies it with graph-derived structural context (a Hierarchical Global Code Property Graph, HGCPG) and anonymized identifiers. No proprietary cloud API is required.

**Authors:** Eric Binu Koshy, Dr. Sunitha E.V — Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Amritapuri, India.

---

## 1. Problem

- Existing code summarizers mostly produce one docstring-style sentence per function and do not address repository-level summaries.
- Large proprietary models are costly and raise privacy concerns. Small open models lack code-structure awareness and hallucinate from identifier names.
- Baseline failure modes identified: name-based hallucination, no structural awareness, no cross-function context, hallucinated library references, repetition/truncation, no granularity control.

## 2. Approach

The base model is held fixed (Gemma-2-2B-IT, 4-bit). Quality gains come from the context supplied to it:

1. **Identifier anonymization** (reversible), so the model reasons from code logic rather than names.
2. **HGCPG structural analysis**: AST, control-flow graph (CFG) and data-dependency graph (DDG).
3. **Scope-aware entity tracing** (use-definition chains independent of names).
4. **Structured encoding**: the graphs are serialized as tagged text blocks. No separate graph neural network is used.
5. **Monologue-based prompt** that instructs the model to derive summaries from operations, control flow and data structures.
6. **Cross-file dependency graph merging** for repository-level summaries.
7. **Reference-free evaluation** grounded in the source code.

## 3. Architecture

![Architecture of the HGCPG-guided summarization pipeline](docs/architecture.png)

Source code enters the input layer and takes one of two paths: a **code analysis pipeline** (code snippet or file: function/class/file level) or a **repository analysis pipeline** (cross-file level). Both feed the monologue-based prompt, which goes to the generation layer: Gemma-2B with the LoRA adapter fine-tuned on filtered CodeSearchNet (Python) data. The outputs are a repo-level summary, or a file-/function-level summary after desanitization. Each output is scored by the evaluation framework with Prometheus 7B as the independent LLM judge (`R_sem`, `R_flow`, `R_cov` → `S_repo`; `S_sem`, `S_cov`, `S_ent` → `S_code`).

## 4. Workflow

### 4.1 Single-file path

| Stage | Component | Operation |
|---|---|---|
| 1 | Code Sanitization | Normalizes whitespace and blank lines, keeps inline comments, and maps user-defined names to synthetic labels (`func_0`, `var_1`, `class_0`) through a reversible mapping that is reset for each code unit. |
| 2 | HGCPG Structural Analysis | Builds three linked views: AST (Python `ast`), CFG (statement nodes with types and line numbers, execution edges) and DDG (variable definition-to-use links). |
| 3 | Entity Tracer | Tracks use-definition over the AST with a stack of scope dictionaries (frame pushed on function/class entry, uses resolved inner to outer), producing a use-to-definition trace map. |
| 4 | Structured Encoder | Linearizes the graphs into three tagged blocks: `<PATTERN_ANALYSIS>` (idioms such as recursion and generators), `<CFG_START>…<CFG_END>` and `<TRACE_START>…<TRACE_END>`. These are concatenated with the anonymized code. |
| 5 | Monologue-based Prompt | Injects anonymized code and structural context into a fixed template that specifies scope (function, class, file or repository) and metadata (argument counts, method lists). |
| 6 | Summary Generator | Fine-tuned Gemma-2-2B-IT with greedy decoding, repetition penalty and n-gram constraint. Token budgets: 300 (function), 400 (class/file), 512 (repository). |
| 7 | Desanitization | Reverses the Stage 1 mapping so the output uses the original names. |

**Granularity (auto mode):** a file with more than three top-level functions is summarized per function; a file with at least one class per class; otherwise per file.

### 4.2 Repository path

1. **Per-file analysis:** Python files are discovered recursively (cache, virtual-environment and dependency directories excluded) and processed through the single-file pipeline.
2. **Cross-file dependency analysis:** builds an entity registry (file to its functions and classes), a directed import graph (import type and module name), and a cross-file call graph by matching call sites to the registry. It derives import-chain depth, most-imported modules and entry-point candidates.
3. **Repo-graph merger:** merges the per-file HGCPGs, import graph and call graph into one repository graph, renders it as a textual architecture description, and combines it with selected per-file summaries as input to Stage 6.

Output: a repository summary with the sections High-level overview, Folder structure and File-by-file short summary.

## 5. Model and Training

| Item | Value |
|---|---|
| Base model | `google/gemma-2-2b-it` |
| Quantization | 4-bit NF4 (BitsAndBytes) with double quantization |
| Fine-tuning | LoRA (PEFT), `r=8`, `alpha=32`, `dropout=0.05`, target modules `q_proj`, `v_proj`; about 0.37% trainable parameters |
| Objective | Causal LM: function body (no docstring) as input, docstring as target |
| Data | CodeSearchNet (Python); functions with docstrings of at least 5 tokens, at most 512 tokens; 10,000 samples (seed 42) |
| Optimization | 5 epochs, learning rate 2e-4, 8-bit Paged AdamW, batch size 4 × 4 gradient accumulation (effective 16) |
| Hardware | One NVIDIA T4 GPU, about 3 hours |
| Inference | Greedy decoding; about 4–5 GB model footprint in 4-bit |

The trained adapter is in [`final_adapter/`](final_adapter/).

## 6. Evaluation Method (reference-free)

BLEU/ROUGE are unsuitable for multi-section technical summaries, so summaries are scored against the source code.

**Code snippet summaries**
- `S_sem`: semantic correctness from the Prometheus-2 (7B) judge, temperature 0, 1–5 rubric normalized by dividing by 5.
- `S_cov`: share of the source's functions and classes (found via AST) that the summary mentions, averaged over functions and classes.
- `S_ent`: share of identifiers named in the summary (backtick-wrapped) that exist in the source.
- `S_code = 0.80·S_sem + 0.15·S_cov + 0.05·S_ent`

**Repository summaries**
- `R_sem`: Prometheus-2 judgment against a deterministic fact sheet (file inventory, import edges, per-file class/function counts, entry-point candidates).
- `R_flow`: heuristic term matching for entry points, dependency chains and invocation patterns.
- `R_cov = 0.7·(files mentioned / min(6, files)) + 0.3·(folders mentioned / min(3, folders))`
- `S_repo = 0.75·R_sem + 0.15·R_flow + 0.10·R_cov`
- Summaries missing any of the three required sections are excluded.

## 7. Results

Raw Gemma-2B (same 4-bit model, plain prompt) compared with the full framework. All scores are in [0, 1].

| Level | Metric | Raw Gemma-2B | Framework | Gain |
|---|---|---|---|---|
| Snippet | Semantic | 0.61 | 0.84 | +38% |
| Snippet | Coverage | 0.48 | 0.92 | +92% |
| Snippet | Entity faithfulness | 0.55 | 0.89 | +62% |
| Snippet | **S_code** | 0.59 | **0.85** | +44% |
| Repository | Semantic | 0.52 | 0.81 | +56% |
| Repository | Flow | 0.33 | 0.83 | +152% |
| Repository | File/folder coverage | 0.41 | 0.88 | +115% |
| Repository | **S_repo** | 0.48 | **0.82** | +71% |

**Ablation (each row removes one component)**

| Level | Configuration | Composite |
|---|---|---|
| Snippet | Full framework | 0.85 |
| Snippet | − HGCPG analysis | 0.69 |
| Snippet | − Identifier masking | 0.67 |
| Snippet | − Structured encoding | 0.74 |
| Snippet | Raw baseline | 0.59 |
| Repository | Full framework | 0.82 |
| Repository | − Per-file HGCPG summaries | 0.67 |
| Repository | − Repository graph merger | 0.59 |
| Repository | Raw baseline | 0.48 |

**Human evaluation:** two raters, 10 snippet and 5 repository summaries, κ = 0.72. Human faithfulness correlated with `S_sem` (r = 0.79) and with `R_sem` (r = 0.76).

## 8. Repository Contents

| Path | Description |
|---|---|
| `Gemma_2B_Training_CodeSearchNet.ipynb` | LoRA fine-tuning of Gemma-2-2B-IT on CodeSearchNet (Python). |
| `final_adapter/` | Trained LoRA adapter and tokenizer files. |
| `Code_Summarization_Pipeline_UI.ipynb` | Interactive interface (ipywidgets): code-snippet tab and repository tab. Scores with MiniLM embeddings, coverage and faithfulness; it does not use the Prometheus judge. |
| `Code_Summarization_Pipeline_Evaluation.ipynb` | Full pipeline with the HGCPG, fact-sheet builder, Prometheus-2 judge and batch evaluation. No UI. |
| `eval_datasets/` | 25 code snippets (`code_snippets_dataset.json`) and 15 public repository URLs (`repo_urls_dataset.json`) used by the evaluation notebook. |
| `docs/architecture.png` | Architecture diagram. |

## 9. Usage

Requirements: Python 3, a CUDA GPU (NVIDIA T4 or better), and a HuggingFace account with access to `google/gemma-2-2b-it`. The notebooks were run on Kaggle (T4).

1. Clone the repository so that `final_adapter/` sits next to the notebook (the default adapter path is `./final_adapter`).
2. **Interactive interface:** open `Code_Summarization_Pipeline_UI.ipynb`, run all cells, enter the HuggingFace token in the login widget, and use the interface at the end.
3. **Evaluation:** open `Code_Summarization_Pipeline_Evaluation.ipynb` from the repository root so that `eval_datasets/` resolves, and run all cells. Results are written to `eval_results/`. Prometheus-2 (7B, 4-bit) and Gemma are swapped in GPU memory so that both fit on a single T4.
4. **Retraining:** run `Gemma_2B_Training_CodeSearchNet.ipynb`.

## 10. Implementation Notes and Limitations

- The notebooks' repository mode uses a fast analyzer (`QuickRepositoryAnalyzer`): file scanning, import and entity extraction, and one LLM call.
- Python source only. Extension to statically typed languages is future work.
- `S_sem` may carry judge-model family bias. `R_flow` uses keyword matching and can miss semantically equivalent phrasings.
- Human evaluation is a pilot with two raters.
- The results above come from the authors' own evaluation sets.
