# Design Decisions

## 1. Why Common Lisp?

The implementation language is also the training data — the LLM learns to generate code by reading its own training pipeline. This self-hosting constraint means the language choice directly affects both vocabulary size and training performance.

We evaluated four candidates by implementing Karpathy's microgpt (a complete GPT with autograd, training, and inference) in each:

| Language | Vocabulary | CPU time (microgpt) | GPU path |
|---|---|---|---|
| R7RS Scheme + 4 SRFIs | 495 | 170s (CHICKEN), 319s (Chibi) | None |
| Common Lisp (SBCL) | 978 | 12s | Limited (CFFI) |
| Clojure + Java interop | ~742 + unbounded Java | 129s | Yes (DJL/PyTorch JNI) |
| Python | Large | 90s | Yes (PyTorch native) |

### Eliminated options

**Python** was eliminated for vocabulary size. Python's grammar, builtins, and standard library are far larger than any Lisp. Since vocabulary size directly determines embedding and output matrix dimensions, a smaller vocabulary means fewer parameters, faster training, and a more tractable model.

**R7RS Scheme** has the smallest vocabulary (495 identifiers) but unacceptable performance. Even compiled with CHICKEN (Scheme-to-C), it is 14x slower than SBCL. Training anything beyond a toy model on CPU would be impractical.

**Clojure** offers GPU access via the JVM (DJL wrapping PyTorch), but Java interop is a double-edged sword. microgpt.clj needed 17 Java identifiers (Random, IdentityHashMap, Math/pow, etc.). A GPU training pipeline using DJL would add 50-100+ more (NDManager, NDArray, .matMul, etc.), bringing the effective vocabulary to ~850-900 — approaching Common Lisp's 978. At that point Clojure's only advantage (GPU) comes at the cost of an open-ended, unenumerable vocabulary.

### Why Common Lisp wins

- **Closed vocabulary**: the ANSI standard defines exactly 978 symbols in the COMMON-LISP package. Unlike Clojure's Java interop, this is fully enumerable.
- **Performance**: SBCL compiles to native machine code and ran microgpt 7x faster than Python, without any GPU. Typed `defstruct` slots and specialized `double-float` arrays avoid boxing overhead.
- **Self-hosting**: the training code is idiomatic Common Lisp. No FFI calls leak into the vocabulary the model learns from. Infrastructure (OpenBLAS via CFFI for matrix operations) stays outside the training dataset.
- **GPU deferral**: CPU-only training may be sufficient depending on model size. If GPU becomes necessary, it can be added via CFFI without changing the CL code the model trains on.

## 2. Vocabulary

The ANSI Common Lisp standard defines 978 external symbols in the COMMON-LISP package. This is the full vocabulary the LLM needs to learn — every valid identifier in the language.

microgpt.lisp used only 67 of these 978 symbols to implement a complete Transformer with autograd, training, and inference. The full 978 includes symbols for conditions, CLOS, the format DSL, pathnames, and other features that a code-generating model would need to produce real programs.

Additional libraries (if needed) would expand the vocabulary. The design goal is to stay within the 978-symbol standard as much as possible.

## 3. Self-hosting

The training pipeline is written in Common Lisp and serves double duty: it trains the model AND is part of the training dataset. The model learns to write CL by reading (among other things) its own training code.

This means the training code must be idiomatic CL — no FFI calls, no external DSLs, no code that the model couldn't learn to write itself. Performance-critical infrastructure (BLAS bindings, file I/O wrappers) should be isolated from the code the model trains on.

## 4. No implementation-specific extensions

All code uses only ANSI Common Lisp — no `sb-ext:`, `sb-sys:`, or other SBCL-specific packages. This keeps the codebase within the 978-symbol COMMON-LISP vocabulary and ensures it could run on any conforming implementation (SBCL, CCL, ECL, etc.).

In practice this means:
- **No `sb-ext:*posix-argv*`**: scripts read from `*standard-input*` instead of taking file arguments. Input is piped via the shell (e.g., `cat file.lisp | sbcl --script run-tokenizer.lisp`).
- **No `sb-ext:exit`**: scripts terminate naturally when execution reaches the end of the file.

The only SBCL-specific surface is the `sbcl --script` invocation itself, which is a shell concern, not a language concern.

## 5. Tokenization

The 978 CL symbols are identifiers, not a complete tokenization. A real program also contains syntax characters (`(`, `)`, `'`, `` ` ``, `,`, `#'`, `#\`, `#(`), user-defined names, number literals, string literals, and keywords. We use a two-pass tokenizer:

### Pass 1: Symbol-level tokenizer

Assigns fixed integer IDs to every token with a known, closed form:

| Category | Count | Examples |
|---|---|---|
| Syntax tokens | 10 | `(` `)` `'` `` ` `` `,` `,@` `.` `#'` `#\` `#(` |
| CL standard symbols | ~67 used so far | `DEFUN` `LET` `LOOP` `MAPCAR` `FORMAT` ... |
| LOOP keywords | ~15 | `FOR` `FROM` `COLLECT` `DO` `BELOW` ... |
| Common keywords | ~12 | `:TEST` `:TYPE` `:INITIAL-VALUE` ... |
| Character names | 3 | `SPACE` `TAB` `NEWLINE` |

Comments are stripped in preprocessing (both full-line `;` comments and inline `;` comments). Block comments (`#|...|#`) are skipped by the lexer with proper nesting support.

Tokens not in the vocabulary — user-defined names, numbers, and string literals — are emitted as raw strings for the next pass.

Tested against microgpt.lisp: **70.1% of tokens** (1743/2486) received fixed IDs. The remaining 29.9% (743 tokens) are user-defined names (~100 unique), number literals (~20 unique), and string literals (~15 unique).

### Pass 2: BPE (byte-pair encoding)

Runs on the unknown tokens from Pass 1 to assign IDs to user-defined names, numbers, and strings via learned subword merges.

**Training** (`train-bpe.lisp`): Reads a CL source corpus, runs Pass 1, collects the unknown tokens, and learns merge rules using the standard BPE algorithm:

1. Split each unknown token into single characters: `"DEFUN"` → `("D" "E" "F" "U" "N")`
2. Count all adjacent pairs weighted by token frequency across the corpus
3. Merge the most frequent pair into a new symbol everywhere
4. Repeat until the target number of merges is reached (default 300) or no pairs remain

The learned merge rules are saved to `bpe-cache.sexp` as a single S-expression (a list of `(left right)` pairs in merge order).

**Encoding** (`bpe.lisp`): Given a token and the learned merges, splits the token into characters, applies each merge rule in order, and maps the resulting subwords to integer IDs. BPE IDs start from 1016 (after the symbol-level vocabulary). A `<UNK>` fallback token handles characters not seen during training.

**Integration**: `run-tokenizer.lisp` loads `bpe-cache.sexp` if present (via `probe-file`) and applies BPE to any token not recognized by Pass 1. The summary reports Pass 1 coverage, BPE coverage, and remaining unknowns separately.

### Total vocabulary

| Component | Count |
|---|---|
| Symbol-level (Pass 1) | 1,016 |
| BPE subwords (Pass 2) | 365 |
| BOS token | 1 |
| **Total** | **1,382** |

This is 36x smaller than GPT-2's 50,257, directly reducing embedding and output matrix dimensions.

### Module structure

| File | Purpose |
|---|---|
| `preprocess.lisp` | Text preprocessing (`strip-comment-lines`) |
| `lexer.lisp` | Generic CL lexer (`tokenize`: text → list of token strings) |
| `symbol-tokenizer.lisp` | Vocabulary registration (populates `*vocab*` with fixed IDs) |
| `bpe.lisp` | BPE training, encoding, and merge persistence |
| `autograd.lisp` | Scalar computation graph with automatic differentiation |
| `model.lisp` | GPT architecture: hyperparameters, weight init, forward pass |
| `checkpoint.lisp` | Save/load model weights and optimizer state |
| `train.lisp` | CLI — trains the model, saves checkpoints |
| `infer.lisp` | CLI — generates text from a trained checkpoint |
| `run-tokenizer.lisp` | CLI — runs tokenizer pipeline with coverage stats |
| `train-bpe.lisp` | CLI — trains BPE merges from a corpus |
| `test-harness.lisp` | Minimal test framework (`test-equal`, `test-true`, `test-summary`) |
| `symbol-tokenizer-test.lisp` | 50 tests: preprocessor, lexer, vocabulary, integration |
| `bpe-test.lisp` | 24 tests: BPE training, encoding, persistence |

Each module is a plain `.lisp` file. Modules are loaded via `(load (merge-pathnames "file.lisp" *load-truename*))` so they resolve relative to the loading file's directory.

## 6. Testing

Common Lisp has no built-in test framework. The standard provides `assert` and `check-type` for runtime invariants, but nothing for structured test suites with pass/fail reporting.

Rather than pulling in an external library (which would expand the vocabulary), `test-harness.lisp` implements a minimal harness in ~20 lines: two functions (`test-equal`, `test-true`), three counters (`*tests-run*`, `*tests-passed*`, `*tests-failed*`), and a summary line at the end. Failed tests print expected vs. actual values; passing tests are silent.

Tests are split by subsystem:
- `symbol-tokenizer-test.lisp` (50 tests): preprocessing, lexing, vocabulary registration, integration, and edge cases. Verifies all 978 ANSI CL symbols are present and no duplicate IDs exist.
- `bpe-test.lisp` (24 tests): character splitting, pair merging, pair counting, BPE training, save/load round-trip, vocabulary construction, and token encoding.

## 7. Model size

Our vocabulary (1,382 tokens) is 36x smaller than GPT-2's (50,257). This directly shrinks the embedding and output matrices — the two largest parameter consumers — making much smaller models viable.

Total parameters = VE + BE + L(12E² + 4E) + 2E, where V = vocab size, E = embedding dimension, B = context length, L = layers. Weight tying (`lm_head` shares weights with `wte`) saves an additional VE parameters.

### Configurations considered

| Config | E | L | heads | B | V | Params | Memory (Adam) |
|---|---|---|---|---|---|---|---|
| microgpt.lisp | 16 | 1 | 4 | 16 | 27 | **4.2K** | ~100 KB |
| Tiny | 64 | 2 | 4 | 256 | 1,400 | **205K** | ~5 MB |
| Small | 128 | 4 | 4 | 256 | 1,400 | **1.0M** | ~24 MB |
| Medium | 256 | 6 | 8 | 512 | 1,400 | **5.2M** | ~125 MB |
| Large | 512 | 8 | 8 | 512 | 1,400 | **26M** | ~624 MB |
| GPT-2 Small | 768 | 12 | 12 | 1024 | 50,257 | **124M** | ~3 GB |

microgpt.lisp trained 4.2K parameters in ~12 seconds on SBCL with no BLAS. Rough CPU feasibility estimates: Tiny in minutes, Small in hours, Medium in hours with OpenBLAS, Large likely needs GPU.

### Chosen configuration: Tiny

Starting with Tiny (203,136 parameters measured, CPU-only). Each 100-step training run completes in ~10 minutes on SBCL with a 16GB heap, giving fast iteration on the architecture before scaling up.

### Training hyperparameters

The following values differ from microgpt.lisp and have not yet been tuned. They were chosen as starting points based on conventional defaults, not empirical testing.

| Parameter | Value | microgpt value | Rationale |
|---|---|---|---|
| `*num-steps*` | 100 | 1000 | Reduced from 1000 pending performance data on larger model |
| `*train-seq-len*` | 32 | 16 (full context) | Shorter than `block_size` (256) to limit computation graph size |
| `*learning-rate*` | 0.001 | 0.01 | Lower for larger model (conventional heuristic) |
| `*beta1*` | 0.9 | 0.85 | Standard Adam default |
| `*beta2*` | 0.999 | 0.99 | Standard Adam default |
| `*temperature*` | 0.8 | 0.5 | Inference sampling temperature |
| Init scale | 0.02 | 0.08 | GPT-2 convention for larger embeddings |
| Inference samples | 5 | 20 | Fewer samples for initial testing |

### Early observations

With a ~13K token corpus (the consgpt.lisp codebase itself) and 100 training steps at sequence length 32:

- **Loss**: Drops from ~7.2 (random guessing over 1,382 tokens) to the 4–5 range, but remains noisy with large step-to-step variance.
- **Coverage**: 100 steps × 32 tokens = 3,200 tokens trained on — only ~25% of the corpus. The model hasn't seen the full training data even once.
- **Inference**: Output is token soup. Specific patterns observed at temperature 0.8:
  - Parentheses appear frequently and sometimes in plausible nesting patterns, but do not form valid S-expressions.
  - High-frequency project identifiers dominate: `VAL-DATA`, `*BPE-VOCAB*`, `GETHASH`, `PAIR`, `CHARS`, `*NEXT-ID*`, `:LOCAL-GRADS`, `:CHILDREN`.
  - Common CL symbols appear (`DEFUN`, `LET`, `SETF`, `DOLIST`, `IF`, `LAMBDA`, `MAPCAR`) but are not placed in syntactically valid positions.
  - Rare CL symbols from the full 978-symbol vocabulary appear at random (`LEAST-NEGATIVE-NORMALIZED-SHORT-FLOAT`, `PPRINT-TABULAR`, `BROADCAST-STREAM-STREAMS`) — the model has not yet learned their low frequency.
  - The model has learned roughly what tokens exist but not how they combine.
- **Checkpoint size**: ~13MB for the Tiny config.

## 8. Autograd

The model uses scalar automatic differentiation, ported from microgpt.lisp. Each number in the computation is a `val` struct node storing:
- `data`: the scalar value from the forward pass
- `grad`: d(loss)/d(this node), filled during backward
- `children`: input nodes that produced this node
- `local-grads`: d(this node)/d(each child) — the chain rule factors

Differentiable operations (`vadd`, `vmul`, `vpow`, `vlog`, `vexp`, `vrelu`) create new `val` nodes whose children point to their inputs. The `backward` function performs a DFS topological sort from the loss node, then walks in reverse, accumulating gradients via the chain rule.

### Memory management

With a 203K-parameter model and sequence length 32, each training step creates millions of `val` nodes (~1GB+). Without intervention, these accumulate across steps and exhaust the heap.

Two measures prevent this:

1. **Graph detachment in `backward`**: After computing all gradients, `backward` walks the topological ordering and nils out `children` and `local-grads` on every node. This breaks the interconnected DAG into isolated nodes that SBCL's GC can sweep individually, rather than tracing millions of connected nodes as one component.

2. **Scoped graph references in the training loop**: The computation graph variables (`loss`, `losses`, `cache-keys`, `cache-vals`) are bound in an inner `let*` whose scope exits before the loss is printed. Only `loss-val` (a plain `double-float`) survives, so no `val` node references persist between steps.

For inference, the KV cache holds `val` nodes that reference their creation graph. After each generated token, `infer.lisp` detaches the KV cache entries (nils out their `children` and `local-grads`) so the computation graph from that position can be collected.

## 9. Checkpointing

Training state is persisted to `model-cache.sexp` so that training can be stopped and resumed, and inference can run from a trained model without retraining.

### What is saved

| Field | Purpose | Needed for |
|---|---|---|
| Step number | Adam bias correction, batch selection, display | Training |
| Hyperparameters | Validation on load (n-embd, n-layer, n-head, block-size, vocab-size) | Both |
| Weights | `val-data` for every parameter, keyed by state-dict name | Both |
| Adam first moment (`*adam-m*`) | Optimizer state for smooth resumption | Training |
| Adam second moment (`*adam-v*`) | Optimizer state for smooth resumption | Training |

### Format

The checkpoint is a sequence of five S-expressions read with `(read stream)`: step number, config list, weights alist, adam-m list, adam-v list. Double-floats are written with `*print-readably*` to preserve full precision on round-trip. File size: ~13MB for the Tiny config.

Parameters are flattened in sorted state-dict key order (enforced in `init-model`) so the Adam arrays have a deterministic mapping to weights across save/load.

### Train/infer split

Training and inference are separate scripts:

- **`train.lisp`**: Reads training data from stdin, trains the model, saves checkpoints every `*checkpoint-interval*` steps (default 10). On startup, loads `model-cache.sexp` if present and resumes from the saved step. LR decay is relative to the current run; Adam bias correction uses the absolute step count.

- **`infer.lisp`**: Loads a checkpoint and generates text. Does not read from stdin — the vocabulary is fully determined by the tokenizer modules and BPE merges. Does not need `--dynamic-space-size` since inference creates a much smaller computation graph (one token at a time, no backward pass).

## 10. Training data

The current training corpus is the consgpt.lisp codebase itself (`cat *.lisp`), producing ~13K token IDs. This is small but sufficient for validating the pipeline. The model learns to generate code by reading its own source — a self-hosting property. Generated data files (`.sexp`) are excluded by using a non-`.lisp` extension.

The model currently sees only the subset of CL symbols used in the training pipeline.
