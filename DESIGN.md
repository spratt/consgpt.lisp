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

The learned merge rules are saved to `merges.lisp` as a single S-expression (a list of `(left right)` pairs in merge order).

**Encoding** (`bpe.lisp`): Given a token and the learned merges, splits the token into characters, applies each merge rule in order, and maps the resulting subwords to integer IDs. BPE IDs start from 1016 (after the symbol-level vocabulary). A `<UNK>` fallback token handles characters not seen during training.

**Integration**: `run-tokenizer.lisp` loads `merges.lisp` if present (via `probe-file`) and applies BPE to any token not recognized by Pass 1. The summary reports Pass 1 coverage, BPE coverage, and remaining unknowns separately.

### Estimated total vocabulary

The symbol-level pass covers ~124 fixed tokens. BPE over user-defined identifiers, numbers, and strings should add roughly 200-500 subword tokens depending on the training corpus. Estimated total: **~300-600 tokens**, compared to GPT-2's 50,257. This small vocabulary directly reduces embedding and output matrix dimensions.

### Module structure

The tokenizer is split into four reusable modules:

| File | Purpose |
|---|---|
| `preprocess.lisp` | Text preprocessing (`strip-comment-lines`) |
| `lexer.lisp` | Generic CL lexer (`tokenize`: text → list of token strings) |
| `symbol-tokenizer.lisp` | Vocabulary registration (populates `*vocab*` with fixed IDs) |
| `run-tokenizer.lisp` | CLI entry point — loads all modules, applies BPE if merges available |
| `bpe.lisp` | BPE training, encoding, and merge persistence |
| `train-bpe.lisp` | CLI entry point — trains BPE merges from a corpus |

Each module is a plain `.lisp` file with no dependencies on the others (except CLI scripts which load the modules they need). Modules are loaded via `(load (merge-pathnames "file.lisp" *load-truename*))` so they resolve relative to the loading file's directory.

## 6. Testing

Common Lisp has no built-in test framework. The standard provides `assert` and `check-type` for runtime invariants, but nothing for structured test suites with pass/fail reporting.

Rather than pulling in an external library (which would expand the vocabulary), `test.lisp` implements a minimal harness in ~20 lines: two functions (`test-equal`, `test-true`), three counters (`*tests-run*`, `*tests-passed*`, `*tests-failed*`), and a summary line at the end. Failed tests print expected vs. actual values; passing tests are silent.

The test file loads the three tokenizer modules directly and exercises them at every level: preprocessing, lexing, vocabulary registration, and the integrated pipeline. It also verifies that all 978 ANSI CL symbols are present in the vocabulary and that no duplicate IDs exist.

## 7. Model size

Our vocabulary (~1,400 tokens) is 36x smaller than GPT-2's (50,257). This directly shrinks the embedding and output matrices — the two largest parameter consumers — making much smaller models viable.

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

Starting with Tiny (~205K parameters, CPU-only). This should train in minutes on SBCL, giving fast iteration on the architecture before scaling up. Can move to Small (~1M) once the pipeline is validated.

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

All of these are candidates for tuning once the training pipeline is stable.

## 8. Training data

The training corpus will include:
- The consgpt.lisp training pipeline itself
- Common Lisp source code (libraries, examples, real programs)
- The exact composition is to be determined

The corpus should cover enough of the 978-symbol vocabulary that the model learns the full language, not just the subset used in the training pipeline.
