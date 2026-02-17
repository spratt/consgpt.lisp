# consgpt.lisp

A minimal LLM trained on Common Lisp that can generate functional code from a prompt.

See [DESIGN.md](DESIGN.md) for design decisions and rationale.

## Prerequisites

- [SBCL](http://www.sbcl.org/) (Steel Bank Common Lisp)

## Symbol tokenizer

The symbol-level tokenizer assigns fixed integer IDs to known CL symbols, syntax tokens, and keywords. Unknown tokens (user-defined names, numbers, strings) are passed to BPE if trained merges are available.

```
cat <input-file> | sbcl --script run-tokenizer.lisp
```

Output format:

```
  ID  TOKEN              — known token with its integer ID (Pass 1)
 BPE  TOKEN  -> ID ...   — token encoded by BPE (Pass 2)
   ?  TOKEN              — unknown token (no BPE or partial coverage)
```

A summary with coverage statistics is printed at the end.

## BPE training

Train byte-pair encoding merges on a CL source corpus:

```
cat <training-files> | sbcl --script train-bpe.lisp
```

This writes `bpe-cache.sexp` which `run-tokenizer.lisp` loads automatically when present. The default is 300 merges (editable in `train-bpe.lisp`).

## Training

Train the GPT model on CL source code:

```
cat <training-files> | sbcl --dynamic-space-size 16384 --script train.lisp
```

The `--dynamic-space-size 16384` flag increases SBCL's heap to 16GB. The scalar autograd engine builds a computation graph of millions of Value nodes per training step, which exceeds the default 1GB heap.

Training saves checkpoints every 10 steps to `model-cache.sexp`. To resume training from where you left off, just run the same command again — it picks up automatically.

Training configuration (sequence length, number of steps, learning rate, etc.) can be edited at the top of `train.lisp`.

## Inference

Generate text from a trained model:

```
sbcl --script infer.lisp
```

Requires a `model-cache.sexp` from a previous training run. No stdin pipe needed — the vocabulary is reconstructed from the tokenizer modules and BPE merges.

Inference configuration (temperature, number of samples) can be edited at the top of `infer.lisp`.

## Tests

```
sbcl --script symbol-tokenizer-test.lisp
sbcl --script bpe-test.lisp
```

## Related projects

- [microgpt.lisp](https://github.com/spratt/microgpt.lisp) — Karpathy's microgpt translated to Common Lisp (used as test input for the tokenizer)
- [microgpt.scm](https://github.com/spratt/microgpt.scm) — microgpt in R7RS Scheme
- [microgpt.clj](https://github.com/spratt/microgpt.clj) — microgpt in Clojure
