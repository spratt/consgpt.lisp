# consgpt.lisp

A minimal LLM trained on Common Lisp that can generate functional code from a prompt.

See [DESIGN.md](DESIGN.md) for design decisions and rationale.

## Prerequisites

- [SBCL](http://www.sbcl.org/) (Steel Bank Common Lisp)

## Symbol tokenizer

The symbol-level tokenizer assigns fixed integer IDs to known CL symbols, syntax tokens, and keywords. Unknown tokens (user-defined names, numbers, strings) are emitted as raw strings for a future BPE pass.

```
cat <input-file> | sbcl --script run-tokenizer.lisp
```

Output format:

```
  ID  TOKEN      — known token with its integer ID
   ?  TOKEN      — unknown token (raw string for BPE)
```

A summary with coverage statistics and unknown token frequencies is printed at the end.

## Tests

```
sbcl --script test.lisp
```

## Related projects

- [microgpt.lisp](https://github.com/spratt/microgpt.lisp) — Karpathy's microgpt translated to Common Lisp (used as test input for the tokenizer)
- [microgpt.scm](https://github.com/spratt/microgpt.scm) — microgpt in R7RS Scheme
- [microgpt.clj](https://github.com/spratt/microgpt.clj) — microgpt in Clojure
