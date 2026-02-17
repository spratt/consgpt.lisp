# TODO

## Training

- Increase `*num-steps*` significantly — 100 steps covers only ~25% of the corpus at sequence length 32
- Tune hyperparameters — all current values are conventional defaults, not empirically tested
- Expand training corpus with additional CL source code (libraries, examples, real programs) to cover more of the 978-symbol vocabulary

## Scaling

- Move to Small config (~1M params) once Tiny pipeline is validated
- Medium and Large configs may need OpenBLAS (via CFFI) or GPU acceleration
- GPU support can be added via CFFI without changing the CL code the model trains on
