# Course Addenda

Addenda to the [MicroGPT: A First-Principles Course](https://iamkhalid2.github.io/microgpt-course/).

## 1. The loss function is used before it is defined

Module 2, Lesson 0 ("Why We Need Derivatives") motivates derivatives by
asking: if we nudge a parameter, does the loss go up or down? The lesson
uses loss as a black box — "a single number measuring prediction error" —
and at the bottom (line 129) even writes:

```python
loss = log(softmax(linear(relu(linear(embed(token))))))
```

But what loss actually *computes* is not explained until Module 4, Lesson 1
("The Loss Function"), where it is defined as cross-entropy:

$$\text{loss} = -\log(P(\text{correct token}))$$

This is the negative log of the probability the model assigned to the
correct answer. The concept is straightforward and has no dependency on
derivatives, autograd, or the model architecture. It could be understood
immediately after Module 1 (tokenization), since it only requires knowing
that the model outputs a probability for each token and that one of them is
the correct answer.

The reason for the deferral is that the course follows the source code of
`microgpt.py` top-to-bottom: the `Value` class appears on lines 29-72,
while the loss computation appears on lines 166-171. This is a structural
choice, not a conceptual dependency.

## 2. The chain rule should be stated generally before being demonstrated

Module 2, Lesson 1 ("The Chain Rule") introduces function composition with
specific functions:

$$g(x) = 2x + 1, \quad f(z) = z^2, \quad h(x) = f(g(x)) = (2x + 1)^2$$

It then states the chain rule as:

$$\frac{dh}{dx} = \frac{df}{dg} \times \frac{dg}{dx}$$

The problem is that this defines a general rule — the chain rule applies to
*any* differentiable $f$ and $g$ — but presents it after binding $f$ and
$g$ to specific functions, making it easy to read the formula as a statement
about those particular functions rather than a universal law.

The chain rule is properly stated as follows. Given two differentiable
functions $f$ and $g$, define their composition as $h(x) = f(g(x))$. The
chain rule says:

$$h'(x) = f'(g(x)) \cdot g'(x)$$

Or equivalently in Leibniz notation, letting $u = g(x)$:

$$\frac{dh}{dx} = \frac{df}{du} \cdot \frac{du}{dx}$$

This says: the rate of change of the composition equals the rate of change
of the outer function (evaluated at the inner result) times the rate of
change of the inner function.

**Example.** Let $g(x) = 2x + 1$ and $f(u) = u^2$, so $h(x) = f(g(x)) =
(2x + 1)^2$. Applying the chain rule:

- $g'(x) = 2$
- $f'(u) = 2u$, so $f'(g(x)) = 2(2x + 1)$
- $h'(x) = f'(g(x)) \cdot g'(x) = 2(2x + 1) \cdot 2 = 4(2x + 1)$

At $x = 3$: $h'(3) = 4(7) = 28$, which can be verified numerically:
$h(3) = 49$, $h(3.001) = 49.028004$, and $\frac{0.028004}{0.001} = 28.004
\approx 28$.
