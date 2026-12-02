# Unsupervised Manifold Steering: first steps

Supervisor meeting · 2026-11-25 · Dominik Rittner

Discussion: `discussions/2026-11-25/D013_preparing-presentation.md` (linked to D011)

---

## 1. The starting paper

**Wurgaft, Rager, Kowal et al. (2026): "Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior"** (arXiv 2605.05115; Stanford, Goodfire and others)

- **Steering** = changing a model's internal activations to change its answer.
- Usual way: add a **straight-line** vector ("linear steering").
- **Problem:** some concepts are not straight. In Llama 3.1 8B the 7 weekdays lie on a **circle** (a "manifold").
  - A straight line from Monday to Thursday cuts through the middle of the circle.
  - The output then "teleports" between days that are not neighbours, and becomes unnatural.
- **Their idea:** steer **along the curve** instead (Monday → Tuesday → Wednesday → Thursday).

- "Naturalness" score E_BC: how far the outputs drift from what the model normally answers. **Lower is better.**

- The shape of the activations matches the shape of the model's outputs: distances along the curves correlate (e.g. r = 0.99 for weekdays).

---

## 2. How the paper finds the curve, and where it needs labels

1. The paper first runs many prompts through the model and records the activations for each one.
2. It then **sorts the prompts by their correct answer**, so that all prompts whose answer is "Friday" end up in one group, all "Saturday" prompts in another, and so on. ← **labels**
3. Averaging each group gives one point per day, called a "centroid".
4. A smooth curve (a spline) is then drawn through these centroids, connecting them in their **known order**: Monday → Tuesday → Wednesday → … ← **labels**
5. Finally, the model is steered along this curve, and the naturalness score shows how natural its answers stay.

The method therefore only works if we **already know the right answer for every prompt and the order of the values**.

---

## 3. Where the thesis enters: the paper's future work


- They fit the curve because "we have ground-truth knowledge about how different states of the concept relate to each other".
- **"An unsupervised protocol would however significantly broaden the applicability of our methods."**

> Can we find these concept curves **without labels**, check that they are real, and steer along them as well as with labels?



---

## 4. The code: causalab

- A Python framework for interpretability experiments on language models. It is built to be driven by a coding agent: you describe what you want, and skills like `/run-experiment` do the rest.
- **What's inside:**
  - `tasks/`: the task definitions, e.g. `natural_domains_arithmetic` (weekdays, months, letters, ages);
  - `analyses/`: the steps of the paper (see below);
  - `methods/`: building blocks (PCA, spline fit, steering, pullback, …);
  - `configs/runners/`: ready-made full runs, e.g. `weekdays_8b_pipeline`.
- **The pipeline of the paper, as runnable steps:**
  `baseline` (is the model right?) → `subspace` (PCA, 64 dims) → `activation_manifold` (labelled curve through the centroids) → `output_manifold` (the same for the outputs) → `path_steering` (steer + naturalness score) → `pullback`

---

## 5. Step 1 done: the paper's results are reproduced


| Task | Naturalness, along the curve: mine / paper | Straight line: mine / paper |
|---|---|---|
| Weekdays | 0.32 / 0.34 | 0.92 / 0.93 |
| Months | 0.37 / 0.36 | 1.08 / 1.09 |
| Letters | 2.35 / 2.42 | 6.94 / 6.95 |
| Ages | 5.22 / 5.21 | 13.44 / 13.49 |



---

## 6. The idea: replace (every) label step with a label-free one

| Step | Paper (with labels) | Label-free idea | Status |
|----------|------------|--------------------|-------|
| **Which prompts** | Given by the task | Same prompts for now; later general text | Not started |
| **Which points belong together** | Given (all weekday prompts) | Group them automatically: clustering, or grouping of SAE features (Bhalla et al.) | Started |
| **Is there a curve / loop?** | Assumed | Measure it: topology ("is there a hole?") | Started |
| **Position on the curve** | The labels themselves (Mon = 1, Tue = 2, …) | Read it from the data's shape (e.g. Isomap) | Started |
| **Curve fit** | Spline through labelled centroids | Fit through the unlabelled points along the found position | Not started |
| **Naming** ("which point is Monday?") | Labels | Ask the model: decode the point through its output | Not started |
| **Steering + naturalness** | causalab | Unchanged, if the label-free curve has the same form | Not started |

**For our unsupervised method: labels are used only to *score* the result, never to *find* it.**

---

## 7. The synthetic zoo

**The zoo** comes from a second paper, Bhalla, Fel et al. (2026), "Do Sparse Autoencoders Capture Concept Manifolds?" (arXiv 2604.28119, Sec. 4.2 + App. E):

- **8 shape types × 6 variants = 48 shapes**:
  - with a loop: circle, torus, Möbius strip;
  - without a loop: sphere, flat disk, helix, Swiss roll, line segment.
- Each shape is placed in its own random directions of a high-dimensional space.
- Each data point is a **sum of a few shapes at once** (superposition), like several concepts active in one activation.
- The paper uses the zoo to test its own method (do SAEs find the shapes?).
- We can use this dataset to test our own unsupervised method.
- First tests have already been run, but further investigation is needed.

---

## 8. Why more wordings were added

The paper uses **one** wording per task: *"Q: What day is {n} days after {X}?"*. I added three more:

| # | Wording |
|---|---|
| 0 | What day is {n} days after {X}? (the paper's) |
| 1 | What day comes {n} days after {X}? |
| 2 | If today is {X}, what day will it be in {n} days? |
| 3 | Starting from {X}, count {n} days forward. Which day is it? |

**Why they are needed:**

1. **More data points, and no dependence on one hand-picked template.** Choosing the exact wording is itself a hidden decision by a human.
2. **A controlled test of the grouping step.** It lets us check whether a label-free method can separate *wording* from *concept*.
3. **Robustness of the paper's finding.** Is the weekday circle a property of the concept, or of one prompt template?

---

## 9. What the wordings showed

1. **Wording changes the geometry a lot.** All wordings mixed together form separate clusters, one per wording, and the circle disappears.
2. **The wordings can be separated without labels.** Simple clustering on an early layer (8 or 12) separates the 4 wordings perfectly.
3. **Label-free, a clean circle appears for wordings 0 and 1 only.**

How often the model answers correctly, per wording:

| Wording | Weekdays correct (chance 0.14) | Months correct (chance 0.08) |
|---|---|---|
| 0 | 0.69 | 0.89 |
| 1 | 0.63 | 0.76 |
| 2 | 0.40 | 0.56 |
| 3 | 0.13 (= guessing) | 0.16 |

The results on wordings are **first observations, not settled findings**:

- **Why does the label-free method miss the circle in wording 2?**
- **Does the labelled pipeline itself work on wordings 1–3?**


---

## 10. Looking further: from weekdays to general geometry (first look)

**So far:** one concept at a time, a prompt set chosen by hand, and one shape we already expect (a circle). The question is whether the same idea scales to **unknown shapes in general data**.

**Additional ideas from the paper's future work ("Fitting the geometry"):** it lists the manifold-learning literature and adds: *"beyond just fitting the manifold, what we seek is an operator that allows us to navigate the manifold."* The cited methods form a ladder:

1. **Coordinates for any curved shape:** kernel PCA (Schölkopf et al., 1997), LLE (Roweis & Saul, 2000), manifold charting (Brand, 2002). They turn a curved cloud into a few coordinates, without labels. Isomap, which I already use, belongs to this family.
2. **Diffusion maps** (Coifman & Lafon, 2006): coordinates from a random walk between neighbouring points. A natural next candidate for the coordinate step.
3. **Diffusion geometry** (Jones, 2024; Jones & Lanners, 2026): builds on the same random walk, but computes **geometry**, not only coordinates: directions (vector fields), distances along the shape, curvature, holes and circular coordinates. This is closest to the "navigation operator" the paper asks for: steering would mean following a direction **on** the found shape.
4. **Meilă & Zhang (2023):** a survey of manifold learning, with practical advice on choosing methods and parameters.


---
