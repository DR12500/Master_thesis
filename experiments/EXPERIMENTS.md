# Experiment overview

All experiments of the thesis, one sentence each. Details, numbers and caveats are in the README of each folder; how to re-run them is in [REPRODUCE.md](REPRODUCE.md).

**The main findings with charts:** [FINDINGS_IN_PICTURES.md](FINDINGS_IN_PICTURES.md)

*Last update: 2026-12-29 (54 experiments).*

**Importance for the thesis** (a current judgement, can change)
- 🔴 **Core:** a main result, or the baseline everything is compared with. Belongs in the main text.
- 🟡 **Supporting:** explains, checks or limits a core result. Short mention or appendix.
- ⚪ **Side:** first try, replaced by a later experiment, or a dead end. At most one sentence.

**Status:** ✅ finished · 🔍 finished, not reviewed yet · ⏳ running or waiting. The folders of 🔍 and ⏳ experiments and the file with the charts are published after their check, so these links do not work on GitHub yet.

**Words used:** *curve* = steering along the curve through the concept · *line* = steering straight from start to target · *energy* = how far the model's outputs are from its natural ones (lower = better) · *wording 0* = the paper's prompt, *wordings 1 to 3* = other phrasings. Unless stated otherwise: Llama 3.1 8B, layer 28.

## Core experiments at a glance
| Topic | Experiments |
|---|---|
| Baseline: the paper's result reproduced | E11, E19, E26 |
| A test for real loops | E21 |
| Does it hold for other wordings? | E23, E25 |
| Does it depend on the layer? | E27, E41 |
| What do the scores measure? | E34 |
| Steering without the correct answers | E36, E40, E43, E46 |

## 1. Finding and testing the circle without labels (E01–E22)
| Exp. | In one sentence | Importance | Status |
|---|---|---|---|
| [E01](2026-11-20_E01_unlabeled-weekdays-loop/) | First try on 49 prompts: the weekday circle can be found without labels. | ⚪ | ✅ |
| [E02](2026-11-20_E02_unlabeled-loops/) | With four wordings mixed, the months circle gets lost. | ⚪ | ✅ |
| [E03](2026-11-21_E03_template-centered-loops/) | Looking at each wording separately brings the circle back, but only for wordings 0 and 1. | 🟡 | ✅ |
| [E04](2026-11-21_E04_stronger-loop-null/) | A stricter random comparison still finds "loops" in an untrained model, so it is not a good loop test. | ⚪ | ✅ |
| [E05](2026-11-21_E05_months-layers/) | The months circle appears late, between layers 20 and 24 of 32. | 🟡 | ✅ |
| [E06](2026-11-21_E06_label-free-phrasing-removal/) | Separating the wordings without labels at a late layer works for months, but not for weekdays (solved in E10). | ⚪ | ✅ |
| [E07](2026-11-21_E07_loop-dominance-circular-coords/) | Tries two other loop measures: how well a circle fits (circle R²) looks useful, the dominance of one loop does not. | ⚪ | ✅ |
| [E08](2026-11-21_E08_circle-r2-vs-random-model/) | Comparing the circle fit with untrained models works as a loop test, as long as the prompts stay within one cycle. | 🟡 | ✅ |
| [E09](2026-11-21_E09_weekdays-layers/) | The weekday circle also appears late (layers 24 to 26); later experiments reuse this data. | 🟡 | ✅ |
| [E10](2026-11-21_E10_early-layer-phrasing-groups/) | The four wordings can be separated perfectly without labels at an early layer. | 🟡 | ✅ |
| [E11](2026-11-21_E11_months-supervised-reproduction/) | Reproduces the paper's months result: the curve beats the line, with the paper's numbers. | 🔴 | ✅ |
| [E12](2026-11-21_E12_more-random-seeds/) | Repeats the loop test with 20 instead of 5 untrained models: the circles of wordings 0 and 1 still pass. | ⚪ | ✅ |
| [E13](2026-11-21_E13_label-free-layer-choice/) | Two rules for choosing the layer without labels both fail. | 🟡 | ✅ |
| [E14](2026-11-21_E14_synthetic-manifold-zoo/) | On our own artificial shapes, the loop test also reports loops where there are none. | ⚪ | ✅ |
| [E15](2026-11-21_E15_start-value-circle/) | The loop in the middle layers orders neither the start day nor the answer; what it encodes is open. | ⚪ | ✅ |
| [E16](2026-11-21_E16_paper-manifold-zoo/) | The same check with the artificial shapes of Bhalla et al. confirms that the circle fit alone is not specific. | 🟡 | ✅ |
| [E17](2026-11-21_E17_months-pullback/) | Reproduces the paper's pullback result for months (the best path inside the model also follows the circle). | 🟡 | ✅ |
| [E18](2026-11-21_E18_topological-loop-check/) | Adding a check for a real hole removes most false loops on the artificial shapes. | 🟡 | ✅ |
| [E19](2026-11-21_E19_letters-ages-reproduction/) | Reproduces the paper's results for letters and ages. | 🔴 | ✅ |
| [E20](2026-11-23_E20_two-null-loop-test/) | First version of the combined loop test ("learned" and "real hole"), replaced by E21. | ⚪ | ✅ |
| [E21](2026-11-23_E21_corrected-loop-test/) | Final loop test with 160 untrained models: the three strongest circles pass, also after correcting for multiple tests. | 🔴 | ✅ |
| [E22](2026-11-24_E22_labelled-circle-per-phrasing/) | With labels, wording 2 shows a weak answer circle that the label-free method misses. | 🟡 | ✅ |

## 2. The supervised pipeline: wordings, layers, scores (E23–E35, E41, E45)
| Exp. | In one sentence | Importance | Status |
|---|---|---|---|
| [E23](2026-12-02_E23_supervised-pipeline-wording2/) | On wording 2 the paper's result reverses: the line beats the curve. | 🔴 | ✅ |
| [E24](2026-12-03_E24_months-wording2-answer-prefix/) | For months on wording 2, adding "It will be" to the prompt lets the curve win again. | 🟡 | ✅ |
| [E25](2026-12-03_E25_supervised-pipeline-wording1/) | On wording 1 the paper's result holds for weekdays and months. | 🔴 | ✅ |
| [E26](2026-12-09_E26_step-swappable-pipeline/) | Builds the pipeline in which single steps can be swapped, and shows that a wrong order can still get a good energy. | 🔴 | ✅ |
| [E27](2026-12-14_E27_layer-sensitivity/) | The weekday result depends on the layer: it works at 28 and 30, but not at 24 and 26 with the default settings. | 🔴 | ✅ |
| [E28](2026-12-14_E28_isomap-vs-diffusion-maps/) | Isomap and diffusion maps find the order without labels about equally well, and simple PCA is about as good. | 🟡 | ✅ |
| [E29](2026-12-15_E29_why-line-wins-wording2/) | Looks for the reason why the line wins on wording 2: the curve visits the names in the wrong order. | 🟡 | ✅ |
| [E30](2026-12-15_E30_wording2-correct-order/) | With the correct order given, the curve wins on wording 2 (for months only just). | 🟡 | ✅ |
| [E31](2026-12-15_E31_weekdays-wording2-answer-prefix/) | For weekdays on wording 2, adding "It will be" does not help; the line still wins. | 🟡 | ✅ |
| [E32](2026-12-17_E32_layer-scan/) | A scan over all layers shows that the answer sits at the last token from about layer 21 or 22 on. | 🟡 | ✅ |
| [E33](2026-12-17_E33_layers-18-26-steering/) | Layer 26 works when the correct order is given; layer 18 fails. | 🟡 | ✅ |
| [E34](2026-12-17_E34_fixed-ruler/) | The energy only notices a wrong order if its reference (the ruler) has the correct order. | 🔴 | ✅ |
| [E35](2026-12-17_E35_circle-check-per-layer/) | At some layers the days are in the right order, but the pipeline's circle check rejects them because the oval is too flat. | 🟡 | ✅ |
| [E41](2026-12-18_E41_circle-check-limit/) | Loosening only this circle check makes layer 26 work as well as layer 28. | 🔴 | ✅ |
| [E45](2026-12-21_E45_circle-limit-wording2/) | With the circle check loosened, the weekdays on wording 2 are in the right order, but the curve still does not beat the line: the right order alone is not enough here. | 🟡 | ✅ |

## 3. Steering without the correct answers (E36–E40, E42–E44, E46)
| Exp. | In one sentence | Importance | Status |
|---|---|---|---|
| [E36](2026-12-17_E36_group-by-model-answer/) | Grouping by the model's own answers instead of the correct ones still beats the line on wording 0 (weekdays). | 🔴 | ✅ |
| [E37](2026-12-17_E37_curve-without-groups/) | A closed curve drawn through the single points, without any groups, passes the names in the right order on wordings 0 and 1. | 🟡 | ✅ |
| [E38](2026-12-17_E38_steer-along-free-curve/) | First steering along this free curve fails: the right order alone is not enough. | 🟡 | ✅ |
| [E39](2026-12-18_E39_where-the-free-curve-fails/) | Looks for the reason: the curve runs too far inside, or the names sit in the wrong places. | ⚪ | ✅ |
| [E40](2026-12-18_E40_free-curve-names-or-smoothing/) | With less smoothing the free curve beats the line on energy, but only 68 % of the paths start and end at the right month. | 🔴 | ✅ |
| [E42](2026-12-18_E42_free-curve-other-cases/) | On three other cases the free curve has the right order too, but some names share a point; steering was not tested there. | 🟡 | ✅ |
| [E43](2026-12-18_E43_own-groups-wording1/) | Grouping by the model's own answers also beats the line on wording 1, for weekdays and months. | 🔴 | ✅ |
| [E44](2026-12-19_E44_own-answer-ruler/) | The choice of ruler can favour one method, so the energy alone cannot always rank own and correct groups. | 🟡 | ✅ |
| [E46](2026-12-21_E46_own-groups-both-rulers/) | On average, own groups beat the line in the three cases steered on wordings 0 and 1, also with the correct ruler; on weekdays not between neighbouring days. | 🔴 | ✅ |

## 4. After the meeting of 2026-12-23: better reading, other wordings, clustering (E47–E55)
| Exp. | In one sentence | Importance | Status |
|---|---|---|---|
| [E47](2026-12-23_E47_only-the-names/) | Counting only the day or month names (scaled to 100 %) does not help the curve on wording 2; on wordings 0 and 1 the curve still wins. | 🟡 | ✅ |
| [E48](2026-12-23_E48_other-wordings/) | None of seven other wordings makes the model start with the right name for both weekdays and months; the end of the question matters most. On the best one for months the curve wins; on the best one for weekdays the line wins in the same way as on wording 2, although the model is right in 90 %. | 🟡 | ✅ |
| [E49](2026-12-23_E49_clustering/) | k-means with 7 groups does not find the seven days: one day is split into clumps, and the split is at Sunday. For months it comes close (2 of 68 settings pass), and the curve through one of these groupings beats the line. | 🟡 | ✅ |
| [E50](2026-12-23_E50_let-it-write/) | Reading the model right before it writes the name repairs the answers for months on wording 2 (7 → 98 % right), but the order of the circle only partly, so wording 2 is still not ready to steer. | 🟡 | ✅ |
| [E51](2026-12-23_E51_vote-on-new-wordings/) | Naming many small clusters by a majority vote does not correct wrong answers on new wordings; idea dropped. | ⚪ | ✅ |
| [E52](2026-12-28_E52_read-before-the-month/) | Months, read and steered right before the name, on two wordings where the model is right in 98 to 100 %: the curve wins on one (0.30 / 1.44) and loses on the other (4.85 / 1.47), where the order is wrong and some months sit almost on the same spot of the curve. | 🟡 | ✅ |
| [E53](2026-12-29_E53_does-the-curve-leave-the-data/) | In the three months runs where the line wins, the curve swings 13 to 20 circle sizes away from the averages (winning runs: 0.6 to 0.8); for weekdays only on one wording. Likely part of the reason, not shown as the cause. | 🟡 | ✅ |
| [E54](2026-12-29_E54_order-or-spacing/) | Months, wording D: with evenly spaced months the curve is about level with the line on average (4.85 → 1.39, line 1.47); with the right order, too, it clearly wins (0.49). | 🟡 | ✅ |
| [E55](2026-12-29_E55_one-recipe-for-shapes/) | One recipe without correct answers for "loop, line or neither", settings chosen on artificial shapes: right there in about 9 of 10 cases, but it says "neither" for weekdays, months and ages. Reasons found: scattered points (weekdays, partly months) and shapes that bend through many directions (months, ages). | 🟡 | ✅ |

**Before E01:** the paper's weekdays result was reproduced on 2026-11-19 with causalab's own runner (job 127948). It has no folder here; E26 repeats it.
