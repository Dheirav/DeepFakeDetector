# DeepFakeDetector documentation

Start from the [project README](../README.md) for the account, and from
[`HANDOVER.md`](HANDOVER.md) for the live state. The README may lag by a run or
two; the handover should not. Anything dated 2026-09-08 or earlier that quotes an
accuracy above 80 percent is describing the original, confounded models, so do not
quote it.

## Live

- [../NEXT.md](../NEXT.md): the queue of what to do next, with commands and the rule for judging the pair experiment
- [HANDOVER.md](HANDOVER.md): what is true now, what is open, what is closed, what will bite you, and the pair experiment
- [BENCHMARK_COMPARISON.md](BENCHMARK_COMPARISON.md): the current model against the OpenSDI paper
- [DATASETS_2026.md](DATASETS_2026.md): dataset survey and the confound measurements

## The audit and the rebuild

- [REVIEW_2026-09-08.md](REVIEW_2026-09-08.md): the audit that found the model was reading the dataset, not the image
- [DATASET_BUILDER_AUDIT.md](DATASET_BUILDER_AUDIT.md): the same audit for the dataset builder
- [SALVAGE_PLAN.md](SALVAGE_PLAN.md): the plan that followed, and its outcome
- [BENCHMARK_LIVENESS_2026-09-08.md](BENCHMARK_LIVENESS_2026-09-08.md): which public benchmarks are still live

## Literature notes (2026-09-08)

- [LITERATURE_3CLASS_FORMULATION.md](LITERATURE_3CLASS_FORMULATION.md)
- [LIT_SHORTCUT_BIAS.md](LIT_SHORTCUT_BIAS.md)
- [GENERALISATION_LITERATURE.md](GENERALISATION_LITERATURE.md): its framing describes the original 89 percent model

## The original system (kept for reference)

- [LEGACY_PIPELINE.md](LEGACY_PIPELINE.md): the original system's manual
- [DATASET.md](DATASET.md), [QUICKSTART.md](QUICKSTART.md), [SETUP_INSTRUCTIONS.md](SETUP_INSTRUCTIONS.md): the 20 source corpus and how it was built
- [BACKBONE_COMPATIBILITY.md](BACKBONE_COMPATIBILITY.md), [GRADCAM_COMPARISON.md](GRADCAM_COMPARISON.md): the legacy ConvNeXt and ResNet tooling

## Withdrawn or stale

- [EXTERNAL_BENCHMARK.md](EXTERNAL_BENCHMARK.md): the FaceForensics++ plan; its numbers are withdrawn (see its banner)
- [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md): a March 2026 plan for the confounded model
- [CLEANUP_GUIDE.md](CLEANUP_GUIDE.md): predates the rebuild; do not run its commands
