# Different-family candidate preflight — 2026-10-12

This is documentation research for a possible second final submission, not an executed model comparison. The existing best remains Public0.96013. No packages, weights, accounts or predictions were created by this preflight.

## TabPFN

The current [official README](https://github.com/PriorLabs/TabPFN) defaults to3.5, recommends GPU, describes a5000-row CPU limit and offers an explicit3.5-Fast version. First use requires a PriorLabs login/license acceptance and downloads weights. Offline execution therefore needs separately provisioned weights and a pinned version/hash. A full-context A100 result from a competition discussion does not predict T4 nested cost; use a fixed smaller context and resource-only pilot before a full evaluation.

The [3.5 weight license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) explicitly includes data-science competitions in its non-commercial-purpose definition, subject to its terms, and also includes a professional-status condition. This check does not establish the user's eligibility or accepted access. No license was accepted or token obtained. The source-code license is separate from the weight license.

## TabM

The [official TabM repository](https://github.com/yandex-research/tabm) provides an Apache2.0 PyTorch package with parameter-sharing MLP ensembles and numerical embeddings. It offers a candidate from another family without the TabPFN weight-access step. GPU runtime, dependencies, preprocessing and performance on this competition remain unmeasured.

## Evaluation boundary

Choose one finite model/configuration before fitting; fit preprocessing and any label-derived features within each current fit. Match audited inner/outer partitions, freeze inner blend weights and stopping rules, and evaluate both standalone and ensemble contribution. A pilot checks support, memory and runtime only. Public OOF libraries cannot replace fit-safe inner predictions. Near final selection, compare validated performance and prediction differences; neither family difference nor test correlation alone establishes a useful second submission.
