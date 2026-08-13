# Depression Severity Assessment with RAG and Evidence-Chain Reasoning

Official implementation accompanying the research project:

**Integrating Evidence-Chain Reasoning with Retrieval-Augmented Generation for Enhanced Depression Severity Assessment**

## Overview

This repository studies four-level depression-severity assessment from social-media text by integrating large language models (LLMs), PHQ-9 symptom knowledge, annotated depression cases, retrieval-augmented generation (RAG), and structured evidence-chain reasoning.

Instead of returning only a severity label, the proposed framework generates a traceable assessment path:

> **Original text -> Key evidence -> Psychological symptoms -> PHQ-9 items -> Depression severity**

The system is intended for academic research and auxiliary depression-risk screening. It is not a clinical diagnostic system.

## Research Questions

- **RQ1:** Does retrieval augmentation consistently improve depression-severity assessment across different LLM architectures?
- **RQ2:** Under the current knowledge-base conditions, does graph-plus-vector retrieval provide an advantage over conventional vector-based RAG?
- **RQ3:** Does explicit evidence-chain reasoning improve both classification performance and output traceability compared with direct prediction and general Chain-of-Thought reasoning?

## Method

The framework contains four main components:

1. **Input and preprocessing:** social-media posts or self-reports are cleaned, denoised, and anonymized.
2. **Knowledge-enhanced retrieval:** PHQ-9 symptom knowledge and annotated depression cases are indexed for conventional vector retrieval and graph-enhanced retrieval.
3. **Evidence-chain reasoning:** the model extracts textual evidence, recognizes psychological symptoms, aligns them with PHQ-9 items, and infers depression severity.
4. **Structured output:** the model returns a four-level severity assessment together with supporting evidence and an explainable report.

## Experimental Design

The repository supports the following comparisons:

- Direct LLM prompting without external retrieval;
- conventional vector-based RAG;
- graph-enhanced MiniRAG;
- direct reasoning, general Chain-of-Thought, and Evidence Chain;
- knowledge bases containing 100, 200, 300, 400, and 500 cases;
- closed API-access models and locally deployed open-source models.

Classification performance is evaluated using Accuracy and weighted F1. Evidence-chain quality is evaluated using traceability, component-level correctness, and expert assessment.

## Repository Contents

The repository contains code and data-processing artifacts for:

- depression-dataset preprocessing and train/validation/test splitting;
- PHQ-9 knowledge and annotated-case construction;
- conventional RAG and graph-enhanced MiniRAG indexing;
- LLM-based depression-severity assessment;
- evidence-chain prompting and structured-output generation;
- baseline comparison, ablation analysis, and result visualization.

The `minirag/` directory contains the adapted graph-indexing and retrieval implementation. Other experiment folders contain the task-specific data preparation, prompting, evaluation, and visualization code used in this study.

## Installation

```bash
git clone https://github.com/kangyisheng123456/depression-severity-rag-evidence-chain.git
cd depression-severity-rag-evidence-chain
pip install -r requirements.txt
```

Some scripts use external LLM APIs or local open-source models. Configure the required API keys and model paths locally before running an experiment. Never commit real API keys, private credentials, or identifiable mental-health data.

Because the repository contains multiple experimental configurations, please select the script corresponding to the desired retrieval method, model, and knowledge-base size. More detailed reproducibility instructions will be added together with the final paper release.

## Main Findings

- Retrieval augmentation is model-dependent and does not improve every LLM consistently.
- Conventional vector RAG is more stable than the current graph-enhanced MiniRAG configuration under the evaluated knowledge-base conditions.
- Increasing knowledge-base coverage generally improves performance, although the gain is not strictly monotonic.
- Evidence-chain reasoning improves classification performance and makes the assessment process more traceable than direct prediction or general Chain-of-Thought reasoning.

These findings apply to the reported experimental setting and should not be interpreted as clinical claims.

## Authors

- **Fan Wang** — School of Information Management, Wuhan University, Wuhan, China 430072

  Email: 2021101040028@whu.edu.cn
- **Qin Yu** — School of Power and Mechanical Engineering, Wuhan University, Wuhan, China 430072

  Email: odradeatreide@qq.com
- **Heng Zhang** — School of Information Management, Central China Normal University, Wuhan, China 430079

  Email: zh_heng@ccnu.edu.cn

## Acknowledgements and Upstream Code

This project partially reuses and adapts graph-indexing and retrieval components from [MiniRAG](https://github.com/HKUDS/MiniRAG). We thank Tianyu Fan, Jingyuan Wang, Xubin Ren, Chao Huang, and the MiniRAG contributors for making their work publicly available.

The depression-domain knowledge-base construction, PHQ-9 symptom alignment, task-specific prompts, evidence-chain reasoning workflow, depression-severity experiments, and analysis in this repository were developed for the present study.

The reused MiniRAG components retain their original copyright and license notices. See [`LICENSES/MiniRAG-MIT.txt`](LICENSES/MiniRAG-MIT.txt). MiniRAG also acknowledges upstream work including [nano-graphrag](https://github.com/gusye1234/nano-graphrag) and [LightRAG](https://github.com/HKUDS/LightRAG).

If you use the MiniRAG-derived components, please cite the original work:

```bibtex
@article{fan2025minirag,
  title   = {MiniRAG: Towards Extremely Simple Retrieval-Augmented Generation},
  author  = {Fan, Tianyu and Wang, Jingyuan and Ren, Xubin and Huang, Chao},
  journal = {arXiv preprint arXiv:2501.06713},
  year    = {2025}
}
```

## Citation

If this repository supports your research, please cite the corresponding paper. The complete BibTeX entry will be added after publication.

## License

Original code and modifications developed for this research project are released under the MIT License; see [`LICENSE`](LICENSE). Reused or adapted third-party components remain subject to their original licenses in [`LICENSES/`](LICENSES/).

## Ethical and Clinical Disclaimer

This repository is provided solely for research and educational use. Its outputs are auxiliary screening evidence and cannot replace professional psychological assessment or clinical diagnosis. Predictions may be incomplete, biased, or incorrect. Potential self-harm or suicide-risk signals must be reviewed by qualified professionals and handled according to applicable emergency and clinical protocols.
