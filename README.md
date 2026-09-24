# SCALE

**SCALE** (*Shapley-based Counterfactual Attribution for Long-text Editing*) is a method for generating counterfactual IMDb reviews.


## Repository

```
SCALE/
├── config.json                                     # Experiment profiles
├── README.md                                       # Project guide
├── requirements.txt                                # Runtime dependencies
├── scale.py                                        # Generation pipeline
│
├── imdb/                                           # IMDb experiment
│   ├── SCALE_IMDB.ipynb                            # Run and evaluate
│   ├── data/                                       # Input data
│   │   └── imdb.csv                                # IMDb reviews
│   └── outputs/                                    # Generated outputs
│       ├── results.csv                             # Counterfactual reviews
│       └── results_text_quality_mistral_0.2.csv    # CEval text quality scores
│
├── long_imdb/                                      # Long IMDb experiment
│   ├── SCALE_LONG_IMDB.ipynb                       # Run and evaluate
│   ├── evaluate.py                                 # Compare methods
│   ├── data/                                       # Input data
│   │   └── imdb_long.csv                           # Long-review benchmark
│   └── outputs/                                    # Generated outputs
│       ├── results.csv                             # Counterfactual reviews
│       └── evaluation/                             # Evaluation outputs
│           ├── comparison.csv                      # Aggregate metrics
│           ├── records.csv                         # Review-level metrics
│           └── summary.json                        # Evaluation summary
│
└── stanford_imdb/                                  # Stanford IMDb experiment
    ├── SCALE_STANFORD_IMDB.ipynb                   # Run and evaluate
    ├── prepare.py                                  # Build fixed sample
    ├── evaluate.py                                 # Evaluate context
    ├── data/                                       # Input data and Data preparation
    │   ├── data đâu?                               # Cần tạo data cho repo
    │   ├── prepare.ipynb                           # Download and prepare
    │   └── stanford_imdb.csv                       # Input samples
    └── outputs/                                    # Generated outputs
        ├── results.csv                             # Counterfactual reviews
        └── evaluation/                             # Pending evaluation
            ├── long_eval_records.csv               # Pending review metrics
            └── long_eval_summary.json              # Pending evaluation summary
```

## Run

The notebooks are the recommended entry points for running this project in Google Colab. For reproducibility, store the repository at `/content/drive/MyDrive/SCALE` in Google Drive and select a GPU runtime.

### Run on IMDb

Use the notebook `imdb/SCALE_IMDB.ipynb` to run SCALE on the IMDb dataset and then evaluate with CEval [[1]](#ref-ceval).

### Run on Long IMDb

Use the notebook `long_imdb/SCALE_LONG_IMDB.ipynb` to run SCALE on the Long IMDb dataset.

The input dataset `long_imdb/data/imdb_long.csv` consists of reviews exceeding 512 BERT tokens from the IMDb experiment released by iFlip [[2]](#ref-iflip) (upstream commit `7139548`), including 50 reviews contain 513 – 1024 tokens and 14 reviews contain 1025 – 2048 tokens (maximum length of 1397 tokens). The dataset also includes the released outputs of the iFlip-NL, FIZLE, and Causal What-Ifs methods.

### Run on Stanford IMDb

Use the notebook `stanford_imdb/SCALE_STANFORD_IMDB.ipynb` to run SCALE on the Stanford IMDb dataset.

The input dataset `stanford_imdb/data/stanford_imdb.csv` is prepared from 50,000 labeled Stanford IMDb reviews [[3]](#ref-imdb), and only reviews longer than 512 tokens are retained using the notebook `stanford_imdb/data/prepare.ipynb`. A fixed sample of 523 reviews is used for the experiments:
* 256 reviews with lengths between 513 and 1,024 tokens, balanced across labels;
* 256 reviews with lengths between 1,025 and 2,048 tokens, also balanced across labels; and
* all 11 reviews longer than 2,048 tokens.

## References

<a id="ref-ceval"></a>
[1] Van Bach Nguyen, Christin Seifert, and Jörg Schlötterer. 2024. [CEval: A Benchmark for Evaluating Counterfactual Text Generation](https://aclanthology.org/2024.inlg-main.6/). In *Proceedings of the 17th International Natural Language Generation Conference*, pages 55–69. Association for Computational Linguistics. [Code and datasets](https://github.com/aix-group/CEval-Counterfactual-Generation-Benchmark).

<a id="ref-iflip"></a>
[2] Yilong Wang, Qianli Wang, and Nils Feldhus. 2026. [iFlip: Iterative Feedback-driven Counterfactual Example Refinement](https://arxiv.org/abs/2601.01446). *arXiv preprint arXiv:2601.01446*. [Code and released outputs](https://github.com/YilongWangBerlin/iFlip).

<a id="ref-imdb"></a>
[3] Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. 2011. [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies*, pages 142–150. Association for Computational Linguistics. [Stanford IMDb dataset](https://ai.stanford.edu/~amaas/data/sentiment/).

---

*Thank you for reading this repository!*
