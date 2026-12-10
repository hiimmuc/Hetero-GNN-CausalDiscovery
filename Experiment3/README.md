# Experiment 3

Voice study for eHMI (external Human-Machine Interface) speech. Listeners rated synthesized eHMI voices and reported the personality they heard, the voice quality and how the voice felt. This repository holds the stimuli, the raw data, the analysis code and a recommender model that uses a discovered causal graph to link listener personality to those perceptions.

## Layout

```text
Experiment3/
├── Experiments/
│   ├── 2025_Nam_eHMI-Voices-Contents/   voice stimuli and design materials
│   └── DATA/                            raw responses and metadata
└── Workspace/
    ├── EDA/                             exploratory analysis of DATA/
    ├── FeatureEngineering/              builds the model's input spreadsheets
    ├── Models/                          recommender and causal discovery
    ├── Archive/                         superseded preprocessing code (untracked)
    └── Docs/                            prompts and notes
```

## Workspace

**`EDA/`** audits the raw data: participants, condition assignment, eHMI metadata, missing values and exclusions.

```bash
cd Experiment3/Workspace/EDA && jupyter notebook eda.ipynb   # figures and tables go to output/
```

**`FeatureEngineering/`** builds `database.xlsx` and `database_similarity.xlsx` for both data subsets (`SET = "35"` or `"25"` in `Models/src/configs/config.py`). It joins each response to its eHMI condition by key `(TestID, Interaction)`, drops raw acoustic columns that nothing reads, and adds the BFI-TIPI similarity features used by causal discovery.

```bash
cd Experiment3/Workspace/FeatureEngineering && python feature_engineering.py   # writes Models/data/35 and Models/data/25
```

Rerun it whenever `Experiments/DATA/` changes, and delete the cached `Models/data/<SET>/processed_*/` folders so the next run rebuilds the tensors.

**`Models/`** holds the code:
- A Graph Heterogeneous Collaborative Filtering (GHCF) recommender predicts rating, perceived personality (BFI), voice quality and subjective feeling over a user-item graph.
- A LiNGAM pipeline learns a causal graph from personality differences through voice quality to the rating. The graph can be embedded in the recommender as a differentiable head.
- Details, commands and the sweep tooling are in `Workspace/Models/src/README.md`.

**`Archive/`** keeps the old preprocessing (`ExpDataAnalyze/`) and audio-feature extraction (`FeatureProcessing/`) for reference. No current code reads it. The `Label-*` columns in `Experiments/DATA/Metadata/eHMI_metadata_*.xlsx` come from the feature extraction, so rerun it only to regenerate those labels.
