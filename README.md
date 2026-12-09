# PSCGL: Efficient and Robust Continual Graph Learning for Graph Classification in Biology

PSCGL is a replay method for class-incremental graph classification. As each task introduces new classes, the model trains on graphs from those classes together with a small buffer of graphs from earlier tasks. This repository contains our implementation and the experiments on ENZYMES and Aromaticity.

> Ding Zhang, Jane Downer, Can Chen, and Ren Wang. *Efficient and Robust Continual Graph Learning for Graph Classification in Biology.* IEEE Transactions on Signal and Information Processing over Networks, vol. 11, pp. 952–964, 2025. [DOI](https://doi.org/10.1109/TSIPN.2025.3592321)

![PSCGL overview: perturbed sampling, motif-based sparsification, and consistency training across tasks](assets/pscgl_overview.png)

## Method

1. **Perturbed sampling.** At the end of each task, we generate $s = 10$ perturbed copies of each training graph and average the model confidence across the copies. Within each new class, we rank the graphs by their mean confidence and select $b$ graphs at evenly spaced positions in the ranking. See `sample_buffer` in [pscgl/pscgl.py](pscgl/pscgl.py).
2. **Motif-based sparsification.** At the start of the next task, we sparsify the graphs just added to the buffer. For each graph, we rank nodes by the number of triangles they belong to and keep the top $1-r$ fraction. See `sparsify` in [pscgl/pscgl.py](pscgl/pscgl.py).
3. **Consistency training.** During training, we encourage each graph and its perturbed copy to have similar embeddings. We add the mean squared error between their normalized embeddings to the training loss, with weight $\alpha$. See `Replay.loss` in [pscgl/methods.py](pscgl/methods.py).

We perturb node features according to the dataset. For ENZYMES, we add Gaussian noise with standard deviation $\sigma$ to nonzero feature values. For Aromaticity, we flip each binary feature with probability $p$.

## Installation

The following commands install PyTorch and DGL for CUDA 12.4.

```bash
conda create -n pscgl python=3.11
conda activate pscgl
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
pip install -r requirements.txt
```

For a CPU installation, use `https://download.pytorch.org/whl/cpu` as the PyTorch index and `https://data.dgl.ai/wheels/torch-2.4/repo.html` as the DGL wheel URL.

## Data and task splits

Both datasets are loaded from `data/`.

| Dataset | Graphs | Node features | Classification task |
|---|---:|---|---|
| ENZYMES | 600 protein graphs | 18 continuous features | Predict one of six enzyme classes |
| Aromaticity | 3,949 molecular graphs from PubChem BioAssay | 74 binary atom features | Predict the number of aromatic atoms in a molecule |

For Aromaticity, we use `CanonicalAtomFeaturizer` from DGL-LifeSci and add a self-loop to every node. The processed graphs are stored in `data/pubchem_aromaticity_dglgraph.bin`. If the file is missing, DGL-LifeSci downloads the SMILES strings and rebuilds it. The resulting atom features can vary with the RDKit version.

Our baselines, GCN backbone, and class-incremental task protocol follow X. Zhang, D. Song, and D. Tao, “CGLB: Benchmark Tasks for Continual Graph Learning,” NeurIPS 2022 Datasets and Benchmarks, vol. 35, pp. 13006–13021. [CGLB repository](https://github.com/QueuQ/CGLB)

We exclude classes with fewer than four graphs and pair consecutive remaining classes to form each task. ENZYMES gives three tasks. In Aromaticity, labels 1, 2, and 3 have no graphs, and label 39 has one. Of the 37 remaining classes, 36 form 18 two-class tasks. We use 80% of the graphs for training, 10% for validation, and 10% for testing.

## Usage

Train PSCGL on ENZYMES with the default configuration:

```bash
python run.py configs/enzymes.yaml --method pscgl
```

Train on Aromaticity with a buffer budget of 20 graphs per class and a node removal fraction of 0.3:

```bash
python run.py configs/aromaticity.yaml --method pscgl --set r=0.3 budget=20
```

Use `--method` to select `finetune`, `joint`, `ewc`, `mas`, `gem`, `lwf`, `twp`, `random`, `mc`, or `pscgl`. The `random`, `mc`, and `pscgl` methods share the replay implementation and use different sampling rules to fill the buffer. PSCGL also uses the consistency loss described above. Set `--set alpha=0` to disable it. The `--set` option accepts keys from the configuration file and reports an error for unknown keys.

## Evaluation

Each seed appends one record to `results/runs.jsonl`. We report four metrics on the validation and test splits after the final task.

| Metric | Definition |
|---|---|
| AP | Balanced accuracy averaged over all tasks. |
| AF | For each earlier task, final accuracy minus accuracy immediately after learning that task, averaged over earlier tasks. A negative value indicates forgetting. |
| AF1 | Weighted F1 computed for each task and averaged over all tasks. |
| AUC | Macro-averaged one-vs-rest area under the ROC curve across all learned classes. |

Each record also includes the accuracy matrix, the training time for the final task, and the buffer size in MB before and after sparsification.

## Running the full experiments

Tables III, IV, VI, and VII cover 77 settings. To run all settings with five seeds each (385 runs) and summarize the results, use:

```bash
JOBS=13 bash reproduce.sh
python summarize.py results/runs/*.jsonl > results/comparison.md
```

`summarize.py` reports the mean and standard deviation across seeds for each setting. The values in Tables III, IV, VI, and VII are available in [results/paper.csv](results/paper.csv).

## Repository layout

| Path | Contents |
|---|---|
| [pscgl/data.py](pscgl/data.py) | Dataset loading, task splits, and data loaders |
| [pscgl/model.py](pscgl/model.py) | GCN backbone |
| [pscgl/pscgl.py](pscgl/pscgl.py) | Feature perturbation, buffer sampling, and motif-based sparsification |
| [pscgl/methods.py](pscgl/methods.py) | PSCGL and baselines, including Finetune, Joint, EWC, MAS, GEM, LwF, TWP, and replay with Random or MC sampling |
| [pscgl/train.py](pscgl/train.py) | Training loop and evaluation metrics |
| [configs/](configs/) | Dataset configurations and hyperparameters |
| [run.py](run.py) | Train one method across seeds |
| [reproduce.sh](reproduce.sh) | Run the full set of experiments |
| [summarize.py](summarize.py) | Summarize results across seeds |
| [results/paper.csv](results/paper.csv) | Results for Tables III, IV, VI, and VII |

## Citation

```bibtex
@article{zhang2025efficient,
  title     = {Efficient and Robust Continual Graph Learning for Graph Classification in Biology},
  author    = {Zhang, Ding and Downer, Jane and Chen, Can and Wang, Ren},
  journal   = {IEEE Transactions on Signal and Information Processing over Networks},
  volume    = {11},
  pages     = {952--964},
  year      = {2025},
  publisher = {IEEE},
  doi       = {10.1109/TSIPN.2025.3592321}
}
```