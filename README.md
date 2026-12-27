# Spatiotemporally Aligned Deep Operator Networks for Phase-Field Fatigue Crack Evolution

Yan Chen<sup>†,&#42;</sup>, Kai Kang<sup>†</sup>, Zhouzhou Pan, Jing Huang, Penghua Ying and Yilun Liu<sup>&#42;</sup><br>
Laboratory for Multiscale Mechanics and Medical Science, SV LAB, School of Aerospace, Xi'an Jiaotong University, China<br>
<sup>†</sup> Equal contribution · <sup>&#42;</sup> Correspondence to [Yan Chen](mailto:yanchen@xjtu.edu.cn) and [Yilun Liu](mailto:yilunliu@mail.xjtu.edu.cn)

This PyTorch implementation predicts fatigue crack growth under cyclic loading. Given an initial crack field, peak displacement and load ratio, the network predicts the phase field, accumulated fatigue history and cycle count at 16 stages of crack growth.

<img src="https://github.com/YanChen32/Fatigue-DeepOnets/raw/refs/heads/main/figures/architecture.png" alt="Architecture of the fatigue operator">

[Figure 4. Network architecture at full resolution](./figures/architecture.png)

## Quick start

Use Python 3.11. From the repository root, run

```bash
python -m pip install -r requirements.txt
python run.py demo modeI
```

The CPU example fits one simulation for two updates and predicts a second case on a subset of the output grid. It saves the model and predictions in `runs/demo/modeI/`. Replace `modeI` with `modeII` or `branching` for the other geometries.

## Training and prediction

The [training list](data/training.csv) identifies the simulations for the three main models. Each requires a matching pair of NPZ and JSON files in the format shown in [data/modeI](data/modeI/). The full finite element histories are available from the corresponding authors upon reasonable request.

```bash
python run.py train modeI --data datasets/modeI
python run.py predict modeI --input data/modeI/input.npz
```

Training fits five networks sequentially and writes their checkpoints to `runs/modeI/`. The prediction command reads the initial field `alpha0`, coordinates `coords` in mm, peak displacement `Umax` in mm and load ratio `R`. It saves the ensemble fields `alpha` and `abar`, cycle counts, growth stages and coordinates in `runs/modeI/prediction.npz`.

## Results

Mean errors on held-out simulations for the five-network ensembles in the manuscript.

| Problem | FE simulations | Training | Phase field | Fatigue history | Fatigue life |
|:--|--:|--:|--:|--:|--:|
| Mode I | 100 | 36 | 6.7% | 7.2% | 1.6% |
| Mode II | 90 | 36 | 9.0% | 7.6% | 0.4% |
| Branching | 96 | 60 | 13.7% | 10.4% | 2.4% |

[Figure 9](./figures/mode-ii.png) compares the predicted Mode II phase fields with finite element solutions at three stages of crack growth for initial cracks of 0.45 and 0.60 mm.

[Paper citation](CITATION.cff) · [Abaqus user subroutines](https://github.com/YanChen32/Abaqus-PhaseField-Fatigue) · [MIT License](LICENSE)
