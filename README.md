# MU-OPPO: Making Binary Classification from Multiple Unlabeled Datasets Almost Free of Supervision

Official implementation of the paper:

> **Making Binary Classification from Multiple Unlabeled Datasets Almost Free of Supervision**
> Yuhao Wu, Xiaobo Xia, Jun Yu, Bo Han, Gang Niu, Masashi Sugiyama, Tongliang Liu
---

## 1. Method overview

The MOS framework decomposes the problem into four sequential modules that mirror the paper:

| Paper Sec. | Module                       | Code location                                       |
|------------|------------------------------|-----------------------------------------------------|
| 3.1        | Pseudo Label Assignment      | [`MOS_framework.py`](MOS_framework.py)              |
| 3.2        | Confident Example Collection | [`Confident_Example_Collection_module/`](Confident_Example_Collection_module/) |
| 3.3        | Class Prior Estimation       | [`Class_Prior_Estimated_module/`](Class_Prior_Estimated_module/) |
| 3.4        | Classifier Training          | [`Binary_Classifier_Training_module/`](Binary_Classifier_Training_module/) |

The first three modules together form **CCPE** (Confident Class-Prior Estimator); running it
across multiple top-gamma pairs gives **ECCPE** (Enhanced CCPE).

---

## 2. Repository layout

```
MU-OPPO/
|-- MOS_framework.py                       # Main entry point - reproduces Tables 2/3/4
|-- tools.py                               # Pipeline glue (CCPE / ECCPE)
|-- data_help.py                           # Dataset loading + U-set generation
|-- ResNet.py                              # Warm-up backbone (PyTorch ResNet-18)
|-- Confident_Example_Collection_module/   # Section 3.2 (Small_Loss / FINE)
|-- Class_Prior_Estimated_module/          # Section 3.3 (MPE / ReMPE / BBE / Re_MPE_our)
|-- Binary_Classifier_Training_module/     # Section 3.4 (Um_SSC / MMC)
|-- requirements.txt
|-- LICENSE
`-- README.md
```

---

## 3. Environment

Tested on a single **RTX 4090** with CUDA 11.8.

```bash
conda create -n mu-oppo python=3.10 -y
conda activate mu-oppo
pip install -r requirements.txt
```

The pipeline mixes PyTorch (warm-up + confident-example collection) and TensorFlow/Keras
(binary-classifier training).

---

## 4. Datasets

We use four standard benchmarks: **MNIST**, **FashionMNIST**, **KMNIST**, and **CIFAR-10**.
They are downloaded automatically via `torchvision.datasets` on the first run, so **you do
not need to download anything manually**. Total disk usage is about **200 MB**.

By default datasets land in `./data/` (which is `.gitignore`d). To use a custom location:

```bash
export MU_OPPO_DATA_DIR=/path/to/datasets
```

If you cannot download from torchvision's mirror, you can place the official archives
manually under `$MU_OPPO_DATA_DIR/`:

| Dataset       | Expected sub-folder                | Source                                       |
|---------------|------------------------------------|----------------------------------------------|
| MNIST         | `MNIST/raw/`                       | http://yann.lecun.com/exdb/mnist/            |
| FashionMNIST  | `FashionMNIST/raw/`                | https://github.com/zalandoresearch/fashion-mnist |
| KMNIST        | `KMNIST/raw/`                      | https://github.com/rois-codh/kmnist          |
| CIFAR-10      | `cifar-10-batches-py/`             | https://www.cs.toronto.edu/~kriz/cifar.html  |

---

## 5. Quick start

```bash
# Sanity check (~8 min on a 4090): m=4 sets, 5 warm-up epochs, CCPE only
python MOS_framework.py --dataset MNIST --sets_number 4 --warmup 5 \
    --Class_Prior_Estimated_module MPE --Framework CCPE
```

Expected output: `Test accuracy` between 0.95 and 0.97.

---

## 6. Reproducing the main paper Tables

All numbers come from a single entry point: **`MOS_framework.py`**. Each invocation prints
both `Estimation error` (for Table 2) and `Test accuracy` (for Tables 3 / 4 / 6). The
configuration knobs map one-to-one to paper notation:

| Flag                                       | Choices                                             | Default      |
|--------------------------------------------|-----------------------------------------------------|--------------|
| `--dataset`                                | `MNIST` / `FashionMNIST` / `KMNIST` / `CIFAR10`     | `MNIST`      |
| `--sets_number` (m)                        | integer at least 2                                  | `10`         |
| `--seed`                                   | integer                                             | `0`          |
| `--Framework`                              | `CCPE` / `ECCPE`                                    | `ECCPE`      |
| `--ECCPE_pair_num` (gamma)                 | integer at least 1                                  | `4`          |
| `--Confident_Example_Collection_module`    | `Small_Loss` / `FINE` / `Confident_Learning`        | `Small_Loss` |
| `--Class_Prior_Estimated_module`           | `MPE` / `Re_MPE` / `Re_MPE_our` / `BBE`             | `Re_MPE_our` |
| `--Binary_Classifier_Training_module`      | `Um_SSC` / `MMC_uu_nn`                              | `MMC_uu_nn`  |
| `--use_true_prior`                         | `True` / `False`  (Tables 3/4 `MOS-T` upper bound)  | `False`      |
| `--sets_sizes_generation`                  | `uniform` / `random_1` / `random_2`  (Table 8)      | `uniform`    |

### 6.1 Tables 2, 3, 4 - main MOS framework

A single representative cell (MNIST, Small-Loss + standard MPE + Um-SSC, ECCPE with gamma=4):

```bash
python MOS_framework.py --dataset MNIST --sets_number 10 \
    --Confident_Example_Collection_module Small_Loss \
    --Class_Prior_Estimated_module MPE \
    --Binary_Classifier_Training_module Um_SSC \
    --Framework ECCPE --ECCPE_pair_num 4
```

To fill the full 3 (CEC) x 4 (CPE) x 2 (BCT) x 4 (datasets) grid, loop over flags. Repeat
each cell with 5 different `--seed` values to recover the std reported in the paper.

### 6.2 Tables 5, 6 - baseline comparison

`MOS-C` (CCPE only), `MOS-E` (full ECCPE) and `MOS-T` (true priors upper bound) are
selected via `--Framework` and `--use_true_prior`:

```bash
# MOS-T (upper bound, uses ground-truth class priors)
python MOS_framework.py --dataset MNIST --use_true_prior True

# MOS-C (CCPE only, our paper's contribution)
python MOS_framework.py --dataset MNIST --Framework CCPE \
    --Class_Prior_Estimated_module Re_MPE_our

# MOS-E (full ECCPE, our paper's flagship result)
python MOS_framework.py --dataset MNIST --Framework ECCPE \
    --Class_Prior_Estimated_module Re_MPE_our --ECCPE_pair_num 4
```

The other rows of Tables 5/6 (MOS-(MPE), MOS-(BBE), etc.) come from swapping
`--Class_Prior_Estimated_module`.

### 6.3 Table 8 - set-size variation

```bash
python MOS_framework.py --dataset MNIST --sets_sizes_generation random_1 --tau 0.6
python MOS_framework.py --dataset MNIST --sets_sizes_generation random_2
```

---

## 7. Citation

```bibtex
@article{wu2026mu_oppo,
  title   = {Making Binary Classification from Multiple Unlabeled Datasets Almost Free of Supervision},
  author  = {Wu, Yuhao and Xia, Xiaobo and Yu, Jun and Han, Bo and
             Niu, Gang and Sugiyama, Masashi and Liu, Tongliang},
  journal = {},
  year    = {2026}
}
```
