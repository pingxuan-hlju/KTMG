# KTMG

This repository provides the official implementation of the paper:

**KTMG: KAN-enhanced Transformer and Multimodal Graph Learning-driven Method for Disease Classification**

---

## Introduction

This project implements a **KAN-enhanced Transformer and Multimodal Graph Learning-driven
method for disease classification (KTMG)**, which is designed for **multimodal data-based
disease classification tasks**.

---

## Catalogs


-**/KTMG/KTMG_code/models/M3Tf.py**:Defines the main framework of the KTMG model, including
    KAN-enhanced Transformer and multimodal graph learning modules.

-**/KTMG/KTMG_code/models/M3tmb.py**:Defines the classification head and output prediction module.

-**/KTMG/KTMG_code/mam.py**:Training and testing script for the KTMG model.


## Environment
The KTMG code has been implemented and tested in the following development environment:
- Python >= 3.8
- torch
- torchvision
- numpy
- scikit-learn
- pandas
- tensorboardX
- einops
- timm
- networkx
- sympy
- matplotlib

## How to Run the Code
```bash
python KTMG/KTMG_code/mam.py
```
