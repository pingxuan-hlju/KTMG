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


- **/KTMG/KTMG_code/models/M3Tf.py**:Defines the overall framework of the KTMG model, which consists of a KAN-enhanced Transformer, multimodal graph learning modules, multi-plane feature learning, and multimodal feature fusion strategies.

- **/KTMG/KTMG_code/models/M3tmb.py**:Defines the classification head and output prediction module.

- **/KTMG/KTMG_code/mam.py**:Training and testing script for the KTMG model.


## Environment
The KTMG code has been implemented and tested in the following development environment:
- Python >= 3.8
- torch >= 1.10.0
- torchvision >= 0.11.0
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- pandas >= 1.3.0
- tensorboardX >= 2.5
- einops >= 0.6.0
- timm >= 0.6.12
- networkx >= 2.8
- sympy >= 1.10
- matplotlib >= 3.5.0

## How to Run the Code
```bash
python KTMG/KTMG_code/mam.py
```
