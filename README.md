# LampQ: Towards Accurate Layer-wise Mixed Precision Quantization for Vision Transformers

This project is a PyTorch implementation of [**"LampQ: Towards Accurate Layer-wise Mixed Precision Quantization for Vision Transformers"**](https://arxiv.org/abs/2511.10004) (AAAI 2026).
The paper proposes LampQ, an accurate metric-based Mixed Precision Quantization (MPQ) method for Vision Transformers (ViTs).

![Overall Architecture of LampQ](./images/LampQ.jpg)


## Prerequisites

Our implementation is based on PyTorch and timm libraries.

- Python 3.9.12
- PyTorch 1.13.1
- timm

We include `requirements.txt`, which contains all the packages used for the experiment. 
We also contain a working code for PyTorchCV library within `src/pytorchcv` to mitigate the dependency issue.
We checked the dependency using a workstation with Intel Xeon Silver 4214 and RTX 3090, where its CUDA version was 11.6.
Install the required packages with the following code:

```shell
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
```

### Usage
For usage, execute the python file `src/test_quant.py`.

```shell
cd src
python test_quant.py
```

To run with different settings, modify the config files under `src/configs/` or the arguments passed into `src/test_quant.py`.

### Code Description

This repository is written based on the codes from **RepQ-ViT** (ICCV '23) \[[Github](https://github.com/zkkli/RepQ-ViT)\] and **AdaLog** (ECCV '24) \[[Github](https://github.com/GoatWu/AdaLog)\].

## Citation
You can download [this bib file](./images/KimLKYKK26.bib) or copy the following information:

```bibtex
@inproceedings{KimLKYKK26,
    title={LampQ: Towards Accurate Layer-wise Mixed Precision Quantization for Vision Transformers},
    author={Kim, Minjun and Lee, Jaeri and Kim, Jongjin and Yun, Jeongin and Kwon, Yongmo and Kang, U},
    booktitle={The 40th Annual AAAI Conference on Artificial Intelligence},
    year={2026}
}
```