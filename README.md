# LLMs Killed Q&A Stars? Analyzing the Impact of LLM-Generated Answers on an Online Q&A Platform

This repository provides an LLM-generated-answer (LGA) detector that ensembles, via stacking, the three best-performing LLM-generated-text (LGT) detection methods: Text Fluoroscopy, ReMoDetect, and DeTeCtive.

For more details, please refer to our
[paper](https://godeastone.github.io/papers/shin-www26.pdf), "LLMs Killed Q&A Stars? Analyzing the Impact of LLM-Generated Answers on an Online Q&A Platform", which appeared in The Web Conference (WWW) 2026.

## Requirements
We implemented the LGA detector in Python and tested it on a machine running Ubuntu 22.04 LTS with Python 3.12.
To prepare the environment for running the LGA detector, install the dependencies using the following commands:

```
$ git clone https://github.com/WSP-LAB/LLMs-Killed-QnA-Stars.git
$ cd LLMs-Killed-QnA-Stars
$ pip install -r requirements.txt
```

## Training the LGA detector

Before training the LGA detector, the classification results from the three LGT detection methods are required.
Please refer to the repositories below for the corresponding LGT detection methods. We have already executed these methods,
and their classification results are available in the `result_for_meta` directory.

> Text Fluoroscopy :
> [https://github.com/Fish-and-Sheep/Text-Fluoroscopy](https://github.com/Fish-and-Sheep/Text-Fluoroscopy)
> <br>
> ReMoDetect :
> [https://github.com/hyunseoklee-ai/ReMoDetect](https://github.com/hyunseoklee-ai/ReMoDetect)
> <br>
> DeTeCtive :
> [https://github.com/heyongxin233/DeTeCtive](https://github.com/heyongxin233/DeTeCtive)


To train the stacked LGA detector and conduct the threshold analysis presented in Figure 1 of our paper, run:
```
$ python3 stacking_lr.py
```

This command trains the LGA detector using the prediction scores of the three LGT detection models in the `result_for_meta` directory and evaluates the meta-model using the test dataset in the `result` directory.
Alternatively, you can use the provided pretrained model: `stacking_lr_model.pkl`.


## Inference with the LGA detector

To perform inference only with the trained LGA detector, run:
```
$ python3 inference_stacking.py
```

This command performs inference using the prediction scores of the three base models in the `result` directory.

## Authors
This research project has been conducted by [WSP Lab](https://wsp-lab.github.io/)
at KAIST.

* [Dongwon Shin](https://godeastone.github.io/)
* [Sooel Son](https://sites.google.com/site/ssonkaist/home)

## Citation
To cite our paper:
```bibtex
@INPROCEEDINGS{shin:www:2026,
  author = {Dongwon Shin and Sooel Son},
  title = {LLMs Killed Q&A Stars? Analyzing the Impact of LLM-Generated Answers on an Online Q&A Platform},
  booktitle = {Proceedings of the ACM Web Conference},
  pages = {4929--4939},
  year = 2026
}
```
