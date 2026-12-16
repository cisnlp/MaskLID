# MaskLID

Code-switching language identification with [GlotLID](https://github.com/cisnlp/GlotLID): MaskLID finds all the
languages of a text and which words belong to each. It needs no training.

Paper: **MaskLID: Code-Switching Language Identification through Iterative Masking** (ACL 2024),
https://arxiv.org/abs/2406.06263. Demo: the **Code-Switching (MaskLID)** tab of the
[GlotLID Space](https://huggingface.co/spaces/cis-lmu/glotlid-space).

## Quick start

```bash
pip install fasttext-turbo numpy threadpoolctl GlotScript
wget https://raw.githubusercontent.com/cisnlp/MaskLID/main/masklid.py
wget https://huggingface.co/cis-lmu/glotlid/resolve/main/model_v4.bin
```

```python
from masklid import MaskLID, MASKLID_BALANCED

masklid_model = MaskLID("model_v4.bin")
text = "bir kahve dükkanında geçen film tadında güzel bir şarkıya ayrılsın gece falling in love at a coffee shop"
masklid_model.predict_codeswitch(text, **MASKLID_BALANCED)
>> {'__label__tur_Latn': 'bir kahve dükkanında geçen film tadında güzel bir şarkıya ayrılsın gece',
    '__label__eng_Latn': 'falling in love at a coffee shop'}
```

## Settings

- `MASKLID_BALANCED`: the best exact match of the language set. The default to use.
- `MASKLID_CAUTIOUS`: fewer false code-switches on monolingual text.
- The paper's settings: `predict_codeswitch(text, beta=20, alpha=3, max_lambda=3, min_length=10, min_prob=0.9)`.

Both presets were tuned on the dev split of [cis-lmu/cs-lid-eval](https://huggingface.co/datasets/cis-lmu/cs-lid-eval)
with GlotLID v4 and all its labels. Results on its test split (30 subsets; macro averages; exact match of the
language set, and word macro F1 on the 18 subsets with word labels):

| setting | EM all | EM code-switched | EM monolingual | word F1 |
|---|---|---|---|---|
| paper settings | 40.4 | 38.7 | 88.7 | 51.9 |
| `MASKLID_CAUTIOUS` | 42.5 | 40.9 | **89.1** | 59.0 |
| `MASKLID_BALANCED` | **48.6** | **47.4** | 83.6 | **62.5** |

## Options

- `return_words=True` also returns the words and the label of each (`None` for numbers, punctuation and symbols).
- `MaskLID(model, languages=[...])` or `masklid_model.with_languages([...])` limits MaskLID to some labels;
  `renormalize=True` then takes the softmax over those labels only.
- `MaskLID` also accepts a model loaded with `fasttext.load_model`.

## GPU

`masklid_gpu.py` runs MaskLID on many texts at once on a GPU (needs `torch`). Same output as `masklid.py`.

```python
from masklid import MASKLID_BALANCED
from masklid_gpu import GpuMaskLID

g = GpuMaskLID("model_v4.bin", device="cuda")
g.predict_codeswitch(texts, **MASKLID_BALANCED)  # for each text: (languages and their words, tokens, token labels)
```

- Checked on all 51,591 test texts of cs-lid-eval: same languages and token labels as `masklid.py`.
- Speed with `MASKLID_BALANCED` on one RTX 2080 Ti: about 9,000 texts per second (`masklid.py`: about 175 on one CPU core).
- It uses all labels of the model. `tokenizer="fasttext"` uses the model's own tokens.

## Citation

If you find our method and code useful for your research, please cite:

**ACL citation (preferred)**

```
@inproceedings{kargaran-etal-2024-masklid,
	title        = {MaskLID: Code-Switching Language Identification through Iterative Masking},
	author       = {Kargaran, Amir Hossein and Yvon, Fran{\c{c}}ois and Sch{\"u}tze, Hinrich},
	year         = 2024,
	booktitle    = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)},
	publisher    = {Association for Computational Linguistics},
	address      = {Bangkok, Thailand}
}
```

**ArXiv citation**

```
@article{kargaran2024masklid,
  title={MaskLID: Code-Switching Language Identification through Iterative Masking},
  author={Kargaran, Amir Hossein and Yvon, Fran{\c{c}}ois and Sch{\"u}tze, Hinrich},
  journal={arXiv preprint arXiv:2406.06263},
  year={2024}
}
```
