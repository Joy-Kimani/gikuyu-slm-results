# Gĩkũyũ SLM: Results

> How far can a small language model go in a low-resource African language under strict compute constraints?

A GPT-style language model for Gĩkũyũ, trained from scratch with a custom BPE tokenizer. I trained three sizes (50M, 100M and 300M parameters) on Google Colab and ran a set of experiments to see what actually helps when data and compute are limited.

This repo holds the results: findings, charts and sample outputs. The training notebooks are kept in a private repo.

**Write-up:** [LinkedIn post](ADD-LINK) · [Dev.to article](ADD-LINK)
**Model weights:** planned release of the 50M and 100M models on 8 January 2027 (Hugging Face link to follow)

---

## Summary of findings

- **A bigger model did not help.** The 50M, 100M and 300M models all score about 1.34 bits per byte on validation, inside the run-to-run noise of about 0.003. With 1.7M training tokens, the data is the limit, not the model size.
- **More data did help.** Each doubling of the training text lowers the error by about 0.11 to 0.13 (1.584, then 1.451, then 1.338 at 25%, 50% and 100% on the 50M model), and the curve had not flattened.
- **Vocabulary size made no difference** between 1,000 and 8,000 tokens, and **a longer context was worse** on written text (128 was best, 1,024 was 0.046 worse).
- **Full fine-tuning beat LoRA at every size**, by 0.027 on the 50M model and by under 0.01 on the 100M and 300M models. LoRA trains 3 to 11% of the parameters and forgets a little less of the general language.
- **4-bit quantization is almost free in quality.** It makes files 6 to 7 times smaller for a cost of about 0.001 bits per byte.

## Results

All scores are in **bits per byte** on held-out text (lower is better), so models and tokenizers can be compared fairly. A model that guessed at random would score 2.97.

### Model size comparison

| Model | Parameters | Val BPB | Test BPB | Spoken-test BPB | Training time (Colab T4) |
|-------|-----------|---------|----------|-----------------|--------------------------|
| Small | 45.8M (50M) | 1.338 | 1.377 | 1.791 | about 27 min |
| Medium | 93.9M (100M) | 1.335 | 1.374 | 1.782 | about 30 to 45 min |
| Large | 292.0M (300M) | 1.339 | 1.377 | 1.768 | about 3.5 hours |

Run-to-run noise is about 0.003 on validation and test and about 0.02 on the spoken test, so the three models are tied. The spoken test is long answers from unscripted recordings, so it shows how well written text transfers to speech. (I report bits per byte instead of validation loss, because loss depends on the tokenizer.)

![Model size](images/01_model_size.png)

### Experiments

| Experiment | What I varied | What I found |
|------------|---------------|--------------|
| Dataset size and training tokens | 25%, 50% and 100% of the training text, on the 50M and 100M models | Each doubling lowers val BPB by about 0.12 (50M: 1.584, 1.451, 1.338; 100M: 1.579, 1.446, 1.335). The full-data runs made about 12 to 15 passes over the text. |
| Tokenizer vocabulary size | 1,000, 2,000, 4,000 and 8,000 tokens (50M, full data) | No effect. Val BPB 1.336, 1.338, 1.337, 1.339, all within noise. |
| Context length | 128, 256, 512 and 1,024 tokens (50M, full data) | Longer was worse on written text: val 1.332, 1.338, 1.354, 1.378. Likely cause, not tested: the training text is shuffled single sentences. |
| LoRA vs full fine-tuning | Adapting to a held-out healthcare domain; LoRA ranks 16 and 64, full fine-tuning at lr 1e-4 and 3e-5; 3 seeds | Healthcare val falls from about 1.57 to about 1.2. Full fine-tuning is ahead by 0.027 (50M), 0.007 (100M) and 0.009 (300M). The best learning rate was 1e-4 for the 50M and 100M models and 3e-5 for the 300M. |
| Forgetting | General val after adapting | Full at lr 1e-4 forgets most (1.558 to 1.577). Lower rate and LoRA keep more (for example 100M: 1.476 at lr 3e-5 and 1.522 for LoRA r64, against 1.336 before adapting). |
| Quantization | fp32, fp16, int8 and int4 weights (hand-written, weight-only) | fp16 and int8 give identical scores. int4 costs +0.0017 (50M), +0.0011 (100M), +0.0008 (300M), with files 6 to 7 times smaller (300M: 1,168 MB to 173 MB). |

![Data size](images/02_data_size.png)
![Vocabulary](images/03_vocabulary.png)
![Context length](images/04_context_length.png)
![Adaptation](images/05_adaptation.png)
![Forgetting](images/06_forgetting.png)
![Quantization](images/07_quantization.png)

## Sample outputs

Prompts and generations from the models. These are small models, so expect mistakes.

| Prompt | Model | Generation |
|--------|-------|------------|
| ADD A REAL PROMPT FROM THE DEMO | 300M | ADD THE REAL OUTPUT, COPIED EXACTLY |
| ADD A REAL PROMPT FROM THE DEMO | 50M | ADD THE REAL OUTPUT, COPIED EXACTLY |

## Approach

- **Architecture:** GPT-style decoder, derived from nanoGPT (pre-LayerNorm, learned positions, tied output layer). 9 layers, 10 heads, width 640 (50M); 13 / 12 / 768 (100M); 23 / 16 / 1024 (300M). Vocabulary 2,000 and context 256 unless a test changed them.
- **Tokenizer:** custom byte-level BPE, trained on the Gĩkũyũ corpus
- **Training:** Google Colab, with checkpointing and resume. AdamW, cosine schedule, dropout 0.2, early stopping, fp16.
- **Evaluation:** bits per byte on held-out validation, test and spoken-style sets, so models with different tokenizers can be compared fairly
- **Fine-tuning:** pretrained on general Gĩkũyũ, then adapted to a narrow domain (healthcare, about 10,700 sentences) with hand-written LoRA and with full fine-tuning
- **Quantization:** hand-written weight-only int8 (per row) and int4 (groups of 64)
- **Compute:** free-tier Colab with a Tesla T4. The three final pretraining runs took roughly 5 GPU hours in total (about 27 minutes, 30 to 45 minutes and 3.5 hours), plus the experiments.

## Data

Trained on transcripts from the [Anv-ke/kikuyu](https://huggingface.co/datasets/Anv-ke/kikuyu) dataset (African Next Voices, KenCorpus Consortium), which is released under CC BY 4.0. Only the transcript text was used, not the audio. The corpus is not included here. Please get it from the original source and check its terms.

Citation: Wanzare et al., "AfriVoices-KE" (arXiv:2604.08448). Check the dataset card for the preferred citation.

## What I learned

- **Tune the baseline before comparing against it.** My first result said LoRA catches up as the model grows. It had been compared against full fine-tuning at one untuned learning rate. After trying two rates, full fine-tuning stayed ahead and the trend looked much weaker.
- **Measure noise first.** Run-to-run differences of 0.003 turned many apparent effects (vocabulary size, model size) into ties.
- **Verify weights with a metric.** A stale checkpoint on Drive gave a score of 1.95 instead of 1.34. A check that compares saved weights against the training log caught it before upload.
- **Compare per byte, not per token.** Bits per byte made different vocabularies comparable.
- **Free Colab and Drive fail quietly.** A full Drive silently fails to save, and the Trash counts against the quota.

## Limitations

- Small models trained on limited data make frequent errors and can produce text that sounds fluent but is wrong.
- The training text comes from transcribed speech, so the models may not generalise to other kinds of writing.
- Outputs have not yet been reviewed systematically by native speakers.
- One seed for the pretraining runs, three seeds for fine-tuning.
- The data-size runs exist only for the 50M and 100M models.
- Full fine-tuning was tried at only two learning rates per model, so a finer search could move the gaps a little.
- My int8 and int4 code is slower than fp16, because I did not write fast low-bit kernels. The gain is file size and memory.
- The poor result for longer context is probably caused by training on shuffled single sentences. I did not test that.

## What's next

- Native-speaker evaluation of the model's outputs, with the feedback used to improve it
- Packing the training text as continuous passages, then re-testing context length
- More Gĩkũyũ text, since the data-size curve had not flattened
- A finer learning-rate search for full fine-tuning

## Repo contents

```
.
├── README.md
├── images/      # charts and figures
└── LICENSE
```

The exploratory notebooks are in a private repo. Happy to discuss the code on request.

## Acknowledgements

- African Next Voices and the KenCorpus Consortium, for the Gĩkũyũ dataset
- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), which the architecture is based on

## License

[MIT](LICENSE) for the content of this repo. The dataset is released under CC BY 4.0, and its ethical-use condition applies: do not use models trained on it for surveillance, discrimination or exploitation.


