# From N-grams to Transformers

A natural language processing course project (CS 412) in Python and PyTorch that compares simple statistical language models with a small Transformer. Each model predicts the next token, writes short stories, and picks the original ending of a story without extra training.

## What I built

- **N-gram language models:** unigram, bigram and trigram models with add-k smoothing, perplexity and text generation
- **Transformer attention from scratch:** scaled dot-product and multi-head attention using basic PyTorch operations
- **Transformer decoder block:** masked self-attention, residual connections and layer normalization
- **Story-ending scoring:** conditional log-likelihood for both model types
- **Written analysis:** overfitting, smoothing, model errors and the limits of the evaluation

The course provided the tokenizer, data loading, embeddings, training loop, plots and evaluation setup.

## Skills demonstrated

- Deep learning with PyTorch
- Probability and statistical modeling with NumPy
- Model evaluation using separate training, validation and test data
- Choosing hyperparameters with validation data
- Error analysis and explaining results in writing

## Results

Models were trained on 15,000 short stories from TinyStories and tested on 1,500 others. Story completion used 500 test stories, with two possible endings each.

| Model | Test perplexity (lower is better) | Story completion accuracy |
| --- | --- | --- |
| Random guessing | – | 50.0% |
| Unigram | 411.6 | 48.6% |
| Bigram | 43.9 | 62.8% |
| Trigram | 55.2 | 62.2% |
| Transformer (1.34M parameters) | **43.0** | **65.0%** |

- **More context is not always better.** The trigram fit its training data more closely than the bigram, but did worse on new stories because most three-token sequences are rare.
- **Smoothing was essential.** Without it, every n-gram model had infinite perplexity on the validation stories.
- **Perplexity and task accuracy can disagree.** The bigram had much better perplexity than the trigram, but nearly the same story completion accuracy.

## Limitations

- The Transformer is small and trained for only three epochs, so its stories often lose track of the plot.
- Its lead over the bigram is narrow. With 500 test stories, a 2-point accuracy gap could be due to chance.
- Wrong endings were taken at random from other stories, so the task partly measures how common an ending sounds.

## Run it

Open `language_models.ipynb` in Google Colab, choose a GPU runtime, and run the cells in order. The first cells install the packages and download the data.

## Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li.
