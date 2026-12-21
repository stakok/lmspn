# Language Modeling with Sum-Product Networks

**INTERSPEECH 2014 — 15th Annual Conference of the International Speech Communication Association**

**Authors:** Wei-Chen Cheng<sup>1</sup>, [Stanley Kok](https://github.com/stakok)<sup>1</sup>,
Hoai Vu Pham<sup>1</sup>, Hai Leong Chieu<sup>2</sup>, and Kian Ming A. Chai<sup>2</sup>

<sup>1</sup> Singapore University of Technology and Design · <sup>2</sup> DSO National Laboratories

[Paper (PDF)](https://www.isca-archive.org/interspeech_2014/cheng14_interspeech.pdf) |
[ISCA Archive](https://www.isca-archive.org/interspeech_2014/cheng14_interspeech.html) |
[Implementation FAQ](https://github.com/stakok/lmspn)

## Overview

Our INTERSPEECH 2014 paper introduced **sum-product networks (SPNs)** to
language modeling. Given a context such as `the central bank raised`, the
model estimates the probability of each possible next word.

The network learns a 100-dimensional vector for each word and reuses it
across positions. Weighted sums combine features from different words,
and products capture interactions between them.

## Key Contributions

- **Tractable inference.** The network computes next-word probabilities
  in time linear in the number of network edges.
- **Progressive training.** We start with one word of context and reuse
  the learned weights each time we extend the context by one word.
  This lets the four-word model build on patterns learned with shorter contexts.
- **Penn Treebank results.** With the same 40-hour training budget, progressive
  training reduced test perplexity from **107.6** (SPN-4) to **100.0** (SPN-4′).
  Averaging the word probabilities from SPN-4′ and a modified Kneser–Ney
  5-gram model reduced perplexity further to **80.6**.

## Citation

Please have your publications acknowledge the use or contribution made
by the software to your research using the following citation: <br>
Wei-Chen Cheng, Stanley Kok, and Hoai Vu Pham (Singapore University
of Technology and Design), Hai Leong Chieu, and Kian Ming A. Chai
(DSO National Labs), "Language Modeling with Sum-Product Networks",
INTERSPEECH, 2014, Singapore.
