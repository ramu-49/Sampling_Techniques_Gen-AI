# Sampling Techniques in Generative AI

I built this project to get a hands-on feel for something that's easy to read about but hard to really *understand* until you try it yourself: how the decoding strategy you pick changes what a language model actually writes.

Using GPT-2 through Hugging Face's `transformers` library and PyTorch, I ran the same prompts through four different decoding methods and compared what came out the other end. The differences were honestly more dramatic than I expected going in.

## What's going on here

GPT-2, like most autoregressive language models, doesn't just spit out a fixed answer. At every step, it produces a probability distribution over what the next token could be — and then something has to decide which token actually gets picked. That "something" is the decoding strategy, and it turns out to matter a lot for:

- how creative or safe the output feels
- how repetitive or varied it gets
- whether the same prompt gives you the same answer twice
- overall coherence

I tested four approaches that come up constantly in generative AI work:

1. Greedy Decoding
2. Temperature Sampling
3. Top-k Sampling
4. Top-p (Nucleus) Sampling

Two prompts were used throughout so I could see how each method behaved across different inputs, not just one.

## Why I did this

Mostly to move past the textbook explanation and actually watch the behavior for myself. Specific things I wanted to nail down:

- how GPT-2's tokenizer breaks text into pieces
- what those token IDs actually correspond to
- the difference between deterministic and probabilistic generation
- how temperature, top-k, and top-p each shape the output differently
- when you'd reach for one method over another in a real project

## Tools

| Tool | What it's for |
|---|---|
| Python | the language everything's written in |
| PyTorch | runs the model |
| Hugging Face Transformers | gives us GPT-2 and its tokenizer |
| GPT-2 | the pretrained model doing the generating |
| CUDA | speeds things up if a GPU is available |
| Jupyter / Google Colab | where I actually ran everything |

## Project layout

```text
Sampling_Techniques_Gen-AI/
│
├── Sampling_Techniques_Gen-AI.ipynb
└── README.md
```

(The notebook name might look slightly different depending on how it was uploaded.)

---

## 1. Getting set up

Just the one dependency to install:

```python
!pip install transformers
```

PyTorch handles the actual model execution underneath.

## 2. Loading GPT-2

```python
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

model.eval()
```

That device line just checks whether a GPU is available and falls back to CPU if not — nothing fancy, but it saves a headache later.

## 3. Tokenization

I used two prompts throughout the experiments:

```text
It has been a long time,
```

and

```text
Finally RCB has done it. .
```

GPT-2 can't read raw text — everything gets converted into token IDs first. For the first prompt, that looks something like:

```text
1026
468
587
257
890
640
11
220
```

I also decoded each ID back to its actual token, just to see what the model is "seeing" under the hood.

## 4. Attention mask

Before generating anything, I set up an attention mask:

```python
attention_mask = torch.ones_like(input_ids)
```

This tells the model which positions in the input it should actually pay attention to. I also explicitly set the padding token to GPT-2's EOS token:

```python
pad_token_id=tokenizer.eos_token_id
```

Small thing, but it stops some annoying warnings from popping up during generation.

## 5. Generating text

Everything runs through this core call:

```python
model.generate(
    input_ids,
    attention_mask=attention_mask,
    max_length=50,
    pad_token_id=tokenizer.eos_token_id,
    **kwargs
)
```

with a max length capped at 50 tokens for every run, so comparisons stay fair across methods.

---

## 6. Greedy Decoding

Greedy decoding is the simplest option: at every step, just take whichever token has the highest probability. No randomness, no second-guessing.

If the model says:

```text
Token A → 0.55
Token B → 0.25
Token C → 0.12
Token D → 0.08
```

it just takes Token A, every time.

**What this gets you:** deterministic, fast, easy to reproduce. **What it costs you:** it can get stuck — locally "safe" choices don't always add up to a good sentence.

That second part showed up clearly in my results. With the prompt *"It has been a long time,"* greedy decoding gave a perfectly reasonable continuation. But with *"Finally RCB has done it. ."*, it fell into a loop and just kept repeating "simple, simple, simple..." — a textbook example of greedy decoding painting itself into a corner.

## 7. Temperature Sampling

Temperature adjusts how "confident" the model's probability distribution is before sampling from it:

P_i = e^(z_i / T) / Σ_j e^(z_j / T)

where z_i is the model's raw logit for a token, and T is the temperature.

**Lower temperature (e.g. 0.7):** sharpens the distribution — the model plays it safer and sticks closer to its top choices.

**Higher temperature (e.g. 0.9):** flattens things out — more randomness, more variety, but also a higher chance of going off the rails.

```python
generate_and_print(
    input_ids_1,
    "Temperature Sampling (0.7) - Prompt 1",
    do_sample=True,
    temperature=0.7
)
```

One thing that tripped me up at first: temperature does nothing unless `do_sample=True` is also set. Without that, you're still just doing greedy decoding underneath.

## 8. Top-k Sampling

Instead of weighing the entire vocabulary, top-k narrows things down to just the k most likely next tokens, then samples from that smaller pool.

Say the model predicts:

```text
A → 0.40
B → 0.25
C → 0.15
D → 0.10
E → 0.05
```

With k = 3, only A, B, and C are even in the running.

```python
generate_and_print(
    input_ids_1,
    "Top-k Sampling (k=50) - Prompt 1",
    do_sample=True,
    top_k=50
)
```

A bigger k opens up more possibilities; a smaller k keeps things tighter and more predictable. It's a nice middle ground between full randomness and greedy determinism.

## 9. Top-p (Nucleus) Sampling

Top-p works a bit differently — instead of a fixed number of candidates, it grabs the smallest group of tokens whose combined probability crosses a threshold (p).

With p = 0.9, the model keeps adding tokens, most-likely first, until their probabilities add up to roughly 90%. Using the earlier example:

```text
A → 0.50
B → 0.25
C → 0.10
D → 0.08
E → 0.04
F → 0.03
```

it would keep pulling in tokens until it crosses that 90% mark.

```python
generate_and_print(
    input_ids_1,
    "Top-p Sampling (p=0.9) - Prompt 1",
    do_sample=True,
    top_p=0.9
)
```

The nice thing about top-p is that the candidate pool size isn't fixed — it shrinks or grows depending on how confident the model already is, which tends to produce more natural-feeling text.

---

## 10. How they stack up

| Method | Selection logic | Randomness | Diversity | Defining trait |
|---|---|---|---|---|
| Greedy | Always the top token | None | Low | Deterministic |
| Temperature | Reshapes the distribution before sampling | Adjustable | Adjustable | Controls randomness |
| Top-k | Samples from the k best tokens | Yes | Moderate–high | Fixed pool size |
| Top-p | Samples from the smallest set reaching probability p | Yes | High | Dynamic pool size |

## 11. What actually happened

### Prompt 1 — "It has been a long time,"

- **Greedy:** "It has been a long time, but I'm finally getting around to writing this..." — coherent, unsurprising.
- **Temperature 0.7:** "It has been a long time, but it's finally here..." — similar in tone, slightly different phrasing.
- **Top-k = 50:** noticeably more varied, less locked-in.
- **Top-p = 0.9:** diverse output that still mostly held together.

### Prompt 2 — "Finally RCB has done it. ."

This one was the more interesting test case.

- **Greedy:** got stuck looping "simple, simple, simple..." — a clean example of greedy decoding failing.
- **Temperature sampling:** broke out of the loop, much more varied text.
- **Top-k:** explored a limited but sensible range of continuations.
- **Top-p:** produced the most noticeably different, varied completions of all four.

## 12. What I took away from this

**Greedy decoding** — good when you need something deterministic and reproducible, and you're okay trading creativity for consistency. Its weak spot is getting trapped in repetitive loops, which showed up clearly with the second prompt.

**Temperature sampling** — good when you want a dial for creativity. Turn it down for safer output, turn it up when you want more surprising results.

**Top-k sampling** — good when you want randomness but still want to keep the model anchored to genuinely plausible tokens.

**Top-p sampling** — good when you want the candidate pool to adapt on its own, rather than picking a fixed cutoff. In my tests it gave the best mix of coherence and variety.

The bigger takeaway is that none of these is objectively "the best" — it really depends on what you're optimizing for: determinism, creativity, diversity, or coherence, and you often have to trade one against another.

## 13. The mental model I ended up with

```text
                GPT-2
                  │
                  ▼
          Probability Distribution
                  │
        ┌─────────┼─────────┐
        │         │         │
     Greedy   Sampling   Sampling
        │         │         │
        │    ┌────┴────┐    │
        │    │         │    │
        │ Temperature  │    │
        │              │    │
        │            Top-k Top-p
        │
        ▼
       Output
```

The model itself only produces probabilities. The decoding strategy is the separate layer that decides how those probabilities turn into an actual choice.

## 14. Why any of this matters

This isn't just an academic exercise — decoding strategy choices show up everywhere generative AI is used in practice: chatbots, story generation, code generation, assistants, and general content generation all lean on some version of these same trade-offs. Understanding what's happening under the hood makes it a lot easier to reason about why a model's output looks the way it does.

## 15. Wrapping up

This project walked through four decoding strategies — greedy, temperature, top-k, and top-p — and showed, very concretely, that there's no universally "correct" choice. It comes down to where you want to land on the spectrum between determinism, creativity, diversity, and coherence. Sampling-based methods tend to win when you want variety and creative output; greedy decoding wins when predictability matters more.

---

## Running it yourself

**1. Clone the repo**

```bash
git clone https://github.com/ramu-49/Sampling_Techniques_Gen-AI.git
```

**2. Install dependencies**

```bash
pip install transformers torch
```

**3. Open the notebook**

Works fine in Jupyter Notebook, JupyterLab, Google Colab, or VS Code with the Jupyter extension.

**4. Run the cells**

GPT-2 and its tokenizer download automatically from Hugging Face the first time you run it.

---

## Repository

**GitHub:** https://github.com/ramu-49/Sampling_Techniques_Gen-AI

## About me

**Ramanjaneyulu Garikapati**
B.Tech — Computer Science Engineering (AI/ML)
VIT-AP University

GitHub: https://github.com/ramu-49
LinkedIn: https://www.linkedin.com/in/ramu49
