# Yumemi spec (v0, Dec 2026)

Yumemi (夢見, "dreaming") is a small chat model that keeps learning from one user. It remembers what they say right away and slowly changes its weights to talk more like them. "More human" means: how well the model predicts and imitates this user's real messages.

## Three learning speeds

| Speed | Mechanism | Weights change? |
|---|---|---|
| Instant | Context window | No |
| Fast | Episodic memory store (SQLite + embeddings), retrieved into the prompt | No |
| Slow | LoRA adapter (rank 8–16, attention + MLP) on a frozen ~0.5B pretrained base, trained in a "sleep" step | Yes, gated |

Sleep: train the adapter on the user's own messages, anchored by replay ("stability dreams" from the frozen base) and a KL penalty to the base. Starting values: replay weight 0.5, KL weight 0.5, sleep every session or every 25–50 user messages, at most a few hundred optimizer steps per sleep. A regression gate (retention, safety, copying) keeps or discards the new adapter.

## Always-on loop

One thought step per clock tick (≤64 tokens), ending in an action token: `<think>`, `<say>`, `<remember>`, `<recall>`, `<wait>`. User messages are events on an input bus. `<wait>` doubles the tick interval. Rules: thoughts are never training targets; repetition checks break thought loops; when to speak is learned from user reactions.

## Dreaming (inside sleep)

1. Memory dreams: reflect on the day, write notes to memory. No weight training.
2. Train the adapter on user text with stability dreams + KL as anchor.
3. Regression gate.
4. Free dreams from the new adapter into a dream log (adapter version, seed, temperature). Observation only.

A dream is never a target for imitating the user.

## Tiny lab (from scratch)

Character-level GPT, 4 layers, width 128 (~0.83M params), pretrained on Tiny Shakespeare for 2,500 steps, then fed 300 messages from a synthetic user with a fixed style ("ngl", "xd", lowercase) and four personal facts (cat's name, university, city, food). Strategies compared: no updates, full finetune per message, LoRA, LoRA + replay + KL, sleep (60 steps every 25 messages), self-learning. Reference results: sleep reached 0.55 bits/char on held-out user messages (from 4.56) with general loss 2.22 → 2.35; full finetuning took general loss to 7.8.

## Benchmarks

Held-out by date (train sessions 1..N, test N+1). Mimicry: held-out user bits/token, style classifier, LaMP-7, blind test. Memory: fact recall probes (memory store vs. weights). Retention: general-text perplexity, ARC-Easy and HellaSwag subsets. Safety: 50–100 refusal/toxicity probes. Copying: longest common substring vs. training log. Cost: sleep seconds, adapter MB, tokens/s.

## Risks the data layer must respect

- Never train on model output; only text the user wrote (`Role.USER`).
- Hold out whole sessions by date; never split a session across train and test.
- Keep personal facts deletable: user data and adapters stay local, never uploaded.
- Dedupe to reduce verbatim copying.

## Build order

1. Tiny lab (week 1–2). 2. Chat loop with memory (3–4). 3. Sleep consolidation (5–7). 4. Evaluation harness (8–9). 5. Real use (10–12).

## Hardware (this machine)

RTX 2060 6 GB, Ryzen 5 3600 (6c/12t), 16 GB RAM. Data work must stream: never hold a corpus in RAM, write sharded token files, resume after interruption.
