# Tiny Chat

A small transformer language model, trained from scratch on a laptop CPU and running entirely in the browser
with a hand-written forward pass. There's no server and no ML library at inference time.

**Live demo:** https://tensorboy2.github.io/tiny-chat/

Ask it for a story ("Tell me a story about a dragon", "Write a story using the words jump, ball and happy")
and it writes one. Click any word in the answer to see which tokens the model was choosing between, and
where its attention went.

## How it works

```
training/            Python: data, tokenizer, model, training, export
  prepare.py         TinyStoriesInstruct -> (prompt, story) pairs, BPE tokenizer, packed token streams
  model.py           the GPT: pre-norm RMSNorm, learned positions, causal attention, GELU MLP, tied embeddings
  train.py           training loop (CPU-friendly; loss only on the answer tokens)
  export.py          checkpoint -> float16 weights + manifest + tokenizer + parity fixtures
src/model/           JavaScript: the same model, by hand
  tokenizer.js       byte-level BPE, identical output to HuggingFace `tokenizers`
  gpt.js             forward pass with a key/value cache, sampling (temperature, top-k)
  worker.js          runs the model in a Web Worker and streams tokens, candidates and attention
test/parity.mjs      checks the JS implementation against PyTorch reference values
```

**Data.** Each TinyStoriesInstruct record (a story plus its summary, required words and features such as
"dialogue" or "plot twist") is turned into a request like *"Write a story using the words oak, gloomy and
quit"* with the story as the answer, encoded as `<|user|> request <|assistant|> story <|endoftext|>`.

**Model.** 3.4M parameters: 6 layers, 6 heads, width 192, 4096-token vocabulary, 256-token context.
Trained for 7000 steps (~57M tokens) on a 16-thread laptop CPU in about 2.5 hours.

**Inference.** The weights ship as 7 MB of float16. The browser runs one token at a time against a
key/value cache. `npm test` checks that tokenization matches HuggingFace exactly and that logits match
PyTorch to within 1e-5.

### Limits

Version 1 has only ever read simple children's stories, so whatever you ask (even "hello") you get a
simple story, and it doesn't remember earlier messages.

Version 2 (the default **Chat** mode; v1 is under **Stories**) is an 8.4M-parameter model trained from
scratch on child-level conversations ([TinyDialogues](https://huggingface.co/datasets/styfeng/TinyDialogues))
as well as stories. It answers greetings and questions, keeps the conversation in its 512-token context,
and is trained to say "I don't know" about anything outside its small world (`training/prepare_chat.py`,
`training/refusals.py`). It's trained continuously at low priority (`training/gym.sh`), and releases are
branched off with a short learning-rate cool-down. The current release is a preview from step 6300
(validation loss 2.12). Known gap: the "I don't know" is reliable as a first message, but rarely fires
in the middle of a conversation, because every refusal example was a one-question conversation.

Version 3 is training: the same 8.4M parameters per token, but every MLP is a mixture of 4 experts
(21M parameters in total, top-1 routing), trained on the v2 data plus
[DailyDialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog) (CC BY-NC-SA 4.0) and
"I don't know" examples placed mid-conversation (`training/prepare_v3.py`).

## Running it

```sh
npm install
npm run dev        # http://localhost:5173/tiny-chat/
npm test           # JS <-> PyTorch parity check
```

Retraining (Python 3.10+, `torch`, `datasets`, `tokenizers`, `numpy`):

```sh
cd training
python prepare.py --stories 300000   # downloads data, trains tokenizer (~5 min)
python train.py --steps 7000 --compile
python export.py                      # writes public/model/ and test/fixtures.json
./gym.sh start                        # v2: continuous training; ./gym.sh release exports public/model-chat/
```

## Credits

- Training data: [TinyStories / TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct)
  by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759)), CDLA-Sharing-1.0.
