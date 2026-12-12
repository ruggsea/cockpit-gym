# Security

## What counts

- A way for a fighter (model weights, tokenizer files, a fighter file) to run code, read files or reach the
  network on the machine that plays the fights.
- A way to change the result of a fight without playing it, or to make a stored fight pass the replay with
  moves that were not played.
- A secret (token, key) in this repository or its history.

A fighter that wins by an odd move is not a security problem. That is the game.

## How to report

Do not open a public issue. Use GitHub's private vulnerability reporting: the "Security" tab of this repository,
"Report a vulnerability". Say what you did, what happened and the commit you tested.

There is no bounty. You will get an answer, and credit in the fix if you want it.

## What the design relies on

- Fighters are loaded with `trust_remote_code` off, from safetensors weights only.
- The referee lets a model write 26 digit tokens and nothing else. A fighter has no tools and no network.
- A fight counts only if playing its recorded moves again gives the same fight, turn for turn.
- Pull requests to this repository run only the tests, on GitHub-hosted runners with a read-only token.
