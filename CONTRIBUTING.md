# Contributing

You can bring a fighter or a change.

A fighter: train one with [`cockpit/train/README.md`](cockpit/train/README.md) and enter it with
[`docs/enter.md`](docs/enter.md). You do not need to change any code.

A change to the code or the documents:

1. Fork, make one short branch per change, open a pull request against `main`.
2. Before the pull request, these pass:

       uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[model,train,dev]"
       ruff check . && cockpit game check && pytest -q

   `cockpit game check` matches on Linux x86-64 only (see "Where fights are the same" in the `README.md`). On a
   Mac it reports that the machine differs; say so in the pull request. The workflow of the pull request runs it on
   Linux.
3. New behaviour comes with a test. A new check is shown failing once, on a case it should catch; say in the
   pull request how you made it fail.
4. A number in a document comes from a file a command wrote and says how many fights it rests on: "41 wins in 60
   fights", not "68%".
5. Errors fail loudly. No `except: pass`, no fallback that changes a result without saying so. A test or a threshold is
   never loosened to make something pass.
6. What makes fights comparable is not changed by a pull request alone: the text a fighter reads, the body of
   the chicken, the rules, the openings, the fight length, the forced decoding, the 500-million-parameter cap and
   the pinned engine version. Open an issue first. Such a change needs new stored fights for
   `cockpit game check`, and old fights are not mixed with new ones.

Never in git: secrets, model weights, checkpoints, videos, logs.

For bugs and questions open an issue; for security problems see [`SECURITY.md`](SECURITY.md). The rules of conduct
are in [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), the work by others in [`THIRD_PARTY.md`](THIRD_PARTY.md).
