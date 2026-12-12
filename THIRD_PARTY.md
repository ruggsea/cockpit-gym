# Software and fonts by others

The code of this repository is under the MIT licence (`LICENSE`). It uses the following work by others.

## In this repository

| Files | What | Licence |
|---|---|---|
| `cockpit/game/web/fonts/barlow-condensed-600-italic.woff2`, `barlow-semi-condensed-400.woff2`, `barlow-semi-condensed-500.woff2`, `barlow-semi-condensed-600.woff2` | Barlow, version 1.408. Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) | SIL Open Font License 1.1, text in `cockpit/game/web/fonts/OFL-Barlow.txt` |
| `cockpit/game/web/fonts/big-shoulders-display-900.woff2` | Big Shoulders Display, version 2.002. Copyright 2019 The Big Shoulders Project Authors (https://github.com/xotypeco/big_shoulders) | SIL Open Font License 1.1, text in `cockpit/game/web/fonts/OFL-BigShoulders.txt` |
| `cockpit/game/web/vendor/three/three.module.min.js`, `addons/controls/OrbitControls.js`, `addons/utils/BufferGeometryUtils.js` | [three.js](https://github.com/mrdoob/three.js) 0.170.0, which draws the browser game. Copyright 2010-2024 three.js authors | MIT, text in `cockpit/game/web/vendor/three/LICENSE` |

The name, version, copyright and licence of each font were read from the font file itself. The three.js files are
the published ones of version 0.170.0, unchanged.

Everything else in `cockpit/game` was made for this project: the chicken, the ring and the textures are drawn by
code (`cockpit/game/web/look/`), the sounds are synthesised by code (`cockpit/game/chicken_sounds.py`), and the two
files in `cockpit/game/data/` are fights played by this game. There are no pictures, sounds or 3D models from
elsewhere.

## Loaded or installed, not in this repository

| What | Used for | Licence |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) 4.1.0 | the physics of every fight | Apache-2.0 |
| NumPy, SciPy | arithmetic, sound filters | BSD-3-Clause |
| PyYAML | fighter files | MIT |
| Pillow | frames of the films | MIT-CMU |
| imageio-ffmpeg, whose package contains an FFmpeg program | encoding the films | BSD-2-Clause; FFmpeg under its own licence (LGPL or GPL, depending on the build) |
| PyTorch | running and training models | BSD-3-Clause |
| Transformers, PEFT, Accelerate, huggingface_hub, safetensors | loading, training and saving models | Apache-2.0 |

A base model you fine-tune has its own licence, and so has the fighter you make from it.
