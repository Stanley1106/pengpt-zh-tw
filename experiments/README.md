# experiments

One-off studies behind design decisions. They are kept for reference and are not part of the
`handwrite_tc` package; each script's docstring gives its arguments. `ROOT` means the PenGPT-Chinese checkout
(`third_party/PenGPT-Chinese`). `order_diff.py` and `order_control.py` read MOE skeletons from the JSON of
[g0v zh-stroke-data](https://github.com/g0v/zh-stroke-data) (commit `26f12d6`), the source used before
`handwrite-tc moe`; to re-run them, clone it.

| script | question |
|---|---|
| `extend.py` | Can the released weights write traditional characters if told their MMAH skeletons? |
| `order_diff.py` | How often do MOE (Taiwan) and MMAH stroke orders differ? |
| `order_control.py` | Does telling the model MOE skeletons make it follow Taiwan stroke order? |
| `style_fit.py` | Can a writer vector fit from ~20 samples capture a hand (proxy test)? |
