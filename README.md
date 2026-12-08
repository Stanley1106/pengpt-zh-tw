# handwrite-tc

把文字寫成**繁體中文、台灣筆順**的手寫字，輸出 PNG／SVG；也能照你的筆跡寫。

```bash
handwrite-tc write "今天下了一場小雨，空氣很清新。我們沿著河邊散步，看見幾隻鳥在樹上唱歌，心情也跟著輕鬆起來。" --seed 2 --pen ballpoint --paper lined -o out.png
```

![範例：上面這行指令的輸出](docs/sample.png)

以 [PenGPT-Chinese](https://github.com/AllenReder/PenGPT-Chinese) 為基礎，用南臺科技大學手寫字集 fine-tune；英文與數字交給 [PenGPT](https://github.com/greydanus/pengpt) 原本的英文手寫模型。

## 安裝

建議有 NVIDIA GPU，只用 CPU 也能寫，只是比較慢。另外要準備[資料與模型](#資料與模型)。

```bash
pip install torch                  # 照你的平台與 CUDA 版本，見 pytorch.org
pip install -e ".[data,dev]"
scripts/fetch_third_party.sh       # 下載固定版本的 PenGPT-Chinese、權重、Make Me a Hanzi 與 PenGPT 英文模型
pytest
```

## 使用

### 寫字

```bash
handwrite-tc write "今天下了一場小雨。" -o out.png      # 或 .svg
handwrite-tc write -f note.txt -o note.svg                # 讀檔
```

| 選項 | 預設 | 說明 |
|---|---|---|
| `--temperature` | 0.4 | 低＝工整、像字型；高＝隨性，也比較容易寫錯 |
| `--seed` | 0 | 換一個數字就是另一次書寫 |
| `--style` | | 自己的書寫者向量（見下一節） |
| `--writer` | | 南臺的某位書寫者（`handwrite-tc writers` 列出全部） |
| `--en-writer` | f6he9 | 英文與數字的筆跡，PenGPT 英文模型的書寫者代號（不受 `--writer`、`--style` 影響） |
| `--redraw` | 3 | 跟骨架差太多的字最多重寫幾輪；0 關閉 |
| `--width` | 3.2 | 行寬（約 14 字） |
| `--pull` | 0.7 | 字的大小：0 照模型、1 照該字的自然大小 |
| `--pen` | plain | `ballpoint` 原子筆、`pencil` 鉛筆，會依推估的筆壓變化（只限 PNG） |
| `--paper` | plain | `lined` 橫線紙（只限 PNG） |

同一句話換不同選項：

![同一句話在不同筆、溫度與書寫者下的樣子](docs/options.png)

PenGPT 的筆畫沒有時間資訊，原子筆與鉛筆的筆壓是從筆畫形狀推估：轉折、起筆與收筆慢而重，長筆畫中段快而輕，落筆時會先壓一下。

英文與數字以詞為單位寫，大寫高度約為漢字的 0.72 倍、對齊漢字的中線：

![中英混排範例](docs/english.png)

### 寫得像自己

把自己寫的字存成 JSON（約 80 字，用什麼工具錄都可以）：

```json
{"samples": [{"char": "你", "strokes": [[[x, y], [x, y], ...], ...]}]}
```

每筆照書寫順序、至少 2 點；y 往下，座標單位不拘。擬合書寫者向量，之後寫字都加上它：

```bash
handwrite-tc style me.json me.npy
handwrite-tc write "今天下了一場小雨。" --style me.npy -o out.png
```

學得到字的大小、寬度和字距，筆畫細節不太像。

### 在 Python 裡

```python
from handwrite_tc.engine import Handwriter, WriteOptions
from handwrite_tc.render import to_svg, to_png

hw = Handwriter()                         # 載入一次，可重複使用
page = hw.write("你好，世界。", WriteOptions(temperature=0.4, seed=1))
svg = to_svg(page)                        # page.strokes：每一筆的 (n, 2) 座標，可自己畫

from handwrite_tc import ink
png = ink.to_png(page, pen="ballpoint", paper="lined")
```

## 資料與模型

不在 repo 內。

**只要寫字**：從 [Releases](../../releases) 下載 `ft-stust-v2.pt` 放到 `models/`、`char_sizes.json` 放到 `data/sizes/`。骨架表要自己產生，因為教育部筆順不能轉載：

```bash
handwrite-tc moe data/moe/xml          # 教育部筆順 6,063 字，約 3.5 小時，可中斷重跑
handwrite-tc glyphs data/moe/xml third_party/graphics.txt data/glyph/glyph_moe.hand.parquet data/glyph/no-skeleton.txt
```

**自己訓練**：另外照順序準備：

| 路徑 | 怎麼做 |
|---|---|
| `data/stust/word-zh_TW-final.xml.9e.xz` | 從國網中心 SciDM 下載南臺手寫字集 |
| `data/hand/stust.hand.parquet` | `handwrite-tc stust convert data/stust/word-zh_TW-final.xml.9e.xz data/hand/stust.hand.parquet` |
| `data/glyph/glyph_moe.hand.parquet`、`no-skeleton.txt` | 上面的 `glyphs` 指令最後加上 `data/hand/stust.hand.parquet` |
| `data/sizes/char_sizes.json` | `handwrite-tc sizes data/hand/stust.hand.parquet data/sizes/char_sizes.json` |
| `models/ft-stust-v2.pt` | `scripts/train_stust.sh ft-stust-v2`，再把 `out/ft-stust-v2/best.pt` 複製過去 |

路徑都可用環境變數覆寫：`HANDWRITE_ROOT`、`HANDWRITE_PENGPT`、`HANDWRITE_CHECKPOINT`、`HANDWRITE_ENGLISH`、`HANDWRITE_GLYPHS`、`HANDWRITE_SIZES`、`HANDWRITE_DEVICE`。

## 程式結構

```
src/handwrite_tc/
  engine.py       Handwriter：載入模型，文字 → Page（英數字交給英文模型）
  layout.py       排版：字的大小、換行、抖動
  punctuation.py  標點的手寫範本
  style.py        用自己的字擬合書寫者向量
  check.py        壞字判定（跟骨架差太多就重寫）
  render.py       Page → SVG／PNG
  ink.py          Page → 原子筆／鉛筆、橫線紙的 PNG
  config.py       所有路徑（環境變數 HANDWRITE_*）
  vendor.py       匯入 PenGPT-Chinese
  cli.py          handwrite-tc 指令；commands.py 是 write／writers
  data/           資料準備：stust（南臺 XML）、moe（抓教育部筆順）、glyphs（骨架表）、sizes（字的自然大小）
scripts/          fetch_third_party.sh（下載相依）、train_stust.sh（fine-tune）
patches/          對 PenGPT 的修改
experiments/      做決策時用過的一次性實驗
tests/            pytest
```

實驗結果在 `experiments/README.md`。

## 授權與致謝

- 程式碼為 [Apache-2.0](LICENSE)。資料與權重另有授權，見下。
- 本 repo 不含任何資料或權重。PenGPT-Chinese 與 PenGPT 為 Apache-2.0，於安裝時下載（含 PenGPT 的英文模型 `hand.pt`）；`patches/finetune.patch` 為對其的修改。
- 南臺手寫字集為 CC BY-NC 4.0、CASIA 僅限研究用途：以此訓練的模型**只能非商業使用**。
- 筆畫骨架來自教育部《國字標準字體筆順學習網》，筆順動畫為 CC BY-NC-ND 3.0 TW。
- 使用南臺資料發表時須註明：「本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。」
