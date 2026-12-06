# Data

## Format

The loader expects one json file: a list with one object per rubbing.

```jsonc
{
  "Facsimile": "facsimile/h00002.jpg",   // facsimile image (not used by the model)
  "Rubbing":  "rubbing/h00002.jpg",      // stable page id, used by the split files
  "RubbingName": "H2",
  "RecordUtilSentenceGroupVoList": [
    {
      "GroupCategory": "OracleSequence",  // a sentence / chain
      "RecordUtilOracleCharVoList": [
        {
          "Position": "365,576,35,38",    // cx, cy, w, h (pixels)
          "Label": "<character-class>",
          "SeatFont": 0                    // 0 = real character, non-zero = placeholder
        }
      ]
    }
  ]
}
```

Notes:

- Each `OracleSequence` group is one gold chain; characters inside a group are in
  reading order.
- `SeatFont != 0` marks placeholder boxes; they are skipped.
- `Label` is the character-class string (the vocabulary is built from the
  **training split only**; unseen test labels map to `<UNK>`).
- Boxes are consumed as `cx, cy, w, h` and normalised per page by the loader.

## Files

```
datas/
├── raw/            # data.json — NOT committed (large), put it here
├── splits/         # frozen splits — committed
│   └── seed42.json # {"seed": 42, "train": [page_id, ...], "test": [...]}
└── README.md
```

Regenerate a split (only if you really need a new one — this invalidates all
previous results):

```bash
python scripts/make_split.py --data datas/raw/data.json --seed 42 \
    --out datas/splits/seed42.json
```

## Source

The OBIMD dataset is released at
[huggingface.co/datasets/KLOBIP/OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD).
The model code ships without the images or the annotation json; download the
dataset from that release and place `data.json` at `datas/raw/data.json`.
