# Templates required by the solution

Official thermal sticker layout specification used to render printable price labels.

| File | Description |
|---|---|
| `price_label_template.json` | Defines the `50 × 30 mm` (`203 DPI`) physical thermal sticker layout with bottom-left `[x, y]` millimeter coordinates for `store_name` (`6 pt`), `title_fi` (`7 pt bold`, max 32 chars), `size_or_detail` (`6 pt`), right-aligned `price` (`14 pt bold`, Finnish comma-decimal format e.g. `30,00 €`), `label_notes` (`5 pt`), `Code128` SVG barcode (`height_mm: 9` encoding `product_id`), and `product_id_text` (`5 pt`). |

Used by `render_price_sticker_html()` and `save_price_labels_html()` in [`../../solution/pipeline.py`](../../solution/pipeline.py) and displayed interactively in [`../../solution/app.py`](../../solution/app.py).
