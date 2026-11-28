# Hong Kong Island, drawn as an isometric pixel-art map

A hand-drawn-looking map of Hong Kong Island that runs **completely offline**:
the viewer reads local Deep Zoom tiles and nothing else. Drag to pan, scroll to
zoom — at 100% every building is flat colour and a one-pixel ink edge.

![The map in the browser](docs/screenshot.jpg)

- **12288 × 9216 pixels (`0.50 m/px`)**, covering Hong Kong Island's north shore
  (Sheung Wan, Central, Admiralty, Wan Chai, Causeway Bay, Happy Valley, North Point,
  Victoria Peak) + Victoria Harbour + Kowloon (West Kowloon / full ICC, Yau Ma Tei,
  Tsim Sha Tsui, TST East, Hung Hom, Jordan, Ho Man Tin)
- **584 Deep Zoom tiles (`z0–z5`)**; crisp pixel grid at 1:1, no blur when you zoom in
- The same pipeline drops onto any other piece of ground — only the base render
  changes

## Gallery

**Sheung Wan / Sai Ying Pun.** Blocks climbing the slope, streets cut into
staircases of buildings:

![Sheung Wan](docs/central.jpg)

**Wan Chai North.** The convention centre juts into the harbour; berths, barges
and building sites are all still where they belong:

![Wan Chai](docs/wanchai.jpg)

**Happy Valley.** The racecourse oval is the easiest landmark on the island to
recognise:

![Happy Valley](docs/causeway.jpg)

**The Peak.** Winding access roads, housing estates, a reservoir on the ridge;
the mountain is left to tree crowns and contour lines:

![The Peak](docs/hills.jpg)

**100%, no downscaling.** Flat colour blocks, trees as clumps, verticals that
stay vertical:

![1:1 detail](docs/detail-1to1.png)

## Run it

查看地图只需要 Node.js，无需执行 `npm install`，也不需要 Python 环境或 API Key。

在仓库根目录启动本地服务：

```bash
node hk/serve.mjs 8130
```

然后在浏览器打开：

```text
http://127.0.0.1:8130/hk/map.html
```

macOS 也可以启动后直接打开页面：

```bash
node hk/serve.mjs 8130
open http://127.0.0.1:8130/hk/map.html
```

如果 `8130` 端口被占用，换一个端口即可，例如 `node hk/serve.mjs 8131`，然后访问 `http://127.0.0.1:8131/hk/map.html`。按 `Ctrl+C` 停止服务。

操作：拖动平移，滚轮缩放，`0` 适应窗口，`+` / `-` 逐级缩放。请使用 `hk/map.html` 查看离线地图；服务根路径默认打开的是底图制作页面 `hk/ortho.html`。

## Where it comes from

The image is a redraw of **Google Photorealistic 3D Tiles** shot through a single
orthographic camera (`hk/ortho.html`, `-15°` azimuth, `45°` tilt, `0.50 m/px`,
`skipLevelOfDetail: false`), flattened with `hk/deshade.py`, then painted with:

- **Base model:** `FLUX.2-klein-9B` (distilled 4-step, ungated mirror `unsloth/FLUX.2-klein-9B` / `black-forest-labs/FLUX.2-klein-9B`)
- **Style LoRA:** `artificialguybr/PIXELART-REDMOND-FLUXKLEIN9B` (`[FLUX.2.Klein]PixelArt_Redmond.safetensors`, rev `6da3f88529e4be570f445de0a2814cc30c502f9f`, trigger `Pixel Art, PixArFK.`, `lora_scale=0.7`)
- **Prompt & composition:** `hk/caption.txt` + neighbour-aware 1024×1024 context infill (`hk/paint_klein.py`, 4 steps, `guidance=1.0`, `seed=4601`, 128 px EDT feather)
- **Finishing:** `hk/finish.py` (`local_ink`), `hk/waterfix.py`, and `hk/landfix.py --clean-harbour`
- **Tile-first local storage (WebP Deep Zoom pyramids, `z0–z5`, 584 tiles each):**
  - `hk/tiles/` — pixel-art map tiles (`12288×9216`, WebP q94, ~35–45 MB total)
  - `hk/plate-tiles/` — original Google Photorealistic 3D Tiles map (`12288×9216`, WebP q88, ~45 MB total)
  - Press **`G`** (or click the top-right toggle) in `hk/map.html` to switch between **Pixel Art** and **Google 3D** at the exact same viewport
  - Reconstruct a full stitched PNG anytime from tiles: `.venv/bin/python hk/build.py --reconstruct hk/tiles --out hk/art-rebuilt.png`
  - Quick full-map overviews in repo root: `art-v2-overview.jpg` & `google-plate-v2-overview.jpg`

Full pipeline notes, Colab GPU workflow, and historical experiments are in [arch.md](arch.md).

3D imagery © Google Maps. This is a derived, restyled image made for a technical
demo — it is not a map and must not be used as one.
