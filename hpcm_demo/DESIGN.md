# Decoder ladder page: design system

The page explains how one HPCM photo is decoded and what each decoder change does to time and pixels. It is shown live on a classroom projector (1280x720 and up). It is an explanation of an algorithm, not a product page: no hero copy, no feature cards, no badges, no decoration. The photo and the race are the largest things on the page; everything else is quiet.

Reference sites: this direction is not based on real reference sites. UXKIN was not connected, Mobbin needs a paid plan, and Awwwards returned 403. If the user has design boards, they replace these defaults.

Every token below is mirrored as a CSS variable at the top of `page/style.css`. Change a value in both places.

## Colour

One light theme only: projectors wash out dark themes, and the page is never embedded elsewhere.

### Neutrals (roles)

| Token | Value | Role |
| --- | --- | --- |
| `--text` | `#1A1D21` | Body text, numbers, reference ticks (16.9:1 on page) |
| `--muted` | `#59626D` | Secondary text, axis labels, pending rows (6.2:1) |
| `--bar` | `#7A8490` | Race bars of every rung that is not the leader (3.8:1) |
| `--line` | `#D5DAE0` | Hairlines between groups only when spacing is not enough; thumbnail outlines |
| `--surface` | `#F1F3F5` | Empty bar tracks, empty photo frame, unloaded thumbnails |
| `--page` | `#FFFFFF` | Page background, timeline background |

### Accent (one)

| Token | Value | Used for |
| --- | --- | --- |
| `--accent` | `#1F5BD6` | The race and run buttons (and Replay in replay mode), ticked checkboxes, the selected rung (left marker), the leader's bar once it has finished, the picked thumbnail, tiles and Kodak photos being decoded, keyboard focus |

Nothing else uses the accent. White text on it is 6.0:1.

### Status (not an accent)

| Token | Value | Used for |
| --- | --- | --- |
| `--error` | `#B42318` | Failure text (a failed rung, a failed job) and the one validity warning: "GPU power-capped at <x> W (default <y> W): these times are not representative" |

### Data colours: the four decode phases

Okabe-Ito based, so the four stay distinct under the common colour-vision deficiencies. Used only in the phase timelines, always with a text legend.

| Token | Value | Phase |
| --- | --- | --- |
| `--ph-hyper` | `#CC79A7` | hyperprior (GPU) |
| `--ph-prior` | `#009E73` | prior networks (GPU) |
| `--ph-rans` | `#D55E00` | entropy decoding (CPU) |
| `--ph-synthesis` | `#B57D00` | synthesis (GPU); Okabe-Ito orange darkened from `#E69F00` to reach 3.5:1 on the page |

## Type

- **Family:** the system sans stack, `system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", "Liberation Sans", sans-serif`. No web fonts (the demo runs offline). No monospace: file names are short and read fine in the sans.
- **Numbers:** `font-variant-numeric: tabular-nums` on the whole page, so every number lines up and a counting clock does not jitter.
- **Headlines** use `text-wrap: balance` so they break into even lines.

Six steps:

| Token | Size / line height | Used for |
| --- | --- | --- |
| `--t1` | 12px / 16px | Axis labels, tick tooltips |
| `--t2` | 14px / 20px | Secondary text, captions, step lists |
| `--t3` | 16px / 24px | Body, rung labels, numbers |
| `--t4` | 20px / 28px | Section headings |
| `--t5` | 24px / 32px | Page headline |
| `--t6` | 32px / 40px | Page headline on screens at least 1600x960; there the ladder rows also step up to `--t4` and the bars to 12px |

Weights: 400 for text, 600 for headings, the selected rung and the leader's time.

## Spacing

An 8 px scale: `--s1` 4px (inside a control), `--s2` 8px, `--s3` 16px, `--s4` 24px, `--s5` 32px, `--s6` 48px, `--s7` 64px. Groups are made by spacing, not boxes: 8px inside a group, 16-24px between related groups, 48-64px between page sections. Side gutter 24px (16px under 600px).

## Shape

Radius 0-6 px: `--r1` 2px (bars, timeline segments), `--r2` 4px (thumbnails, tooltips), `--r3` 6px (buttons). No shadows, no gradients, no decorative borders.

## Icons

One inline SVG set, 16px, drawn with `currentColor`, 2px strokes, round caps. Each icon has one meaning everywhere:

- **play**: starts a race, a Kodak run or a replay;
- **check**: bit-exact against the named reference, or a finished step;
- **cross**: not bit-exact, or failed (a failure always shows its error text next to it);
- **spinner**: work is running on the GPU right now.

No other icons.

## States

- **Loading:** a photo pick shows its prepare steps (encode each file, check the stock decoder) in the photo frame, each with a spinner or a check and its time. Thumbnails show the surface colour until they load. The photo list shows a spinner while it loads.
- **Busy:** while a job runs, the status line names it ("Measuring rung 2 of 5: + native rANS decoder"), the running rung shows a spinner, and buttons that would start a second job are disabled. A 409 keeps "Another job is already running on the GPU, so nothing new was started." on the status line, followed by that job's live status, until that job ends; a 503 says the GPU is held by another program and nothing was measured.
- **Error:** in `--error` text, it says what failed and what is kept ("Rungs measured before the failure are kept"). A failed rung shows its error on its own row, on one line, with the full text in its tooltip, the photo frame and the reasons. A race that stops early keeps its measured rungs, says its photos were not saved, and shows no winner line and no Replay.
- **Validity:** when the recording's GPU power limit is below its default, a warning line in `--error` sits above the photo and in the Kodak section; when both limits are known, a muted "GPU power limit <x> W." line follows the race footer. Unknown values show nothing.
- **Empty:** says what to do next ("Pick a photo above") or, in replay, that the session has no such run. Missing numbers read "not available"; a missing reference draws no tick.

## Layout

- **Section 1 fills the first screen** (`100dvh`, minimum 600 px, 8 px between its three groups): headline, then the photo picker (a thumbnail grid at most two rows tall that scrolls inside itself, so 100 Tecnick photos never push the page, and a short list leaves no blank band), then the ladder (left, at most 500 px, 620 px on screens of 1600x960 and up) beside the photo panel (the rest of the width). The photo is sized by container units to the space left, so the ladder and photo stay on screen at 1280x720.
- **The tile-boundary zoom replaces the photo inside the photo frame** while it is open; the cost line and its toggle stay under it. At 1280x720 there is no room for both.
- **Sections 2 and 3** follow in normal flow, 48 px apart. Under 900 px wide everything stacks in one column.

## Exactness wording

Exactness is always scoped to a file. The whole-file rungs (native, overlap) are bit-exact with Stock HPCM. A tiled rung is bit-exact only with the serial decode of its own tiled file, which is a different file with its own byte and PSNR cost. FP16 is never exact. The winner lines keep these apart: "Same file, bit-exact with Stock HPCM", "Tiled file: ... bit-exact with the serial decode of that file; the file costs ...", and "Fastest overall". The headline claims nothing about pixels for the whole ladder.

## Motion

Motion only answers an action or shows a measurement:

- bars grow on one shared clock during a replay, at real speed by default. A speed switch beside Replay (1x, 0.25x, 0.1x) slows the next replay, race or Kodak; while slowed the status line reads "Replayed 4x slower than real time (measured times unchanged)", and the clock still shows measured time. R replays the race;
- a rung's bar grows to its time when its result arrives during a live race (300 ms); polls update widths and text in place, so the transition runs and tooltips survive;
- a decoded photo or tile appears when its decode ends (150 ms fade);
- the spinner turns while GPU work runs.

Nothing moves on its own otherwise. With `prefers-reduced-motion: reduce`, transitions and the spinner rotation are off, and a replay jumps straight to its final state.
