# Decoder ladder page: design system

The page explains how one HPCM photo is decoded and what each decoder change does to time and pixels. It is shown live on a classroom projector (1280x720 and up). It is an explanation of an algorithm, not a product page: no hero copy, no feature cards, no badges, no decoration. The photo and the race are the largest things on the page; everything else is quiet.

Reference sites: this direction is not based on real reference sites. UXKIN was not connected, Mobbin needs a paid plan, and Awwwards returned 403. If the user has design boards, they replace these defaults.

Every token below is a CSS variable at the top of `web/src/style.css`. Change a value in both places.

## Build

The page is written in Svelte 5 and built with Vite into the three files the server and the export use. The class demo needs no Node: the built files are committed.

- **Sources:** `hpcm_demo/web/` (`package.json` with exact versions, `package-lock.json`, `vite.config.js`, `src/`). `src/lib.js` holds the constants, formatters and every sentence the page writes; `src/demo.svelte.js` holds the state, the shared replay clock and the job flow; the `.svelte` files hold the markup and component styles.
- **Build with Node 26.13.1** using `npm --prefix hpcm_demo/web ci && npm --prefix hpcm_demo/web run build`. It writes `hpcm_demo/page/app.js` (one classic IIFE script, no modules, no chunks, no network) and `hpcm_demo/page/style.css`. The build fails if it would emit anything else, or a closing `script` or `style` tag that would break the inlined export.
- **`page/index.html`** is hand-written and never touched by the build. It keeps the two exact tags `<link rel="stylesheet" href="style.css">` and `<script src="app.js"></script>` that `recording.export_html` replaces; the app mounts into `body`.
- Rebuild and commit `page/app.js` and `page/style.css` after any change under `web/src/`.

## Colour

One light theme only: projectors wash out dark themes, and the page is never embedded elsewhere.

### Neutrals (roles)

| Token | Value | Role |
| --- | --- | --- |
| `--text` | `#15191E` | Body text, numbers, reference ticks (17.7:1 on page) |
| `--muted` | `#59626D` | Secondary text, axis labels, pending rows, a time still running on the replay clock (6.2:1) |
| `--bar` | `#7A8490` | Race bars of every rung that is not the leader (3.8:1 on page, 3.4:1 on the track) |
| `--line` | `#D9DEE4` | Quiet button outlines and the pressed segment of a switch |
| `--surface` | `#F0F2F5` | Bar tracks, timeline lanes, switch backgrounds, unloaded thumbnails, the photo placeholder |
| `--page` | `#FFFFFF` | Page background |

### Accent (one)

| Token | Value | Used for |
| --- | --- | --- |
| `--accent` | `#1F5BD6` | The race and run buttons (and Replay in replay mode), ticked checkboxes, the leader's bar and time once it has finished, the picked thumbnail, finished and running prepare steps, tiles and Kodak photos being decoded, keyboard focus |
| `--accent-soft` | accent at 7% on page (`#EFF4FC`) | Background of the selected rung (and the selected Kodak row) |
| `--accent-tile` | `#DCE5F7`, opaque | Fill of a tile or Kodak photo being decoded. It is opaque on purpose: a tile's decoded pixels must not show before its decode ends |

These are one hue. White text on the accent is 6.0:1; accent text on `--accent-tile` is 4.7:1 and on `--accent-soft` 5.4:1.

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

- **Family:** `"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", "Liberation Sans", sans-serif`. IBM Plex Sans is installed on the demo laptop and reads as engineering text with clear figures; anywhere else the system sans takes over. Nothing is downloaded (no web fonts; the demo runs offline). No monospace: file names are short and read fine in the sans.
- **Numbers:** `font-variant-numeric: tabular-nums lining-nums` on the whole page, so every number lines up and a counting clock does not jitter. Rung times are semibold.
- **Headlines** use `text-wrap: balance` and a slight negative tracking; long captions use `text-wrap: pretty`.

Six steps:

| Token | Size / line height | Used for |
| --- | --- | --- |
| `--t1` | 12px / 16px | Axis labels, tick tooltips, thumbnail fallbacks |
| `--t2` | 14px / 20px | Secondary text, captions, step lists, the notes under the photo and the winner lines at 1280 |
| `--t3` | 16px / 24px | Body, rung labels, numbers |
| `--t4` | 20px / 28px | Section and ladder headings; ladder rows at 1600x960 and up |
| `--t5` | 26px / 32px | Page headline; section headings at 1600x960 and up |
| `--t6` | 36px / 44px | Page headline at 1600x960 and up |

Role tokens pick a step per screen size: `--h1`, `--h2`, `--row` (ladder rows and their buttons; 16/22 under 800 px tall so section 1 fits 720), `--win` (winner lines) and `--note` (lines under the photo).

Weights: 400 for text, 500 for quiet buttons and switches, 600 for headings, times, the selected rung and pressed switches.

## Spacing

An 8 px scale: `--s1` 4px (inside a control), `--s2` 8px, `--s3` 16px, `--s4` 24px, `--s5` 32px, `--s6` 48px, `--s7` 64px. Groups are made by spacing, not boxes: 4-8px inside a group, 16-24px between related groups, 64px between page sections. Side gutter 24px (16px under 600px).

The ladder rows are grouped by spacing into the three things exactness is scoped to: the whole file (Stock HPCM, native rANS, overlap), the tiled files (512 px on 1 and 4 workers, 256 px on 4), and FP16. `--row-pad` (4px, 7px on large screens) sets the row padding and the gap between groups.

## Shape

Radius 0-6 px: `--r1` 2px (legend swatches), `--r2` 4px (thumbnails, tooltips, Kodak photos), `--r3` 6px (buttons, the selected row, the photo). Bars and tracks are fully rounded. No shadows, no gradients, no decorative borders; the pressed segment of a switch has a 1px `--line` ring so it reads as pressed on a projector.

## Icons

One inline SVG set, 16px, drawn with `currentColor`, 2px strokes, round caps (`web/src/Icon.svelte`). Each icon has one meaning everywhere:

- **play**: starts a race, a Kodak run or a replay;
- **check**: bit-exact against the named reference, or a finished step;
- **cross**: not bit-exact, or failed (a failure always shows its error text next to it);
- **spinner**: work is running on the GPU right now.

No other icons.

## States

- **Loading:** "Loading the recording" with a spinner until the session arrives. A photo pick shows its prepare steps (encode each file, check the stock decoder) in a photo-sized `--surface` placeholder, each with a spinner or a check and its time. Thumbnails show the surface colour until they load. The photo list shows a spinner while it loads.
- **Busy:** while a job runs, the status line names it ("Measuring rung 2 of 5: + native rANS decoder"), the running rung shows a spinner and "measuring", and buttons that would start a second job are disabled. A 409 keeps "Another job is already running on the GPU, so nothing new was started." on the status line, followed by that job's live status, until that job ends; a 503 says the GPU is held by another program and nothing was measured.
- **Error:** in `--error` text, it says what failed and what is kept ("Rungs measured before the failure are kept"). A failed rung shows its error on its own row, on one line, with the full text in its tooltip, the photo frame and the reasons. A race that stops early keeps its measured rungs, says its photos were not saved, and shows no winner line and no Replay. A recording the page cannot read (for example version 1) is named on the status line and every section shows its empty state.
- **Validity:** when the recording's GPU power limit is below its default, a warning line in `--error` sits above the photo and in the Kodak section; when both limits are known, a muted "GPU power limit <x> W." line follows the race footer. Unknown values show nothing.
- **Empty:** says what to do next ("Pick a photo above") or, in replay, that the session has no such run, inside the same photo-sized placeholder. Missing numbers read "not available"; a missing reference draws no tick.

## Layout

- **Section 1 fills the first screen** (`100dvh`, minimum 600 px): headline, then the photo picker (a thumbnail grid at most two rows tall that scrolls inside itself, so 100 Tecnick photos never push the page), then the ladder (left, at most 560 px, 660 px on screens of 1600x960 and up) beside the photo panel (the rest of the width). The photo is sized by container units to the space left, so at 1280x720 the ladder with all seven rungs, the buttons and three winner lines end at 704 px.
- **The tile-boundary zoom replaces the photo inside the photo frame** while it is open; the cost line and its toggle stay under it. At 1280x720 there is no room for both.
- **Sections 2 and 3** follow in normal flow, 64 px apart. Under 900 px wide everything stacks in one column.

## Exactness wording

Exactness is always scoped to a file. The whole-file rungs (native, overlap) are bit-exact with Stock HPCM. A tiled rung is bit-exact only with the serial decode of its own tiled file, which is a different file with its own byte and PSNR cost. FP16 is never exact. The winner lines keep these apart: "Same file, bit-exact with Stock HPCM", "Tiled file: ... bit-exact with the serial decode of that file; the file costs ...", and "Fastest overall". The headline claims nothing about pixels for the whole ladder.

## Motion

Motion only answers an action or shows a measurement:

- **Replay on the measured clock.** Bars grow on one shared clock, at real speed by default. A speed switch beside Replay (1x, 0.25x, 0.1x) slows the next replay, race or Kodak; while slowed the status line reads "Replayed 4x slower than real time (measured times unchanged)", and the clock still shows measured time. R replays the race. A rung's time stays muted while its bar runs; when the bar ends, the time turns to ink (accent for the leader) and its exactness mark appears. Kodak rows do the same with their identical mark and speedup. The winner lines and the footer sentence fade in (200 ms) when the replay ends.
- **A live result arriving.** During a live race a rung's bar grows to its measured time and the number counts up to it over 300 ms when its result arrives. This is feedback that the result landed, not a clock; the side-by-side replay on the measured clock follows when the race is saved.
- **Photos and tiles.** A whole-photo decode appears when its decode ends (150 ms fade). A tiled decode keeps every tile covered until its own decode ends; a tile being decoded is outlined in the accent with an opaque `--accent-tile` fill and "worker N". Kodak photos fill the grid the same way.
- **Steps** slide in as they start (150 ms), and the spinner turns while GPU work runs.

Nothing moves on its own otherwise. With `prefers-reduced-motion: reduce`, CSS transitions and the spinner are off, the Svelte transitions and the live count-up take 0 ms, and a replay jumps straight to its final state.
