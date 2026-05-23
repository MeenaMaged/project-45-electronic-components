# Dataset Sources

> **Course:** CSE488 Deep Learning, Ain Shams University, Spring 2026
> **Project:** #45 — PCB Component Detection
> **Authors:** Meena Maged + Maria Ibraheem
> **License compliance:** All sources are CC-BY-4.0 — attribution given below per
> the CC-BY-4.0 BY clause. The merged dataset is a derivative work.

---

## Substitution Log (read this first)

The original DS-1 and DS-2 named in `02-design.md` section 2.1 — namely
`diplom-qz7q6/pcb-components-detection-rxjye` and
`electroniccomponents/pcb-components-msasm` — were **unavailable at fetch time
on 2026-05-23** (Roboflow returned "the dataset does not exist, has been
deleted, or is not shared with you" for both). The substitution criteria from
design section 2.1 paragraph 1 were preserved: each replacement source is
CC-BY-4.0, the combined image count is ≥ 1,500, and every source class is
mapped to one of the six target classes (or explicitly dropped).

The two sources used in this submission (DS-1, DS-2) are the substitutes.
A third source (DS-3, listed in reserve) is held in case design section 2.6
deduplication triggers force dropping one of the primary sources.

---

## DS-1 — `nchowdarym/pcb-components-djhuq`

| Field | Value |
|-------|-------|
| URL | https://universe.roboflow.com/nchowdarym/pcb-components-djhuq |
| Version used | v1495 |
| Image count (project-reported) | 831 |
| License | CC-BY-4.0 |
| Annotation format | YOLOv5 (bounding boxes) |
| Source classes (16) | clock, switch, resistor, capacitor, battery, diode, inductor, transistor, buzzer, connector, display, fuse, IC, LED, potentiometer, relay |
| Fetched on | 2026-05-23 |

**Attribution block for the report's References section:**

> *PCB Components (v1495) [Open Source Dataset]. Roboflow Universe, July 2023.
> Workspace: nchowdarym. URL: https://universe.roboflow.com/nchowdarym/pcb-components-djhuq.
> Released under CC-BY-4.0.*

---

## DS-2 — `test-ewfic/pcb-components-cmx11`

| Field | Value |
|-------|-------|
| URL | https://universe.roboflow.com/test-ewfic/pcb-components-cmx11 |
| Version used | v1 |
| Image count (project-reported) | 1,425 |
| License | CC-BY-4.0 |
| Annotation format | YOLOv5 (bounding boxes) |
| Source classes (16) | clock, switch, resistor, capacitor, battery, diode, inductor, transistor, buzzer, connector, display, fuse, IC, LED, potentiometer, relay |
| Fetched on | 2026-05-23 |

**Attribution block for the report's References section:**

> *PCB Components (v1) [Open Source Dataset]. Roboflow Universe.
> Workspace: test-ewfic. URL: https://universe.roboflow.com/test-ewfic/pcb-components-cmx11.
> Released under CC-BY-4.0.*

**Note on shared taxonomy:** DS-1 and DS-2 have identical 16-class lists, which
suggests they descend from a common upstream Roboflow Universe starter dataset.
A high deduplication rate is expected during pHash filtering. If the rate
exceeds 40%, design section 2.6 trigger #3 fires and one source is dropped.

---

## DS-3 (Reserve) — `kzlhfs-s6yfj/components-pcb`

Held in reserve. Used **only** if design section 2.6 deduplication trigger
removes >40% of the merged DS-1+DS-2 set, forcing one source to be dropped.

| Field | Value |
|-------|-------|
| URL | https://universe.roboflow.com/kzlhfs-s6yfj/components-pcb |
| Version (if used) | v4 |
| Image count (project-reported) | 669 |
| License | CC-BY-4.0 |
| Source classes (23) | Clock, Button, Switch, Resistor, Capacitor, Diode, Inductor, Transistor, Capacitor Jumper, Connector, Electrolytic Capacitor, EM, Ferrite Bead, iC, IC, Jumper, Led, Pads, Pins, Resistor Jumper, Resistor Network, Test Point, Unknown Unlabeled |
| Status | RESERVE — not currently used |

---

## Class-Mapping Table — 16 source classes → 6 target classes

Applied by `src/data.py::remap_classes` to every YOLO label file from DS-1 and DS-2.

| Source class | Target class_id | Target name | Mapping rationale |
|--------------|----------------:|-------------|-------------------|
| `IC` | 0 | IC | direct |
| `clock` | 0 | IC | small black SMD package — visually closest to ICs |
| `relay` | 0 | IC | rectangular black package; mechanical internals not visible from photo |
| `capacitor` | 1 | Capacitor | direct |
| `resistor` | 2 | Resistor | direct |
| `potentiometer` | 2 | Resistor | variable-resistor variant — visually adjacent |
| `connector` | 3 | Connector | direct |
| `switch` | 3 | Connector | user-interface mounting super-class (matches design section 2.2 `button → Connector`) |
| `buzzer` | 3 | Connector | mounted user-interface component |
| `inductor` | 4 | Inductor | direct |
| `display` | 5 | Display_LED | direct |
| `LED` | 5 | Display_LED | direct |
| `diode` | DROP | — | design section 2.2 explicit drop (kept to 6 super-classes) |
| `transistor` | DROP | — | design section 2.2 explicit drop |
| `battery` | DROP | — | not in our 6; usually 0-1 instances per board |
| `fuse` | DROP | — | not in our 6 |

**Documented trade-offs (recorded for the report's "Threats to Validity"
paragraph):**

- Merging `clock`/`relay` into `IC` may inflate IC recall at the cost of class
  semantic purity. Acceptable because the production use case is "find
  components", not "differentiate sub-types".
- Merging `switch`/`buzzer` into `Connector` widens the visual variance of the
  Connector class — possibly hurting precision. This is the cheapest
  alternative to introducing a 7th `UI_Mount` class on a 24-hour budget.
- Dropping `diode` / `transistor` / `battery` / `fuse` removes those bounding
  boxes; images that contained **only** these classes will have empty label
  files and act as background-only training examples (acceptable — YOLOv5
  handles empty-label images natively).
