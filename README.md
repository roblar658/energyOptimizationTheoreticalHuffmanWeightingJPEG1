# JPEG-1 Pipeline with Golin-Rote DP — v2 (High-Contrast GUI & Test Images)

A complete Python 3 project implementing a standard **JPEG-1 (ITU-T T.81 Baseline Sequential DCT)** compression pipeline in which standard Huffman entropy coding is replaced with **Golin-Rote (1998) dynamic programming** for optimal prefix-free binary codes with **unequal letter costs** $(w_0, w_1)$ for bits `0` and `1`.

---

## Paper and Conclusion

Full paper (PDF): [Unequal Bit-Cost Entropy Coding in JPEG-1 Using Golin-Rote Dynamic Programming Across Color Contexts](docs/IEEE_Paper_Golin_Rote_DP_in_JPEG1.pdf)

Replacing Huffman coding with **Golin-Rote DP** in JPEG-1 enables direct adaptation of the compressed bitstream to asymmetric bit costs without altering reconstructed image quality (**PSNR** remains identical for a given quality `Q`). We proved that the **Kraft–Gibbs A\*** heuristic is admissible and achieves exact runtimes of **0.4–20 ms** on typical JPEG alphabets ($n = 12$ for DC, $n = 30$ for AC), and derived the exact energy break-even condition governing when asymmetric coding outperforms Huffman:

$$(N_1^H - N_1^G) \cdot (\alpha - 1) > \Delta N, \qquad \alpha = \frac{E_1}{E_0} > 1$$

From an energy-optimization perspective, unequal weighting of `0` and `1` is most effective in asymmetric physical media—such as **OOK optical/RF links**, **non-volatile memories** (Flash, PCM, RRAM), and **battery-powered CMOS image sensor nodes**—where a **13.88–16.96%** reduction in weighted bit cost at `1:3` weighting (increasing the `0`-bit share from 42.8–45.3% to 66.1–69.7%) easily outweighs a moderate **4.61–7.28%** penalty in raw compression ratio (CR).

Unequal bit weighting is advantageous when three conditions hold simultaneously:
1. Physical cost asymmetry satisfies $\alpha \ge 1.5\text{–}2$.
2. Transmission or memory-write energy dominates local encoding energy ($E_{\text{tx}} \gg E_{\text{comp}}$).
3. The channel can tolerate a modest 1–7% increase in raw bit count ($\Delta N$).

On symmetric or strictly bandwidth-limited channels, standard **Huffman (`1:1`)** remains optimal.

### Use Cases Mentioned in the Paper

- **Optical and RF On-Off Keying (OOK):** Optical wireless, infrared, and ultra-low-power RF transmitters, where a `1` requires pulsing a laser diode, LED, or power amplifier ($E_1 = P_{\text{tx}} T_b + E_{\text{base}}$), while a `0` keeps the emitter off ($E_0 \approx E_{\text{base}}$), typically yielding $\alpha = E_1/E_0 \in [2, 10]$.
- **Non-Volatile Memory (Flash, PCM, RRAM):** Programming high-resistance vs. low-resistance states in phase-change memory (PCM) and resistive RAM (RRAM), or programming `0` bits in NAND Flash (including wear-leveling and endurance), where asymmetric current pulses and thermal dissipation make one bit polarity significantly more expensive.
- **CMOS Interconnects and Capacitive Switching:** Bus capacitance charging ($E_{\text{dyn}} = C_L V_{\text{DD}}^2$), asymmetric pull-up/pull-down networks, and subthreshold leakage currents.
- **Battery-Powered Wireless Camera Nodes (CMOS Image Sensors):**
  - Wildlife cameras
  - Agricultural drones
  - Remote space-probe imagers
  - Especially effective under low-light conditions (*Dark / Low-Key*), where quantization suppresses photon shot noise and dark-current noise, allowing nearly 70% of the bitstream to be concentrated into low-energy `0` bits without degrading PSNR.

**Not suitable for:** Symmetric channels (e.g., balanced BPSK/QPSK where $E_0 \approx E_1$), strictly bandwidth-capped links where raw bit count is the sole constraint, or ultra-low-power microcontrollers where DP computation exceeds the saved transmission energy.

---

## What's New in v2
* **Bundled real-world test images** in `assets/test_images/`:
  * `WIN_20261107_13_21_02_Pro.jpg` (*Test Image 1*)
  * `bilde.jpg` (*Test Image 2*)
  * Both are automatically loaded as first-class color contexts, previewed as thumbnails in the sidebar, and included by default in the sweep. You can also place additional images in `assets/test_images/` or load them via the GUI.

### Test Images

| Test Image 1 (`WIN_20261107_13_21_02_Pro.jpg`) | Test Image 2 (`bilde.jpg`) |
| :---: | :---: |
| ![Test Image 1](assets/test_images/WIN_20261107_13_21_02_Pro.jpg) | ![Test Image 2](assets/test_images/bilde.jpg) |

### Synthetic Color Contexts

![Synthetic Color Contexts](assets/plots/syntetiske_fargekontekster.png)

* **High-contrast design (WCAG AAA):**
  * Dedicated **High-Contrast Light** theme (default) and 1-click toggle to **High-Contrast Dark** at the top of the window (updates Tkinter controls, tables, and all Matplotlib figures).
  * Exact WCAG 2.1 luminance computation on every heatmap cell ensures maximum contrast between numbers and background colors.
  * Colorblind-friendly line palette with distinct markers.
* **Zero text overlap and improved usability:**
  * Dedicated bottom/side placement of legends and dynamic margins/font sizes (automatically verified by bounding-box checks in `tests/test_plotting_overlap.py`).
  * 2×4 structured KPI cards in the reconstruction tab instead of a single long text line.
  * Quick-selection buttons for contexts (*Select all*, *Test images only*, *Synthetic*) and weight profiles (*Standard*, *Fast*, *Extreme*).
  * Double-click any row in the results table to inspect its reconstructed image and codebook directly.

---

## Installation and Usage

```bash
cd jpeg_golin_rote_project
pip install -r requirements.txt
python main.py
```

### Unit Tests (including test images and overlap check)

```bash
python -m unittest discover -s tests -v
```

### Command-Line Sweep (headless, no GUI)

```bash
python main.py --cli --quality 75 --size 224 --weights "3:1,2:1,1:1,1:2,1:3,1:4" --csv results.csv
```

---

## Result Plots and Visualizations

Generated with default settings (`quality=75`, `YCbCr 4:2:0`, `size=224`):

### Compression Ratio and Weighted Savings
![Compression Ratio and Weighted Savings](assets/plots/kompresjonsrate_og_besparelse.png)

### Heatmap: Weighted Cost Savings vs. Huffman (%)
![Heatmap of Weighted Cost Savings](assets/plots/varmekart_besparelse.png)

### Heatmap: Compression Ratio (CR)
![Heatmap of Compression Ratio](assets/plots/varmekart_cr.png)

### Zero-Bit Share and Per-Channel Compression Ratio
![Zero-Bit Share and Channels](assets/plots/nullbiter_og_kanaler.png)

### Reconstruction of Test Image 1 ($w_0=1, w_1=3$)
![Reconstruction of Test Image 1](assets/plots/rekonstruksjon_testbilde1.png)

---

## Project Structure

```text
jpeg_golin_rote_project/
├── main.py                              # Entry point (GUI + optional --cli mode)
├── requirements.txt                     # Dependencies (numpy, matplotlib, Pillow)
├── README.md                            # Documentation
├── docs/
│   └── IEEE_Paper_Golin_Rote_DP_in_JPEG1.pdf  # Paper (PDF)
├── assets/
│   ├── plots/                           # Generated result plots and synthetic overview
│   └── test_images/
│       ├── WIN_20261107_13_21_02_Pro.jpg
│       └── bilde.jpg
├── src/
│   ├── __init__.py
│   ├── golin_rote.py                    # Exact Golin-Rote (1998) DP + Kraft-Gibbs A* + Huffman
│   ├── jpeg_pipeline.py                 # Standard JPEG-1 pipeline + lossless roundtrip check
│   ├── color_contexts.py                # Auto-loading test images + 8 synthetic color contexts
│   ├── experiments.py                   # Sweep engine (Context × Weight / Mode × Weight) + CSV
│   ├── plotting.py                      # High-contrast themes + overlap-free Matplotlib figures
│   └── gui.py                           # High-contrast Tkinter GUI with 5 tabs and KPI cards
└── tests/
    ├── __init__.py
    ├── test_golin_rote.py
    ├── test_jpeg_pipeline.py
    └── test_plotting_overlap.py         # Verifies 0 text overlaps in both themes (Light & Dark)
```
