# JPEG-1 Pipeline med Golin-Rote DP — v2 (Høykontrast GUI & Testbilder)

Et komplett Python 3-prosjekt som implementerer en standard **JPEG-1 (ITU-T T.81 Baseline Sequential DCT)** kompresjonspipeline, der standard Huffman-entropikoding er erstattet med **Golin-Rote (1998) dynamisk programmering** for optimale prefiksfrie binærkoder med **ulike bokstavkostnader** $(w_0, w_1)$ for bitene `0` og `1`.

## Nytt i v2
* **Inkluderte ekte testbilder** i `assets/test_images/`:
  * `WIN_20261107_13_21_02_Pro.jpg` (*Testbilde 1*)
  * `bilde.jpg` (*Testbilde 2*)
  * Begge lastes automatisk inn som førsteklasses fargekontekster, forhåndsvises med miniatyrbilde i sidepanelet, og inkluderes som standard i sveipet. Du kan også legge inn flere bilder i `assets/test_images/` eller laste inn via GUI.

### Testbilder

| Testbilde 1 (`WIN_20261107_13_21_02_Pro.jpg`) | Testbilde 2 (`bilde.jpg`) |
| :---: | :---: |
| ![Testbilde 1](assets/test_images/WIN_20261107_13_21_02_Pro.jpg) | ![Testbilde 2](assets/test_images/bilde.jpg) |

### Syntetiske fargekontekster

![Syntetiske fargekontekster](assets/plots/syntetiske_fargekontekster.png)
* **Høykontrast-design (WCAG AAA):**
  * Eget **Høykontrast Lys**-tema (standard) og 1-klikks veksling til **Høykontrast Mørk** øverst i vinduet (oppdaterer både Tkinter-kontroller, tabeller og alle Matplotlib-grafer).
  * Eksakt WCAG 2.1 luminansberegning på hver eneste varmekart-celle sikrer maksimal kontrast mellom tall og bakgrunnsfarge.
  * Fargeblind-vennlig linjepalett med unike markører.
* **Null tekstoverlapp og bedre brukervennlighet:**
  * Dedikert bunn-/sideplassering av grafforklaringer (legender) og dynamiske marger/fontstørrelser (automatisk verifisert med bounding-box-sjekk i `tests/test_plotting_overlap.py`).
  * 2×4 strukturerte KPI-kort i rekonstruksjonsfanen i stedet for én lang tekstlinje.
  * Hurtigvalgknapper for kontekster (*Velg alle*, *Kun testbilder*, *Syntetiske*) og vektprofiler (*Standard*, *Rask*, *Ekstrem*).
  * Dobbeltklikk på en rad i resultattabellen for å åpne bildet og kodeboken direkte.

---

## Installasjon og kjøring

```bash
cd jpeg_golin_rote_project
pip install -r requirements.txt
python main.py
```

### Enhetstester (inkludert testbilder og overlapp-sjekk)

```bash
python -m unittest discover -s tests -v
```

### Kommandolinje-sveip (uten GUI)

```bash
python main.py --cli --quality 75 --size 224 --weights "3:1,2:1,1:1,1:2,1:3,1:4" --csv resultater.csv
```

---

## Resultatgrafer og visualiseringer

Generert med standardinnstillinger (`quality=75`, `YCbCr 4:2:0`, `size=224`):

### Kompresjonsrate og vektet besparelse
![Kompresjonsrate og vektet besparelse](assets/plots/kompresjonsrate_og_besparelse.png)

### Varmekart: Vektet kostnadsbesparelse vs. Huffman (%)
![Varmekart for vektet kostnadsbesparelse](assets/plots/varmekart_besparelse.png)

### Varmekart: Kompresjonsrate (CR)
![Varmekart for kompresjonsrate](assets/plots/varmekart_cr.png)

### Andel 0-biter og kanalvis kompresjonsrate
![Andel 0-biter og kanaler](assets/plots/nullbiter_og_kanaler.png)

### Rekonstruksjon av Testbilde 1 ($w_0=1, w_1=3$)
![Rekonstruksjon av Testbilde 1](assets/plots/rekonstruksjon_testbilde1.png)

<details>
<summary><b>Mørkt tema (Høykontrast Mørk)</b></summary>

#### Kompresjonsrate og vektet besparelse (mørkt tema)
![Kompresjonsrate og vektet besparelse (mørkt tema)](assets/plots/kompresjonsrate_og_besparelse_dark.png)

#### Varmekart: Vektet kostnadsbesparelse vs. Huffman (mørkt tema)
![Varmekart for vektet kostnadsbesparelse (mørkt tema)](assets/plots/varmekart_besparelse_dark.png)

#### Varmekart: Kompresjonsrate (mørkt tema)
![Varmekart for kompresjonsrate (mørkt tema)](assets/plots/varmekart_cr_dark.png)

#### Andel 0-biter og kanalvis kompresjonsrate (mørkt tema)
![Andel 0-biter og kanaler (mørkt tema)](assets/plots/nullbiter_og_kanaler_dark.png)

#### Rekonstruksjon av Testbilde 1 (mørkt tema)
![Rekonstruksjon av Testbilde 1 (mørkt tema)](assets/plots/rekonstruksjon_testbilde1_dark.png)

</details>

---

## Prosjektstruktur

```text
jpeg_golin_rote_project/
├── main.py                              # Inngangspunkt (GUI + valgfri --cli-modus)
├── requirements.txt                     # Avhengigheter (numpy, matplotlib, Pillow)
├── README.md                            # Dokumentasjon
├── assets/
│   ├── plots/                           # Genererte resultatgrafer (lyst/mørkt tema) og syntetisk oversikt
│   └── test_images/
│       ├── WIN_20261107_13_21_02_Pro.jpg
│       └── bilde.jpg
├── src/
│   ├── __init__.py
│   ├── golin_rote.py                    # Eksakt Golin-Rote (1998) DP + Kraft-Gibbs A* + Huffman
│   ├── jpeg_pipeline.py                 # Standard JPEG-1 pipeline + tapsfri roundtrip-verifisering
│   ├── color_contexts.py                # Auto-lasting av testbilder + 8 syntetiske fargekontekster
│   ├── experiments.py                   # Sveipmotor (Kontekst × Vekt / Fargerom × Vekt) + CSV
│   ├── plotting.py                      # Høykontrast-temaer + overlappsfrie Matplotlib-figurer
│   └── gui.py                           # Høykontrast Tkinter GUI med 5 faner og KPI-kort
└── tests/
    ├── __init__.py
    ├── test_golin_rote.py
    ├── test_jpeg_pipeline.py
    └── test_plotting_overlap.py         # Verifiserer 0 tekstoverlapp i begge temaer (Lys & Mørk)
```
