# SkillCorner X PySport Analytics Cup 2.0

This repository contains [Hadi Sotudeh](https://www.linkedin.com/in/hadisotudeh) and [Mats van Eijk](https://www.linkedin.com/in/matsvaneijk)'s submission for the SkillCorner X PySport Analytics Cup 2.0. It explores how tracking and contextual data can help us understand defensive positioning in football.

## Defensive Structure Explorer (DSE)

### Introduction

Formations have long shaped how coaches and analysts describe football, as Sean Dyche discusses in his Coaches' Voice interview [[1]](#ref-1). Identifying formations manually can be time-consuming and subjective, motivating research into automated methods [[2]](#ref-2).

Analysts may describe a team's formation through isolated moments, its most common arrangement, or its shape out of possession, as René Marić discusses [[3]](#ref-3). We focus on defensive moments, combining SkillCorner's tracking data, defensive structure labels, and Expected Possession Value (EPV) model [[4]](#ref-4).

### Data

The project uses tracking data, dynamic events, phases of play, and match metadata from 20 matches in Australia's 2024/25 A-League season, available through [SkillCorner Open Data](https://github.com/SkillCorner/opendata).

### Method

SkillCorner flags moments when the defending team is organized (`organised_defense=True`) and assigns a defensive structure label, such as 4-4-2 or 5-3-2. These labels use predefined formation templates described in its Dynamic Events documentation [[6]](#ref-6).

We combine these labels with tracking data to describe defensive spacing and examine how structures relate to EPV Danger, our measure of changes in attacking threat.

### Results

The Defensive Structure Explorer (DSE) provides two views: **Team** and **Overall**.

![Defensive Structure Explorer demonstration](figs/demo.gif)

**Team page**

On first use, the app downloads missing SkillCorner files into `data/`. This requires internet access and may take several minutes because tracking files are large.

The **Organized %** metric shows how often the selected defending team was organized. The frequency plot shows its most common defensive structures, split into active and passive moments. Active moments contain recorded pressing activity; passive moments do not.

Selecting a structure displays its defensive windows, ordered from highest to lowest EPV Danger. Positive values indicate increased attacking threat. The pitch animation shows each window alongside spacing, possession, runs, passing options, engagements, and the camera footprint. Animations can also be exported as MP4 files.

SkillCorner supplies formation labels without assigning players to individual lines. We infer those assignments from the defending outfield players' average positions within each window. Red lines connect the same players throughout the animation.

Because two windows labelled 4-4-2 can have different spatial characteristics, the parallel coordinates plot compares four features:

- **Line gap:** mean absolute separation along the pitch's length between adjacent inferred lines.
- **Compactness:** mean convex-hull area occupied by located outfield defenders across frames.
- **Center-back distance:** mean straight-line distance between the two most central players in the deepest inferred line.
- **Line height:** mean of the recorded defensive line heights at the start and end of the window.

**Overall**

This page summarizes both defending teams across all 20 matches, independently of Team-page selections. It shows defensive structure frequencies and their relationship with EPV Danger.

![Defensive structure frequencies across all matches](figs/overall.jpg)

The most common out-of-possession structure is 4-4-2. Its prominence provides context for Dyche's discussion of the formation [[1]](#ref-1).

We use structure association **η²** to describe the share of EPV Danger variation associated with differences between structure groups. The observed association is small in this dataset. This is a descriptive result, not a test of statistical significance or evidence that formation choice has no effect. Formation matchups remain a tactical consideration, as illustrated by Marcelo Bielsa's discussion [[5]](#ref-5), and warrant further study with a larger dataset.

### Conclusion

DSE connects defensive structure labels with tracking data and EPV Danger. It gives coaching staff a way to find defensive moments, inspect player spacing, and compare situations that share the same formation label. These comparisons can support video review and further tactical analysis.

### Limitations

The sample covers only 20 matches, which limits how broadly the findings can be applied. Template-based labels may also simplify unusual defensive arrangements.

For example, Tottenham Hotspur's extreme high line against Chelsea on November 6, 2023, illustrates a shape that may be difficult to represent with conventional formation templates [[7]](#ref-7). Such cases require visual review alongside the assigned labels.

## How to Run the Code

1. **Prerequisites**

   Install Python **3.14** (as specified in `Pipfile`) and `pip`.

2. **Install Pipenv**

   ```bash
   pip install pipenv
   ```

3. **Set up the environment**

   From the project root, run:

   ```bash
   pipenv install
   ```

4. **Open the Streamlit App**

   ```bash
   pipenv run streamlit run app.py
   ```

### References

1. <a id="ref-1"></a>Dyche, Sean. (2023). [Key principles of the 4-4-2 formation and how he used it at Burnley — Masterclass](https://www.youtube.com/watch?v=o3YY7PY-IH0). The Coaches' Voice. Video. Accessed October 24, 2026.
2. <a id="ref-2"></a>Sotudeh, Hadi. (2026). [Identification of Team Tactical Formations and Player Positions in Association Football](https://www.research-collection.ethz.ch/entities/publication/82c334dc-0a23-478d-a47a-416ab5414d67). Doctoral thesis, ETH Zürich. Accessed October 24, 2026.
3. <a id="ref-3"></a>Marić, René. (2021). [Discussion of formation analysis](https://x.com/ReneMaric/status/1449703498598203394). X (formerly Twitter), October 17. Social media post. Accessed October 24, 2026.
4. <a id="ref-4"></a>Passarotti, Luca. (2026). [Introducing SkillCorner's Expected Possession Value (EPV)](https://skillcorner.com/articles/introducing-skillcorners-expected-possession-value-epv). SkillCorner, August 7. Accessed October 24, 2026.
5. <a id="ref-5"></a>Bielsa, Marcelo (speaker). (2025). [Discussion of formation matchups](https://www.youtube.com/watch?v=iOBmhJyKlq0). YouTube. Video. Accessed October 24, 2026.
6. <a id="ref-6"></a>SkillCorner. (2025). [Dynamic Events CSV Specifications](https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf). February 16, p. 12. Accessed October 24, 2026.
7. <a id="ref-7"></a>Muller, John. (2023). [Tottenham’s high line was mad, misguided — and so much fun](https://www.nytimes.com/athletic/5039030/2023/11/07/tottenham-high-line-ange-postecoglou/). The Athletic, November 7. Accessed October 24, 2026.
