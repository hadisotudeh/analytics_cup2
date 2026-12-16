# SkillCorner X PySport Analytics Cup 2.0

This repository contains [Hadi Sotudeh](https://www.linkedin.com/in/hadisotudeh) and [Mats van Eijk](https://www.linkedin.com/in/matsvaneijk)'s submission for the SkillCorner X PySport Analytics Cup 2.0. It explores how SkillCorner tracking and Dynamic Event data can help us understand defensive positioning in football.

## Defensive Structure Explorer (DSE)

### Introduction

> “You need to create a formation for defending where everybody knows what to do, and for
> offensive things you need to find a formation where they really are in their best area on the
> pitch. And we can do that in different ways, obviously.”
>
> — Jürgen Klopp [[1]](#ref-1)

Formations have long shaped how coaches and analysts describe football, as Sean Dyche discusses in his Coaches' Voice interview [[2]](#ref-2). Since formations are central to opposition analysis and manual identification is both time-consuming and subjective, considerable research has focused on developing automated detection methods over the past decades [[3]](#ref-3).

Analysts may describe a team's formation through isolated moments most frequent arrangement, or out-of-possession shapes, as discussed by René Marić (current FC Bayern Assistant Coach) [[4]](#ref-4). In this project, we follow the latter approach by combining SkillCorner's tracking data, defensive structure labels, and their Expected Possession Value (EPV) model [[5]](#ref-5).

### Data

The project uses tracking data, dynamic events, phases of play, and match metadata from 20 matches in Australia's 2024/25 A-League season, available through [SkillCorner Open Data](https://github.com/SkillCorner/opendata).

### Method

SkillCorner flags moments when the defending team is organized (`organised_defense=True`) and assigns a defensive structure label, such as 4-4-2 or 5-3-2. These labels come from predefined templates described in their Dynamic Events documentation [[6]](#ref-6).

We combine these labels with tracking data to describe defensive spacing and examine how structures relate to change in EPV against the defending team. We consider this a more direct measure of defensive success than proxy metrics such as allowed off-ball runs or passing options.

### Results

The outcome of this project is the Defensive Structure Explorer (DSE), a [Streamlit App](https://streamlit.io) shown in the following Figure, which provides two views: **Team** and **Overall**.

![Defensive Structure Explorer demonstration](figs/demo.gif)

*Figure 1. Demonstration of the Defensive Structure Explorer app.*

**Team page**

On first use, the app downloads missing SkillCorner files into `data/`. This requires internet access and may take several minutes because tracking files are large.

The **Organized %** metric shows how often the selected defending team was organized based on SkillCorner's flag (`organised_defense=True`). The frequency plot shows selected team's most common defensive structures, split into active and passive moments. Active moments contain recorded pressing activity; passive moments do not.

Selecting a structure displays its defensive windows, ordered from highest to lowest EPV (Positive values indicate increased attacking threat). The pitch animation shows each window alongside spacing, possession, runs, passing options, engagements, and the camera footprint. Animations can also be exported as MP4 files.

SkillCorner supplies formation labels without assigning players to individual lines. We infer those assignments from the defending outfield players' average locations within each window. Red lines connect the same players throughout the animation.

Because two windows labelled 4-4-2 can have different spatial characteristics, the shown parallel coordinates plot compares the following features:

- **Line gap:** mean absolute separation along the pitch's length between adjacent inferred lines.
- **Compactness:** mean convex-hull area occupied by located outfield defenders across frames.
- **Center-back distance:** mean straight-line distance between the two most central players in the deepest inferred line.
- **Line height:** mean of the recorded defensive line heights at the start and end of the window.

**Overall**

This page covers all 20 matches.

The most common structure was the 4-4-2, as expected [[2]](#ref-2). The next most frequent structures were the 4-2-4, 5-4-1, and 4-2-3-1.

We use structure association **η²** to quantify the proportion of EPV variance explained by differences between structure groups. Surprisingly, the observed association is small (see [figs/overall_distribution](figs/overall_distribution.jpg)), indicating that structure groups explain little of the variation in EPV. This contrasts with coaching theories on formation matchups [[7]](#ref-7), such as those presented by Marcelo Bielsa [[8]](#ref-8), and highlights the need for further research using larger datasets.

**What decides it, then?** Passes through the line in front of the back line occur in 13% of windows but carry 53% of the EPV conceded. What lets them through is the gap between the back line and the next line, measured just before the pass. With ball position, phase, score, pressure, passing options and runs held fixed, a wider gap means being played through more often and conceding more EPV, most clearly in back-four structures and a high block. Pressing tends to open the gap. Details: `danger_within_structure.ipynb`.

![Played through and EPV conceded by gap size, relative to a 9 m gap](figs/gap_effect.png)

*Figure 2. Being played through (a completed pass through the second-last or last line) and EPV conceded as the gap grows, relative to a 9 m gap, with situation, structure, pressure, passing options and runs held fixed. At 14 m: played through 11% → 17%, EPV more than doubles. Bands: 95% intervals from resampling matches.*

### Conclusion

To our knowledge, this is the first public work using SkillCorner's defensive structure labels. The Defensive Structure Explorer (DSE) combines these labels with tracking data and EPV, enabling coaching staff to identify defensive moments, analyze player spacing, and compare situations with similar structures to support video review and tactical analysis.

> “For every game, I might spend 12 hours just on the video.”
>
> — Unai Emery [[9]](#ref-9)

### Limitations

The sample covers only 20 matches, which limits how broadly the findings can be applied. Template-based labels may also simplify unusual defensive arrangements.

For example, Tottenham Hotspur's famous high line under Ange Postecoglou against Chelsea on November 6, 2023, illustrates a shape that may be difficult to represent with conventional templates [[10]](#ref-10). Such cases require visual validation alongside assigned labels to reduce potential noise.

## How to Run the Code

1. **Prerequisites**

   Install Python **3.14**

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

1. <a id="ref-1"></a>Liverpool FC. (n.d.). [Klopp on tactics and flexibility](https://www.liverpoolfc.com/news/323472-klopp-liverpool-fc-tactics-flexibility). Liverpool FC. Accessed October 24, 2026.
2. <a id="ref-2"></a>Dyche, Sean. (2023). [Key principles of the 4-4-2 formation and how he used it at Burnley — Masterclass](https://www.youtube.com/watch?v=o3YY7PY-IH0). The Coaches' Voice. Video. Accessed October 24, 2026.
3. <a id="ref-3"></a>Sotudeh, Hadi. (2026). [Identification of Team Tactical Formations and Player Positions in Association Football](https://www.research-collection.ethz.ch/entities/publication/82c334dc-0a23-478d-a47a-416ab5414d67). Doctoral thesis, ETH Zürich. Accessed October 24, 2026.
4. <a id="ref-4"></a>Marić, René. (2021). [Discussion of formation analysis](https://x.com/ReneMaric/status/1449703498598203394). X (formerly Twitter), October 17. Social media post. Accessed October 24, 2026.
5. <a id="ref-5"></a>Passarotti, Luca. (2026). [Introducing SkillCorner's Expected Possession Value (EPV)](https://skillcorner.com/articles/introducing-skillcorners-expected-possession-value-epv). SkillCorner, August 7. Accessed October 24, 2026.
6. <a id="ref-6"></a>SkillCorner. (2025). [Dynamic Events CSV Specifications](https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf). February 16, p. 12. Accessed October 24, 2026.
7. <a id="ref-7"></a>The Athletic FC. (2026). [Why Manchester United's tactics are outdated](https://www.youtube.com/watch?v=75pRcPIZyuU). YouTube, October 16. Video. Accessed November 1, 2026.
8. <a id="ref-8"></a>Bielsa, Marcelo (speaker). (2025). [Discussion of formation matchups](https://www.youtube.com/watch?v=iOBmhJyKlq0). YouTube. Video. Accessed October 24, 2026.
9. <a id="ref-9"></a>Walker, Joseph. (2016). [What makes new Paris coach Unai Emery special?](https://www.uefa.com/uefachampionsleague/news/0250-0c511212f0bb-b5ed2469a8c1-1000--what-makes-new-paris-coach-unai-emery-special). UEFA, June 28. Accessed October 24, 2026.
10. <a id="ref-10"></a>Muller, John. (2023). [Tottenham’s high line was mad, misguided — and so much fun](https://www.nytimes.com/athletic/5039030/2023/11/07/tottenham-high-line-ange-postecoglou/). The Athletic, November 7. Accessed October 24, 2026.
