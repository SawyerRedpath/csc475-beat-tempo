# Beat Tracking and Tempo Estimation

**Course:** CSC 475
**Deliverable:** Design Specification
**Team:** Sawyer Redpath 

---

## 1. Project Description

This project is about two things a computers can do with music:

* Tempo estimation: finding how fast a song is in beats per minute (BPM).
* Beat tracking: finding the exact times of the beats in a song, like tapping your foot along with it.

I will use existing software to do both of these on two music datasets and check how well it works.

I will compare two tools:

1. madmom, a music library that uses neural networks.
2. librosa, a simpler and very popular audio library, used as a baseline.

The questions I want to answer are:

* How accurate are these tools on regular music (GTZAN) compared with dance music (GiantSteps)?
*  How often do they guess double or half the real tempo? (This mistake is called an "octave error".)
 How well do they find the beats in different music genres?

If I have time, I will also try a third tool, 1D-StateSpace, for beat tracking.

---

## 2. Datasets

* GTZAN with the tempo and beat labels from the [gtzan_tempo_beat](https://github.com/TempoBeatDownbeat/gtzan_tempo_beat) repository. It has 1000 song clips that are 30 seconds long, 100 for each of 10 genres (Tzanetakis & Cook, 2002). It has some known problems (Sturm, 2013), which I will mention when I talk about my results. I will use it for both tempo and beat tracking.
* GiantSteps Tempo ([giantsteps-tempo-dataset](https://github.com/GiantSteps/giantsteps-tempo-dataset)). It has dance music with tempo labels (Knees et al., 2015). It doesnthave beat labels, so I will only use it for tempo. The audio has to be downloaded with the scripts in the repository. If some files are missing, I will say how many songs I actually used.

----

## 3. Tools aand technology

* Python, with numpy, pandas, and matplotlib for tables and charts
* [madmom](https://pypi.org/project/madmom/) (Böck et al., 2016)
* librosa (McFee et al., 2015)
* mir_eval, to score the beat tracking (Raffel et al., 2014)
* (Optional) [1D-StateSpace](https://github.com/mjhydri/1D-StateSpace)
* Git/GitHub for the code and this README

---

## 4.  Methods

1. Load the audio files and the correct labels (tempo and beat times).
2. Run madmom and librosa on eachh song. Save the tempo estimationss and beat times to CSV files.
3. Score the tempo with two standard measures (Gouyon et al., 2006):
   Accuracy 1: the estimate is within 4% of the real tempo.
   Accuracy 2: the same as Accuracy 1, but also counts half, double, one third, or three times the real tempo as correct.
4. Score the beats (GTZAN only) with the F-measure from mir_eval. A beat counts as correct if it is within 70 milliseconds of a real beat.
5. Make a results table, a bar chart of results for each GTZAN genre, and a short discussion of where the tools do badly.

---

## 5. Timeline

| Week | Objective |
|------|-----------|
| 1 | Write this specification and set up the GitHub repository. 
| 2 | Install Python, madmom, and librosa. Load GTZAN and GiantSteps and their labels. 
| 3 | Write the code to score tempo (Accuracy 1 and 2) and beats (F-measure). |
| 4 | Run madmom and librosa on both datasets. |
| 5 |  Progress report: first results table in the README. |
| 6 | Make charts for each genre and look at the mistakes. (Optional: try 1D-StateSpace.) |
| 7 | Write the final report. 
-----

## 6. Roles

| Team member | Responsibilities |
|-------------|------------------|
| Sawyer Redpath | Coding, running tests, looking at results, and writing. 
---

## 7. Related Work

Early tempo estimation programs looked for repeating patterns in the audio (Scheirer, 1998; Klapuri et al., 2006). Gouyon et al. (2006) compared many of these programs on the same music and came up with the Accuracy 1 and Accuracy 2 scores used in this project. They found that guessing double or half the tempo was a common mistake. Gouyon and Dixon (2005) wrote an overview of how computers describe rhythm. Percival and Tzanetakis (2014) made a simple tempo method, which is part of the Marsyas software (Tzanetakis & Cook, 2000).

Newer work uses neural networks. Böck and Schedl (2011) used them for beat tracking, and Böck et al. (2015) used them to estimate tempo. This work is in the madmom library (Böck et al., 2016). Schreiber and Müller (2018) estimated tempo with a different kind of neural network. Heydari et al. (2021, 2022) made fast beat tracking methods, which are the basis of the 1D-StateSpace code. Beat tracking is usually scored with the F-measure, and the mir_eval library (Raffel et al., 2014) has code for it. The datasets in this project are GTZAN (Tzanetakis & Cook, 2002; Sturm, 2013) and GiantSteps (Knees et al., 2015).
---

## 8. Refferences

1. F. Gouyon, A. Klapurri, S. Dixon, M. Alonso, G. Tzanetakis, C. Uhle, and P. Cano, "An experimental comparison of audio tempo induction algorithms," *IEEE Transactions on Audio, Speech, and Language Processing*, vol. 14, no. 5, pp. 1832-1844, 2006.
2. G. Percival and G. Tzanetakis, "Streamlined tempop estimation based on autocorrelation and cross-correlation with pulses," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 22, no. 12, pp. 1765-1776, 2014.
3. S. Böck and M. Schedl, "Enhanced beat tracking with context-aware neural networks," in *Proc. International Conference on Digital Audio Effects (DAFx)*, 2011.
4. M. Heydari, M. McCallum, A. Ehmann, and Z. Duan, "A novel 1D state space for efficient music rhythmic analysis," in *Proc. IEEE ICASSP*, 2022.
5. M. Heydari, F. Cwitkowitz, and Z. Duan, "BeatNet: CRNN and particle filtering for online joint beat, downbeat and meter tracking," in *Proc. ISMIR*, 2021.
6. S. Böck, F. Korzeniowski, J. Schlüter, F. Krebs, and G. Widmer, "madmom: A new Python audio and music signal processing library," in *Proc. ACM International Conference on Multimedia*, pp. 1174-1178, 2016.
7. G. Tzanetakis and P. Cook, "MARSYAS: A framework for audio analysis," *Organised Sound*, vol. 4, no. 3, pp. 169-175, 2000.
8. G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," *IEEE Transactions on Speech and Audio Processing*, vol. 10, no. 5, pp. 293-302, 2002.
9. B. L. Sturm, "The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use," arXiv:1306.1461, 2013.
10. P. Knees, A. Faraldo, P. Herrera, R. Vogl, S. Böck, F. Hörschläger, and M. Le Goff, "Two data sets for tempo estimation and key detection in electronic dance music annotated from user corrections," in *Proc. ISMIR*, 2015.
11. E. D. Scheirer, "Tempo and beat analysis of acoustic musical signals," *Journal of the Acoustical Society of America*, vol. 103, no. 1, pp. 588-601, 1998.
12. A. P. Klapuri, A. J. Eronen, and J. T. Astola, "Analysis of the meter of acoustic musical signals," *IEEE Transactions on Audio, Speech, and Language Processing*, vol. 14, no. 1, pp. 342-355, 2006.
13. S. Böck, F. Krebs, and G. Widmer, "Accurate tempo estimation based on recurrent neural networks and resonating comb filters," in *Proc. ISMIR*, 2015.
14. H. Schreiber and M. Müller, "A single-step approach to musical tempo estimation using a convolutional neural network," in *Proc. ISMIR*, 2018.
15. F. Gouyon and S. Dixon, "A review of automatic rhythm description systems," *Computer Music Journal*, vol. 29, no. 1, pp. 34-54, 2005.
16. B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto, "librosa: Audio and music signal analysis in Python," in *Proc. Python in Science Conference (SciPy)*, 2015.
17. C. Raffel, B. McFee, E. J. Humphrey, J. Salamon, O. Nieto, D. Liang, and D. P. W. Ellis, "mir_eval: A transparent implementation of common MIR metrics," in *Proc. ISMIR*, 2014.


## Sawyer Redpath

### Objective 1: Estimate the tempo of songs and check how accurate it is

PI1 (basic):Load the GTZAN and GiantSteps audio and their real tempo labels.
PI2 (basic): Write code to score Accuracy 1 and Accuracy 2, and test it on a few small examples.
PI3 (expected): Run madmom and librosa on both datasets and save the tempo estimates to CSV files.
PI4 (expected): Compare the two tools in a results table, and make a bar chart of accuracy for each GTZAN genre.
PI5(advanced):* Count how many estimates are correct, double the real tempo, or half the real tempo, and explain why this happens.

### Objective 2: Track the beats in songs and check how accurate it is

PI1 (basic): Load the beat times from the GTZAN labels.
PI2 (basic): Write code to score the beats with the F-measure, and test it on a few small examples.
PI3 (expected): Run the madmom beat tracker on GTZAN and save the beat times to files.
PI4(expected): Run the librosa beat tracker on GTZAN, and compare the two tools in a results table.
PI5advanced): Run 1D-StateSpace on GTZAN and add it to the comparison.
