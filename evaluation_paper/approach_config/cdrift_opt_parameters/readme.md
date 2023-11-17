Identifying the optimal parameters employed in techniques during Step 1
---


To find the optimal parameter configuration for each technique used in evaluation of Step 1,
we use the experimental framework proposed by [Adams et al.](https://github.com/cpitsch/cdrift-evaluation).
This framework tests several change point detection techniques with different parameter options and reports
various evaluation measures. 

We used this framework to test seven change point detection techniques on our data collection:
1. **ProcessGraphs**: Seeliger et al.~\cite{seeliger2017detecting} derives process graph features from an event log with the corresponding edge and node frequencies, using a sliding window to extract features. Change points are recognized if p-values from a statistical test fall below a threshold.
2. **EMD**: Brockhoff et al.~\cite{brockhoff2020time} use sliding windows where each trace becomes a local multi-activity feature. Earth Mover's Distance measures distribution differences between different windows. Change points are identified as local maxima in a graph.
3. **Adwin/J**: Martjushev et al.~\cite{martjushev2015change} address window size limitations in Bose et al.~\cite{bose2013dealing}. They introduce an adaptive window size, using recursive hypothesis tests on smaller windows near low p-values for precise drift location. High p-values lead to adaptive window growth, enabling segment skipping.
4. **Rinv**: Zheng et al.~\cite{zheng2017detecting} propose drift detection using a boolean relation matrix. Matrix entries show direct and eventual activity relations within cases. Drifts are identified by change point candidates. These are clustered using DBSCAN, with final change points found based on minimal centroid distance.
5. **Lcdd**: Lin et al.~\cite{lin2020lcdd} detect drifts by monitoring changes in directly-follows relations. They use two windows: a static complete window and a sliding detection window. The complete window size is determined based on local directly-follows completeness, ensuring all relations of the active process are included. A drift is reported when the two windows diverge concerning a directly-follows relation.
6. **Bose/J**: Bose et al.~\cite{bose2013dealing} propose activity pair-based features. Using a fixed sliding window, features are extracted locally or globally. Their importance is assessed using J-measure, which quantifies the goodness of a rule. Then, populations are compared using non-parametric tests, and drifts are identified based on the resulting p-values.
6. **ProDrift**: Maaradji et al.~\cite{maaradji2017detecting} convert traces to partial orders of activities (called "runs"). Runs emerge from ordered traces, handling concurrent activities. Using sliding windows, run populations are extracted and then compared using statistical tests.

Based on the best F1-score, we select the best parameter configuration for each technique, depicted in the table below.

![Table with obtained best paramters](/evaluation_paper/approach_config/cdrift_opt_parameters/evaluation_table_3_screenshot.PNG)

The ['results'](results) folder results contains obtained results and their analysis.
The ['project_modifications'](project_modifications) contains files that were modified or created in the original project in order to obtain the results.

The modifications of the initial repository (['cdrift'](https://github.com/cpitsch/cdrift-evaluation)) are stored in our adjusted repository (['cdrift_adj'](https://github.com/akprojectshub/cdrift_adj))

### References:
[Concept Drift Evaluation Framework by Adams et al. (cdrift)](https://github.com/cpitsch/cdrift-evaluation)
["Adjusted" Concept Drift Evaluation Framework (cdrift_adj)](https://github.com/cpitsch/cdrift-evaluation)

