# Phosphobinder-SPT
A MATLAB pipeline that takes single-molecule tracks from TRACK-IT and converts it to be run through DC-MSS to classify each track by diffusion mode. The code then reports the unweighted dwell times for each cell in each class as well as the average weighted dwell times for each cell across movement classes.

## Requirements 
- TrackIt from the GebhardtLab: https://gitlab.com/GebhardtLab/TrackIt
- DC-MSS from kjaqaman: https://github.com/kjaqaman/DC-MSS
- MATLAB (developed and tested R2025b)

## Citations
Please be sure to cite the methods this code depends on 
-  TrackIt: Kuhn, T., Hettich, J., Davtyan, R. et al. Single molecule tracking and analysis framework including theory-predicted parameter settings. Sci Rep 11, 9465 (2021). https://doi.org/10.1038/s41598-021-88802-7
-  DC-MSS: Anthony R. Vega, Spencer A. Freeman, Sergio Grinstein, Khuloud Jaqaman, Multistep Track Segmentation and Motion Classification for Transient Mobility Analysis, Biophysical Journal 114, Issue 5, (2018). https://doi.org/10.1016/j.bpj.2018.01.012.

