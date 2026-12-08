function cellAnalysisResults = runFullDiffusionPipeline(batch, pixelSize_um, frameCycleTime_s, saveResults, outputDir, includeConcatenated, removeOutliers, cellsToAnalyze)
%RUNFULLDIFFUSIONPIPELINE Diffusion mode classification and lifetime analysis for TrackIt data.
%
%   cellAnalysisResults = runFullDiffusionPipeline(batch, pixelSize_um, frameCycleTime_s)
%   cellAnalysisResults = runFullDiffusionPipeline(batch, pixelSize_um, frameCycleTime_s, ...
%       saveResults, outputDir, includeConcatenated, removeOutliers, cellsToAnalyze)
%
%   Converts TrackIt tracks to u-track format, classifies track segments by
%   moment scaling spectrum (MSS) analysis, optionally removes tracks with
%   outlier diffusion coefficients, and computes track and segment
%   lifetimes for each diffusion mode.
%
%   Inputs
%     batch               TrackIt batch structure (one element per movie/cell)
%     pixelSize_um        Pixel size in μm (e.g. 0.107)
%     frameCycleTime_s    Frame cycle time in s (e.g. 0.050)
%     saveResults         Save results to .mat files (default: true)
%     outputDir           Output directory (default: pwd)
%     includeConcatenated Compute per-cell averages across cells (default: true)
%     removeOutliers      false (default), true (IQR method, 1.5x, per cell),
%                         or a struct with fields:
%                           enabled   - true/false (default: true)
%                           method    - 'iqr' (default), 'zscore',
%                                       'modified_zscore', or 'grubbs'
%                           threshold - IQR multiplier, z-score cutoff, or
%                                       Grubbs alpha (defaults: 1.5, 3.0, 0.05)
%                           perCell   - true for per-cell bounds, false for
%                                       global bounds (default: true)
%     cellsToAnalyze      Indices of cells to analyze (default: all)
%
%   Output
%     cellAnalysisResults Struct array with one element per cell in batch.
%                         Cells not in cellsToAnalyze have processingStatus
%                         'not_selected'. When includeConcatenated is true,
%                         cross-cell results are stored in
%                         cellAnalysisResults(1).concatenatedResults:
%                           <mode>.cellAvgSegmentLifetimes, .cellSegmentCounts,
%                             .cellIDs for each diffusion mode
%                           combinedICF.cellWeightedAverageTrackLifetime_seg,
%                             .cellIDs (segment-weighted immobile + confined +
%                             free track lifetime per cell)
%                           summary (cell counts and analysis metadata)
%
%   Diffusion coefficients are reported in μm²/s and lifetimes in s.
%
%   Requires basicTransientDiffusionAnalysisv1 on the MATLAB path.

%% Input validation
if nargin < 1
    error('Please provide the TrackIt batch data structure');
end

if nargin < 2 || isempty(pixelSize_um)
    error('pixelSize_um is required (e.g., 0.107 for typical TIRF setup)');
end

if nargin < 3 || isempty(frameCycleTime_s)
    error('frameCycleTime_s is required (e.g., 0.050 for 50ms frame time)');
end

if nargin < 4 || isempty(saveResults)
    saveResults = true;
end

if nargin < 5 || isempty(outputDir)
    outputDir = pwd;
end

if nargin < 6 || isempty(includeConcatenated)
    includeConcatenated = true;
end

if nargin < 7 || isempty(removeOutliers)
    removeOutliers = struct('enabled', false);
end

%% Outlier removal parameters
if islogical(removeOutliers) || isnumeric(removeOutliers)
    if removeOutliers
        outlierParams = struct();
        outlierParams.enabled = true;
        outlierParams.method = 'iqr';
        outlierParams.threshold = 1.5;
        outlierParams.perCell = true;
        removeOutliers = outlierParams;
    else
        removeOutliers = struct('enabled', false);
    end
elseif isstruct(removeOutliers)
    if ~isfield(removeOutliers, 'enabled')
        removeOutliers.enabled = true;
    end
    if removeOutliers.enabled
        if ~isfield(removeOutliers, 'method')
            removeOutliers.method = 'iqr';
        end
        if ~isfield(removeOutliers, 'threshold')
            switch removeOutliers.method
                case 'iqr'
                    removeOutliers.threshold = 1.5;
                case {'zscore', 'modified_zscore'}
                    removeOutliers.threshold = 3.0;
                case 'grubbs'
                    removeOutliers.threshold = 0.05; % significance level
                otherwise
                    removeOutliers.threshold = 1.5;
            end
        end
        if ~isfield(removeOutliers, 'perCell')
            removeOutliers.perCell = true;
        end
    end
else
    error('removeOutliers must be true/false or a struct with outlier parameters');
end

if nargin < 8 || isempty(cellsToAnalyze)
    cellsToAnalyze = 1:length(batch);
else
    if ~isnumeric(cellsToAnalyze) || any(cellsToAnalyze < 1) || any(cellsToAnalyze > length(batch))
        error('cellsToAnalyze must be a vector of valid cell indices (1 to %d)', length(batch));
    end
    cellsToAnalyze = unique(cellsToAnalyze(:))';
end

%% Initialize
fprintf('=== STARTING FULL DIFFUSION MODE CLASSIFICATION PIPELINE WITH OUTLIER DETECTION ===\n');
fprintf('Processing TrackIt batch: analyzing %d out of %d available movies/cells...\n', length(cellsToAnalyze), length(batch));
fprintf('Cell indices to analyze: [%s]\n', num2str(cellsToAnalyze));
fprintf('Pixel size: %.3f μm, Frame time: %.3f s\n', pixelSize_um, frameCycleTime_s);
fprintf('Analysis: MSS (≥20 frames) + F2F (≥5 frames) classification\n');

if removeOutliers.enabled
    fprintf('Outlier removal: ENABLED (%s method, threshold=%.2f, %s)\n', ...
        upper(removeOutliers.method), removeOutliers.threshold, ...
        ifelse(removeOutliers.perCell, 'per-cell', 'global'));
else
    fprintf('Outlier removal: DISABLED\n');
end

numCells = length(batch);
numCellsToAnalyze = length(cellsToAnalyze);

% One entry per cell in batch so that indices match the batch
cellAnalysisResults = repmat(struct(...
    'cellID', [], ...
    'numTracks', [], ...
    'movieInfo', [], ...
    'tracks_utrack', [], ...
    'transDiffAnalysisRes', [], ...
    'analysisResults', [], ...
    'modeLifetimes', [], ...
    'outlierAnalysis', [], ...
    'processingParameters', [], ...
    'processingStatus', 'not_selected'), numCells, 1);

processingParams = struct();
processingParams.pixelSize_um = pixelSize_um;
processingParams.frameCycleTime_s = frameCycleTime_s;
processingParams.analysisType = 'MSS_F2F_Classification';
processingParams.removeOutliers = removeOutliers;
processingParams.timestamp = datestr(now);
processingParams.cellsToAnalyze = cellsToAnalyze;

%% Step 1: Convert TrackIt tracks to u-track format
fprintf('\n--- STEP 1: CONVERTING TRACKIT DATA TO U-TRACK FORMAT ---\n');
for cellIdx = cellsToAnalyze
    try
        fprintf('Processing Cell/Movie %d/%d (index %d)...', find(cellsToAnalyze == cellIdx), numCellsToAnalyze, cellIdx);

        cellAnalysisResults(cellIdx).cellID = cellIdx;
        cellAnalysisResults(cellIdx).processingParameters = processingParams;

        if isfield(batch(cellIdx), 'movieInfo')
            cellAnalysisResults(cellIdx).movieInfo = batch(cellIdx).movieInfo;
        end

        tracks_utrack = convertTrackItToUTrackModeAnalysis(batch, cellIdx);

        if isempty(tracks_utrack)
            fprintf(' No tracks found.\n');
            cellAnalysisResults(cellIdx).processingStatus = 'no_tracks';
            continue;
        end

        cellAnalysisResults(cellIdx).tracks_utrack = tracks_utrack;
        cellAnalysisResults(cellIdx).numTracks = size(tracks_utrack, 1);

        fprintf(' %d tracks converted.\n', cellAnalysisResults(cellIdx).numTracks);
        cellAnalysisResults(cellIdx).processingStatus = 'tracks_converted';

    catch ME
        fprintf(' ERROR: %s\n', ME.message);
        cellAnalysisResults(cellIdx).processingStatus = 'error_step1';
        cellAnalysisResults(cellIdx).errorMessage = ME.message;
    end
end

%% Step 2: Transient diffusion analysis (MSS + F2F)
fprintf('\n--- STEP 2: RUNNING DIFFUSION MODE CLASSIFICATION ANALYSIS ---\n');
for cellIdx = cellsToAnalyze
    if ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'tracks_converted')
        continue;
    end

    try
        fprintf('Analyzing Cell/Movie %d/%d (index %d)...', find(cellsToAnalyze == cellIdx), numCellsToAnalyze, cellIdx);

        [transDiffAnalysisRes, errFlag] = basicTransientDiffusionAnalysisv1(...
            cellAnalysisResults(cellIdx).tracks_utrack, 2, 0, 95);

        if errFlag
            fprintf(' Analysis failed.\n');
            cellAnalysisResults(cellIdx).processingStatus = 'analysis_failed';
            continue;
        end

        cellAnalysisResults(cellIdx).transDiffAnalysisRes = transDiffAnalysisRes;
        fprintf(' Analysis complete (%d tracks analyzed).\n', length(transDiffAnalysisRes));
        cellAnalysisResults(cellIdx).processingStatus = 'analysis_complete';

    catch ME
        fprintf(' ERROR: %s\n', ME.message);
        cellAnalysisResults(cellIdx).processingStatus = 'error_step2';
        cellAnalysisResults(cellIdx).errorMessage = ME.message;
    end
end

%% Step 2.5: Remove diffusion coefficient outliers
if removeOutliers.enabled
    fprintf('\n--- STEP 2.5: REMOVING DIFFUSION COEFFICIENT OUTLIERS ---\n');
    cellAnalysisResults = removeDiffusionCoefficientOutliers(cellAnalysisResults, removeOutliers, pixelSize_um, frameCycleTime_s, cellsToAnalyze);
end

%% Step 3: Extract classification results in physical units
fprintf('\n--- STEP 3: EXTRACTING CLASSIFICATION RESULTS WITH UNIT CONVERSION ---\n');
for cellIdx = cellsToAnalyze
    if ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'analysis_complete') && ...
            ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'outliers_removed')
        continue;
    end

    try
        fprintf('Extracting results for Cell/Movie %d/%d (index %d)...', find(cellsToAnalyze == cellIdx), numCellsToAnalyze, cellIdx);

        analysisResults = extractClassificationResultsWithUnits(...
            cellAnalysisResults(cellIdx).transDiffAnalysisRes, pixelSize_um, frameCycleTime_s);

        cellAnalysisResults(cellIdx).analysisResults = analysisResults;

        fprintf(' Results extracted.\n');
        cellAnalysisResults(cellIdx).processingStatus = 'results_extracted';

    catch ME
        fprintf(' ERROR: %s\n', ME.message);
        cellAnalysisResults(cellIdx).processingStatus = 'error_step3';
        cellAnalysisResults(cellIdx).errorMessage = ME.message;
    end
end

%% Step 4: Mode-specific lifetimes
fprintf('\n--- STEP 4: COMPUTING MODE-SPECIFIC LIFETIMES ---\n');
for cellIdx = cellsToAnalyze
    if ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'results_extracted')
        continue;
    end

    try
        fprintf('Mode-specific lifetimes for Cell/Movie %d/%d (index %d)...', find(cellsToAnalyze == cellIdx), numCellsToAnalyze, cellIdx);

        cellAnalysisResults(cellIdx).modeLifetimes = computeModeLifetimes(...
            batch, cellIdx, cellAnalysisResults(cellIdx), frameCycleTime_s);

        fprintf(' Complete.\n');
        cellAnalysisResults(cellIdx).processingStatus = 'complete';

    catch ME
        fprintf(' ERROR: %s\n', ME.message);
        cellAnalysisResults(cellIdx).processingStatus = 'error_step4';
        cellAnalysisResults(cellIdx).errorMessage = ME.message;
    end
end

%% Step 5: Save results
if saveResults
    fprintf('\n--- STEP 5: SAVING RESULTS ---\n');

    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    timestamp = datestr(now, 'yyyymmdd_HHMMSS');
    resultsFile = fullfile(outputDir, sprintf('diffusionModeResults_%s.mat', timestamp));
    save(resultsFile, 'cellAnalysisResults');
    fprintf('Complete results saved to: %s\n', resultsFile);
end

%% Summary report
fprintf('\n=== PIPELINE SUMMARY ===\n');
generateDiffusionModeSummaryReportWithOutliers(cellAnalysisResults);

%% Step 6: Concatenated per-cell averages
if includeConcatenated
    fprintf('\n--- STEP 6: GENERATING CONCATENATED MODE-SPECIFIC AVERAGES ---\n');
    concatenatedResults = extractConcatenatedModeAverages(cellAnalysisResults, cellsToAnalyze);

    cellAnalysisResults(1).concatenatedResults = concatenatedResults;

    if saveResults
        concatenatedFile = fullfile(outputDir, sprintf('concatenatedModeResults_%s.mat', timestamp));
        save(concatenatedFile, 'concatenatedResults');
        fprintf('Concatenated mode results saved to: %s\n', concatenatedFile);
    end
end

fprintf('\n=== DIFFUSION MODE CLASSIFICATION PIPELINE COMPLETE ===\n');
fprintf('All diffusion coefficients are in μm²/s\n');
fprintf('All lifetimes are in seconds\n');
if removeOutliers.enabled
    fprintf('*** DIFFUSION COEFFICIENT OUTLIERS REMOVED ***\n');
end

end

%% ========================================================================
%  Outlier removal
%  ========================================================================

function cellAnalysisResults = removeDiffusionCoefficientOutliers(cellAnalysisResults, outlierParams, pixelSize_um, frameCycleTime_s, cellsToAnalyze)
%REMOVEDIFFUSIONCOEFFICIENTOUTLIERS Remove tracks with outlier diffusion coefficients.

fprintf('Outlier detection method: %s (threshold=%.2f, %s analysis)\n', ...
    upper(outlierParams.method), outlierParams.threshold, ...
    ifelse(outlierParams.perCell, 'per-cell', 'global'));

diffusion_conversion = (pixelSize_um^2) / frameCycleTime_s; % pixels²/frame -> μm²/s

totalTracksOriginal = 0;
totalTracksAfterOutlierRemoval = 0;
totalOutliersRemoved = 0;

if ~outlierParams.perCell
    fprintf('Collecting all diffusion coefficients for global outlier detection...\n');
    allDiffCoeffs = [];

    for cellIdx = cellsToAnalyze
        if strcmp(cellAnalysisResults(cellIdx).processingStatus, 'analysis_complete')
            cellDiffCoeffs = extractCellDiffusionCoefficients(cellAnalysisResults(cellIdx).transDiffAnalysisRes);
            allDiffCoeffs = [allDiffCoeffs; cellDiffCoeffs];
        end
    end

    allDiffCoeffs_um2per_s = allDiffCoeffs * diffusion_conversion;
    [globalLowerBound, globalUpperBound] = calculateOutlierBounds(allDiffCoeffs_um2per_s, outlierParams);

    fprintf('Global outlier bounds: %.4e to %.4e μm²/s\n', globalLowerBound, globalUpperBound);
end

for cellIdx = cellsToAnalyze
    if ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'analysis_complete')
        continue;
    end

    fprintf('  Outlier detection for Cell %d...', cellIdx);

    transDiffRes = cellAnalysisResults(cellIdx).transDiffAnalysisRes;
    originalNumTracks = length(transDiffRes);
    totalTracksOriginal = totalTracksOriginal + originalNumTracks;

    if originalNumTracks == 0
        fprintf(' No tracks to analyze.\n');
        continue;
    end

    [cellDiffCoeffs, validTrackIndices] = extractCellDiffusionCoefficients(transDiffRes);

    if isempty(cellDiffCoeffs)
        fprintf(' No valid diffusion coefficients found.\n');
        cellAnalysisResults(cellIdx).processingStatus = 'no_valid_diff_coeffs';
        continue;
    end

    cellDiffCoeffs_um2per_s = cellDiffCoeffs * diffusion_conversion;

    if outlierParams.perCell
        [lowerBound, upperBound] = calculateOutlierBounds(cellDiffCoeffs_um2per_s, outlierParams);
    else
        lowerBound = globalLowerBound;
        upperBound = globalUpperBound;
    end

    outlierIndices = (cellDiffCoeffs_um2per_s < lowerBound) | (cellDiffCoeffs_um2per_s > upperBound);
    keepIndices = ~outlierIndices;
    numOutliers = sum(outlierIndices);
    numKept = sum(keepIndices);

    totalOutliersRemoved = totalOutliersRemoved + numOutliers;
    totalTracksAfterOutlierRemoval = totalTracksAfterOutlierRemoval + numKept;

    fprintf(' %d outliers removed, %d tracks kept (%.1f%% removed)\n', ...
        numOutliers, numKept, 100*numOutliers/originalNumTracks);

    if numKept > 0
        keptTrackIndices = validTrackIndices(keepIndices);

        cellAnalysisResults(cellIdx).transDiffAnalysisRes = transDiffRes(keptTrackIndices);
        cellAnalysisResults(cellIdx).numTracks = numKept;

        if ~isempty(cellAnalysisResults(cellIdx).tracks_utrack)
            cellAnalysisResults(cellIdx).tracks_utrack = ...
                cellAnalysisResults(cellIdx).tracks_utrack(keptTrackIndices, :);
        end

        cellAnalysisResults(cellIdx).processingStatus = 'outliers_removed';

        cellAnalysisResults(cellIdx).outlierAnalysis = struct();
        cellAnalysisResults(cellIdx).outlierAnalysis.method = outlierParams.method;
        cellAnalysisResults(cellIdx).outlierAnalysis.threshold = outlierParams.threshold;
        cellAnalysisResults(cellIdx).outlierAnalysis.perCell = outlierParams.perCell;
        cellAnalysisResults(cellIdx).outlierAnalysis.originalTracks = originalNumTracks;
        cellAnalysisResults(cellIdx).outlierAnalysis.tracksAfterRemoval = numKept;
        cellAnalysisResults(cellIdx).outlierAnalysis.outliersRemoved = numOutliers;
        cellAnalysisResults(cellIdx).outlierAnalysis.removalPercentage = 100*numOutliers/originalNumTracks;
        cellAnalysisResults(cellIdx).outlierAnalysis.lowerBound_um2per_s = lowerBound;
        cellAnalysisResults(cellIdx).outlierAnalysis.upperBound_um2per_s = upperBound;
        cellAnalysisResults(cellIdx).outlierAnalysis.outlierDiffCoeffs_um2per_s = cellDiffCoeffs_um2per_s(outlierIndices);
        cellAnalysisResults(cellIdx).outlierAnalysis.keptDiffCoeffs_um2per_s = cellDiffCoeffs_um2per_s(keepIndices);
    else
        cellAnalysisResults(cellIdx).transDiffAnalysisRes = [];
        cellAnalysisResults(cellIdx).numTracks = 0;
        cellAnalysisResults(cellIdx).processingStatus = 'no_tracks_after_outlier_removal';

        cellAnalysisResults(cellIdx).outlierAnalysis = struct();
        cellAnalysisResults(cellIdx).outlierAnalysis.originalTracks = originalNumTracks;
        cellAnalysisResults(cellIdx).outlierAnalysis.tracksAfterRemoval = 0;
        cellAnalysisResults(cellIdx).outlierAnalysis.outliersRemoved = originalNumTracks;
        cellAnalysisResults(cellIdx).outlierAnalysis.removalPercentage = 100;
    end
end

fprintf('\n=== OUTLIER REMOVAL SUMMARY ===\n');
fprintf('Original tracks: %d\n', totalTracksOriginal);
fprintf('Outliers removed: %d\n', totalOutliersRemoved);
fprintf('Tracks after outlier removal: %d\n', totalTracksAfterOutlierRemoval);
fprintf('Overall outlier removal: %.1f%%\n', 100*totalOutliersRemoved/max(totalTracksOriginal,1));

end

function [diffCoeffs, trackIndices] = extractCellDiffusionCoefficients(transDiffAnalysisRes)
%EXTRACTCELLDIFFUSIONCOEFFICIENTS Mean MSS diffusion coefficient for each track.
%   Tracks without a valid (positive, non-NaN) coefficient are skipped;
%   trackIndices gives the index of each returned track in transDiffAnalysisRes.

diffCoeffs = [];
trackIndices = [];

for iTrack = 1:length(transDiffAnalysisRes)
    trackDiffCoeffs = [];

    if isfield(transDiffAnalysisRes(iTrack), 'segmentClass') && ...
            ~isempty(transDiffAnalysisRes(iTrack).segmentClass)

        segmentClass = transDiffAnalysisRes(iTrack).segmentClass;

        if isstruct(segmentClass)
            for iSegment = 1:length(segmentClass)
                if isfield(segmentClass(iSegment), 'momentScalingSpectrum') && ...
                        ~isempty(segmentClass(iSegment).momentScalingSpectrum)

                    d = segmentClass(iSegment).momentScalingSpectrum(:, 19); % diffusion coefficient
                    trackDiffCoeffs = [trackDiffCoeffs; d(~isnan(d) & d > 0)];
                end
            end
        end
    end

    if ~isempty(trackDiffCoeffs)
        diffCoeffs = [diffCoeffs; mean(trackDiffCoeffs)];
        trackIndices = [trackIndices; iTrack];
    end
end

end

function [lowerBound, upperBound] = calculateOutlierBounds(data, outlierParams)
%CALCULATEOUTLIERBOUNDS Outlier bounds for positive data using the given method.

data = data(isfinite(data) & data > 0);

if isempty(data)
    lowerBound = -Inf;
    upperBound = Inf;
    return;
end

switch lower(outlierParams.method)
    case 'iqr'
        Q1 = prctile(data, 25);
        Q3 = prctile(data, 75);
        IQR = Q3 - Q1;
        lowerBound = Q1 - outlierParams.threshold * IQR;
        upperBound = Q3 + outlierParams.threshold * IQR;

    case 'zscore'
        meanVal = mean(data);
        stdVal = std(data);
        lowerBound = meanVal - outlierParams.threshold * stdVal;
        upperBound = meanVal + outlierParams.threshold * stdVal;

    case 'modified_zscore'
        % Iglewicz-Hoaglin modified z-score based on the median absolute deviation
        medianVal = median(data);
        madVal = median(abs(data - medianVal));
        modifiedZScores = 0.6745 * (data - medianVal) / madVal;
        lowerBound = min(data(abs(modifiedZScores) <= outlierParams.threshold));
        upperBound = max(data(abs(modifiedZScores) <= outlierParams.threshold));

    case 'grubbs'
        % Single-pass two-sided Grubbs critical value; threshold is alpha
        meanVal = mean(data);
        stdVal = std(data);
        n = length(data);
        t_critical = tinv(1 - outlierParams.threshold/(2*n), n-2);
        G_critical = ((n-1)/sqrt(n)) * sqrt(t_critical^2/(n-2+t_critical^2));

        lowerBound = meanVal - G_critical * stdVal;
        upperBound = meanVal + G_critical * stdVal;

    otherwise
        error('Unknown outlier detection method: %s', outlierParams.method);
end

% Diffusion coefficients cannot be negative
lowerBound = max(lowerBound, 0);

end

%% ========================================================================
%  Mode lifetimes and reporting
%  ========================================================================

function modeLifetimes = computeModeLifetimes(batch, cellIdx, cellResults, frameCycleTime_s)
%COMPUTEMODELIFETIMES Track and segment lifetimes for each diffusion mode.
%   Track lifetimes come from batch(cellIdx).results.trackLengths for the
%   tracks that contain a segment of that mode. Segment lifetimes come from
%   the MSS-classified segments themselves.

modeLifetimes = struct();
classifications = {'immobile', 'confined', 'free', 'directed', 'unclassified'};

if isfield(batch(cellIdx), 'results') && isfield(batch(cellIdx).results, 'trackLengths')
    allTrackLengths_frames = batch(cellIdx).results.trackLengths;
    allTrackLifetimes_seconds = allTrackLengths_frames * frameCycleTime_s;
else
    modeLifetimes.status = 'no_track_lengths';
    return;
end

outlierRemovalApplied = isfield(cellResults.outlierAnalysis, 'outliersRemoved') && ...
    cellResults.outlierAnalysis.outliersRemoved > 0;

if outlierRemovalApplied
    modeLifetimes.outlierRemovalApplied = true;
    modeLifetimes.outlierStats = cellResults.outlierAnalysis;
    fprintf(' (Note: Outlier removal applied - using available track data)');
else
    modeLifetimes.outlierRemovalApplied = false;
end

analysisResults = cellResults.analysisResults;

for iMode = 1:length(classifications)
    modeName = classifications{iMode};
    modeData = analysisResults.(modeName);

    modeLifetimes.(modeName) = struct();

    if modeData.count > 0
        trackIndices = unique(modeData.trackIndices);

        if length(trackIndices) <= length(allTrackLifetimes_seconds)
            modeTrackLifetimes = allTrackLifetimes_seconds(trackIndices);
        else
            modeTrackLifetimes = modeData.segmentLengths_seconds;
            fprintf(' (using segment lifetimes as fallback)');
        end

        modeLifetimes.(modeName).trackLifetimes_seconds = modeTrackLifetimes;
        modeLifetimes.(modeName).numTracks = length(modeTrackLifetimes);
        modeLifetimes.(modeName).meanLifetime_seconds = mean(modeTrackLifetimes);
        modeLifetimes.(modeName).medianLifetime_seconds = median(modeTrackLifetimes);
        modeLifetimes.(modeName).stdLifetime_seconds = std(modeTrackLifetimes);

        modeLifetimes.(modeName).segmentLifetimes_seconds = modeData.segmentLengths_seconds;
        modeLifetimes.(modeName).meanSegmentLifetime_seconds = mean(modeData.segmentLengths_seconds);
        modeLifetimes.(modeName).diffCoeffs_um2per_s = modeData.diffCoeffs_um2per_s;
        modeLifetimes.(modeName).meanDiffCoeff_um2per_s = mean(modeData.diffCoeffs_um2per_s(~isnan(modeData.diffCoeffs_um2per_s)));
    else
        modeLifetimes.(modeName).numTracks = 0;
        modeLifetimes.(modeName).trackLifetimes_seconds = [];
        modeLifetimes.(modeName).meanLifetime_seconds = NaN;
    end
end

modeLifetimes.summary.totalTracks = length(allTrackLifetimes_seconds);
modeLifetimes.summary.frameCycleTime_s = frameCycleTime_s;
modeLifetimes.status = 'complete';

end

function generateDiffusionModeSummaryReportWithOutliers(cellAnalysisResults)
%GENERATEDIFFUSIONMODESUMMARYREPORTWITHOUTLIERS Print a summary of all cells, including outlier statistics.

numCells = length(cellAnalysisResults);
classifications = {'immobile', 'confined', 'free', 'directed', 'unclassified'};

statusList = {};
statusCounts = [];
totalTracks = 0;
totalSegments = 0;
totalOutliersRemoved = 0;
totalOriginalTracks = 0;
cellsWithOutlierRemoval = 0;

grandTotalCounts = zeros(1, length(classifications));
grandTotalTracks = zeros(1, length(classifications));
allDiffCoeffs = struct();
allLifetimes = struct();
allSegmentLifetimes = struct();

for i = 1:length(classifications)
    allDiffCoeffs.(classifications{i}) = [];
    allLifetimes.(classifications{i}) = [];
    allSegmentLifetimes.(classifications{i}) = [];
end

for cellIdx = 1:numCells
    status = cellAnalysisResults(cellIdx).processingStatus;

    statusIdx = find(strcmp(statusList, status));
    if isempty(statusIdx)
        statusList{end+1} = status;
        statusCounts(end+1) = 1;
    else
        statusCounts(statusIdx) = statusCounts(statusIdx) + 1;
    end

    if isfield(cellAnalysisResults(cellIdx).outlierAnalysis, 'originalTracks')
        cellsWithOutlierRemoval = cellsWithOutlierRemoval + 1;
        totalOriginalTracks = totalOriginalTracks + cellAnalysisResults(cellIdx).outlierAnalysis.originalTracks;
        totalOutliersRemoved = totalOutliersRemoved + cellAnalysisResults(cellIdx).outlierAnalysis.outliersRemoved;
    end

    if strcmp(status, 'complete')
        totalTracks = totalTracks + cellAnalysisResults(cellIdx).numTracks;

        results = cellAnalysisResults(cellIdx).analysisResults;
        totalSegments = totalSegments + results.summary.totalSegments;
        grandTotalCounts = grandTotalCounts + results.summary.averages.counts;

        modeData = cellAnalysisResults(cellIdx).modeLifetimes;

        for i = 1:length(classifications)
            classType = classifications{i};
            if isfield(modeData, classType) && isfield(modeData.(classType), 'numTracks') && modeData.(classType).numTracks > 0
                allLifetimes.(classType) = [allLifetimes.(classType); ...
                    modeData.(classType).trackLifetimes_seconds];

                allSegmentLifetimes.(classType) = [allSegmentLifetimes.(classType); ...
                    modeData.(classType).segmentLifetimes_seconds];

                validDiffCoeffs = modeData.(classType).diffCoeffs_um2per_s(~isnan(modeData.(classType).diffCoeffs_um2per_s));
                allDiffCoeffs.(classType) = [allDiffCoeffs.(classType); validDiffCoeffs];

                grandTotalTracks(i) = grandTotalTracks(i) + modeData.(classType).numTracks;
            end
        end
    end
end

fprintf('=== DIFFUSION MODE CLASSIFICATION ANALYSIS SUMMARY WITH OUTLIER REMOVAL ===\n');
fprintf('Total movies/cells processed: %d\n', numCells);

fprintf('\nProcessing Status Summary:\n');
for i = 1:length(statusList)
    fprintf('  %s: %d cells\n', statusList{i}, statusCounts(i));
end

if cellsWithOutlierRemoval > 0
    fprintf('\n=== OUTLIER REMOVAL SUMMARY ===\n');
    fprintf('Cells with outlier removal applied: %d\n', cellsWithOutlierRemoval);
    fprintf('Original tracks (before outlier removal): %d\n', totalOriginalTracks);
    fprintf('Outliers removed: %d\n', totalOutliersRemoved);
    fprintf('Tracks after outlier removal: %d\n', totalOriginalTracks - totalOutliersRemoved);
    fprintf('Overall outlier removal: %.1f%%\n', 100*totalOutliersRemoved/max(totalOriginalTracks,1));
else
    fprintf('\n*** NO OUTLIER REMOVAL APPLIED ***\n');
end

completedCells = sum(strcmp(statusList, 'complete') .* statusCounts);

if completedCells > 0
    fprintf('\nSuccessfully completed: %d/%d cells (%.1f%%)\n', ...
        completedCells, numCells, (completedCells/numCells)*100);
    fprintf('Total tracks analyzed: %d\n', totalTracks);
    fprintf('Total track segments classified: %d\n', totalSegments);

    if totalSegments > 0
        fprintf('\n=== COMPREHENSIVE DIFFUSION MODE ANALYSIS (OUTLIERS REMOVED) ===\n');
        fprintf('%-12s %8s %8s %15s %15s %15s\n', ...
            'Mode', 'Segments', 'Tracks', 'AvgD(μm²/s)', 'TrackLife(s)', 'Seg_Life(s)');
        fprintf('%-12s %8s %8s %15s %15s %15s\n', ...
            '----', '--------', '------', '-------------', '-------------', '-----------');

        for i = 1:length(classifications)
            classType = classifications{i};
            segmentCount = grandTotalCounts(i);
            trackCount = grandTotalTracks(i);

            if segmentCount > 0
                if ~isempty(allDiffCoeffs.(classType))
                    avgDiffCoeff = mean(allDiffCoeffs.(classType));
                else
                    avgDiffCoeff = NaN;
                end

                if isempty(allLifetimes.(classType))
                    avgTrackLife = NaN;
                else
                    avgTrackLife = mean(allLifetimes.(classType));
                end

                if ~isempty(allSegmentLifetimes.(classType))
                    avgSegmentLife = mean(allSegmentLifetimes.(classType));
                else
                    avgSegmentLife = NaN;
                end

                fprintf('%-12s %8d %8d %15.4e %15.3f %15.3f\n', ...
                    upper(classType), segmentCount, trackCount, ...
                    avgDiffCoeff, avgTrackLife, avgSegmentLife);
            else
                fprintf('%-12s %8d %8d %15s %15s %15s\n', ...
                    upper(classType), segmentCount, trackCount, 'N/A', 'N/A', 'N/A');
            end
        end

        fprintf('\n=== POPULATION FRACTIONS (AFTER OUTLIER REMOVAL) ===\n');
        fprintf('Based on track segments:\n');
        for i = 1:length(classifications)
            fraction = grandTotalCounts(i) / sum(grandTotalCounts) * 100;
            fprintf('  %s: %.1f%% (%d/%d segments)\n', ...
                upper(classifications{i}), fraction, grandTotalCounts(i), sum(grandTotalCounts));
        end
    end
end

end

%% ========================================================================
%  Track conversion and classification extraction
%  ========================================================================

function tracks_utrack = convertTrackItToUTrackModeAnalysis(batch, movieIdx)
%CONVERTTRACKITTOUTRACKMODEANALYSIS Convert TrackIt tracks to a u-track tracksFinal matrix.
%   Each row is one track; each frame occupies 8 columns
%   [x y z amp dx dy dz damp]. Gap frames are NaN.

if ~isfield(batch(movieIdx), 'results') || ...
        ~isfield(batch(movieIdx).results, 'tracks') || ...
        isempty(batch(movieIdx).results.tracks)
    tracks_utrack = [];
    return;
end

trackit_tracks = batch(movieIdx).results.tracks;
nTracks = length(trackit_tracks);

if nTracks == 0
    tracks_utrack = [];
    return;
end

if isfield(batch(movieIdx), 'movieInfo') && isfield(batch(movieIdx).movieInfo, 'frames')
    nFrames = batch(movieIdx).movieInfo.frames;
else
    maxFrame = 0;
    for i = 1:nTracks
        if ~isempty(trackit_tracks{i})
            maxFrame = max(maxFrame, max(trackit_tracks{i}(:,1)));
        end
    end
    nFrames = maxFrame;
end

nCols = 8 * nFrames;
tracks_utrack = NaN(nTracks, nCols);

for trackIdx = 1:nTracks
    curTrack = trackit_tracks{trackIdx};

    if isempty(curTrack)
        continue;
    end

    % TrackIt columns: frame, x, y, [amplitude]
    frameNumbers = curTrack(:, 1);
    xCoords = curTrack(:, 2);
    yCoords = curTrack(:, 3);

    if size(curTrack, 2) >= 4
        amplitudes = curTrack(:, 4);
    else
        amplitudes = ones(size(xCoords));
    end

    for spotIdx = 1:length(frameNumbers)
        frameNum = frameNumbers(spotIdx);
        baseCol = (frameNum - 1) * 8;

        tracks_utrack(trackIdx, baseCol + 1) = xCoords(spotIdx);
        tracks_utrack(trackIdx, baseCol + 2) = yCoords(spotIdx);
        tracks_utrack(trackIdx, baseCol + 3) = 0;
        tracks_utrack(trackIdx, baseCol + 4) = amplitudes(spotIdx);
        tracks_utrack(trackIdx, baseCol + 5) = 0.1; % placeholder uncertainties
        tracks_utrack(trackIdx, baseCol + 6) = 0.1;
        tracks_utrack(trackIdx, baseCol + 7) = 0.1;
        tracks_utrack(trackIdx, baseCol + 8) = 0.1;
    end
end

validTracks = ~all(isnan(tracks_utrack), 2);
tracks_utrack = tracks_utrack(validTracks, :);

end

function analysisResults = extractClassificationResultsWithUnits(transDiffAnalysisRes, pixelSize_um, frameCycleTime_s)
%EXTRACTCLASSIFICATIONRESULTSWITHUNITS Collect MSS-classified segments by mode, in μm²/s and s.

diffusion_conversion = (pixelSize_um^2) / frameCycleTime_s; % pixels²/frame -> μm²/s

analysisResults = struct();

% MSS classification codes: 0 = immobile, 1 = confined, 2 = free, 3 = directed
classifications = {'immobile', 'confined', 'free', 'directed', 'unclassified'};
classValues = [0, 1, 2, 3, NaN];

allClassifications = [];
allMSSSlopes = [];
allDiffCoeffs_pixels = [];
allTrackIndices = [];
allSegmentLengths = [];

numTracks = length(transDiffAnalysisRes);

for iTrack = 1:numTracks
    if isfield(transDiffAnalysisRes(iTrack), 'segmentClass') && ...
            ~isempty(transDiffAnalysisRes(iTrack).segmentClass)

        segmentClass = transDiffAnalysisRes(iTrack).segmentClass;

        if isstruct(segmentClass)
            for iSegment = 1:length(segmentClass)
                if isfield(segmentClass(iSegment), 'momentScalingSpectrum') && ...
                        ~isempty(segmentClass(iSegment).momentScalingSpectrum)

                    % MSS columns: 1 start frame, 2 end frame, 3 classification,
                    % 4 MSS slope, 19 diffusion coefficient (pixels²/frame)
                    mssData = segmentClass(iSegment).momentScalingSpectrum;
                    mssData = mssData(~isnan(mssData(:, 3)), :);
                    if isempty(mssData)
                        continue;
                    end

                    allClassifications = [allClassifications; mssData(:, 3)];
                    allMSSSlopes = [allMSSSlopes; mssData(:, 4)];
                    allDiffCoeffs_pixels = [allDiffCoeffs_pixels; mssData(:, 19)];
                    allTrackIndices = [allTrackIndices; repmat(iTrack, size(mssData, 1), 1)];
                    allSegmentLengths = [allSegmentLengths; mssData(:, 2) - mssData(:, 1) + 1];
                end
            end
        end
    end
end

allDiffCoeffs_um2per_s = allDiffCoeffs_pixels * diffusion_conversion;

counts = zeros(1, length(classifications));
avgMSSSlopes = NaN(1, length(classifications));
stdMSSSlopes = NaN(1, length(classifications));
avgDiffCoeffs = NaN(1, length(classifications));
stdDiffCoeffs = NaN(1, length(classifications));
avgSegmentLengths = NaN(1, length(classifications));

for iClass = 1:length(classifications)
    classType = classifications{iClass};
    classValue = classValues(iClass);

    if isnan(classValue)
        classIndices = isnan(allClassifications);
    else
        classIndices = (allClassifications == classValue);
    end

    count = sum(classIndices);
    counts(iClass) = count;

    mssSlopes = allMSSSlopes(classIndices);
    diffCoeffs = allDiffCoeffs_um2per_s(classIndices);
    segmentLengths = allSegmentLengths(classIndices);
    trackIndices = allTrackIndices(classIndices);

    analysisResults.(classType).count = count;
    analysisResults.(classType).mssSlopes = mssSlopes;
    analysisResults.(classType).diffCoeffs_um2per_s = diffCoeffs;
    analysisResults.(classType).segmentLengths_frames = segmentLengths;
    analysisResults.(classType).segmentLengths_seconds = segmentLengths * frameCycleTime_s;
    analysisResults.(classType).trackIndices = trackIndices;

    if count > 0
        validMSSSlopes = mssSlopes(~isnan(mssSlopes));
        validDiffCoeffs = diffCoeffs(~isnan(diffCoeffs));
        validSegmentLengths = segmentLengths(~isnan(segmentLengths));

        if ~isempty(validMSSSlopes)
            avgMSSSlopes(iClass) = mean(validMSSSlopes);
            stdMSSSlopes(iClass) = std(validMSSSlopes);
        end

        if ~isempty(validDiffCoeffs)
            avgDiffCoeffs(iClass) = mean(validDiffCoeffs);
            stdDiffCoeffs(iClass) = std(validDiffCoeffs);
        end

        if ~isempty(validSegmentLengths)
            avgSegmentLengths(iClass) = mean(validSegmentLengths);
        end
    end
end

analysisResults.summary.totalSegments = length(allClassifications);
analysisResults.summary.totalAnalyzedTracks = numTracks;
analysisResults.summary.units.diffusionCoefficient = 'μm²/s';
analysisResults.summary.units.segmentLength = 'frames and seconds';
analysisResults.summary.units.time = 'seconds';

analysisResults.summary.processingParams.pixelSize_um = pixelSize_um;
analysisResults.summary.processingParams.frameCycleTime_s = frameCycleTime_s;
analysisResults.summary.processingParams.diffusion_conversion = diffusion_conversion;

analysisResults.summary.averages = struct();
analysisResults.summary.averages.classificationTypes = classifications;
analysisResults.summary.averages.counts = counts;
analysisResults.summary.averages.avgMSSSlopes = avgMSSSlopes;
analysisResults.summary.averages.stdMSSSlopes = stdMSSSlopes;
analysisResults.summary.averages.avgDiffCoeffs_um2per_s = avgDiffCoeffs;
analysisResults.summary.averages.stdDiffCoeffs_um2per_s = stdDiffCoeffs;
analysisResults.summary.averages.avgSegmentLengths_frames = avgSegmentLengths;
analysisResults.summary.averages.avgSegmentLengths_seconds = avgSegmentLengths * frameCycleTime_s;

end

%% ========================================================================
%  Cross-cell averages
%  ========================================================================

function concatenatedResults = extractConcatenatedModeAverages(cellAnalysisResults, cellsToAnalyze)
%EXTRACTCONCATENATEDMODEAVERAGES Per-cell segment lifetimes for each diffusion mode.
%   For each mode, stores every cell's mean segment lifetime, segment count
%   and cell ID (cells with no tracks in that mode are left out).
%   combinedICF stores every cell's immobile + confined + free (ICF) track
%   lifetime: the three mode means weighted by their segment counts.

classifications = {'immobile', 'confined', 'free', 'directed', 'unclassified'};
icfModes = {'immobile', 'confined', 'free'};

concatenatedResults = struct();
for i = 1:length(classifications)
    concatenatedResults.(classifications{i}) = struct( ...
        'cellAvgSegmentLifetimes', [], 'cellSegmentCounts', [], 'cellIDs', []);
end
concatenatedResults.combinedICF = struct('cellWeightedAverageTrackLifetime_seg', [], 'cellIDs', []);

validCellCount = 0;

for cellIdx = cellsToAnalyze
    if ~strcmp(cellAnalysisResults(cellIdx).processingStatus, 'complete')
        continue;
    end
    validCellCount = validCellCount + 1;

    modeData = cellAnalysisResults(cellIdx).modeLifetimes;
    if ~strcmp(modeData.status, 'complete')
        continue;
    end

    icfSegmentCounts = [];
    icfMeanLifetimes = [];

    for i = 1:length(classifications)
        modeName = classifications{i};
        if modeData.(modeName).numTracks == 0
            continue;
        end

        numSegments = length(modeData.(modeName).segmentLifetimes_seconds);

        m = concatenatedResults.(modeName);
        m.cellAvgSegmentLifetimes(end+1, 1) = modeData.(modeName).meanSegmentLifetime_seconds;
        m.cellSegmentCounts(end+1, 1) = numSegments;
        m.cellIDs(end+1, 1) = cellIdx;
        concatenatedResults.(modeName) = m;

        if any(strcmp(modeName, icfModes))
            icfSegmentCounts = [icfSegmentCounts; numSegments];
            icfMeanLifetimes = [icfMeanLifetimes; modeData.(modeName).meanLifetime_seconds];
        end
    end

    if ~isempty(icfMeanLifetimes)
        totalICFSegments = sum(icfSegmentCounts);
        if totalICFSegments > 0
            segmentWeights = icfSegmentCounts / totalICFSegments;
            cellWeightedAvgICF_seg = sum(segmentWeights .* icfMeanLifetimes);
        else
            cellWeightedAvgICF_seg = NaN;
        end

        concatenatedResults.combinedICF.cellWeightedAverageTrackLifetime_seg(end+1, 1) = cellWeightedAvgICF_seg;
        concatenatedResults.combinedICF.cellIDs(end+1, 1) = cellIdx;
    end
end

concatenatedResults.summary.totalValidCells = validCellCount;
concatenatedResults.summary.totalCells = length(cellAnalysisResults);
concatenatedResults.summary.analysisType = 'Mode-specific diffusion analysis';
concatenatedResults.summary.classifications = classifications;

fprintf('\n=== CONCATENATED MODE-SPECIFIC RESULTS ===\n');
fprintf('Valid cells: %d/%d\n', validCellCount, length(cellAnalysisResults));
fprintf('\n%-12s %8s %10s %15s\n', 'Mode', 'Cells', 'Segments', 'AvgSegLife(s)');
fprintf('%-12s %8s %10s %15s\n', '----', '-----', '--------', '-------------');

for i = 1:length(classifications)
    m = concatenatedResults.(classifications{i});
    if ~isempty(m.cellIDs)
        fprintf('%-12s %8d %10d %15.3f\n', upper(classifications{i}), ...
            length(m.cellIDs), sum(m.cellSegmentCounts), mean(m.cellAvgSegmentLifetimes));
    else
        fprintf('%-12s %8d %10d %15s\n', upper(classifications{i}), 0, 0, 'N/A');
    end
end

icfLifetimes = concatenatedResults.combinedICF.cellWeightedAverageTrackLifetime_seg;
if ~isempty(icfLifetimes)
    fprintf('\n=== COMBINED ICF (Immobile+Confined+Free) TRACK LIFETIME, SEGMENT-WEIGHTED ===\n');
    fprintf('Cells with ICF tracks: %d\n', length(icfLifetimes));
    fprintf('  Mean ± SD: %.3f ± %.3f seconds\n', mean(icfLifetimes), std(icfLifetimes));
    fprintf('  Median: %.3f seconds\n', median(icfLifetimes));
    fprintf('  Range: [%.3f, %.3f] seconds\n', min(icfLifetimes), max(icfLifetimes));
else
    fprintf('\n=== COMBINED ICF METRICS ===\n');
    fprintf('No cells with ICF (Immobile+Confined+Free) tracks found.\n');
end

fprintf('\n');

end

%% ========================================================================
%  Utilities
%  ========================================================================

function result = ifelse(condition, trueVal, falseVal)
%IFELSE Inline conditional.
if condition
    result = trueVal;
else
    result = falseVal;
end
end
