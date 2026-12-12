param(
    [datetime]$TrainingDeadline = [datetime]::MinValue
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$baselineRun = Join-Path $projectRoot 'runs\drone\dut_yolo26n_video_fullframes960_cc0plus19_batch6_cycle4_vscode_20261205'
$previousTileBest = Join-Path $projectRoot 'runs\drone\dut_yolo26n_tiles960_batch6_until12h_20261206_022740\weights\best.pt'
$deadline = if ($TrainingDeadline -ne [datetime]::MinValue) {
    $TrainingDeadline
} else {
    (Get-Item -LiteralPath $baselineRun).CreationTime.AddHours(12)
}
$splitManifest = 'data\datasets\dut_anti_uav_video_split_alltrainframes_20261204\split_manifest.json'
Write-Host "Validation/test evaluation is scheduled after the training window ends at $deadline" -ForegroundColor Cyan

while ((Get-Date) -lt $deadline) {
    $remaining = [math]::Ceiling(($deadline - (Get-Date)).TotalMinutes)
    Write-Host "Training window: about $remaining minutes remain; test data stays untouched." -ForegroundColor Cyan
    Start-Sleep -Seconds 300
}

# Wait for the bounded training process to finish its last checkpoint write.
$waitUntil = (Get-Date).AddMinutes(35)
while ((Get-Date) -lt $waitUntil) {
    $gpuText = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
    $match = [regex]::Match(($gpuText -join ''), '\d+')
    if ($match.Success -and [int]$match.Value -lt 700) { break }
    Write-Host 'Waiting for training/checkpoint writes to finish after the time limit...' -ForegroundColor Yellow
    Start-Sleep -Seconds 30
}

$tileRun = Get-ChildItem -LiteralPath (Join-Path $projectRoot 'runs\drone') -Directory |
    Where-Object { $_.Name -like 'dut_yolo26n_tiles960_*' -and
        (Test-Path -LiteralPath (Join-Path $_.FullName 'weights\best.pt')) } |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($tileRun) {
    # Refresh rankings against every completed epoch before checkpoint selection.
    & .\.venv\Scripts\python.exe scripts\compare_drone_checkpoints.py --run $tileRun.FullName
    if ($LASTEXITCODE -ne 0) { throw 'Final epoch checkpoint comparison failed.' }
}

$candidates = @(
    [pscustomobject]@{ Label = 'cycle4_fullframe'; Weights = (Join-Path $baselineRun 'weights\best.pt'); Out = 'runs\video_trials\final_validation_cycle4' }
)
if (Test-Path -LiteralPath $previousTileBest) {
    $candidates += [pscustomobject]@{ Label = 'previous_tile_epoch7'; Weights = $previousTileBest; Out = 'runs\video_trials\final_validation_previous_tiles' }
}
if ($tileRun) {
    $tileSpecs = @(
        [pscustomobject]@{ Label='tile_best'; File='best.pt' },
        [pscustomobject]@{ Label='tile_balanced'; File='best_balanced.pt' },
        [pscustomobject]@{ Label='tile_map5095'; File='best_map5095.pt' },
        [pscustomobject]@{ Label='tile_recall'; File='best_recall.pt' },
        [pscustomobject]@{ Label='tile_last'; File='last.pt' }
    )
    $uniqueTileCandidates = @{}
    foreach ($spec in $tileSpecs) {
        $weights = Join-Path $tileRun.FullName (Join-Path 'weights' $spec.File)
        if (!(Test-Path -LiteralPath $weights)) { continue }
        $digest = (Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash
        if ($uniqueTileCandidates.ContainsKey($digest)) {
            $uniqueTileCandidates[$digest].Label += "+$($spec.Label)"
        } else {
            $safeLabel = $spec.Label -replace '[^a-zA-Z0-9_-]', '_'
            $uniqueTileCandidates[$digest] = [pscustomobject]@{
                Label=$spec.Label; Weights=$weights
                Out="runs\video_trials\final_validation_$safeLabel"
            }
        }
    }
    $candidates += @($uniqueTileCandidates.Values)
}

$reports = @()
foreach ($candidate in $candidates) {
    if (!(Test-Path -LiteralPath $candidate.Weights)) { continue }
    $reportPath = Join-Path $projectRoot (Join-Path $candidate.Out 'summary.json')
    $report = $null
    if (Test-Path -LiteralPath $reportPath) {
        $cached = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
        if ($cached.partition -eq 'val' -and [double]$cached.confidence -eq 0.12 -and
            [IO.Path]::GetFullPath($cached.weights) -eq [IO.Path]::GetFullPath($candidate.Weights)) {
            $report = $cached
            Write-Host "Reusing completed validation report for $($candidate.Label)." -ForegroundColor DarkCyan
        }
    }
    if (!$report) {
        Write-Host "Evaluating $($candidate.Label) on video-disjoint validation..." -ForegroundColor Green
        & .\.venv\Scripts\python.exe scripts\evaluate_dut_tracking_split.py `
            --split-manifest $splitManifest --partition val --weights $candidate.Weights `
            --confidence 0.12 --image-size 960 --output-root $candidate.Out
        if ($LASTEXITCODE -ne 0) { throw "Validation evaluation failed for $($candidate.Label)" }
        $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    }
    $categories = $report.detection_recall_by_model_space_box_size_iou50
    $small = [double]$categories.small_le_32_model_px.recall_iou50
    $medium = [double]$categories.medium_33_96_model_px.recall_iou50
    $large = [double]$categories.large_gt_96_model_px.recall_iou50
    $visibleCount = [int]$report.visible_gt_frames
    $all = if ($visibleCount -gt 0) { ($visibleCount - [int]$report.missed_visible_frames) / $visibleCount } else { 0.0 }
    $trackedRecall = [double]$report.tracked_recall_iou50
    $reappears = 0; $reacquired = 0
    foreach ($video in $report.per_video.PSObject.Properties) {
        $reappears += [int]$video.Value.occlusion_reappearances
        $reacquired += [int]$video.Value.lock_reacquired_within_5_frames
    }
    $reacqRate = if ($reappears -gt 0) { $reacquired / $reappears } else { 0.0 }
    $fp = [double]$report.false_positives_per_1000_frames
    $tp = [math]::Max(0, $visibleCount - [int]$report.missed_visible_frames)
    $precision = if (($tp + [int]$report.false_positives) -gt 0) { $tp / ($tp + [int]$report.false_positives) } else { 0.0 }
    $f2 = if ((4*$precision + $all) -gt 0) { 5*$precision*$all / (4*$precision + $all) } else { 0.0 }
    # Keep recall important while making false alarms costly instead of letting
    # every model above a tiny FP cutoff receive the same zero penalty.
    $score = 0.15*$small + 0.10*$medium + 0.05*$large + 0.10*$all + `
        0.20*$trackedRecall + 0.15*$reacqRate + 0.25*$f2
    $reports += [pscustomobject]@{ Label=$candidate.Label; Weights=$candidate.Weights; Output=$candidate.Out; Score=$score; SmallRecall=$small; MediumRecall=$medium; LargeRecall=$large; Recall=$all; Precision=$precision; F2=$f2; TrackedRecall=$trackedRecall; Reacquire5=$reacqRate; FP1000=$fp }
}
if ($reports.Count -eq 0) { throw 'No trained checkpoint is available for validation.' }
$reports | Sort-Object Score -Descending | Format-Table Label,Score,Precision,F2,Recall,TrackedRecall,Reacquire5,FP1000 -AutoSize
$winner = $reports | Sort-Object Score -Descending | Select-Object -First 1

# Calibrate detector confidence on the winner using validation alone. This is
# necessary because the baseline 0.12 threshold produced very high FP counts.
$confidenceReports = @()
# Include lower thresholds because tiny distant drones can be below 0.12
# confidence; let the video-disjoint validation split price the extra false alarms.
foreach ($confidence in @(0.05, 0.08, 0.10, 0.12, 0.20, 0.30, 0.40, 0.50)) {
    $confidenceTag = ([string]$confidence).Replace('.', '')
    $confidenceOut = "runs\video_trials\final_validation_conf_$confidenceTag"
    $confidenceReportPath = Join-Path $projectRoot (Join-Path $confidenceOut 'summary.json')
    $confidenceReport = $null
    if ([double]$confidence -eq 0.12 -and $winner.Output) {
        $winnerReportPath = Join-Path $projectRoot (Join-Path $winner.Output 'summary.json')
        if (Test-Path -LiteralPath $winnerReportPath) {
            $confidenceReport = Get-Content -LiteralPath $winnerReportPath -Raw | ConvertFrom-Json
            $confidenceOut = $winner.Output
        }
    }
    if (!$confidenceReport -and (Test-Path -LiteralPath $confidenceReportPath)) {
        $cached = Get-Content -LiteralPath $confidenceReportPath -Raw | ConvertFrom-Json
        if ($cached.partition -eq 'val' -and [double]$cached.confidence -eq [double]$confidence -and
            [IO.Path]::GetFullPath($cached.weights) -eq [IO.Path]::GetFullPath($winner.Weights)) {
            $confidenceReport = $cached
        }
    }
    if (!$confidenceReport) {
        Write-Host "Validation confidence sweep: conf=$confidence" -ForegroundColor Green
        & .\.venv\Scripts\python.exe scripts\evaluate_dut_tracking_split.py `
            --split-manifest $splitManifest --partition val --weights $winner.Weights `
            --confidence $confidence --image-size 960 --output-root $confidenceOut
        if ($LASTEXITCODE -ne 0) { throw "Confidence validation failed for conf=$confidence" }
        $confidenceReport = Get-Content -LiteralPath $confidenceReportPath -Raw | ConvertFrom-Json
    }
    $categories = $confidenceReport.detection_recall_by_model_space_box_size_iou50
    $small = [double]$categories.small_le_32_model_px.recall_iou50
    $medium = [double]$categories.medium_33_96_model_px.recall_iou50
    $large = [double]$categories.large_gt_96_model_px.recall_iou50
    $visibleCount = [int]$confidenceReport.visible_gt_frames
    $all = if ($visibleCount -gt 0) { ($visibleCount - [int]$confidenceReport.missed_visible_frames) / $visibleCount } else { 0.0 }
    $trackedRecall = [double]$confidenceReport.tracked_recall_iou50
    $reappears = 0; $reacquired = 0
    foreach ($video in $confidenceReport.per_video.PSObject.Properties) {
        $reappears += [int]$video.Value.occlusion_reappearances
        $reacquired += [int]$video.Value.lock_reacquired_within_5_frames
    }
    $reacqRate = if ($reappears -gt 0) { $reacquired / $reappears } else { 0.0 }
    $tp = [math]::Max(0, $visibleCount - [int]$confidenceReport.missed_visible_frames)
    $precision = if (($tp + [int]$confidenceReport.false_positives) -gt 0) { $tp / ($tp + [int]$confidenceReport.false_positives) } else { 0.0 }
    $f2 = if ((4*$precision + $all) -gt 0) { 5*$precision*$all / (4*$precision + $all) } else { 0.0 }
    $score = 0.15*$small + 0.10*$medium + 0.05*$large + 0.10*$all + `
        0.20*$trackedRecall + 0.15*$reacqRate + 0.25*$f2
    $confidenceReports += [pscustomobject]@{
        Confidence=[double]$confidence; Weights=$winner.Weights; Output=$confidenceOut
        Score=$score; Precision=$precision; F2=$f2; Recall=$all
        SmallRecall=$small; MediumRecall=$medium; LargeRecall=$large
        TrackedRecall=$trackedRecall; Reacquire5=$reacqRate
        FP1000=[double]$confidenceReport.false_positives_per_1000_frames
    }
}
$confidenceReports | Sort-Object Score -Descending | Format-Table Confidence,Score,Precision,F2,Recall,TrackedRecall,Reacquire5,FP1000 -AutoSize
$confidenceWinner = $confidenceReports | Sort-Object Score -Descending | Select-Object -First 1
$selectedConfidence = [double]$confidenceWinner.Confidence

# Tune stale-frame retention at the confidence selected on video validation.
$trackerReports = @()
foreach ($maxMisses in @(5, 10, 20, 40)) {
    $trackerOut = "runs\video_trials\final_validation_tracker_m$maxMisses"
    Write-Host "Validation tracker sweep: SingleDroneLock max_misses=$maxMisses" -ForegroundColor Green
    & .\.venv\Scripts\python.exe scripts\evaluate_dut_tracking_split.py `
        --split-manifest $splitManifest --partition val --weights $winner.Weights `
        --confidence $selectedConfidence --image-size 960 --tracker-max-misses $maxMisses `
        --output-root $trackerOut
    if ($LASTEXITCODE -ne 0) { throw "Tracker validation failed for max_misses=$maxMisses" }
    $trackerReport = Get-Content -LiteralPath (Join-Path $projectRoot (Join-Path $trackerOut 'summary.json')) -Raw | ConvertFrom-Json
    $reappears = [int]$trackerReport.occlusion_reappearances
    $reacquired = [int]$trackerReport.lock_reacquired_within_5_frames
    $reacqRate = if ($reappears -gt 0) { $reacquired / $reappears } else { 0.0 }
    $trackedRecall = [double]$trackerReport.tracked_recall_iou50
    $hiddenOutputs = [int]$trackerReport.hidden_tracker_output_frames
    $trackerScore = 0.60*$trackedRecall + 0.40*$reacqRate
    $trackerReports += [pscustomobject]@{
        MaxMisses=$maxMisses; Output=$trackerOut; Score=$trackerScore
        TrackedRecall=$trackedRecall; Reacquire5=$reacqRate
        HiddenTrackerOutputFrames=$hiddenOutputs
    }
}
if ($trackerReports.Count -eq 0) { throw 'No tracker configuration completed validation.' }
$trackerReports | Sort-Object `
    @{Expression='Score';Descending=$true},
    @{Expression='HiddenTrackerOutputFrames';Descending=$false},
    @{Expression='MaxMisses';Descending=$false} |
    Format-Table MaxMisses,Score,TrackedRecall,Reacquire5,HiddenTrackerOutputFrames -AutoSize
$trackerWinner = $trackerReports | Sort-Object `
    @{Expression='Score';Descending=$true},
    @{Expression='HiddenTrackerOutputFrames';Descending=$false},
    @{Expression='MaxMisses';Descending=$false} | Select-Object -First 1
$selectedMaxMisses = [int]$trackerWinner.MaxMisses
$selection = [pscustomobject]@{
    checkpoint = $winner
    confidence = $selectedConfidence
    confidence_validation_winner = $confidenceWinner
    confidence_validation_sweep = @($confidenceReports | Sort-Object Score -Descending)
    tracker = $trackerWinner
    tracker_validation_sweep = @($trackerReports | Sort-Object Score -Descending)
}
$selection | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $projectRoot 'runs\video_trials\selected_validation_checkpoint.json') -Encoding UTF8
Write-Host "Selected on validation only: $($winner.Label), confidence=$selectedConfidence, SingleDroneLock max_misses=$selectedMaxMisses. Now evaluating untouched test videos once." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe scripts\evaluate_dut_tracking_split.py `
    --split-manifest $splitManifest --partition test --weights $winner.Weights `
    --confidence $selectedConfidence --image-size 960 --tracker-max-misses $selectedMaxMisses `
    --output-root 'runs\video_trials\final_untouched_test'
if ($LASTEXITCODE -ne 0) { throw 'Held-out test evaluation failed.' }

# Real camera examples are inference-only checks. The source videos are never
# added to train/validation and remain unchanged for visual comparison.
$cameraVideos = @(
    'video drone\thuong\10.mp4',
    'video drone\chim\1.mp4'
)
foreach ($relativeVideo in $cameraVideos) {
    $sourceVideo = Join-Path $projectRoot $relativeVideo
    if (!(Test-Path -LiteralPath $sourceVideo)) {
        Write-Host "Camera video not present; skipping: $sourceVideo" -ForegroundColor Yellow
        continue
    }
    $stem = [IO.Path]::GetFileNameWithoutExtension($sourceVideo)
    $parent = Split-Path -Leaf (Split-Path -Parent $sourceVideo)
    $safeName = "${parent}_${stem}"
    $cameraOutput = "runs\video_trials\final_camera_${safeName}.mp4"
    Write-Host "Running inference-only camera check on $sourceVideo" -ForegroundColor Green
    & .\.venv\Scripts\python.exe scripts\run_drone_video.py `
        --source $sourceVideo --weights $winner.Weights --confidence $selectedConfidence --size 960 `
        --tracker-max-misses $selectedMaxMisses `
        --output $cameraOutput --no-display --no-hold
    if ($LASTEXITCODE -ne 0) { throw "Camera video inference failed: $sourceVideo" }
}
Write-Host 'Training and final evaluation completed. Test summary: runs\video_trials\final_untouched_test\summary.json' -ForegroundColor Green
