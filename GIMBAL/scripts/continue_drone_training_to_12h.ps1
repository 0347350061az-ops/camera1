$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$activeRun = Join-Path $projectRoot 'runs\drone\dut_yolo26n_video_fullframes960_cc0plus19_batch6_cycle4_vscode_20261205'
$resultsCsv = Join-Path $activeRun 'results.csv'
$activeWeights = Join-Path $activeRun 'weights\best.pt'
$tileYaml = Join-Path $projectRoot 'data\datasets\dut_anti_uav_tiles960_video_split_20261206\dataset_trainval.yaml'

if (!(Test-Path -LiteralPath $activeRun)) { throw "Active run not found: $activeRun" }
$startedAt = (Get-Item -LiteralPath $activeRun).CreationTime
$deadline = $startedAt.AddHours(12)
Write-Host "Watching current VS Code run; 12-hour deadline: $deadline" -ForegroundColor Cyan

$lastRows = -1
$lastProgress = Get-Date
if (Test-Path -LiteralPath $resultsCsv) {
    $initialRows = @(Import-Csv -LiteralPath $resultsCsv)
    $lastRows = $initialRows.Count
    $lastProgress = (Get-Item -LiteralPath $resultsCsv).LastWriteTime
    if ($lastRows -gt 0) {
        $latest = $initialRows[-1]
        Write-Host "Current run: $lastRows/25 validated epochs" -ForegroundColor Cyan
        Write-Host "Epoch $($latest.epoch): mAP50-95=$($latest.'metrics/mAP50-95(B)'); recall=$($latest.'metrics/recall(B)')"
    }
}
$completedConfiguredRun = $false
while ($true) {
    if (Test-Path -LiteralPath $resultsCsv) {
        $rows = @(Import-Csv -LiteralPath $resultsCsv)
        $count = $rows.Count
        if ($count -ne $lastRows) {
            $lastRows = $count
            $lastProgress = Get-Date
            Write-Host "Current run: $count/25 validated epochs" -ForegroundColor Cyan
            if ($count -gt 0) {
                $latest = $rows[-1]
                Write-Host "Epoch $($latest.epoch): mAP50-95=$($latest.'metrics/mAP50-95(B)'); recall=$($latest.'metrics/recall(B)')"
            }
        }
        if ($count -ge 25) {
            $completedConfiguredRun = $true
            if (((Get-Date) - $lastProgress).TotalMinutes -ge 5) { break }
        }
        if ($count -gt 0 -and (((Get-Date) - $lastProgress).TotalMinutes -ge 20)) {
            Write-Host 'No validation result for 20 minutes; treating the current run as ended or stopped.' -ForegroundColor Yellow
            break
        }
    } else {
        Write-Host 'Waiting for the first validation result...'
    }
    if ((Get-Date) -ge $deadline) { Write-Host '12-hour training window has ended.' -ForegroundColor Yellow; exit 0 }
    Start-Sleep -Seconds 30
}

if (!(Test-Path -LiteralPath $activeWeights)) { throw "Best checkpoint not found: $activeWeights" }
if (!(Test-Path -LiteralPath $tileYaml)) { throw "Tiled dataset is not ready: $tileYaml" }
$remainingHours = ($deadline - (Get-Date)).TotalHours
if ($remainingHours -lt 0.25) {
    Write-Host 'Less than 15 minutes remain in the 12-hour window; not starting another training run.' -ForegroundColor Yellow
    exit 0
}

# Avoid overlapping the previous process (or another GPU job) after the
# result file has gone stale/completed.
while ((Get-Date) -lt $deadline) {
    $memoryText = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
    $memoryMatch = [regex]::Match(($memoryText -join ''), '\d+')
    if ($memoryMatch.Success -and [int]$memoryMatch.Value -lt 700) { break }
    Write-Host 'Waiting for GPU memory to be released before the next run...' -ForegroundColor Yellow
    Start-Sleep -Seconds 30
}
$remainingHours = ($deadline - (Get-Date)).TotalHours
if ($remainingHours -lt 0.25) {
    Write-Host 'Less than 15 minutes remain after waiting for the GPU; stopping.' -ForegroundColor Yellow
    exit 0
}

$durationArg = $remainingHours.ToString('0.###', [Globalization.CultureInfo]::InvariantCulture)
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$runName = "dut_yolo26n_tiles960_batch6_until12h_$stamp"
$outputWeights = "data\models\yolo26n-drone-tiles960-batch6-until12h-$stamp.pt"
Write-Host "Starting tiled-data fine-tuning for up to $durationArg hours from best.pt. Test data remains excluded from training." -ForegroundColor Green

$pythonArgs = @(
    'scripts\train_drone_detector.py',
    '--dataset-yaml', 'data\datasets\dut_anti_uav_tiles960_video_split_20261206\dataset_trainval.yaml',
    '--initial-weights', 'runs\drone\dut_yolo26n_video_fullframes960_cc0plus19_batch6_cycle4_vscode_20261205\weights\best.pt',
    '--epochs', '10000',
    '--batch', '6',
    '--image-size', '960',
    '--learning-rate', '0.000005',
    '--patience', '12',
    '--compare-every', '5',
    '--duration-hours', $durationArg,
    '--name', $runName,
    '--output-weights', $outputWeights
)
& .\.venv\Scripts\python.exe @pythonArgs
if ($LASTEXITCODE -ne 0) { throw "Tiled-data training failed with exit code $LASTEXITCODE" }
Write-Host 'Training window finished. Check best.pt and checkpoint_comparison.json in the run folder.' -ForegroundColor Green
