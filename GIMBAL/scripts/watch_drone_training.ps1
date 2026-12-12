param(
    [string]$RunDir = "runs\drone\dut_yolo26n_mcl_hardbg3_v3_960_until8am_20261210",
    [int]$RefreshSeconds = 5
)

$resultsPath = Join-Path $RunDir "results.csv"
if ($RefreshSeconds -lt 1) {
    throw "RefreshSeconds must be at least 1."
}

while ($true) {
    Clear-Host
    Write-Host "YOLO drone training monitor" -ForegroundColor Cyan
    Write-Host "Run: $RunDir"
    Write-Host "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host ""

    if (Test-Path -LiteralPath $resultsPath) {
        $rows = @(Import-Csv -LiteralPath $resultsPath)
        if ($rows.Count -gt 0) {
            $row = $rows[-1]
            $epoch = [int]$row.epoch + 1
            Write-Host ("Last completed epoch: {0} / 1000" -f $epoch) -ForegroundColor Green
            foreach ($metric in @(
                'metrics/precision(B)', 'metrics/recall(B)',
                'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                'train/box_loss', 'train/cls_loss', 'val/box_loss', 'val/cls_loss'
            )) {
                $value = $row.$metric
                if ($null -ne $value -and $value -ne '') {
                    Write-Host ("{0}: {1}" -f $metric, $value)
                }
            }
        } else {
            Write-Host "Training started; waiting for the first epoch validation..." -ForegroundColor Yellow
        }
    } else {
        Write-Host "Waiting for results.csv to be created..." -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "GPU status:"
    & nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv 2>$null
    Start-Sleep -Seconds $RefreshSeconds
}
