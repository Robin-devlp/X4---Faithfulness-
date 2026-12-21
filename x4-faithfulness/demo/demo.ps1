# Live-demo checks against the running API (docker compose up -d first). Works in Windows PowerShell 5.1.
$api = "http://localhost:8000"

function Invoke-Api($path, [string[]]$fields) {
    $formArgs = @()
    foreach ($f in $fields) { $formArgs += @("-F", $f) }
    if ($fields.Count -gt 0) { $out = curl.exe -s -X POST "$api$path" @formArgs } else { $out = curl.exe -s "$api$path" }
    return ($out | ConvertFrom-Json)
}

Write-Host "== health"
Invoke-Api "/health" @() | Format-List

Write-Host "== predict (test image 0)"
Invoke-Api "/predict" @("test_index=0") | Format-List

Write-Host "== explain: 4 variants on test image 0"
$variants = @(
    @("method=ig", "baseline=blur"),
    @("method=ig", "baseline=black"),
    @("method=occlusion", "patch_size=16"),
    @("method=occlusion", "patch_size=32")
)
foreach ($v in $variants) {
    $r = Invoke-Api "/explain" (@("test_index=0") + $v)
    "{0,-9} p={1}  time={2} ms  in-lung share={3}  model v{4}" -f $r.variant, $r.p_pneumonia, $r.compute_time_ms, $r.in_lung_share, $r.model_version
}

Write-Host "== async occlusion job"
$job = Invoke-Api "/explain" @("test_index=0", "method=occlusion", "patch_size=16", "run_async=true")
do { Start-Sleep -Milliseconds 500; $s = Invoke-Api "/explain/$($job.job_id)" @() } while ($s.status -ne "done" -and $s.status -ne "error")
"job {0}: {1}, time={2} ms" -f $job.job_id, $s.status, $s.result.compute_time_ms
