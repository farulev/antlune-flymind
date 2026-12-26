
$ErrorActionPreference = 'Stop'
$base = 'D:\FARULEV\Antlune-FlyMind'
$pyw = 'C:\Users\Forev\AppData\Local\Programs\Python\Python311\pythonw.exe'
if (-not (Test-Path $pyw)) {
  $pyw = 'C:\Users\Forev\AppData\Local\Programs\Python\Python311\python.exe'
}

# Stop any prior flymind_service.py cleanly
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*flymind_service.py*' } | ForEach-Object {
  Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 350

$env:PYTHONIOENCODING = 'utf-8'
$p = Start-Process -FilePath $pyw -ArgumentList @("$base\flymind_service.py") -WorkingDirectory $base -WindowStyle Hidden -PassThru
Write-Output ("STARTED_PID=" + $p.Id)

for ($i = 0; $i -lt 35; $i++) {
  Start-Sleep -Milliseconds 500
  try {
    $r = Invoke-WebRequest -Uri 'http://127.0.0.1:18481/api/flymind/health' -TimeoutSec 2 -UseBasicParsing
    if ($r.StatusCode -eq 200) {
      Write-Output ("HEALTH_OK=" + $r.Content)
      $proc = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
      if ($proc) {
        Write-Output ("RAM_MB=" + [math]::Round($proc.WorkingSet64 / 1MB, 1))
      }
      exit 0
    }
  } catch {}
}
Write-Output 'HEALTH_TIMEOUT'
exit 1
