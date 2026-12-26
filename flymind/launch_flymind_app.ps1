
$ErrorActionPreference = 'SilentlyContinue'
$url = 'http://127.0.0.1:18481'
$alive = $false
try {
  $r = Invoke-WebRequest -Uri ($url + '/api/flymind/health') -TimeoutSec 1 -UseBasicParsing
  if ($r.StatusCode -eq 200) { $alive = $true }
} catch {}

if (-not $alive) {
  & 'D:\FARULEV\Antlune-FlyMind\start_flymind_service.ps1' | Out-Null
}

$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
$chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
if (Test-Path $edge) {
  Start-Process -FilePath $edge -ArgumentList @("--app=$url", "--window-size=1540,920")
} elseif (Test-Path $chrome) {
  Start-Process -FilePath $chrome -ArgumentList @("--app=$url", "--window-size=1540,920")
} else {
  Start-Process $url
}
