$ErrorActionPreference = 'Stop'
$port = 18481
$url = "http://127.0.0.1:$port/api/flymind/health"
$logDir = Join-Path $env:LOCALAPPDATA 'Terhon\Native'
$service = Join-Path $PSScriptRoot 'flymind_service.py'
$pythonDir = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311'

function Test-FlyMindListener {
    $ip = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
    foreach ($endpoint in $ip.GetActiveTcpListeners()) {
        if ($endpoint.Port -eq $port -and $endpoint.Address.ToString() -in @('127.0.0.1','0.0.0.0','::')) {
            return $true
        }
    }
    return $false
}

function Test-FlyMindHealth {
    $response = $null
    try {
        $request = [System.Net.HttpWebRequest]::Create($url)
        $request.Proxy = $null
        $request.Timeout = 400
        $request.ReadWriteTimeout = 400
        $request.AllowAutoRedirect = $false
        $response = $request.GetResponse()
        if ([int]$response.StatusCode -ne 200) { return $false }
        $reader = [System.IO.StreamReader]::new($response.GetResponseStream())
        try { $script:health = $reader.ReadToEnd() } finally { $reader.Dispose() }
        return $true
    } catch {
        $script:lastError = $_.Exception.Message
        return $false
    } finally {
        if ($response) { $response.Dispose() }
    }
}

# The 3D tab and the chat can both request startup before Python binds its port.
$mutex = [System.Threading.Mutex]::new($false, "Local\Antlune_FlyMind_Launch_$port")
$owned = $false
$process = $null
$lastError = 'No listener'
try {
    try { $owned = $mutex.WaitOne(35000) }
    catch [System.Threading.AbandonedMutexException] { $owned = $true }
    if (-not $owned) { throw 'HEALTH_TIMEOUT' }

    # Reuse an existing listener even if it is still warming up.
    if (-not (Test-FlyMindListener)) {
        $python = Join-Path $pythonDir 'pythonw.exe'
        if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $pythonDir 'python.exe' }
        if (-not (Test-Path -LiteralPath $service)) { throw "Missing $service" }
        $env:PYTHONIOENCODING = 'utf-8'
        $process = Start-Process -FilePath $python -ArgumentList @('-X','utf8',('"' + $service + '"')) -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
        try { $process.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::AboveNormal } catch { Write-Warning $_.Exception.Message }
        Write-Output ("STARTED_PID=" + $process.Id)
    }

    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    do {
        if ((Test-FlyMindListener) -and (Test-FlyMindHealth)) {
            Write-Output ("HEALTH_OK=" + $health)
            if ($process -and -not $process.HasExited) {
                Write-Output ("RAM_MB=" + [math]::Round($process.WorkingSet64 / 1MB, 1))
            }
            exit 0
        }
        if ($process -and $process.HasExited) {
            throw ("FlyMind exited before startup, exit code " + $process.ExitCode)
        }
        Start-Sleep -Milliseconds 100
    } while ($timer.ElapsedMilliseconds -lt 30000)
    throw 'HEALTH_TIMEOUT'
} catch {
    $reason = $_.Exception.Message
    $message = "$(Get-Date -Format o) $reason (pid=$($process.Id), port=$port, last check=$lastError)"
    try {
        [void][System.IO.Directory]::CreateDirectory($logDir)
        Add-Content -LiteralPath (Join-Path $logDir 'flymind-launch.log') -Value $message -Encoding UTF8
    } catch { Write-Warning $message }
    Write-Output $reason
    exit 1
} finally {
    if ($owned) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    if ($process) { $process.Dispose() }
}
