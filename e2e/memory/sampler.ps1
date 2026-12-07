# Writes the memory of every browser process whose path contains -Match to a CSV, every 100 ms, until stopped.
# Columns: unix ms, process count, summed private bytes (MB), summed working set (MB), largest single working set (MB).
param([string]$Out, [string]$Match)
"ms,n,private_mb,ws_mb,max_ws_mb" | Out-File -Encoding ascii $Out
while ($true) {
  $p = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -like "*$Match*" }
  if ($p) {
    $priv = [math]::Round(($p | Measure-Object PrivateMemorySize64 -Sum).Sum / 1MB)
    $ws = [math]::Round(($p | Measure-Object WorkingSet64 -Sum).Sum / 1MB)
    $mx = [math]::Round(($p | Measure-Object WorkingSet64 -Maximum).Maximum / 1MB)
    "$([DateTimeOffset]::Now.ToUnixTimeMilliseconds()),$($p.Count),$priv,$ws,$mx" | Out-File -Append -Encoding ascii $Out
  }
  Start-Sleep -Milliseconds 100
}
