# Continuously prints CPU temperatures of all 4 Raspberry Pis.
# Usage: .\pi-temps.ps1            (refreshes every 2s)
#        .\pi-temps.ps1 -Interval 5

param(
    [int]$Interval = 2,
    [string[]]$Pis = @('rpi0', 'rpi1', 'rpi2', 'rpi3')
)

# Read the raw thermal zone value (millidegrees C); we convert in PowerShell.
$remoteCmd = 'cat /sys/class/thermal/thermal_zone0/temp'

while ($true) {
    $line = "{0:HH:mm:ss}" -f (Get-Date)
    foreach ($pi in $Pis) {
        $raw = ssh -o ConnectTimeout=3 -o BatchMode=yes "$pi@$pi.local" $remoteCmd 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw -match '^\d+$') {
            $temp = [int]$raw / 1000.0
            $line += "   {0}: {1:F1}C" -f $pi, $temp
        } else {
            $line += "   {0}: --" -f $pi
        }
    }
    Write-Host $line
    Start-Sleep -Seconds $Interval
}
