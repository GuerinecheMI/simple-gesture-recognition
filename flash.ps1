# Flash the prebuilt firmware:  .\flash.ps1            (finds the board)
#                               .\flash.ps1 -Port COM5
param([string]$Port)
$esptool = Get-ChildItem "$env:LOCALAPPDATA\Arduino15\packages\esp32\tools\esptool_py\*\esptool.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName | Select-Object -Last 1
if (-not $esptool) { Write-Error "esptool not found. Install the 'esp32' boards package in Arduino IDE."; exit 1 }
$arguments = @('--chip', 'esp32s3', '--baud', '460800')
if ($Port) { $arguments += @('--port', $Port) }
$arguments += @('write-flash', '0x0', "$PSScriptRoot\release\gesture_cam.bin")
& $esptool.FullName @arguments
exit $LASTEXITCODE
