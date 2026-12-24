# Puts every version on the GitHub releases page, with its firmware:  .\tools\publish.ps1
# Needs git and gh (logged in: gh auth login). Versions that are already there are skipped.
Set-Location (Split-Path $PSScriptRoot)
$repo = 'GuerinecheMI/simple-gesture-recognition'
$versions = [ordered]@{
    '0.1' = '415749ec75e43006d7ab01c67cde908c9f603526'
    '0.2' = 'a3abf14816b5eee25d917b52365f50574304cc1f'
    '0.3' = '0c47c7f26a50226c2893c7e0a707928c645aa815'
    '1.0' = 'f11372f7e72ece7365ef19272067cf9ce1b2a052'
    '1.1' = '188e9d4ca55790aa8311d3f89ca4c575d557e5fb'
    '1.2' = '632573a94f5e44eb2915433d7e74fb8129f0b89d'
    '1.3' = '9b1726ed06d629a71e65a3c9870713e818cdc931'
}
$changes = [IO.File]::ReadAllText((Join-Path (Get-Location) 'CHANGELOG.md'))
$there = @(gh release list --repo $repo --limit 100 --json tagName --jq '.[].tagName')
if ($LASTEXITCODE -ne 0) { Write-Error 'gh does not work here. Run: gh auth login'; exit 1 }
git fetch --quiet origin
foreach ($v in $versions.Keys) {
    if ($there -contains "v$v") { Write-Host "v$v is already there"; continue }
    $sha = $versions[$v]
    $dir = Join-Path ([IO.Path]::GetTempPath()) "gesture_v$v"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $notes = Join-Path $dir 'notes.md'
    $text = [regex]::Match($changes, '(?ms)^## ' + [regex]::Escape($v) + '\r?\n(.*?)(?=^## |\z)').Groups[1].Value.Trim()
    [IO.File]::WriteAllText($notes, $text)
    $files = @()
    foreach ($f in 'release/gesture_cam.bin', 'arduino/gesture_cam_single/gesture_cam_single.ino') {
        if (-not (git ls-tree --name-only $sha -- $f)) { continue }
        git archive --format=zip -o (Join-Path $dir 'x.zip') $sha $f
        Expand-Archive (Join-Path $dir 'x.zip') $dir -Force
        $files += Join-Path $dir $f
    }
    $latest = if ($v -eq '1.3') { '--latest' } else { '--latest=false' }
    gh release create "v$v" $files --repo $repo --target $sha --title "Version $v" --notes-file $notes $latest
}
