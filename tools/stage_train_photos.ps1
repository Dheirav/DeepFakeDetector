# Stage a training sample of personal photos for the matched-fakes build.
# Disjoint from the real-photo test set in two ways, so no burst or same-event photo sits on
# both sides: (1) any event folder that holds a test photo is excluded (the year root itself is
# not an event folder), and (2) any photo taken within one day of a test photo is excluded.
# The capture date is EXIF DateTimeOriginal, else a yyyymmdd in the file name. A photo with
# neither is skipped, because its disjointness cannot be checked (the modified date is not
# usable: bulk transfers give whole years the same one).
# Run with: powershell.exe -NoProfile -ExecutionPolicy Bypass -File <path> -Manifest <test manifest csv>
param([string]$Manifest, [int]$PerYear = 80, [int]$Seed = 7)
Add-Type -AssemblyName System.Drawing
$root = 'D:\Amma Phone\Photos'
function Get-Taken($path, $name) {
  try {
    $img = [System.Drawing.Image]::FromFile($path)
    try { $p = $img.GetPropertyItem(36867); $s = [Text.Encoding]::ASCII.GetString($p.Value).Trim([char]0)
          $d = [datetime]::ParseExact($s, 'yyyy:MM:dd HH:mm:ss', $null); return $d.Date } catch {} finally { $img.Dispose() }
  } catch {}
  if ($name -match '(20\d{2})(\d{2})(\d{2})') { try { return ([datetime]::new([int]$Matches[1], [int]$Matches[2], [int]$Matches[3])).Date } catch {} }
  return $null
}
$stage = Join-Path $env:TEMP 'train_sample'
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null
$test = Import-Csv $Manifest
$testPaths = @{}; $badDays = @{}; $badDirs = @{}; $noDate = 0
foreach ($t in $test) {
  $testPaths[$t.source] = 1
  $dir = Split-Path $t.source -Parent
  if ((Split-Path $dir -Leaf) -notmatch '^20\d{2}$') { $badDirs[$dir] = 1 }
  $d = Get-Taken $t.source (Split-Path $t.source -Leaf)
  if ($d) { foreach ($k in -1..1) { $badDays[$d.AddDays($k).ToString('yyyy-MM-dd')] = 1 } } else { $noDate++ }
}
"test photos without a capture date: $noDate (their folders are excluded when they sit in an event folder)"
$skip = 'WhatsApp|^IMG-\d{8}-WA|Screenshot|Inked|FB_IMG|Snapchat|received_|edit|PS_|Collage|PicsArt|Snapseed'
$rows = @()
foreach ($y in 2010..2026) {
  $files = Get-ChildItem (Join-Path $root "$y") -File -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Extension -match '^\.jpe?g$' -and $_.Length -gt 50KB -and $_.Name -notmatch $skip -and
                   -not $testPaths.ContainsKey($_.FullName) -and -not $badDirs.ContainsKey($_.DirectoryName) }
  $pool = @($files); if ($pool.Count -eq 0) { "{0}: none eligible" -f $y; continue }
  $cand = Get-Random -InputObject $pool -Count ([Math]::Min($pool.Count, $PerYear * 3)) -SetSeed $Seed
  $kept = 0; $i = 0
  foreach ($f in $cand) {
    if ($kept -ge $PerYear) { break }
    $d = Get-Taken $f.FullName $f.Name
    if (-not $d) { continue }
    if ($badDays.ContainsKey($d.ToString('yyyy-MM-dd'))) { continue }
    $kept++; $i++; $dest = '{0}_{1:000}_{2}' -f $y, $i, $f.Name
    Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $stage $dest)
    $rows += [pscustomobject]@{ year = $y; staged = $dest; taken = $d.ToString('yyyy-MM-dd'); source = $f.FullName }
  }
  "{0}: {1} eligible, took {2}" -f $y, $pool.Count, $kept
}
$rows | Export-Csv (Join-Path $stage 'manifest.csv') -NoTypeInformation
"total staged: $($rows.Count)"
"STAGE=$stage"
"DONE"
