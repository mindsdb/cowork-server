# Check the access list a standard Windows account gets on a project's .anton.
#
# The runner's own account is an administrator, so the desktop-export tests
# never show what the server can set without that right. This makes a local
# standard account, has it make a fresh project's .anton private through
# private_project_folder, as a desktop turn does, and then reads the list the
# account left on .anton and on each entry in it. The list must be protected
# from its parent's, and must give full control, passed down to every file
# and folder, to SYSTEM, Administrators and that account and to no one else.
# The administrator then adds an explicit read grant and write deny for
# LOCAL SERVICE. A second process under the same standard account must
# remove that extra grant and preserve the explicit deny.
#
# The account runs through a scheduled task, which logs it on with its own
# profile and environment, as a standard user's own desktop would. Its
# Python, the server's dependencies and a copy of the server's code sit under
# a folder every local account can read, since the runner's own uv folders
# are in the administrator's profile.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = Join-Path $env:SystemDrive 'cowork-standard-user'
$work = Join-Path $root 'work'
$project = Join-Path $work 'project'
$source = Join-Path $root 'src'
$python = Join-Path $root 'venv\Scripts\python.exe'
$name = 'cowork-ci-user'
$anton = Join-Path $project '.anton'
$localServiceSid = 'S-1-5-19'
# At most 14 characters, so net user asks no question. It never leaves the runner.
$password = 'Aa1!' + [guid]::NewGuid().ToString('N').Substring(0, 10)

function Assert-Exit([string] $what) {
    if ($LASTEXITCODE -ne 0) { throw "$what exited with status $LASTEXITCODE" }
}

New-Item -ItemType Directory -Path $project -Force | Out-Null
New-Item -ItemType Directory -Path $source -Force | Out-Null

# A Python and the server's dependencies the account can read and run: uv's
# Python and the environment go under $root, and files are copied, not
# linked, so each takes the folder's list rather than one from the runner's
# profile. The server's own code is copied there too, so the account reads
# nothing in the runner's checkout.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root 'venv'
$env:UV_LINK_MODE = 'copy'
uv sync --locked --no-dev --no-install-project --python 3.12 --python-preference only-managed
Assert-Exit 'uv sync'
Copy-Item -LiteralPath (Join-Path $PWD 'cowork') -Destination $source -Recurse

Set-Content -LiteralPath (Join-Path $root 'start.py') -Encoding ascii -Value @'
import sys
from pathlib import Path

from cowork.common.private_project import pinned_project, private_project_folder

with pinned_project(Path(sys.argv[1])) as project, private_project_folder(project):
    pass
'@
# A separate task and result file per launch prevent a stale exit status
# from satisfying the second check while the first task is shutting down.
function Invoke-StandardAccount([string] $runName) {
    $task = "cowork-ci-standard-user-$runName"
    $runner = Join-Path $root "run-$runName.cmd"
    $log = Join-Path $work "start-$runName.log"
    $exitFile = Join-Path $work "start-$runName.exit"

    # The redirection comes first, so cmd never reads the status as a handle number.
    Set-Content -LiteralPath $runner -Encoding ascii -Value @(
        '@echo off'
        "set `"PYTHONPATH=$source`""
        "`"$python`" `"$(Join-Path $root 'start.py')`" `"$project`" > `"$log`" 2>&1"
        ">`"$exitFile`" echo %ERRORLEVEL%"
    )

    schtasks /Create /TN $task /TR $runner /SC ONCE /ST 23:59 /RU "$env:COMPUTERNAME\$name" /RP $password /RL LIMITED /F | Out-Null
    Assert-Exit 'schtasks /Create'
    try {
        schtasks /Run /TN $task | Out-Null
        Assert-Exit 'schtasks /Run'

        $deadline = (Get-Date).AddMinutes(3)
        $status = ''
        while (-not $status) {
            if ((Get-Date) -gt $deadline) {
                schtasks /Query /TN $task /V /FO LIST
                throw "The standard account's run did not finish within 3 minutes"
            }
            Start-Sleep -Seconds 2
            # The file can exist before cmd has written the status into it.
            if (Test-Path -LiteralPath $exitFile) {
                $written = Get-Content -LiteralPath $exitFile -Raw
                if ($written) { $status = $written.Trim() }
            }
        }
        Get-Content -LiteralPath $log
        if ($status -ne '0') { throw "The standard account's run exited with status $status" }
    }
    finally {
        schtasks /Delete /TN $task /F 2>$null | Out-Null
    }
}

function Assert-PrivateList($expectedDeny) {
    icacls $anton
    $expected = @('S-1-5-18', 'S-1-5-32-544', $sid)
    $acl = Get-Acl -LiteralPath $anton
    if (-not $acl.AreAccessRulesProtected) { throw "$anton still takes entries from its parent's list" }
    $owner = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($owner -ne $sid) { throw "$anton belongs to $owner, not to the standard account $sid" }
    $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    $denies = @($rules | Where-Object { $_.AccessControlType -eq 'Deny' })
    if ($null -eq $expectedDeny) {
        if ($denies.Count -ne 0) { throw 'Unexpected deny on the fresh folder' }
    } else {
        if ($denies.Count -ne 1) { throw 'Expected the original explicit deny after restart' }
        $deny = $denies[0]
        if ($deny.IsInherited -or $deny.IdentityReference.Value -ne $expectedDeny.IdentityReference.Value -or
            $deny.FileSystemRights -ne $expectedDeny.FileSystemRights -or
            $deny.InheritanceFlags -ne $expectedDeny.InheritanceFlags -or
            $deny.PropagationFlags -ne $expectedDeny.PropagationFlags) {
            throw 'The explicit deny changed on restart'
        }
    }
    $grants = @($rules | Where-Object { $_.AccessControlType -eq 'Allow' })
    foreach ($rule in $grants) {
        $who = $rule.IdentityReference.Value
        $full = $rule.AccessControlType -eq 'Allow' -and $rule.FileSystemRights -eq 'FullControl'
        $passedDown = $rule.InheritanceFlags -eq 'ContainerInherit, ObjectInherit' -and $rule.PropagationFlags -eq 'None'
        if ($rule.IsInherited -or $who -notin $expected -or -not $full -or -not $passedDown) {
            throw "$anton holds an entry the owner-only list doesn't: $who $($rule.AccessControlType) $($rule.FileSystemRights) $($rule.InheritanceFlags)"
        }
    }
    $named = @($grants | ForEach-Object { $_.IdentityReference.Value } | Sort-Object -Unique)
    if (Compare-Object $named @($expected | Sort-Object -Unique)) {
        throw "$anton grants $($named -join ', '), not SYSTEM, Administrators and $sid"
    }

    # Descendants may inherit the deny on the second pass. An extra grant
    # on a marker or any other child fails either pass.
    $entries = @(Get-ChildItem -LiteralPath $anton -Recurse -Force)
    foreach ($entry in $entries) {
        $theirs = @((Get-Acl -LiteralPath $entry.FullName).GetAccessRules(
                $true, $true, [System.Security.Principal.SecurityIdentifier]) |
            Where-Object {
                $_.IdentityReference.Value -notin $expected -and -not (
                    $null -ne $expectedDeny -and $_.IsInherited -and
                    $_.AccessControlType -eq 'Deny' -and $_.IdentityReference.Value -eq $localServiceSid
                )
            } | ForEach-Object { $_.IdentityReference.Value })
        if ($theirs) { throw "$($entry.FullName) grants $($theirs -join ', ') beside the owner-only list" }
    }
    Write-Host "Only SYSTEM, Administrators and $sid have grants on .anton and its $($entries.Count) entries"
}

net user $name $password /add | Out-Null
Assert-Exit 'net user /add'
try {
    $sid = [System.Security.Principal.NTAccount]::new($env:COMPUTERNAME, $name).Translate(
        [System.Security.Principal.SecurityIdentifier]).Value
    # The account makes the project's .anton, and writes its log and its exit status, here.
    icacls $work /grant "*${sid}:(OI)(CI)M" | Out-Null
    Assert-Exit 'icacls /grant'

    Invoke-StandardAccount -runName 'fresh'
    Assert-PrivateList -expectedDeny $null

    # Match the real Windows ACL fixture in tests/test_private_project.py.
    # The admin applies both entries after the first launch wrote its marker.
    icacls $anton /deny "*${localServiceSid}:(OI)(CI)(W)" | Out-Null
    Assert-Exit 'icacls /deny'
    icacls $anton /grant "*${localServiceSid}:(OI)(CI)R" | Out-Null
    Assert-Exit 'icacls /grant'
    $before = (Get-Acl -LiteralPath $anton).GetAccessRules(
        $true, $false, [System.Security.Principal.SecurityIdentifier])
    $added = @($before | Where-Object { $_.IdentityReference.Value -eq $localServiceSid })
    $denied = @($added | Where-Object { $_.AccessControlType -eq 'Deny' })
    $allowed = @($added | Where-Object { $_.AccessControlType -eq 'Allow' })
    if ($denied.Count -ne 1 -or $allowed.Count -ne 1) {
        throw 'Failed to stage the explicit grant and deny before restart'
    }

    Invoke-StandardAccount -runName 'repair'
    Assert-PrivateList -expectedDeny $denied[0]
    Write-Host 'The second standard-user launch removed the extra grant and preserved the explicit deny'
}
finally {
    net user $name /delete | Out-Null
}
