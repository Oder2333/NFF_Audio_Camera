param(
    [Parameter(Mandatory = $true)]
    [string]$RepoUrl,

    [string]$Branch = "main",
    [string]$CommitMessage = "Add speech arousal valence project"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git was not found in PATH. Please install Git or add git.exe to PATH, then rerun this script."
}

Write-Host "Checking repository..." -ForegroundColor Cyan

if (-not (Test-Path ".git")) {
    git init
}

$filesToAdd = @(
    "README.md",
    "requirements.txt",
    ".gitignore",
    "publish_to_github.ps1",
    "docs",
    "scripts",
    "download_iemocap_hf.py",
    "check_iemocap_audio_quality.py",
    "data/README.md",
    "outputs/README.md"
)

Write-Host "Staging project files..." -ForegroundColor Cyan
git add -- $filesToAdd

Write-Host "Creating commit..." -ForegroundColor Cyan
$hasStagedChanges = git diff --cached --name-only
if ($hasStagedChanges) {
    git commit -m $CommitMessage
} else {
    Write-Host "No staged changes to commit." -ForegroundColor Yellow
}

Write-Host "Configuring branch and remote..." -ForegroundColor Cyan
git branch -M $Branch

$existingOrigin = git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0) {
    git remote set-url origin $RepoUrl
} else {
    git remote add origin $RepoUrl
}

Write-Host "Pushing to GitHub..." -ForegroundColor Cyan
git push -u origin $Branch

Write-Host "Done." -ForegroundColor Green
