# Generates the platform folders (not shipped), applies ACIGE's platform settings,
# fetches packages and runs the static checks and tests.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
flutter --version
flutter create --platforms=android,windows,web --org com.acige --project-name acige_studio .
dart run tool/patch_platforms.dart
flutter pub get
flutter analyze
flutter test
Write-Host ""
Write-Host "Run:     flutter run -d windows"
Write-Host "APK:     flutter build apk --release"
Write-Host "Windows: flutter build windows --release"
