#!/usr/bin/env bash
# Generates the platform folders (not shipped), applies ACIGE's platform settings,
# fetches packages and runs the static checks and tests.
set -euo pipefail
cd "$(dirname "$0")/.."
flutter --version
flutter create --platforms=android,linux,macos,windows,web --org com.acige --project-name acige_studio .
dart run tool/patch_platforms.dart
flutter pub get
flutter analyze
flutter test
echo
echo "Run:   flutter run            (pick a device)"
echo "APK:   flutter build apk --release"
echo "Linux: flutter build linux --release"
