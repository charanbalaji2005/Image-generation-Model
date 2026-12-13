# ACIGE Studio (Flutter)

The client for the ACIGE server. See ../README.md for the full picture.

    ./tool/setup.sh      # or .\tool\setup.ps1 on Windows
    flutter run

Structure:
- lib/core: API client (HTTP + WebSocket with polling fallback), settings and pairing, local
  gallery store, job controller (real progress only), exact on-device image operations, export
- lib/screens: Create, Edit (AI edit, brush mask, adjust, filters, crop/rotate/resize, text,
  blend, undo/redo, before/after), Gallery (masonry, search, favourites, collections, batch
  actions), Viewer, Models, Adapters, Settings
- lib/widgets: glass surfaces, ambient background, progress panel, mask canvas, masonry,
  before/after slider
- tool/patch_platforms.dart: Android/macOS permissions after `flutter create`
