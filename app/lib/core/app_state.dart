import 'package:flutter/foundation.dart';

import 'gallery_store.dart';

/// Cross-screen navigation and hand-offs (reuse prompt, open in editor).
class AppState extends ChangeNotifier {
  int navIndex = 0;

  /// A generation "recipe" pushed from the gallery (prompt reuse, seed reuse, regenerate).
  Map<String, dynamic>? pendingRecipe;
  bool autoGenerate = false;

  GalleryItem? editTarget;

  void go(int index) {
    if (navIndex == index) return;
    navIndex = index;
    notifyListeners();
  }

  void reuse(Map<String, dynamic> recipe, {bool generate = false}) {
    pendingRecipe = recipe;
    autoGenerate = generate;
    navIndex = 0;
    notifyListeners();
  }

  Map<String, dynamic>? takeRecipe() {
    final r = pendingRecipe;
    pendingRecipe = null;
    return r;
  }

  void openInEditor(GalleryItem item) {
    editTarget = item;
    navIndex = 1;
    notifyListeners();
  }

  GalleryItem? takeEditTarget() {
    final t = editTarget;
    editTarget = null;
    return t;
  }
}
