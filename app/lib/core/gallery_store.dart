import 'dart:convert';
import 'dart:math';

import 'package:flutter/foundation.dart';

import 'platform_bridge.dart';

/// One image in the local library. Images and metadata never leave the device
/// unless the user exports or shares them.
class GalleryItem {
  GalleryItem({
    required this.id,
    required this.file,
    required this.createdAt,
    required this.kind,
    this.prompt = '',
    this.model = '',
    this.seed,
    this.width = 0,
    this.height = 0,
    this.favourite = false,
    this.collections = const <String>[],
    this.parentId,
    this.serverImageId,
    this.meta = const <String, dynamic>{},
  });

  final String id;
  final String file;
  final DateTime createdAt;
  final String kind; // generation | edit | import
  final String prompt;
  final String model;
  final int? seed;
  final int width;
  final int height;
  bool favourite;
  List<String> collections;
  final String? parentId;
  final String? serverImageId;
  final Map<String, dynamic> meta;

  double get aspect => (width > 0 && height > 0) ? width / height : 1.0;

  Map<String, dynamic> toJson() => {
        'id': id,
        'file': file,
        'created_at': createdAt.toIso8601String(),
        'kind': kind,
        'prompt': prompt,
        'model': model,
        'seed': seed,
        'width': width,
        'height': height,
        'favourite': favourite,
        'collections': collections,
        'parent_id': parentId,
        'server_image_id': serverImageId,
        'meta': meta,
      };

  factory GalleryItem.fromJson(Map<String, dynamic> j) => GalleryItem(
        id: j['id'] as String,
        file: j['file'] as String,
        createdAt: DateTime.tryParse(j['created_at'] as String? ?? '') ?? DateTime.now(),
        kind: j['kind'] as String? ?? 'generation',
        prompt: j['prompt'] as String? ?? '',
        model: j['model'] as String? ?? '',
        seed: (j['seed'] as num?)?.toInt(),
        width: (j['width'] as num?)?.toInt() ?? 0,
        height: (j['height'] as num?)?.toInt() ?? 0,
        favourite: j['favourite'] as bool? ?? false,
        collections: (j['collections'] as List?)?.cast<String>().toList() ?? <String>[],
        parentId: j['parent_id'] as String?,
        serverImageId: j['server_image_id'] as String?,
        meta: (j['meta'] as Map?)?.cast<String, dynamic>() ?? const <String, dynamic>{},
      );
}

class GalleryStore extends ChangeNotifier {
  GalleryStore._(this._backend);

  final GalleryBackend _backend;
  final List<GalleryItem> _items = [];
  bool loaded = false;

  static Future<GalleryStore> open() async {
    final store = GalleryStore._(await openGalleryBackend());
    await store._load();
    return store;
  }

  List<GalleryItem> get items => List.unmodifiable(_items);

  Set<String> get collections => {for (final i in _items) ...i.collections};

  GalleryItem? byId(String id) {
    for (final i in _items) {
      if (i.id == id) return i;
    }
    return null;
  }

  Future<void> _load() async {
    final raw = await _backend.readIndex();
    if (raw != null) {
      try {
        final list = jsonDecode(raw) as List;
        for (final e in list) {
          final item = GalleryItem.fromJson(Map<String, dynamic>.from(e as Map));
          if (_backend.existsSync(item.file)) _items.add(item);
        }
      } catch (e) {
        debugPrint('gallery index unreadable: $e');
      }
    }
    _items.sort((a, b) => b.createdAt.compareTo(a.createdAt));
    loaded = true;
    notifyListeners();
  }

  Future<void> _persist() => _backend.writeIndex(jsonEncode(_items.map((e) => e.toJson()).toList()));

  String _newId() {
    final r = Random.secure();
    return List.generate(16, (_) => r.nextInt(256).toRadixString(16).padLeft(2, '0')).join();
  }

  Future<GalleryItem> add(
    Uint8List pngBytes, {
    required String kind,
    String prompt = '',
    String model = '',
    int? seed,
    int width = 0,
    int height = 0,
    String? parentId,
    String? serverImageId,
    Map<String, dynamic> meta = const {},
  }) async {
    final id = _newId();
    final ref = await _backend.writeImage(id, pngBytes);
    final item = GalleryItem(
      id: id,
      file: ref,
      createdAt: DateTime.now(),
      kind: kind,
      prompt: prompt,
      model: model,
      seed: seed,
      width: width,
      height: height,
      parentId: parentId,
      serverImageId: serverImageId,
      meta: meta,
      collections: <String>[],
    );
    _items.insert(0, item);
    await _persist();
    notifyListeners();
    return item;
  }

  Future<GalleryItem> duplicate(GalleryItem src) async {
    final bytes = await _backend.readImage(src.file);
    return add(bytes,
        kind: src.kind,
        prompt: src.prompt,
        model: src.model,
        seed: src.seed,
        width: src.width,
        height: src.height,
        parentId: src.parentId,
        meta: src.meta);
  }

  Future<void> toggleFavourite(GalleryItem item) async {
    item.favourite = !item.favourite;
    await _persist();
    notifyListeners();
  }

  Future<void> addToCollection(Iterable<GalleryItem> items, String name) async {
    for (final i in items) {
      if (!i.collections.contains(name)) i.collections = [...i.collections, name];
    }
    await _persist();
    notifyListeners();
  }

  Future<void> delete(Iterable<GalleryItem> items) async {
    final ids = items.map((e) => e.id).toSet();
    for (final i in _items.where((e) => ids.contains(e.id)).toList()) {
      await _backend.deleteImage(i.file);
    }
    _items.removeWhere((e) => ids.contains(e.id));
    await _persist();
    notifyListeners();
  }

  /// Removes generation metadata (prompts, settings) from the library while keeping the images.
  Future<void> clearMetadata() async {
    final cleaned = _items
        .map((i) => GalleryItem(
              id: i.id,
              file: i.file,
              createdAt: i.createdAt,
              kind: i.kind,
              width: i.width,
              height: i.height,
              favourite: i.favourite,
              collections: i.collections,
            ))
        .toList();
    _items
      ..clear()
      ..addAll(cleaned);
    await _persist();
    notifyListeners();
  }

  List<GalleryItem> search(String q, {String filter = 'all'}) {
    final query = q.trim().toLowerCase();
    return _items.where((i) {
      final okFilter = switch (filter) {
        'all' => true,
        'favourites' => i.favourite,
        'generations' => i.kind == 'generation',
        'edits' => i.kind == 'edit',
        'imports' => i.kind == 'import',
        _ => i.collections.contains(filter),
      };
      if (!okFilter) return false;
      if (query.isEmpty) return true;
      return i.prompt.toLowerCase().contains(query) ||
          i.model.toLowerCase().contains(query) ||
          '${i.seed}'.contains(query) ||
          i.collections.any((c) => c.toLowerCase().contains(query));
    }).toList();
  }
}
