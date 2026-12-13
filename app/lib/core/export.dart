import 'dart:typed_data';

import 'gallery_store.dart';
import 'image_ops.dart';
import 'platform_bridge.dart';

/// Export and share helpers. Metadata (prompt, settings) is stripped when the user asks for it.
class Exporter {
  static Future<Uint8List> _bytes(GalleryItem item, bool strip) async {
    final raw = await readLocalBytes(item.file);
    return strip ? ImageOps.stripMetadata(raw) : raw;
  }

  static String _name(GalleryItem item) => 'acige_${item.id.substring(0, 8)}.png';

  /// Returns a human-readable destination.
  static Future<String?> export(GalleryItem item, {required bool stripMetadata}) async =>
      exportImageBytes(await _bytes(item, stripMetadata), _name(item));

  static Future<void> share(GalleryItem item, {required bool stripMetadata}) async =>
      shareImageBytes(await _bytes(item, stripMetadata), _name(item));
}
