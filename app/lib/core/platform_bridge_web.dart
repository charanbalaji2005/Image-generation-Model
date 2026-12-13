import 'dart:typed_data';

import 'package:file_picker/file_picker.dart' show FilePicker;
import 'package:flutter/widgets.dart';
import 'package:share_plus/share_plus.dart';

import 'platform_bridge.dart';

final Map<String, Uint8List> _memImages = {};
String? _memIndex;

class _WebGalleryBackend implements GalleryBackend {
  @override
  Future<String?> readIndex() async => _memIndex;

  @override
  Future<void> writeIndex(String json) async {
    _memIndex = json;
  }

  @override
  bool existsSync(String ref) => _memImages.containsKey(ref);

  @override
  Future<String> writeImage(String id, Uint8List bytes) async {
    final ref = 'mem://$id.png';
    _memImages[ref] = bytes;
    return ref;
  }

  @override
  Future<Uint8List> readImage(String ref) => readLocalBytes(ref);

  @override
  Future<void> deleteImage(String ref) async {
    _memImages.remove(ref);
  }
}

Future<GalleryBackend> openGalleryBackend() async => _WebGalleryBackend();

Future<Uint8List> readLocalBytes(String ref) async {
  final bytes = _memImages[ref];
  if (bytes == null) throw StateError('Image $ref not found in browser session storage');
  return bytes;
}

ImageProvider<Object> localImageProvider(String ref) => MemoryImage(_memImages[ref] ?? Uint8List(0));

Widget buildLocalImage(
  String ref, {
  BoxFit fit = BoxFit.cover,
  int? cacheWidth,
  bool gaplessPlayback = true,
  ImageFrameBuilder? frameBuilder,
  ImageErrorWidgetBuilder? errorBuilder,
}) {
  final bytes = _memImages[ref];
  if (bytes == null) {
    return Builder(
      builder: (context) =>
          errorBuilder?.call(context, StateError('Missing image $ref'), StackTrace.empty) ?? const SizedBox.shrink(),
    );
  }
  return Image.memory(
    bytes,
    fit: fit,
    cacheWidth: cacheWidth,
    gaplessPlayback: gaplessPlayback,
    frameBuilder: frameBuilder,
    errorBuilder: errorBuilder,
  );
}

String deviceHostname() => 'Chrome Web';

Future<String?> exportImageBytes(Uint8List bytes, String fileName) async {
  final uri = await FilePicker.saveFile(
    dialogTitle: 'Export image',
    fileName: fileName,
    bytes: bytes,
    mimeType: 'image/png',
  );
  return uri?.toString() ?? 'Downloads / $fileName';
}

Future<void> shareImageBytes(Uint8List bytes, String fileName) async {
  await SharePlus.instance.share(
    ShareParams(files: [XFile.fromData(bytes, mimeType: 'image/png', name: fileName)]),
  );
}
