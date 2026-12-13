import 'dart:typed_data';

import 'package:flutter/widgets.dart';

import 'platform_bridge_web.dart' if (dart.library.io) 'platform_bridge_io.dart' as impl;

/// Platform-specific backing store for local gallery images and metadata.
abstract interface class GalleryBackend {
  Future<String?> readIndex();
  Future<void> writeIndex(String json);
  bool existsSync(String ref);
  Future<String> writeImage(String id, Uint8List bytes);
  Future<Uint8List> readImage(String ref);
  Future<void> deleteImage(String ref);
}

Future<GalleryBackend> openGalleryBackend() => impl.openGalleryBackend();

Future<Uint8List> readLocalBytes(String ref) => impl.readLocalBytes(ref);

ImageProvider<Object> localImageProvider(String ref) => impl.localImageProvider(ref);

Widget buildLocalImage(
  String ref, {
  BoxFit fit = BoxFit.cover,
  int? cacheWidth,
  bool gaplessPlayback = true,
  ImageFrameBuilder? frameBuilder,
  ImageErrorWidgetBuilder? errorBuilder,
}) =>
    impl.buildLocalImage(
      ref,
      fit: fit,
      cacheWidth: cacheWidth,
      gaplessPlayback: gaplessPlayback,
      frameBuilder: frameBuilder,
      errorBuilder: errorBuilder,
    );

String deviceHostname() => impl.deviceHostname();

Future<String?> exportImageBytes(Uint8List bytes, String fileName) => impl.exportImageBytes(bytes, fileName);

Future<void> shareImageBytes(Uint8List bytes, String fileName) => impl.shareImageBytes(bytes, fileName);
