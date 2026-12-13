import 'dart:io';
import 'dart:typed_data';

import 'package:file_picker/file_picker.dart' show FilePicker;
import 'package:flutter/widgets.dart';
import 'package:gal/gal.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import 'platform_bridge.dart';

class _IoGalleryBackend implements GalleryBackend {
  _IoGalleryBackend(this._dir);

  final Directory _dir;

  File get _index => File('${_dir.path}${Platform.pathSeparator}index.json');

  @override
  Future<String?> readIndex() async => (await _index.exists()) ? _index.readAsString() : null;

  @override
  Future<void> writeIndex(String json) async {
    final tmp = File('${_index.path}.tmp');
    await tmp.writeAsString(json);
    await tmp.rename(_index.path);
  }

  @override
  bool existsSync(String ref) => File(ref).existsSync();

  @override
  Future<String> writeImage(String id, Uint8List bytes) async {
    final file = File('${_dir.path}${Platform.pathSeparator}$id.png');
    await file.writeAsBytes(bytes, flush: true);
    return file.path;
  }

  @override
  Future<Uint8List> readImage(String ref) => File(ref).readAsBytes();

  @override
  Future<void> deleteImage(String ref) async {
    try {
      await File(ref).delete();
    } catch (_) {
      // Already gone.
    }
  }
}

Future<GalleryBackend> openGalleryBackend() async {
  final docs = await getApplicationDocumentsDirectory();
  final dir = Directory('${docs.path}${Platform.pathSeparator}acige_gallery');
  await dir.create(recursive: true);
  return _IoGalleryBackend(dir);
}

Future<Uint8List> readLocalBytes(String ref) => File(ref).readAsBytes();

ImageProvider<Object> localImageProvider(String ref) => FileImage(File(ref));

Widget buildLocalImage(
  String ref, {
  BoxFit fit = BoxFit.cover,
  int? cacheWidth,
  bool gaplessPlayback = true,
  ImageFrameBuilder? frameBuilder,
  ImageErrorWidgetBuilder? errorBuilder,
}) =>
    Image.file(
      File(ref),
      fit: fit,
      cacheWidth: cacheWidth,
      gaplessPlayback: gaplessPlayback,
      frameBuilder: frameBuilder,
      errorBuilder: errorBuilder,
    );

String deviceHostname() => Platform.localHostname;

Future<String?> exportImageBytes(Uint8List bytes, String fileName) async {
  if (Platform.isAndroid || Platform.isIOS) {
    if (!await Gal.hasPermission(toAlbum: true)) {
      final granted = await Gal.requestPermission(toAlbum: true);
      if (!granted) throw const FileSystemException('Photo library permission was not granted');
    }
    await Gal.putImageBytes(bytes, album: 'ACIGE', name: fileName.replaceAll('.png', ''));
    return 'Photos / ACIGE';
  }
  final uri = await FilePicker.saveFile(
    dialogTitle: 'Export image',
    fileName: fileName,
    bytes: bytes,
    mimeType: 'image/png',
  );
  if (uri == null) return null;
  return uri.scheme == 'file' ? uri.toFilePath() : uri.toString();
}

Future<void> shareImageBytes(Uint8List bytes, String fileName) async {
  final dir = await getTemporaryDirectory();
  final f = File('${dir.path}${Platform.pathSeparator}$fileName');
  await f.writeAsBytes(bytes, flush: true);
  await SharePlus.instance.share(ShareParams(files: [XFile(f.path, mimeType: 'image/png')]));
}
