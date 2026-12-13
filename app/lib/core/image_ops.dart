import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Exact, on-device (non-generative) image operations. They run in a background
/// isolate and work on raw RGBA bytes so results are deterministic.
class Adjustments {
  const Adjustments({
    this.brightness = 0,
    this.contrast = 0,
    this.saturation = 0,
    this.exposure = 0,
    this.warmth = 0,
    this.sharpness = 0,
  });

  final double brightness; // -1..1
  final double contrast; // -1..1
  final double saturation; // -1..1
  final double exposure; // stops, -2..2
  final double warmth; // -1..1
  final double sharpness; // 0..1

  bool get isIdentity =>
      brightness == 0 && contrast == 0 && saturation == 0 && exposure == 0 && warmth == 0 && sharpness == 0;

  Adjustments copyWith({
    double? brightness,
    double? contrast,
    double? saturation,
    double? exposure,
    double? warmth,
    double? sharpness,
  }) =>
      Adjustments(
        brightness: brightness ?? this.brightness,
        contrast: contrast ?? this.contrast,
        saturation: saturation ?? this.saturation,
        exposure: exposure ?? this.exposure,
        warmth: warmth ?? this.warmth,
        sharpness: sharpness ?? this.sharpness,
      );
}

enum ImageFilter { mono, noir, sepia, vivid, fade, vignette }

enum TextPlacement { top, center, bottom }

class _Rgba {
  _Rgba(this.w, this.h, this.data);

  final int w;
  final int h;
  final Uint8List data;

  static _Rgba decode(Uint8List bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) throw const FormatException('Unsupported image');
    final im = decoded.convert(format: img.Format.uint8, numChannels: 4);
    return _Rgba(im.width, im.height, Uint8List.fromList(im.getBytes(order: img.ChannelOrder.rgba)));
  }

  img.Image toImage() => img.Image.fromBytes(
      width: w, height: h, bytes: data.buffer, numChannels: 4, order: img.ChannelOrder.rgba);

  Uint8List encode() => Uint8List.fromList(img.encodePng(toImage()));
}

int _c(double v) => v < 0 ? 0 : (v > 255 ? 255 : v.round());

Uint8List _adjust(Uint8List png, Adjustments a) {
  final im = _Rgba.decode(png);
  final d = im.data;
  final expo = math.pow(2, a.exposure).toDouble();
  final cf = 1 + a.contrast;
  final bo = 255 * a.brightness * 0.5;
  final sf = 1 + a.saturation;
  final wr = 1 + a.warmth * 0.12;
  final wb = 1 - a.warmth * 0.12;
  for (var i = 0; i < d.length; i += 4) {
    var r = d[i] * expo, g = d[i + 1] * expo, b = d[i + 2] * expo;
    r = (r - 128) * cf + 128 + bo;
    g = (g - 128) * cf + 128 + bo;
    b = (b - 128) * cf + 128 + bo;
    final l = 0.299 * r + 0.587 * g + 0.114 * b;
    r = l + (r - l) * sf;
    g = l + (g - l) * sf;
    b = l + (b - l) * sf;
    d[i] = _c(r * wr);
    d[i + 1] = _c(g);
    d[i + 2] = _c(b * wb);
  }
  if (a.sharpness > 0) {
    final blurred = img.gaussianBlur(im.toImage().clone(), radius: 2);
    final bd = blurred.getBytes(order: img.ChannelOrder.rgba);
    final k = a.sharpness * 1.5;
    for (var i = 0; i < d.length; i += 4) {
      for (var c = 0; c < 3; c++) {
        d[i + c] = _c(d[i + c] + k * (d[i + c] - bd[i + c]));
      }
    }
  }
  return im.encode();
}

Uint8List _filter(Uint8List png, ImageFilter f) {
  final im = _Rgba.decode(png);
  final d = im.data;
  final cx = im.w / 2, cy = im.h / 2;
  final maxR = math.sqrt(cx * cx + cy * cy);
  for (var y = 0; y < im.h; y++) {
    for (var x = 0; x < im.w; x++) {
      final i = (y * im.w + x) * 4;
      final r = d[i].toDouble(), g = d[i + 1].toDouble(), b = d[i + 2].toDouble();
      final l = 0.299 * r + 0.587 * g + 0.114 * b;
      switch (f) {
        case ImageFilter.mono:
          d[i] = d[i + 1] = d[i + 2] = _c(l);
        case ImageFilter.noir:
          final v = _c((l - 128) * 1.35 + 128);
          d[i] = d[i + 1] = d[i + 2] = v;
        case ImageFilter.sepia:
          d[i] = _c(0.393 * r + 0.769 * g + 0.189 * b);
          d[i + 1] = _c(0.349 * r + 0.686 * g + 0.168 * b);
          d[i + 2] = _c(0.272 * r + 0.534 * g + 0.131 * b);
        case ImageFilter.vivid:
          d[i] = _c(((l + (r - l) * 1.35) - 128) * 1.08 + 128);
          d[i + 1] = _c(((l + (g - l) * 1.35) - 128) * 1.08 + 128);
          d[i + 2] = _c(((l + (b - l) * 1.35) - 128) * 1.08 + 128);
        case ImageFilter.fade:
          d[i] = _c((r - 128) * 0.85 + 128 + 14);
          d[i + 1] = _c((g - 128) * 0.85 + 128 + 14);
          d[i + 2] = _c((b - 128) * 0.85 + 128 + 18);
        case ImageFilter.vignette:
          final dx = x - cx, dy = y - cy;
          final t = math.sqrt(dx * dx + dy * dy) / maxR;
          final k = 1 - 0.55 * math.pow(t, 2.2);
          d[i] = _c(r * k);
          d[i + 1] = _c(g * k);
          d[i + 2] = _c(b * k);
      }
    }
  }
  return im.encode();
}

Uint8List _cropAspect(Uint8List png, double aspect) {
  final src = img.decodeImage(png)!;
  var w = src.width, h = src.height;
  if (w / h > aspect) {
    w = (h * aspect).round();
  } else {
    h = (w / aspect).round();
  }
  final x = ((src.width - w) / 2).round(), y = ((src.height - h) / 2).round();
  return Uint8List.fromList(img.encodePng(img.copyCrop(src, x: x, y: y, width: w, height: h)));
}

Uint8List _rotate(Uint8List png, int degrees) {
  final src = img.decodeImage(png)!;
  return Uint8List.fromList(img.encodePng(img.copyRotate(src, angle: degrees)));
}

Uint8List _flip(Uint8List png) {
  final src = img.decodeImage(png)!;
  return Uint8List.fromList(img.encodePng(img.flipHorizontal(src)));
}

Uint8List _resize(Uint8List png, double scale) {
  final src = img.decodeImage(png)!;
  final w = math.max(16, (src.width * scale).round()), h = math.max(16, (src.height * scale).round());
  return Uint8List.fromList(
      img.encodePng(img.copyResize(src, width: w, height: h, interpolation: img.Interpolation.cubic)));
}

Uint8List _blend(Uint8List png, Uint8List otherPng, double opacity) {
  final base = _Rgba.decode(png);
  final other = img.decodeImage(otherPng)!;
  final o = img.copyResize(other, width: base.w, height: base.h, interpolation: img.Interpolation.cubic)
      .convert(format: img.Format.uint8, numChannels: 4)
      .getBytes(order: img.ChannelOrder.rgba);
  final d = base.data;
  for (var i = 0; i < d.length; i += 4) {
    final a = opacity * (o[i + 3] / 255.0);
    for (var c = 0; c < 3; c++) {
      d[i + c] = _c(d[i + c] * (1 - a) + o[i + c] * a);
    }
  }
  return base.encode();
}

int _textWidth(img.BitmapFont font, String text) {
  var w = 0;
  for (final cu in text.codeUnits) {
    w += font.characters[cu]?.xAdvance ?? (font.size ~/ 2);
  }
  return w;
}

Uint8List _text(Uint8List png, String text, double relSize, bool white, TextPlacement place) {
  final base = _Rgba.decode(png);
  final font = img.arial48;
  final tw = math.max(1, _textWidth(font, text)), th = font.lineHeight + 8;
  final layer = img.Image(width: tw + 16, height: th, numChannels: 4);
  img.drawString(layer, text, font: font, x: 8, y: 4,
      color: white ? img.ColorRgba8(255, 255, 255, 255) : img.ColorRgba8(0, 0, 0, 255));
  final targetH = math.max(12, (base.h * relSize).round());
  final scale = targetH / th;
  final scaled = img.copyResize(layer,
      width: math.max(1, (layer.width * scale).round()), height: targetH, interpolation: img.Interpolation.cubic);
  final sx = ((base.w - scaled.width) / 2).round();
  final sy = switch (place) {
    TextPlacement.top => (base.h * 0.06).round(),
    TextPlacement.center => ((base.h - scaled.height) / 2).round(),
    TextPlacement.bottom => (base.h * 0.94 - scaled.height).round(),
  };
  final sd = scaled.getBytes(order: img.ChannelOrder.rgba);
  final d = base.data;
  for (var y = 0; y < scaled.height; y++) {
    final by = sy + y;
    if (by < 0 || by >= base.h) continue;
    for (var x = 0; x < scaled.width; x++) {
      final bx = sx + x;
      if (bx < 0 || bx >= base.w) continue;
      final si = (y * scaled.width + x) * 4, di = (by * base.w + bx) * 4;
      final a = sd[si + 3] / 255.0;
      if (a == 0) continue;
      for (var c = 0; c < 3; c++) {
        d[di + c] = _c(d[di + c] * (1 - a) + sd[si + c] * a);
      }
    }
  }
  return base.encode();
}

Uint8List _stripMetadata(Uint8List png) {
  final src = img.decodeImage(png)!;
  src.textData = null;
  return Uint8List.fromList(img.encodePng(src));
}

(int, int) _size(Uint8List bytes) {
  final d = img.decodeImage(bytes)!;
  return (d.width, d.height);
}

Uint8List _toPng(Uint8List bytes) => Uint8List.fromList(img.encodePng(img.decodeImage(bytes)!));

/// Public async API. Every call runs off the UI thread.
class ImageOps {
  static Future<Uint8List> adjust(Uint8List png, Adjustments a) => Isolate.run(() => _adjust(png, a));
  static Future<Uint8List> filter(Uint8List png, ImageFilter f) => Isolate.run(() => _filter(png, f));
  static Future<Uint8List> cropToAspect(Uint8List png, double aspect) => Isolate.run(() => _cropAspect(png, aspect));
  static Future<Uint8List> rotate(Uint8List png, int degrees) => Isolate.run(() => _rotate(png, degrees));
  static Future<Uint8List> flip(Uint8List png) => Isolate.run(() => _flip(png));
  static Future<Uint8List> resize(Uint8List png, double scale) => Isolate.run(() => _resize(png, scale));
  static Future<Uint8List> blend(Uint8List png, Uint8List other, double opacity) =>
      Isolate.run(() => _blend(png, other, opacity));
  static Future<Uint8List> text(Uint8List png, String text,
          {double relSize = 0.08, bool white = true, TextPlacement place = TextPlacement.bottom}) =>
      Isolate.run(() => _text(png, text, relSize, white, place));
  static Future<Uint8List> stripMetadata(Uint8List png) => Isolate.run(() => _stripMetadata(png));
  static Future<(int, int)> size(Uint8List bytes) => Isolate.run(() => _size(bytes));
  static Future<Uint8List> toPng(Uint8List bytes) => Isolate.run(() => _toPng(bytes));
}
