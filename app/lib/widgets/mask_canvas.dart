import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';

enum MaskTool { pan, brush, eraser }

class MaskStroke {
  MaskStroke(this.radius, this.erase);

  final List<Offset> points = []; // normalised image coordinates (0..1)
  final double radius; // fraction of image width
  final bool erase;
}

/// Brush strokes in image space, independent of zoom and screen size.
class MaskController extends ChangeNotifier {
  final List<MaskStroke> _strokes = [];
  final List<MaskStroke> _redo = [];

  List<MaskStroke> get strokes => List.unmodifiable(_strokes);
  bool get isEmpty => !_strokes.any((s) => !s.erase);
  bool get canUndo => _strokes.isNotEmpty;
  bool get canRedo => _redo.isNotEmpty;

  void begin(Offset p, double radius, bool erase) {
    _strokes.add(MaskStroke(radius, erase)..points.add(p));
    _redo.clear();
    notifyListeners();
  }

  void extend(Offset p) {
    if (_strokes.isEmpty) return;
    _strokes.last.points.add(p);
    notifyListeners();
  }

  void undo() {
    if (_strokes.isEmpty) return;
    _redo.add(_strokes.removeLast());
    notifyListeners();
  }

  void redo() {
    if (_redo.isEmpty) return;
    _strokes.add(_redo.removeLast());
    notifyListeners();
  }

  void clear() {
    _strokes.clear();
    _redo.clear();
    notifyListeners();
  }

  /// White = regenerate, black = keep. Rendered at the image's own resolution.
  Future<Uint8List?> renderPng(int width, int height) async {
    if (isEmpty) return null;
    final rec = ui.PictureRecorder();
    final canvas = Canvas(rec);
    canvas.drawRect(Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()), Paint()..color = Colors.black);
    paintStrokes(canvas, Size(width.toDouble(), height.toDouble()), _strokes, Colors.white, Colors.black);
    final picture = rec.endRecording();
    final image = await picture.toImage(width, height);
    final data = await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    picture.dispose();
    return data?.buffer.asUint8List();
  }
}

void paintStrokes(Canvas canvas, Size size, List<MaskStroke> strokes, Color paintColor, Color? eraseColor) {
  for (final s in strokes) {
    final p = Paint()
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..style = PaintingStyle.stroke
      ..strokeWidth = s.radius * 2 * size.width
      ..isAntiAlias = true;
    if (s.erase) {
      if (eraseColor == null) {
        p.blendMode = BlendMode.clear;
      } else {
        p.color = eraseColor;
      }
    } else {
      p.color = paintColor;
    }
    final pts = s.points.map((o) => Offset(o.dx * size.width, o.dy * size.height)).toList();
    if (pts.length == 1) {
      canvas.drawCircle(pts.first, p.strokeWidth / 2, Paint()
        ..color = p.color
        ..blendMode = p.blendMode);
    } else {
      final path = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (final o in pts.skip(1)) {
        path.lineTo(o.dx, o.dy);
      }
      canvas.drawPath(path, p);
    }
  }
}

/// Shows [image] at its aspect ratio with a translucent mask overlay and brush input.
/// The zoom set in pan mode is kept while painting.
class MaskCanvas extends StatefulWidget {
  const MaskCanvas({
    super.key,
    required this.image,
    required this.imageSize,
    required this.controller,
    required this.tool,
    required this.brushFraction,
  });

  final ImageProvider image;
  final Size imageSize;
  final MaskController controller;
  final MaskTool tool;
  final double brushFraction; // brush radius as a fraction of image width

  @override
  State<MaskCanvas> createState() => _MaskCanvasState();
}

class _MaskCanvasState extends State<MaskCanvas> {
  final _tc = TransformationController();

  @override
  void dispose() {
    _tc.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final aspect = widget.imageSize.width / widget.imageSize.height;
    final painting = widget.tool != MaskTool.pan;
    final content = Center(
      child: AspectRatio(
        aspectRatio: aspect,
        child: LayoutBuilder(builder: (context, c) {
          Offset norm(Offset local) =>
              Offset((local.dx / c.maxWidth).clamp(0.0, 1.0), (local.dy / c.maxHeight).clamp(0.0, 1.0));
          final erase = widget.tool == MaskTool.eraser;
          return GestureDetector(
            onPanStart: painting ? (d) => widget.controller.begin(norm(d.localPosition), widget.brushFraction, erase) : null,
            onPanUpdate: painting ? (d) => widget.controller.extend(norm(d.localPosition)) : null,
            onTapUp: painting ? (d) => widget.controller.begin(norm(d.localPosition), widget.brushFraction, erase) : null,
            child: Stack(fit: StackFit.expand, children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: Image(image: widget.image, fit: BoxFit.fill, gaplessPlayback: true),
              ),
              IgnorePointer(
                child: ListenableBuilder(
                  listenable: widget.controller,
                  builder: (context, _) => CustomPaint(painter: _OverlayPainter(widget.controller.strokes)),
                ),
              ),
            ]),
          );
        }),
      ),
    );
    if (painting) {
      return ClipRect(child: Transform(transform: _tc.value, child: content));
    }
    return InteractiveViewer(transformationController: _tc, maxScale: 8, child: content);
  }
}

class _OverlayPainter extends CustomPainter {
  _OverlayPainter(this.strokes);

  final List<MaskStroke> strokes;

  @override
  void paint(Canvas canvas, Size size) {
    // Draw opaque strokes into a layer composited at 55% so overlaps do not stack.
    canvas.saveLayer(Offset.zero & size, Paint()..color = const Color(0x8C000000));
    paintStrokes(canvas, size, strokes, const Color(0xFFFF3B6B), null);
    canvas.restore();
  }

  @override
  bool shouldRepaint(_OverlayPainter old) => true;
}
