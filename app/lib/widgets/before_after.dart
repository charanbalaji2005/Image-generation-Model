import 'package:flutter/material.dart';

import '../theme/glass.dart';

/// Drag the divider to compare two images of the same framing.
class BeforeAfter extends StatefulWidget {
  const BeforeAfter({super.key, required this.before, required this.after, this.aspectRatio});

  final ImageProvider before;
  final ImageProvider after;
  final double? aspectRatio;

  @override
  State<BeforeAfter> createState() => _BeforeAfterState();
}

class _BeforeAfterState extends State<BeforeAfter> {
  double _split = 0.5;

  @override
  Widget build(BuildContext context) {
    final content = LayoutBuilder(builder: (context, c) {
      final w = c.maxWidth;
      return GestureDetector(
        behavior: HitTestBehavior.opaque,
        onHorizontalDragUpdate: (d) => setState(() => _split = (_split + d.delta.dx / w).clamp(0.0, 1.0)),
        onTapDown: (d) => setState(() => _split = (d.localPosition.dx / w).clamp(0.0, 1.0)),
        child: Stack(fit: StackFit.expand, children: [
          Image(image: widget.after, fit: BoxFit.contain, gaplessPlayback: true),
          ClipRect(
            clipper: _LeftClipper(_split),
            child: Image(image: widget.before, fit: BoxFit.contain, gaplessPlayback: true),
          ),
          Positioned(
            left: w * _split - 1,
            top: 0,
            bottom: 0,
            child: Container(width: 2, color: Colors.white.withValues(alpha: 0.9)),
          ),
          Positioned(
            left: (w * _split - 22).clamp(0.0, w - 44),
            top: 0,
            bottom: 0,
            child: const Center(
              child: Glass(
                radius: 22,
                blur: 10,
                padding: EdgeInsets.all(10),
                child: Icon(Icons.compare_arrows, size: 20),
              ),
            ),
          ),
          const Positioned(left: 12, top: 12, child: _Tag('Before')),
          const Positioned(right: 12, top: 12, child: _Tag('After')),
        ]),
      );
    });
    return widget.aspectRatio == null ? content : AspectRatio(aspectRatio: widget.aspectRatio!, child: content);
  }
}

class _Tag extends StatelessWidget {
  const _Tag(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Glass(
        radius: 12,
        blur: 10,
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        child: Text(text, style: Theme.of(context).textTheme.labelSmall),
      );
}

class _LeftClipper extends CustomClipper<Rect> {
  _LeftClipper(this.split);

  final double split;

  @override
  Rect getClip(Size size) => Rect.fromLTWH(0, 0, size.width * split, size.height);

  @override
  bool shouldReclip(_LeftClipper old) => old.split != split;
}
