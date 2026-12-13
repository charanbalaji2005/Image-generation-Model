import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';

/// Frosted "liquid glass" surface: background blur, translucent fill, hairline border, soft top highlight.
class Glass extends StatelessWidget {
  const Glass({
    super.key,
    required this.child,
    this.padding = const EdgeInsets.all(16),
    this.radius = 24,
    this.blur = 22,
    this.strong = false,
  });

  final Widget child;
  final EdgeInsetsGeometry padding;
  final double radius;
  final double blur;
  final bool strong;

  @override
  Widget build(BuildContext context) {
    final dark = Theme.of(context).brightness == Brightness.dark;
    const base = Colors.white;
    final fill = dark ? base.withValues(alpha: strong ? 0.10 : 0.06) : base.withValues(alpha: strong ? 0.78 : 0.58);
    final edge = (dark ? Colors.white : Colors.black).withValues(alpha: dark ? 0.10 : 0.07);
    final br = BorderRadius.circular(radius);
    return ClipRRect(
      borderRadius: br,
      child: BackdropFilter(
        filter: ui.ImageFilter.blur(sigmaX: blur, sigmaY: blur),
        child: DecoratedBox(
          decoration: BoxDecoration(
            borderRadius: br,
            color: fill,
            border: Border.all(color: edge),
            gradient: LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [
                Colors.white.withValues(alpha: dark ? 0.07 : 0.35),
                Colors.white.withValues(alpha: 0.0),
              ],
            ),
          ),
          child: Material(
            type: MaterialType.transparency,
            child: Padding(padding: padding, child: child),
          ),
        ),
      ),
    );
  }
}

/// Slow-moving monochrome light fields behind the UI. Static when the OS asks for reduced motion.
class AmbientBackground extends StatefulWidget {
  const AmbientBackground({super.key, required this.child});

  final Widget child;

  @override
  State<AmbientBackground> createState() => _AmbientBackgroundState();
}

class _AmbientBackgroundState extends State<AmbientBackground> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(seconds: 48));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final reduce = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    if (reduce) {
      _c.stop();
    } else if (!_c.isAnimating) {
      _c.repeat();
    }
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final dark = Theme.of(context).brightness == Brightness.dark;
    return Stack(
      fit: StackFit.expand,
      children: [
        ColoredBox(color: Theme.of(context).scaffoldBackgroundColor),
        RepaintBoundary(
          child: AnimatedBuilder(
            animation: _c,
            builder: (context, _) => CustomPaint(painter: _FieldPainter(_c.value, dark)),
          ),
        ),
        widget.child,
      ],
    );
  }
}

class _FieldPainter extends CustomPainter {
  _FieldPainter(this.t, this.dark);

  final double t;
  final bool dark;

  @override
  void paint(Canvas canvas, Size size) {
    final a = t * 2 * math.pi;
    final blobs = <(Offset, double, double)>[
      (Offset(0.18 + 0.06 * math.sin(a), 0.12 + 0.05 * math.cos(a)), 0.55, dark ? 0.09 : 0.06),
      (Offset(0.86 + 0.05 * math.cos(a * 0.7), 0.40 + 0.06 * math.sin(a * 0.7)), 0.45, dark ? 0.06 : 0.05),
      (Offset(0.40 + 0.07 * math.sin(a * 0.5 + 1), 0.92 + 0.04 * math.cos(a * 0.5)), 0.60, dark ? 0.07 : 0.05),
    ];
    final m = math.max(size.width, size.height);
    for (final (pos, r, alpha) in blobs) {
      final c = Offset(pos.dx * size.width, pos.dy * size.height);
      final paint = Paint()
        ..shader = RadialGradient(colors: [
          (dark ? Colors.white : Colors.black).withValues(alpha: alpha),
          (dark ? Colors.white : Colors.black).withValues(alpha: 0),
        ]).createShader(Rect.fromCircle(center: c, radius: r * m));
      canvas.drawCircle(c, r * m, paint);
    }
  }

  @override
  bool shouldRepaint(_FieldPainter old) => old.t != t || old.dark != dark;
}

/// Shimmering placeholder used while images and lists load.
class Skeleton extends StatefulWidget {
  const Skeleton({super.key, this.height, this.width, this.radius = 18, this.aspectRatio});

  final double? height;
  final double? width;
  final double radius;
  final double? aspectRatio;

  @override
  State<Skeleton> createState() => _SkeletonState();
}

class _SkeletonState extends State<Skeleton> with SingleTickerProviderStateMixin {
  late final AnimationController _c =
      AnimationController(vsync: this, duration: const Duration(milliseconds: 1400))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final fg = Theme.of(context).colorScheme.onSurface;
    Widget box = AnimatedBuilder(
      animation: _c,
      builder: (context, _) => DecoratedBox(
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(widget.radius),
          gradient: LinearGradient(
            begin: Alignment(-1.5 + 3 * _c.value, 0),
            end: Alignment(-0.5 + 3 * _c.value, 0),
            colors: [fg.withValues(alpha: 0.05), fg.withValues(alpha: 0.11), fg.withValues(alpha: 0.05)],
          ),
        ),
        child: SizedBox(width: widget.width, height: widget.height),
      ),
    );
    if (widget.aspectRatio != null) box = AspectRatio(aspectRatio: widget.aspectRatio!, child: box);
    return box;
  }
}
