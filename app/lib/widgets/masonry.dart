import 'package:flutter/material.dart';

/// Minimal masonry layout as a sliver: items go to the currently shortest column.
class SliverMasonry extends StatelessWidget {
  const SliverMasonry({
    super.key,
    required this.itemCount,
    required this.aspectOf,
    required this.itemBuilder,
    this.spacing = 10,
    this.minColumnWidth = 170,
  });

  final int itemCount;
  final double Function(int index) aspectOf; // width / height
  final Widget Function(BuildContext context, int index) itemBuilder;
  final double spacing;
  final double minColumnWidth;

  @override
  Widget build(BuildContext context) {
    return SliverLayoutBuilder(builder: (context, constraints) {
      final width = constraints.crossAxisExtent;
      final cols = (width / minColumnWidth).floor().clamp(2, 6);
      final colWidth = (width - spacing * (cols - 1)) / cols;
      final heights = List<double>.filled(cols, 0);
      final columns = List.generate(cols, (_) => <int>[]);
      for (var i = 0; i < itemCount; i++) {
        var target = 0;
        for (var c = 1; c < cols; c++) {
          if (heights[c] < heights[target]) target = c;
        }
        columns[target].add(i);
        final a = aspectOf(i);
        heights[target] += colWidth / (a <= 0 ? 1 : a) + spacing;
      }
      return SliverToBoxAdapter(
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (var c = 0; c < cols; c++) ...[
              if (c > 0) SizedBox(width: spacing),
              SizedBox(
                width: colWidth,
                child: Column(children: [
                  for (final i in columns[c])
                    Padding(
                      padding: EdgeInsets.only(bottom: spacing),
                      child: AspectRatio(
                        aspectRatio: aspectOf(i) <= 0 ? 1 : aspectOf(i),
                        child: itemBuilder(context, i),
                      ),
                    ),
                ]),
              ),
            ],
          ],
        ),
      );
    });
  }
}
