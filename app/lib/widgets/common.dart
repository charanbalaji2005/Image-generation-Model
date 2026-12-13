import 'package:flutter/material.dart';

import '../core/platform_bridge.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';

void toast(BuildContext context, String message) {
  ScaffoldMessenger.of(context)
    ..hideCurrentSnackBar()
    ..showSnackBar(SnackBar(content: Text(message), duration: const Duration(seconds: 3)));
}

class SectionLabel extends StatelessWidget {
  const SectionLabel(this.text, {super.key, this.trailing, this.padding = const EdgeInsets.fromLTRB(4, 18, 4, 10)});

  final String text;
  final Widget? trailing;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return Padding(
      padding: padding,
      child: Row(
        children: [
          Expanded(
            child: Text(text.toUpperCase(),
                style: t.textTheme.labelSmall?.copyWith(
                    letterSpacing: 1.4, fontWeight: FontWeight.w700, color: t.colorScheme.onSurfaceVariant)),
          ),
          if (trailing != null) trailing!,
        ],
      ),
    );
  }
}

/// Horizontally scrolling single-choice pills.
class ChoicePills<T> extends StatelessWidget {
  const ChoicePills({
    super.key,
    required this.values,
    required this.selected,
    required this.label,
    required this.onSelected,
    this.enabled,
  });

  final List<T> values;
  final T selected;
  final String Function(T) label;
  final ValueChanged<T> onSelected;
  final bool Function(T)? enabled;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    return SizedBox(
      height: 40,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 2),
        itemCount: values.length,
        separatorBuilder: (_, __) => const SizedBox(width: 8),
        itemBuilder: (context, i) {
          final v = values[i];
          final sel = v == selected;
          final ok = enabled?.call(v) ?? true;
          return ChoiceChip(
            label: Text(label(v), style: TextStyle(color: sel ? cs.surface : cs.onSurface)),
            selected: sel,
            onSelected: ok ? (_) => onSelected(v) : null,
          );
        },
      ),
    );
  }
}

class ConnectionPill extends StatelessWidget {
  const ConnectionPill({super.key, required this.status, required this.label, this.onTap});

  final ConnectionStatus status;
  final String label;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final color = switch (status) {
      ConnectionStatus.online => const Color(0xFF34C759),
      ConnectionStatus.connecting || ConnectionStatus.unknown => const Color(0xFFFFB020),
      ConnectionStatus.unpaired => const Color(0xFFFFB020),
      ConnectionStatus.offline => const Color(0xFFFF453A),
    };
    return InkWell(
      borderRadius: BorderRadius.circular(40),
      onTap: onTap,
      child: Glass(
        radius: 40,
        blur: 14,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          Container(width: 8, height: 8, decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
          const SizedBox(width: 8),
          ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 180),
            child: Text(label, overflow: TextOverflow.ellipsis, style: Theme.of(context).textTheme.labelMedium),
          ),
        ]),
      ),
    );
  }
}

class EmptyState extends StatelessWidget {
  const EmptyState({super.key, required this.icon, required this.title, required this.message, this.action});

  final IconData icon;
  final String title;
  final String message;
  final Widget? action;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          Icon(icon, size: 40, color: t.colorScheme.onSurfaceVariant),
          const SizedBox(height: 14),
          Text(title, style: t.textTheme.titleMedium, textAlign: TextAlign.center),
          const SizedBox(height: 6),
          Text(message,
              style: t.textTheme.bodyMedium?.copyWith(color: t.colorScheme.onSurfaceVariant),
              textAlign: TextAlign.center),
          if (action != null) ...[const SizedBox(height: 18), action!],
        ]),
      ),
    );
  }
}

/// Local image with a skeleton while decoding and a soft fade-in.
class LocalImage extends StatelessWidget {
  const LocalImage(this.path, {super.key, this.fit = BoxFit.cover, this.aspectRatio, this.cacheWidth});

  final String path;
  final BoxFit fit;
  final double? aspectRatio;
  final int? cacheWidth;

  @override
  Widget build(BuildContext context) {
    return buildLocalImage(
      path,
      fit: fit,
      cacheWidth: cacheWidth,
      gaplessPlayback: true,
      frameBuilder: (context, child, frame, sync) {
        if (sync || frame != null) {
          return AnimatedOpacity(opacity: 1, duration: const Duration(milliseconds: 250), child: child);
        }
        return Skeleton(aspectRatio: aspectRatio ?? 1);
      },
      errorBuilder: (context, error, stack) => const Center(child: Icon(Icons.broken_image_outlined)),
    );
  }
}

class LabeledSlider extends StatelessWidget {
  const LabeledSlider({
    super.key,
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.onChanged,
    this.divisions,
    this.format,
  });

  final String label;
  final double value;
  final double min;
  final double max;
  final int? divisions;
  final ValueChanged<double> onChanged;
  final String Function(double)? format;

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return Row(children: [
      SizedBox(width: 104, child: Text(label, style: t.textTheme.bodyMedium)),
      Expanded(
        child: Slider(value: value.clamp(min, max), min: min, max: max, divisions: divisions, onChanged: onChanged),
      ),
      SizedBox(
        width: 52,
        child: Text(format?.call(value) ?? value.toStringAsFixed(2),
            textAlign: TextAlign.right,
            style: t.textTheme.labelMedium?.copyWith(fontFeatures: const [FontFeature.tabularFigures()])),
      ),
    ]);
  }
}
