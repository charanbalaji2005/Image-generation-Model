import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../core/app_state.dart';
import '../core/catalog.dart';
import '../core/export.dart';
import '../core/gallery_store.dart';
import '../core/platform_bridge.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/before_after.dart';
import '../widgets/common.dart';

class ViewerScreen extends StatelessWidget {
  const ViewerScreen({super.key, required this.item, this.heroTag});

  final GalleryItem item;
  final String? heroTag;

  @override
  Widget build(BuildContext context) {
    final gallery = context.watch<GalleryStore>();
    final settings = context.read<SettingsStore>();
    final parent = item.parentId == null ? null : gallery.byId(item.parentId!);
    return Scaffold(
      backgroundColor: Colors.black,
      extendBodyBehindAppBar: true,
      appBar: AppBar(
        foregroundColor: Colors.white,
        actions: [
          IconButton(
            tooltip: item.favourite ? 'Remove favourite' : 'Favourite',
            icon: Icon(item.favourite ? Icons.favorite : Icons.favorite_border),
            onPressed: () async {
              settings.tap();
              await gallery.toggleFavourite(item);
              final sid = item.serverImageId;
              if (sid != null && settings.status == ConnectionStatus.online) {
                // Favourites feed the router's per-category history (best effort).
                settings.api.feedback(sid, item.favourite).ignore();
              }
            },
          ),
          IconButton(tooltip: 'Details', icon: const Icon(Icons.info_outline), onPressed: () => _info(context)),
          PopupMenuButton<String>(
            onSelected: (v) => _menu(context, v, parent),
            itemBuilder: (_) => [
              const PopupMenuItem(value: 'seed', child: Text('Reuse prompt and seed')),
              const PopupMenuItem(value: 'duplicate', child: Text('Duplicate')),
              if (parent != null) const PopupMenuItem(value: 'compare', child: Text('Compare with original')),
              const PopupMenuItem(value: 'collection', child: Text('Add to collection')),
              const PopupMenuItem(value: 'delete', child: Text('Delete')),
            ],
          ),
        ],
      ),
      body: Stack(children: [
        Positioned.fill(
          child: InteractiveViewer(
            maxScale: 10,
            child: Center(
              child: Hero(
                tag: heroTag ?? 'viewer-${item.id}',
                child: buildLocalImage(
                  item.file,
                  fit: BoxFit.contain,
                  gaplessPlayback: true,
                  errorBuilder: (context, error, stack) => const Icon(Icons.broken_image_outlined, color: Colors.white),
                ),
              ),
            ),
          ),
        ),
        Positioned(
          left: 12,
          right: 12,
          bottom: 12 + MediaQuery.paddingOf(context).bottom,
          child: Theme(
            data: ThemeData.dark(useMaterial3: true),
            child: Glass(
              radius: 28,
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
              child: Row(mainAxisAlignment: MainAxisAlignment.spaceAround, children: [
                _Action(Icons.tune, 'Edit', () {
                  context.read<AppState>().openInEditor(item);
                  Navigator.of(context).popUntil((r) => r.isFirst);
                }),
                _Action(Icons.replay, 'Regenerate', item.prompt.isEmpty ? null : () {
                  context.read<AppState>().reuse(_recipe(withSeed: false), generate: true);
                  Navigator.of(context).popUntil((r) => r.isFirst);
                }),
                _Action(Icons.text_snippet_outlined, 'Prompt', item.prompt.isEmpty ? null : () {
                  context.read<AppState>().reuse({'prompt': item.prompt});
                  Navigator.of(context).popUntil((r) => r.isFirst);
                }),
                _Action(Icons.ios_share, 'Share', () async {
                  try {
                    await Exporter.share(item, stripMetadata: settings.stripMetadataOnExport);
                  } catch (e) {
                    if (context.mounted) toast(context, 'Share failed: $e');
                  }
                }),
                _Action(Icons.download_outlined, 'Export', () async {
                  try {
                    final dest = await Exporter.export(item, stripMetadata: settings.stripMetadataOnExport);
                    if (dest != null && context.mounted) toast(context, 'Saved to $dest');
                  } catch (e) {
                    if (context.mounted) toast(context, 'Export failed: $e');
                  }
                }),
              ]),
            ),
          ),
        ),
      ]),
    );
  }

  Map<String, dynamic> _recipe({required bool withSeed}) => {
        'prompt': item.prompt,
        if (withSeed && item.seed != null) 'seed': item.seed,
        if (modelNames.containsKey(item.model) && item.model != 'opencv' && item.model != 'upload') 'model': item.model,
        if (item.meta['negative_prompt'] is String) 'negative_prompt': item.meta['negative_prompt'],
      };

  Future<void> _menu(BuildContext context, String v, GalleryItem? parent) async {
    final gallery = context.read<GalleryStore>();
    switch (v) {
      case 'seed':
        context.read<AppState>().reuse(_recipe(withSeed: true));
        Navigator.of(context).popUntil((r) => r.isFirst);
      case 'duplicate':
        await gallery.duplicate(item);
        if (context.mounted) toast(context, 'Duplicated');
      case 'compare':
        if (parent == null) return;
        await Navigator.of(context).push(MaterialPageRoute(
          builder: (_) => Scaffold(
            appBar: AppBar(title: const Text('Before / after')),
            body: Padding(
              padding: const EdgeInsets.all(12),
              child: BeforeAfter(before: localImageProvider(parent.file), after: localImageProvider(item.file)),
            ),
          ),
        ));
      case 'collection':
        final name = await _askCollection(context, gallery.collections.toList()..sort());
        if (name != null && name.isNotEmpty) await gallery.addToCollection([item], name);
      case 'delete':
        final ok = await showDialog<bool>(
          context: context,
          builder: (c) => AlertDialog(
            title: const Text('Delete image?'),
            content: const Text('It will be removed from this device.'),
            actions: [
              TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Cancel')),
              FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Delete')),
            ],
          ),
        );
        if (ok == true) {
          await gallery.delete([item]);
          if (context.mounted) Navigator.of(context).pop();
        }
    }
  }

  void _info(BuildContext context) {
    final m = item.meta;
    final q = (m['quality'] as Map?)?.cast<String, dynamic>();
    final res = (m['resolution'] as Map?)?.cast<String, dynamic>();
    final corr = (m['correction'] as Map?)?.cast<String, dynamic>();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (context) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.6,
        maxChildSize: 0.95,
        builder: (context, scroll) => ListView(controller: scroll, padding: const EdgeInsets.fromLTRB(20, 0, 20, 32), children: [
          Text('Details', style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 12),
          if (item.prompt.isNotEmpty) _kv(context, 'Prompt', item.prompt),
          _kv(context, 'Model', modelName(item.model)),
          if (item.seed != null) _kv(context, 'Seed', '${item.seed}'),
          _kv(context, 'Size', '${item.width} x ${item.height}'),
          if (m['steps'] != null) _kv(context, 'Steps / guidance', '${m['steps']} / ${m['guidance']}'),
          if (m['scheduler'] != null) _kv(context, 'Scheduler', '${m['scheduler']}'),
          if (m['mode'] != null) _kv(context, 'Mode', '${m['mode']}'),
          if (m['instruction'] is String && (m['instruction'] as String).isNotEmpty)
            _kv(context, 'Instruction', '${m['instruction']}'),
          if (m['generation_seconds'] != null) _kv(context, 'Generation time', '${m['generation_seconds']} s'),
          if (res != null)
            _kv(
              context,
              'Resolution',
              'native ${res['native_size']}'
                  '${res['resized'] == true ? ' -> ${res['output_size']} (${res['refined'] == true ? 'resized + SD 1.5 generative refinement' : 'ordinary resize'})' : ''}',
            ),
          if (q != null) ...[
            const SectionLabel('Quality measurements'),
            _kv(context, 'Technical score', (q['technical_score'] as num).toStringAsFixed(3)),
            if (q['prompt_coverage'] != null)
              _kv(context, 'Prompt coverage (uncertain)', (q['prompt_coverage'] as num).toStringAsFixed(2)),
            if ((q['weak_words'] as List?)?.isNotEmpty == true)
              _kv(context, 'Weak attention for', (q['weak_words'] as List).join(', ')),
            if ((q['flags'] as List?)?.isNotEmpty == true) _kv(context, 'Flags', (q['flags'] as List).join(', ')),
            Text(
              'Scores come from blur, noise, exposure, contrast and edge measurements. They do not detect '
              'wrong anatomy or semantic errors.',
              style: Theme.of(context).textTheme.bodySmall?.copyWith(color: Theme.of(context).colorScheme.onSurfaceVariant),
            ),
          ],
          if (corr != null) ...[
            const SectionLabel('Correction history'),
            _kv(context, 'Stopped because', '${corr['stop_reason']}'.replaceAll('_', ' ')),
            for (final s in (corr['steps'] as List? ?? const []).cast<Map>())
              _kv(
                context,
                'Pass ${s['iteration']}: ${s['strategy']}',
                '${(s['score_before'] as num).toStringAsFixed(3)} -> ${s['score_after'] is num ? (s['score_after'] as num).toStringAsFixed(3) : '-'}'
                    '  ${s['accepted'] == true ? 'accepted' : 'rolled back'} (${s['reason']})',
              ),
          ],
          const SectionLabel('Raw metadata'),
          SelectableText(const JsonEncoder.withIndent('  ').convert(m),
              style: Theme.of(context).textTheme.bodySmall?.copyWith(fontFamily: 'monospace')),
        ]),
      ),
    );
  }

  Widget _kv(BuildContext context, String k, String v) {
    final t = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Text(k, style: t.textTheme.labelSmall?.copyWith(color: t.colorScheme.onSurfaceVariant)),
        const SizedBox(height: 2),
        SelectableText(v, style: t.textTheme.bodyMedium),
      ]),
    );
  }
}

Future<String?> _askCollection(BuildContext context, List<String> existing) {
  final c = TextEditingController();
  return showDialog<String>(
    context: context,
    builder: (context) => AlertDialog(
      title: const Text('Add to collection'),
      content: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
        if (existing.isNotEmpty)
          Wrap(spacing: 8, runSpacing: 8, children: [
            for (final e in existing) ActionChip(label: Text(e), onPressed: () => Navigator.pop(context, e)),
          ]),
        const SizedBox(height: 12),
        TextField(controller: c, decoration: const InputDecoration(labelText: 'New collection')),
      ]),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(onPressed: () => Navigator.pop(context, c.text.trim()), child: const Text('Add')),
      ],
    ),
  );
}

Future<String?> askCollection(BuildContext context, List<String> existing) => _askCollection(context, existing);

class _Action extends StatelessWidget {
  const _Action(this.icon, this.label, this.onTap);

  final IconData icon;
  final String label;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      borderRadius: BorderRadius.circular(18),
      onTap: onTap,
      child: Opacity(
        opacity: onTap == null ? 0.35 : 1,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Icon(icon, color: Colors.white),
            const SizedBox(height: 4),
            Text(label, style: const TextStyle(color: Colors.white, fontSize: 11)),
          ]),
        ),
      ),
    );
  }
}
