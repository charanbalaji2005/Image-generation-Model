import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../core/catalog.dart';
import '../core/gallery_store.dart';
import '../core/image_ops.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/common.dart';
import '../widgets/masonry.dart';
import 'viewer_screen.dart';

class GalleryScreen extends StatefulWidget {
  const GalleryScreen({super.key});

  @override
  State<GalleryScreen> createState() => _GalleryScreenState();
}

class _GalleryScreenState extends State<GalleryScreen> {
  final _search = TextEditingController();
  String _filter = 'all';
  final Set<String> _selected = {};

  bool get _selecting => _selected.isNotEmpty;

  @override
  void dispose() {
    _search.dispose();
    super.dispose();
  }

  Future<void> _import() async {
    final files = await FilePicker.pickFiles(type: FileType.image);
    if (files.isEmpty || !mounted) return;
    final gallery = context.read<GalleryStore>();
    var n = 0;
    for (final f in files) {
      try {
        final png = await ImageOps.toPng(await f.readAsBytes());
        final (w, h) = await ImageOps.size(png);
        await gallery.add(png, kind: 'import', width: w, height: h, model: 'upload');
        n++;
      } catch (_) {
        // Skip files that are not decodable images.
      }
    }
    if (mounted) toast(context, 'Imported $n image${n == 1 ? '' : 's'}');
  }

  Future<void> _deleteSelected(GalleryStore gallery) async {
    final items = gallery.items.where((i) => _selected.contains(i.id)).toList();
    final ok = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: Text('Delete ${items.length} image${items.length == 1 ? '' : 's'}?'),
        content: const Text('They will be removed from this device.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Delete')),
        ],
      ),
    );
    if (ok == true) {
      await gallery.delete(items);
      setState(_selected.clear);
    }
  }

  Future<void> _collectSelected(GalleryStore gallery) async {
    final name = await askCollection(context, gallery.collections.toList()..sort());
    if (name == null || name.isEmpty) return;
    await gallery.addToCollection(gallery.items.where((i) => _selected.contains(i.id)), name);
    setState(_selected.clear);
  }

  @override
  Widget build(BuildContext context) {
    final gallery = context.watch<GalleryStore>();
    final settings = context.read<SettingsStore>();
    final t = Theme.of(context);
    final items = gallery.search(_search.text, filter: _filter);
    final filters = ['all', 'favourites', 'generations', 'edits', 'imports', ...(gallery.collections.toList()..sort())];
    return SafeArea(
      bottom: false,
      child: CustomScrollView(slivers: [
        SliverPadding(
          padding: const EdgeInsets.fromLTRB(20, 12, 12, 0),
          sliver: SliverToBoxAdapter(
            child: Row(children: [
              Expanded(
                child: Text(_selecting ? '${_selected.length} selected' : 'Gallery', style: t.textTheme.headlineSmall),
              ),
              if (_selecting) ...[
                IconButton(
                    tooltip: 'Add to collection',
                    onPressed: () => _collectSelected(gallery),
                    icon: const Icon(Icons.collections_bookmark_outlined)),
                IconButton(
                    tooltip: 'Delete', onPressed: () => _deleteSelected(gallery), icon: const Icon(Icons.delete_outline)),
                IconButton(tooltip: 'Done', onPressed: () => setState(_selected.clear), icon: const Icon(Icons.close)),
              ] else
                IconButton(tooltip: 'Import images', onPressed: _import, icon: const Icon(Icons.add_photo_alternate_outlined)),
            ]),
          ),
        ),
        SliverPadding(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 0),
          sliver: SliverToBoxAdapter(
            child: TextField(
              controller: _search,
              onChanged: (_) => setState(() {}),
              decoration: InputDecoration(
                prefixIcon: const Icon(Icons.search),
                hintText: 'Search prompts, models, seeds, collections',
                suffixIcon: _search.text.isEmpty
                    ? null
                    : IconButton(onPressed: () => setState(_search.clear), icon: const Icon(Icons.close)),
              ),
            ),
          ),
        ),
        SliverPadding(
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
          sliver: SliverToBoxAdapter(
            child: ChoicePills<String>(
              values: filters,
              selected: filters.contains(_filter) ? _filter : 'all',
              label: (f) => switch (f) {
                'all' => 'All',
                'favourites' => 'Favourites',
                'generations' => 'Generations',
                'edits' => 'Edits',
                'imports' => 'Imported',
                _ => f,
              },
              onSelected: (v) => setState(() => _filter = v),
            ),
          ),
        ),
        if (!gallery.loaded)
          SliverPadding(
            padding: const EdgeInsets.all(16),
            sliver: SliverMasonry(itemCount: 6, aspectOf: (i) => i.isEven ? 0.8 : 1.2, itemBuilder: (_, __) => const Skeleton()),
          )
        else if (items.isEmpty)
          SliverFillRemaining(
            hasScrollBody: false,
            child: EmptyState(
              icon: Icons.photo_library_outlined,
              title: gallery.items.isEmpty ? 'No images yet' : 'Nothing matches',
              message: gallery.items.isEmpty
                  ? 'Images you create or edit are stored privately on this device.'
                  : 'Try another search or filter.',
            ),
          )
        else
          SliverPadding(
            padding: const EdgeInsets.fromLTRB(12, 0, 12, 120),
            sliver: SliverMasonry(
              itemCount: items.length,
              aspectOf: (i) => items[i].aspect,
              itemBuilder: (context, i) {
                final item = items[i];
                final sel = _selected.contains(item.id);
                return GestureDetector(
                  onLongPress: () {
                    settings.tap();
                    setState(() => sel ? _selected.remove(item.id) : _selected.add(item.id));
                  },
                  onTap: () {
                    if (_selecting) {
                      setState(() => sel ? _selected.remove(item.id) : _selected.add(item.id));
                    } else {
                      Navigator.of(context).push(
                          MaterialPageRoute(builder: (_) => ViewerScreen(item: item, heroTag: 'gal-${item.id}')));
                    }
                  },
                  child: AnimatedScale(
                    scale: sel ? 0.94 : 1,
                    duration: const Duration(milliseconds: 150),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(18),
                      child: Stack(fit: StackFit.expand, children: [
                        Hero(tag: 'gal-${item.id}', child: LocalImage(item.file, aspectRatio: item.aspect, cacheWidth: 600)),
                        if (item.favourite)
                          const Positioned(
                              right: 8, top: 8, child: Icon(Icons.favorite, color: Colors.white, size: 18)),
                        if (item.kind == 'edit')
                          Positioned(
                            left: 8,
                            top: 8,
                            child: Glass(
                              radius: 10,
                              blur: 8,
                              padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                              child: Text('Edited', style: t.textTheme.labelSmall),
                            ),
                          ),
                        if (sel)
                          Container(
                            decoration: BoxDecoration(
                              color: Colors.black.withValues(alpha: 0.35),
                              border: Border.all(color: Colors.white, width: 3),
                              borderRadius: BorderRadius.circular(18),
                            ),
                            child: const Center(child: Icon(Icons.check_circle, color: Colors.white)),
                          ),
                        if (!sel && item.model.isNotEmpty && item.kind == 'generation')
                          Positioned(
                            left: 8,
                            bottom: 8,
                            child: Text(modelName(item.model),
                                style: const TextStyle(
                                    color: Colors.white,
                                    fontSize: 10,
                                    fontWeight: FontWeight.w600,
                                    shadows: [Shadow(blurRadius: 6)])),
                          ),
                      ]),
                    ),
                  ),
                );
              },
            ),
          ),
      ]),
    );
  }
}
