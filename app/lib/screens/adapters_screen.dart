import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../core/api_client.dart';
import '../core/catalog.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/common.dart';
import 'models_screen.dart' show fmtBytes;

/// Import, inspect and remove LoRA adapters trained for SD 1.5 or Sana.
class AdaptersScreen extends StatefulWidget {
  const AdaptersScreen({super.key});

  @override
  State<AdaptersScreen> createState() => _AdaptersScreenState();
}

class _AdaptersScreenState extends State<AdaptersScreen> {
  List<Map<String, dynamic>>? _items;
  String? _error;
  bool _uploading = false;

  ApiClient get _api => context.read<SettingsStore>().api;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final a = await _api.adapters();
      if (mounted) setState(() => _items = a);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    }
  }

  Future<void> _import() async {
    final f = await FilePicker.pickFile(type: FileType.custom, allowedExtensions: const ['safetensors']);
    if (f == null || !mounted) return;
    final name = await _askName(f.name.replaceAll('.safetensors', ''));
    if (name == null || name.isEmpty) return;
    setState(() => _uploading = true);
    try {
      final info = await _api.uploadAdapter(name, await f.readAsBytes(), f.name);
      if (mounted) {
        toast(context, 'Added: ${modelName(info['architecture'] as String)} adapter (${info['confidence']} confidence)');
      }
      await _load();
    } on ApiException catch (e) {
      if (mounted) toast(context, e.message);
    } finally {
      if (mounted) setState(() => _uploading = false);
    }
  }

  Future<String?> _askName(String initial) {
    final c = TextEditingController(text: initial);
    return showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Adapter name'),
        content: TextField(controller: c, autofocus: true),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(context, c.text.trim()), child: const Text('Import')),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    final muted = t.colorScheme.onSurfaceVariant;
    return Scaffold(
      appBar: AppBar(title: const Text('Adapters')),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _uploading ? null : _import,
        icon: _uploading
            ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2))
            : const Icon(Icons.add),
        label: const Text('Import .safetensors'),
      ),
      body: ListView(padding: const EdgeInsets.fromLTRB(16, 8, 16, 100), children: [
        Text(
          'LoRA adapters must belong to one of the four architectures. The server checks tensor names and shapes '
          '(no code is executed) and accepts SD 1.5 and Sana adapters. SDXL and SD 2.x adapters are rejected. '
          'Train adapters on your GPU workstation; nothing is trained on this device.',
          style: t.textTheme.bodySmall?.copyWith(color: muted),
        ),
        const SizedBox(height: 12),
        if (_error != null) Glass(child: Text(_error!)),
        if (_items == null && _error == null) const Skeleton(height: 80),
        if (_items != null && _items!.isEmpty)
          const EmptyState(
            icon: Icons.extension_outlined,
            title: 'No adapters yet',
            message: 'Import a LoRA (.safetensors) for photorealism, hands, a character or a style.',
          ),
        for (final a in _items ?? const <Map<String, dynamic>>[])
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Glass(
              padding: const EdgeInsets.fromLTRB(16, 8, 4, 8),
              child: ListTile(
                contentPadding: EdgeInsets.zero,
                title: Text(a['name'] as String),
                subtitle: Text(
                  '${modelName(a['architecture'] as String)} · rank ${a['rank'] ?? '?'} · ${fmtBytes(a['size_bytes'] as num?)}\n'
                  '${a['detail']}',
                  style: TextStyle(color: muted),
                ),
                isThreeLine: true,
                trailing: IconButton(
                  icon: const Icon(Icons.delete_outline),
                  onPressed: () async {
                    try {
                      await _api.deleteAdapter(a['name'] as String);
                      await _load();
                    } on ApiException catch (e) {
                      if (context.mounted) toast(context, e.message);
                    }
                  },
                ),
              ),
            ),
          ),
      ]),
    );
  }
}
