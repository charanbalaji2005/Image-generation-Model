import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';

import '../core/api_client.dart';
import '../core/catalog.dart';
import '../core/gallery_store.dart';
import '../core/platform_bridge.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/common.dart';
import 'adapters_screen.dart';
import 'models_screen.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _url = TextEditingController(text: context.read<SettingsStore>().serverUrl);
  final _code = TextEditingController();
  bool _pairing = false;

  @override
  void dispose() {
    _url.dispose();
    _code.dispose();
    super.dispose();
  }

  Future<void> _connect() async {
    final s = context.read<SettingsStore>();
    await s.setServerUrl(_url.text);
    await s.refreshConnection();
  }

  Future<void> _pair() async {
    final s = context.read<SettingsStore>();
    setState(() => _pairing = true);
    try {
      await s.setServerUrl(_url.text);
      await s.pair(_code.text, deviceHostname());
      _code.clear();
      if (mounted) toast(context, 'Paired with ${s.serverUrl}');
    } on ApiException catch (e) {
      if (mounted) toast(context, e.message);
    } finally {
      if (mounted) setState(() => _pairing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<SettingsStore>();
    final t = Theme.of(context);
    final muted = t.colorScheme.onSurfaceVariant;
    final online = s.status == ConnectionStatus.online;
    return SafeArea(
      bottom: false,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 760),
          child: ListView(padding: const EdgeInsets.fromLTRB(16, 12, 16, 120), children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(4, 0, 4, 8),
              child: Text('Settings', style: t.textTheme.headlineSmall),
            ),
            const SectionLabel('Image server'),
            Glass(
              child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                Row(children: [
                  ConnectionPill(status: s.status, label: _status(s)),
                  const Spacer(),
                  IconButton(tooltip: 'Check again', onPressed: s.refreshConnection, icon: const Icon(Icons.refresh)),
                ]),
                const SizedBox(height: 12),
                TextField(
                  controller: _url,
                  keyboardType: TextInputType.url,
                  autocorrect: false,
                  decoration: const InputDecoration(
                    labelText: 'Server address',
                    hintText: kIsWeb ? 'http://127.0.0.1:8765' : 'http://192.168.1.10:8765',
                  ),
                  onSubmitted: (_) => _connect(),
                ),
                const SizedBox(height: 10),
                OutlinedButton(onPressed: _connect, child: const Text('Connect')),
                if (!s.paired || s.status == ConnectionStatus.unpaired) ...[
                  const SizedBox(height: 16),
                  Text('Pair this device', style: t.textTheme.titleMedium),
                  const SizedBox(height: 4),
                  Text(
                    'On your PC run:  python -m image_engine serve\nIt prints the address and a 6-digit pairing code.',
                    style: t.textTheme.bodySmall?.copyWith(color: muted),
                  ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: _code,
                    keyboardType: TextInputType.number,
                    maxLength: 6,
                    inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                    decoration: const InputDecoration(labelText: 'Pairing code', counterText: ''),
                  ),
                  const SizedBox(height: 10),
                  FilledButton(
                    onPressed: _pairing ? null : _pair,
                    child: _pairing
                        ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2))
                        : const Text('Pair'),
                  ),
                ] else ...[
                  const SizedBox(height: 8),
                  TextButton(onPressed: s.unpair, child: const Text('Forget this server')),
                ],
                const SizedBox(height: 6),
                Text(
                  'Traffic stays on your network. Use the server only on networks you trust, or start it with '
                  '--ssl-cert/--ssl-key and an https:// address.',
                  style: t.textTheme.bodySmall?.copyWith(color: muted),
                ),
              ]),
            ),
            const SectionLabel('Engine'),
            Glass(
              padding: EdgeInsets.zero,
              child: Column(children: [
                ListTile(
                  leading: const Icon(Icons.view_in_ar_outlined),
                  title: const Text('Models'),
                  subtitle: Text('SD 1.5 · Sana 0.6B · PixArt-Alpha · Würstchen v2', style: TextStyle(color: muted)),
                  trailing: const Icon(Icons.chevron_right),
                  enabled: online,
                  onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ModelsScreen())),
                ),
                const Divider(indent: 16, endIndent: 16),
                ListTile(
                  leading: const Icon(Icons.extension_outlined),
                  title: const Text('LoRA adapters'),
                  subtitle: Text('Import, validate and remove trained adapters', style: TextStyle(color: muted)),
                  trailing: const Icon(Icons.chevron_right),
                  enabled: online,
                  onTap: () => Navigator.of(context).push(MaterialPageRoute(builder: (_) => const AdaptersScreen())),
                ),
                const Divider(indent: 16, endIndent: 16),
                ListTile(
                  leading: const Icon(Icons.phone_android_outlined),
                  title: const Text('On-device generation'),
                  subtitle: Text(
                    'Not available in this version. None of the four models has passed on-device tests yet, so '
                    'generation runs on your own GPU server.',
                    style: TextStyle(color: muted),
                  ),
                  enabled: false,
                ),
              ]),
            ),
            const SectionLabel('Default quality'),
            ChoicePills<String>(
              values: [for (final m in modes) m.id],
              selected: s.defaultMode,
              label: (id) => modes.firstWhere((m) => m.id == id).label,
              onSelected: s.setDefaultMode,
            ),
            const SectionLabel('Appearance'),
            SegmentedButton<ThemeMode>(
              segments: const [
                ButtonSegment(value: ThemeMode.system, label: Text('System')),
                ButtonSegment(value: ThemeMode.light, label: Text('Light')),
                ButtonSegment(value: ThemeMode.dark, label: Text('Dark')),
              ],
              selected: {s.themeMode},
              showSelectedIcon: false,
              onSelectionChanged: (v) => s.setThemeMode(v.first),
            ),
            const SizedBox(height: 8),
            Glass(
              padding: EdgeInsets.zero,
              child: Column(children: [
                SwitchListTile(
                  title: const Text('Haptic feedback'),
                  value: s.haptics,
                  onChanged: s.setHaptics,
                ),
                const Divider(indent: 16, endIndent: 16),
                SwitchListTile(
                  title: const Text('Remove metadata when exporting'),
                  subtitle: Text('Strips the prompt and settings embedded in exported or shared PNGs',
                      style: TextStyle(color: muted)),
                  value: s.stripMetadataOnExport,
                  onChanged: s.setStripMetadata,
                ),
              ]),
            ),
            const SectionLabel('Privacy'),
            Glass(
              child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
                Text(
                  'Images and their metadata are stored only on this device and on your own server. Nothing is '
                  'uploaded anywhere else, and your images are never used for training unless you add them to a '
                  'training set yourself.',
                  style: t.textTheme.bodySmall?.copyWith(color: muted),
                ),
                const SizedBox(height: 10),
                OutlinedButton(
                  onPressed: () async {
                    final ok = await showDialog<bool>(
                      context: context,
                      builder: (c) => AlertDialog(
                        title: const Text('Clear generation metadata?'),
                        content: const Text('Prompts, seeds and settings are removed from the library. Images stay.'),
                        actions: [
                          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Cancel')),
                          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Clear')),
                        ],
                      ),
                    );
                    if (ok == true && context.mounted) {
                      await context.read<GalleryStore>().clearMetadata();
                      if (context.mounted) toast(context, 'Metadata cleared');
                    }
                  },
                  child: const Text('Clear generation metadata'),
                ),
              ]),
            ),
            const SectionLabel('About'),
            Text(
              'ACIGE Studio 0.1.0. A front end for the Adaptive Collaborative Image Generation Engine. '
              'Image quality depends on the four open models and your hardware, and is not equivalent to '
              'commercial services.',
              style: t.textTheme.bodySmall?.copyWith(color: muted),
            ),
          ]),
        ),
      ),
    );
  }

  String _status(SettingsStore s) => switch (s.status) {
        ConnectionStatus.online => 'Connected · ${s.statusMessage}',
        ConnectionStatus.connecting => 'Connecting...',
        ConnectionStatus.unpaired => 'Not paired',
        ConnectionStatus.offline => 'Offline',
        ConnectionStatus.unknown => 'Not checked',
      };
}
