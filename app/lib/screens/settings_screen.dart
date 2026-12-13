import 'package:acige_ondevice/acige_ondevice.dart';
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
  bool _loading = false;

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

  Future<void> _loadModel() async {
    final s = context.read<SettingsStore>();
    setState(() => _loading = true);
    try {
      final st = await OnDeviceEngine.instance.load(backend: s.mobileBackend);
      if (mounted) toast(context, 'Model loaded in ${st.loadSeconds?.toStringAsFixed(1) ?? '?'}s (${st.backendSummary})');
    } on OnDeviceException catch (e) {
      if (mounted) toast(context, e.message);
    } finally {
      await s.refreshDevice();
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _unloadModel() async {
    await OnDeviceEngine.instance.unload();
    if (mounted) await context.read<SettingsStore>().refreshDevice();
  }

  Widget _hwRow(IconData icon, String label, String value, ThemeData t, Color muted) {
    return Padding(
      padding: const EdgeInsets.only(top: 5),
      child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Icon(icon, size: 16, color: muted),
        const SizedBox(width: 8),
        SizedBox(width: 44, child: Text(label, style: t.textTheme.bodySmall?.copyWith(fontWeight: FontWeight.w600))),
        Expanded(child: Text(value, style: t.textTheme.bodySmall?.copyWith(color: muted))),
      ]),
    );
  }

  Widget _onDevice(SettingsStore s, ThemeData t, Color muted) {
    final d = s.device;
    final installed = d?.installed == true;
    return Glass(
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        SegmentedButton<String>(
          segments: const [
            ButtonSegment(value: 'phone', icon: Icon(Icons.phone_android_outlined), label: Text('On this phone')),
            ButtonSegment(value: 'server', icon: Icon(Icons.dns_outlined), label: Text('PC server')),
          ],
          selected: {s.engine},
          showSelectedIcon: false,
          onSelectionChanged: (v) => s.setEngine(v.first),
        ),
        const SizedBox(height: 14),
        Row(children: [
          Icon(installed ? Icons.check_circle_outline : Icons.error_outline,
              color: installed ? t.colorScheme.primary : t.colorScheme.error),
          const SizedBox(width: 10),
          Expanded(
            child: Text(installed ? d!.name : 'On-device model not installed', style: t.textTheme.titleMedium),
          ),
          IconButton(tooltip: 'Check again', onPressed: s.refreshDevice, icon: const Icon(Icons.refresh)),
        ]),
        if (d != null && d.ramTotalMb > 0) ...[
          const SizedBox(height: 4),
          if (installed)
            _hwRow(
              Icons.storage_outlined,
              'Model',
              '${(d.sizeBytes / 1e9).toStringAsFixed(2)} GB bundled in APK'
              '${d.loaded ? ' · loaded${d.loadSeconds != null ? ' in ${d.loadSeconds!.toStringAsFixed(1)}s' : ''}' : ''}',
              t,
              muted,
            ),
          _hwRow(Icons.memory_outlined, 'RAM', d.ramSummary, t, muted),
          _hwRow(Icons.developer_board_outlined, 'CPU', d.cpuSummary, t, muted),
          _hwRow(Icons.videocam_outlined, 'GPU', d.gpuSummary, t, muted),
          _hwRow(Icons.auto_awesome_outlined, 'NPU', d.npuSummary, t, muted),
          if (d.backendSummary.isNotEmpty)
            _hwRow(Icons.bolt_outlined, 'Run', d.backendSummary, t, muted),
          if (!d.ramSufficient) ...[
            const SizedBox(height: 6),
            Text(
              'This phone has under 6 GB of RAM. The model needs about 1.3 GB while it runs; close other apps '
              'and prefer the smaller sizes if generation fails.',
              style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.error),
            ),
          ],
          const SizedBox(height: 12),
          Text('Compute accelerator', style: t.textTheme.labelMedium?.copyWith(color: muted)),
          const SizedBox(height: 6),
          ChoicePills<String>(
            values: const ['auto', 'nnapi', 'cpu'],
            selected: s.mobileBackend,
            label: (v) => switch (v) {
              'auto' => 'Auto (CPU + NPU)',
              'nnapi' => 'NPU / GPU (NNAPI)',
              _ => 'CPU only',
            },
            onSelected: (v) {
              s.tap();
              s.setMobileBackend(v);
            },
          ),
        ],
        if (!installed && d != null) ...[
          const SizedBox(height: 8),
          Text(
            'This APK was built without the model pack. Install the full APK, or copy the pack folder built by '
            'server/scripts/build_mobile_pack.py to:\n${d.packDir}',
            style: t.textTheme.bodySmall?.copyWith(color: muted),
          ),
        ],
        if (installed) ...[
          const SizedBox(height: 12),
          Row(children: [
            Expanded(
              child: FilledButton.tonal(
                onPressed: _loading || d!.loaded ? null : _loadModel,
                child: _loading
                    ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2))
                    : const Text('Load now'),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: OutlinedButton(
                onPressed: d!.loaded && !_loading ? _unloadModel : null,
                child: const Text('Free memory'),
              ),
            ),
          ]),
        ],
        const SizedBox(height: 10),
        Text(
          'Stable Diffusion 1.5 distilled to 4 steps (LCM), 8-bit weights and the TAESD decoder. Probes phone RAM, '
          'CPU, GPU (Vulkan/GLES) and NPU (NNAPI) and routes ONNX Runtime cleanly without leaving the device.',
          style: t.textTheme.bodySmall?.copyWith(color: muted),
        ),
      ]),
    );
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
            if (OnDeviceEngine.supported) ...[
              const SectionLabel('On this phone'),
              _onDevice(s, t, muted),
            ],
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
                  'Images and their metadata are stored only on this device and, in PC server mode, on your own server. Nothing is '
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
