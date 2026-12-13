import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../core/api_client.dart';
import '../core/settings_store.dart';
import '../theme/glass.dart';
import '../widgets/common.dart';

String fmtBytes(num? b) {
  if (b == null) return 'unknown';
  if (b >= 1e9) return '${(b / 1e9).toStringAsFixed(2)} GB';
  if (b >= 1e6) return '${(b / 1e6).toStringAsFixed(0)} MB';
  return '${(b / 1e3).toStringAsFixed(0)} KB';
}

/// Install, verify and remove the four architectures on the server.
class ModelsScreen extends StatefulWidget {
  const ModelsScreen({super.key});

  @override
  State<ModelsScreen> createState() => _ModelsScreenState();
}

class _ModelsScreenState extends State<ModelsScreen> {
  List<Map<String, dynamic>>? _models;
  String? _error;
  Timer? _poll;
  final Map<String, Map<String, dynamic>> _plans = {};
  final Set<String> _busy = {};

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    _poll?.cancel();
    super.dispose();
  }

  ApiClient get _api => context.read<SettingsStore>().api;

  Future<void> _load() async {
    try {
      final m = await _api.models();
      if (!mounted) return;
      setState(() {
        _models = m;
        _error = null;
      });
      final active = m.any((e) => const ['planning', 'downloading', 'verifying'].contains((e['progress'] as Map)['state']));
      _poll?.cancel();
      if (active) _poll = Timer(const Duration(seconds: 1), _load);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    }
  }

  Future<void> _act(String key, Future<void> Function() fn, {String? done}) async {
    setState(() => _busy.add(key));
    try {
      await fn();
      if (done != null && mounted) toast(context, done);
    } on ApiException catch (e) {
      if (mounted) toast(context, e.message);
    } finally {
      if (mounted) setState(() => _busy.remove(key));
      await _load();
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('Models')),
      body: RefreshIndicator(
        onRefresh: _load,
        child: ListView(padding: const EdgeInsets.fromLTRB(16, 8, 16, 40), children: [
          Text(
            'The engine uses exactly four architectures. Only one is kept on the GPU at a time; the others are '
            'loaded on demand. Download sizes come from the Hugging Face file metadata; nothing is estimated.',
            style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant),
          ),
          const SizedBox(height: 12),
          if (_error != null) Glass(child: Text(_error!)),
          if (_models == null && _error == null)
            for (var i = 0; i < 4; i++) const Padding(padding: EdgeInsets.only(bottom: 12), child: Skeleton(height: 150)),
          for (final m in _models ?? const <Map<String, dynamic>>[]) _card(m, t),
        ]),
      ),
    );
  }

  Widget _card(Map<String, dynamic> m, ThemeData t) {
    final key = m['key'] as String;
    final spec = (m['spec'] as Map).cast<String, dynamic>();
    final prog = (m['progress'] as Map).cast<String, dynamic>();
    final state = prog['state'] as String;
    final installed = m['installed'] == true;
    final downloading = const ['planning', 'downloading', 'verifying'].contains(state);
    final muted = t.colorScheme.onSurfaceVariant;
    final plan = _plans[key];
    final revisions = (m['revisions'] as List).cast<Map>();
    final stats = (m['stats'] as Map? ?? const {}).cast<String, dynamic>();
    final total = (prog['bytes_total'] as num?) ?? 0;
    final done = (prog['bytes_done'] as num?) ?? 0;
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Glass(
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Expanded(child: Text(spec['display_name'] as String, style: t.textTheme.titleMedium)),
            _badge(t, installed ? (m['loaded'] == true ? 'On GPU' : 'Installed') : 'Not installed', installed),
          ]),
          const SizedBox(height: 4),
          Text(spec['architecture'] as String, style: t.textTheme.bodySmall?.copyWith(color: muted)),
          const SizedBox(height: 10),
          Wrap(spacing: 6, runSpacing: 6, children: [
            for (final c in (m['capabilities'] as List).cast<String>()) Chip(label: Text(c), visualDensity: VisualDensity.compact),
          ]),
          const SizedBox(height: 10),
          _row(t, 'Native resolution', '${spec['native_resolution']} px (max ${spec['max_native_resolution']})'),
          _row(t, 'Text encoder', spec['text_encoder'] as String),
          _row(t, 'Installed size', installed ? fmtBytes(m['installed_bytes'] as num?) : '-'),
          if (m['download_bytes'] != null) _row(t, 'Download size', fmtBytes(m['download_bytes'] as num?)),
          if (plan != null) ...[
            _row(t, 'Download size', fmtBytes(plan['total_bytes'] as num?)),
            for (final r in (plan['repos'] as List).cast<Map>())
              _row(t, '${r['repo']}', 'license ${r['license'] ?? 'see card'}${r['gated'] == true ? ' (gated: needs HF_TOKEN)' : ''}'),
          ],
          for (final r in revisions)
            _row(t, 'Revision', '${r['repo']}@${(r['commit'] as String).substring(0, math.min(10, (r['commit'] as String).length))}'
                '${r['variant'] != null ? ' (${r['variant']})' : ''}'),
          _row(t, 'License', spec['license_hint'] as String),
          if (stats.isNotEmpty)
            _row(t, 'Measured here',
                stats.entries.map((e) => '${e.key}: ${(e.value['n'] as num).toInt()} runs, ${(e.value['latency'] as num).toStringAsFixed(1)} s').join('\n')),
          const SizedBox(height: 4),
          Text(spec['notes'] as String, style: t.textTheme.bodySmall?.copyWith(color: muted)),
          if (downloading) ...[
            const SizedBox(height: 12),
            LinearProgressIndicator(value: total > 0 ? (done / total).toDouble() : null),
            const SizedBox(height: 6),
            Text('${prog['message']}  ${fmtBytes(done)} / ${fmtBytes(total)}', style: t.textTheme.bodySmall),
          ],
          if (state == 'error') ...[
            const SizedBox(height: 8),
            Text('${prog['message']}', style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.error)),
          ],
          const SizedBox(height: 12),
          Wrap(spacing: 8, runSpacing: 8, children: [
            if (!installed && !downloading) ...[
              FilledButton(
                onPressed: _busy.contains(key) ? null : () => _act(key, () => _api.downloadModel(key)),
                child: const Text('Download'),
              ),
              OutlinedButton(
                onPressed: _busy.contains(key)
                    ? null
                    : () => _act(key, () async {
                          final p = await _api.modelPlan(key);
                          if (mounted) setState(() => _plans[key] = p);
                        }),
                child: const Text('Check size and license'),
              ),
            ],
            if (downloading)
              OutlinedButton(onPressed: () => _act(key, () => _api.cancelModelDownload(key)), child: const Text('Cancel')),
            if (installed) ...[
              OutlinedButton(
                onPressed: _busy.contains(key)
                    ? null
                    : () => _act(key, () async {
                          final r = await _api.verifyModel(key);
                          if (mounted) {
                            toast(context, r['ok'] == true ? 'All checksums match' : 'Problems: ${(r['problems'] as List).take(3).join('; ')}');
                          }
                        }),
                child: const Text('Verify'),
              ),
              TextButton(
                onPressed: _busy.contains(key) ? null : () => _confirmDelete(key, spec['display_name'] as String),
                child: const Text('Delete'),
              ),
            ],
          ]),
        ]),
      ),
    );
  }

  Future<void> _confirmDelete(String key, String name) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: Text('Delete $name?'),
        content: const Text('The model files are removed from the server. You can download them again later.'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Delete')),
        ],
      ),
    );
    if (ok == true) await _act(key, () => _api.deleteModel(key), done: '$name deleted');
  }

  Widget _badge(ThemeData t, String text, bool on) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(
          color: on ? t.colorScheme.onSurface : Colors.transparent,
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: t.colorScheme.outline),
        ),
        child: Text(text, style: t.textTheme.labelSmall?.copyWith(color: on ? t.colorScheme.surface : t.colorScheme.onSurface)),
      );

  Widget _row(ThemeData t, String k, String v) => Padding(
        padding: const EdgeInsets.only(bottom: 6),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          SizedBox(width: 130, child: Text(k, style: t.textTheme.bodySmall?.copyWith(color: t.colorScheme.onSurfaceVariant))),
          Expanded(child: Text(v, style: t.textTheme.bodySmall)),
        ]),
      );
}

